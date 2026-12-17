"""Fine-tunes Whisper with LoRA on the saved corrections and writes the result for faster-whisper.

Runs as a process of its own (python -m app.train_whisper), in the Python that has torch, transformers and peft.
Always starts from the original model with all the data there is, so that no error is handed down from version to
version. Prints one "PROGRESS {json}" line per step.
"""
import argparse
import json
import random
import shutil
import tempfile
from pathlib import Path

import torch
from ctranslate2.converters import TransformersConverter
from peft import LoraConfig, get_peft_model
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizerFast

from . import dataset, store


def progress(**values):
    print("PROGRESS " + json.dumps(values), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--rate", type=float, default=1e-4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--language", default="de")
    parser.add_argument("--quantization", default="float16")
    args = parser.parse_args()
    random.seed(7)
    torch.manual_seed(7)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    half = torch.bfloat16 if device == "cuda" else torch.float32

    rows, _ = dataset.training_sets(dataset.rows(), args.language)
    tokenizer = WhisperTokenizerFast.from_pretrained(args.base, language=args.language, task="transcribe")
    extractor = WhisperFeatureExtractor.from_pretrained(args.base)
    # Full precision weights with autocast: LoRA's small steps would be lost in half precision.
    model = WhisperForConditionalGeneration.from_pretrained(args.base, dtype=torch.float32).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "v_proj"])
    model = get_peft_model(model, lora)

    def batch_of(part):
        sounds = [dataset.read_wav(store.DATA / row["audio"]) for row in part]
        features = extractor(sounds, sampling_rate=16000, return_tensors="pt").input_features
        # Whisper's answer without timestamps: <|sot|><|de|><|transcribe|><|notimestamps|> text <|eot|>. The model
        # shifts the labels itself and puts <|sot|> in front, so the first token is left out here.
        ids = [tokenizer(row["corrected_text"], max_length=440, truncation=True).input_ids[1:] for row in part]
        longest = max(map(len, ids))
        labels = torch.tensor([one + [-100] * (longest - len(one)) for one in ids])
        return features.to(device), labels.to(device)

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.rate, weight_decay=0.01)
    steps = args.epochs * -(-len(rows) // args.batch)
    warm = max(1, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warm, max(0.05, (steps - step) / max(1, steps - warm))))
    step = 0
    model.train()
    for epoch in range(args.epochs):
        random.shuffle(rows)
        for start in range(0, len(rows), args.batch):
            features, labels = batch_of(rows[start:start + args.batch])
            with torch.autocast(device, dtype=half, enabled=device == "cuda"):
                loss = model(input_features=features, labels=labels).loss
            if not torch.isfinite(loss):
                raise SystemExit("the training diverged (loss is not a number)")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            progress(step=step, steps=steps, epoch=epoch + 1, loss=round(loss.item(), 4))

    merged = model.merge_and_unload()
    merged.gradient_checkpointing_disable()
    merged.config.use_cache = True
    with tempfile.TemporaryDirectory() as folder:
        # On the container's own disk: the volume only gets the finished version.
        merged.save_pretrained(folder)
        tokenizer.save_pretrained(folder)
        extractor.save_pretrained(folder)
        del model, merged
        out = Path(args.out)
        shutil.rmtree(out, ignore_errors=True)
        copies = [n for n in ("tokenizer.json", "preprocessor_config.json") if (Path(folder) / n).is_file()]
        TransformersConverter(folder, copy_files=copies).convert(str(out), quantization=args.quantization)
    progress(step=steps, steps=steps, done=True)


if __name__ == "__main__":
    main()
