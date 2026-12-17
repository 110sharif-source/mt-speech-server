"""Examines a model on the test set, just as it is used: with the glossary and the replacement table.

python -m app.evaluate MODEL_DIR prints {"sentences", "wer", "cer"}. WER and CER: the share of wrong words and
letters, without regard to capitals and punctuation.
"""
import json
import sys

from rapidfuzz.distance import Levenshtein

from . import accurate, dataset, store


def rates(pairs):
    """pairs of (correct, recognised)."""
    words = wrong_words = letters = wrong_letters = 0
    for correct, text in pairs:
        correct, text = dataset.normal(correct), dataset.normal(text)
        wrong_words += Levenshtein.distance(correct.split(), text.split())
        wrong_letters += Levenshtein.distance(correct, text)
        words += len(correct.split())
        letters += len(correct)
    return {"wer": round(wrong_words / max(1, words), 5), "cer": round(wrong_letters / max(1, letters), 5)}


def main():
    settings = store.settings()
    _, tests = dataset.training_sets(dataset.rows(), settings["language"])
    model, pairs = accurate.load(sys.argv[1]), []
    for row in tests:
        text, _ = accurate.decode(model, dataset.read_wav(store.DATA / row["audio"]), row["live_text"], settings)
        pairs.append((row["corrected_text"], text))
    print("RESULT " + json.dumps({"sentences": len(tests), **rates(pairs)}), flush=True)


if __name__ == "__main__":
    main()
