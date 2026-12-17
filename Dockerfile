# The pod's image. Two Pythons, because they need different CUDA libraries:
#   the image's own one: vLLM with the live model, and the training (torch, transformers; peft is added)
#   /opt/app: the API and faster-whisper, which needs CUDA 12's cuBLAS and cuDNN
FROM vllm/vllm-openai:v0.35.0

# --no-deps: vLLM's own versions must stay as they were tested.
RUN uv pip install --system --no-deps peft==0.22.0 accelerate==1.16.0 ctranslate2==4.9.3
# vllm[audio]: the image comes without it, and Voxtral does not start then.
RUN uv pip install --system soundfile==0.14.0 soxr==1.2.0 av==19.1.0 scipy==1.18.1

COPY requirements.txt /srv/speech/requirements.txt
RUN uv venv --python 3.12 /opt/app \
 && uv pip install --python /opt/app/bin/python -r /srv/speech/requirements.txt

COPY app /srv/speech/app
COPY static /srv/speech/static
COPY start.sh /srv/speech/start.sh

# What is missing shall show here and not on a paid pod: the sound classes the live model needs, the training and the API.
RUN cd /srv/speech \
 && python3 -c "import numpy, soxr, av; from mistral_common.tokens.tokenizers.audio import Audio; Audio(audio_array=numpy.zeros(16000), sampling_rate=16000, format='wav')" \
 && python3 -c "import app.train_whisper" \
 && /opt/app/bin/python -c "import app.main, app.evaluate"

# vLLM's image asks for CUDA 13.2; a host with 13.0 runs it too (same major version).
ENV NVIDIA_REQUIRE_CUDA="cuda>=13.0" PYTHONUNBUFFERED=1
WORKDIR /srv/speech
EXPOSE 8000
ENTRYPOINT ["bash", "/srv/speech/start.sh"]
