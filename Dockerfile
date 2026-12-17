# The pod's image. Two Pythons, because they need different CUDA libraries:
#   the image's own one: vLLM with the live model, and the training (torch, transformers; peft is added)
#   /opt/app: the API and faster-whisper, which needs CUDA 12's cuBLAS and cuDNN
FROM vllm/vllm-openai:v0.35.0

# --no-deps: vLLM's own versions must stay as they were tested.
RUN uv pip install --system --no-deps peft==0.22.0 accelerate==1.16.0 ctranslate2==4.9.3

COPY requirements.txt /srv/speech/requirements.txt
RUN uv venv --python 3.12 /opt/app \
 && uv pip install --python /opt/app/bin/python -r /srv/speech/requirements.txt

COPY app /srv/speech/app
COPY static /srv/speech/static
COPY start.sh /srv/speech/start.sh

# vLLM's image asks for CUDA 13.2; a host with 13.0 runs it too (same major version).
ENV NVIDIA_REQUIRE_CUDA="cuda>=13.0" PYTHONUNBUFFERED=1
WORKDIR /srv/speech
EXPOSE 8000
ENTRYPOINT ["bash", "/srv/speech/start.sh"]
