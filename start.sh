#!/usr/bin/env bash
# Starts the API; the API starts vLLM. Everything that must last is under /workspace, the network volume.
set -euo pipefail
export DATA_ROOT=/workspace HF_HOME=/workspace/hf HF_HUB_DISABLE_TELEMETRY=1
if ! mountpoint -q "$DATA_ROOT"; then
  echo "No volume at $DATA_ROOT: nothing would be kept. Stopping here." >&2
  sleep 60
  exit 1
fi
export VLLM_BIN="$(command -v vllm)" TRAIN_PYTHON="$(command -v python3)" VLLM_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
site="$(/opt/app/bin/python -c 'import site; print(site.getsitepackages()[0])')"
export LD_LIBRARY_PATH="$site/nvidia/cublas/lib:$site/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
cd /srv/speech
exec /opt/app/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --no-access-log --ws-max-size 1048576
