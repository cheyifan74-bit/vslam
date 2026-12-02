#!/usr/bin/env bash
# Run this on the GPU SERVER to serve Qwen3.5-9B with an OpenAI-compatible API.
# The laptop client (scripts/semantic3d/vlm_client.py) posts to http://SERVER:PORT/v1.
#
#   bash scripts/semantic3d/vllm_serve.sh [MODEL_DIR_OR_HF_ID]
#   e.g. bash scripts/semantic3d/vllm_serve.sh /home/cyf/models/Qwen3.5-9B
#
# Qwen3.5 needs a *nightly/main* vLLM (Qwen3_5ForConditionalGeneration):
#   uv pip install vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
#
# Env overrides: PORT, SERVED_NAME, MAX_MODEL_LEN, GPU_UTIL, ENFORCE_EAGER,
#                REASONING_PARSER (qwen3 | none), MAX_IMAGES_PER_PROMPT
set -euo pipefail
MODEL="${1:-/home/cyf/models/Qwen3.5-9B}"
NAME="${SERVED_NAME:-qwen3.5-9b}"
PORT="${PORT:-8001}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"        # images cost tokens; 4k fits one 1024px image
GPU_UTIL="${GPU_UTIL:-0.95}"
ENFORCE_EAGER="${ENFORCE_EAGER:-1}"           # 1 = save 1-2 GiB of CUDA graphs on a 24 GB card
REASONING_PARSER="${REASONING_PARSER:-qwen3}" # splits thinking into reasoning_content
MAX_IMAGES="${MAX_IMAGES_PER_PROMPT:-1}"

ARGS=(--served-model-name "${NAME}" --host 0.0.0.0 --port "${PORT}"
      --max-model-len "${MAX_MODEL_LEN}" --gpu-memory-utilization "${GPU_UTIL}"
      --limit-mm-per-prompt "image=${MAX_IMAGES}" --dtype bfloat16)
[[ "${ENFORCE_EAGER}" == "1" ]] && ARGS+=(--enforce-eager)
[[ "${REASONING_PARSER}" != "none" ]] && ARGS+=(--reasoning-parser "${REASONING_PARSER}")

echo "[vllm] serving ${MODEL} as ${NAME} on 0.0.0.0:${PORT}"
echo "[vllm] vllm=$(vllm --version 2>/dev/null || echo '?') max_model_len=${MAX_MODEL_LEN} gpu_util=${GPU_UTIL} eager=${ENFORCE_EAGER} parser=${REASONING_PARSER}"
exec vllm serve "${MODEL}" "${ARGS[@]}"

# After it starts, verify from the laptop:
#   curl http://SERVER:8001/v1/models
#   python3 scripts/semantic3d/vlm_probe.py --query "human mold" \
#       --map /tmp/vslam_map/map --image-id 23
