#!/bin/sh
# DeepSeek-V4.1-Flash-1017 + STQ-1.75bpw on the 4x V100 behind the OpenAI-compatible server (server/app.py,
# engine/sm70_api.py), in the foreground: llama-swap starts it and stops it with `docker stop <name>`.
# Usage: scripts/serve-stq-sm70.sh <container name> <port> <served model name> [--loop ADAPTER_DIR] [--spec]
#                                  [--max-seq N] [--thinking on|off]
# --loop: looped depth with that adapter (e.g. .../adapters/r4bp-000200; docs/stq-sm70.md "The looped depth").
# --spec: DSpark, used only by greedy requests (temperature 0); it is off by default because it only pays off
#         on code (+44 %) and its experts take the memory a long context needs.
set -e
NAME=$1 PORT=$2 SERVED=$3
shift 3
LOOP="" SPEC=false MAX_SEQ=32768 THINKING=on
while [ $# -gt 0 ]; do
  case $1 in
    --loop) LOOP=$2; shift 2 ;;
    --spec) SPEC=true; shift ;;
    --max-seq) MAX_SEQ=$2; shift 2 ;;
    --thinking) THINKING=$2; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
REPO=$(cd "$(dirname "$0")/.." && pwd)
MODEL=${MODEL_DIR:-/mnt/12tb/models/DeepSeek-V4.1-Flash-1017}
PACK=${STQ_PACK:-/mnt/12tb/dsv41-loop/stq-1.75bpw}
ENGRAM=${ENGRAM_DIR:-/home/rtorrero/models/DeepSeek-V4.1-Flash-1017-engram}
KIT=${LOOP_KIT:-/mnt/12tb/dsv41-loop/kit}
SCRATCH=${SCRATCH:-/mnt/12tb/dsv41-sm70/scratch}
KW="{\"stq_pack\": \"$PACK\", \"layer_split\": \"11,10,10,9\", \"spec\": $SPEC"
[ -n "$LOOP" ] && KW="$KW, \"loop\": \"$LOOP\""
KW="$KW}"
docker rm -f "$NAME" >/dev/null 2>&1 || true
exec docker run --rm --name "$NAME" --gpus all --network host --ulimit memlock=-1 --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e TORCH_EXTENSIONS_DIR=/torch-ext -e TRITON_CACHE_DIR=/triton-cache \
  -v "$SCRATCH/torch_ext:/torch-ext" -v "$SCRATCH/triton:/triton-cache" \
  -v "$REPO:/work:ro" -w /work \
  -v "$MODEL:$MODEL:ro" -v "$PACK:$PACK:ro" -v "$ENGRAM:$ENGRAM:ro" -v "$KIT:$KIT:ro" \
  --entrypoint python3 geesegeesegeese/sglang-v100:v100-qwen38-flash-next-v4 \
  server/app.py --engine sm70 --host 127.0.0.1 --port "$PORT" --model-dir "$MODEL" \
  --served-model-name "$SERVED" --max-seq "$MAX_SEQ" --default-thinking "$THINKING" --engine-kwargs "$KW"
