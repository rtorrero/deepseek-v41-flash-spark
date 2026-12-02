#!/bin/sh
# DeepSeek-V4.1-Flash-1017 with the STQ-1.75bpw pack, all on the 4x V100 (docs/stq-sm70.md).
# Usage: scripts/run-stq-sm70.sh <log file> [engine args, e.g. --chat --prompt "..."]
LOG=$1; shift
docker run --rm --name dsv41-stq --gpus all --ulimit memlock=-1 --user $(id -u):$(id -g) -e HOME=/tmp \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e TORCH_EXTENSIONS_DIR=/torch-ext -e TRITON_CACHE_DIR=/triton-cache \
  -v /mnt/12tb/dsv41-sm70/scratch/torch_ext:/torch-ext -v /mnt/12tb/dsv41-sm70/scratch/triton:/triton-cache \
  -v /home/rtorrero/Workspace/dsv41-sm70:/work -w /work \
  -v /mnt/12tb/models/DeepSeek-V4.1-Flash-1017:/mnt/12tb/models/DeepSeek-V4.1-Flash-1017:ro \
  -v /mnt/12tb/dsv41-loop/stq-1.75bpw:/mnt/12tb/dsv41-loop/stq-1.75bpw:ro \
  -v /home/rtorrero/models/DeepSeek-V4.1-Flash-1017-engram:/home/rtorrero/models/DeepSeek-V4.1-Flash-1017-engram:ro \
  -v /mnt/12tb/dsv41-loop/kit:/mnt/12tb/dsv41-loop/kit:ro \
  --entrypoint python3 geesegeesegeese/sglang-v100:v100-qwen38-flash-next-v4 \
  engine/sm70_engine.py --model-dir /mnt/12tb/models/DeepSeek-V4.1-Flash-1017 \
  --stq-pack /mnt/12tb/dsv41-loop/stq-1.75bpw --layer-split 11,10,10,9 "$@" > $LOG 2>&1
echo "FIN $?" >> $LOG
