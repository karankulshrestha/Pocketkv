#!/usr/bin/env bash
# First run on a rented Linux GPU. Everything it downloads stays inside this folder.
# usage: bash scripts/gpu_check.sh [context]     results: runs/gpu-check/
set -euo pipefail
cd "$(dirname "$0")/.."
CONTEXT=${1:-32768}
MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
OUT=runs/gpu-check
mkdir -p "$OUT" .cache/kv
export HF_HOME="$PWD/.cache/huggingface" UV_CACHE_DIR="$PWD/.cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
exec > >(tee -a "$OUT/log.txt") 2>&1
step() { echo; echo "=== $(date +%T) $*"; }

step hardware
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
df -h .
step install
if [ ! -x .venv/bin/python ]; then
    [ -x .cache/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$PWD/.cache/bin" sh
    .cache/bin/uv venv --python 3.12 .venv
fi
.cache/bin/uv pip install -q --python .venv/bin/python torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.cache/bin/uv pip install -q --python .venv/bin/python -c constraints.txt -e ".[test]"
PY=.venv/bin/python
step doctor
$PY -m pocketkv doctor --cache-dir .cache/kv
step "CPU tests"
CUDA_VISIBLE_DEVICES="" $PY -m pytest -q -m "not gpu"
step "GPU tests with Qwen2.5-1.5B"
$PY -m pytest -q -m gpu
step "download $MODEL"
$PY -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], allow_patterns=['*.json', '*.safetensors', '*.txt'])" "$MODEL"
step "compare pickers at $CONTEXT tokens"
$PY -m analysis.compare_pickers --model "$MODEL" --context "$CONTEXT" --jobs vt1 niah_multikey1 \
    --cache-dir .cache/kv --out "$OUT/pickers-$CONTEXT.jsonl"
step "SSD decoding must match GPU decoding"
$PY -m pocketkv.store.bench --model "$MODEL" --context 8192 --steps 16 --configs vram ondemand \
    --kv-path "$PWD/.cache/kv/bench-$$.bin" --out "$OUT/bench-8k.json"
step "ALL PASSED, copy $OUT off this machine before stopping it"
