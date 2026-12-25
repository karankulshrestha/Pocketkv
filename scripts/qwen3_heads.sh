#!/usr/bin/env bash
# Record Qwen3-4B selection traces, time its decode layers and train the lookahead heads.
# The only GPU step of the trained-head plan; the simulator referee then runs on CPU.
# Prompts: synthetic RULER tasks over Gutenberg books plus real LongBench v2 material.
# usage: nohup bash scripts/qwen3_heads.sh > heads.log 2>&1 &      results: heads-qwen3.tgz
# The model is passed to every step, and training refuses traces from more than one model.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_PROGRESS_BARS=1
MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
FLAGS=${FLAGS:---load-in-4bit}
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}
CONTEXTS=${CONTEXTS:-16384 32768 65536 131072}  # 245760 also fits Qwen3-4B; 262144 is its limit
SAMPLES=${SAMPLES:-8}  # synthetic prompts per task and context (needle, multi-key, variable tracking)
LB_SAMPLES=${LB_SAMPLES:-8}  # real LongBench v2 prompts per context (documents, code, dialogue, tables)
BOOKS=${BOOKS:-haystack}  # folder of Gutenberg pg*.txt files
LB=${LB:-.cache/longbench/data.json}  # downloaded if missing; kept out of the results archive
OUT=${OUT:-runs/heads-qwen3}
mkdir -p "$OUT"
step() { echo; echo "=== $(date +%T) $*"; }

step "books"
$PY - "$BOOKS" "$OUT/books.txt" <<'EOF'
import glob, re, sys
src, dst = sys.argv[1], sys.argv[2]
parts = []
for f in sorted(glob.glob(f"{src}/pg*.txt")):
    t = open(f, encoding="utf-8", errors="ignore").read()
    m = re.search(r"\*\*\* ?START OF.*?\*\*\*(.*)\*\*\* ?END OF", t, re.S)
    parts.append((m.group(1) if m else t).strip())
if not any(parts):
    raise SystemExit(f"no pg*.txt books in {src}; set BOOKS")
open(dst, "w", encoding="utf-8").write("\n\n".join(parts))
print("books.txt words:", sum(len(p.split()) for p in parts))
EOF

if [ ! -s "$LB" ]; then
    step "download LongBench v2 (465 MB, Apache-2.0)"
    $PY -c "import sys; from huggingface_hub import hf_hub_download; \
hf_hub_download('THUDM/LongBench-v2', 'data.json', repo_type='dataset', local_dir=sys.argv[1])" "$(dirname "$LB")"
fi

step "traces: $MODEL $FLAGS, contexts $CONTEXTS, $SAMPLES per task + $LB_SAMPLES real per context"
rm -f "$OUT"/natural/*.npz "$OUT"/natural/results.jsonl  # never mix with an earlier run
$PY -m pocketkv.trace.record --model "$MODEL" $FLAGS --attn sparse --record --steps 64 \
    --contexts $CONTEXTS --samples "$SAMPLES" --tasks niah_single niah_multikey vt \
    --haystack-file "$OUT/books.txt" --longbench "$LB" --longbench-samples "$LB_SAMPLES" --out "$OUT/natural"

step "decode timeline for the simulator"
$PY -m pocketkv.trace.profile --model "$MODEL" $FLAGS --batches 1 --contexts $CONTEXTS --attn sparse \
    --max-kv-gb 40 --out "$OUT/profile.json"

step "train heads (CPU is enough)"
$PY -m pocketkv.predict.train --traces "$OUT/natural" --out "$OUT/predictors.json" --budget 512 --epochs 8

tar czf heads-qwen3.tgz "$OUT"
step "DONE, download $PWD/heads-qwen3.tgz"
