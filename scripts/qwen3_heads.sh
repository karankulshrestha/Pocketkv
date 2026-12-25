#!/usr/bin/env bash
# Record Qwen3-4B selection traces, time its decode layers and train the lookahead heads.
# The only GPU step of the trained-head plan; the simulator referee then runs on CPU.
# usage: nohup bash scripts/qwen3_heads.sh > heads.log 2>&1 &      results: heads-qwen3.tgz
# The model is passed to every step, and training refuses traces from more than one model.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_PROGRESS_BARS=1
MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
FLAGS=${FLAGS:---load-in-4bit}
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}
CONTEXTS=${CONTEXTS:-16384}
SAMPLES=${SAMPLES:-8}  # per task: 24 traces at one context, 5 held out
BOOKS=${BOOKS:-haystack}  # folder of Gutenberg pg*.txt files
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

step "traces: $MODEL $FLAGS, contexts $CONTEXTS, $SAMPLES samples per task"
rm -f "$OUT"/natural/*.npz "$OUT"/natural/results.jsonl  # never mix with an earlier run
$PY -m pocketkv.trace.record --model "$MODEL" $FLAGS --attn sparse --record --steps 64 \
    --contexts $CONTEXTS --samples "$SAMPLES" --tasks niah_single niah_multikey vt \
    --haystack-file "$OUT/books.txt" --out "$OUT/natural"

step "decode timeline for the simulator"
$PY -m pocketkv.trace.profile --model "$MODEL" $FLAGS --batches 1 --contexts $CONTEXTS --attn sparse \
    --max-kv-gb 40 --out "$OUT/profile.json"

step "train heads (CPU is enough)"
$PY -m pocketkv.predict.train --traces "$OUT/natural" --out "$OUT/predictors.json" --budget 512 --epochs 8

tar czf heads-qwen3.tgz "$OUT"
step "DONE, download $PWD/heads-qwen3.tgz"
