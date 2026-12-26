#!/usr/bin/env bash
# One GPU session: record Qwen3-4B selection traces, train lookahead heads at three issue
# depths, replay them against adaptive in the simulator, and pack results smallest first.
# Prompts: synthetic RULER tasks over Gutenberg books plus real LongBench v2 material.
# usage: nohup bash scripts/qwen3_heads.sh > heads.log 2>&1 &
# Download in this order (each is complete on its own; the box disk is lost when it stops):
#   1. heads-qwen3-small.tgz   heads, profile, scores, simulator summary   (a few MB)
#   2. heads-qwen3-holdout.tgz the held-out traces the simulator replays    (~190 MB)
#   3. heads-qwen3-train.tgz   training traces, only needed to retrain      (~700 MB)
# SKIP_RECORD=1 reuses $OUT/natural (a CPU dry run of training, simulator and packing).
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_PROGRESS_BARS=1
MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
FLAGS=${FLAGS:---load-in-4bit}
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}
CONTEXTS=${CONTEXTS:-16384 32768 65536 131072}  # 245760 also fits Qwen3-4B; 262144 is its limit
SAMPLES=${SAMPLES:-8}  # synthetic prompts per task and context (needle, multi-key, variable tracking)
LB_SAMPLES=${LB_SAMPLES:-8}  # real LongBench v2 prompts per context (documents, code, dialogue, tables)
DEPTHS=${DEPTHS:-1 2 3}  # head versions: taps d+ layers back, issued at dM (1 = every tap, issued last)
HOLDOUT=${HOLDOUT:-0.2}
BOOKS=${BOOKS:-haystack}  # folder of Gutenberg pg*.txt files
LB=${LB:-.cache/longbench/data.json}  # downloaded if missing; kept out of the archives
SSD=${SSD:-analysis/results}  # laptop SSD profiles the simulator models
OUT=${OUT:-runs/heads-qwen3}
CPUS=$(nproc)
mkdir -p "$OUT"
step() { echo; echo "=== $(date +%T) $*"; }

if [ -z "${SKIP_RECORD:-}" ]; then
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
fi
echo "traces: $(ls "$OUT"/natural/*.npz | wc -l)"

step "train heads at depths $DEPTHS, in parallel on $CPUS CPUs"
n=$(echo $DEPTHS | wc -w)
pids=()
for d in $DEPTHS; do
    OMP_NUM_THREADS=$(( CPUS / n > 0 ? CPUS / n : 1 )) $PY -m pocketkv.predict.train --traces "$OUT/natural" \
        --out "$OUT/predictors-d$d.json" --min-depth "$d" --holdout "$HOLDOUT" --budget 512 --epochs 8 \
        > "$OUT/train-d$d.log" 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
for d in $DEPTHS; do tail -n 1 "$OUT/train-d$d.log"; done
cp "$OUT/predictors-d1.json" "$OUT/predictors.json" 2>/dev/null || true  # name the earlier runs used

small() {
    tar czf heads-qwen3-small.tgz "$OUT"/predictors*.json "$OUT"/train-d*.log "$OUT/profile.json" \
        "$OUT/natural/results.jsonl" $(ls "$OUT"/sim/summary.md "$OUT"/sim/sim_rows.json 2>/dev/null)
    sha256sum heads-qwen3-small.tgz
}
step "pack heads (download heads-qwen3-small.tgz now if time is short)"
small

step "simulator: heads vs adaptive on the held-out traces, batch 1"
heads=()
for d in $DEPTHS; do heads+=("$OUT/predictors-d$d.json"); done
if $PY -m pocketkv.sim.run --traces "$OUT/natural" --heads "${heads[@]}" --profile "$OUT/profile.json" \
        --ssd-cool "$SSD/ssd_profile_laptop_cool.json" --ssd-hot "$SSD/ssd_profile_laptop_hot.json" \
        --batches 1 --max-groups 99 --workers "$CPUS" --out "$OUT/sim" > "$OUT/sim.log" 2>&1; then
    tail -n 8 "$OUT/sim/summary.md"
else
    echo "FAILED: simulator, see $OUT/sim.log (heads and traces are still packed)"; tail -n 20 "$OUT/sim.log"
fi
small

step "pack traces"
$PY - "$OUT" <<'EOF'
import json, os, sys
out = sys.argv[1]
held = set(json.load(open(f"{out}/predictors-d1.json"))["meta"]["eval_traces"])
names = sorted(f for f in os.listdir(f"{out}/natural") if f.endswith(".npz"))
open(f"{out}/holdout.txt", "w").write("".join(f"{out}/natural/{f}\n" for f in names if f in held))
open(f"{out}/train.txt", "w").write("".join(f"{out}/natural/{f}\n" for f in names if f not in held))
print(len(held), "held out,", len(names) - len(held), "training")
EOF
tar czf heads-qwen3-holdout.tgz -T "$OUT/holdout.txt"
tar czf heads-qwen3-train.tgz -T "$OUT/train.txt"
sha256sum heads-qwen3-*.tgz | tee heads-qwen3.sha256
ls -la heads-qwen3-*.tgz
step "DONE: download small, then holdout, then train (sha256 in heads-qwen3.sha256)"
