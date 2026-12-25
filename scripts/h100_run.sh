#!/usr/bin/env bash
# Four-hour plan for one large GPU: does Qwen3-4B keep its full-attention answers at long context?
# usage: nohup bash scripts/h100_run.sh > run.log 2>&1 &     results: results.tgz
# Finished rows are kept, so run the same command again after an interruption.
# HOURS is the time you have left. The other settings exist for a dry run on a tiny model.
set -uo pipefail
cd "$(dirname "$0")/.."
HOURS=${HOURS:-4}
export MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
PY=${PY:-.venv/bin/python}
FLAGS=${FLAGS:---load-in-4bit}
SMALL=${SMALL:-32768} MID=${MID:-65536} BIG=${BIG:-131072}
BOOKS=${BOOKS:-haystack}
OUT=${OUT:-runs/h100}
KV=.cache/kv
mkdir -p "$OUT" "$KV"
export HF_HOME=${HF_HOME:-$PWD/.cache/huggingface}

END=$((HOURS * 60 - 15))  # keep the last 15 minutes for copying results
left() { echo $((END - SECONDS / 60)); }
step() { echo; echo "=== $(date +%T) $* ($(left) min left)"; }
pack() {
    $PY -m analysis.summarize_pickers "$OUT"/*.jsonl > "$OUT/summary.txt" 2>&1
    tar czf results.tgz "$OUT" $([ -d runs/gpu-check ] && echo runs/gpu-check)
}

# compare CONTEXT STOP "JOBS" MODES...    STOP is the minute of the session at which it is cut off
compare() {
    local context=$1 stop=$2 jobs=$3 minutes code; shift 3
    minutes=$((stop - SECONDS / 60))
    [ "$minutes" -gt "$(left)" ] && minutes=$(left)
    if [ "$minutes" -lt 1 ]; then echo "SKIPPED, out of time: $context $jobs"; return; fi
    step "$context tokens: $jobs"
    timeout -k 30 "${minutes}m" $PY -m analysis.compare_pickers --model "$MODEL" $FLAGS --context "$context" \
        --steps 128 --jobs $jobs --modes "$@" --haystack "$BOOKS" --cache-dir "$KV" --out "$OUT/pickers-$context.jsonl"
    code=$?
    [ $code -eq 124 ] && echo "STOPPED at its time limit: $context $jobs"
    [ $code -ne 0 ] && [ $code -ne 124 ] && echo "FAILED with code $code: $context $jobs"
    rm -rf "$KV"/pocketkv-*  # a killed run leaves its temporary cache behind
    pack
}

if [ -z "${SKIP_CHECK:-}" ]; then
    ls "$BOOKS"/pg*.txt > /dev/null || { echo "FAILED: no books in $BOOKS"; exit 1; }
    if [ ! -e "$OUT/check-passed" ]; then
        step "machine check"
        timeout -k 30 45m bash scripts/gpu_check.sh || { echo "FAILED: machine check, see above"; exit 1; }
        touch "$OUT/check-passed"
    fi
    .cache/bin/uv pip install -q --python "$PY" -c constraints.txt -e ".[test,4bit]" || { echo "FAILED: 4-bit install"; exit 1; }
fi

# Small batches, because verified mode runs after the other modes of its batch.
ALL="dense quest:256 quest:512 adaptive:128 adaptive:256 oracle_max:256 oracle_mean:256 verify"
FEW="dense adaptive:256 verify"
S=$((SECONDS / 60))
compare "$SMALL" $((S + 75)) "vt1 niah_multikey1 text0" $ALL
compare "$BIG" $((S + 75)) "vt1 text0" $FEW  # early, so a memory problem shows up while there is time
compare "$SMALL" $((S + 75)) "vt2 vt3 vt4 niah_multikey2 text1" $ALL
compare "$SMALL" $((S + 75)) "vt5 vt6 vt7 niah_multikey3 text2" $ALL
compare "$SMALL" $((S + 75)) "vt8 vt9 vt10 niah_multikey4 niah_multikey5 text3 text4" $ALL
S=$((SECONDS / 60))
compare "$BIG" $((S + 90)) "vt2 niah_multikey1 text1" $FEW
compare "$BIG" $((S + 90)) "vt3 niah_multikey2 text2" $FEW
compare "$BIG" $((S + 90)) "vt4 vt5 niah_multikey3 text4" $FEW  # the text3 book is too short here
compare "$MID" "$END" "vt1 vt2 vt3 niah_multikey1 text0 text1" $FEW
step "DONE, download $PWD/results.tgz before the machine goes away"
cat "$OUT/summary.txt"
