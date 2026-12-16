#!/usr/bin/env bash
# Phase 1: tests, natural-text accuracy (dense vs sparse) and selection traces.
# Run from WSL:  bash scripts/phase1_traces.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_PROGRESS_BARS=1

T=${POCKETKV_TRACES:-"$HOME/pocketkv_traces"}
BOOKS=$T/haystack/books.txt
if [ ! -s "$BOOKS" ]; then
  python - "$T/haystack" "$BOOKS" <<'EOF'
import glob, re, sys
src, dst = sys.argv[1], sys.argv[2]
parts = []
for f in sorted(glob.glob(f"{src}/pg*.txt")):
    t = open(f, encoding="utf-8", errors="ignore").read()
    m = re.search(r"\*\*\* ?START OF.*?\*\*\*(.*)\*\*\* ?END OF", t, re.S)
    parts.append((m.group(1) if m else t).strip())
if not any(parts):
    raise SystemExit(f"Place a nonempty books.txt or pg*.txt file in {src} before recording traces.")
with open(dst, "w", encoding="utf-8") as out:
    out.write("\n\n".join(parts))
print("books.txt words:", sum(len(p.split()) for p in parts))
EOF
fi

python -m pytest -q tests/

OUT=$T/natural
args=(--contexts 16384 30720 --samples 4 --tasks niah_single niah_multikey vt
      --haystack-file "$BOOKS" --out "$OUT")
python -m pocketkv.trace.record --attn dense "${args[@]}"
python -m pocketkv.trace.record --attn sparse --record --steps 64 "${args[@]}"
python -m pocketkv.trace.analyze "$OUT" --plot
