"""Summarize compare_pickers output: python -m analysis.summarize_pickers FILE.jsonl ...

right     prompts with every expected answer, out of the scored prompts
agree     share of next tokens that match full attention on text prompts
same      verified answers with exactly the full-attention tokens
kept      draft tokens accepted per check. Low values mean slow decoding from SSD
peak_gib  highest PyTorch allocation in that process, including any earlier modes in it
"""
import json
import sys
from collections import defaultdict


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["context"], "4bit" if row["load_in_4bit"] else row["dtype"].removeprefix("torch."), row["mode"]].append(row)
    yield "context", "weights", "mode", "prompts", "right", "agree", "blocks", "same", "kept", "tok/s", "peak_gib"
    for (context, weights, mode), group in groups.items():
        def mean(key, digits):
            values = [r[key] for r in group if r.get(key) is not None]
            return f"{sum(values) / len(values):.{digits}f}" if values else "-"
        scores = [r["score"] for r in group if "score" in r]
        checks = sum(r.get("checks", 0) for r in group)
        yield (context, weights, mode, len(group),
               f"{sum(s == 1 for s in scores)}/{len(scores)}" if scores else "-",
               mean("agree", 3), mean("blocks", 0),
               f"{sum(r['same_as_dense'] for r in group)}/{len(group)}" if mode == "verify" else "-",
               f"{sum(r['accepted'] for r in group) / checks:.1f}" if checks else "-",
               mean("tokens_per_s", 1),
               f"{max(r.get('peak_mib', 0) for r in group) / 1024:.1f}")


def main(paths):
    rows = [json.loads(line) for path in paths for line in open(path) if line.strip()]
    for line in summarize(rows):
        print("  ".join(f"{str(cell):>{width}}" for cell, width in zip(line, (7, 8, 15, 7, 6, 6, 6, 5, 5, 6, 8))))


if __name__ == "__main__":
    main(sys.argv[1:])
