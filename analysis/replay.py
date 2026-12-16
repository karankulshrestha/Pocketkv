"""Replay one recorded selection trace on CPU using local GPU and SSD profiles."""
import argparse
import json
import os
from pathlib import Path

from pocketkv.sim.policies import Adaptive, Static
from pocketkv.sim.simulator import SSDModel, Source, Timeline, Trace, simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("POCKETKV_TRACES") or "~/pocketkv_traces")
    parser.add_argument("--out", type=Path, default=Path("runs/replay.json"))
    args = parser.parse_args()
    root = args.root.expanduser()
    name = "niah_single_16384_0"
    try:
        trace = Trace.load(root / "natural" / (name + ".npz"))
        timeline = Timeline.from_profile(root / "profile_q15b.json", 1, 16384)
        ssd = SSDModel.fit(root / "ssd_profile_windows_cool.json")
    except FileNotFoundError as exc:
        parser.error(f"Missing {exc.filename}. See the trace recording section of README.md.")
    results = dict(trace=name, steps=len(trace.own) - 1, quota=4096, profile=timeline.label,
                   ssd=vars(ssd), policies={})
    for policy in (Static(None), Static(Source("tap", "1A")), Adaptive()):
        metrics = simulate([trace], timeline, ssd, 4096, policy)
        print(f"{policy.name:12s} {metrics['stall_us']/1000:.2f} ms simulated stall per step")
        results["policies"][policy.name] = metrics
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
