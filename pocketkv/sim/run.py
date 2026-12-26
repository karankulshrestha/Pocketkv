"""Phase 2 sweep: every policy x regime, then the go / no-go comparison.

Regimes = context (from the traces) x batch x cache quota x SSD profile.
Go (plan): adaptive cuts exposed stall by >= 20% vs the single best static
(tap, budget) chosen once across all regimes, in at least two regimes.

  python -m pocketkv.sim.run --traces ~/pocketkv_traces/natural \
      --profile ~/pocketkv_traces/profile_q15b.json \
      --ssd-cool ~/pocketkv_traces/ssd_profile_windows_cool.json \
      --ssd-hot ~/pocketkv_traces/ssd_profile_windows_hot.json --out ~/pocketkv_traces/sim

With --heads (one or more files from pocketkv.predict.train) the trained heads join as
head:dM sources (d = the file's --min-depth), replayed only on the traces the heads held
out, and the summary adds each head version vs the same tap untrained and vs adaptive.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

from pocketkv.sim.policies import Adaptive, Static, adaptive_options, static_options
from pocketkv.sim.simulator import SSDModel, Source, Timeline, Trace, simulate

TRACES: dict[int, list[Trace]] = {}  # context -> traces (inherited by forked workers)
HEAD_TAPS: list[str] = []  # issue taps of the loaded heads files
HEAD_MULTS = (1.0, 1.5)  # 2x over-fetch was a head's best budget only in a few 8192-token-quota regimes


def held_out(meta: dict) -> list[str]:
    """Trace file names the heads did not train on (repeats pocketkv.predict.train.split)."""
    if "eval_traces" in meta:
        return list(meta["eval_traces"])
    names, h = meta["source_traces"], 0.2
    order = np.random.default_rng(meta.get("seed", 0)).permutation(len(names))
    return [names[i] for i in order[:max(1, int(round(len(names) * h)))]]


def ssd_variants(cool: SSDModel, hot: SSDModel, native: SSDModel) -> dict[str, tuple[SSDModel, SSDModel | None]]:
    """name -> (model, model after the mid-run switch or None)."""
    return {
        "cool": (cool, None),  # measured (Python, overlapped): laptop NVMe right after a write burst
        "hot": (hot, None),  # measured (Python, overlapped): same NVMe thermally throttled
        "native": (native, None),  # measured (diskspd): native issue path, drive warm
        "cool->hot": (replace(cool, name="cool->hot"), hot),  # throttling starts mid-run
        "remote-like": (cool.scaled("remote-like", a=2.0), None),  # +1 network round trip (MFlashKV Table 1)
        "sata-like": (SSDModel(a_us=150.0, b_us=30.0, name="sata-like"), None),
    }


def policy_specs() -> list[tuple]:
    specs = [("static", None), ("adaptive", None)]
    specs += [("static", s) for s in static_options()]
    specs += [("static", Source("prev", t)) for t in ("1A", "2A", "4A")]
    specs += [("static", Source("oracle", t)) for t in ("2M", "4A")]
    specs += [("static", Source("head", tap, m)) for tap in HEAD_TAPS for m in HEAD_MULTS]
    if HEAD_TAPS:
        specs.append(("adaptive+heads", None))
    return specs


def make_policy(spec):
    kind, src = spec
    if kind == "adaptive+heads":  # adaptive picks when and how much; trained heads are among its options
        heads = [Source("head", tap, m) for tap in HEAD_TAPS for m in HEAD_MULTS]
        return Adaptive(options=adaptive_options() + heads, name="adaptive+heads")
    return Adaptive() if kind == "adaptive" else Static(src)


def run_job(job):
    ctx, batch, group, quota, (ssd, after), prof, spec = job
    traces = TRACES[ctx][group * batch:(group + 1) * batch]
    pol = make_policy(spec)
    res = simulate(traces, Timeline.from_profile(prof, batch, ctx), ssd, quota, pol, ssd_after=after)
    return dict(context=ctx, batch=batch, group=group, quota=quota, ssd=ssd.name, policy=pol.name, **res)


def summarize(rows: list[dict]) -> str:
    agg = defaultdict(list)
    for r in rows:
        agg[(r["context"], r["batch"], r["quota"], r["ssd"], r["policy"])].append(r)
    mean = {key: {m: float(np.mean([x[m] for x in v])) for m in ("stall_us", "reads", "corrective",
                                                                    "tokens_per_s", "step_us")}
            for key, v in agg.items()}
    regimes = sorted({key[:4] for key in mean})
    # "never prefetch" is a static choice too: under saturation it beats every prefetch setting
    static = sorted({key[4] for key in mean if key[4].startswith("tap:")}) + ["on-demand"]
    prev = sorted({key[4] for key in mean if key[4].startswith("prev:")})

    def st(reg, p):
        return mean[reg + (p,)]["stall_us"]

    # single best static, chosen once across all regimes (stall normalized by on-demand)
    norm = {p: np.mean([st(r, p) / max(st(r, "on-demand"), 1e-9) for r in regimes]) for p in static}
    global_best = min(norm, key=norm.get)
    lines = [f"Single best static option across regimes: {global_best}", "",
             "| ctx | batch | quota | ssd | on-demand | prev-best | static-best (regime) | "
             f"{global_best} | adaptive | oracle | adaptive vs {global_best} | adaptive vs regime-best |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    wins = 0
    for reg in regimes:
        sb = min(static, key=lambda p: st(reg, p))
        pb = min(prev, key=lambda p: st(reg, p))
        ad, gb, rb = st(reg, "adaptive"), st(reg, global_best), st(reg, sb)
        orc = min(st(reg, "oracle:2M"), st(reg, "oracle:4A"))
        vs_g = 1 - ad / gb if gb > 0 else 0.0
        vs_r = 1 - ad / rb if rb > 0 else 0.0
        wins += vs_g >= 0.20
        ms = lambda x: f"{x / 1e3:.2f}"  # noqa: E731
        lines.append(f"| {reg[0]} | {reg[1]} | {reg[2]} | {reg[3]} | {ms(st(reg, 'on-demand'))} | "
                     f"{ms(st(reg, pb))} ({pb}) | {ms(rb)} ({sb}) | {ms(gb)} | {ms(ad)} | {ms(orc)} | "
                     f"{vs_g:+.0%} | {vs_r:+.0%} |")
    verdict = "GO" if wins >= 2 else "NO-GO"
    ad_all = np.array([st(r, "adaptive") for r in regimes])
    rb_all = np.array([min(st(r, p) for p in static) for r in regimes])
    gb_all = np.array([st(r, global_best) for r in regimes])
    orc_all = np.array([min(st(r, "oracle:2M"), st(r, "oracle:4A")) for r in regimes])
    od_all = np.array([st(r, "on-demand") for r in regimes])
    lines += ["", "Exposed stall in ms per decode step (lower is better).",
              f"Regimes where adaptive beats the single best static by >= 20%: {wins} / {len(regimes)} -> {verdict}",
              f"Regimes where adaptive is worse than the regime-best static: {(ad_all > rb_all * 1.02).sum()} / "
              f"{len(regimes)}",
              f"Mean stall (ms): on-demand {od_all.mean() / 1e3:.1f}, {global_best} {gb_all.mean() / 1e3:.1f}, "
              f"regime-best static {rb_all.mean() / 1e3:.1f}, adaptive {ad_all.mean() / 1e3:.1f}, "
              f"oracle {orc_all.mean() / 1e3:.1f}",
              f"Oracle stall / on-demand stall (share of stall no prefetch timing can remove): "
              f"{np.median(orc_all / np.maximum(od_all, 1e-9)):.0%} median"]
    heads = sorted({key[4] for key in mean if key[4].startswith("head:")})
    if heads:
        versions = sorted({h.split(":")[1].split("x")[0] for h in heads})  # issue taps, e.g. 1M, 2M
        best = lambda reg, kind, v: min(st(reg, p) for p in mean_names if p.startswith(f"{kind}:{v}x"))  # noqa: E731
        mean_names = sorted({key[4] for key in mean})
        cols = [f"{kind}:{v} best" for v in versions for kind in ("tap", "head")]
        lines += ["", "Trained heads vs the same tap untrained (best budget of each) and vs adaptive, "
                  "stall ms per step. head:dM reads taps d+ layers back and issues at dM.", "",
                  "| ctx | batch | quota | ssd | adaptive | " + " | ".join(cols) + " | best head vs adaptive |",
                  "|---|---|---|---|---|" + "---|" * len(cols) + "---|"]
        beat = {v: 0 for v in versions}
        for reg in regimes:
            ad = st(reg, "adaptive")
            vals = [best(reg, kind, v) for v in versions for kind in ("tap", "head")]
            hb = min(best(reg, "head", v) for v in versions)
            for v in versions:
                beat[v] += best(reg, "head", v) < ad
            vs = 1 - hb / ad if ad > 0 else 0.0
            lines.append(f"| {reg[0]} | {reg[1]} | {reg[2]} | {reg[3]} | {ad / 1e3:.2f} | "
                         + " | ".join(f"{x / 1e3:.2f}" for x in vals) + f" | {vs:+.0%} |")
        lines += ["", f"Mean stall (ms): adaptive {ad_all.mean() / 1e3:.1f}, on-demand {od_all.mean() / 1e3:.1f}, "
                  f"oracle {orc_all.mean() / 1e3:.1f}"]
        if any(key[4] == "adaptive+heads" for key in mean):
            ah = np.array([st(r, "adaptive+heads") for r in regimes])
            lines.append(f"adaptive+heads (adaptive choosing among taps and heads): mean stall {ah.mean() / 1e3:.1f} ms; "
                         f"beats adaptive in {(ah < ad_all).sum()} / {len(regimes)} regimes, "
                         f"worse by >2% in {(ah > ad_all * 1.02).sum()}")
        for v in versions:
            hm = np.mean([best(r, "head", v) for r in regimes]) / 1e3
            tm = np.mean([best(r, "tap", v) for r in regimes]) / 1e3
            lines.append(f"head:{v}: mean stall {hm:.1f} ms (untrained tap:{v} {tm:.1f}); "
                         f"beats adaptive in {beat[v]} / {len(regimes)} regimes")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = os.environ.get("POCKETKV_TRACES") or "~/pocketkv_traces"
    ap.add_argument("--traces", default=os.path.join(root, "natural"))
    ap.add_argument("--profile", default=os.path.join(root, "profile_q15b.json"))
    ap.add_argument("--ssd-cool", default=os.path.join(root, "ssd_profile_windows_cool.json"),
                    help="ssd_profile JSON measured with a cool SSD")
    ap.add_argument("--ssd-hot", default=os.path.join(root, "ssd_profile_windows_hot.json"),
                    help="ssd_profile JSON measured with a throttled SSD")
    # diskspd 2026-12-15, 16 KiB random reads, caching off: QD1 median 191 us; 130K IOPS at 4x32 outstanding
    ap.add_argument("--native-a-us", type=float, default=183.0, help="native fixed batch latency (us)")
    ap.add_argument("--native-b-us", type=float, default=7.7, help="native device time per 16 KiB read (us)")
    ap.add_argument("--out", default=os.path.join(root, "sim"))
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8])
    ap.add_argument("--quotas", nargs="+", type=int, default=[2560, 4096, 8192],
                    help="GPU cache tokens per request per layer")
    ap.add_argument("--max-groups", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1, help="use one CPU worker by default")
    ap.add_argument("--summarize-only", action="store_true", help="re-score <out>/sim_rows.json, no simulation")
    ap.add_argument("--heads", nargs="+", help="trained heads JSON files (one per --min-depth); "
                    "replays only the traces they held out")
    args = ap.parse_args(argv)
    out = os.path.expanduser(args.out)
    if args.summarize_only:
        text = summarize(json.load(open(os.path.join(out, "sim_rows.json"))))
        open(os.path.join(out, "summary.md"), "w").write(text + "\n")
        print(text)
        return

    TRACES.clear()
    HEAD_TAPS.clear()
    paths = sorted(glob.glob(os.path.join(os.path.expanduser(args.traces), "*.npz")))
    if args.heads:
        from pocketkv.sim.heads import load_heads
        metas = [load_heads(os.path.expanduser(h))[1] for h in args.heads]
        sets = [set(held_out(m)) for m in metas]
        if any(s != sets[0] for s in sets):
            ap.error("the heads files held out different traces; train them with the same --seed and --holdout")
        keep = sets[0]
        missing = keep - {os.path.basename(f) for f in paths}
        if missing:
            ap.error(f"held-out traces missing from {args.traces}: {sorted(missing)}")
        paths = [f for f in paths if os.path.basename(f) in keep]
        print(f"heads for {metas[0].get('model')}: replaying {len(paths)} held-out traces", flush=True)
    for f in paths:
        ctx = int(os.path.basename(f).rsplit("_", 2)[1])
        TRACES.setdefault(ctx, []).append(Trace.load(f))
    if not TRACES:
        ap.error("no .npz traces found, check --traces or POCKETKV_TRACES")
    prof = os.path.expanduser(args.profile)
    models = {t.model for trs in TRACES.values() for t in trs} | {json.load(open(prof)).get("model", "")}
    if len(models - {""}) > 1:
        ap.error(f"traces and profile come from different models: {sorted(models)}")
    if args.heads:
        from pocketkv.sim.heads import attach
        top_k = max(t.own_rank.shape[-1] for trs in TRACES.values() for t in trs)
        flat = [t for trs in TRACES.values() for t in trs]
        pool = get_context("fork").Pool(args.workers) if args.workers > 1 and os.name != "nt" else None
        try:
            for h in args.heads:
                HEAD_TAPS.append(attach(flat, os.path.expanduser(h), keep=int(round(max(HEAD_MULTS) * top_k)),
                                        pool=pool))
                print(f"scored {len(flat)} traces with {h} (issues at {HEAD_TAPS[-1]})", flush=True)
        finally:
            if pool is not None:
                pool.close()
    cool = SSDModel.fit(os.path.expanduser(args.ssd_cool), name="cool")
    hot = SSDModel.fit(os.path.expanduser(args.ssd_hot), name="hot")
    native = SSDModel(a_us=args.native_a_us, b_us=args.native_b_us, name="native")
    ssds = ssd_variants(cool, hot, native)
    print("SSD models (a_us, b_us):", {k: (round(v[0].a_us, 1), round(v[0].b_us, 2)) for k, v in ssds.items()})
    jobs = []
    for ctx, trs in sorted(TRACES.items()):
        for b in args.batches:
            for g in range(min(args.max_groups, len(trs) // b)):
                for q in args.quotas:
                    for ssd in ssds.values():
                        jobs += [(ctx, b, g, q, ssd, prof, spec) for spec in policy_specs()]
    print(f"{len(jobs)} simulations on {args.workers} workers", flush=True)
    if not jobs:
        ap.error("no matching trace batches, check --traces and --batches")
    if args.workers == 1:
        rows = [run_job(job) for job in jobs]
    elif os.name == "nt" or args.workers < 1:
        ap.error("use --workers 1 on Windows or a positive worker count on Linux")
    else:
        with get_context("fork").Pool(args.workers) as pool:
            rows = pool.map(run_job, jobs, chunksize=4)
    os.makedirs(out, exist_ok=True)
    json.dump(rows, open(os.path.join(out, "sim_rows.json"), "w"))
    text = summarize(rows)
    open(os.path.join(out, "summary.md"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
