"""Trained heads as a simulator source: numpy scoring, holdout, timing, model checks."""
import numpy as np
import pytest

from pocketkv.predict.model import BlockHead, build_samples, save_predictors
from pocketkv.predict.train import split
from pocketkv.sim.heads import attach, head_rank, load_heads
from pocketkv.sim.run import held_out
from pocketkv.sim.simulator import SSDModel, Source, Timeline, Trace, simulate
from tests.test_predict import synthetic_trace
from tests.test_simulator import _timeline, _trace, L, K

torch = pytest.importorskip("torch")


def _heads_file(tmp_path, model="m"):
    tr = synthetic_trace()
    heads = {1: BlockHead(build_samples([tr], 1, 512)[0].n_features), 2: BlockHead(19)}
    path = tmp_path / "heads.json"
    save_predictors(heads, str(path), dict(model=model, budget=512, taps=tr["taps"]))
    return path, heads, tr


def test_numpy_scores_match_torch(tmp_path):
    path, heads, tr = _heads_file(tmp_path)
    linears, _ = load_heads(str(path))
    s = build_samples([tr], 1, 512)[0]
    ref = heads[1].predict_topk(s.feats, s.ids, 8)
    got = head_rank(tr["pred"], linears, 512, 8)[0, 1]
    assert got.tolist() == ref.tolist()
    assert (head_rank(tr["pred"], linears, 512, 8)[:, 0] == -1).all()  # no head for layer 0


def test_held_out_repeats_training_split():
    names = [f"t{i}.npz" for i in range(12)]
    _, ev = split([dict(n=n) for n in names], 0.2, 0)
    assert held_out(dict(source_traces=names, seed=0)) == [t["n"] for t in ev]
    assert held_out(dict(eval_traces=["a.npz"])) == ["a.npz"]


def test_attach_rejects_other_model(tmp_path):
    path, _, _ = _heads_file(tmp_path, model="Qwen/Qwen3-4B-Instruct-2507")
    tr = _trace(True)
    tr.model, tr.name = "Qwen/Qwen2.5-1.5B-Instruct", "x.npz"
    with pytest.raises(ValueError, match="recorded on"):
        attach([tr], str(path), keep=K)


def test_head_source_issues_at_1m_and_skips_layer_0():
    tr = _trace(True)
    tr.head_rank = {"1M": tr.own_rank.copy()}  # a perfect head
    ssd = SSDModel(a_us=80.0, b_us=10.0, sync_us=30.0, h2d_us=0.0)
    head = simulate([tr], _timeline(), ssd, 4096, _static(Source("head", "1M")))
    tap = simulate([tr], _timeline(), ssd, 4096, _static(Source("tap", "1M")))
    assert head["stall_us"] == pytest.approx(tap["stall_us"])  # same blocks, same issue time
    assert head["corrective"] == K  # only layer 0 reads on demand


def _static(src):
    from pocketkv.sim.policies import Static
    return Static(src)


def test_deeper_head_issues_earlier_and_skips_shallow_layers():
    tr = _trace(True)
    tr.head_rank = {"2M": tr.own_rank.copy()}
    ssd = SSDModel(a_us=80.0, b_us=10.0, sync_us=30.0, h2d_us=0.0)
    r = simulate([tr], _timeline(), ssd, 4096, _static(Source("head", "2M")))
    assert r["corrective"] == 2 * K  # layers 0 and 1 have nothing two layers back


def test_mask_taps_hides_shallow_taps_and_heads_record_issue_tap(tmp_path):
    from pocketkv.predict.model import mask_taps
    from pocketkv.sim.heads import issue_tap
    tr = synthetic_trace()
    masked = mask_taps(tr["pred"], tr["taps"], 2)
    assert (masked[:, :, :2] == -1).all()
    assert (masked[:, :, 2:] == tr["pred"][:, :, 2:]).all()
    assert mask_taps(tr["pred"], tr["taps"], 1) is tr["pred"]
    assert issue_tap({"min_depth": 3}) == "3M"
    assert issue_tap({}) == "1M"


def test_attach_two_depths_side_by_side(tmp_path):
    path, _, _ = _heads_file(tmp_path)
    import json
    deep = tmp_path / "deep.json"
    payload = json.loads(path.read_text())
    payload["meta"]["min_depth"] = 2
    deep.write_text(json.dumps(payload))
    tr = _trace(True)
    tr.model, tr.name = "m", "x.npz"
    assert attach([tr], str(path), keep=K) == "1M"
    assert attach([tr], str(deep), keep=K) == "2M"
    assert set(tr.head_rank) == {"1M", "2M"}
    with pytest.raises(ValueError, match="two heads files"):
        attach([tr], str(path), keep=K)


def test_adaptive_with_a_perfect_head_option_learns_to_use_it():
    from pocketkv.sim.policies import Adaptive, adaptive_options
    tr = _trace(False)  # every tap is wrong, so plain adaptive cannot help
    tr.head_rank = {"2M": tr.own_rank.copy()}  # but the head is perfect
    ssd = SSDModel(a_us=80.0, b_us=10.0, sync_us=30.0, h2d_us=0.0)
    plain = simulate([tr], _timeline(), ssd, 4096, Adaptive())
    both = simulate([tr], _timeline(), ssd, 4096, Adaptive(adaptive_options() + [Source("head", "2M")]))
    assert both["stall_us"] < 0.6 * plain["stall_us"]
