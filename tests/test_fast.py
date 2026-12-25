import pytest
import torch

from pocketkv.index.quest import BlockIndex, block_scores
from pocketkv.store.adaptive import AdaptivePrefetch
from pocketkv.store.fused import predictor_scores


@pytest.mark.parametrize("cost,expected", [(0.8, True), (1.15, False)])
def test_auto_uses_controls_and_rejects_unreliable_layers(cost, expected):
    policy = AdaptivePrefetch()
    policy.feedback(1, 1, 8)
    policy.feedback(2, 7, 8)
    assert not policy.allowed(1) and policy.allowed(2)
    for step in range(7):
        active = policy.start(step)
        policy.finish(step, active, cost if active else 1.0)
    assert policy.enabled is expected and policy.used == 3
    assert policy.start(7) is expected
    assert not policy.start(8)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_scores_match_reference():
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("fused prediction requires native BF16")
    pytest.importorskip("cuda.bindings")
    torch.manual_seed(123)
    index = BlockIndex(2, 2, 1024, 128, 16, "cuda", torch.bfloat16)
    index.kmin.normal_()
    index.kmax.copy_(index.kmin + 1)
    q = torch.randn(2, 12, 128, device="cuda", dtype=torch.bfloat16)
    expected = block_scores(q, index, 978)
    actual = predictor_scores(q, index, 978)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=5e-5)
