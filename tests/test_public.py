"""Offline regressions for the user-facing entry points."""
from types import SimpleNamespace

import pytest
import torch

from pocketkv import PocketKV
from pocketkv.cli import main
from pocketkv.model.qwen2 import MiniQwen2
from pocketkv.runtime import inference_dtype
from pocketkv.store.bench import parse
from pocketkv.trace.ssd_profile import ensure_file


def test_finished_sequences_keep_their_eos():
    class Stub:
        batch = 2
        max_len = 32
        hf = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=32))

        def reset(self):
            pass

        def prefill(self, ids):
            return torch.tensor([[0, 1], [1, 0]])

        def decode(self, tokens, recorder):
            return torch.tensor([[1, 0], [0, 1]])

    ids = torch.tensor([[1], [2]])
    assert MiniQwen2.generate(Stub(), ids, 6, [1]).tolist() == [[1, 1], [0, 1]]
    with pytest.raises(ValueError, match="context"):
        MiniQwen2.generate(Stub(), ids, 33)
    with pytest.raises(ValueError, match="positive"):
        MiniQwen2.generate(Stub(), ids, 0)


@pytest.mark.parametrize("cfg", ["bad", "8Ax1", "1Ax0", "2Mxnan", "2Mxinf"])
def test_bad_policy(cfg):
    with pytest.raises(ValueError):
        parse(cfg)


def test_cli_protects_files_before_loading_weights(tmp_path):
    path = tmp_path / "keep"
    path.write_bytes(b"unchanged")
    with pytest.raises(SystemExit) as exc:
        main(["benchmark", "--kv-path", str(path), "--out", str(tmp_path / "result")])
    assert exc.value.code == 2
    with pytest.raises(FileExistsError):
        ensure_file(path, 1)
    assert path.read_bytes() == b"unchanged"


@pytest.mark.parametrize("capability,expected", [((7, 5), torch.float16), ((8, 0), torch.bfloat16)])
def test_inference_dtype_uses_selected_gpu(monkeypatch, capability, expected):
    def get_capability(device):
        assert device == "cuda:1"
        return capability

    monkeypatch.setattr(torch.cuda, "get_device_capability", get_capability)
    assert inference_dtype("cuda:1") == expected
    assert inference_dtype("cpu") == torch.bfloat16


def test_input_validation_without_cuda(monkeypatch):
    with pytest.raises(ValueError, match="cache_tokens"):
        PocketKV(cache_tokens=32)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        PocketKV()


def test_public_api_cleanup_even_on_error(monkeypatch, tmp_path):
    import pocketkv.api as api
    closed = []

    class FakeEngine:
        def __init__(self, model_id, **options):
            self.path = options["kv_path"]
            assert options["prefetch"] is None

        def close(self):
            closed.append(True)

    monkeypatch.setattr(api, "require_gpu", lambda: None)
    monkeypatch.setattr(api.AutoTokenizer, "from_pretrained", lambda model_id: object())
    monkeypatch.setattr(api, "OffloadedQwen2", FakeEngine)
    with pytest.raises(RuntimeError, match="interrupted"):
        with PocketKV.from_pretrained(cache_dir=tmp_path) as model:
            assert list(tmp_path.iterdir())
            raise RuntimeError("interrupted")
    assert closed == [True] and not list(tmp_path.iterdir())
    with pytest.raises(RuntimeError, match="closed"):
        model.generate("hello")
