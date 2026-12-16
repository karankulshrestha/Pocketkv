"""Training-free block index: per-block min/max key summaries (Quest-style).

Selection follows the MFlashKV read path: fixed 16-token blocks, one block score
per layer taken as the max over query heads, and a top-k shared by every head in
the layer so each selected block is one contiguous read. Sink and local blocks
are pinned and never selected or fetched.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SparseConfig:
    block_size: int = 16
    top_k: int = 128  # selected historical blocks per layer (128 x 16 = 2048 tokens)
    n_sink: int = 4  # pinned leading blocks
    n_local: int = 4  # pinned trailing full blocks; the partial block is always attended

    def __post_init__(self):
        if self.block_size < 1 or self.top_k < 1 or self.n_sink < 0 or self.n_local < 1:
            raise ValueError("block_size, top_k and n_local must be positive and n_sink nonnegative")

    def candidate_range(self, n_tokens: int) -> tuple[int, int]:
        """Block ids [lo, hi) that compete for top-k when n_tokens are cached."""
        n_full = n_tokens // self.block_size
        lo = self.n_sink
        return lo, max(lo, n_full - self.n_local)


class BlockIndex:
    """Min/max summaries of full blocks for one layer: [B, Hkv, max_blocks, D]."""

    def __init__(self, batch: int, n_kv: int, max_blocks: int, head_dim: int, block_size: int,
                 device, dtype):
        self.block_size = block_size
        self.kmin = torch.empty(batch, n_kv, max_blocks, head_dim, device=device, dtype=dtype)
        self.kmax = torch.empty_like(self.kmin)
        self.n_blocks = 0

    def reset(self) -> None:
        self.n_blocks = 0

    def update(self, k_cache: torch.Tensor, n_tokens: int, *, start_token: int = 0) -> None:
        """Summarize every block that became full since the last call."""
        full = n_tokens // self.block_size
        if full <= self.n_blocks:
            return
        bs, b0 = self.block_size, self.n_blocks
        seg = k_cache[:, :, b0 * bs - start_token: full * bs - start_token].unflatten(2, (full - b0, bs))
        self.kmin[:, :, b0:full] = seg.amin(3)
        self.kmax[:, :, b0:full] = seg.amax(3)
        self.n_blocks = full


def block_scores(q: torch.Tensor, index: BlockIndex, n_blocks: int) -> torch.Tensor:
    """Upper-bound score of each block for a single decode query.

    q: [B, Hq, D] with RoPE applied. Returns float32 [B, n_blocks]: for each head
    sum_d max(q_d * min_d, q_d * max_d), then max over all query heads.
    Since max_d >= min_d, that sum equals relu(q) . kmax + min(q, 0) . kmin: two
    small matmuls instead of a [heads, blocks, D] elementwise tensor.
    """
    B, Hq, D = q.shape
    Hkv = index.kmin.shape[1]
    qg = q.float().view(B, Hkv, Hq // Hkv, D)
    kmin = index.kmin[:, :, :n_blocks].float()
    kmax = index.kmax[:, :, :n_blocks].float()
    s = qg.clamp(min=0) @ kmax.transpose(-1, -2) + qg.clamp(max=0) @ kmin.transpose(-1, -2)  # [B,Hkv,rep,nb]
    return s.flatten(1, 2).amax(1)


def rank_blocks(scores: torch.Tensor, lo: int, hi: int, k: int) -> torch.Tensor:
    """Top-k candidate block ids in [lo, hi), highest score first. [B, min(k, hi-lo)]."""
    kk = min(k, hi - lo)
    if kk <= 0:
        return torch.empty(scores.shape[0], 0, dtype=torch.long, device=scores.device)
    return scores[:, lo:hi].topk(kk, dim=-1, sorted=True).indices + lo


def token_indices(sel: torch.Tensor, n_tokens: int, cfg: SparseConfig) -> torch.Tensor:
    """Token positions attended in a decode step: sink + selected blocks + local tail.

    sel: [B, k] block ids. Returns [B, T] in ascending token order, so selecting every
    candidate reproduces dense attention exactly (same keys, same summation order).
    """
    B, dev, bs = sel.shape[0], sel.device, cfg.block_size
    lo, hi = cfg.candidate_range(n_tokens)
    sink_end = min(lo * bs, n_tokens)
    local_start = min(max(hi * bs, sink_end), n_tokens)
    sink = torch.arange(sink_end, device=dev)
    local = torch.arange(local_start, n_tokens, device=dev)
    mid = (sel.sort(dim=1).values[:, :, None] * bs + torch.arange(bs, device=dev)).flatten(1)
    return torch.cat([sink.expand(B, -1), mid, local.expand(B, -1)], dim=1)
