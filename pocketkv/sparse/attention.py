"""Attention helpers: dense prefill/decode and gathered sparse decode (PyTorch SDPA)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:  # bottom-right causal mask: queries are the last Tq of Tk keys (chunked prefill)
    from torch.nn.attention.bias import causal_lower_right
except ImportError:  # pragma: no cover
    causal_lower_right = None

_FLASH_BUILT = torch.backends.cuda.is_flash_attention_available()


def _expand_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    return x if n_rep == 1 else x.repeat_interleave(n_rep, dim=1)


def dense_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n_rep: int) -> torch.Tensor:
    """q: [B, Hq, Tq, D]; k, v: [B, Hkv, Tk, D]. The Tq queries are the last Tq positions."""
    B, Hq, Tq, D = q.shape
    Tk = k.shape[2]
    # Match Transformers' grouped-query SDPA on builds without FlashAttention.
    # Its math fallback can expand both KV and the attention matrix. Restrict
    # that path to small unmasked calls to keep long-context scratch bounded.
    if (not _FLASH_BUILT and n_rep > 1 and Tq in (1, Tk)
            and B * Hq * Tk * (Tq + 2 * D) <= 4 * 1024**2):
        return F.scaled_dot_product_attention(q, k, v, is_causal=Tq > 1, enable_gqa=True)
    if Tq == 1:
        # Decode: fold the n_rep query heads sharing a KV head into the query axis.
        # Exact (no mask, every query sees every key) and avoids copying K/V n_rep times.
        o = F.scaled_dot_product_attention(q.view(B, Hq // n_rep, n_rep, D), k, v)
        # Windows SDPA can return a non-contiguous head layout.
        return o.reshape(B, Hq, 1, D)
    k, v = _expand_kv(k, n_rep), _expand_kv(v, n_rep)
    if Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if causal_lower_right is not None:
        mask = causal_lower_right(Tq, Tk)
    else:  # pragma: no cover
        qpos = torch.arange(Tk - Tq, Tk, device=q.device)[:, None]
        mask = torch.arange(Tk, device=q.device)[None, :] <= qpos
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def sparse_decode_attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                            tok_idx: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Attend one decode query to the gathered token positions tok_idx [B, T]."""
    B, Hkv, _, D = k_cache.shape
    idx = tok_idx[:, None, :, None].expand(B, Hkv, tok_idx.shape[1], D)
    return dense_attention(q, k_cache.gather(2, idx), v_cache.gather(2, idx), n_rep)
