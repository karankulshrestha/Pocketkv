"""Layer-at-a-time prefill and bounded sparse decode with SSD-backed history.

GPU KV storage during decode is sink + sliding tail + a shared demand cache.
The min/max summaries and one layer of temporary dense prefill grow with context.

Use None for on-demand reads, "auto" for adaptive 1A, or (tap, multiplier)
for a fixed lookahead policy.
"""
from __future__ import annotations

import time

import torch

from pocketkv.index.quest import block_scores, rank_blocks
from pocketkv.model.qwen2 import MiniQwen2
from pocketkv.sparse.attention import dense_attention
from pocketkv.store.ssd_kv import BlockCache, SSDStore
from pocketkv.store.native import DEFAULT_BACKEND
from pocketkv.store.fused import _compile, available, predictor_scores
from pocketkv.store.adaptive import AdaptivePrefetch


class OffloadedQwen2(MiniQwen2):
    def __init__(self, *args, kv_path: str, quota_tokens: int = 4096, offload: bool = True,
                 prefetch=None, hi_threads: int = 16, lo_threads: int = 8,
                 backend: str = DEFAULT_BACKEND, prefetch_limit: int | None = 8,
                 fused: bool = True, overwrite: bool = False, **kw):
        self.offload, self.prefetch = offload, prefetch
        super().__init__(*args, **kw)
        self.fused = (fused and self.dtype == torch.bfloat16 and self.n_heads <= 32
                      and self.k_cache[0].is_cuda and available())
        if not self.use_sparse_attention:
            raise ValueError("OffloadedQwen2 requires sparse attention")
        bs = self.sparse.block_size
        if quota_tokens // bs < self.sparse.top_k:
            raise ValueError("quota_tokens must hold at least top_k blocks per request per layer")
        self.store = SSDStore(kv_path, self.n_layers, self.batch, self.max_len // bs, self.n_kv, bs,
                              self.head_dim, self.dtype, overwrite=overwrite)
        n_slots = (quota_tokens // bs) * self.n_layers * self.batch
        try:
            self.cache = BlockCache(self.store, n_slots, self.device, hi_threads, lo_threads,
                                    backend=backend, prefetch_limit=prefetch_limit)
        except Exception:
            self.store.close()
            raise
        self._reset_request()

    def _reset_request(self) -> None:
        self.adaptive = AdaptivePrefetch()
        self.off_hi = 0
        self.step_times: list[float] = []
        self.offload_s = 0.0
        self.timing = dict(sync_s=0.0, prefetch_issue_s=0.0, acquire_s=0.0)

    def _kv_capacity(self) -> int:
        if not self.offload or self.sparse is None:
            return self.max_len
        cfg = self.sparse
        return min(self.max_len, (cfg.n_sink + cfg.n_local + 1) * cfg.block_size)

    def allocate(self, batch: int, max_len: int) -> None:
        if hasattr(self, "store"):
            raise RuntimeError("create a new engine to resize the backing file and staging buffers")
        super().allocate(batch, max_len)

    def reset(self) -> None:
        super().reset()
        self.cache.reset()
        if self.k_cache[0].shape[2] != self._kv_capacity():
            self._allocate_kv()
        self._reset_request()

    # ------------------------------------------------------------------ SSD tier
    def _advance_tail(self, hi: int) -> None:
        """Flush the oldest full local block before appending the next token."""
        if hi == self.off_hi:
            return
        assert hi == self.off_hi + 1
        t0 = time.perf_counter()
        bs = self.sparse.block_size
        sink = self.sparse.n_sink * bs
        end = self.length - (self.off_hi - self.sparse.n_sink) * bs
        for li, (k, v) in enumerate(zip(self.k_cache, self.v_cache)):
            self.store.write_blocks(li, k, v, self.off_hi, hi, src_token=sink)
            for buf in (k, v):
                buf[:, :, sink:end-bs].copy_(buf[:, :, sink+bs:end].clone())
        self.off_hi = hi
        self.offload_s += time.perf_counter() - t0

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        if not self.offload:
            return super().prefill(input_ids)
        if self.prefetch and self.cache.limit and self.fused:
            _compile(input_ids.device)  # exclude one-time setup from adaptive trials
        B, T = input_ids.shape
        if self.length or B != self.batch or not 0 < T < self.max_len:
            raise ValueError("prefill needs a reset engine and a valid batch and length")
        bs = self.sparse.block_size
        lo, hi = self.sparse.candidate_range(T)
        sink = min(lo * bs, T)
        local = min(hi * bs, T)
        # Reuse one pair of scratch tensors across layers. Hidden states carry
        # each chunk to the next layer without materializing all layers' KV.
        hidden = self.embed(input_ids)
        kc = hidden.new_empty((B, self.n_kv, T, self.head_dim))
        vc = torch.empty_like(kc)
        for li, layer in enumerate(self.layers):
            for s in range(0, T, self.chunk):
                e = min(T, s + self.chunk)
                h = hidden[:, s:e]
                cos, sin = self._cos_sin(h, s, e)
                hidden[:, s:e] = self._prefill_layer(layer, h, kc, vc, s, e, cos, sin)
            self.index[li].update(kc, T)
            self._keep_window(self.k_cache[li], kc, sink, local)
            self._keep_window(self.v_cache[li], vc, sink, local)
            if hi > lo:
                t0 = time.perf_counter()
                self.store.write_blocks(li, kc, vc, lo, hi)
                self.offload_s += time.perf_counter() - t0
        self.off_hi, self.length = hi, T
        del kc, vc
        self.cache.allocate_pool()
        return self.lm_head(self.norm(hidden[:, -1]))

    @staticmethod
    def _keep_window(dst, src, sink, local):
        dst[:, :, :sink] = src[:, :, :sink]
        dst[:, :, sink:sink + src.size(2) - local] = src[:, :, local:]

    def _predict(self, t: int, state: torch.Tensor, cos, sin, lo: int, hi: int) -> torch.Tensor:
        """Ranked top (mult * k) blocks predicted for layer t from an earlier layer's state (on GPU)."""
        layer = self.layers[t]
        kp = (max(1, self.sparse.top_k // 2) if self.prefetch == "auto"
              else int(round(self.prefetch[1] * self.sparse.top_k)))
        qp = self._q(layer.self_attn, layer.input_layernorm(state), cos, sin)
        scores = predictor_scores if self.fused else block_scores
        return rank_blocks(scores(qp[:, :, 0], self.index[t], hi), lo, hi, kp)

    # ------------------------------------------------------------------ decode
    @torch.inference_mode()
    def decode(self, tokens: torch.Tensor, recorder=None, timer=None) -> torch.Tensor:
        if not self.offload:
            t0 = time.perf_counter()
            out = super().decode(tokens, recorder, timer)
            torch.cuda.synchronize()
            self.step_times.append(time.perf_counter() - t0)
            return out
        B, pos = tokens.shape[0], self.length
        n = pos + 1
        if n > self.max_len:
            raise RuntimeError("KV cache full")
        cfg, bs = self.sparse, self.sparse.block_size
        lo, hi = cfg.candidate_range(n)
        self._advance_tail(hi)
        t0 = time.perf_counter()
        sink_end = min(lo * bs, n)
        offset = (hi - lo) * bs
        end = n - offset
        tap = self.prefetch if hi > lo and self.cache.prefetch_limit != 0 else None
        auto = tap == "auto"
        step = len(self.step_times)
        if auto:
            tap = ("1A", 0.5) if self.adaptive.start(step) else None
        d = int(tap[0][0]) if tap else 0
        pending: list = []  # (target layer, predicted blocks on GPU) not yet copied to the CPU
        T = self.timing
        h = self.embed(tokens[:, None])
        cos, sin = self._cos_sin(h, pos, n)
        for li, layer in enumerate(self.layers):
            attn = layer.self_attn
            if (tap and tap[0][1] == "A" and li + d < self.n_layers
                    and (not auto or self.adaptive.allowed(li + d))):
                pending.append((li + d, self._predict(li + d, h, cos, sin, lo, hi)))
            q, k_new, v_new = self._qkv(attn, layer.input_layernorm(h), cos, sin)
            kc, vc = self.k_cache[li], self.v_cache[li]
            kc[:, :, end-1:end] = k_new
            vc[:, :, end-1:end] = v_new
            self.index[li].update(kc, n, start_token=offset)
            sel = rank_blocks(block_scores(q[:, :, 0], self.index[li], hi), lo, hi, cfg.top_k)
            sel = sel.sort(dim=1).values  # ascending, as in token_indices()
            # one GPU->CPU sync per layer carries this layer's selection and any predictions
            ta = time.perf_counter()
            if pending:
                flat = torch.cat([sel.flatten()] + [p.flatten() for _, p in pending]).tolist()
            else:
                flat = sel.flatten().tolist()
            tb = time.perf_counter()
            T["sync_s"] += tb - ta
            k_sel = sel.shape[1]
            own = [flat[r * k_sel:(r + 1) * k_sel] for r in range(B)]
            off = B * k_sel
            for t, p in pending:  # prefetches go out before this layer's own (blocking) reads
                kp = p.shape[1]
                self.cache.prefetch(t, [flat[off + r * kp: off + (r + 1) * kp] for r in range(B)])
                off += B * kp
            pending = []
            tc = time.perf_counter()
            T["prefetch_issue_s"] += tc - tb
            if auto and tap:
                stats = self.cache.stats
                old_hits, old_unused = stats["prefetch_hits"], stats["evicted_unused"]
            slots = self.cache.acquire(li, own)
            if auto and tap and li >= d:
                hits = stats["prefetch_hits"] - old_hits
                self.adaptive.feedback(li, hits, hits + stats["evicted_unused"] - old_unused)
            T["acquire_s"] += time.perf_counter() - tc
            g = self.cache.pool[slots]  # [B, k, 2, Hkv, bs, D]
            kk = g.shape[1] * bs
            k_mid = g[:, :, 0].permute(0, 2, 1, 3, 4).reshape(B, self.n_kv, kk, self.head_dim)
            v_mid = g[:, :, 1].permute(0, 2, 1, 3, 4).reshape(B, self.n_kv, kk, self.head_dim)
            K = torch.cat([kc[:, :, :sink_end], k_mid, kc[:, :, sink_end:end]], dim=2)
            V = torch.cat([vc[:, :, :sink_end], v_mid, vc[:, :, sink_end:end]], dim=2)
            o = dense_attention(q, K, V, self.n_rep)
            if tap:
                self.cache.promote(li + 1)
            h = h + attn.o_proj(o.transpose(1, 2).reshape(B, 1, -1))
            if tap and tap[0][1] == "M" and li + d < self.n_layers:
                pending.append((li + d, self._predict(li + d, h, cos, sin, lo, hi)))  # sent with the next sync
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        self.length = n
        logits = self.lm_head(self.norm(h[:, 0]))
        torch.cuda.synchronize()
        self.step_times.append(time.perf_counter() - t0)
        if auto:
            self.adaptive.finish(step, bool(tap), self.step_times[-1])
        return logits

    def close(self) -> None:
        try:
            self.cache.close()
        finally:
            self.store.close()
