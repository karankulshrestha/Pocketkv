"""Sparse drafts checked against the full KV history on SSD.

Draft tokens attend to the sink, the recent tail and a fixed set of blocks on the
GPU, so drafting reads nothing from SSD. One verification pass then streams every
older block back, one layer at a time, and scores all draft tokens with full
attention. Only tokens that full attention picks are returned. A poor block choice
shortens the accepted run and cannot change the answer.

Verification scores several tokens at once. BF16 rounding can differ from decoding
them one by one, so near-ties may resolve differently from a dense reference.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from pocketkv.model.qwen2 import MiniQwen2, check_request
from pocketkv.sparse.attention import dense_attention
from pocketkv.store.native import DEFAULT_BACKEND, NATIVE_BACKEND, NativeRead, load_native
from pocketkv.store.ssd_kv import SSDStore, _aligned, _mv

CHUNK = 2**20  # bytes per sequential read
WINDOW = 16  # prompt queries used to choose the first draft blocks


class LayerReader:
    """Read whole layers into a small ring of staging buffers."""

    def __init__(self, store: SSDStore, device, backend: str = DEFAULT_BACKEND, depth: int = 3, threads: int = 4):
        if backend not in (DEFAULT_BACKEND, NATIVE_BACKEND):
            raise ValueError(f"unsupported platform backend {backend!r}")
        self.store, self.device = store, device
        self.depth = min(depth, store.L)
        self.per_chunk = max(1, CHUNK // store.rec)
        if store.NB % self.per_chunk:
            raise ValueError("max_blocks must be a multiple of the read chunk")
        self.chunk = self.per_chunk * store.rec
        self.chunks = store.NB // self.per_chunk
        pin = torch.device(device).type == "cuda"
        self.staging = _aligned(self.depth * store.NB * store.rec, pin=pin)
        self.records = self.staging.view(store.dtype).view(self.depth, store.NB, *store.rec_shape)
        self.copied = [torch.cuda.Event() if pin else None for _ in range(self.depth)]
        self.native = self.pool = None
        if backend == NATIVE_BACKEND:
            self.native = load_native().Reader(store.fd, self.staging.data_ptr(), self.chunk,
                                               self.depth * self.chunks, self.depth)
        else:
            self.mv = _mv(self.staging)
            self.pool = ThreadPoolExecutor(threads, thread_name_prefix="kv-verify")
        self.jobs: dict[int, list] = {}
        self.reset_stats()

    def reset_stats(self):
        self.bytes_read, self.wait_s = 0, 0.0

    def _read(self, slot, offset):
        start = slot * self.chunk
        if os.preadv(self.store.fd, [self.mv[start:start + self.chunk]], offset) != self.chunk:
            raise OSError("short KV read")

    def submit(self, layer: int, n_blocks: int) -> None:
        """Start reading blocks [0, n_blocks) of one layer, rounded up to whole chunks."""
        if layer in self.jobs or layer >= self.store.L or not n_blocks:
            return
        ring = layer % self.depth
        if self.copied[ring] is not None:
            self.copied[ring].synchronize()  # the previous upload must leave the buffer first
        base = self.store.offset(layer, 0, 0)
        n = -(-n_blocks // self.per_chunk)
        items = [(base + i * self.chunk, ring * self.chunks + i) for i in range(n)]
        if self.native is not None:
            self.jobs[layer] = [NativeRead(self.native, ring, items)]
        else:
            self.jobs[layer] = [self.pool.submit(self._read, slot, offset) for offset, slot in items]
        self.bytes_read += n * self.chunk

    def load(self, layer: int, lo: int, hi: int) -> torch.Tensor:
        """Return blocks [lo, hi) of one layer on the device."""
        self.submit(layer, hi)
        t0 = time.perf_counter()
        self._finish(self.jobs.pop(layer))
        self.wait_s += time.perf_counter() - t0
        ring = layer % self.depth
        out = self.records[ring, lo:hi].to(self.device, non_blocking=True)
        if self.copied[ring] is not None:
            self.copied[ring].record()
        return out

    @staticmethod
    def _finish(jobs):
        error = None
        for job in jobs:  # wait for every writer to the buffer even after a failure
            try:
                job.result()
            except Exception as exc:
                error = exc
        if error is not None:
            raise error

    def drain(self) -> None:
        jobs = [job for group in self.jobs.values() for job in group]
        self.jobs.clear()
        try:
            self._finish(jobs)
        except (OSError, RuntimeError):
            pass  # these reads were abandoned, so their errors no longer matter

    def close(self) -> None:
        self.drain()
        if self.native is not None:
            self.native.close()
        else:
            self.pool.shutdown()


class VerifiedQwen2(MiniQwen2):
    """Greedy decoding of one request with sparse drafts and full-history checks."""

    def __init__(self, model_id, *, max_len: int, kv_path: str, draft_blocks: int = 512, max_draft: int = 32,
                 backend: str = DEFAULT_BACKEND, n_sink: int = 4, n_local: int = 4, overwrite: bool = False, **kw):
        if min(draft_blocks, max_draft, n_sink, n_local) < 1:
            raise ValueError("draft_blocks, max_draft, n_sink and n_local must be positive")
        self.bs, self.n_draft, self.max_draft = 16, draft_blocks, max_draft
        self.n_sink, self.n_local = n_sink, n_local
        super().__init__(model_id, max_len=max_len, batch=1, sparse=None, **kw)
        rec = 2 * self.n_kv * self.bs * self.head_dim * torch.finfo(self.dtype).bits // 8
        per_chunk = max(1, CHUNK // rec)
        blocks = -(-max_len // self.bs // per_chunk) * per_chunk
        self.store = SSDStore(kv_path, self.n_layers, 1, blocks, self.n_kv, self.bs, self.head_dim,
                              self.dtype, overwrite=overwrite)
        try:
            self.reader = LayerReader(self.store, self.device, backend)
        except Exception:
            self.store.close()
            raise
        # One layer of contiguous KV, shared by prefill and every verification pass.
        self.full_k = torch.empty((1, self.n_kv, max_len, self.head_dim), device=self.device, dtype=self.dtype)
        self.full_v = torch.empty_like(self.full_k)
        self.share = torch.zeros(self.n_layers, blocks, device=self.device)
        self._reset_request()

    # GPU buffer per layer: draft blocks packed against the sink, the sink, then the tail.
    def _kv_capacity(self) -> int:
        # The tail spans the local blocks plus the tokens of two rounds, as flushing lags by one.
        return (self.n_draft + self.n_sink + self.n_local + 1) * self.bs + 2 * (self.max_draft + 1)

    def _slot(self, pos: int) -> int:
        """Buffer index of a token in the sink or the tail."""
        gap = (self.off_hi - self.n_sink) * self.bs if pos >= self.n_sink * self.bs else 0
        return self.n_draft * self.bs + pos - gap

    def _reset_request(self) -> None:
        self.length, self.off_hi, self.n_picked = 0, self.n_sink, 0
        self.share.zero_()
        self.reader.reset_stats()
        self.stats = dict(checks=0, drafted=0, accepted=0, prefill_s=0.0, draft_s=0.0, verify_s=0.0)

    def reset(self) -> None:
        super().reset()
        self.reader.drain()
        self._reset_request()

    def _old_blocks(self, n_tokens: int) -> int:
        """End of the block range kept on SSD once n_tokens are final."""
        return max(self.n_sink, n_tokens // self.bs - self.n_local)

    # ------------------------------------------------------------------ prefill
    def _pick(self, li: int, q: torch.Tensor, n: int, hi: int) -> int:
        """Keep the blocks that took the largest attention share of any recent query."""
        lo, bs = self.n_sink, self.bs
        if hi == lo:
            return 0
        qg = q[0].float().reshape(self.n_kv, -1, self.head_dim)
        attn = (qg @ self.full_k[0, :, :n].float().transpose(1, 2) / self.head_dim**0.5).softmax(-1)
        share = attn[..., lo * bs:hi * bs].unflatten(-1, (hi - lo, bs)).sum(-1).flatten(0, 1).amax(0)
        # A short check sees few queries, so also consider the round before it.
        score = torch.maximum(share, self.share[li, lo:hi])
        self.share[li, lo:hi] = share
        k = min(self.n_draft, hi - lo)
        ids = score.topk(k).indices.sort().values + lo
        tokens = (ids[:, None] * bs + torch.arange(bs, device=ids.device)).flatten()
        dst = slice((self.n_draft - k) * bs, self.n_draft * bs)
        self.k_cache[li][:, :, dst] = self.full_k[:, :, tokens]
        self.v_cache[li][:, :, dst] = self.full_v[:, :, tokens]
        return k

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Dense prefill, one layer at a time. Returns last-position logits."""
        _, T = input_ids.shape
        if self.length or not 0 < T < self.max_len:
            raise ValueError("prefill needs a reset engine and a valid length")
        bs, hi = self.bs, self._old_blocks(T)
        sink = min(self.n_sink * bs, T)
        hidden = self.embed(input_ids)
        self.off_hi, picked = hi, 0
        for li, layer in enumerate(self.layers):
            for s in range(0, T, self.chunk):
                e = min(T, s + self.chunk)
                h = hidden[:, s:e]
                cos, sin = self._cos_sin(h, s, e)
                if e == T:
                    w = min(WINDOW, e - s)
                    q = self._q(layer.self_attn, layer.input_layernorm(h[:, -w:]), cos[:, -w:], sin[:, -w:])
                hidden[:, s:e] = self._prefill_layer(layer, h, self.full_k, self.full_v, s, e, cos, sin)
            for buf, full in ((self.k_cache[li], self.full_k), (self.v_cache[li], self.full_v)):
                buf[:, :, self._slot(0):self._slot(0) + sink] = full[:, :, :sink]
                if T > hi * bs:
                    buf[:, :, self._slot(hi * bs):self._slot(T)] = full[:, :, hi * bs:T]
            picked = self._pick(li, q, T, hi)
            self.store.write_blocks(li, self.full_k, self.full_v, self.n_sink, hi)
        self.n_picked, self.length = picked, T
        return self.lm_head(self.norm(hidden[:, -1]))

    # ------------------------------------------------------------------ draft and verify
    @torch.inference_mode()
    def draft(self, token: int, count: int, stops=()) -> list[int]:
        """Propose up to count tokens after `token` using only blocks on the GPU."""
        out = []
        start = (self.n_draft - self.n_picked) * self.bs
        for pos in range(self.length, self.length + count):
            h = self.embed(torch.tensor([[token]], device=self.device))
            cos, sin = self._cos_sin(h, pos, pos + 1)
            end = self._slot(pos) + 1
            for li, layer in enumerate(self.layers):
                attn = layer.self_attn
                q, k, v = self._qkv(attn, layer.input_layernorm(h), cos, sin)
                kc, vc = self.k_cache[li], self.v_cache[li]
                kc[:, :, end - 1:end] = k
                vc[:, :, end - 1:end] = v
                o = dense_attention(q, kc[:, :, start:end], vc[:, :, start:end], self.n_rep)
                h = h + attn.o_proj(o.transpose(1, 2).reshape(1, 1, -1))
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            token = int(self.lm_head(self.norm(h[:, 0])).argmax(-1))
            out.append(token)
            if token in stops:
                break
        return out

    @torch.inference_mode()
    def verify(self, tokens: list[int]) -> torch.Tensor:
        """Full-attention logits for tokens that follow the verified history.

        The caller advances self.length over the tokens it accepts. KV for rejected
        tokens stays in the tail and is overwritten by the next draft.
        """
        bs, lo, P = self.bs, self.n_sink, self.length
        n, old, new = P + len(tokens), self.off_hi, self._old_blocks(P)
        if n > self.max_len:
            raise RuntimeError("KV cache full")
        sink = min(lo * bs, P)
        on_disk = old if old > lo else 0
        h = self.embed(torch.tensor([tokens], device=self.device))
        cos, sin = self._cos_sin(h, P, n)
        base, tail, head, end = self._slot(0), self._slot(old * bs), self._slot(P), self._slot(n - 1) + 1
        picked = 0
        for li, layer in enumerate(self.layers):
            pairs = ((self.k_cache[li], self.full_k), (self.v_cache[li], self.full_v))
            if on_disk:
                rec = self.reader.load(li, lo, old)  # [blocks, 2, heads, bs, D]
            for i, (buf, full) in enumerate(pairs):
                full[:, :, :sink] = buf[:, :, base:base + sink]
                if on_disk:
                    full[0, :, lo * bs:old * bs] = rec[:, i].transpose(0, 1).flatten(1, 2)
                if P > old * bs:
                    full[:, :, old * bs:P] = buf[:, :, tail:head]
            q = self._q(layer.self_attn, layer.input_layernorm(h), cos, sin)
            h = self._prefill_layer(layer, h, self.full_k, self.full_v, P, n, cos, sin)
            if on_disk:
                self.reader.submit(li + self.reader.depth, old)
            picked = self._pick(li, q, n, new)
            # Blocks below `new` are final. Move them out of the tail and onto the SSD.
            self.store.write_blocks(li, self.full_k, self.full_v, old, new)
            for buf, full in pairs:
                if new > old:
                    buf[:, :, tail:tail + n - new * bs] = full[:, :, new * bs:n]
                else:
                    buf[:, :, head:end] = full[:, :, P:n]
        self.off_hi, self.n_picked = new, picked
        return self.lm_head(self.norm(h[0]))

    def decode(self, *args, **kwargs):
        raise NotImplementedError("use generate() for verified decoding")

    @torch.inference_mode()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int, eos_ids=(), recorder=None,
                 ignore_eos: bool = False) -> torch.Tensor:
        """Greedy generation from a fresh cache. Returns new tokens [1, <=max_new_tokens]."""
        check_request(self, input_ids, max_new_tokens)
        stops = () if ignore_eos else {i for i in eos_ids if i is not None}
        self.reset()
        st, t0 = self.stats, time.perf_counter()
        out = [int(self.prefill(input_ids).argmax(-1))]
        st["prefill_s"] = time.perf_counter() - t0
        length = min(16, self.max_draft)
        while len(out) < max_new_tokens and out[-1] not in stops:
            t0 = time.perf_counter()
            if self.off_hi > self.n_sink:
                for li in range(self.reader.depth):  # these reads overlap the draft
                    self.reader.submit(li, self.off_hi)
            # A check always yields one extra token, so leave room for it.
            guess = self.draft(out[-1], min(length, max_new_tokens - len(out) - 1), stops)
            t1 = time.perf_counter()
            truth = self.verify([out[-1]] + guess).argmax(-1).tolist()
            m = next((i for i, (a, b) in enumerate(zip(guess, truth)) if a != b), len(guess))
            self.length += m + 1
            st["checks"] += 1
            st["drafted"] += len(guess)
            st["accepted"] += m
            st["draft_s"] += t1 - t0
            st["verify_s"] += time.perf_counter() - t1
            for token in truth[:m + 1]:
                out.append(token)
                if token in stops:
                    break
            length = min(self.max_draft, max(8, 2 * (m + 1)))
        return torch.tensor([out], device=input_ids.device)

    def close(self) -> None:
        try:
            self.reader.close()
        finally:
            self.store.close()
