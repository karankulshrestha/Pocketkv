"""Compare block pickers on long prompts, one JSON line per prompt and mode.

  dense           full attention, the reference
  quest:K         min/max ranking with K blocks
  adaptive:F      F to 512 blocks per layer and token
  oracle_max:K    K blocks with the largest true attention share in any head
  oracle_mean:K   the same, averaged over heads, closest to what a trained picker imitates
  verify          sparse drafts checked with full attention from SSD

The oracles read the full cache, so they are references and not deployable modes.
Jobs are vtN, niah_singleN and niah_multikeyN (scored answers) or textN (share of
next tokens that match full attention, needs --haystack). Finished rows are kept,
so an interrupted run continues when started again with the same --out.
"""
import argparse
import gc
import json
import re
import tempfile
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from pocketkv.eval.ruler import make_sample, score
from pocketkv.index.quest import SparseConfig
from pocketkv.model.qwen2 import MiniQwen2
from pocketkv.store.native import DEFAULT_BACKEND, NATIVE_BACKEND
from pocketkv.store.verified import VerifiedQwen2

MODES = ("dense", "quest:256", "quest:512", "adaptive:128", "oracle_max:256", "oracle_mean:256", "verify")
QUESTIONS = ("Describe the main characters and events in this passage in detail.",
             "Summarize this passage in three detailed paragraphs.",
             "Explain the most important scene in this passage and why it matters.")


class PickerQwen2(MiniQwen2):
    mode = "dense"

    def use(self, mode, prompt_tokens):
        """Switch picker and rewind to the end of the prompt."""
        name, _, value = mode.partition(":")
        if name == "adaptive":
            self.sparse = SparseConfig(top_k=512, min_blocks=int(value))
        elif name != "dense":
            self.sparse = SparseConfig(top_k=int(value))
        self.mode, self.use_sparse_attention = name, name != "dense"
        self.block_counts.clear()
        self.length = prompt_tokens
        for index in self.index:
            index.n_blocks = prompt_tokens // index.block_size

    def _select(self, layer, q, lo, hi):
        if not self.mode.startswith("oracle"):
            return super()._select(layer, q, lo, hi)
        bs = self.sparse.block_size
        keys = self.k_cache[layer][0, :, :self.length + 1].float()
        attn = (q[0, :, 0].float().view(self.n_kv, self.n_rep, -1) @ keys.transpose(1, 2) / self.head_dim**0.5).softmax(-1)
        share = attn[..., lo * bs:hi * bs].unflatten(-1, (hi - lo, bs)).sum(-1).flatten(0, 1)
        share = share.amax(0) if self.mode == "oracle_max" else share.mean(0)
        picked = share.topk(min(self.sparse.top_k, hi - lo)).indices[None] + lo
        self.block_counts[picked.size(1)] += 1
        return picked


def make_job(job, tok, n_tokens, haystack):
    """Return (prompt ids, sample or None)."""
    task, seed = re.fullmatch(r"([a-z_]+)(\d+)", job).groups()
    seed = int(seed)
    if task != "text":
        sample = make_sample(task, tok, n_tokens, seed=seed)
        return sample.prompt_ids, sample
    files = sorted(Path(haystack).expanduser().glob("pg*.txt")) if haystack else []
    if not files:
        raise SystemExit("text jobs need --haystack with pg*.txt files")
    book = files[seed % len(files)].read_text(encoding="utf-8", errors="ignore")
    start = 20000 + seed // len(files) * 150000
    body = tok.encode(book[start:start + 8 * n_tokens], add_special_tokens=False)[:n_tokens - 100]
    if len(body) < n_tokens - 100:
        raise SystemExit(f"{job}: the book is too short")
    text = f"{tok.decode(body)}\n\n{QUESTIONS[seed % 3]}"
    return tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False)), None


@torch.inference_mode()
def check_hf(engine, tok):
    """Compare our decode loop with Hugging Face on short prompts."""
    for text in ("Explain why the sky is blue in two sentences.", "List three prime numbers greater than 100."):
        ids = torch.tensor([tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                               add_generation_prompt=True))], device=engine.device)
        engine.reset()
        engine.use("dense", 0)
        ours, ref = engine.prefill(ids).float(), engine.hf(ids).logits[:, -1].float()
        cos = torch.nn.functional.cosine_similarity(ours, ref).item()
        same = ours.argmax(-1).item() == ref.argmax(-1).item()
        print(f"HF check: cosine {cos:.6f}, same next token {same}", flush=True)
        if not (cos > 0.999 and same):
            raise SystemExit("our decode loop does not match Hugging Face")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--steps", type=int, default=64, help="answer tokens, or tokens compared for text jobs")
    ap.add_argument("--jobs", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", default=MODES)
    ap.add_argument("--haystack")
    ap.add_argument("--cache-dir", type=Path, default=Path.home(), help="directory on an SSD, for verify")
    ap.add_argument("--backend", choices=sorted({DEFAULT_BACKEND, NATIVE_BACKEND}), default=DEFAULT_BACKEND)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    modes = ["dense"] + [m for m in args.modes if m != "dense"]

    tok = AutoTokenizer.from_pretrained(args.model)
    rows = {}
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            row = json.loads(line)
            if (row["model"], row["context"], row["steps"]) != (args.model, args.context, args.steps):
                raise SystemExit("--out holds a different setup, choose a new file")
            rows[row["job"], row["mode"]] = row
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cuda = args.device.startswith("cuda")

    def save(job, mode, **fields):
        row = dict(job=job, mode=mode, model=args.model, context=args.context, steps=args.steps, dtype=str(eng.dtype),
                   gpu=torch.cuda.get_device_name() if cuda else None, load_in_4bit=args.load_in_4bit, **fields)
        if cuda:
            row["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
        rows[job, mode] = row
        with args.out.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print({k: row.get(k) for k in ("job", "mode", "score", "agree", "blocks", "tokens_per_s", "peak_mib")}, flush=True)

    def result(sample, tokens, gold):
        if sample is None:  # leading tokens shared with full attention
            return dict(matched=next((i for i, (a, b) in enumerate(zip(tokens, gold)) if a != b), min(len(tokens), len(gold))))
        return dict(score=score(sample, tok.decode(tokens, skip_special_tokens=True)))

    shared = dict(max_len=args.context, device=args.device, load_in_4bit=args.load_in_4bit)
    prompts = {job: make_job(job, tok, args.context - args.steps - 1, args.haystack) for job in args.jobs}
    in_memory = [m for m in modes if m != "verify"]

    def stops(engine):
        eos = engine.hf.generation_config.eos_token_id
        return {*(eos if isinstance(eos, list) else [eos]), tok.eos_token_id} - {None}

    todo = [job for job in args.jobs if any((job, m) not in rows for m in in_memory)]
    if todo:
        eng = PickerQwen2(args.model, sparse=SparseConfig(), **shared)
        check_hf(eng, tok)
        eos = stops(eng)
    for job in todo:
        ids, sample = prompts[job]
        P = len(ids)
        eng.reset()
        with torch.inference_mode():
            first = eng.prefill(torch.tensor([ids], device=args.device)).argmax(-1)
            for mode in in_memory:
                if (job, mode) in rows:
                    continue
                eng.use(mode, P)
                gold = rows.get((job, "dense"), {}).get("tokens")
                out, same, t0 = [first], 0, time.perf_counter()
                # Text jobs feed the full-attention answer, so every step is compared on equal history.
                feed = gold if sample is None and mode != "dense" else None
                for i in range(len(feed) - 1 if feed else args.steps - 1):
                    if not feed and out[-1].item() in eos:
                        break
                    out.append(eng.decode(torch.tensor([feed[i]], device=args.device) if feed else out[-1]).argmax(-1))
                    same += bool(feed) and out[-1].item() == feed[i + 1]
                tokens = [t.item() for t in out]
                fields = dict(agree=round(same / max(1, len(feed) - 1), 4)) if feed else result(sample, tokens, gold or tokens)
                seconds = time.perf_counter() - t0
                save(job, mode, prompt_tokens=P, tokens=tokens, blocks=eng.block_stats()["mean_blocks"],
                     tokens_per_s=round((len(tokens) - 1) / seconds, 1), **fields)
    if "verify" not in modes or all((job, "verify") in rows for job in args.jobs):
        return
    eng = None  # free the first copy of the weights before loading the second
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory(prefix="pocketkv-", dir=args.cache_dir) as tmp:
        eng = VerifiedQwen2(args.model, kv_path=str(Path(tmp) / "kv.bin"), backend=args.backend, **shared)
        try:
            for job in args.jobs:
                if (job, "verify") in rows:
                    continue
                ids, sample = prompts[job]
                tokens = eng.generate(torch.tensor([ids], device=args.device), args.steps, stops(eng))[0].tolist()
                gold, st = rows[job, "dense"]["tokens"], eng.stats
                save(job, "verify", prompt_tokens=len(ids), tokens=tokens, same_as_dense=tokens == gold,
                     tokens_per_s=round((len(tokens) - 1) / max(1e-9, st["draft_s"] + st["verify_s"]), 1),
                     read_gib=round(eng.reader.bytes_read / 2**30, 2), wait_s=round(eng.reader.wait_s, 2), **st,
                     **result(sample, tokens, gold))
        finally:
            eng.close()


if __name__ == "__main__":
    main()
