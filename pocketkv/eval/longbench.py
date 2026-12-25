"""Real long-context prompts from LongBench v2 (Bai et al., 2024), for trace recording.

503 multiple-choice questions over real material: single- and multi-document QA,
long in-context learning, long dialogue histories, code repositories and long
structured data (Hugging Face dataset THUDM/LongBench-v2, file data.json, Apache-2.0).

Prompts are filled to the requested length from the real context. A longer context
is cut in the middle, keeping its head and tail as LongBench does. Items whose
context is clearly shorter than the target are skipped, so every prompt is really
that long. Picks rotate over domains, so a handful of prompts still covers all of them.

  python -m pocketkv.trace.record --longbench data.json --longbench-samples 8 ...
"""
from __future__ import annotations

import json
import random

from pocketkv.eval.ruler import Sample

CHARS_PER_TOKEN = 3.0  # conservative for English: a context with fewer chars is too short
PREFIX = "The correct answer is ("


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        items = json.load(fh)
    keep = ("_id", "domain", "question", "choice_A", "choice_B", "choice_C", "choice_D", "answer", "context")
    return [{k: str(it[k]) for k in keep} for it in items if all(k in it for k in keep)]


def pick(items: list[dict], n_tokens: int, n: int | None = None, seed: int = 0) -> list[dict]:
    """Items that may be long enough for n_tokens, rotating over domains (all of them if n is None)."""
    rng = random.Random(seed)
    by_domain: dict[str, list[dict]] = {}
    for it in items:
        if len(it["context"]) >= n_tokens * CHARS_PER_TOKEN:
            by_domain.setdefault(it["domain"], []).append(it)
    for v in by_domain.values():
        rng.shuffle(v)
    out, domains = [], sorted(by_domain)
    while (n is None or len(out) < n) and any(by_domain.values()):
        for d in domains:
            if by_domain[d] and (n is None or len(out) < n):
                out.append(by_domain[d].pop())
    if n is not None and len(out) < n:
        raise ValueError(f"only {len(out)} LongBench items are long enough for {n_tokens} tokens")
    return out


def samples(items: list[dict], tok, n_tokens: int, n: int, seed: int = 0, min_fill: float = 0.95):
    """Yield n (item, Sample) pairs whose prompts fill at least min_fill of n_tokens."""
    got = 0
    if n <= 0:
        return
    for it in pick(items, n_tokens, None, seed):
        s = make_sample(it, tok, n_tokens)
        if len(s.prompt_ids) >= min_fill * n_tokens:
            yield it, s
            got += 1
            if got == n:
                return
    raise ValueError(f"only {got} LongBench items fill {n_tokens} tokens")


def _user(context: str, it: dict) -> str:
    return ("Please read the following text and answer the question below.\n\n<text>\n" + context
            + f"\n</text>\n\nWhat is the correct answer to this question: {it['question']}\nChoices:\n"
            + "".join(f"({c}) {it['choice_' + c]}\n" for c in "ABCD")
            + "\nAnswer with the letter of the correct choice.")


def make_sample(it: dict, tok, n_tokens: int) -> Sample:
    """Chat prompt of at most n_tokens, the context cut in the middle to fit."""
    def wrap(context: str) -> list[int]:
        text = tok.apply_chat_template([{"role": "user", "content": _user(context, it)}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        return tok.encode(text + PREFIX)

    raw = it["context"]
    cap = int(n_tokens * 8)  # chars: skip tokenizing millions of words that are cut anyway
    if len(raw) > cap:
        raw = raw[: cap // 2] + raw[-cap // 2:]
    ctx = tok.encode(raw, add_special_tokens=False)
    budget = n_tokens - len(wrap("")) - 8
    for _ in range(8):  # decode/encode round trips can shift token counts a little
        kept = ctx if len(ctx) <= budget else ctx[: budget // 2] + ctx[-(budget - budget // 2):]
        ids = wrap(tok.decode(kept))
        if len(ids) <= n_tokens:
            return Sample(task="longbench", prompt_ids=ids, answers=[it["answer"]], depth=-1.0)
        budget -= len(ids) - n_tokens + 16
    raise RuntimeError(f"could not fit LongBench item {it['_id']} into {n_tokens} tokens")


def score(sample: Sample, output_text: str) -> float:
    """1.0 when the first letter of the answer is the right choice."""
    return float(output_text.strip()[:1].upper() == sample.answers[0])
