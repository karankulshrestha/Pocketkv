"""Synthetic RULER-style long-context tasks (Hsieh et al., 2024), generated locally.

niah_single    one needle in a noise or text haystack            (RULER niah_single_1/2)
niah_multikey  one target needle plus 3 distractor needles        (RULER niah_multikey_1)
niah_mk_dense  haystack made only of needles with other keys      (RULER niah_multikey_2)
vt             variable-tracking chain, 5 variables / 4 hops       (RULER vt)
Score: fraction of expected answer strings present in the output (RULER string match).
"""
from __future__ import annotations

import random
import string
from dataclasses import dataclass

NOISE = ("The grass is green. The sky is blue. The sun is yellow. "
         "Here we go. There and back again. ")
TASKS = ("niah_single", "niah_multikey", "niah_mk_dense", "vt")


@dataclass
class Sample:
    task: str
    prompt_ids: list[int]
    answers: list[str]
    depth: float


def _key(rng: random.Random) -> str:
    return "-".join("".join(rng.choices(string.ascii_lowercase, k=5)) for _ in range(2))


def _num(rng: random.Random) -> str:
    return str(rng.randint(1_000_000, 9_999_999))


def _needle(key: str, value: str) -> str:
    return f"One of the special magic numbers for {key} is: {value}. "


def _filler(rng: random.Random, haystack: str | None) -> list[str]:
    """Return a list of haystack units; text haystacks are cut into sentences."""
    if haystack is None:
        return [NOISE]
    sents = [s.strip() + ". " for s in haystack.replace("\n", " ").split(". ") if s.strip()]
    start = rng.randrange(len(sents))
    return sents[start:] + sents[:start]


def _build(tok, rng, n_tokens, haystack, inserts, instruction, question, answer_prefix):
    """Fill to ~n_tokens, place each (depth, text) insert, wrap in the chat template."""
    units = _filler(rng, haystack)
    unit_tokens = max(1.0, sum(len(tok.encode(u)) for u in units[:200]) / min(len(units), 200))
    fixed = len(tok.encode(instruction + question + answer_prefix + "".join(t for _, t in inserts))) + 64
    n_units = max(1, int((n_tokens - fixed) / unit_tokens))
    for _ in range(8):  # shrink until the prompt fits: unit lengths vary in natural text
        body = [units[i % len(units)] for i in range(n_units)]
        for depth, text in sorted(inserts, key=lambda x: -x[0]):  # deepest first, positions stay valid
            body.insert(int(depth * len(body)), text)
        user = f"{instruction}\n{''.join(body)}\n{question}"
        prompt = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False) + answer_prefix
        ids = tok.encode(prompt)
        if len(ids) <= n_tokens:
            return ids
        n_units = max(1, int(n_units * n_tokens / len(ids) * 0.995))
    raise RuntimeError(f"could not fit prompt into {n_tokens} tokens")


def make_sample(task: str, tok, n_tokens: int, seed: int, haystack: str | None = None) -> Sample:
    rng = random.Random(seed)
    depth = rng.uniform(0.05, 0.95)
    instr = ("Some special magic numbers are hidden within the following text. Make sure to memorize it. "
             "I will quiz you about the numbers afterwards.")
    if task in ("niah_single", "niah_multikey", "niah_mk_dense"):
        key, value = _key(rng), _num(rng)
        inserts = [(depth, _needle(key, value))]
        if task == "niah_multikey":
            inserts += [(rng.uniform(0.05, 0.95), _needle(_key(rng), _num(rng))) for _ in range(3)]
        if task == "niah_mk_dense":
            per = len(tok.encode(_needle(key, value)))
            haystack_needles = "".join(_needle(_key(rng), _num(rng)) for _ in range(n_tokens // per + 1))
            haystack = haystack_needles
        q = f"What is the special magic number for {key} mentioned in the provided text?"
        prefix = f"The special magic number for {key} mentioned in the provided text is"
        ids = _build(tok, rng, n_tokens, haystack, inserts, instr, q, prefix)
        return Sample(task, ids, [value], depth)
    if task == "vt":
        value = _num(rng)
        names = ["".join(rng.choices(string.ascii_uppercase, k=5)) for _ in range(5)]  # 4 hops
        chain = [f"VAR {names[0]} = {value}. "] + [f"VAR {names[i]} = VAR {names[i - 1]}. " for i in range(1, 5)]
        depths = sorted(rng.uniform(0.05, 0.95) for _ in chain)
        instr_vt = "Memorize and track the chain(s) of variable assignment hidden in the following text."
        q = (f"Question: Find all variables that are assigned the value {value} in the text above.")
        prefix = (f"Answer: According to the chain(s) of variable assignment in the text above, "
                  f"5 variables are assigned the value {value}, they are:")
        ids = _build(tok, rng, n_tokens, haystack, list(zip(depths, chain)), instr_vt, q, prefix)
        return Sample(task, ids, names, depths[0])
    raise ValueError(f"unknown task {task!r}; choose from {TASKS}")


def score(sample: Sample, output_text: str) -> float:
    return sum(a in output_text for a in sample.answers) / len(sample.answers)
