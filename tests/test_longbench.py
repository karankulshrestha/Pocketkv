"""LongBench v2 prompt building, with a character-level stand-in tokenizer."""
import pytest

from pocketkv.eval import longbench as lb


class CharTok:
    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return f"<u>{msgs[0]['content']}</u><a>"


def _item(i, domain, n_chars):
    body = "".join(f"[{j}]" for j in range(n_chars))[:n_chars]
    return dict(_id=str(i), domain=domain, question="q?", choice_A="a", choice_B="b", choice_C="c",
                choice_D="d", answer="B", context=body)


def test_samples_fill_length_keep_head_and_tail_and_rotate_domains():
    items = [_item(i, d, 20_000) for i, d in enumerate("xyxyxy")] + [_item(9, "z", 100)]  # z is too short
    got = list(lb.samples(items, CharTok(), 2_000, 4))
    assert len(got) == 4 and {it["domain"] for it, _ in got} == {"x", "y"}
    for it, s in got:
        text = CharTok().decode(s.prompt_ids)
        assert 0.95 * 2_000 <= len(s.prompt_ids) <= 2_000
        assert it["context"][:50] in text and it["context"][-50:] in text  # cut in the middle
        assert text.endswith(lb.PREFIX)


def test_samples_raise_when_too_few_items_are_long_enough():
    with pytest.raises(ValueError):
        list(lb.samples([_item(0, "x", 100)], CharTok(), 2_000, 1))


def test_score_reads_first_letter():
    s = lb.Sample("longbench", [1], ["B"], -1.0)
    assert lb.score(s, " B) because") == 1.0 and lb.score(s, "A") == 0.0
