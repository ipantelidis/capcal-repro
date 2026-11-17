"""Single-step (FIRST style) ranking and the one-step CapCal."""

import math

import pytest
import torch

from reproduction.reranking.single_step import (
    SingleStepRanker,
    adaptive_alpha,
    build_prompt,
    clean_passage,
    first_user_message,
    letter_probabilities,
    letter_token_ids,
    rank_identifiers,
    rank_query,
)

VOCAB = ["<s>", "[", "A", "B", "C", "D", "▁A", "x"]


class _Tokenizer:
    chat_template = (
        "{% for m in messages %}{% if m['role'] == 'system' %}...{% endif %}{% endfor %}"
    )

    def convert_tokens_to_ids(self, tokens):
        return [VOCAB.index(t) if t in VOCAB else None for t in tokens]

    def convert_ids_to_tokens(self, i):
        return VOCAB[i]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(VOCAB[i] for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def __call__(self, prompt, return_tensors="pt", truncation=True, max_length=None):
        class _Enc(dict):
            def to(self, device):
                return self

        return _Enc(input_ids=torch.tensor([[0, 7, 7]]))


class _Model:
    """Logits fixed per call: first step favours "[", second step is set by the test."""

    def __init__(self, second):
        self.second = second
        self.calls = []

    def __call__(self, input_ids=None, past_key_values=None, use_cache=True, **kw):
        self.calls.append(input_ids.tolist())
        logits = torch.full((1, 1, len(VOCAB)), -10.0)
        if past_key_values is None:
            logits[0, -1, VOCAB.index("[")] = 5.0
        else:
            for token, value in self.second.items():
                logits[0, -1, VOCAB.index(token)] = value
        return type("Out", (), {"logits": logits, "past_key_values": "cache"})()


def test_clean_passage_matches_their_cleaning():
    text = "Title: Content: " + " ".join(f"w{i}" for i in range(305)) + " [B] done"
    out = clean_passage(text)
    assert out.startswith("w0 w1") and len(out.split()) == 300
    assert clean_passage("see [A] here") == "see (A) here"


def test_first_user_message_has_their_prefix_labels_and_suffix():
    msg = first_user_message("q?", ["p one", "p two"])
    assert msg.startswith(
        "I will provide you with 2 passages, each indicated by a alphabetical identifier []. Rank the passages based on their relevance to the search query: q?.\n\n"
    )
    assert "\n[A] p one\n[B] p two\n" in msg
    assert msg.endswith(
        "e.g., [B] > [A], Only respond with the ranking results, do not say any word or explain."
    )


def test_build_prompt_uses_the_chat_template_for_first_and_letters_for_capcal():
    tok = _Tokenizer()
    prompt = build_prompt("first", tok, "", "q", ["a", "b"])
    assert prompt.startswith("<system>You are RankLLM") and prompt.endswith("<assistant>")
    capcal = build_prompt(
        "capcal",
        tok,
        "{passages_count} {query}\n{passages_text}numerical identifier e.g., [4] > [2]",
        "q",
        ["a", "b"],
    )
    assert "[A] a\n[B] b\n" in capcal and "alphabetical identifier" in capcal
    with pytest.raises(ValueError):
        build_prompt("other", tok, "", "q", ["a"])


def test_letter_token_ids_take_the_bare_letter_token():
    ids = letter_token_ids(_Tokenizer(), 3)
    assert ids == {1: VOCAB.index("A"), 2: VOCAB.index("B"), 3: VOCAB.index("C")}
    with pytest.raises(ValueError):
        letter_token_ids(_Tokenizer(), 5)  # "E" is not in the vocabulary


def test_letter_probabilities_apply_the_top_k_cut():
    probs = [0.0] * len(VOCAB)
    probs[VOCAB.index("A")], probs[VOCAB.index("B")], probs[VOCAB.index("C")] = 0.5, 0.3, 0.01
    probs[VOCAB.index("x")] = 0.19
    ids = {1: VOCAB.index("A"), 2: VOCAB.index("B"), 3: VOCAB.index("C")}
    assert letter_probabilities(probs, ids, keep_top=3) == {1: 0.5, 2: 0.3}  # C is 4th
    assert letter_probabilities(probs, ids, keep_top=None) == {1: 0.5, 2: 0.3, 3: 0.01}


def test_adaptive_alpha_saturates_for_flat_and_shrinks_for_peaked_distributions():
    assert adaptive_alpha({1: 0.1, 2: 0.1, 3: 0.1}, 3) == pytest.approx(2.0)
    assert adaptive_alpha({1: 0.98, 2: 0.01, 3: 0.01}, 3) < 0.6
    assert adaptive_alpha({1: 1.0}, 1) == 0.0


def test_rank_identifiers_sorts_breaks_ties_and_appends_unscored():
    r = rank_identifiers({3: 0.2, 1: 0.5, 2: 0.5}, n=4)
    assert r.order == [1, 2, 3, 4] and r.scored == 3 and r.alpha == 0.0
    assert r.entropy == pytest.approx(-sum(p * math.log(p) for p in (5 / 12, 5 / 12, 2 / 12)))


def test_one_step_capcal_subtracts_the_prior_above_uniform():
    real = {1: 0.40, 2: 0.35, 3: 0.25}
    prior = {1: 0.60, 2: 0.30, 3: 0.10}  # the model favours [A] regardless of content
    base = rank_identifiers(real, n=3)
    fixed = rank_identifiers(real, n=3, prior=prior, alpha=2.0)
    assert base.order == [1, 2, 3]
    assert fixed.order == [3, 2, 1] and fixed.alpha == 2.0
    adaptive = rank_identifiers(real, n=3, prior=prior, alpha="adaptive")
    assert 0 < adaptive.alpha <= 2.0


def test_ranker_reads_the_second_token_after_a_greedy_first_token():
    model = _Model({"B": 3.0, "A": 2.0, "x": 1.0, "C": 0.0})
    ranker = SingleStepRanker(model, _Tokenizer(), "cpu", keep_top=3)
    scores, first = ranker.letter_scores("prompt", n=3, max_length=100)
    assert first == "["
    assert model.calls[1] == [[VOCAB.index("[")]]  # the greedy first token is fed back
    assert set(scores) == {1, 2}  # C is outside the top 3 tokens ("B", "A", "x")
    assert scores[2] > scores[1]


def test_rank_query_returns_base_and_calibrated_orders():
    model = _Model({"A": 3.0, "B": 2.0, "C": 1.0})
    ranker = SingleStepRanker(model, _Tokenizer(), "cpu", keep_top=None)
    out = rank_query(
        ranker, template="first", prompt_format="", query="q", passages=["p1", "p2", "p3"],
        placeholder="ph", alpha="adaptive", max_length=100,
    )  # fmt: skip
    assert out["base"].order == [1, 2, 3]
    # real and prior come from the same fake logits, so the prior cancels the lead of [A]
    assert out["capcal"].order == [3, 2, 1]
    assert out["first_token"] == "[" and len(model.calls) == 4


def test_prior_is_not_cut_even_when_the_reader_is():
    model = _Model({"A": 3.0, "B": 2.0, "x": 1.5, "C": 1.0})
    ranker = SingleStepRanker(model, _Tokenizer(), "cpu", keep_top=3)
    out = rank_query(
        ranker, template="first", prompt_format="", query="q", passages=["p1", "p2", "p3"],
        placeholder="ph", alpha=2.0, max_length=100,
    )  # fmt: skip
    assert set(out["real"]) == {1, 2}  # [C] is outside the top 3 tokens of the real prompt
    assert set(out["prior"]) == {1, 2, 3}  # but the prior keeps every letter
    assert out["base"].order == [1, 2, 3] and out["base"].scored == 2
