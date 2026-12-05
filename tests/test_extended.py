"""ExtendedCapCal against the authors' classes, on a toy language model (CPU, no weights).

The toy tokenizer is character level (so numbers split into digits, like Qwen's), and the
toy model's next-token logits are a deterministic pseudo-random function of the whole
context. Any difference in what the two implementations feed the model, or in how they
turn probabilities into a ranking, therefore shows up as a different ranking.
"""

import math
import string
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from reproduction.experiments.upstream import build_experiment_config, load_upstream  # noqa: E402
from reproduction.reranking.extended import (  # noqa: E402
    ExtendedSpec,
    build_placeholders,
    extended_class,
    format_prompt,
    identifier_labels,
    label_token_ids,
    make_experiment,
    upstream_joint_prob,
    word_pool,
)

N = 12  # enough for two-digit identifiers, small enough to be fast


# ------------------------------------------------------------------------------ toy model
class ToyTokenizer:
    """One token per printable character; id 0 is padding."""

    def __init__(self):
        self.chars = ["<pad>"] + list(string.printable)
        self.vocab = {c: i for i, c in enumerate(self.chars)}

    def get_vocab(self):
        return dict(self.vocab)

    def encode(self, text, add_special_tokens=False):
        return [self.vocab[c] for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.chars[i] for i in ids if i != 0)

    def __call__(self, text, return_tensors="pt", **_):
        ids = torch.tensor([self.encode(text)])

        class Batch(dict):
            def to(self, device):
                return self

        return Batch(input_ids=ids, attention_mask=torch.ones_like(ids))


class ToyLM:
    """Logits = seeded noise of the full context; the "cache" is the token tuple."""

    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        self.contexts = []  # every context a prediction was made from

    def __call__(self, input_ids=None, attention_mask=None, past_key_values=None, use_cache=True):
        context = tuple(past_key_values or ()) + tuple(input_ids[0].tolist())
        self.contexts.append(context)
        g = torch.Generator().manual_seed(hash(context) % (2**31))
        logits = torch.randn(self.vocab_size, generator=g) * 3.0
        return SimpleNamespace(logits=logits.view(1, 1, -1), past_key_values=context)


@pytest.fixture(scope="module")
def api():
    return load_upstream()


def _config(api, tmp_path, variant, placeholder="This is a placeholder passage for bias testing"):
    reranking = {"depth": N, "max_length": 10**6, "cache_use": True, "placeholder": placeholder}
    return build_experiment_config(
        api,
        repo_id="toy",
        reranking=reranking,
        variant=variant,
        num_queries=1,
        seed=42,
        run_dir=tmp_path,
    )


def _attach(experiment, tokenizer=None, model=None):
    tokenizer = tokenizer or ToyTokenizer()
    experiment.tokenizer = tokenizer
    experiment.model = model or ToyLM(len(tokenizer.chars))
    experiment.resolved_device = torch.device("cpu")
    experiment.use_vllm = False
    experiment.pre_cache_token_ids()
    return experiment


QUERIES = [
    (f"query number {q} about topic {q * 7}", [f"passage {q}-{i} text {i * q}" for i in range(N)])
    for q in range(30)
]


# --------------------------------------------------------------------- exact equivalence
@pytest.mark.parametrize(
    ("theirs", "ours"),
    [
        ({"experiment_type": "adaptive", "bias_rate": 2.0}, {"experiment_type": "extended"}),
        (
            {"experiment_type": "fixed", "bias_rate": 1.5},
            {"experiment_type": "extended", "alpha": "fixed", "alpha_value": 1.5},
        ),
    ],
)
def test_defaults_reproduce_their_rankings(api, tmp_path, theirs, ours):
    upstream = _attach(make_experiment(api, theirs, _config(api, tmp_path, theirs)))
    extended = _attach(make_experiment(api, ours, _config(api, tmp_path, ours)))
    assert type(upstream).__name__ != type(extended).__name__
    for query, passages in QUERIES:
        base = upstream.get_passage_generation(query, passages)
        assert extended.get_passage_generation(query, passages) == base
        cal_theirs = upstream.get_passage_logits_apply_bias_correction(
            query, passages, upstream.args.experiment.bias_rate
        )
        cal_ours = extended.get_passage_logits_apply_bias_correction(query, passages)
        assert cal_ours == cal_theirs
        assert sorted(cal_ours) == list(range(1, N + 1))


def test_calibration_changes_something(api, tmp_path):
    """Guard against a vacuous equivalence test: the toy model must be biasable."""
    v = {"experiment_type": "extended"}
    ext = _attach(make_experiment(api, v, _config(api, tmp_path, v)))
    differs = [
        ext.get_passage_generation(q, p) != ext.get_passage_logits_apply_bias_correction(q, p)
        for q, p in QUERIES
    ]
    assert any(differs)


def test_upstream_scoring_rejects_tokenizers_without_digit_splitting(api, tmp_path):
    class MergedNumbers(ToyTokenizer):
        def __init__(self):
            super().__init__()
            self.chars.append("12")
            self.vocab["12"] = len(self.chars) - 1

        def encode(self, text, add_special_tokens=False):  # "12" is one token anywhere
            parts = text.split("12")
            out = super().encode(parts[0])
            for part in parts[1:]:
                out += [self.vocab["12"], *super().encode(part)]
            return out

    v = {"experiment_type": "extended"}
    ext = make_experiment(api, v, _config(api, tmp_path, v))
    with pytest.raises(ValueError, match="not one token per digit"):
        _attach(ext, tokenizer=MergedNumbers())


class SpacePrefix(ToyTokenizer):
    """Mistral-like: every encoded text starts with a word-initial space marker.

    ``encode("1") == [MARK, "1"]`` but inside ``"> [1]"`` the digit follows ``[`` without
    a marker, as Mistral-7B-v0.3 tokenises it (checked on 2026-12-05).
    """

    def __init__(self):
        super().__init__()
        self.chars.append("\u2581")
        self.mark = self.vocab["\u2581"] = len(self.chars) - 1

    def encode(self, text, add_special_tokens=False):
        return [self.mark, *super().encode(text)] if text else []

    def decode(self, ids, skip_special_tokens=False):
        return "".join(" " if i == self.mark else self.chars[i] for i in ids if i != 0)


def test_label_tokens_are_taken_from_the_prompt_form():
    plain, prefixed = ToyTokenizer(), SpacePrefix()
    rb = plain.vocab["]"]
    assert label_token_ids(plain, "12", rb) == plain.encode("12")  # Qwen-like: unchanged
    assert prefixed.encode("12")[0] == prefixed.mark
    assert label_token_ids(prefixed, "12", rb) == plain.encode("12")  # marker dropped
    assert label_token_ids(prefixed, "A", rb) == plain.encode("A")


def test_space_prefix_tokenizer_matches_their_class_after_the_strip(api, tmp_path):
    """Mistral-style tokenizers: with the runner's strip, ours equals their adaptive class."""
    from reproduction.experiments.upstream import strip_digit_space_tokens

    theirs, ours = (
        {"experiment_type": "adaptive", "bias_rate": 2.0},
        {"experiment_type": "extended"},
    )
    upstream = _attach(make_experiment(api, theirs, _config(api, tmp_path, theirs)), SpacePrefix())
    extended = _attach(make_experiment(api, ours, _config(api, tmp_path, ours)), SpacePrefix())
    assert strip_digit_space_tokens(upstream) > 0
    assert strip_digit_space_tokens(extended) > 0
    for query, passages in QUERIES[:10]:
        assert extended.get_passage_generation(query, passages) == upstream.get_passage_generation(
            query, passages
        )
        cal = upstream.get_passage_logits_apply_bias_correction(query, passages, 2.0)
        assert extended.get_passage_logits_apply_bias_correction(query, passages) == cal


def test_space_prefix_without_the_strip_fails_loudly(api, tmp_path):
    v = {"experiment_type": "extended"}
    ext = _attach(make_experiment(api, v, _config(api, tmp_path, v)), SpacePrefix())
    with pytest.raises(ValueError, match="strip_digit_space_token"):
        ext.check_digit_table()  # what run_upstream calls before the query loop
    query, passages = QUERIES[0]
    with pytest.raises(ValueError, match="strip_digit_space_token"):
        ext.get_passage_generation(query, passages)  # and again at the first scoring call


def test_sequence_scoring_with_space_prefix_skips_the_marker(api, tmp_path):
    v = {"experiment_type": "extended", "id_scoring": "sequence"}
    ext = _attach(make_experiment(api, v, _config(api, tmp_path, v)), SpacePrefix())
    assert all(ext.tokenizer.mark not in toks for toks in ext.label_tokens.values())
    query, passages = QUERIES[0]
    assert sorted(ext.get_passage_logits_apply_bias_correction(query, passages)) == list(
        range(1, N + 1)
    )


# ------------------------------------------------------------------ identifier scoring
def test_sequence_scoring_is_the_full_label_probability(api, tmp_path):
    v = {"experiment_type": "extended", "id_scoring": "sequence"}
    ext = _attach(make_experiment(api, v, _config(api, tmp_path, v)))
    tok, lm = ext.tokenizer, ext.model
    context = tuple(tok.encode("some context ["))
    probs = ext._sequence_probs(context, ext.l_bracket_id, list(range(1, N + 1)))

    def brute(label):
        p, ctx = 1.0, context + (ext.l_bracket_id,)
        for t in tok.encode(label) + [ext.r_bracket_id]:
            out = lm(input_ids=torch.tensor([[]], dtype=torch.long), past_key_values=ctx)
            p *= torch.softmax(out.logits[0, -1], -1)[t].item()
            ctx = ctx + (t,)
        return p

    for c in (1, 5, 10, 12):
        assert probs[c] == pytest.approx(brute(str(c)), rel=1e-5)


def test_upstream_joint_prob_formula():
    cache = {"3|context": 0.5, "]|3,context": 0.4, "1|context": 0.2, "2|1,context": 0.25}
    assert upstream_joint_prob(3, cache) == pytest.approx(0.2)
    assert upstream_joint_prob(12, cache) == pytest.approx(0.05)  # no closing bracket term
    assert upstream_joint_prob(7, cache) == 0.0


def test_alphabetical_identifiers_decode_a_permutation(api, tmp_path):
    v = {"experiment_type": "extended", "identifiers": "alpha", "id_scoring": "sequence"}
    ext = _attach(make_experiment(api, v, _config(api, tmp_path, v)))
    query, passages = QUERIES[0]
    order = ext.get_passage_logits_apply_bias_correction(query, passages)
    assert sorted(order) == list(range(1, N + 1))
    assert ext.label_tokens[1] == ext.tokenizer.encode("A")
    # the model saw "[A] ..." in the prompt and was asked for letters
    prompt = ext.tokenizer.decode(list(ext.model.contexts[0]))
    assert "[A] passage 0-0" in prompt and "alphabetical identifier" in prompt


# ----------------------------------------------------------------------------- brackets
def test_double_bracket_switch(api, tmp_path):
    def scoring_contexts(double):
        v = {"experiment_type": "extended", "double_bracket": double}
        ext = _attach(make_experiment(api, v, _config(api, tmp_path, v)))
        ext.get_passage_generation(*QUERIES[0])
        lb = ext.l_bracket_id
        ends = [c[-2:] for c in ext.model.contexts if c[-1] == lb]
        return sum(e == (lb, lb) for e in ends), len(ends)

    doubled, _ = scoring_contexts(True)
    assert doubled == N  # every step scores after "[[" (their behaviour)
    doubled, single = scoring_contexts(False)
    assert doubled == 0 and single == N  # one "[" per step, read once


# ------------------------------------------------------------------------------- alpha
def test_alpha_schedules(api, tmp_path):
    def alpha(**kw):
        v = {"experiment_type": "extended", **kw}
        return make_experiment(api, v, _config(api, tmp_path, v))._alpha

    h, n = 1.2, 8
    assert alpha()(h, n) == pytest.approx(min(5 * h / math.log(n), 2.0))
    assert alpha(alpha="fixed", alpha_value=0.7)(h, n) == 0.7
    assert alpha(alpha="normalized_entropy", beta=1.0, alpha_cap=None)(h, n) == pytest.approx(
        h / math.log(n)
    )
    assert alpha(alpha="raw_entropy", beta=3.0, alpha_cap=None)(h, n) == pytest.approx(3.6)
    assert alpha(alpha="raw_entropy", beta=3.0, alpha_cap=2.0)(h, n) == 2.0


# ------------------------------------------------------------------------------- traces
def test_trace_records_every_step(api, tmp_path):
    v = {"experiment_type": "extended"}
    ext = _attach(make_experiment(api, v, _config(api, tmp_path, v)))
    query, passages = QUERIES[1]
    base = ext.get_passage_generation(query, passages)
    cal = ext.get_passage_logits_apply_bias_correction(query, passages)
    trace = ext.take_trace()
    assert [s["chosen"] for s in trace["base"]] == base
    assert [s["chosen"] for s in trace["capcal"]] == cal
    first = trace["capcal"][0]
    assert first["candidates"] == list(range(1, N + 1))
    assert len(first["real"]) == len(first["same"]) == N
    assert "same" not in trace["base"][0]
    assert ext.take_trace() is None  # cleared


# ------------------------------------------------------------------------ placeholders
def test_build_placeholders():
    tok = ToyTokenizer()
    passages = ["abc", "defgh", "ij"]
    pool = word_pool(tok)

    def build(kind, **kw):
        spec = ExtendedSpec(placeholder=kind, **kw)
        return build_placeholders(
            spec, passages, tok, default_text="DEFAULT", seed_text="q", pool=pool
        )

    assert build("fixed") == ["DEFAULT"] * 3
    assert build("fixed", placeholder_text="This is a placeholder") == ["This is a placeholder"] * 3
    assert build("passage1") == ["abc"] * 3
    assert build("empty") == [" "] * 3
    assert build("space", placeholder_length=20) == [" " * 20] * 3
    assert build("space_len1") == [" " * 3] * 3
    assert build("space_leni") == [" " * 3, " " * 5, " " * 2]
    rand = build("random", placeholder_length=6)
    assert len(set(rand)) == 1 and len(rand[0]) == 6 and rand[0].isalpha()
    assert build("random", placeholder_length=6) == rand  # seeded by the query
    assert [len(p) for p in build("random_leni")] == [3, 5, 2]
    assert len(set(build("random_len1"))) == 1


def test_spec_validation():
    with pytest.raises(ValueError, match="only handles numeric"):
        ExtendedSpec(identifiers="alpha")
    with pytest.raises(ValueError, match="placeholder"):
        ExtendedSpec(placeholder="nonsense")
    with pytest.raises(ValueError, match="unknown keys"):
        ExtendedSpec.from_variant({"experiment_type": "extended", "alfa": "fixed"})
    assert ExtendedSpec.from_variant({"experiment_type": "extended", "bias_rate": 2.0}) == (
        ExtendedSpec()
    )


def test_numeric_prompt_is_their_prompt(api):
    from src.util import RankLLM_format  # their module, importable after load_upstream

    fmt = api.ModelConfig().prompt_format
    passages = ["first passage", "second passage"]
    ours = format_prompt(fmt, "q?", passages, identifier_labels("numeric", 2), "numeric")
    assert ours == RankLLM_format(passages, "q?", fmt)
    alpha = format_prompt(fmt, "q?", passages, identifier_labels("alpha", 2), "alpha")
    assert "[A] first passage\n[B] second passage\n" in alpha and "[D] > [B]" in alpha


def test_extended_class_is_built_once(api):
    assert extended_class(api) is extended_class(api)


# ------------------------------------------------------------------------------ configs
@pytest.mark.parametrize("name", ["table3", "table4", "ablation-alpha", "family-bias"])
def test_experiment_configs_parse(name):
    from reproduction.config import load_experiment
    from reproduction.data.registry import get_dataset

    exp = load_experiment(name)
    for variant in exp["variants"].values():
        assert variant["experiment_type"] == "extended"
        ExtendedSpec.from_variant(variant)
    for dataset in exp["datasets"]:
        get_dataset(dataset)
    for model, rows in exp.get("paper", {}).items():
        assert model in exp["models"]
        assert set(rows) <= set(exp["variants"])


def test_aggregate_uses_per_variant_paper_rows():
    import pandas as pd

    from reproduction.config import load_experiment
    from reproduction.experiments.aggregate import table_for

    exp = load_experiment("table3")
    df = pd.DataFrame(
        [
            {
                "model": "qwen3-0.6b",
                "dataset": "dl21",
                "variant": "empty",
                "seed": 42,
                "scorer": "pool",
                "system": s,
                "nDCG@10": v,
            }
            for s, v in (("base", 0.6), ("capcal", 0.7))
        ]
    )
    t = table_for(df, exp, "qwen3-0.6b", "empty", "pool", 42, ["dl21"])
    assert t.loc["capcal (paper)", "DL21"] == 0.6350
    assert t.loc["base (paper)", "DL21"] == 0.6278
