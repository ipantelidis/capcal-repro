"""Configurable CapCal decoding for the design-choice and position-bias analyses.

The authors' release fixes everything Tables 3 and 4 of the paper vary: one placeholder
string repeated at every position, numeric identifiers scored with digit-specific
arithmetic, and the adaptive rule ``alpha = min(5 * H / log N, 2)``. This module adds
:class:`ExtendedCapCal`, a subclass of their adaptive class (``LLMExp_DynamicBias``) that
re-implements only the decoding loop and makes each of those choices a parameter:

* ``placeholder``  what replaces every passage in the content-agnostic prompt (Table 3);
* ``identifiers``  numeric ``[1]..[20]`` or alphabetical ``[A]..[T]`` labels (Table 4);
* ``id_scoring``   ``upstream`` reproduces their identifier probability exactly (it needs a
  tokenizer that splits numbers into digits); ``sequence`` is the full product
  ``P(label tokens, "]")`` and works for any label and any tokenizer. Label tokens are
  taken as the model writes them after ``[`` (see :func:`label_token_ids`);
* ``alpha``        fixed, their adaptive rule, normalised or raw entropy times ``beta``
  (the paper writes ``alpha_k = beta * H``; the code uses the normalised, capped form);
* ``double_bracket`` their scoring feeds ``[`` once into the cache and once more as the
  scoring input, so identifiers are scored after ``[[``. ``true`` keeps that, ``false``
  scores after a single ``[``;
* ``record_trace`` per decoding step: remaining candidates, P(d | x), P(d | x_empty),
  entropy, alpha and the chosen identifier, for both the base and the calibrated pass.

With the defaults it produces exactly the rankings of their adaptive class, and with
``alpha: fixed`` those of their fixed class; ``tests/test_extended.py`` checks both on a
toy language model. Their code is used as-is for everything outside the loop: model
loading, token caches, ``calculate_sequence_prob``, ``calculate_entropy``,
``get_dynamic_rate``, ``_feed_tokens``, ``process_single_query`` and ``save_results``.

Placeholder lengths (``placeholder_length``, ``len[1]``, ``len[i]``) are counted in tokens
of the model's tokenizer. ``space`` placeholders are that many space characters; ``random``
placeholders are that many random word tokens (ASCII letters only, so no brackets or digits
that could be mistaken for identifiers), seeded by the query text, and are re-tokenised
inside the prompt, so their token count can differ slightly. The paper does not specify
either choice.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import random
import string
from dataclasses import dataclass
from typing import Any

PLACEHOLDERS = (
    "fixed",  # one string at every position (theirs); text from placeholder_text
    "passage1",  # the first candidate's text at every position
    "empty",  # a single space
    "space",  # placeholder_length spaces
    "random",  # placeholder_length random word tokens, the same at every position
    "space_len1",  # as many spaces as passage 1 has tokens
    "random_len1",  # as many random tokens as passage 1 has, the same at every position
    "space_leni",  # position i: as many spaces as passage i has tokens
    "random_leni",  # position i: as many random tokens as passage i has
)
IDENTIFIERS = ("numeric", "alpha")
ID_SCORING = ("upstream", "sequence")
ALPHAS = ("upstream", "fixed", "normalized_entropy", "raw_entropy")

# Keys of a variant that belong to the runner, not to the spec.
_RUNNER_KEYS = {"experiment_type", "bias_rate"}


@dataclass(frozen=True)
class ExtendedSpec:
    placeholder: str = "fixed"
    placeholder_text: str | None = None  # None: the experiment's reranking.placeholder
    placeholder_length: int = 20
    identifiers: str = "numeric"
    id_scoring: str = "upstream"
    alpha: str = "upstream"
    alpha_value: float = 2.0  # alpha: fixed
    beta: float = 5.0  # alpha: normalized_entropy / raw_entropy
    alpha_cap: float | None = 2.0  # upper bound for the entropy schedules (None: no cap)
    double_bracket: bool = True
    record_trace: bool = True

    def __post_init__(self) -> None:
        for name, allowed in (
            ("placeholder", PLACEHOLDERS),
            ("identifiers", IDENTIFIERS),
            ("id_scoring", ID_SCORING),
            ("alpha", ALPHAS),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r}; allowed: {allowed}")
        if self.identifiers != "numeric" and self.id_scoring == "upstream":
            raise ValueError("id_scoring 'upstream' only handles numeric identifiers")
        if self.placeholder_length < 1:
            raise ValueError("placeholder_length must be positive")

    @classmethod
    def from_variant(cls, variant: dict[str, Any]) -> ExtendedSpec:
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(variant) - known - _RUNNER_KEYS
        if unknown:
            raise ValueError(f"unknown keys in extended variant: {sorted(unknown)}")
        return cls(**{k: v for k, v in variant.items() if k in known})


# ----------------------------------------------------------------------- prompt helpers
def identifier_labels(scheme: str, n: int) -> list[str]:
    if scheme == "numeric":
        return [str(i) for i in range(1, n + 1)]
    if scheme == "alpha":
        if n > 26:
            raise ValueError(f"alphabetical identifiers support at most 26 passages, got {n}")
        return list(string.ascii_uppercase[:n])
    raise ValueError(scheme)


# Their template describes the identifiers; for letters, the two numeric mentions change.
_ALPHA_EDITS = (
    ("numerical identifier", "alphabetical identifier"),
    ("e.g., [4] > [2]", "e.g., [D] > [B]"),
)


def format_prompt(
    prompt_format: str, query: str, passages: list[str], labels: list[str], scheme: str
) -> str:
    """Their ``RankLLM_format`` with arbitrary labels (identical output for numeric labels)."""
    if scheme == "alpha":
        for old, new in _ALPHA_EDITS:
            if old not in prompt_format:
                raise ValueError(f"prompt template no longer contains {old!r}")
            prompt_format = prompt_format.replace(old, new)
    passages_text = "".join(f"[{label}] {p}\n" for label, p in zip(labels, passages, strict=True))
    return prompt_format.format(
        passages_count=len(passages), query=query, passages_text=passages_text
    )


def word_pool(tokenizer) -> list[int]:
    """Token ids that decode to a space-prefixed ASCII word (fallback: any ASCII letters)."""
    words, letters = [], []
    for token_id in sorted(set(tokenizer.get_vocab().values())):
        text = tokenizer.decode([token_id])
        core = text.strip()
        if core.isascii() and core.isalpha():
            letters.append(token_id)
            if text.startswith(" ") and len(core) >= 2:
                words.append(token_id)
    pool = words or letters
    if not pool:
        raise ValueError("tokenizer has no plain-letter tokens for random placeholders")
    return pool


def _rng(seed_text: str) -> random.Random:
    return random.Random(int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:16], 16))


def build_placeholders(
    spec: ExtendedSpec,
    passages: list[str],
    tokenizer,
    *,
    default_text: str,
    seed_text: str,
    pool: list[int] | None = None,
) -> list[str]:
    """The content-agnostic passages, one per position."""
    n = len(passages)
    kind = spec.placeholder

    def n_tokens(text: str) -> int:
        return max(1, len(tokenizer.encode(text, add_special_tokens=False)))

    rng = _rng(seed_text)

    def random_text(length: int) -> str:
        if pool is None:
            raise ValueError("random placeholders need a word pool")
        return tokenizer.decode([rng.choice(pool) for _ in range(length)]).strip()

    if kind == "fixed":
        return [spec.placeholder_text if spec.placeholder_text is not None else default_text] * n
    if kind == "passage1":
        return [passages[0]] * n
    if kind == "empty":
        return [" "] * n
    if kind == "space":
        return [" " * spec.placeholder_length] * n
    if kind == "random":
        return [random_text(spec.placeholder_length)] * n
    if kind == "space_len1":
        return [" " * n_tokens(passages[0])] * n
    if kind == "random_len1":
        return [random_text(n_tokens(passages[0]))] * n
    if kind == "space_leni":
        return [" " * n_tokens(p) for p in passages]
    if kind == "random_leni":
        return [random_text(n_tokens(p)) for p in passages]
    raise ValueError(kind)


def upstream_joint_prob(num: int, prob_cache: dict[str, float]) -> float:
    """Their identifier probability (``joint_prob`` in ``llm_utils.py``), verbatim.

    One-digit ids: P(d) * P("]" | d). Two-digit ids: P(d1) * P(d2 | d1), without the
    closing bracket.
    """
    if num < 10:
        return prob_cache.get(f"{num}|context", 0.0) * prob_cache.get(f"]|{num},context", 0.0)
    s = str(num)
    return prob_cache.get(f"{s[0]}|context", 0.0) * prob_cache.get(f"{s[1]}|{s[0]},context", 0.0)


def label_token_ids(tokenizer, label: str, r_bracket_id: int) -> list[int]:
    """Token ids of ``label`` as the model writes it after an opening bracket.

    The decoder feeds ``>``, then ``[``, then the label, then ``]`` as separate pieces, so
    the label must be scored as the tokens that follow ``[`` in ``"> [label]"``. Encoding the
    label alone is wrong for tokenizers that add a word-initial space marker: Mistral encodes
    ``"1"`` as ``["▁", "1"]`` and ``"A"`` as ``["▁A"]``, but ``"> [1]"`` as
    ``["▁>", "▁[", "1", "]"]``. For Qwen3, Gemma 3 and Llama 3 both forms agree (checked on
    2026-12-05).
    """
    prefix = tokenizer.encode("> [", add_special_tokens=False)
    full = tokenizer.encode(f"> [{label}]", add_special_tokens=False)
    if full[: len(prefix)] != prefix or full[-1] != r_bracket_id or len(full) < len(prefix) + 2:
        raise ValueError(
            f"cannot isolate the tokens of label {label!r}: '> [{label}]' encodes as {full}, "
            f"'> [' as {prefix}, ']' as {r_bracket_id}"
        )
    return full[len(prefix) : -1]


def _r(x: float) -> float:
    return float(f"{x:.6g}")


# ---------------------------------------------------------------------------- the class
_CLASS: type | None = None


def extended_class(api) -> type:
    """:class:`ExtendedCapCal`, built once on top of the authors' adaptive class."""
    global _CLASS
    if _CLASS is not None:
        return _CLASS

    import torch
    import torch.nn.functional as F  # noqa: N812

    class ExtendedCapCal(api.LLMExp_AdaptiveBias):
        def __init__(self, args, spec: ExtendedSpec):
            super().__init__(args)
            self.spec = spec
            self.label_tokens: dict[int, list[int]] = {}
            self._digit_tokens: dict[str, list[int]] = {}
            self.pool: list[int] | None = None
            self._trace: dict[str, Any] = {}

        # ---------------------------------------------------------------- token tables
        def pre_cache_token_ids(self):
            super().pre_cache_token_ids()  # their bracket / digit ids
            n = int(self.args.experiment.passages_per_query)
            labels = identifier_labels(self.spec.identifiers, n)
            self.label_tokens = {
                i: label_token_ids(self.tokenizer, label, self.r_bracket_id)
                for i, label in enumerate(labels, start=1)
            }
            self._digit_tokens = {}
            if self.spec.id_scoring == "upstream":
                digit = {
                    d: label_token_ids(self.tokenizer, d, self.r_bracket_id) for d in "0123456789"
                }
                self._digit_tokens = digit
                for i, toks in self.label_tokens.items():
                    if toks != [t for c in str(i) for t in digit[c]] or any(
                        len(digit[c]) != 1 for c in str(i)
                    ):
                        raise ValueError(
                            f"tokenizer encodes {i} as {toks}, not one token per digit; "
                            "their identifier scoring would be wrong; use id_scoring: sequence"
                        )
            if self.spec.placeholder.startswith("random"):
                self.pool = word_pool(self.tokenizer)

        # ------------------------------------------------- the two entry points they call
        def get_passage_generation(self, query: str, passages: list[str]) -> list[int]:
            order, steps = self._decode(query, passages, None)
            self._trace["base"] = steps
            return order

        def get_passage_logits_apply_bias_correction(
            self, query: str, passages: list[str], bias_rate: float = 1.0
        ) -> list[int]:
            placeholders = build_placeholders(
                self.spec,
                passages,
                self.tokenizer,
                default_text=self.args.experiment.same_passage_text,
                seed_text=query,
                pool=self.pool,
            )
            order, steps = self._decode(query, passages, placeholders)
            self._trace["capcal"] = steps
            return order

        def take_trace(self) -> dict[str, Any] | None:
            """Steps of the last query's two passes (None when recording is off)."""
            trace, self._trace = self._trace, {}
            return trace if self.spec.record_trace and trace else None

        # -------------------------------------------------------------------- decoding
        def _prefill(self, prompt: str):
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.args.model.max_length,
            ).to(self.resolved_device)
            with torch.no_grad():
                return self.model(**inputs, use_cache=True).past_key_values

        def _decode(self, query: str, passages: list[str], placeholders: list[str] | None):
            spec = self.spec
            labels = identifier_labels(spec.identifiers, len(passages))
            fmt = self.args.model.prompt_format
            real_past = self._prefill(format_prompt(fmt, query, passages, labels, spec.identifiers))
            same_past = (
                self._prefill(format_prompt(fmt, query, placeholders, labels, spec.identifiers))
                if placeholders is not None
                else None
            )

            candidates = list(range(1, len(passages) + 1))
            order: list[int] = []
            steps: list[dict[str, Any]] = []
            for step in range(len(passages)):
                if step > 0:
                    real_past, same_past = self._feed_tokens([self.gt_id], real_past, same_past)
                bracket = self.l_bracket_id if step == 0 else self.l_bracket_id_with_special_tokens
                if spec.double_bracket:
                    real_past, same_past = self._feed_tokens([bracket], real_past, same_past)
                    start = self.l_bracket_id  # fed again by the scoring call: "[["
                else:
                    start = bracket  # fed only by the scoring call: "["

                real = self._score(real_past, start, candidates)
                entropy = self.calculate_entropy(list(real.values()))
                if same_past is None:
                    same, alpha, scores = None, 0.0, real
                else:
                    same = self._score(same_past, start, candidates)
                    alpha = self._alpha(entropy, len(candidates))
                    uniform = 1.0 / len(candidates)
                    scores = {c: real[c] - alpha * (same[c] - uniform) for c in candidates}
                best = max(scores, key=scores.get)  # first maximum, as theirs
                order.append(best)
                if spec.record_trace:
                    row = {
                        "candidates": list(candidates),
                        "real": [_r(real[c]) for c in candidates],
                        "entropy": _r(entropy),
                        "chosen": best,
                    }
                    if same is not None:
                        row["same"] = [_r(same[c]) for c in candidates]
                        row["alpha"] = _r(alpha)
                    steps.append(row)

                tokens = ([] if spec.double_bracket else [bracket]) + self.label_tokens[best]
                real_past, same_past = self._feed_tokens(
                    tokens + [self.r_bracket_id], real_past, same_past
                )
                candidates.remove(best)
            return order, steps

        def _alpha(self, entropy: float, n: int) -> float:
            spec = self.spec
            if spec.alpha == "upstream":
                return self.get_dynamic_rate(entropy, n)  # theirs: min(5 H / log N, 2)
            if spec.alpha == "fixed":
                return float(spec.alpha_value)
            if spec.alpha == "normalized_entropy":
                value = spec.beta * entropy / math.log(n) if n > 1 else 0.0
            else:  # raw_entropy, the paper's alpha_k = beta * H
                value = spec.beta * entropy
            return min(value, spec.alpha_cap) if spec.alpha_cap is not None else value

        # ------------------------------------------------------- identifier probabilities
        def _score(self, past, start: int, candidates: list[int]) -> dict[int, float]:
            if self.spec.id_scoring == "upstream":
                if self._digit_tokens:
                    self.check_digit_table()
                cache = self.calculate_sequence_prob(past, start)  # theirs
                return {c: upstream_joint_prob(c, cache) for c in candidates}
            return self._sequence_probs(past, start, candidates)

        def check_digit_table(self) -> None:
            """Their scorer reads ``candidate_tokens_map[d][0]``; it must be the digit itself.

            The runner calls it after applying ``strip_digit_space_token`` (model config) to
            their table, which happens after ``pre_cache_token_ids``; the first scoring call
            repeats it for other callers. Without that flag a Mistral-style tokenizer leaves
            the space marker first and every identifier gets the same probability.
            """
            for d, ours in self._digit_tokens.items():
                theirs = self.candidate_tokens_map[int(d)][0]
                if [theirs] != ours:
                    raise ValueError(
                        f"their identifier table starts digit {d} with token {theirs}, the "
                        f"prompt writes {ours}; set strip_digit_space_token: true in the "
                        "model config"
                    )
            self._digit_tokens = {}  # checked once per pre_cache_token_ids

        def _sequence_probs(self, past, start: int, candidates: list[int]) -> dict[int, float]:
            """P(label tokens, "]" | context), sharing forward passes between common prefixes."""
            seqs = {c: (*self.label_tokens[c], self.r_bracket_id) for c in candidates}
            probs = dict.fromkeys(candidates, 1.0)

            def visit(prefix: tuple[int, ...], cache, token: int) -> None:
                inp = torch.tensor([[token]], device=self.resolved_device)
                with torch.no_grad():
                    out = self.model(
                        input_ids=inp,
                        use_cache=True,
                        past_key_values=self.clone_dynamic_cache(cache),
                    )
                dist = F.softmax(out.logits[:, -1, :], dim=-1)[0]
                k = len(prefix)
                group = [c for c, s in seqs.items() if s[:k] == prefix]
                for c in group:
                    probs[c] *= dist[seqs[c][k]].item()
                for nxt in dict.fromkeys(seqs[c][k] for c in group if len(seqs[c]) > k + 1):
                    visit((*prefix, nxt), out.past_key_values, nxt)

            visit((), past, start)
            return probs

    _CLASS = ExtendedCapCal
    return _CLASS


def make_experiment(api, variant: dict[str, Any], config):
    """Their class for ``fixed`` / ``adaptive`` variants, ours for ``extended``."""
    if variant["experiment_type"] == "extended":
        return extended_class(api)(config, ExtendedSpec.from_variant(variant))
    return api.experiment_class(variant["experiment_type"])(config)
