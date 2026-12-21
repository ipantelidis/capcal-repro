"""Single-step listwise ranking from the first identifier token, with a one-step CapCal.

FIRST (Reddy et al., 2024) and DebiasFirst (Qiao et al., 2026) do not generate the whole
permutation. Their inference, as released in the DebiasFirst repository, works like this:
the prompt lists the passages with letter identifiers ``[A]`` to ``[T]``; the model generates
two tokens greedily, ``[`` and a letter; the probabilities of the letters at that second
token are the ranking scores. Only the 30 most likely tokens are kept, so a letter outside
them gets no score and keeps its input order at the end.

This module re-implements that reading in plain ``transformers`` and adds a one-step CapCal:
the same prompt with every passage replaced by a placeholder gives a prior over the letters,
and the calibrated score is ``P(letter | real) - alpha * (prior(letter) - 1/N)``, with
``alpha`` fixed or the released entropy rule ``min(5 * H / log N, 2)``. Two prompt templates
are available: ``first``, the DebiasFirst prompt through the model's own chat template, and
``capcal``, the authors' RankLLM prompt with literal role tags and letter labels. Their
``fix_text`` call (ftfy) is not reproduced.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from reproduction.reranking.extended import format_prompt, identifier_labels

SYSTEM_MESSAGE = (
    "You are RankLLM, an intelligent assistant that can rank passages based on their "
    "relevancy to the query"
)
MAX_PASSAGE_WORDS = 300  # their ``max_length``
TEMPLATES = ("first", "capcal")
KEEP_TOP_DEFAULT = 30  # their ``logprobs=30``


# ------------------------------------------------------------------------------- prompts
def letters(n: int) -> list[str]:
    return identifier_labels("alpha", n)


def clean_passage(text: str) -> str:
    """Their passage cleaning: drop the RankLLM title marker, cut to 300 words, hide ``[X]``."""
    text = text.replace("Title: Content: ", "").strip()
    text = " ".join(text.split()[:MAX_PASSAGE_WORDS])
    return re.sub(r"\[([A-z]+)\]", r"(\1)", text)


def first_user_message(query: str, passages: Sequence[str]) -> str:
    """The user turn of the DebiasFirst prompt (``variable_passages=True``)."""
    n = len(passages)
    lines = [
        f"I will provide you with {n} passages, each indicated by a alphabetical identifier "
        f"[]. Rank the passages based on their relevance to the search query: {query}.\n"
    ]
    for label, passage in zip(letters(n), passages, strict=True):
        lines.append(f"[{label}] {clean_passage(passage)}")
    lines.append(
        f"Search Query: {query}.\nRank the {n} passages above based on their relevance to "
        "the search query. All the passages should be included and listed using "
        "identifiers, in descending order of relevance. The output format should be [] > "
        "[], e.g., [B] > [A], Only respond with the ranking results, do not say any word or "
        "explain."
    )
    return "\n".join(lines)


def build_prompt(
    template: str, tokenizer, prompt_format: str, query: str, passages: Sequence[str]
) -> str:
    """The full text fed to the model, before the generated ``[``."""
    if template == "first":
        user = first_user_message(query, passages)
        if "system" in (tokenizer.chat_template or ""):
            messages = [
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": user},
            ]
        else:
            messages = [{"role": "user", "content": SYSTEM_MESSAGE + "\n " + user}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if template == "capcal":
        return format_prompt(prompt_format, query, list(passages), letters(len(passages)), "alpha")
    raise ValueError(f"unknown template {template!r}; allowed: {TEMPLATES}")


# --------------------------------------------------------------------------------- scores
def letter_token_ids(tokenizer, n: int) -> dict[int, int]:
    """Identifier ``i`` (1-based) -> the id of the token whose string form is exactly its letter.

    Their reader keeps tokens that decode to one alphabetic character. After ``[`` the model
    writes the bare letter token; the space-prefixed variant and byte tokens decode to the
    same character but are not what is generated, so they are excluded here.
    """
    out = {}
    for i, label in enumerate(letters(n), start=1):
        ids = [t for t in tokenizer.convert_tokens_to_ids([label]) if t is not None]
        if not ids or tokenizer.convert_ids_to_tokens(ids[0]) != label:
            raise ValueError(f"no bare token for identifier {label!r} in this tokenizer")
        out[i] = ids[0]
    return out


def letter_probabilities(
    probs: Sequence[float], token_ids: dict[int, int], keep_top: int | None
) -> dict[int, float]:
    """Probability of each identifier's letter, restricted to the ``keep_top`` most likely tokens.

    ``probs`` is the full next-token distribution. Identifiers whose letter is outside the
    top ``keep_top`` tokens are absent from the result, as in their reader.
    """
    if keep_top is not None:
        ranked = sorted(range(len(probs)), key=lambda t: -probs[t])[:keep_top]
        allowed = set(ranked)
    else:
        allowed = None
    return {i: float(probs[t]) for i, t in token_ids.items() if allowed is None or t in allowed}


def entropy(values: Sequence[float]) -> float:
    """Their ``calculate_entropy``: normalise by the sum, then Shannon entropy in nats."""
    total = sum(values)
    if total <= 0:
        return 0.0
    return -sum(v / total * math.log(v / total) for v in values if v > 0)


def adaptive_alpha(real: dict[int, float], n: int, cap: float = 2.0, scale: float = 5.0) -> float:
    """Their released rule ``min(scale * H / log N, cap)``."""
    if n <= 1:
        return 0.0
    return min(scale * entropy(list(real.values())) / math.log(n), cap)


@dataclass(frozen=True)
class Ranking:
    order: list[int]  # identifiers, best first; unscored ones appended in input order
    scored: int  # how many identifiers had a letter in the kept tokens
    alpha: float  # 0 for the uncalibrated ranking
    entropy: float


def rank_identifiers(
    real: dict[int, float], n: int, prior: dict[int, float] | None = None, alpha: str | float = 0.0
) -> Ranking:
    """Sort the identifiers by score. ``prior`` and ``alpha`` add the one-step CapCal term."""
    if alpha == "adaptive":
        strength = adaptive_alpha(real, n) if prior is not None else 0.0
    else:
        strength = float(alpha) if prior is not None else 0.0
    uniform = 1.0 / n
    scores = {}
    for i, p in real.items():
        bias = (prior.get(i, 0.0) - uniform) if prior is not None else 0.0
        scores[i] = p - strength * bias
    ranked = sorted(scores, key=lambda i: (-scores[i], i))  # first maximum wins ties
    rest = [i for i in range(1, n + 1) if i not in scores]
    return Ranking(ranked + rest, len(scores), strength, entropy(list(real.values())))


# ---------------------------------------------------------------------------- the model
class SingleStepRanker:
    """Greedy first token, then the distribution of the second token, as their reader does."""

    def __init__(self, model, tokenizer, device, keep_top: int | None = KEEP_TOP_DEFAULT):
        self.model, self.tokenizer, self.device, self.keep_top = model, tokenizer, device, keep_top
        self._ids: dict[int, dict[int, int]] = {}

    def token_ids(self, n: int) -> dict[int, int]:
        if n not in self._ids:
            self._ids[n] = letter_token_ids(self.tokenizer, n)
        return self._ids[n]

    def second_token_distribution(self, prompt: str, max_length: int) -> tuple[int, list[float]]:
        """``(first generated token id, probabilities over the vocabulary at the next step)``."""
        import torch

        enc = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=max_length
        ).to(self.device)
        with torch.no_grad():
            out = self.model(**enc, use_cache=True)
            first = int(out.logits[0, -1].argmax())
            nxt = self.model(
                input_ids=torch.tensor([[first]], device=self.device),
                past_key_values=out.past_key_values,
                use_cache=True,
            )
            probs = torch.softmax(nxt.logits[0, -1].float(), dim=-1)
        return first, probs.tolist()

    def letter_scores(
        self, prompt: str, n: int, max_length: int, keep_top: int | None | str = "default"
    ) -> tuple[dict[int, float], str]:
        """Letter probabilities and the decoded first token. ``keep_top=None`` keeps every letter."""
        first, probs = self.second_token_distribution(prompt, max_length)
        cut = self.keep_top if keep_top == "default" else keep_top
        return (
            letter_probabilities(probs, self.token_ids(n), cut),
            self.tokenizer.decode([first], skip_special_tokens=False),
        )


def load_model(repo_id: str, device: str = "cuda"):
    """fp32 weights, as the authors' loader uses; offline, pinned through the cache refs."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo_id, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        repo_id, local_files_only=True, torch_dtype=torch.float32
    ).to(device)
    model.eval()
    return model, tokenizer


def rank_query(
    ranker: SingleStepRanker,
    *,
    template: str,
    prompt_format: str,
    query: str,
    passages: Sequence[str],
    placeholder: str,
    alpha: str | float,
    max_length: int,
) -> dict[str, Any]:
    """Base and one-step CapCal rankings of one candidate list."""
    n = len(passages)
    real_prompt = build_prompt(template, ranker.tokenizer, prompt_format, query, passages)
    real, first = ranker.letter_scores(real_prompt, n, max_length)
    prior_prompt = build_prompt(template, ranker.tokenizer, prompt_format, query, [placeholder] * n)
    # The top-k cut belongs to their reader of the real ranking; the prior is the model's
    # actual letter distribution on the placeholder prompt, so no cut here.
    prior, _ = ranker.letter_scores(prior_prompt, n, max_length, keep_top=None)
    base = rank_identifiers(real, n)
    capcal = rank_identifiers(real, n, prior=prior, alpha=alpha)
    return {
        "base": base,
        "capcal": capcal,
        "first_token": first,
        "real": real,
        "prior": prior,
    }
