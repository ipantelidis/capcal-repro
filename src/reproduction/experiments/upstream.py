"""Bridge to the authors' code in ``third_party/capcal_upstream``.

The authors' package is imported as-is from the submodule; nothing in it is modified or
re-implemented here. This module only

* makes their code importable (their modules import a top-level package named ``src``,
  which must resolve to ``third_party/capcal_upstream/code/src`` and not to our ``src/``
  folder, hence the explicit ``sys.path`` handling),
* builds their configuration object with exactly the values their released scripts pass,
* converts our :class:`~reproduction.data.schema.RankingInstance` into their
  ``BaseQuery`` and their 1-based identifier rankings back into candidate positions,
* wraps their scorer so that the rankings their ``process_single_query`` computes, but does
  not return, can be captured without touching their control flow.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reproduction import paths
from reproduction.data.schema import RankingInstance

UPSTREAM_CODE_DIR: Path = paths.UPSTREAM_ROOT / "code"


# ------------------------------------------------------------------------------ import
@dataclass(frozen=True)
class UpstreamAPI:
    """The handful of upstream symbols the adapter uses."""

    ConfigBase: type
    DataConfig: type
    ExpConfig: type
    LogConfig: type
    ModelConfig: type
    BaseQuery: type
    LLMExp_FixedBias: type
    LLMExp_AdaptiveBias: type
    create_ir_metrics: Any
    set_seed: Any

    def experiment_class(self, experiment_type: str) -> type:
        classes = {"fixed": self.LLMExp_FixedBias, "adaptive": self.LLMExp_AdaptiveBias}
        try:
            return classes[experiment_type]
        except KeyError as exc:
            raise ValueError(f"unknown upstream experiment_type {experiment_type!r}") from exc


_API: UpstreamAPI | None = None


def upstream_commit() -> str:
    """Commit of the submodule checkout, recorded in every manifest."""
    out = subprocess.run(
        ["git", "-C", str(paths.UPSTREAM_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


def load_upstream() -> UpstreamAPI:
    """Import the authors' modules (once) and return the symbols we rely on."""
    global _API
    if _API is not None:
        return _API
    if not (UPSTREAM_CODE_DIR / "src" / "llm_utils.py").exists():
        raise RuntimeError(
            f"upstream code not found under {UPSTREAM_CODE_DIR}; "
            "run `git submodule update --init` first"
        )
    # Their ``src`` package must shadow anything else called ``src`` (e.g. our source
    # folder picked up as a namespace package when the repo root is on sys.path).
    for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        del sys.modules[name]
    if str(UPSTREAM_CODE_DIR) in sys.path:
        sys.path.remove(str(UPSTREAM_CODE_DIR))
    sys.path.insert(0, str(UPSTREAM_CODE_DIR))

    from src.abstract_dl import BaseQuery  # noqa: I001  (upstream import order)
    from src.BaseConfig import ConfigBase, DataConfig, ExpConfig, LogConfig, ModelConfig
    from src.ir_metrics_wrapper import create_ir_metrics
    from src.llm_utils import LLMExp_AdaptiveBias, LLMExp_FixedBias
    from src.util import set_seed

    _API = UpstreamAPI(
        ConfigBase=ConfigBase,
        DataConfig=DataConfig,
        ExpConfig=ExpConfig,
        LogConfig=LogConfig,
        ModelConfig=ModelConfig,
        BaseQuery=BaseQuery,
        LLMExp_FixedBias=LLMExp_FixedBias,
        LLMExp_AdaptiveBias=LLMExp_AdaptiveBias,
        create_ir_metrics=create_ir_metrics,
        set_seed=set_seed,
    )
    return _API


# ------------------------------------------------------------------------- configuration
def build_experiment_config(
    api: UpstreamAPI,
    *,
    repo_id: str,
    reranking: dict[str, Any],
    variant: dict[str, Any],
    num_queries: int,
    seed: int,
    run_dir: Path,
):
    """Their ``ConfigBase`` filled as ``run_qwen_suite.sh`` + ``main.py`` would fill it.

    Field by field: ``model_name``, ``device=auto``, ``max_length``, ``cache_use`` and the
    experiment parameters are the script's values; ``prompt_format`` keeps their default
    template; ``local_files_only`` is True because jobs run offline on pinned snapshots;
    the log goes to the run directory at WARNING level (at INFO their logger writes both
    full prompts for every query) and never into the submodule checkout.
    """
    upstream_dir = run_dir / "upstream"
    upstream_dir.mkdir(parents=True, exist_ok=True)
    model = api.ModelConfig(
        model_name=repo_id,
        local_files_only=True,
        device="auto",
        max_length=int(reranking["max_length"]),
        cache_use=bool(reranking["cache_use"]),
    )
    experiment = api.ExpConfig(
        num_queries=num_queries,
        passages_per_query=int(reranking["depth"]),
        seed=seed,
        # extended variants may omit it; their adaptive rule falls back to it only for N = 1
        bias_rate=float(variant.get("bias_rate", 2.0)),
        experiment_type=str(variant["experiment_type"]),
        same_passage_text=str(reranking["placeholder"]),
    )
    data = api.DataConfig(data_dir=str(paths.candidates_dir()), output_dir=upstream_dir)
    log = api.LogConfig(
        level=logging.WARNING,
        name="upstream",
        directory=upstream_dir.resolve(),
        file_name="upstream.log",
    )
    return api.ConfigBase(model=model, data=data, experiment=experiment, log=log, verbose=False)


# ------------------------------------------------------------------------ conversions
def to_base_query(api: UpstreamAPI, inst: RankingInstance):
    """Our instance as their ``BaseQuery`` (text shown to the model = title + passage)."""
    return api.BaseQuery(
        query_id=inst.query_id,
        query_text=inst.query_text,
        passages=[c.content() for c in inst.candidates],
        passage_ids=[c.doc_id for c in inst.candidates],
        relevance_scores=inst.candidate_relevance,
        original_positions=list(range(len(inst.candidates))),
    )


def strip_digit_space_tokens(experiment) -> int:
    """Drop the leading space token from the identifier table of Llama-style tokenizers.

    These tokenizers encode "1" as a space token followed by the digit, so the released
    decoder, which reads the first token of each number, sees the same token for every digit
    and scores all candidates zero. The attribute is documented upstream as the numbers'
    suffix tokens "with the prefix removed", which is the behaviour restored here. Their code
    is not edited. Returns the number of entries changed.
    """
    table, tokenizer = experiment.candidate_tokens_map, experiment.tokenizer
    changed = 0
    for number, ids in table.items():
        if len(ids) > 1 and not tokenizer.decode([ids[0]], skip_special_tokens=False).strip():
            table[number] = ids[1:]
            changed += 1
    return changed


def use_bare_label_tokens(experiment) -> int:
    """Make the extended class score the letter token that follows ``[`` in the prompt.

    Llama-style tokenizers encode a lone letter as its space-prefixed token (``▁A``), which is
    what ``tokenizer.encode(label)`` returns and what the extended class stores in
    ``label_tokens``. Inside ``[A]`` the prompt holds the bare token ``A`` instead, so scoring
    ``▁A`` after ``[`` would measure the wrong token. For every label whose token sequence is
    a single space-prefixed token, or a space token followed by the bare token, this swaps in
    the bare token. Returns the number of labels changed; 0 when the class has no labels or
    the tokenizer already uses bare tokens (Qwen).
    """
    table = getattr(experiment, "label_tokens", None)
    if not table:
        return 0
    tokenizer = experiment.tokenizer
    changed = 0
    for label, ids in table.items():
        pieces = tokenizer.convert_ids_to_tokens(ids)
        text = tokenizer.decode(ids, skip_special_tokens=False).strip()
        bare = tokenizer.convert_tokens_to_ids(text) if text else None
        if bare is None or bare == tokenizer.unk_token_id or [bare] == list(ids):
            continue
        if (len(ids) == 1 and pieces[0].startswith("▁")) or (
            len(ids) == 2 and not pieces[0].strip("▁") and ids[1] == bare
        ):
            table[label] = [bare]
            changed += 1
    return changed


def identifiers_to_positions(identifiers: list[int], n: int) -> list[int]:
    """Their ranking (1-based identifiers, best first) -> 0-based candidate positions.

    Out-of-range or repeated identifiers are dropped, exactly as their scorer's
    ``_normalize_sorted_indices`` drops them; missing candidates are *not* appended, so a
    ranking that is not a full permutation evaluates the same way under both scorers.
    """
    seen: set[int] = set()
    positions: list[int] = []
    for ident in identifiers:
        pos = int(ident) - 1
        if 0 <= pos < n and pos not in seen:
            seen.add(pos)
            positions.append(pos)
    return positions


# ---------------------------------------------------------------- scorer recording proxy
class RecordingMetrics:
    """Transparent proxy around their ``IRMetricsWrapper``.

    ``process_single_query`` computes the base and the calibrated ranking, hands both to
    ``compare_orders`` and returns only metric dictionaries. Recording the arguments of
    that call is the least invasive way to obtain the rankings: their code runs unchanged
    and sees the same object interface.
    """

    def __init__(self, inner: Any):
        self._inner = inner
        self.last: tuple[list[int], list[int]] | None = None

    def compare_orders(
        self, original_sorted_indices, corrected_sorted_indices, relevance_scores, k_values=None
    ):
        self.last = (list(original_sorted_indices), list(corrected_sorted_indices))
        return self._inner.compare_orders(
            original_sorted_indices, corrected_sorted_indices, relevance_scores, k_values
        )

    def take(self) -> tuple[list[int], list[int]] | None:
        """Return and clear the rankings recorded since the previous call."""
        last, self.last = self.last, None
        return last

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


# ------------------------------------------------------- export to their file format
def write_upstream_beir_file(instances: list[RankingInstance], path: Path) -> int:
    """Write a candidate pool as the ``beir-eval-bm25-top100/<name>.jsonl`` file their
    BEIR loader reads (one object per query: ``qid``, ``q_text``, ``bm25_results`` with
    ``pid``/``text``/``title``/``bm25_score``, and ``qrels``).

    ``title`` is left empty on purpose: RankLLM pools already carry the title inside the
    text, and their loader would otherwise prepend ``title + newline``.
    """
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for inst in instances:
            fh.write(
                json.dumps(
                    {
                        "qid": inst.query_id,
                        "q_text": inst.query_text,
                        "bm25_results": [
                            {
                                "pid": c.doc_id,
                                "text": c.content(),
                                "title": "",
                                "bm25_score": c.score if c.score is not None else 0.0,
                            }
                            for c in inst.candidates
                        ],
                        "qrels": {doc_id: grade for doc_id, grade in inst.qrels.items()},
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return len(instances)
