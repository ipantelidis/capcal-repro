"""Registry of the ten benchmarks used in the paper (Table 1).

Candidate pools come from the standard Pyserini BM25 top-100 runs distributed with
RankLLM (Hugging Face dataset ``castorini/rank_llm_data``); these are the pools used by
RankGPT, RankVicuna, RankZephyr and most follow-up work, so our numbers are directly
comparable with that literature. Relevance judgements and queries come from
``ir_datasets`` (official TREC / BEIR files). See docs/DATA.md.
"""

from __future__ import annotations

from dataclasses import dataclass

RANK_LLM_REPO_ID = "castorini/rank_llm_data"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    """Canonical short key used everywhere in this code base (file names, CLI flags)."""

    paper_name: str
    """Column header used in the paper's tables."""

    group: str
    """``msmarco-v1`` | ``msmarco-v2`` | ``beir``. The first two are 'in-domain' in the paper."""

    rank_llm_key: str
    """Dataset key inside ``retrieve_results/BM25/retrieve_results_{key}_top{k}.jsonl``."""

    ir_datasets_id: str
    """``ir_datasets`` identifier providing queries and qrels."""

    description: str

    drop_self_candidate: bool = False
    """Remove a candidate whose id equals the query id (BEIR's ``ignore_identical_ids``).

    Only ArguAna needs this: every query is itself a document of the corpus, BM25 returns
    it at rank 1 or 2 for 92% of the queries, and the BEIR evaluation protocol discards it.
    """

    def rank_llm_filename(self, depth: int = 100) -> str:
        return f"retrieve_results/BM25/retrieve_results_{self.rank_llm_key}_top{depth}.jsonl"

    @property
    def in_domain(self) -> bool:
        return self.group in {"msmarco-v1", "msmarco-v2"}


_SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        name="dl19",
        paper_name="DL19",
        group="msmarco-v1",
        rank_llm_key="dl19",
        ir_datasets_id="msmarco-passage/trec-dl-2019/judged",
        description="TREC Deep Learning 2019 passage ranking (MS MARCO v1), 43 judged queries.",
    ),
    DatasetSpec(
        name="dl20",
        paper_name="DL20",
        group="msmarco-v1",
        rank_llm_key="dl20",
        ir_datasets_id="msmarco-passage/trec-dl-2020/judged",
        description="TREC Deep Learning 2020 passage ranking (MS MARCO v1), 54 judged queries.",
    ),
    DatasetSpec(
        name="dl21",
        paper_name="DL21",
        group="msmarco-v2",
        rank_llm_key="dl21",
        ir_datasets_id="msmarco-passage-v2/trec-dl-2021/judged",
        description="TREC Deep Learning 2021 passage ranking (MS MARCO v2), 53 judged queries.",
    ),
    DatasetSpec(
        name="dl22",
        paper_name="DL22",
        group="msmarco-v2",
        rank_llm_key="dl22",
        ir_datasets_id="msmarco-passage-v2/trec-dl-2022/judged",
        description="TREC Deep Learning 2022 passage ranking (MS MARCO v2), 76 judged queries.",
    ),
    DatasetSpec(
        name="dl23",
        paper_name="DL23",
        group="msmarco-v2",
        rank_llm_key="dl23",
        ir_datasets_id="msmarco-passage-v2/trec-dl-2023",
        description="TREC Deep Learning 2023 passage ranking (MS MARCO v2), 82 judged queries.",
    ),
    DatasetSpec(
        name="covid",
        paper_name="COVID",
        group="beir",
        rank_llm_key="covid",
        ir_datasets_id="beir/trec-covid",
        description="BEIR TREC-COVID (epidemiology), 50 queries.",
    ),
    DatasetSpec(
        name="climate-fever",
        paper_name="Clim.",
        group="beir",
        rank_llm_key="climate-fever",
        ir_datasets_id="beir/climate-fever",
        description="BEIR Climate-FEVER (earth science / claim verification), 1,535 queries.",
    ),
    DatasetSpec(
        name="nfcorpus",
        paper_name="NF",
        group="beir",
        rank_llm_key="nfc",
        ir_datasets_id="beir/nfcorpus/test",
        description="BEIR NFCorpus (nutrition), 323 test queries.",
    ),
    DatasetSpec(
        name="arguana",
        paper_name="Argu.",
        group="beir",
        rank_llm_key="arguana",
        ir_datasets_id="beir/arguana",
        description="BEIR ArguAna (argument retrieval), 1,406 queries.",
        drop_self_candidate=True,
    ),
    DatasetSpec(
        name="fiqa",
        paper_name="FiQA",
        group="beir",
        rank_llm_key="fiqa",
        ir_datasets_id="beir/fiqa/test",
        description="BEIR FiQA-2018 (finance), 648 test queries.",
    ),
)

DATASETS: dict[str, DatasetSpec] = {spec.name: spec for spec in _SPECS}

# Accept a few common spellings on the command line.
_ALIASES: dict[str, str] = {
    "trec-covid": "covid",
    "trec_covid": "covid",
    "nfc": "nfcorpus",
    "clim": "climate-fever",
    "climate_fever": "climate-fever",
    "argu": "arguana",
}


def get_dataset(name: str) -> DatasetSpec:
    key = name.lower()
    key = _ALIASES.get(key, key)
    try:
        return DATASETS[key]
    except KeyError as exc:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(DATASETS)}") from exc


def in_domain() -> list[DatasetSpec]:
    return [s for s in _SPECS if s.in_domain]


def out_of_domain() -> list[DatasetSpec]:
    return [s for s in _SPECS if not s.in_domain]


def paper_order() -> list[DatasetSpec]:
    """Datasets in the column order of the paper's Table 1."""
    return list(_SPECS)
