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
AUTHORS_BEIR_REPO_ID = "Soyoung97/beir-eval-bm25-top100"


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

    pool: str = "bm25"
    """How the candidate pool is built.

    ``bm25``: the Pyserini BM25 top-k run from RankLLM (the default, see module docstring).
    ``qrels-order``: the authors' DL19/DL20 protocol. Their loader finds no retrieval run
    and uses the rows of the qrels file, in file order, as the candidate list; the reranker
    then sees the first 20 *judged* passages of each query (see docs/DATA.md).
    ``authors-beir``: the pre-built BEIR files the authors' loader reads, with the passage
    text built their way (see :mod:`reproduction.data.authors_pool`).
    """

    pool_repo: str = RANK_LLM_REPO_ID
    """Hugging Face dataset repository the pool is built from."""

    qrels_of: str | None = None
    """Name of the dataset whose queries and qrels this one shares (alternative pools only)."""

    candidates_of: str | None = None
    """Name of the dataset whose candidate file this one reuses (no file of its own)."""

    pool_file: str = ""
    """File name inside ``pool_repo`` (``authors-beir`` pools only)."""

    drop_queries_without_relevant: bool = False
    """Drop queries with no relevant passage in the whole pool.

    The authors' DL21-23 loader does this; it changes the query set of DL22 and DL23.
    """

    def rank_llm_filename(self, depth: int = 100) -> str:
        return f"retrieve_results/BM25/retrieve_results_{self.rank_llm_key}_top{depth}.jsonl"

    @property
    def candidates_name(self) -> str:
        """Dataset key under which the candidate file is stored."""
        return self.candidates_of or self.name

    @property
    def judgements_name(self) -> str:
        """Dataset key under which queries and qrels are stored."""
        return self.qrels_of or self.name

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

# Alternative pools reproducing the authors' own candidate lists (not part of Table 1's
# column set; selected explicitly by name).
_AUTHOR_POOL_SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        name="dl19-qrels",
        paper_name="DL19",
        group="msmarco-v1",
        rank_llm_key="",
        ir_datasets_id="msmarco-passage/trec-dl-2019/judged",
        description="DL19 with the authors' candidate list: the qrels rows in file order.",
        pool="qrels-order",
        pool_repo="whybe-choi/trec-dl-2019",
        qrels_of="dl19",
    ),
    DatasetSpec(
        name="dl20-qrels",
        paper_name="DL20",
        group="msmarco-v1",
        rank_llm_key="",
        ir_datasets_id="msmarco-passage/trec-dl-2020/judged",
        description="DL20 with the authors' candidate list: the qrels rows in file order.",
        pool="qrels-order",
        pool_repo="whybe-choi/trec-dl-2020",
        qrels_of="dl20",
    ),
    *(
        DatasetSpec(
            name=f"{base}-authors",
            paper_name=paper_name,
            group="msmarco-v2",
            rank_llm_key="",
            ir_datasets_id=ir_datasets_id,
            description=f"{paper_name} with the authors' filter: queries with no relevant passage in the top 100 are dropped.",
            qrels_of=base,
            candidates_of=base,
            drop_queries_without_relevant=True,
        )
        for base, paper_name, ir_datasets_id in (
            ("dl22", "DL22", "msmarco-passage-v2/trec-dl-2022/judged"),
            ("dl23", "DL23", "msmarco-passage-v2/trec-dl-2023"),
        )
    ),
    *(
        DatasetSpec(
            name=f"{base}-authors",
            paper_name=paper_name,
            group="beir",
            rank_llm_key="",
            ir_datasets_id=ir_datasets_id,
            description=f"{paper_name} from the pre-built file the authors' loader reads, with their passage text.",
            pool="authors-beir",
            pool_repo=AUTHORS_BEIR_REPO_ID,
            pool_file=pool_file,
            qrels_of=base,
        )
        for base, paper_name, ir_datasets_id, pool_file in (
            ("covid", "COVID", "beir/trec-covid", "trec-covid.jsonl"),
            ("climate-fever", "Clim.", "beir/climate-fever", "climate-fever.jsonl"),
            ("nfcorpus", "NF", "beir/nfcorpus/test", "nfcorpus.jsonl"),
            ("arguana", "Argu.", "beir/arguana", "arguana.jsonl"),
        )
    ),
)

DATASETS: dict[str, DatasetSpec] = {spec.name: spec for spec in _SPECS + _AUTHOR_POOL_SPECS}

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
