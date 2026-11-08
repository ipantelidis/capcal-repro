from reproduction.data.registry import DATASETS, get_dataset, in_domain, out_of_domain, paper_order


def test_ten_benchmarks_split_five_five():
    assert len(paper_order()) == 10
    assert len(DATASETS) == 18  # + the eight pools of the authors' exact protocol
    assert len(in_domain()) == 5
    assert len(out_of_domain()) == 5


def test_paper_column_order():
    assert [s.paper_name for s in paper_order()] == [
        "DL19", "DL20", "DL21", "DL22", "DL23", "COVID", "Clim.", "NF", "Argu.", "FiQA",
    ]  # fmt: skip


def test_aliases_and_filenames():
    assert get_dataset("trec-covid").name == "covid"
    assert get_dataset("NFC").name == "nfcorpus"
    assert get_dataset("nfcorpus").rank_llm_filename() == (
        "retrieve_results/BM25/retrieve_results_nfc_top100.jsonl"
    )
