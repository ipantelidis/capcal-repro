"""The authors' DL19/DL20 candidate lists: qrels rows in file order, truncated."""

from reproduction.data.qrels_pool import group_qrels_rows
from reproduction.data.registry import get_dataset


def test_group_keeps_file_order_and_truncates():
    rows = [
        {"query-id": "q1", "corpus-id": "d3", "score": 0},
        {"query-id": "q1", "corpus-id": "d1", "score": 3},
        {"query-id": "q2", "corpus-id": "d9", "score": 1},
        {"query-id": "q1", "corpus-id": "d2", "score": 0},
    ]
    pools = group_qrels_rows(rows, depth=2)
    assert pools["q1"] == [("d3", 0), ("d1", 3)]  # no sorting by grade, cut at depth
    assert pools["q2"] == [("d9", 1)]


def test_qrels_pool_specs_share_judgements():
    for name, base in (("dl19-qrels", "dl19"), ("dl20-qrels", "dl20")):
        spec = get_dataset(name)
        assert spec.pool == "qrels-order"
        assert spec.judgements_name == base
        assert spec.paper_name == get_dataset(base).paper_name
    assert get_dataset("dl19").judgements_name == "dl19"
