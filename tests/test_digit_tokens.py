"""The identifier-table correction needed for Llama-style tokenizers."""

from types import SimpleNamespace

from reproduction.experiments.upstream import strip_digit_space_tokens


class _Tokenizer:
    """Token 9 decodes to an empty string, the way a lone space token does."""

    def decode(self, ids, skip_special_tokens=False):
        return {9: "", 1: "1", 2: "2"}[ids[0]]


def _experiment(table):
    return SimpleNamespace(candidate_tokens_map=table, tokenizer=_Tokenizer())


def test_leading_space_token_is_removed():
    experiment = _experiment({1: [9, 1], 12: [9, 1, 2]})
    assert strip_digit_space_tokens(experiment) == 2
    assert experiment.candidate_tokens_map == {1: [1], 12: [1, 2]}


def test_table_without_space_tokens_is_unchanged():
    experiment = _experiment({1: [1], 12: [1, 2]})
    assert strip_digit_space_tokens(experiment) == 0
    assert experiment.candidate_tokens_map == {1: [1], 12: [1, 2]}


def test_a_lone_token_is_never_emptied():
    experiment = _experiment({1: [9]})
    assert strip_digit_space_tokens(experiment) == 0
    assert experiment.candidate_tokens_map == {1: [9]}
