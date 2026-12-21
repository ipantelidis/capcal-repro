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


class _LetterTokenizer:
    """Llama style: a lone letter encodes to its space-prefixed token; the bare one exists too."""

    vocab = {"▁A": 330, "A": 28741, "▁": 28705, "B": 28742, "▁B": 331}
    unk_token_id = 0

    def convert_ids_to_tokens(self, ids):
        rev = {v: k for k, v in self.vocab.items()}
        return [rev[i] for i in ids]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(t.replace("▁", " ") for t in self.convert_ids_to_tokens(ids))

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, self.unk_token_id)


def test_bare_label_tokens_replace_space_prefixed_letters():
    from reproduction.experiments.upstream import use_bare_label_tokens

    experiment = SimpleNamespace(
        label_tokens={1: [330], 2: [28705, 28742], 3: [28741]}, tokenizer=_LetterTokenizer()
    )
    assert use_bare_label_tokens(experiment) == 2
    assert experiment.label_tokens == {1: [28741], 2: [28742], 3: [28741]}


def test_bare_label_tokens_ignore_classes_without_labels():
    from reproduction.experiments.upstream import use_bare_label_tokens

    assert use_bare_label_tokens(SimpleNamespace(tokenizer=_LetterTokenizer())) == 0
