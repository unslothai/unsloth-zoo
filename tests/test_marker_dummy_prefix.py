# SPDX-License-Identifier: AGPL-3.0-only

import pytest

dataset_utils = pytest.importorskip("unsloth_zoo.dataset_utils")

PREFIX = "▁"


class _Encoding(dict):
    @property
    def input_ids(self):
        return self["input_ids"]


class _DummyPrefixTokenizer:
    """A leading newline gets a lone ▁ piece; '>' merges with a following backslash."""

    ADDED = "<CHAT>"
    MERGE = ">\\"

    def __init__(self):
        self.vocab = {PREFIX: 1}
        self.added_tokens_decoder = {self._id(self.ADDED): self.ADDED}

    def _id(self, piece):
        return self.vocab.setdefault(piece, len(self.vocab) + 1)

    def __call__(self, text, add_special_tokens = False):
        pieces = [PREFIX] if text.startswith("\n") else []
        i = 0
        while i < len(text):
            for unit in (self.ADDED, self.MERGE):
                if text.startswith(unit, i):
                    pieces.append(unit)
                    i += len(unit)
                    break
            else:
                pieces.append(text[i])
                i += 1
        return _Encoding(input_ids = [self._id(p) for p in pieces])

    def convert_ids_to_tokens(self, ids):
        inverse = {v: k for k, v in self.vocab.items()}
        if isinstance(ids, int):
            return inverse[ids]
        return [inverse[i] for i in ids]


@pytest.mark.parametrize("force_match", [True, False])
def test_the_core_has_no_dummy_prefix(force_match):
    tok = _DummyPrefixTokenizer()
    marker = "\n<|assistant|>\n"
    core, _, _ = dataset_utils._find_common_token_ids(marker, tok, force_match)
    assert core and tok.convert_ids_to_tokens(core[0]) != PREFIX
    conversation = tok("x</s>\n<|assistant|>\nANSWER</s>").input_ids
    assert any(conversation[i : i + len(core)] == core for i in range(len(conversation) - len(core) + 1))


def test_text_that_starts_with_a_space_keeps_its_first_piece():
    tok = _DummyPrefixTokenizer()
    ids = tok(" x").input_ids
    assert dataset_utils._without_dummy_prefix(ids, " x", tok) == ids


def test_a_lone_piece_is_kept():
    tok = _DummyPrefixTokenizer()
    ids = [tok._id(PREFIX)]
    assert dataset_utils._without_dummy_prefix(ids, "\n", tok) == ids


def test_a_mergeable_suffix_is_still_trimmed_after_the_prefix_is_dropped():
    tok = _DummyPrefixTokenizer()
    core, _, right = dataset_utils._find_common_token_ids("\n<CHAT>>", tok, True)
    assert tok.convert_ids_to_tokens(core) == ["\n", "<CHAT>"]
    assert tok.convert_ids_to_tokens(right) == [">"]
    conversation = tok("x</s>\n<CHAT>>\\sigma").input_ids
    assert any(conversation[i : i + len(core)] == core for i in range(len(conversation) - len(core) + 1))
