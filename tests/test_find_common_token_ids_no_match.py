# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

from unsloth_zoo.dataset_utils import _find_common_token_ids, train_on_responses_only


class StubTokenizer:
    def __init__(self, mapping=None):
        self.mapping = mapping or {}

    def __call__(self, text, add_special_tokens=False):
        class _Result:
            pass

        result = _Result()
        result.input_ids = (
            list(self.mapping[text]) if text in self.mapping else [ord(c) for c in text]
        )
        return result


# Variants share only the [0] sentinel, so the core [0] is absent from "X".
NO_COMMON_CORE = {
    "X": [1, 2],
    "\nX": [9, 1, 2],
    "\nX\n": [9, 1, 2, 9],
    "X\n": [1, 2, 9],
    "\n\nX": [9, 9, 1, 2],
}


def test_core_absent_from_component_reports_no_core():
    tokenizer = StubTokenizer(NO_COMMON_CORE)

    substring, optional_left, optional_right = _find_common_token_ids("X", tokenizer, False)

    original = tokenizer("X").input_ids
    assert original, "fixture no longer exercises the no-match path; update it"
    matched = bool(substring) and any(
        original[j : j + len(substring)] == substring for j in range(len(original))
    )
    assert not matched, "fixture no longer exercises the no-match path; update it"
    assert substring == [], (
        f"the core was never located in {original}, so it must not be reported as a "
        f"match, but the helper returned {substring} - its first id becomes A_first / "
        "Q_first and masks on every token that happens to carry it"
    )
    assert optional_left == [] and optional_right == []


def test_component_tokenizing_to_nothing_does_not_raise_unbound_local():
    tokenizer = StubTokenizer()

    try:
        substring, optional_left, optional_right = _find_common_token_ids("", tokenizer, True)
    except UnboundLocalError as exception:  # pragma: no cover - the bug being fixed
        pytest.fail(f"empty component raised UnboundLocalError: {exception}")

    assert substring == []
    assert optional_left == [] and optional_right == []


def test_empty_explicit_marker_raises_named_error():
    tokenizer = StubTokenizer()

    with pytest.raises(ValueError, match="response_part could not be resolved"):
        train_on_responses_only(
            None, "user:", "", tokenizer=tokenizer, return_function=True
        )

    with pytest.raises(ValueError, match="instruction_part could not be resolved") as caught:
        train_on_responses_only(
            None, "", "assistant:", tokenizer=tokenizer, return_function=True
        )
    # force_match already defaults to True here.
    assert "force_match" not in str(caught.value)


def test_unlocated_core_raises_before_a_masking_function_exists():
    tokenizer = StubTokenizer(NO_COMMON_CORE)

    with pytest.raises(ValueError, match="instruction_part could not be resolved") as caught:
        train_on_responses_only(
            None,
            "X",
            "X",
            force_match=False,
            tokenizer=tokenizer,
            return_function=True,
        )
    assert "force_match = True" in str(caught.value)


def test_same_marker_with_force_match_still_builds_a_masking_function():
    tokenizer = StubTokenizer(NO_COMMON_CORE)

    mask_fn = train_on_responses_only(
        None, "X", "X", force_match=True, tokenizer=tokenizer, return_function=True
    )

    assert callable(mask_fn)
    assert _find_common_token_ids("X", tokenizer, True) == ([1, 2], [], [])


def test_normal_marker_still_recovers_optional_context():
    tokenizer = StubTokenizer()

    substring, optional_left, optional_right = _find_common_token_ids("\nAB\n", tokenizer, False)

    original = tokenizer("\nAB\n").input_ids
    assert substring, "expected a non-empty core for a normal marker"
    where = next(
        j for j in range(len(original)) if original[j : j + len(substring)] == substring
    )
    assert optional_left == original[:where]
    assert optional_right == original[where + len(substring) :]


def test_force_match_marker_matches_at_index_zero():
    tokenizer = StubTokenizer()

    substring, optional_left, optional_right = _find_common_token_ids("AB", tokenizer, True)

    assert substring == tokenizer("AB").input_ids
    assert optional_left == [] and optional_right == []
