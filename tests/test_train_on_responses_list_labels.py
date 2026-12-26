# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
from datasets import Dataset

from unsloth_zoo.dataset_utils import train_on_responses_only


INSTRUCTION_PART = "<|user|>"
RESPONSE_PART = "<|assistant|>"

USER_ID, ASSISTANT_ID = 1, 2
ROW = [USER_ID, 10, 11, ASSISTANT_ID, 20, 21]


class StubTokenizer:

    def __call__(self, text, add_special_tokens=False):
        class _Result:
            pass

        result = _Result()
        if text == INSTRUCTION_PART:
            result.input_ids = [USER_ID]
        elif text == RESPONSE_PART:
            result.input_ids = [ASSISTANT_ID]
        else:
            result.input_ids = [ord(c) for c in text]
        return result


def _masker():
    return train_on_responses_only(
        None,
        INSTRUCTION_PART,
        RESPONSE_PART,
        tokenizer=StubTokenizer(),
        return_function=True,
    )


def test_plain_list_labels_do_not_raise():
    masker = _masker()

    try:
        out = masker({"input_ids": [list(ROW), list(ROW)], "labels": [list(ROW), list(ROW)]})
    except AttributeError as exception:  # pragma: no cover - the bug being fixed
        pytest.fail(f"plain-list labels raised AttributeError: {exception}")

    assert len(out["labels"]) == 2


def test_datasets_map_with_existing_labels_column():
    dataset = Dataset.from_dict(
        {"input_ids": [list(ROW), list(ROW)], "labels": [list(ROW), list(ROW)]}
    )
    masker = _masker()

    mapped = dataset.map(masker, batched=True)

    assert len(mapped) == 2
    for labels in mapped["labels"]:
        assert any(label != -100 for label in labels), "every label was masked away"


@pytest.mark.parametrize("fmt", ["torch", "numpy"])
@pytest.mark.parametrize("packed", [False, True])
def test_ragged_formatted_response_rows(fmt, packed):
    class MultiTokenTokenizer(StubTokenizer):
        def __call__(self, text, add_special_tokens=False):
            result = super().__call__(text, add_special_tokens)
            if text == RESPONSE_PART:
                result.input_ids = [ASSISTANT_ID, 20]
            return result

    rows = [ROW, ROW + [22, 23]]
    data = {"input_ids": rows, "labels": [ROW, ROW + [-100, 23]]}
    expected = [[-100] * 5 + [21], [-100] * 5 + [21, -100, 23]]
    if packed:
        data = {key: [row + ROW for row in values] for key, values in data.items()}
        data["seq_lengths"] = [[len(row), len(ROW)] for row in rows]
        expected = [row + [-100] * 5 + [21] for row in expected]
    masker = train_on_responses_only(
        None, INSTRUCTION_PART, RESPONSE_PART, tokenizer=MultiTokenTokenizer(),
        force_match=True, return_function=True,
    )
    dataset = Dataset.from_dict(data).with_format(fmt)
    result = dataset.map(masker, batched=True)
    assert result.format["type"] == fmt
    assert result.with_format(None)[:]["labels"] == expected


def test_tensor_labels_still_supported():
    masker = _masker()

    out = masker(
        {"input_ids": torch.tensor([ROW, ROW]), "labels": torch.tensor([ROW, ROW])}
    )

    assert type(out["labels"]) is torch.Tensor
    assert out["labels"].shape == (2, len(ROW))


def test_existing_labels_are_the_source_of_truth():
    sentinel_row = [900, 901, 902, 903, 904, 905]
    masker = _masker()

    out = masker({"input_ids": [list(ROW)], "labels": [list(sentinel_row)]})

    kept = [label for label in out["labels"][0] if label != -100]
    assert kept, "expected at least one unmasked position"
    assert all(label in sentinel_row for label in kept), (
        f"unmasked labels {kept} came from input_ids instead of the labels column"
    )


def test_no_labels_column_still_masks_from_input_ids():
    masker = _masker()

    out = masker({"input_ids": [list(ROW)]})

    labels = out["labels"][0]
    assert len(labels) == len(ROW)
    assert any(label != -100 for label in labels)


def test_an_explicit_one_maps_in_process(monkeypatch):
    """datasets >= 4.1 pools any num_proc >= 1, so an explicit 1 must become None."""
    import types

    # Stay above 5,000 rows, or the per-split guard returns None for an auto request anyway.
    rows = 5_001
    dataset = Dataset.from_dict({"input_ids": [list(ROW)] * rows})

    requested = []
    real_map = Dataset.map

    def _spy(self, *args, **kwargs):
        requested.append(kwargs.get("num_proc"))
        # Map in-process so the check does not depend on this runner's ability to fork.
        kwargs["num_proc"] = None
        return real_map(self, *args, **kwargs)

    monkeypatch.setattr(Dataset, "map", _spy)

    trainer = types.SimpleNamespace(
        train_dataset = dataset,
        eval_dataset = None,
        args = types.SimpleNamespace(packing = False),
    )
    train_on_responses_only(
        trainer,
        INSTRUCTION_PART,
        RESPONSE_PART,
        tokenizer = StubTokenizer(),
        num_proc = 1,
    )

    assert requested, "Dataset.map was never called"
    assert all(value is None for value in requested), (
        f"an explicit 1 reached Dataset.map as {requested}, which datasets >= 4.1 pools"
    )


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_prepadded_response_ignores_only_masked_positions(tensor, packed):
    # Token 21 is both the response's last real token and the padding id.
    row = ROW + [21, 21]
    batch = {"input_ids": [row], "attention_mask": [[1] * len(ROW) + [0, 0]]}
    if packed:
        batch = {key: [values[0] * 2] for key, values in batch.items()}
        batch["seq_lengths"] = [[len(row), len(row)]]
    if tensor:
        batch = {key: torch.tensor(values) for key, values in batch.items()}
    expected = [-100] * 4 + [20, 21, -100, -100]
    out = _masker()(batch)["labels"]
    assert (out.tolist() if tensor else out) == [expected * (2 if packed else 1)]


@pytest.mark.parametrize("packed", [False, True])
def test_ragged_numpy_attention_mask_keeps_only_visible_response_labels(packed):
    rows = [ROW + [21], ROW + [21, 21]]
    masks = [[1] * len(ROW) + [0], [1] * len(ROW) + [0, 0]]
    labels = [rows[0], ROW[:4] + [-100, 81, 21, 21]]
    expected = [[-100] * 4 + [20, 21, -100], [-100] * 5 + [81, -100, -100]]
    data = {"input_ids": rows, "attention_mask": masks, "labels": labels}
    if packed:
        data = {key: [row * 2 for row in values] for key, values in data.items()}
        data["seq_lengths"] = [[len(row)] * 2 for row in rows]
        expected = [row * 2 for row in expected]
    dataset = Dataset.from_dict(data).with_format("numpy")
    result = dataset.map(_masker(), batched=True)
    assert result.format["type"] == "numpy"
    assert result.with_format(None)[:]["labels"] == expected


def test_prepadded_response_intersects_existing_labels():
    batch = {
        "input_ids": [ROW + [0], ROW],
        "labels": [ROW[:4] + [-100, 81, 92], ROW],
        "attention_mask": [[1] * len(ROW) + [0], None],
    }
    assert _masker()(batch)["labels"] == [
        [-100] * 5 + [81, -100], [-100] * 4 + [20, 21],
    ]


@pytest.mark.parametrize("completion_only", [True, False])
@pytest.mark.parametrize("remove_unused", [True, False])
def test_response_mask_preserves_trl_supervision(completion_only, remove_unused):
    from types import SimpleNamespace

    class DataCollatorForLanguageModeling:
        __module__ = "trl.trainer.sft_trainer"
        completion_only_loss = completion_only

    ids = ROW + ROW
    ds = Dataset.from_dict({
        "input_ids": [ids, ids[:-1]],
        "completion_mask": [[0] * 6 + [1] * n for n in (6, 5)],
        "assistant_masks": [[1] * 11 + [0], [1] * 11],
        "labels": [ROW[:4] + [80, -100] + ROW, ids[:-1]],
    })
    trainer = SimpleNamespace(
        train_dataset = ds,
        eval_dataset = {"validation": ds},
        args = SimpleNamespace(packing = False, remove_unused_columns = remove_unused),
        data_collator = DataCollatorForLanguageModeling(),
    )
    train_on_responses_only(
        trainer, INSTRUCTION_PART, RESPONSE_PART, tokenizer = StubTokenizer(), num_proc = 1,
    )
    for split in (trainer.train_dataset, trainer.eval_dataset["validation"]):
        assert "completion_mask" not in split.column_names
        assert "assistant_masks" not in split.column_names
        history = [-100] * 6 if completion_only else [-100] * 4 + [80, -100]
        assert split[0]["labels"] == history + [-100] * 4 + [20, -100]
        assert split[1]["labels"][-5:] == [-100] * 4 + [20]
