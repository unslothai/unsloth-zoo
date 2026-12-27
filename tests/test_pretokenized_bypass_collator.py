# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import re

import pytest
from datasets import Dataset
from transformers import DataCollatorForSeq2Seq, DataCollatorWithPadding

from unsloth_zoo.dataset_utils import train_on_responses_only


@pytest.fixture(scope = "module", autouse = True)
def _hand_back_a_clean_dynamo():
    """Reset dynamo: cache from earlier tests pushed test_rmsnorm_recompile_guards over budget."""
    yield
    try:
        import torch
        torch._dynamo.reset()
    except Exception:
        pass


INSTRUCTION_PART = "<|user|>"
RESPONSE_PART = "<|assistant|>"
USER_ID, ASSISTANT_ID, PAD_ID = 1, 2, 0
ROW = [USER_ID, 10, 11, ASSISTANT_ID, 20, 21]


class _Encoding(dict):
    @property
    def input_ids(self):
        return self["input_ids"]


class StubTokenizer:
    padding_side = "right"
    pad_token_id = PAD_ID
    model_input_names = ["input_ids", "attention_mask"]

    @staticmethod
    def _ids(text):
        # Markers are single tokens; everything else is one token per character.
        ids = []
        for piece in re.split(f"({re.escape(INSTRUCTION_PART)}|{re.escape(RESPONSE_PART)})", text):
            if piece == INSTRUCTION_PART:   ids.append(USER_ID)
            elif piece == RESPONSE_PART:    ids.append(ASSISTANT_ID)
            else:                           ids.extend(ord(c) for c in piece)
        return ids

    def __call__(self, text, add_special_tokens = False, **kwargs):
        if isinstance(text, (list, tuple)):
            batch = [self._ids(t) for t in text]
            return _Encoding(input_ids = batch,
                             attention_mask = [[1] * len(ids) for ids in batch])
        return _Encoding(input_ids = self._ids(text))

    def pad(self, features, padding = True, max_length = None,
            pad_to_multiple_of = None, return_tensors = None, **kwargs):
        width = max(len(f["input_ids"]) for f in features)
        return {
            "input_ids": [f["input_ids"] + [PAD_ID] * (width - len(f["input_ids"]))
                          for f in features],
        }


class StubProcessor:
    def __init__(self):
        self.image_processor = object()
        self.tokenizer = StubTokenizer()


class MyVisionCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        return {"mine": True}


class StubTrainer:
    def __init__(self, collator, train_dataset):
        self.data_collator = collator
        self.train_dataset = train_dataset
        self.eval_dataset = None
        self.processing_class = StubProcessor()
        self.args = type("Args", (), {
            "packing": False, "max_length": 64, "dataset_text_field": "text",
        })()


def _text_collator_of(collator):
    return getattr(collator, "text", collator)


def _text_rows():
    return Dataset.from_dict({"input_ids": [list(ROW), list(ROW)]})


def _multimodal_rows():
    return Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "pixel_values": [[[0.0] * 4], [[0.0] * 4]],
        "image_grid_thw": [[1, 2, 2], [1, 2, 2]],
    })


@pytest.mark.parametrize("extra_column", [
    "pixel_values", "pixel_values_videos", "image_grid_thw", "input_features",
])
def test_multimodal_rows_are_still_refused(extra_column):
    collator = MyVisionCollator(StubProcessor())
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        extra_column: [[0.0], [0.0]],
    })
    trainer = StubTrainer(collator, dataset)

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert trainer.data_collator is collator, "the user's collator was replaced"


def test_multimodal_iterable_rows_are_still_refused():
    trainer = StubTrainer(MyVisionCollator(StubProcessor()),
                          _multimodal_rows().to_iterable_dataset())
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_processor_backed_seq2seq_collator_is_rebuilt():
    processor = StubProcessor()
    trainer = StubTrainer(DataCollatorForSeq2Seq(tokenizer = processor),
                          _text_rows())

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    collator = out.data_collator
    assert isinstance(_text_collator_of(collator), DataCollatorForSeq2Seq)
    assert hasattr(collator.tokenizer, "pad"), \
        f"still padding through {type(collator.tokenizer).__name__}"

    rows = [out.train_dataset[i] for i in range(len(out.train_dataset))]
    batch = collator(rows)
    assert "input_ids" in batch and "labels" in batch


def test_a_tokenizer_backed_seq2seq_collator_is_left_alone():
    collator = DataCollatorForSeq2Seq(tokenizer = StubTokenizer(),
                                      pad_to_multiple_of = 8)
    trainer = StubTrainer(collator, _text_rows())
    trainer.data_collator = collator
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert out.data_collator is collator
    assert out.data_collator.pad_to_multiple_of == 8


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def _text_only_trainer():
    return StubTrainer(MyVisionCollator(StubProcessor()), _text_rows())


def test_a_multimodal_eval_split_still_refuses():
    trainer = _text_only_trainer()
    trainer.eval_dataset = _multimodal_rows()
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_multimodal_split_in_an_eval_dict_still_refuses():
    trainer = _text_only_trainer()
    trainer.eval_dataset = {"a": _text_rows(), "b": _multimodal_rows()}
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_text_only_eval_split_is_fine():
    trainer = _text_only_trainer()
    trainer.eval_dataset = _text_rows()
    train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


@pytest.mark.parametrize("column", [
    "image_pixel_values", "audio_input_features", "audio_embed_sizes",
    "flattened_patches", "high_res_pixel_values",
])
def test_processor_specific_column_names_are_refused_too(column):
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        column: [[0.0], [0.0]],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), dataset)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_processor_backed_collator_under_packing_is_refused():
    """The rebuilt plain DataCollatorForSeq2Seq packs nothing, so packing must be refused."""
    trainer = StubTrainer(DataCollatorForSeq2Seq(tokenizer = StubProcessor()),
                          _text_rows())
    trainer.args.packing = True
    with pytest.raises(ValueError, match = "packing = True` is not supported"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_the_rebuild_keeps_the_settings_the_caller_chose():
    collator = DataCollatorForSeq2Seq(tokenizer = StubProcessor(),
                                      pad_to_multiple_of = 8,
                                      label_pad_token_id = -123)
    trainer = StubTrainer(collator, _text_rows())
    train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert trainer.data_collator.pad_to_multiple_of == 8
    assert trainer.data_collator.label_pad_token_id == -123
    assert hasattr(trainer.data_collator.tokenizer, "pad")


def _raw_text_rows(n = 2):
    return Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}q{i}{RESPONSE_PART}a{i}" for i in range(n)],
    })


@pytest.mark.parametrize("immutable", [False, True])
def test_plain_text_is_masked_in_one_pass(monkeypatch, immutable):
    class TupleTokenizer(StubTokenizer):
        def __call__(self, text, **kwargs):
            result = super().__call__(text, **kwargs)
            if isinstance(text, list):
                result["input_ids"] = list(map(tuple, result.input_ids))
            return result

    trainer = StubTrainer(None, _raw_text_rows())
    trainer.processing_class = TupleTokenizer() if immutable else StubTokenizer()
    original = Dataset.map
    mapped = []

    def record(dataset, *args, **kwargs):
        mapped.append(dataset.column_names)
        return original(dataset, *args, **kwargs)

    monkeypatch.setattr(Dataset, "map", record)
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART, num_proc = 1)
    assert mapped == [["text"]]
    assert out.train_dataset["labels"][:] == [[-100] * 4 + [ord("a"), ord(i)] for i in "01"]


def test_a_raw_text_only_eval_split_is_allowed_through():
    trainer = _text_only_trainer()
    trainer.eval_dataset = _raw_text_rows()

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    eval_split = out.eval_dataset
    assert "labels" in eval_split.column_names, "eval was never tokenized/masked"
    row = eval_split[0]
    unmasked = [i for i, l in enumerate(row["labels"]) if l != -100]
    assert unmasked, "eval labels are all -100"
    assert [row["input_ids"][i] for i in unmasked] == [ord("a"), ord("0")]
    assert row["labels"][row["input_ids"].index(ASSISTANT_ID)] == -100


def test_a_raw_text_only_split_in_an_eval_dict_is_allowed_through():
    trainer = _text_only_trainer()
    trainer.eval_dataset = {"pretok": _text_rows(), "raw": _raw_text_rows()}
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "labels" in out.eval_dataset["raw"].column_names


def test_a_raw_split_carrying_images_is_still_refused():
    trainer = _text_only_trainer()
    trainer.eval_dataset = Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}q{RESPONSE_PART}a"],
        "images": [[0.0]],
    })
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_raw_split_with_no_text_column_is_still_refused():
    """Conversational data can hide images inside turns while the columns look text-only."""
    trainer = _text_only_trainer()
    trainer.eval_dataset = Dataset.from_dict({"messages": [[{"role": "user"}]]})
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_processor_backed_padding_collator_under_packing_is_refused():
    collator = DataCollatorWithPadding(tokenizer = StubProcessor())
    trainer = StubTrainer(collator, _text_rows())
    trainer.args.packing = True

    with pytest.raises(ValueError, match = "packing = True` is not supported"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_processor_backed_padding_collator_is_repaired():
    collator = DataCollatorWithPadding(tokenizer = StubProcessor())
    trainer = StubTrainer(collator, _text_rows())

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert out.data_collator is not collator, "still padding through the processor"
    assert hasattr(out.data_collator.tokenizer, "pad")
    rows = [out.train_dataset[i] for i in range(len(out.train_dataset))]
    batch = out.data_collator(rows)
    assert "input_ids" in batch and "labels" in batch


def test_a_collator_holding_only_a_processor_is_repaired():
    # Skip when TRL is absent: the macOS runner has no TRL.
    pytest.importorskip("trl.trainer.sft_trainer")
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

    trainer = _text_only_trainer()
    trainer.data_collator = DataCollatorForVisionLanguageModeling(processor = StubProcessor())
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert isinstance(_text_collator_of(out.data_collator), DataCollatorForSeq2Seq)
    assert hasattr(out.data_collator.tokenizer, "pad")


def test_a_collator_holding_only_a_processor_under_packing_is_refused():
    pytest.importorskip("trl.trainer.sft_trainer")
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

    trainer = _text_only_trainer()
    trainer.data_collator = DataCollatorForVisionLanguageModeling(processor = StubProcessor())
    trainer.args.packing = True
    with pytest.raises(ValueError, match = "packing = True` is not supported"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


class PackingCollator:
    def __init__(self):
        self.pad_token_id = PAD_ID

    def __call__(self, features):
        return {"packed": True}


def test_a_packing_collator_that_holds_no_tokenizer_is_left_alone():
    """The swap is packing-gated: a packing collator builds packed position_ids itself."""
    collator = PackingCollator()
    trainer = StubTrainer(collator, _text_rows())
    trainer.args.packing = True
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert out.data_collator is collator


class LabelRebuildingVisionCollator:
    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer

    def __call__(self, features):
        batch = self.tokenizer.pad(features)
        batch["labels"] = [list(ids) for ids in batch["input_ids"]]
        return batch


def test_a_label_rebuilding_vision_collator_is_replaced():
    """It pads fine, but left attached it rebuilds labels at collate time, discarding the mask."""
    collator = LabelRebuildingVisionCollator(StubProcessor())
    trainer = StubTrainer(collator, _text_rows())

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert out.data_collator is not collator, "the masked labels get overwritten"
    rows = [out.train_dataset[i] for i in range(len(out.train_dataset))]
    labels = out.data_collator(rows)["labels"]
    assert -100 in list(labels[0]), "the response mask did not survive collation"


def test_a_label_rebuilding_vision_collator_is_refused_under_packing():
    collator = LabelRebuildingVisionCollator(StubProcessor())
    trainer = StubTrainer(collator, _text_rows())
    trainer.args.packing = True

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_real_tokenizer_padding_collator_is_untouched_under_packing():
    collator = DataCollatorWithPadding(tokenizer = StubTokenizer())
    trainer = StubTrainer(collator, _text_rows())
    trainer.args.packing = True
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert out.data_collator is collator


class StrictPadTokenizer(StubTokenizer):
    def pad(self, features, **kwargs):
        for feature in features:
            for key, value in feature.items():
                probe = value
                while isinstance(probe, (list, tuple)) and probe:
                    probe = probe[0]
                if not isinstance(probe, (int, float, bool)):
                    raise ValueError(
                        f"Unable to create tensor ... (`{key}` in this case)"
                    )
        return StubTokenizer.pad(self, features, **kwargs)


class StrictProcessor(StubProcessor):
    def __init__(self):
        super().__init__()
        self.tokenizer = StrictPadTokenizer()


def _collate_every_row(trainer):
    dataset = trainer.train_dataset
    return trainer.data_collator([dataset[i] for i in range(len(dataset))])


def test_a_leftover_text_column_never_reaches_the_collator():
    """Unused-column removal is off for token-type-id models, so leftover raw text crashes collation."""
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "text": ["q0", "q1"],
    })
    trainer = StubTrainer(MyVisionCollator(StrictProcessor()), dataset)
    trainer.processing_class = StrictProcessor()

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "text" not in out.train_dataset.column_names
    _collate_every_row(out)


def test_a_leftover_conversational_column_never_reaches_the_collator():
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "messages": [[{"role": "user", "content": "q"}]] * 2,
    })
    trainer = StubTrainer(MyVisionCollator(StrictProcessor()), dataset)
    trainer.processing_class = StrictProcessor()

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "messages" not in out.train_dataset.column_names
    _collate_every_row(out)


def test_numeric_model_columns_survive_the_strip():
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
        "token_type_ids": [[0] * len(ROW)] * 2,
        "text": ["q0", "q1"],
    })
    trainer = StubTrainer(MyVisionCollator(StrictProcessor()), dataset)
    trainer.processing_class = StrictProcessor()

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    for column in ("input_ids", "attention_mask", "token_type_ids", "labels"):
        assert column in out.train_dataset.column_names, column
    assert "text" not in out.train_dataset.column_names


def test_a_tokenized_eval_split_keeps_no_raw_text():
    trainer = StubTrainer(MyVisionCollator(StrictProcessor()), _text_rows())
    trainer.processing_class = StrictProcessor()
    trainer.eval_dataset = {"raw": _raw_text_rows(), "pretok": _text_rows()}

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "text" not in out.eval_dataset["raw"].column_names
    assert "labels" in out.eval_dataset["raw"].column_names


class TensorizingPadTokenizer(StrictPadTokenizer):
    _PADDED = ("input_ids", "attention_mask", "token_type_ids", "special_tokens_mask")

    def pad(self, features, **kwargs):
        for key in features[0]:
            if key in self._PADDED: continue
            widths = {len(f[key]) if isinstance(f[key], (list, tuple)) else None
                      for f in features}
            if len(widths) > 1:
                raise ValueError(
                    f"Unable to create tensor ... (`{key}` in this case)"
                )
        return StrictPadTokenizer.pad(self, features, **kwargs)


class TensorizingProcessor(StubProcessor):
    def __init__(self):
        super().__init__()
        self.tokenizer = TensorizingPadTokenizer()


def _bypass(dataset, model = None):
    trainer = StubTrainer(MyVisionCollator(TensorizingProcessor()), dataset)
    trainer.processing_class = TensorizingProcessor()
    if model is not None: trainer.model = model
    return train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_scalar_label_column_never_reaches_the_collator():
    """DataCollatorForSeq2Seq reads label in preference to labels, losing the masked labels."""
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "label": [0, 1],
    })
    out = _bypass(dataset)

    batch = _collate_every_row(out)
    assert "label" not in out.train_dataset.column_names
    assert len(batch["labels"][0]) == len(ROW)


def test_a_ragged_numeric_column_never_reaches_the_collator():
    """tokenizer.pad pads only its own keys, so a ragged numeric column fails to stack."""
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "prompt_ids": [[1, 2], [1, 2, 3]],
    })
    out = _bypass(dataset)

    _collate_every_row(out)
    assert "prompt_ids" not in out.train_dataset.column_names


def test_a_numeric_metadata_column_is_dropped():
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "id": [7, 8],
        "sample_idx": [0, 1],
    })
    out = _bypass(dataset)

    assert "id" not in out.train_dataset.column_names
    assert "sample_idx" not in out.train_dataset.column_names
    assert "input_ids" in out.train_dataset.column_names


def test_model_and_processor_declared_inputs_survive():
    class FakeModel:
        def forward(self, input_ids = None, attention_mask = None, labels = None,
                    pixel_values = None, deepstack_visual_embeds = None, **kwargs):
            pass

    processor_names = ["input_ids", "attention_mask", "mm_token_type_ids"]
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "token_type_ids": [[0] * len(ROW)] * 2,
        "mm_token_type_ids": [[0] * len(ROW)] * 2,
        "deepstack_visual_embeds": [[0] * len(ROW)] * 2,
        "id": [1, 2],
    })
    trainer = StubTrainer(MyVisionCollator(TensorizingProcessor()), dataset)
    trainer.processing_class = TensorizingProcessor()
    trainer.processing_class.tokenizer.model_input_names = processor_names
    trainer.model = FakeModel()

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    kept = out.train_dataset.column_names
    for column in ("input_ids", "labels", "token_type_ids", "mm_token_type_ids",
                   "deepstack_visual_embeds"):
        assert column in kept, column
    assert "id" not in kept


class DerivedProcessor(StubProcessor):
    def __init__(self, image_names = (), own_names = ()):
        super().__init__()
        self.image_processor = type("ImageProcessor", (), {
            "model_input_names": list(image_names),
        })()
        if own_names:
            self.model_input_names = list(self.tokenizer.model_input_names) + list(own_names)


def _refuses(dataset, processor):
    trainer = StubTrainer(MyVisionCollator(processor), dataset)
    trainer.processing_class = processor
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    return trainer


@pytest.mark.parametrize("column", ["image_patches", "image_patches_indices"])
def test_fuyu_style_image_columns_are_refused(column):
    # Copied from FuyuImageProcessor: importing it needs torchvision (not a dependency) on transformers 5.x.
    fuyu_image_names = ["images", "image_input_ids", "image_patches",
                        "image_patch_indices_per_batch",
                        "image_patch_indices_per_subsequence"]
    processor = DerivedProcessor(
        image_names = fuyu_image_names,
        own_names = ["image_patches", "image_patches_indices"],
    )
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        column: [[0.0], [0.0]],
    })
    trainer = _refuses(dataset, processor)
    assert isinstance(trainer.data_collator, MyVisionCollator)


def test_a_column_name_this_file_has_never_heard_of_is_refused():
    processor = DerivedProcessor(image_names = ["widget_patches", "widget_offsets"])
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "widget_patches": [[0.0], [0.0]],
    })
    _refuses(dataset, processor)


@pytest.mark.parametrize("column", ["num_crops", "num_tiles"])
def test_an_integer_side_car_is_refused_without_the_processor(column):
    """These plain ints pass the schema; without processor names only the static list refuses them."""
    processor = DerivedProcessor()
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        column: [4, 4],
    })
    _refuses(dataset, processor)


def test_a_raw_eval_split_with_a_derived_column_is_refused():
    processor = DerivedProcessor(image_names = ["widget_patches"])
    trainer = StubTrainer(MyVisionCollator(processor), _text_rows())
    trainer.processing_class = processor
    trainer.eval_dataset = Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}q{RESPONSE_PART}a"],
        "widget_patches": [[0.0]],
    })
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_deriving_never_denylists_the_text_columns():
    processor = DerivedProcessor(
        image_names = ["input_ids", "attention_mask", "token_type_ids", "labels"],
    )
    trainer = StubTrainer(MyVisionCollator(processor), _text_rows())
    trainer.processing_class = processor
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "labels" in out.train_dataset.column_names


def test_a_datasetdict_eval_is_normalized_per_split():
    """type(x) is dict is False for a DatasetDict, yet its splits need per-split normalizing."""
    from datasets import DatasetDict

    trainer = StubTrainer(MyVisionCollator(StrictProcessor()), _text_rows())
    trainer.processing_class = StrictProcessor()
    trainer.eval_dataset = DatasetDict({"raw": _raw_text_rows(),
                                        "pretok": _text_rows()})

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    for key in ("raw", "pretok"):
        columns = out.eval_dataset[key].column_names
        assert "labels" in columns, f"{key} was never masked"
        assert "text" not in columns, f"{key} kept its raw text column"
        split = out.eval_dataset[key]
        out.data_collator([split[i] for i in range(len(split))])


def test_a_multimodal_split_in_a_datasetdict_eval_still_refuses():
    from datasets import DatasetDict

    trainer = _text_only_trainer()
    trainer.eval_dataset = DatasetDict({"a": _text_rows(), "b": _multimodal_rows()})
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_an_iterable_datasetdict_eval_is_normalized_per_split():
    from datasets import IterableDatasetDict

    trainer = StubTrainer(MyVisionCollator(StubProcessor()), _text_rows())
    trainer.eval_dataset = IterableDatasetDict(
        {"a": _text_rows().to_iterable_dataset()},
    )
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "labels" in next(iter(out.eval_dataset["a"]))


def test_a_pretokenized_streaming_dataset_reaches_masking():
    """The map must not read _ex_iterable.batch_size, which a fresh ArrowExamplesIterable lacks."""
    dataset = _text_rows().to_iterable_dataset()
    assert not hasattr(dataset._ex_iterable, "batch_size")

    trainer = StubTrainer(MyVisionCollator(StubProcessor()), dataset)
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    row = next(iter(out.train_dataset))
    assert [l for l in row["labels"] if l != -100] == [20, 21]


def test_a_columnless_streaming_dataset_reaches_masking():
    dataset = _text_rows().to_iterable_dataset()
    dataset._info.features = None       # what an unresolved stream looks like
    assert dataset.column_names is None
    assert not hasattr(dataset._ex_iterable, "batch_size")

    trainer = StubTrainer(MyVisionCollator(StubProcessor()), dataset)
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    row = next(iter(out.train_dataset))
    assert [l for l in row["labels"] if l != -100] == [20, 21]


def _messages_with_an_image():
    return [[
        {"role": "user", "content": [{"type": "image", "image": "cat.png"},
                                     {"type": "text",  "text": "q"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "a"}]},
    ]]


def _messages_of_plain_text():
    return [[
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
    ]]


def test_pretokenized_rows_hiding_images_in_messages_are_refused():
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW)],
        "messages": _messages_with_an_image(),
    })
    collator = MyVisionCollator(StubProcessor())
    trainer = StubTrainer(collator, dataset)

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert trainer.data_collator is collator, "the user's collator was replaced"
    assert "messages" in trainer.train_dataset.column_names


def test_a_pretokenized_iterable_hiding_images_in_messages_is_refused():
    """The row peek must not consume the row it peeked."""
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW)],
        "messages": _messages_with_an_image(),
    }).to_iterable_dataset()
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), dataset)

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert len(list(trainer.train_dataset)) == 1, "the peek consumed the stream"


def test_an_eval_split_hiding_images_in_messages_is_refused():
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW)],
        "messages": _messages_with_an_image(),
    })
    trainer = _text_only_trainer()
    trainer.eval_dataset = dataset
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


@pytest.mark.parametrize("kind", ["input_image", "input_video"])
def test_pretokenized_rows_hiding_an_input_image_part_are_refused(kind):
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW)],
        "messages": [[
            {"role": "user", "content": [{"type": kind, kind: "cat.png"},
                                         {"type": "text", "text": "q"}]},
        ]],
    })
    collator = MyVisionCollator(StubProcessor())
    trainer = StubTrainer(collator, dataset)

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert trainer.data_collator is collator, "the user's collator was replaced"
    assert "messages" in trainer.train_dataset.column_names


def test_pretokenized_rows_with_plain_text_messages_still_pass():
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW)],
        "messages": _messages_of_plain_text(),
    })
    trainer = StubTrainer(MyVisionCollator(StrictProcessor()), dataset)
    trainer.processing_class = StrictProcessor()

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "messages" not in out.train_dataset.column_names
    _collate_every_row(out)


def test_dataset_text_field_pointing_at_conversations_is_refused():
    trainer = _text_only_trainer()
    trainer.args.dataset_text_field = "messages"
    trainer.eval_dataset = Dataset.from_dict({"messages": _messages_of_plain_text()})

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_dataset_text_field_pointing_at_a_real_string_column_is_allowed():
    trainer = _text_only_trainer()
    trainer.args.dataset_text_field = "prompt"
    trainer.eval_dataset = Dataset.from_dict({
        "prompt": [f"{INSTRUCTION_PART}q{RESPONSE_PART}a"],
    })

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "labels" in out.eval_dataset.column_names
    assert "prompt" not in out.eval_dataset.column_names


def test_a_raw_eval_split_whose_text_column_is_structured_is_refused():
    trainer = _text_only_trainer()
    trainer.eval_dataset = Dataset.from_dict({"text": _messages_of_plain_text()})
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_raw_iterable_eval_split_of_real_text_is_still_allowed():
    trainer = _text_only_trainer()
    trainer.eval_dataset = _raw_text_rows().to_iterable_dataset()
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "labels" in next(iter(out.eval_dataset))


def _rows_with_an_image_at(n, image_at):
    import io
    from PIL import Image as PILImage
    from datasets import Image as ImageFeature

    buffer = io.BytesIO()
    PILImage.new("RGB", (2, 2)).save(buffer, format = "PNG")
    media = [{"bytes": buffer.getvalue(), "path": None} if i == image_at else None
             for i in range(n)]
    return Dataset.from_dict({
        "input_ids": [list(ROW)] * n, "media": media,
    }).cast_column("media", ImageFeature())


def test_a_later_row_hiding_an_image_is_refused():
    n = 5
    collator = MyVisionCollator(StubProcessor())
    trainer = StubTrainer(collator, _rows_with_an_image_at(n, image_at = n - 1))

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert trainer.data_collator is collator
    assert "media" in trainer.train_dataset.column_names


def test_the_bounded_scan_reaches_the_end_of_a_long_split():
    n = 200
    trainer = StubTrainer(MyVisionCollator(StubProcessor()),
                          _rows_with_an_image_at(n, image_at = n - 1))
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_long_plain_text_split_is_still_allowed():
    n = 200
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW)] * n,
        "messages": _messages_of_plain_text() * n,
    })
    trainer = StubTrainer(MyVisionCollator(StrictProcessor()), dataset)
    trainer.processing_class = StrictProcessor()

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "messages" not in out.train_dataset.column_names


def test_a_later_streaming_row_hiding_an_image_is_refused():
    from datasets import IterableDataset

    rows = [{"input_ids": list(ROW), "messages": _messages_of_plain_text()[0]},
            {"input_ids": list(ROW), "messages": _messages_of_plain_text()[0]},
            {"input_ids": list(ROW), "messages": _messages_with_an_image()[0]}]
    dataset = IterableDataset.from_generator(lambda: iter(rows))
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), dataset)

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert len(list(trainer.train_dataset)) == len(rows), "the peek consumed the stream"


def test_a_raw_eval_split_whose_later_row_is_not_text_is_refused():
    trainer = _text_only_trainer()
    trainer.eval_dataset = Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}q{RESPONSE_PART}a", None],
    })
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_raw_eval_split_whose_null_is_past_the_sample_is_refused():
    """Value('string') is nullable, and the row sample never reads row 20."""
    n, null_at = 200, 20
    texts = [f"{INSTRUCTION_PART}q{RESPONSE_PART}a"] * n
    texts[null_at] = None
    trainer = _text_only_trainer()
    trainer.eval_dataset = Dataset.from_dict({"text": texts})
    assert null_at not in {i * (n - 1) // 15 for i in range(16)}, "row is sampled"

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


@pytest.mark.parametrize("column", ["urls", "paths", "files"])
def test_an_ambiguous_column_of_media_lists_is_refused(column):
    n = 4
    trainer = StubTrainer(MyVisionCollator(StrictProcessor()), Dataset.from_dict({
        "input_ids": [list(ROW)] * n,
        column: [["https://example.com/cat.jpg", "https://example.com/dog.png"]] * n,
    }))
    trainer.processing_class = StrictProcessor()

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_an_ambiguous_image_column_is_never_decoded_by_the_scan(monkeypatch):
    """No string in PIL image media names a file, so the scan must not decode it."""
    import io
    import datasets.features.image as image_feature
    from PIL import Image as PILImage
    from datasets import Image as ImageFeature

    n = 300
    buffer = io.BytesIO()
    PILImage.new("RGB", (8, 8)).save(buffer, format = "PNG")
    blob = {"bytes": buffer.getvalue(), "path": None}
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW)] * n, "media": [blob] * n,
    }).cast_column("media", ImageFeature())
    decoded = []
    original = image_feature.Image.decode_example
    monkeypatch.setattr(image_feature.Image, "decode_example",
                        lambda self, value, **kw: (decoded.append(1),
                                                   original(self, value, **kw))[1])
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), dataset)

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    # Only the row sample may decode: 16 rows per split, train and eval.
    assert len(decoded) <= 16 * 2, f"{len(decoded)} images decoded for {n} rows"
    assert len(decoded) < n / 4, "the sample is scaling with the dataset"


def test_the_collators_processor_derives_the_multimodal_columns():
    processor = DerivedProcessor(image_names = ["widget_patches"])
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW)],
        "widget_patches": [[0.0]],
    })
    collator = MyVisionCollator(processor)
    trainer = StubTrainer(collator, dataset)

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART,
                                tokenizer = StubTokenizer())

    assert trainer.data_collator is collator
    assert "widget_patches" in trainer.train_dataset.column_names


def test_the_tokenizer_override_still_allows_a_text_only_run():
    trainer = StubTrainer(MyVisionCollator(StrictProcessor()), _text_rows())
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART,
                                  tokenizer = StrictPadTokenizer())
    assert "labels" in out.train_dataset.column_names


def _unmatched_rows(n = 3):
    # No response marker anywhere: every label ends up -100.
    return Dataset.from_dict({"input_ids": [[10, 11, 12]] * n})


def test_a_fully_masked_streaming_train_split_is_reported():
    dataset = _unmatched_rows().to_iterable_dataset()
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), dataset)

    with pytest.raises(ValueError, match = "nothing to train on"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_the_streaming_label_check_does_not_consume_the_stream():
    dataset = _unmatched_rows(n = 5).to_iterable_dataset()
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), dataset)
    with pytest.raises(ValueError, match = "nothing to train on"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert len(list(dataset)) == 5


def test_a_fully_masked_streaming_eval_split_names_the_split():
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), _text_rows())
    trainer.eval_dataset = {"bad": _unmatched_rows().to_iterable_dataset()}
    with pytest.raises(ValueError, match = r"eval_dataset\[bad\]"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_partly_masked_streaming_split_still_trains():
    from datasets import concatenate_datasets

    dataset = concatenate_datasets([_unmatched_rows(n = 2), _text_rows()])
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), dataset.to_iterable_dataset())

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert len(list(out.train_dataset)) == 4


def test_an_image_on_an_unsampled_row_is_refused():
    """The 16-position row sample misses row 5, so only the schema can catch it."""
    n = 200
    collator = MyVisionCollator(StubProcessor())
    trainer = StubTrainer(collator, _rows_with_an_image_at(n, image_at = 5))

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert trainer.data_collator is collator
    assert "media" in trainer.train_dataset.column_names, "the images were dropped"


def test_a_raw_eval_split_with_an_image_on_an_unsampled_row_is_refused():
    import io
    from PIL import Image as PILImage
    from datasets import Image as ImageFeature

    buffer = io.BytesIO()
    PILImage.new("RGB", (2, 2)).save(buffer, format = "PNG")
    n = 200
    media = [{"bytes": buffer.getvalue(), "path": None} if i == 5 else None
             for i in range(n)]
    eval_split = Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}q{RESPONSE_PART}a"] * n, "media": media,
    }).cast_column("media", ImageFeature())

    trainer = _text_only_trainer()
    trainer.eval_dataset = eval_split
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "media" in trainer.eval_dataset.column_names


def test_a_stream_whose_responses_start_later_still_trains():
    """The 16-row stream prefix holds only prompt-only rows, so it must not refuse."""
    from datasets import IterableDataset

    rows = [{"input_ids": [10, 11, 12]} for _ in range(16)]
    rows += [{"input_ids": list(ROW)} for _ in range(4)]
    dataset = IterableDataset.from_generator(lambda: iter(rows))
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), dataset)

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    got = list(out.train_dataset)
    assert len(got) == len(rows)
    assert [l for l in got[-1]["labels"] if l != -100] == [20, 21]


def test_a_stream_masked_past_the_prefix_warns_instead(capsys):
    trainer = StubTrainer(MyVisionCollator(StubProcessor()),
                          _unmatched_rows(n = 40).to_iterable_dataset())
    train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "nothing to train on" in capsys.readouterr().out


def test_an_empty_raw_eval_split_is_handled():
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), _text_rows())
    trainer.eval_dataset = Dataset.from_dict({"text": []})

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert len(out.eval_dataset) == 0
    assert "labels" in out.train_dataset.column_names


def test_an_empty_pretokenized_eval_split_is_handled():
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), _text_rows())
    trainer.eval_dataset = Dataset.from_dict({"input_ids": []})
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert len(out.eval_dataset) == 0


def test_an_eval_only_trainer_is_not_a_crash():
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), None)
    trainer.eval_dataset = _text_rows()

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert out.train_dataset is None
    assert "labels" in out.eval_dataset.column_names


def test_an_eval_only_trainer_on_the_plain_text_path_is_not_a_crash():
    trainer = StubTrainer(DataCollatorForSeq2Seq(tokenizer = StubTokenizer()), None)
    trainer.eval_dataset = _text_rows()
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "labels" in out.eval_dataset.column_names


@pytest.mark.parametrize("column", [
    "image_url", "video_url", "audio_url", "input_image", "input_video",
    "image_path", "img_url", "image_file",
])
def test_a_top_level_media_url_column_is_refused(column):
    collator = MyVisionCollator(StubProcessor())
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        column: ["https://example.com/cat.jpg"] * 2,
    })
    trainer = StubTrainer(collator, dataset)

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert trainer.data_collator is collator, "the user's collator was replaced"
    assert column in trainer.train_dataset.column_names, "the media column was dropped"


@pytest.mark.parametrize("column, value", [
    ("path",      "/data/images/0001.png"),
    ("file_name", "clips/intro.mp4"),
    ("url",       "https://example.com/a.jpeg?width=64"),
    ("uri",       "data:image/png;base64,AAAA"),
])
def test_an_ambiguous_column_pointing_at_media_is_refused(column, value):
    collator = MyVisionCollator(StubProcessor())
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        column: [value] * 2,
    })
    trainer = StubTrainer(collator, dataset)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert trainer.data_collator is collator


@pytest.mark.parametrize("column, value", [
    ("path",      "corpus/shard_0007.jsonl"),
    ("path",      "wiki/en/Anarchism"),
    ("url",       "https://en.wikipedia.org/wiki/Anarchism"),
    ("file_name", "notes.txt"),
    ("source",    "wikipedia"),
    ("doc_id",    "id-42"),
])
def test_a_benign_metadata_column_is_still_allowed(column, value):
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        column: [value] * 2,
    }))

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "labels" in out.train_dataset.column_names, "the text path never ran"
    assert column not in out.train_dataset.column_names


def test_a_raw_eval_split_with_a_media_url_column_is_refused():
    trainer = _text_only_trainer()
    trainer.eval_dataset = Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}q{RESPONSE_PART}a"],
        "image_url": ["https://example.com/cat.png"],
    })
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_an_ambiguous_media_column_is_scanned_past_the_sample():
    """The 16-row sample skips row 5, so the url column itself must be read."""
    n = 200
    urls = ["https://en.wikipedia.org/wiki/Anarchism"] * n
    urls[5] = "https://example.com/cat.jpg"
    collator = MyVisionCollator(StubProcessor())
    trainer = StubTrainer(collator, Dataset.from_dict({
        "input_ids": [list(ROW)] * n, "url": urls,
    }))

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert trainer.data_collator is collator
    assert "url" in trainer.train_dataset.column_names, "the media column was dropped"


def test_a_raw_eval_split_with_an_unsampled_media_url_is_refused():
    n = 200
    paths = ["corpus/shard_0007.jsonl"] * n
    paths[5] = "/data/images/0001.png"
    trainer = _text_only_trainer()
    trainer.eval_dataset = Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}q{RESPONSE_PART}a"] * n, "path": paths,
    })
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_wholly_benign_ambiguous_column_still_passes_the_scan():
    n = 200
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), Dataset.from_dict({
        "input_ids": [list(ROW)] * n, "path": [f"corpus/shard_{i}.jsonl" for i in range(n)],
    }))
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "labels" in out.train_dataset.column_names, "the text path never ran"


class DirectImageProcessorCollator:
    """_is_vision_collator accepts a bare collator.image_processor."""
    def __init__(self, image_names):
        self.image_processor = type("ImageProcessor", (), {
            "model_input_names": list(image_names),
        })()

    def __call__(self, features):
        return {"mine": True}


def test_columns_of_a_directly_held_image_processor_are_multimodal():
    collator = DirectImageProcessorCollator(["my_pixels"])
    trainer = StubTrainer(collator, Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)], "my_pixels": [[0.0, 1.0], [0.0, 1.0]],
    }))

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert trainer.data_collator is collator
    assert "my_pixels" in trainer.train_dataset.column_names, "the media column was dropped"


def test_a_directly_held_image_processor_still_lets_text_only_rows_through():
    trainer = StubTrainer(DirectImageProcessorCollator(["my_pixels"]), _text_rows())
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "labels" in out.train_dataset.column_names, "the text path never ran"


@pytest.mark.parametrize("suffix", [".avif", ".jfif", ".jpe", ".apng", ".ogv", ".wma"])
def test_less_common_media_suffixes_are_recognized(suffix):
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "url": [f"https://example.com/cat{suffix}", f"https://example.com/dog{suffix}"],
    }))
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "url" in trainer.train_dataset.column_names, "the media column was dropped"


def test_an_unscannable_ambiguous_column_is_refused():
    n = 40
    urls = ["some prose, not a file"] * n
    urls[30] = "https://example.com/cat.jpg"        # past the 16-row prefix
    dataset = Dataset.from_dict({"input_ids": [list(ROW)] * n, "url": urls})
    trainer = StubTrainer(MyVisionCollator(StubProcessor()),
                          dataset.to_iterable_dataset())

    with pytest.raises(ValueError, match = "cannot be read past its first rows") as excinfo:
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "['url']" in str(excinfo.value), "the refusal does not name the column"


def test_an_unscannable_non_string_column_is_not_called_media():
    n = 40
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), Dataset.from_dict({
        "input_ids": [list(ROW)] * n, "file": list(range(n)),
    }).to_iterable_dataset())
    train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_padding_collator_rebuild_keeps_the_padding_the_caller_chose():
    collator = DataCollatorWithPadding(tokenizer = StubProcessor(),
                                       padding = "max_length", max_length = 32,
                                       pad_to_multiple_of = 8)
    trainer = StubTrainer(collator, _text_rows())

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert out.data_collator is not collator
    assert out.data_collator.padding == "max_length"
    assert out.data_collator.max_length == 32
    assert out.data_collator.pad_to_multiple_of == 8
    assert hasattr(out.data_collator.tokenizer, "pad")


class OffsetTokenizer(StubTokenizer):
    OFF = 1000

    @classmethod
    def _ids(cls, text):
        return [i + cls.OFF for i in StubTokenizer._ids(text)]


def test_a_raw_eval_split_is_tokenized_with_the_override_tokenizer():
    trainer = StubTrainer(MyVisionCollator(StubProcessor()),
                          Dataset.from_dict({"input_ids": [[i + OffsetTokenizer.OFF
                                                            for i in ROW]] * 2}))
    trainer.eval_dataset = _raw_text_rows()

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART,
                                  tokenizer = OffsetTokenizer())

    row = out.eval_dataset[0]
    assert all(i >= OffsetTokenizer.OFF for i in row["input_ids"]), \
        "eval was encoded with the trainer's processor, not the override"
    assert any(l != -100 for l in row["labels"]), "eval labels are all -100"


def test_precomputed_labels_survive_the_raw_column_drop():
    """Caller-masked labels must survive the raw column drop, as masking intersects them."""
    text = f"{INSTRUCTION_PART}ab{RESPONSE_PART}cd"
    ids = StubTokenizer._ids(text)
    old = [-100] * len(ids)
    old[-2] = ids[-2]                    # the caller masked the final token

    trainer = StubTrainer(DataCollatorForSeq2Seq(tokenizer = StubTokenizer()),
                          Dataset.from_dict({"text": [text] * 2,
                                             "labels": [list(old)] * 2}))
    trainer.processing_class = StubTokenizer()

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert out.train_dataset[0]["labels"] == old, "the caller's mask was lost"


def _meta_trainer(meta, n = 2, iterable = False):
    dataset = Dataset.from_dict({"input_ids": [list(ROW)] * n, "meta": meta})
    if iterable: dataset = dataset.to_iterable_dataset()
    return StubTrainer(MyVisionCollator(StubProcessor()), dataset)


def test_a_nested_provenance_struct_is_not_refused_as_media():
    trainer = _meta_trainer([{"url": "https://en.wikipedia.org/wiki/Cat",
                              "path": "corpus/shard.jsonl",
                              "source": "wiki"}] * 2)

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert any(l != -100 for l in out.train_dataset[0]["labels"])


def test_a_nested_media_reference_is_still_refused():
    trainer = _meta_trainer([{"path": "images/cat.jpg"}] * 2)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_nested_media_reference_past_the_sample_is_still_refused():
    """The 16-row sample never reads row 137."""
    n = 300
    meta = [{"path": "corpus/shard.jsonl"} for _ in range(n)]
    meta[137] = {"path": "images/cat.jpg"}
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(_meta_trainer(meta, n), INSTRUCTION_PART, RESPONSE_PART)


def test_an_unscannable_nested_provenance_struct_is_refused_by_name():
    trainer = _meta_trainer([{"path": "corpus/shard.jsonl"}] * 40, n = 40,
                            iterable = True)
    with pytest.raises(ValueError, match = "cannot be read past its first rows") as excinfo:
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "['meta']" in str(excinfo.value), "the refusal does not name the column"


def test_an_inline_image_url_part_is_still_refused():
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), Dataset.from_dict({
        "input_ids": [list(ROW)] * 2,
        "messages": [[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://x/cat.jpg"}}]}]] * 2,
    }))
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_an_undecoded_image_struct_is_still_refused():
    """datasets.Image(decode=False) is a bytes/path struct; bytes must stay a hard reject."""
    trainer = _meta_trainer([{"bytes": b"\x89PNG", "path": "a"}] * 2)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


@pytest.mark.parametrize("key, value", [
    ("image_path",     "images/cat.jpg"),
    ("video_path",     "clips/intro.mp4"),
    ("audio_path",     "clips/take1.wav"),
    ("image_file",     "images/cat.png"),
    ("image_filename", "cat.jpg"),
    ("image_url",      "https://example.com/cat.jpg"),
])
def test_a_nested_path_style_media_key_is_refused(key, value):
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), Dataset.from_dict({
        "input_ids": [list(ROW)] * 2,
        "messages": [[{"role": "user", "content": "describe", key: value}]] * 2,
    }))

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "messages" in trainer.train_dataset.column_names, "the media was dropped"


def test_a_nested_media_path_in_a_plain_struct_is_refused():
    trainer = _meta_trainer([{"video_path": "clips/intro.mp4",
                              "source": "youtube"}] * 2)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


@pytest.mark.parametrize("column, value", [
    ("video_filename",  "intro.mp4"),
    ("audio_filename",  "take1.wav"),
    ("image_filename",  "cat.jpg"),
    ("video_filenames", ["intro.mp4"]),
    ("audio_filenames", ["take1.wav"]),
])
def test_a_media_filename_column_is_refused(column, value):
    collator = MyVisionCollator(StubProcessor())
    trainer = StubTrainer(collator, Dataset.from_dict({
        "input_ids": [list(ROW)] * 2,
        column: [value] * 2,
    }))

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert trainer.data_collator is collator, "the user's collator was replaced"
    assert column in trainer.train_dataset.column_names, "the media column was dropped"


@pytest.mark.parametrize("key, value", [
    ("file_path",  "images/cat.jpg"),
    ("filepath",   "images/cat.jpg"),
    ("file_name",  "cat.jpg"),
    ("filename",   "cat.jpg"),
    ("file",       "clips/intro.mp4"),
    ("uri",        "https://example.com/cat.jpg"),
    ("media",      "clips/take1.wav"),
    ("source_url", "https://example.com/cat.png"),
    ("paths",      ["images/cat.jpg"]),
    ("urls",       ["https://example.com/cat.jpg"]),
])
def test_a_nested_generic_media_alias_is_scanned_by_value(key, value):
    trainer = _meta_trainer([{key: value}] * 2)

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "meta" in trainer.train_dataset.column_names, "the media was dropped"


def test_a_nested_generic_alias_holding_provenance_still_passes():
    trainer = _meta_trainer([{"file_path": "corpus/shard.jsonl",
                              "uri": "s3://bucket/key.txt"}] * 2)

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert any(l != -100 for l in out.train_dataset[0]["labels"])


class ProcessorWithoutImages:
    def __init__(self):
        self.tokenizer = StubTokenizer()


class SelfPackingCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        ids, position_ids = [], []
        for feature in features:
            ids += list(feature["input_ids"])
            position_ids += list(range(len(feature["input_ids"])))
        return {"input_ids": [ids], "position_ids": [position_ids]}


def test_a_self_packing_collator_holding_a_processor_is_left_alone():
    collator = SelfPackingCollator(ProcessorWithoutImages())
    trainer = StubTrainer(collator, _text_rows())
    trainer.processing_class = StubTokenizer()      # a plain text run
    trainer.args.packing = True

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert out.data_collator is collator, "the custom packing collator was replaced"
    rows = [out.train_dataset[i] for i in range(len(out.train_dataset))]
    assert "position_ids" in out.data_collator(rows), "its packing did not survive"


def test_a_seq2seq_collator_holding_a_processor_is_refused_under_packing():
    collator = DataCollatorForSeq2Seq(tokenizer = ProcessorWithoutImages())
    trainer = StubTrainer(collator, _text_rows())
    trainer.processing_class = StubTokenizer()
    trainer.args.packing = True

    with pytest.raises(ValueError, match = "packing = True` is not supported"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_seq2seq_collator_holding_a_processor_is_still_repaired_without_packing():
    collator = DataCollatorForSeq2Seq(tokenizer = ProcessorWithoutImages())
    trainer = StubTrainer(collator, _text_rows())
    trainer.processing_class = StubTokenizer()

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert out.data_collator is not collator, "still padding through the processor"
    assert hasattr(out.data_collator.tokenizer, "pad")


def test_a_model_input_column_survives_raw_text_tokenization():
    class _ModelWithExtraInput:
        def forward(self, input_ids = None, attention_mask = None, labels = None,
                    sample_weight = None):
            raise AssertionError("not called")

    trainer = _text_only_trainer()
    rows = _raw_text_rows(2).add_column("sample_weight", [0.25, 0.75])
    trainer.eval_dataset = rows
    trainer.model = _ModelWithExtraInput()

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    columns = set(out.eval_dataset.column_names)
    assert "sample_weight" in columns, sorted(columns)
    assert out.eval_dataset[0]["sample_weight"] == 0.25
    assert "text" not in columns, sorted(columns)


def test_a_bare_image_column_of_paths_is_refused():
    trainer = _text_only_trainer()
    trainer.train_dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "img": ["images/cat.jpg", "images/dog.png"],
    })

    with pytest.raises(Exception):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_token_classification_collator_keeps_its_padding_settings():
    from transformers import DataCollatorForTokenClassification

    collator = DataCollatorForTokenClassification(
        tokenizer = StubProcessor(),
        padding = "max_length",
        max_length = 128,
        pad_to_multiple_of = 8,
    )
    trainer = _text_only_trainer()
    trainer.data_collator = collator

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    repaired = out.data_collator
    assert repaired.padding == "max_length", repaired.padding
    assert repaired.max_length == 128, repaired.max_length
    assert repaired.pad_to_multiple_of == 8, repaired.pad_to_multiple_of


def test_a_raw_eval_split_whose_full_scan_fails_is_refused():
    def _needs_both(batch):
        return {"text": [t + str(w) for t, w in zip(batch["text"], batch["weight"])]}

    trainer = _text_only_trainer()
    trainer.eval_dataset = Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}q{i}{RESPONSE_PART}a{i}" for i in range(4)],
        "weight": [1, 2, 3, 4],
    }).with_transform(_needs_both)

    with pytest.raises(ValueError, match = "does not support response-only") as excinfo:
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    # A custom transform may make `weight` unreadable too, so only 'text' is checked.
    assert "'text'" in str(excinfo.value), "the refusal does not name the column"


@pytest.mark.parametrize("fmt", ["torch", "numpy"])
def test_a_formatted_numeric_column_still_reaches_masking(fmt):
    """with_format torch/numpy yields tensors or arrays that _is_plain_text rejects."""
    trainer = _text_only_trainer()
    trainer.train_dataset = Dataset.from_dict({
        "input_ids": [list(ROW)] * 4,
        "sample_weight": [0.25, 0.75, 0.5, 1.0],
        "source_id": [1, 2, 3, 4],
    }).with_format(fmt)

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "labels" in out.train_dataset.column_names, "the split was never masked"


@pytest.mark.parametrize("fmt", ["torch", "numpy"])
def test_a_formatted_image_column_is_still_refused(fmt):
    from datasets import Features, Image, Sequence, Value
    from PIL import Image as PILImage

    picture = PILImage.new("RGB", (2, 2))
    dataset = Dataset.from_dict(
        {"input_ids": [list(ROW)] * 2, "picture": [picture, picture]},
        features = Features({
            "input_ids": Sequence(Value("int32")),
            "picture": Image(),
        }),
    ).with_format(fmt)
    trainer = _text_only_trainer()
    trainer.train_dataset = dataset

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_remove_unused_columns_false_keeps_the_users_columns():
    trainer = _text_only_trainer()
    trainer.train_dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "sample_weight": [0.25, 0.75],
    })
    trainer.args.remove_unused_columns = False

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    columns = set(out.train_dataset.column_names)
    assert "sample_weight" in columns, sorted(columns)
    assert out.train_dataset[0]["sample_weight"] == 0.25


def test_a_bypassed_self_packing_collator_is_refused_under_packing():
    collator = SelfPackingCollator(StubProcessor())   # a processor, so bypassed
    trainer = StubTrainer(collator, _text_rows())
    trainer.args.packing = True

    with pytest.raises(ValueError, match = "does not support response-only") as excinfo:
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "SelfPackingCollator" in str(excinfo.value), "the refusal does not name the collator"
    assert trainer.data_collator is collator, "the user's collator was replaced anyway"


def test_a_bypassed_self_packing_collator_is_untouched_without_packing():
    collator = SelfPackingCollator(StubProcessor())
    trainer = StubTrainer(collator, _text_rows())

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert isinstance(_text_collator_of(out.data_collator), DataCollatorForSeq2Seq)


def test_remove_unused_columns_false_survives_raw_text_tokenization():
    trainer = _text_only_trainer()
    trainer.eval_dataset = _raw_text_rows(2).add_column("sample_weight", [0.25, 0.75])
    trainer.args.remove_unused_columns = False

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    columns = set(out.eval_dataset.column_names)
    assert "sample_weight" in columns, sorted(columns)
    assert out.eval_dataset[0]["sample_weight"] == 0.25
    assert "text" not in columns, sorted(columns)


def test_remove_unused_columns_false_survives_a_raw_train_split():
    rows = _raw_text_rows(2).add_column("sample_weight", [0.25, 0.75])
    trainer = StubTrainer(DataCollatorForSeq2Seq(tokenizer = StubTokenizer()), rows)
    trainer.args.remove_unused_columns = False

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    columns = set(out.train_dataset.column_names)
    assert "sample_weight" in columns, sorted(columns)
    assert "text" not in columns, sorted(columns)


def test_the_packing_refusal_lands_before_the_dataset_is_touched():
    collator = LabelRebuildingVisionCollator(StubProcessor())
    rows = Dataset.from_dict({"text": ["a" * 4, "b" * 4]})
    trainer = StubTrainer(collator, rows)
    trainer.args.packing = True
    before = trainer.train_dataset

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert trainer.train_dataset is before, "the split was mutated before refusing"
    assert trainer.train_dataset.column_names == ["text"]


def test_the_packing_refusal_does_not_map_the_eval_split_either():
    collator = LabelRebuildingVisionCollator(StubProcessor())
    trainer = StubTrainer(collator, _text_rows())
    trainer.eval_dataset = Dataset.from_dict({"input_ids": [list(ROW)]})
    trainer.args.packing = True
    before = trainer.eval_dataset

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert trainer.eval_dataset is before


def test_a_type_tagged_struct_column_is_still_scanned():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "part": [{"type": "text", "content": "hello"},
                 {"type": "image", "content": "cat.jpg"}],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_type_tagged_struct_of_real_text_still_passes():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "part": [{"type": "text", "content": "hello"},
                 {"type": "text", "content": "there"}],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert out is trainer


def test_a_nested_type_tag_is_scanned_too():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "turns": [[{"type": "text", "content": "hi"}],
                  [{"type": "image", "content": "dog.png"}]],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_custom_label_pad_value_survives_the_repair():
    from transformers import DataCollatorForTokenClassification
    collator = DataCollatorForTokenClassification(
        tokenizer = StubProcessor(), padding = "max_length", max_length = 32,
        label_pad_token_id = -1,
    )
    trainer = StubTrainer(collator, _text_rows())
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert isinstance(_text_collator_of(out.data_collator), DataCollatorForSeq2Seq)
    assert out.data_collator.label_pad_token_id == -1
    assert out.data_collator.padding == "max_length"
    assert out.data_collator.max_length == 32


def test_the_default_label_pad_value_is_unchanged():
    from transformers import DataCollatorForTokenClassification
    collator = DataCollatorForTokenClassification(tokenizer = StubProcessor())
    trainer = StubTrainer(collator, _text_rows())
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert out.data_collator.label_pad_token_id == -100


def test_a_float_sequence_column_is_not_proven_text():
    from datasets import Dataset, Features, Sequence, Value
    rows = Dataset.from_dict(
        {"input_ids": [list(ROW), list(ROW)],
         "speech": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]},
        features = Features({
            "input_ids": Sequence(Value("int64")),
            "speech": Sequence(Value("float32")),
        }),
    )
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_an_integer_sequence_column_is_still_proven_text():
    from datasets import Dataset, Features, Sequence, Value
    rows = Dataset.from_dict(
        {"input_ids": [list(ROW), list(ROW)],
         "position_ids": [[0, 1, 2], [0, 1, 2]]},
        features = Features({
            "input_ids": Sequence(Value("int64")),
            "position_ids": Sequence(Value("int64")),
        }),
    )
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    assert train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART) is trainer


def test_a_multidimensional_numeric_column_is_not_proven_text():
    from datasets import Array2D, Dataset, Features, Sequence, Value
    rows = Dataset.from_dict(
        {"input_ids": [list(ROW), list(ROW)],
         "frames": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]},
        features = Features({
            "input_ids": Sequence(Value("int64")),
            "frames": Array2D(shape = (2, 2), dtype = "int32"),
        }),
    )
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_top_level_bytes_column_is_media():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "bytes": ["iVBORw0KGgo=", "iVBORw0KGgo="],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_packing_on_a_raw_bypass_is_refused():
    from transformers import DataCollatorForTokenClassification
    collator = DataCollatorForTokenClassification(tokenizer = StubProcessor())
    rows = Dataset.from_dict({"text": ["a" * 4, "b" * 4]})
    trainer = StubTrainer(collator, rows)
    trainer.args.packing = True
    with pytest.raises(ValueError, match = "packing = True` is not supported"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_packing_on_a_pretokenized_bypass_is_refused_too():
    from transformers import DataCollatorForTokenClassification
    collator = DataCollatorForTokenClassification(tokenizer = StubProcessor())
    trainer = StubTrainer(collator, _text_rows())
    trainer.args.packing = True
    with pytest.raises(ValueError, match = "position_ids"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_packing_subclass_of_a_known_collator_is_refused():
    class PackingSeq2Seq(DataCollatorForSeq2Seq): pass
    trainer = StubTrainer(PackingSeq2Seq(tokenizer = StubProcessor()), _text_rows())
    trainer.args.packing = True
    with pytest.raises(ValueError, match = "packing = True` is not supported"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_pretokenized_bypass_without_packing_is_still_repaired():
    from transformers import DataCollatorForTokenClassification
    collator = DataCollatorForTokenClassification(tokenizer = StubProcessor())
    trainer = StubTrainer(collator, _text_rows())
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert isinstance(_text_collator_of(out.data_collator), DataCollatorForSeq2Seq)


@pytest.mark.parametrize("dtype", ("int8", "int16", "uint8", "uint16"))
def test_a_narrow_integer_sequence_column_is_not_proven_text(dtype):
    from datasets import Dataset, Features, Sequence, Value
    rows = Dataset.from_dict(
        {"input_ids": [list(ROW), list(ROW)], "speech": [[1, 2, 3], [4, 5, 6]]},
        features = Features({
            "input_ids": Sequence(Value("int64")),
            "speech": Sequence(Value(dtype)),
        }),
    )
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


@pytest.mark.parametrize("dtype", ("int32", "int64"))
def test_a_token_width_integer_sequence_is_still_proven_text(dtype):
    from datasets import Dataset, Features, Sequence, Value
    rows = Dataset.from_dict(
        {"input_ids": [list(ROW), list(ROW)],
         "position_ids": [[0, 1, 2], [0, 1, 2]]},
        features = Features({
            "input_ids": Sequence(Value("int64")),
            "position_ids": Sequence(Value(dtype)),
        }),
    )
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    assert train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART) is trainer


class TextTakingModel:
    """Some real models' forward declares a `text` parameter."""
    def forward(self, input_ids = None, attention_mask = None, labels = None,
                text = None): ...


def test_a_forward_declaring_text_does_not_keep_the_raw_string_column():
    rows = Dataset.from_dict({"text": [
        f"{INSTRUCTION_PART}hi{RESPONSE_PART}there",
        f"{INSTRUCTION_PART}yo{RESPONSE_PART}hello",
    ]})
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.model = TextTakingModel()
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "text" not in out.train_dataset.column_names
    assert "input_ids" in out.train_dataset.column_names


def test_a_forward_declaring_text_does_not_keep_a_pretokenized_string_column():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW), [1] * len(ROW)],
        "text": ["a", "b"],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.model = TextTakingModel()
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "text" not in out.train_dataset.column_names


def test_a_raw_bypass_without_packing_is_untouched():
    from transformers import DataCollatorForTokenClassification
    collator = DataCollatorForTokenClassification(tokenizer = StubProcessor())
    rows = Dataset.from_dict({"text": [
        f"{INSTRUCTION_PART}hi{RESPONSE_PART}there",
        f"{INSTRUCTION_PART}yo{RESPONSE_PART}hello",
    ]})
    trainer = StubTrainer(collator, rows)
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert isinstance(_text_collator_of(out.data_collator), DataCollatorForSeq2Seq)


def test_remove_unused_columns_false_still_drops_the_raw_text():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW), [1] * len(ROW)],
        "text": ["a", "b"],
        "sample_weight": [1.0, 2.0],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.args.remove_unused_columns = False

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    kept = out.train_dataset.column_names
    assert "text" not in kept, "the raw strings survived the opt-out"
    assert "sample_weight" in kept, "the opt-out must still keep the user's own columns"


def test_remove_unused_columns_false_without_a_text_column_is_untouched():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "sample_weight": [1.0, 2.0],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.args.remove_unused_columns = False

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "sample_weight" in out.train_dataset.column_names


class AudioOnlyProcessor:
    def __init__(self):
        self.feature_extractor = object()
        self.tokenizer = StubTokenizer()


class VideoOnlyProcessor:
    def __init__(self):
        self.video_processor = object()
        self.tokenizer = StubTokenizer()


@pytest.mark.parametrize("processor, column", [
    (AudioOnlyProcessor, "input_features"),
    (VideoOnlyProcessor, "pixel_values_videos"),
])
def test_an_audio_or_video_processor_is_multimodal_too(processor, column):
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW), [1] * len(ROW)],
        column: [[0.1, 0.2], [0.3, 0.4]],
    })
    collator = DataCollatorForSeq2Seq(tokenizer = processor())
    trainer = StubTrainer(collator, rows)
    trainer.processing_class = StubTokenizer()

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert trainer.data_collator is collator, "the multimodal collator was rebuilt"
    assert column in trainer.train_dataset.column_names, "the modality column went"


def test_a_processor_half_the_column_deriver_asks_for_is_a_multimodal_marker():
    """A count of 2 means both lists name the half, so they have not drifted."""
    import inspect as _inspect
    from unsloth_zoo import dataset_utils as D
    source = _inspect.getsource(D)
    for half in ("image_processor", "video_processor", "feature_extractor",
                 "audio_processor", "qformer_tokenizer"):
        assert source.count(f'"{half}"') >= 2, \
            f"{half} is asked for in one place only, so the two lists have drifted"


def test_remove_unused_columns_false_drops_columns_no_collator_can_stack():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW), [1] * len(ROW)],
        "messages": [[{"role": "user", "content": "hi"}]] * 2,
        "source": ["a", "b"],
        "sample_weight": [1.0, 2.0],
        "aux_target": [[1, 2], [3, 4]],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.args.remove_unused_columns = False

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    kept = out.train_dataset.column_names
    assert "messages" not in kept, "a list of dicts cannot be tensorized"
    assert "source" not in kept, "a string column cannot be tensorized"
    assert "sample_weight" in kept, "a numeric column is what the opt-out is for"
    assert "aux_target" in kept, "a nested numeric column is tensorizable"


def test_a_model_input_column_is_never_judged_by_one_row():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW), [1] * len(ROW)],
        "token_type_ids": [None, None],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.args.remove_unused_columns = False

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "token_type_ids" in out.train_dataset.column_names


def test_a_singular_label_alias_is_dropped_beside_the_masked_labels():
    """DataCollatorForSeq2Seq prefers `label` over `labels`, so the masks would go unused."""
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW), [1] * len(ROW)],
        "label": [0, 1],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.args.remove_unused_columns = False

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    kept = out.train_dataset.column_names
    assert "labels" in kept
    assert "label" not in kept, "the alias would outrank the masks"


@pytest.mark.parametrize("column", ("picture", "pictures", "photo", "photos"))
def test_picture_and_photo_name_media_as_plainly_as_image(column):
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        column: ["cat.jpg", "dog.jpg"],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_nested_integer_column_is_refused_rather_than_dropped():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "frames": [[[1, 2], [3, 4]], [[5, 6], [7, 8]]],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_schema_proof_does_not_survive_a_custom_transform():
    Image = pytest.importorskip("PIL.Image")
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "payload": ["cat", "dog"],
    })

    def _decode(batch):
        batch["payload"] = [Image.new("RGB", (2, 2)) for _ in batch["payload"]]
        return batch

    trainer = StubTrainer(MyVisionCollator(StubProcessor()),
                          rows.with_transform(_decode))
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_custom_transform_is_refused_at_an_unsampled_row_too():
    Image = pytest.importorskip("PIL.Image")
    n = 64
    # The media must sit at an index that the spread row sample never reads.
    sampled = sorted({i * (n - 1) // 15 for i in range(16)})
    hidden = next(i for i in range(n) if i not in sampled)
    rows = Dataset.from_dict({
        "input_ids": [list(ROW)] * n,
        "payload": [f"row{i}" for i in range(n)],
    })

    def _decode(batch):
        batch["payload"] = [
            Image.new("RGB", (2, 2)) if p == f"row{hidden}" else p
            for p in batch["payload"]
        ]
        return batch

    trainer = StubTrainer(MyVisionCollator(StubProcessor()),
                          rows.with_transform(_decode))
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_numpy_formatted_raw_split_reaches_the_tokenizer():
    trainer = _text_only_trainer()
    trainer.eval_dataset = Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}q{i}{RESPONSE_PART}a{i}" for i in range(4)],
    }).with_format("numpy")

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "labels" in out.eval_dataset.column_names


def test_a_numpy_formatted_pretokenized_split_is_masked():
    """A multi-token marker makes ndarray slice comparisons ambiguous inside an `if`."""
    class _MultiTokenTokenizer(StubTokenizer):
        @staticmethod
        def _ids(text):
            return {"<<U>>": [7, 8], "<<A>>": [9, 10]}.get(text) or [
                ord(c) for c in text]

    rows = Dataset.from_dict({
        "input_ids": [[7, 8, 50, 51, 9, 10, 60, 61]] * 4,
    }).with_format("numpy")
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.processing_class.tokenizer = _MultiTokenTokenizer()

    out = train_on_responses_only(trainer, "<<U>>", "<<A>>")
    assert "labels" in out.train_dataset.column_names


def test_packing_off_does_not_reclassify_every_split():
    """The guard's argument is built before its early return for packing off."""
    from unittest.mock import patch

    # PropertyMock never sees `self`, so a plain property counts the reads.
    reads = {"n": 0}
    real = Dataset.features

    def _counting(self):
        reads["n"] += 1
        return real.fget(self)

    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.args.packing = False

    with patch.object(Dataset, "features", property(_counting)):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert reads["n"] <= 4, (
        f"the split schema was read {reads['n']} times for one call; the "
        f"packing guard is classifying splits it immediately discards"
    )


@pytest.mark.parametrize("dtype", ["int16", "int32", "int64"])
def test_raw_pcm_stays_media_at_every_width(dtype):
    from datasets import Features, Sequence, Value

    rows = Dataset.from_dict(
        {"input_ids": [list(ROW), list(ROW)], "speech": [[1, 2, 3], [4, 5, 6]]},
        features = Features({
            "input_ids": Sequence(Value("int32")),
            "speech": Sequence(Value(dtype)),
        }),
    )
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_wide_int_sequence_under_a_text_name_is_still_plain():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
        "aux_target": [[1, 2], [3, 4]],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.args.remove_unused_columns = False

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "aux_target" in out.train_dataset.column_names


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
def test_a_data_uri_is_media_whatever_the_column_is_called(kind):
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "image_data": [f"data:{kind}/png;base64,iVBORw0KGgo="] * 2,
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_an_ordinary_string_column_is_still_plain():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
        "notes": ["some free text", "http://example.com/page"],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "labels" in out.train_dataset.column_names


def test_a_later_multimodal_split_still_reaches_the_vision_collator():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    mine = MyVisionCollator(StubProcessor())
    trainer = StubTrainer(mine, rows)

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    collator = out.data_collator

    text_batch = collator([{"input_ids": list(ROW), "labels": list(ROW)}])
    assert "mine" not in text_batch

    assert collator([{"input_ids": list(ROW), "images": [object()]}]) == {"mine": True}
    assert collator.media is mine, "the displaced collator was thrown away"


def test_the_dispatching_collator_is_picklable():
    """A DataLoader worker under `spawn` pickles the collator, so no closure or type() class."""
    import pickle

    from unsloth_zoo.dataset_utils import _MediaAwareCollator

    assert _MediaAwareCollator.__module__ == "unsloth_zoo.dataset_utils"
    revived = pickle.loads(pickle.dumps(
        _MediaAwareCollator(_PicklableCollator(), _PicklableCollator(), {"images"})))
    assert revived.media_keys == frozenset({"images"})


class _PicklableCollator:
    """Module-level, so the pickling test measures the wrapper and not itself."""
    def __call__(self, features):
        return {"n": len(features)}


@pytest.mark.parametrize("key", ["pixel_values", "image_grid_thw", "input_features"])
def test_an_already_processed_batch_reaches_the_vision_collator(key):
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    mine = MyVisionCollator(StubProcessor())
    collator = train_on_responses_only(
        StubTrainer(mine, rows), INSTRUCTION_PART, RESPONSE_PART).data_collator

    assert collator([{"input_ids": list(ROW), key: object()}]) == {"mine": True}


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
def test_a_data_uri_outside_the_sampled_rows_is_still_media(kind):
    """The data URI must sit outside the 16 rows that `_sample_rows` reads."""
    n = 400
    sampled = sorted({i * (n - 1) // 15 for i in range(16)})
    hidden = next(i for i in range(n) if i not in sampled)
    notes = ["plain text"] * n
    notes[hidden] = f"data:{kind}/png;base64,iVBORw0KGgo="
    rows = Dataset.from_dict({
        "input_ids": [list(ROW)] * n,
        "image_data": notes,
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_repaired_padding_collator_is_not_kept_as_the_media_fallback():
    class _NoPad:
        pad_token_id = 0
        def __call__(self, *a, **k): raise AssertionError("should not be called")

    from transformers import DataCollatorWithPadding

    broken = DataCollatorWithPadding(tokenizer = StubProcessor())
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    out = train_on_responses_only(StubTrainer(broken, rows),
                                  INSTRUCTION_PART, RESPONSE_PART)
    assert not hasattr(out.data_collator, "media"), \
        "the unusable collator was preserved as the media fallback"


def test_the_media_keys_survive_unused_column_removal():
    """The cached signature can strip media from later eval/predict splits before the collator runs."""
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert hasattr(out.data_collator, "media"), "no dispatcher was installed"
    signature = getattr(out, "_signature_columns", None)
    assert signature, "signature columns were never seeded"
    for key in ("images", "pixel_values", "input_features"):
        assert key in signature, f"{key} would be stripped before the collator"
    for key in ("input_ids", "labels"):
        assert key in signature, key


def test_a_raw_conversation_batch_reaches_the_media_collator():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    mine = MyVisionCollator(StubProcessor())
    collator = train_on_responses_only(
        StubTrainer(mine, rows), INSTRUCTION_PART, RESPONSE_PART).data_collator

    conversation = [{"role": "user", "content": [{"type": "image", "image": object()}]}]
    assert collator([{"messages": conversation}]) == {"mine": True}
    assert "mine" not in collator([{"input_ids": list(ROW), "labels": list(ROW)}])


@pytest.mark.parametrize("column", ["image_base64", "img_b64", "image_bytes"])
def test_a_bare_base64_payload_under_a_media_name_is_media(column):
    """A bare base64 payload has no `data:` prefix, so the column name is the evidence."""
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        column: ["iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"] * 2,
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_an_ordinary_string_column_is_still_not_base64_media():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
        "caption": ["a photo of a cat", "a photo of a dog"],
    })
    out = train_on_responses_only(
        StubTrainer(MyVisionCollator(StubProcessor()), rows),
        INSTRUCTION_PART, RESPONSE_PART)
    assert "labels" in out.train_dataset.column_names


def test_a_declared_forward_input_survives_the_seeded_signature():
    """Seeding `_signature_columns` stops the trainer deriving it, so forward inputs must be listed."""
    class Model:
        def forward(self, input_ids = None, attention_mask = None, labels = None,
                    position_ids = None, sample_weight = None, **kw):
            return None

    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.model = Model()
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    signature = getattr(out, "_signature_columns", None)
    assert signature, "signature columns were never seeded"
    for key in ("position_ids", "sample_weight"):
        assert key in signature, f"{key} is declared by forward and would be stripped"
    assert "pixel_values" in signature


def test_a_conversation_column_survives_unused_column_removal():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    signature = getattr(out, "_signature_columns", None)
    assert signature, "signature columns were never seeded"
    for key in ("messages", "conversations"):
        assert key in signature, f"{key} would be stripped before the dispatcher"


def test_the_conversation_keys_are_still_not_dispatch_keys():
    """Conversation keys must not dispatch on name alone, or any `chat` string goes to the vision collator."""
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    dispatcher = out.data_collator
    assert "messages" not in dispatcher.media_keys
    assert not dispatcher._has_media([{"messages": "a plain string, not a conversation"}])
    assert dispatcher._has_media([{"messages": [{"role": "user"}]}])


def _r15_bypass(**args):
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    for k, v in args.items(): setattr(trainer.args, k, v)
    return train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_the_prompt_that_goes_with_the_media_survives():
    out = _r15_bypass()
    signature = getattr(out, "_signature_columns", None)
    assert signature, "signature columns were never seeded"
    for key in ("text", "caption", "image"):
        assert key in signature, f"{key} would be stripped before the collator"


def test_a_configured_label_name_survives():
    out = _r15_bypass(label_names = ["expert_score", "aux_target"])
    signature = getattr(out, "_signature_columns", None)
    for key in ("expert_score", "aux_target"):
        assert key in signature, f"{key} is a configured label and would be stripped"


@pytest.mark.parametrize("key", ["image_base64", "speech", "path"])
def test_every_recognized_media_form_is_dispatchable(key):
    out = _r15_bypass()
    dispatcher = out.data_collator
    keys = dispatcher.media_keys | dispatcher.ambiguous_keys
    assert key in keys, f"{key} is recognized by the guard but not dispatchable"


def test_an_ambiguous_name_is_still_weighed_by_its_value():
    """`path`/`url` may be media or provenance, so the value decides."""
    d = _r15_bypass().data_collator
    assert "path" in d.ambiguous_keys and "path" not in d.media_keys
    assert not d._has_media([{"path": "https://example.com/article"}])
    assert d._has_media([{"path": "https://example.com/cat.jpg?w=64"}])
    assert d._has_media([{"path": "data:image/png;base64,iVBOR"}])


def test_a_list_of_media_paths_is_not_proven_text():
    from unsloth_zoo import dataset_utils as D
    import inspect

    src = inspect.getsource(D.train_on_responses_only)
    assert "_feature_is_bare_string(inner, _depth + 1)" in src, \
        "a string sequence is still not treated like a bare string"
    assert "_looks_like_media_value(value)" in src, \
        "the value scan still weighs only data URIs, not media suffixes"


def test_retained_metadata_is_stripped_before_the_text_collator():
    seen = {}

    class Text:
        def __call__(self, features):
            seen["keys"] = sorted(features[0].keys())
            return {"ok": True}

    class Media:
        def __call__(self, features):
            seen["media"] = True
            return {"ok": True}

    from unsloth_zoo.dataset_utils import _MediaAwareCollator
    d = _MediaAwareCollator(Text(), Media(), {"pixel_values"},
                            {"url"}, {"prompt", "caption"})
    row = {"input_ids": [1, 2], "labels": [1, 2],
           "url": "https://example.com/article", "prompt": "describe it"}
    d([dict(row)])

    assert "media" not in seen, "a text row went to the vision collator"
    assert seen["keys"] == ["input_ids", "labels"], seen["keys"]
    assert set(row) == {"input_ids", "labels", "url", "prompt"}


def test_the_media_path_still_sees_every_kept_column():
    seen = {}

    class Text:
        def __call__(self, features): seen["text"] = True

    class Media:
        def __call__(self, features): seen["keys"] = sorted(features[0].keys())

    from unsloth_zoo.dataset_utils import _MediaAwareCollator
    d = _MediaAwareCollator(Text(), Media(), {"pixel_values"},
                            {"url"}, {"prompt"})
    d([{"input_ids": [1], "pixel_values": [[0.0]], "prompt": "describe it"}])

    assert "text" not in seen
    assert seen["keys"] == ["input_ids", "pixel_values", "prompt"]


def test_a_configured_label_survives_raw_column_removal():
    """Assert on the split itself, since a source grep can match comments."""
    rows = Dataset.from_dict({
        "input_ids": [list(ROW)] * 2,
        "attention_mask": [[1] * len(ROW)] * 2,
        "expert_score": [0.5, 0.25],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.args.label_names = ["expert_score"]

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "expert_score" in out.train_dataset.column_names, (
        f"configured label dropped from split: {out.train_dataset.column_names}"
    )


def test_case_variant_media_columns_survive_unused_column_removal():
    from unsloth_zoo.dataset_utils import _keep_media_columns

    class Split:
        column_names = ["Image", "IMAGE_URL", "text", "unrelated"]

    class Trainer:
        _signature_columns = None
        train_dataset = Split()
        eval_dataset = None
        args = None
        model = None

    trainer = Trainer()
    _keep_media_columns(trainer, {"image", "image_url"})
    kept = set(trainer._signature_columns)
    assert {"Image", "IMAGE_URL", "image", "image_url"} <= kept
    assert "unrelated" not in kept


def test_a_later_split_gets_the_common_case_spellings_anyway():
    """The signature is cached once, so a later `predict()` split cannot add its own column names."""
    from unsloth_zoo.dataset_utils import _keep_media_columns

    class Trainer:
        _signature_columns = None
        train_dataset = None
        eval_dataset = None
        args = None
        model = None

    trainer = Trainer()
    _keep_media_columns(trainer, {"image", "image_url"})
    kept = set(trainer._signature_columns)
    assert {"Image", "IMAGE", "Image_Url", "IMAGE_URL"} <= kept


def test_case_variants_read_every_stored_eval_split():
    from unsloth_zoo.dataset_utils import _case_variants

    class Split:
        def __init__(self, names): self.column_names = names

    class Trainer:
        train_dataset = None
        eval_dataset = {"a": Split(["Audio"]), "b": Split(["Videos"])}

    found = _case_variants(Trainer(), {"audio", "videos"})
    assert {"Audio", "Videos"} <= found


def test_case_variants_survive_a_split_that_refuses_its_columns():
    from unsloth_zoo.dataset_utils import _case_variants

    class Angry:
        @property
        def column_names(self): raise RuntimeError("no")

    class Trainer:
        train_dataset = Angry()
        eval_dataset = None

    assert "Image" in _case_variants(Trainer(), {"image"})


def test_a_tensorizable_companion_column_survives_the_text_path():
    """Only a raw string cannot be stacked, so numeric companions must survive the text path."""
    from unsloth_zoo.dataset_utils import _MediaAwareCollator

    seen = {}
    def text(features): seen["f"] = features; return "text"
    collator = _MediaAwareCollator(text, lambda f: "media", {"image"},
                                   ambiguous_keys = {"url"},
                                   companion_keys = {"output", "content"})
    collator([{"input_ids": [1, 2], "output": 0.5, "content": [1, 2], "url": 3}])
    assert seen["f"][0] == {"input_ids": [1, 2], "output": 0.5,
                            "content": [1, 2], "url": 3}


def test_a_raw_text_companion_column_is_still_stripped():
    from unsloth_zoo.dataset_utils import _MediaAwareCollator

    seen = {}
    def text(features): seen["f"] = features; return "text"
    collator = _MediaAwareCollator(text, lambda f: "media", {"image"},
                                   ambiguous_keys = {"url"},
                                   companion_keys = {"output", "content"})
    collator([{"input_ids": [1], "output": "hello", "url": "a.txt",
               "content": ["a", "b"]}])
    assert seen["f"][0] == {"input_ids": [1]}


def test_holds_raw_text_sees_through_a_nest():
    from unsloth_zoo.dataset_utils import _holds_raw_text
    assert _holds_raw_text("a") is True
    assert _holds_raw_text([{"c": "a"}]) is True
    assert _holds_raw_text([[1, 2], [3]]) is False
    assert _holds_raw_text(0) is False
    assert _holds_raw_text(None) is False


def test_prose_ending_in_a_media_suffix_is_still_text():
    trainer = _text_only_trainer()
    trainer.eval_dataset = Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}which file{RESPONSE_PART}cat.jpg"],
    })

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "labels" in out.eval_dataset.column_names
    assert "text" not in out.eval_dataset.column_names


def test_a_media_suffix_outside_the_text_field_is_still_media():
    trainer = _text_only_trainer()
    trainer.eval_dataset = Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}q{RESPONSE_PART}a"],
        "attachments": ["cat.jpg"],
    })

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_structured_text_field_is_still_scanned():
    trainer = _text_only_trainer()
    trainer.args.dataset_text_field = "messages"
    trainer.eval_dataset = Dataset.from_dict({"messages": _messages_of_plain_text()})

    with pytest.raises(ValueError, match = "does not support response-only"):
        train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)


def test_a_scalar_labels_column_on_a_raw_split_is_not_kept_as_supervision():
    """A scalar `labels` reaching the masking pass raises TypeError on len()."""
    trainer = _text_only_trainer()
    trainer.eval_dataset = Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}q{RESPONSE_PART}a"],
        "labels": [3],
    })

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "labels" in out.eval_dataset.column_names
    assert len(out.eval_dataset["labels"][0]) == len(out.eval_dataset["input_ids"][0])


def test_a_sized_labels_value_is_still_treated_as_supervision():
    dataset = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "labels": [list(ROW), list(ROW)],
    })

    out = _bypass(dataset)

    assert "labels" in out.train_dataset.column_names
    assert len(out.train_dataset["labels"][0]) == len(ROW)


class LabelTakingModel:
    def forward(self, input_ids = None, attention_mask = None, labels = None): ...


def test_a_scalar_labels_column_is_dropped_even_when_forward_declares_labels():
    trainer = _text_only_trainer()
    trainer.model = LabelTakingModel()
    trainer.eval_dataset = Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}q{RESPONSE_PART}a"],
        "labels": [3],
    })

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "labels" in out.eval_dataset.column_names
    assert len(out.eval_dataset["labels"][0]) == len(out.eval_dataset["input_ids"][0])


def test_a_nullable_token_level_labels_column_survives_a_null_first_row():
    text = f"{INSTRUCTION_PART}ab{RESPONSE_PART}cd"
    ids = StubTokenizer._ids(text)
    old = [-100] * len(ids)
    old[-1] = ids[-1]

    trainer = _text_only_trainer()
    trainer.eval_dataset = Dataset.from_dict({
        "text": [text, text],
        "labels": [None, list(old)],
    })

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "labels" in out.eval_dataset.column_names
    assert out.eval_dataset[1]["labels"] == old, "the caller's mask was silently dropped"


def test_a_nullable_scalar_labels_column_is_still_dropped_on_a_null_first_row():
    trainer = _text_only_trainer()
    trainer.model = LabelTakingModel()
    trainer.eval_dataset = Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}q{RESPONSE_PART}a"] * 2,
        "labels": [None, 3],
    })

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "labels" in out.eval_dataset.column_names
    assert len(out.eval_dataset["labels"][0]) == len(out.eval_dataset["input_ids"][0])


def _raw_text_split(**extra):
    rows = {"text": ["<|user|>q0<|assistant|>a0", "<|user|>q1<|assistant|>a1"]}
    rows.update(extra)
    return Dataset.from_dict(rows)


def test_a_scalar_labels_column_is_dropped_even_under_the_opt_out():
    trainer = StubTrainer(MyVisionCollator(StubProcessor()),
                          _raw_text_split(labels = [3, 7]))
    trainer.args.remove_unused_columns = False

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    labels = out.train_dataset[0]["labels"]
    assert isinstance(labels, list), f"scalar labels survived as {labels!r}"


def test_a_configured_label_name_survives_raw_tokenization():
    trainer = StubTrainer(MyVisionCollator(StubProcessor()),
                          _raw_text_split(my_reward = [0.5, 1.5]))
    trainer.args.label_names = ["my_reward"]

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert "my_reward" in out.train_dataset.column_names, \
        "the configured label was tokenized away"


def test_index_is_not_seeded_into_the_signature():
    """transformers 4.57 to 5.14 derives signature columns without `index`."""
    trainer = _text_only_trainer()
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    seeded = getattr(out, "_signature_columns", None) or []
    assert "index" not in seeded, seeded
    assert {"label", "label_ids", "input_ids", "labels"} <= set(seeded)


def test_the_resolved_label_names_survive_unused_column_removal():
    """TRL's RewardTrainer fills `self.label_names` directly, not through `args`."""
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.label_names = ["expert_score", "aux_target"]
    assert getattr(trainer.args, "label_names", None) is None

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    seeded = getattr(out, "_signature_columns", None) or []
    for key in ("expert_score", "aux_target"):
        assert key in seeded, f"{key} is a resolved label and would be stripped"


def test_a_resolved_label_survives_raw_column_removal():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW)] * 2,
        "attention_mask": [[1] * len(ROW)] * 2,
        "expert_score": [0.5, 0.25],
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.label_names = ["expert_score"]

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "expert_score" in out.train_dataset.column_names, (
        f"resolved label dropped from split: {out.train_dataset.column_names}"
    )


def test_a_resolved_label_survives_raw_tokenization():
    trainer = StubTrainer(MyVisionCollator(StubProcessor()),
                          _raw_text_split(my_reward = [0.5, 1.5]))
    trainer.label_names = ["my_reward"]

    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)
    assert "my_reward" in out.train_dataset.column_names, \
        "the resolved label was tokenized away"


def test_a_retained_text_column_is_stripped_before_the_text_collator():
    seen = {}

    class Text:
        def __call__(self, features):
            seen["keys"] = sorted(features[0].keys())
            return {"ok": True}

    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    dispatcher = out.data_collator
    assert "text" in (getattr(out, "_signature_columns", None) or []), \
        "the column never survives removal, so there is nothing to strip"
    dispatcher.text = Text()
    dispatcher([{"input_ids": list(ROW), "labels": list(ROW), "text": "hello"}])
    assert seen["keys"] == ["input_ids", "labels"], seen["keys"]


def test_a_configured_text_field_is_stripped_under_its_own_name():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.args.dataset_text_field = "body"
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    dispatcher = out.data_collator
    assert "body" in (getattr(out, "_signature_columns", None) or [])
    seen = {}
    dispatcher.text = lambda features: seen.setdefault(
        "keys", sorted(features[0].keys()))
    dispatcher([{"input_ids": list(ROW), "body": "hello"}])
    assert seen["keys"] == ["input_ids"], seen["keys"]


def test_a_mixed_case_text_field_is_stripped_too():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    trainer = StubTrainer(MyVisionCollator(StubProcessor()), rows)
    trainer.args.dataset_text_field = "Body"
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    dispatcher = out.data_collator
    assert "Body" in (getattr(out, "_signature_columns", None) or []), \
        "the column never survives removal, so there is nothing to strip"
    seen = {}
    dispatcher.text = lambda features: seen.setdefault(
        "keys", sorted(features[0].keys()))
    dispatcher([{"input_ids": list(ROW), "Body": "hello"}])
    assert seen["keys"] == ["input_ids"], seen["keys"]


def test_the_media_path_still_gets_the_text_field():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    out = train_on_responses_only(
        StubTrainer(MyVisionCollator(StubProcessor()), rows),
        INSTRUCTION_PART, RESPONSE_PART)

    seen = {}
    out.data_collator.media = lambda features: seen.setdefault(
        "keys", sorted(features[0].keys()))
    out.data_collator([{"input_ids": list(ROW), "images": [object()],
                        "text": "describe it"}])
    assert seen["keys"] == ["images", "input_ids", "text"], seen["keys"]


def test_a_tensorizable_text_column_still_reaches_the_text_collator():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    out = train_on_responses_only(
        StubTrainer(MyVisionCollator(StubProcessor()), rows),
        INSTRUCTION_PART, RESPONSE_PART)

    seen = {}
    out.data_collator.text = lambda features: seen.setdefault(
        "keys", sorted(features[0].keys()))
    out.data_collator([{"input_ids": list(ROW), "text": [1, 2, 3]}])
    assert seen["keys"] == ["input_ids", "text"], seen["keys"]


def test_a_repeated_masking_call_keeps_the_dispatcher():
    rows = Dataset.from_dict({
        "input_ids": [list(ROW), list(ROW)],
        "attention_mask": [[1] * len(ROW)] * 2,
    })
    mine = MyVisionCollator(StubProcessor())
    once = train_on_responses_only(StubTrainer(mine, rows),
                                   INSTRUCTION_PART, RESPONSE_PART)
    assert once.data_collator.media is mine

    twice = train_on_responses_only(once, INSTRUCTION_PART, RESPONSE_PART)

    assert hasattr(twice.data_collator, "media"), \
        "the second call threw the dispatcher away"
    assert twice.data_collator.media is mine, "the media fallback was replaced"
    assert twice.data_collator([{"input_ids": list(ROW),
                                 "images": [object()]}]) == {"mine": True}
    assert "mine" not in twice.data_collator(
        [{"input_ids": list(ROW), "labels": list(ROW)}])


def test_a_raw_text_split_is_classified_with_one_column_scan(monkeypatch):
    n = 3000
    dataset = Dataset.from_dict({
        "text": [f"{INSTRUCTION_PART}hi{RESPONSE_PART}yo"] * n,
        "source": [f"s{i}" for i in range(n)],
    })
    read = {"source": 0, "sampled": 0}
    original_iter, original_getitem = Dataset.iter, Dataset.__getitem__

    def counting_iter(self, *args, **kwargs):
        for batch in original_iter(self, *args, **kwargs):
            if list(batch) == ["source"]:
                read["source"] += len(batch["source"])
            yield batch

    def counting_getitem(self, key):
        if isinstance(key, int):
            read["sampled"] += 1
        return original_getitem(self, key)

    monkeypatch.setattr(Dataset, "iter", counting_iter)
    monkeypatch.setattr(Dataset, "__getitem__", counting_getitem)
    trainer = StubTrainer(DataCollatorForSeq2Seq(tokenizer = StubProcessor()), dataset)
    out = train_on_responses_only(trainer, INSTRUCTION_PART, RESPONSE_PART)

    assert len(out.train_dataset) == n
    assert read["source"] == n, read
    assert read["sampled"] == 16 + 1, read  # 16-row sample + bypass peek
