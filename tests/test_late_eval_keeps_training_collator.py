# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""TRL >= 1.7 prepares the sets given to evaluate(): training has to go on with its own collator and labels."""

import inspect
import pickle

import pytest
import torch
from datasets import Dataset
from transformers import DataCollatorForLanguageModeling, DataCollatorForSeq2Seq

import unsloth_zoo.dataset_utils as dataset_utils
from unsloth_zoo.dataset_utils import sft_prepare_dataset

trl = pytest.importorskip("trl")
if "_prepare_dataset" not in inspect.getsource(trl.SFTTrainer.evaluate):
    pytest.skip(reason = "this TRL does not prepare the sets given to evaluate()", allow_module_level = True)

ANSWER = 5
ROWS = [[7, 8 + i, 9] + [10] * (i % 3) + [ANSWER, 20 + i] + [21] * (i % 2) + [1] for i in range(8)]


def _labels(ids):
    at = ids.index(ANSWER) + 1
    return [-100] * at + ids[at:]


LABELLED = [{"input_ids": ids, "labels": _labels(ids)} for ids in ROWS]
PLAIN = [{"input_ids": ids} for ids in ROWS]


class _Trainer(trl.SFTTrainer):
    _prepare_dataset = sft_prepare_dataset


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    words = {"<pad>": 0, "<eos>": 1, **{f"w{i}": i for i in range(2, 64)}}
    backend = Tokenizer(models.WordLevel(words, unk_token = "w2"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", eos_token = "<eos>")


def _trainer(monkeypatch, tmp_path, rows, collator = None, batch = 2, **options):
    from transformers import LlamaConfig, LlamaForCausalLM
    monkeypatch.setattr(dataset_utils, "pack_dataset", trl.data_utils.pack_dataset, raising = False)
    sizes = dict(hidden_size = 16, intermediate_size = 16, num_hidden_layers = 1, num_attention_heads = 2)
    tokenizer = _tokenizer()
    args = trl.SFTConfig(
        output_dir = str(tmp_path), max_steps = 2, max_length = 32, per_device_train_batch_size = batch,
        per_device_eval_batch_size = 2, report_to = "none", save_strategy = "no", use_cpu = True, bf16 = False, fp16 = False,
        **options,
    )
    trainer = _Trainer(
        model = LlamaForCausalLM(LlamaConfig(vocab_size = 64, num_key_value_heads = 2, **sizes)), args = args,
        processing_class = tokenizer, train_dataset = Dataset.from_list(rows), data_collator = collator and collator(tokenizer),
    )
    seen = []
    def note(model, args, kwargs):
        seen.append((model.training, kwargs["input_ids"], kwargs.get("labels")))
    trainer.model.register_forward_pre_hook(note, with_kwargs = True)
    return trainer, seen


def _targets(seen, training):
    return sorted(
        int(y) for mode, _, labels in seen if mode is training for row in labels for y in row[1:] if y != -100
    )


def _wanted(rows):
    return sorted(y for row in rows for y in row.get("labels", row["input_ids"])[1:] if y != -100)


def _lm(tokenizer):
    return DataCollatorForLanguageModeling(tokenizer, mlm = False)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("collator", [None, DataCollatorForSeq2Seq])
@pytest.mark.parametrize("late", ["ids", "labels", "text", "stream", "ids and labels", "labels and ids"])
def test_training_keeps_its_labels(monkeypatch, tmp_path, late, collator, batch):
    trainer, seen = _trainer(monkeypatch, tmp_path, LABELLED, collator, batch)
    before = trainer.data_collator
    plain, labelled = Dataset.from_list(PLAIN), Dataset.from_list(LABELLED)
    text = [{"text": " ".join(f"w{i}" for i in ids[:-1])} for ids in ROWS]
    sets = {
        "ids": plain, "labels": labelled, "text": Dataset.from_list(text), "stream": plain.to_iterable_dataset(),
        "ids and labels": {"a": plain, "b": labelled}, "labels and ids": {"b": labelled, "a": plain},
    }
    metrics = trainer.evaluate(eval_dataset = sets[late])
    assert sum(name.endswith("loss") for name in metrics) == (2 if "and" in late else 1)
    wanted = {"labels": _wanted(LABELLED), "text": None}.get(late, _wanted(PLAIN))
    if "and" in late: wanted = sorted(wanted + _wanted(LABELLED))
    if wanted is not None: assert _targets(seen, False) == wanted
    assert trainer.data_collator is before
    seen.clear()
    trainer.train()
    labels = {tuple(row["input_ids"]): row["labels"] for row in LABELLED}
    assert len(seen) == 2
    for _, ids, given in seen:
        for a, b in zip(ids.tolist(), given.tolist()):
            row = next(row for row in labels if tuple(a[:len(row)]) == row)
            assert b == labels[row] + [-100] * (len(a) - len(row))
    assert "test_loss" in trainer.predict(trainer.train_dataset).metrics


def test_every_token_is_trained_after_a_labelled_set(monkeypatch, tmp_path):
    trainer, seen = _trainer(monkeypatch, tmp_path, PLAIN, _lm)
    plain = trainer.data_collator
    for _ in range(2):
        seen.clear()
        trainer.evaluate(eval_dataset = {"a": Dataset.from_list(LABELLED), "b": Dataset.from_list(PLAIN)})
        assert _targets(seen, False) == sorted(_wanted(LABELLED) + _wanted(PLAIN))
    collator = trainer.data_collator
    assert isinstance(collator, DataCollatorForLanguageModeling) and collator.tokenizer is plain.tokenizer
    for each in (collator, pickle.loads(pickle.dumps(collator))):
        assert torch.equal(each(PLAIN)["labels"], plain(PLAIN)["labels"])
        assert each(LABELLED)["labels"][0].tolist()[:5] == LABELLED[0]["labels"][:5]
    seen.clear()
    trainer.train()
    assert all(torch.equal(given == -100, ids == 0) for _, ids, given in seen) and len(seen) == 2


def test_a_packed_set_keeps_its_texts_apart(monkeypatch, tmp_path):
    trainer, _ = _trainer(monkeypatch, tmp_path, LABELLED, packing = True)
    collator, batches = trainer.data_collator, []
    def note(model, args, kwargs):
        batches.append(kwargs["position_ids"])
    trainer.model.register_forward_pre_hook(note, with_kwargs = True)
    trainer.evaluate(eval_dataset = Dataset.from_list(PLAIN))
    assert trainer.data_collator is collator
    assert sum(int((positions == 0).sum()) for positions in batches) >= len(ROWS)


def test_nothing_is_added_while_the_trainer_is_built(monkeypatch, tmp_path):
    trainer, _ = _trainer(monkeypatch, tmp_path, PLAIN)
    assert "labels" not in trainer.train_dataset.column_names
