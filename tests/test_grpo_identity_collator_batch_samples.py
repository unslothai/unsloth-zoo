# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import inspect

import pytest


def _loss_utils():
    return pytest.importorskip("unsloth_zoo.loss_utils")


def _fake_trainer(model, accepts = True, compute_loss_func = None, shifts = True):
    from transformers.training_args import ParallelMode

    class Args:
        average_tokens_across_devices = False
        n_gpu = 1
        world_size = 1
        parallel_mode = ParallelMode.NOT_DISTRIBUTED

    class Accelerator:
        parallelism_config = None

    class Trainer:
        pass

    t = Trainer()
    t.model = model
    t.args = Args()
    t.accelerator = Accelerator()
    t.model_accepts_loss_kwargs = accepts
    t.compute_loss_func = compute_loss_func
    if shifts is not None: t._loss_shifts_labels = shifts
    return t


def _causal_model():
    """A **kwargs CausalLM, so has_kwargs is True and the counting gate is live."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class TinyForCausalLM(nn.Module):
        accepts_loss_kwargs = False

        def __init__(self, vocab = 11, hidden = 6):
            super().__init__()
            torch.manual_seed(0)
            self.embed = nn.Embedding(vocab, hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias = False)

        def forward(self, input_ids, labels = None, num_items_in_batch = None, **kwargs):
            return self.lm_head(self.embed(input_ids))

    return TinyForCausalLM()


def _grpo_rows(n_prompts = 4):
    return [
        {"prompt": f"What is {i} + {i}? Answer with the number only.", "answer": str(2 * i)}
        for i in range(n_prompts)
    ]


def _call(trainer, batches):
    mod = _loss_utils()
    fn = getattr(mod, "_unsloth_get_batch_samples", None)
    if fn is None: pytest.skip("_unsloth_get_batch_samples not present")
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    return fn(trainer, iter(batches), len(batches))


def test_grpo_identity_collator_batch_is_a_list_of_dicts():
    trl = pytest.importorskip("trl")
    torch = pytest.importorskip("torch")
    from trl.trainer.grpo_trainer import GRPOTrainer, identity

    assert "data_collator=identity" in inspect.getsource(GRPOTrainer.__init__), (
        f"TRL {trl.__version__} GRPOTrainer no longer collates with identity; "
        "re-derive the batch shape this file pins"
    )
    loader = torch.utils.data.DataLoader(
        _grpo_rows(), batch_size = 2, collate_fn = identity,
    )
    batch = next(iter(loader))
    assert isinstance(batch, list) and isinstance(batch[0], dict), (
        f"expected a list of dicts from the identity collator, got {type(batch)}"
    )


def test_a_list_batch_is_not_countable_and_does_not_raise():
    pytest.importorskip("torch")
    batches = [_grpo_rows(), _grpo_rows()]
    samples, count = _call(_fake_trainer(_causal_model()), batches)
    assert count is None, "a list batch carries no labels and must not be counted"
    assert samples == batches, "the batches must be handed back untouched"


def test_a_list_batch_is_not_countable_on_the_widened_route_either():
    pytest.importorskip("torch")
    trainer = _fake_trainer(
        _causal_model(), accepts = False, compute_loss_func = lambda *a, **k: None,
    )
    _, count = _call(trainer, [_grpo_rows()])
    assert count is None


@pytest.mark.parametrize("batch", [
    [],
    [{"prompt": "hi"}],
    [{"labels": [0, 1, 2]}],
])
def test_no_list_batch_shape_reaches_the_counting_body(batch):
    pytest.importorskip("torch")
    _, count = _call(_fake_trainer(_causal_model()), [batch])
    assert count is None


def test_a_mapping_batch_still_counts_exactly_what_it_counted_before():
    """7 is 2 rows x 5 shifted targets minus 3 masked."""
    torch = pytest.importorskip("torch")
    ids = torch.randint(0, 11, (2, 6), generator = torch.Generator().manual_seed(7))
    labels = ids.clone()
    labels[1, 1:4] = -100
    _, count = _call(_fake_trainer(_causal_model()), [{"input_ids": ids, "labels": labels}])
    assert int(count) == 7, f"expected 7 shifted targets, got {count}"


def test_a_mapping_with_non_tensor_labels_declines_instead_of_raising():
    """'in' on non-tensor labels would enter a try that re-raises RuntimeError."""
    pytest.importorskip("torch")
    _, count = _call(_fake_trainer(_causal_model()), [{"labels": [[1, 2, 3]]}])
    assert count is None, "labels with no .ndim must be declined, not counted"


def test_a_mapping_that_is_not_a_dict_subclass_still_counts():
    torch = pytest.importorskip("torch")
    from transformers.tokenization_utils_base import BatchEncoding

    ids = torch.randint(0, 11, (2, 6), generator = torch.Generator().manual_seed(7))
    batch = BatchEncoding({"input_ids": ids, "labels": ids.clone()})
    assert not isinstance(batch, dict), "BatchEncoding stopped being a UserDict"
    _, count = _call(_fake_trainer(_causal_model()), [batch])
    assert int(count) == 10, f"a non-dict Mapping must still be counted, got {count}"
