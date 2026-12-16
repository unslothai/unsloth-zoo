# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Grad-accum count in _unsloth_get_batch_samples mirrors Trainer._get_num_items_in_batch; count
only if model_accepts_loss_kwargs or compute_loss_func, else normalises twice; CPU only."""

import inspect
import re

import pytest


def _loss_utils():
    return pytest.importorskip("unsloth_zoo.loss_utils")


def _source():
    mod = _loss_utils()
    fn = getattr(mod, "_unsloth_get_batch_samples", None)
    if fn is None: pytest.skip("_unsloth_get_batch_samples not present")
    return inspect.getsource(fn)


def test_guard_is_present_and_mirrors_the_stock_predicate():
    src = _source()
    assert "model_accepts_loss_kwargs" in src, (
        "the grad-accum guard is gone; a count returned while the flag is False "
        "gets normalised twice and silently scales gradients by 1/GA"
    )
    assert "compute_loss_func" in src, (
        "the guard must exempt compute_loss_func, which suppresses the division "
        "upstream exactly as stock transformers does"
    )


def test_guard_only_suppresses_never_flips_the_flag():
    """Suppress the count, never the flag: TRL and transformers 5.5.0 set it False by design."""
    src = inspect.getsource(_loss_utils())
    assert not re.search(r"\.model_accepts_loss_kwargs\s*=[^=]", src), (
        "loss_utils must not assign model_accepts_loss_kwargs. Suppressing the "
        "count is enough, and assigning it would override trainers that set it "
        "False deliberately, plus the DeepSpeed sequence-parallel opt-out that "
        "transformers 5.5.0 sets in Trainer.__init__"
    )


def test_stock_trainer_gates_its_count_on_the_same_predicate():
    """If upstream changes this, the guard is mirroring the wrong condition."""
    from transformers import Trainer

    fn = getattr(Trainer, "_get_num_items_in_batch", None)
    if fn is None: pytest.skip("no _get_num_items_in_batch on this transformers")
    try: src = inspect.getsource(fn)
    except (OSError, TypeError): pytest.skip("source unavailable")
    assert "model_accepts_loss_kwargs" in src and "compute_loss_func" in src, (
        "stock transformers no longer gates its token count on these, so the "
        "guard in _unsloth_get_batch_samples is mirroring a stale predicate"
    )


def test_training_step_still_divides_on_the_same_flag():
    from transformers import Trainer

    try: src = inspect.getsource(Trainer.training_step)
    except (OSError, TypeError): pytest.skip("source unavailable")
    assert "model_accepts_loss_kwargs" in src
    assert "num_items_in_batch" in src


def test_losses_fall_back_to_a_mean_when_the_count_is_none():
    """The guard is only safe because every such loss handles None as a mean."""
    ce = pytest.importorskip("unsloth_zoo.fused_losses.cross_entropy_loss")
    fn = getattr(ce, "unsloth_fused_ce_loss", None)
    if fn is None: pytest.skip("unsloth_fused_ce_loss not present")
    doc = (fn.__doc__ or "") + inspect.getsource(fn)
    assert "n_items" in doc, (
        "unsloth_fused_ce_loss no longer takes n_items; re-check the guard"
    )

    trl_sft = pytest.importorskip("trl.trainer.sft_trainer")
    chunked = getattr(trl_sft, "_chunked_cross_entropy_loss", None)
    if chunked is None: pytest.skip("this TRL has no chunked CE")
    src = inspect.getsource(chunked)
    assert "num_items_in_batch is None" in src, (
        "TRL's chunked CE no longer branches on a None count. The guard relies on "
        "it falling back to a mean; re-measure GA-invariance before trusting it."
    )


def test_get_batch_samples_still_returns_the_documented_pair():
    src = _source().strip()
    assert src.endswith("return batch_samples, num_items_in_batch"), (
        "unsloth/models/_utils.py asserts on this exact shape at patch time"
    )


def _tiny_model():
    """Sum/count loss, not mean; a 'CausalLM' name plus **kwargs makes the counter count it."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    class TinyForCausalLM(nn.Module):
        accepts_loss_kwargs = False

        def __init__(self, vocab = 11, hidden = 6):
            super().__init__()
            torch.manual_seed(0)
            self.embed = nn.Embedding(vocab, hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias = False)

        def forward(self, input_ids, labels = None, num_items_in_batch = None, **kwargs):
            logits = self.lm_head(self.embed(input_ids))
            flat_logits = logits[..., :-1, :].reshape(-1, logits.size(-1))
            flat_labels = labels[..., 1:].reshape(-1)
            total = F.cross_entropy(flat_logits, flat_labels, ignore_index = -100, reduction = "sum")
            n = (flat_labels != -100).sum() if num_items_in_batch is None else num_items_in_batch
            return total / n

    return TinyForCausalLM()


def _fake_trainer(model, accepts, compute_loss_func = None, shifts = True):
    from transformers.training_args import ParallelMode

    class Args:
        average_tokens_across_devices = False
        n_gpu = 1
        world_size = 1
        parallel_mode = ParallelMode.NOT_DISTRIBUTED

    class Accelerator:
        parallelism_config = None

    class Trainer:
        # transformers 5.19 divides the count by tp * cp * sp; the stub has no parallelism, so each is 1.
        def get_tp_size(self): return 1
        def get_cp_size(self): return 1
        def get_sp_size(self): return 1

    t = Trainer()
    t.model = model
    t.args = Args()
    t.accelerator = Accelerator()
    t.model_accepts_loss_kwargs = accepts
    t.compute_loss_func = compute_loss_func
    # Without _loss_shifts_labels a stand-in makes stock look like it declined; None omits it for 4.x.
    if shifts is not None: t._loss_shifts_labels = shifts
    return t


def _microbatches(n, tokens_per_row):
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(7)
    out = []
    for _ in range(n):
        ids = torch.randint(0, 11, (2, tokens_per_row + 1), generator = g)
        out.append({"input_ids": ids, "labels": ids.clone()})
    return out


def _accumulate(model, microbatches, count, grad_accum, accepts_loss_kwargs):
    """Mirrors Trainer.training_step's /GA division, skipped when the flag is True with a count or a compute_loss_func
    exists (same in transformers 4.57.6 and 5.5.0); test_training_step_still_divides_on_the_same_flag guards drift."""
    model.zero_grad(set_to_none = True)
    for batch in microbatches:
        loss = model(**batch, num_items_in_batch = count)
        if not accepts_loss_kwargs or count is None:
            loss = loss / grad_accum
        loss.backward()
    return model.lm_head.weight.grad.clone()


def test_accumulated_gradient_matches_the_single_batch_gradient():
    """GA invariance: four equal microbatches must match one batch; returning the count with the flag False divides twice, so grads land at exactly 1/GA."""
    mod = _loss_utils()
    fn = getattr(mod, "_unsloth_get_batch_samples", None)
    if fn is None: pytest.skip("_unsloth_get_batch_samples not present")
    torch = pytest.importorskip("torch")

    grad_accum = 4
    model = _tiny_model()
    microbatches = _microbatches(grad_accum, 5)
    single = {
        "input_ids": torch.cat([b["input_ids"] for b in microbatches]),
        "labels":    torch.cat([b["labels"]    for b in microbatches]),
    }
    reference = _accumulate(model, [single], None, 1, False)

    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    _, guarded = fn(_fake_trainer(model, False), iter(microbatches), grad_accum)
    assert guarded is None, "the guard must suppress the count when the flag is False"
    after = _accumulate(model, microbatches, guarded, grad_accum, False)
    assert torch.allclose(after, reference, atol = 1e-6), (
        "accumulated gradients no longer match the single batch gradient"
    )

    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    _, unguarded = fn(_fake_trainer(model, True), iter(microbatches), grad_accum)
    assert unguarded is not None
    before = _accumulate(model, microbatches, unguarded, grad_accum, False)
    ratio = (before.norm() / reference.norm()).item()
    assert abs(ratio - 1.0 / grad_accum) < 1e-4, (
        f"expected the double normalised gradient at 1/GA, measured x{ratio}"
    )


def test_custom_loss_counts_tokens_without_model_forward_kwargs():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    class ExplicitForCausalLM(type(_tiny_model())):
        def forward(self, input_ids):
            return self.lm_head(self.embed(input_ids))

    def compute_loss(logits, labels, num_items_in_batch = None):
        total = F.cross_entropy(
            logits[..., :-1, :].reshape(-1, logits.size(-1)),
            labels[..., 1:].reshape(-1),
            reduction = "sum",
        )
        count = (labels[..., 1:] != -100).sum() if num_items_in_batch is None else num_items_in_batch
        return total / count

    model = ExplicitForCausalLM()
    batches = _microbatches(2, 5)
    batches[1]["labels"][:, 1:4] = -100
    full_input = torch.cat([batch["input_ids"] for batch in batches])
    full_labels = torch.cat([batch["labels"] for batch in batches])
    compute_loss(model(full_input), full_labels).backward()
    reference_grad = model.lm_head.weight.grad.clone()
    model.zero_grad(set_to_none = True)

    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(model, False, compute_loss), iter(batches), len(batches),
    )
    for batch in batches:
        compute_loss(model(batch["input_ids"]), batch["labels"], count).backward()

    torch.testing.assert_close(model.lm_head.weight.grad, reference_grad)
    assert count == 14


@pytest.mark.parametrize("name", ["ExplicitForCausalLM", "MysteryHead"])
def test_a_module_carrying_no_shifted_label_signal_is_not_counted(name):
    """The widened count needs a positive shifted-label signal, which a hand-written nn.Module lacks; its class name is not guessed at, so behaviour stays as today."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    cls = type(name, (nn.Module,), {"forward": lambda self, input_ids, labels = None: None})
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(cls(), False, lambda *a, **k: None, shifts = None),
        iter(_microbatches(2, 5)), 2,
    )
    assert count is None


def test_a_real_loss_type_outranks_the_detector_fallback():
    """A real loss_type outranks the detector: a masked LM's unshifted labels still decline."""
    pytest.importorskip("torch")

    class ExplicitForCausalLM(type(_tiny_model())):
        def forward(self, input_ids, labels = None): return None

    model = ExplicitForCausalLM()
    model.loss_type = "ForMaskedLM"
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(model, False, lambda *a, **k: None, shifts = None),
        iter(_microbatches(2, 5)), 2,
    )
    assert count is None


# *ForSequenceClassification has one label per row; labels[..., 1:] raises RuntimeError.


def _tiny_sequence_classifier():
    """Needs the LlamaModel.forward patch to look causal, else it passes for the wrong reason."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    def LlamaModel_fast_forward(self, input_ids, **kwargs):
        raise AssertionError("the counter must never call the model")

    class Backbone(nn.Module):
        forward = LlamaModel_fast_forward

    class LlamaForSequenceClassification(nn.Module):
        def __init__(self, vocab = 11, hidden = 6, num_labels = 3):
            super().__init__()
            torch.manual_seed(0)
            self.model = Backbone()
            self.score = nn.Linear(hidden, num_labels, bias = False)

        def forward(self, input_ids, **kwargs):
            raise AssertionError("the counter must never call the model")

    return LlamaForSequenceClassification()


def test_the_classifier_fixture_really_is_detected_as_causal():
    """Guards the fixture: if the walk stops matching the patched backbone, the classification tests below would pass without exercising anything."""
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    mod._unsloth_get_batch_samples(
        _fake_trainer(_tiny_sequence_classifier(), True), iter([]), 0,
    )
    has_kwargs, *_ = mod.ALLOWED_NUM_ITEMS_IN_BATCH["LlamaForSequenceClassification"]
    assert has_kwargs, (
        "the fixture no longer reproduces the _fast_forward descent, so the "
        "classification tests are no longer testing the real situation"
    )


def _classification_batch(batch_size, seq_len = 5, with_attention_mask = True):
    """One label per row, which is what a sequence classifier is trained on."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(13)
    batch = {
        "input_ids": torch.randint(0, 11, (batch_size, seq_len), generator = g),
        "labels": torch.randint(0, 3, (batch_size,), generator = g),
    }
    if with_attention_mask:
        batch["attention_mask"] = torch.ones(batch_size, seq_len, dtype = torch.long)
    return batch


@pytest.mark.parametrize("batch_size", [1, 2, 4])
@pytest.mark.parametrize("with_attention_mask", [True, False])
@pytest.mark.parametrize("custom_loss", [True, False])
def test_classification_labels_are_never_run_through_the_causal_counter(
    batch_size, with_attention_mask, custom_loss,
):
    """Classification labels must never reach the causal counter: batch_size 1 gives an empty slice, with no mask the
    count is silently one short, with a mask the run dies; the custom_loss False case also fails on main."""
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    batch = _classification_batch(batch_size, with_attention_mask = with_attention_mask)
    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(_tiny_sequence_classifier(), False,
                      (lambda *a, **k: None) if custom_loss else None),
        iter([batch]), 1,
    )
    # A custom loss gets every row label (unshifted), never the causal count.
    expected = batch_size if custom_loss else None
    assert (count if count is None else int(count)) == expected, (
        f"batch_size={batch_size} attention_mask={with_attention_mask} "
        f"custom_loss={custom_loss}: expected {expected}, got {count}"
    )


@pytest.mark.parametrize("stock_counter", [True, False])
@pytest.mark.parametrize("accepts", [True, False])
def test_custom_classifier_loss_gets_trainers_unshifted_count(accepts, stock_counter):
    import torch
    from transformers import Trainer

    counter = getattr(Trainer, "_get_num_items_in_batch", None)
    if stock_counter and counter is None:
        pytest.skip("Trainer._get_num_items_in_batch first ships in transformers 4.57; stock_counter=False covers older")
    trainer = _fake_trainer(_tiny_sequence_classifier(), accepts, lambda *a, **k: None, shifts = False)
    if stock_counter:
        trainer._get_num_items_in_batch = counter.__get__(trainer)
    batches = [_classification_batch(3), _classification_batch(2)]
    batches[0]["labels"][1] = -100
    sampled, count = _loss_utils()._unsloth_get_batch_samples(
        trainer, iter(batches), 2, torch.device("cpu"),
    )
    assert len(sampled) == 2
    assert count is not None and int(count) == 4
    trainer.compute_loss_func = None
    assert _loss_utils()._unsloth_get_batch_samples(trainer, iter(batches), 2, torch.device("cpu"))[1] is None


@pytest.mark.parametrize("stock_counter", [True, False])
@pytest.mark.parametrize("strict", [True, False])
def test_custom_classifier_loss_gradient_matches_fp64_full_batch(tmp_path, strict, stock_counter):
    """A real Trainer step (batch 2, GA 2) with the Unsloth counter and a sum / num_items_in_batch
    classification loss must give the fp64 mean-over-the-window gradient: without the count the strict
    loss raises and the numel fallback scales the gradient by GA."""
    import types

    import torch
    from transformers import LlamaConfig, LlamaForSequenceClassification, Trainer, TrainingArguments

    if stock_counter and getattr(Trainer, "_get_num_items_in_batch", None) is None:
        pytest.skip("Trainer._get_num_items_in_batch first ships in transformers 4.57; stock_counter=False covers older")
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 32, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 1, num_labels = 3, pad_token_id = 0,
    )
    model = LlamaForSequenceClassification(config).float()
    reference = LlamaForSequenceClassification(config).double()
    reference.load_state_dict(model.state_dict())
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(1, 32, (4, 6), generator = g)
    labels = torch.tensor([0, 2, -100, 1])
    rows = [{"input_ids": ids[i], "labels": labels[i]} for i in range(4)]

    def criterion(outputs, labels, num_items_in_batch = None):
        total = torch.nn.functional.cross_entropy(outputs.logits.float(), labels, reduction = "sum")
        if num_items_in_batch is None and not strict:
            num_items_in_batch = (labels != -100).sum()
        return total / num_items_in_batch

    grads = {}

    class Grab(__import__("transformers").TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model = None, **kwargs):
            grads["score"] = model.score.weight.grad.detach().double().clone()

    args = TrainingArguments(
        output_dir = str(tmp_path), per_device_train_batch_size = 2, gradient_accumulation_steps = 2,
        max_steps = 1, learning_rate = 0.0, optim = "sgd", max_grad_norm = 0.0, use_cpu = True,
        report_to = [], save_strategy = "no", logging_strategy = "no", dataloader_num_workers = 0,
        remove_unused_columns = False,
    )
    # Older transformers have no counter: None takes the inline fallback.
    TrainerClass = Trainer if stock_counter else type("OldTrainer", (Trainer,), {"_get_num_items_in_batch": None})
    trainer = TrainerClass(
        model = model, args = args, train_dataset = rows, compute_loss_func = criterion,
        callbacks = [Grab()],
    )
    trainer.get_batch_samples = types.MethodType(mod._unsloth_get_batch_samples, trainer)
    trainer.train()

    logits = reference(input_ids = ids).logits
    oracle = torch.nn.functional.cross_entropy(logits, labels, reduction = "sum") / (labels != -100).sum()
    oracle.backward()
    error = (grads["score"] - reference.score.weight.grad).abs().max().item()
    scale = reference.score.weight.grad.abs().max().item()
    assert error <= 1e-5 * max(scale, 1.0), (error, scale)


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_a_classifier_the_detector_never_matches_is_not_widened_into(batch_size):
    """An unpatched backbone matches nothing; its custom loss still gets the unshifted row count, never the causal one."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()

    class DebertaV2ForSequenceClassification(nn.Module):
        def forward(self, input_ids, **kwargs): return None

    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(DebertaV2ForSequenceClassification(), False, lambda *a, **k: None),
        iter([_classification_batch(batch_size)]), 1,
    )
    assert count is not None and int(count) == batch_size, f"batch_size={batch_size}: counted {count} on row labels"


@pytest.mark.parametrize("labels", [
    [[1, 2, 3], [4, 5, 6]],          # a plain nested list
    "not labels at all",             # a string, which has no .ndim either
])
def test_labels_without_ndim_are_not_counted_instead_of_killing_the_run(labels):
    """Labels without .ndim are not counted; the enclosing except re-raises as RuntimeError and kills the run, where stock Trainer swallows it and keeps training."""
    torch = pytest.importorskip("torch")
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()

    class ExplicitForCausalLM(type(_tiny_model())):
        def forward(self, input_ids): return None

    batch = {"input_ids": torch.randint(0, 11, (2, 6)), "labels": labels}
    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(ExplicitForCausalLM(), False, lambda *a, **k: None), iter([batch]), 1,
    )
    assert count is None, f"expected no count for uncountable labels, got {count}"


def test_numpy_labels_still_count():
    """The guard keys on .ndim, not torch.is_tensor, so numpy labels from a collator keep counting as they do today instead of quietly losing it."""
    torch = pytest.importorskip("torch")
    numpy = pytest.importorskip("numpy")
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()

    batch = {"labels": numpy.arange(12, dtype = "int64").reshape(2, 6)}
    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(_tiny_model(), True), iter([batch]), 1,
    )
    assert count is not None and int(count) == 10, f"numpy labels stopped counting: {count}"


@pytest.mark.parametrize("via", ["flag", "loss_type"])
@pytest.mark.parametrize("head, loss_type, labels_shape, true_count", [
    ("ViTForImageClassification", "ForImageClassification", (4,), 4),
    ("SegformerForSemanticSegmentation", "ForSemanticSegmentation", (2, 8, 8), 128),
    # 2D, token aligned, column 0 supervised and NOT shifted; rank alone cannot tell it from a causal batch, so eligibility asks what the loss does.
    ("BertForMaskedLM", "ForMaskedLM", (2, 6), 12),
])
def test_only_a_shifted_label_loss_may_enable_the_new_count(
    via, head, loss_type, labels_shape, true_count,
):
    """The new route needs a positive shifted-label signal, not a suffix list: vision batches and masked LMs lose
    targets to labels[..., 1:]; `flag` is transformers 5.x _loss_shifts_labels, `loss_type` the 4.x lookup."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()

    cls = type(head, (nn.Module,), {"forward": lambda self, *a, **kw: None})
    model = cls()
    model.loss_type = loss_type
    batch = {"labels": torch.randint(0, 3, labels_shape)}
    if head == "BertForMaskedLM":
        batch["input_ids"] = torch.randint(0, 11, labels_shape)
    else:
        batch["pixel_values"] = torch.randn(labels_shape[0], 3, 8, 8)

    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(model, False, lambda *a, **k: None,
                      shifts = False if via == "flag" else None),
        iter([batch]), 1,
    )
    assert count is None, (
        f"{head} via {via}: counted {count} where the true label count is {true_count}"
    )


def test_the_shifted_label_signal_survives_patch_loss_functions():
    """Keys are snapshotted at import, since patch_loss_functions rewrites LOSS_MAPPING; an identity
    check would drop the count on transformers lacking Trainer._loss_shifts_labels."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    mod = _loss_utils()
    if not hasattr(mod, "_loss_shifts_labels"): pytest.skip("signal helper not present")

    causal = type("LlamaForCausalLM", (nn.Module,), {"forward": lambda self, x: None})()
    causal.loss_type = "ForCausalLM"
    masked = type("BertForMaskedLM", (nn.Module,), {"forward": lambda self, x: None})()
    masked.loss_type = "ForMaskedLM"
    trainer = object()  # no _loss_shifts_labels, so the loss_type branch answers

    assert mod._loss_shifts_labels(trainer, causal, False) is True
    # Restore LOSS_MAPPING afterwards: it is process global, so a rewritten mapping leaks into every later test in the session.
    lu = pytest.importorskip("transformers.loss.loss_utils")
    saved = dict(lu.LOSS_MAPPING)
    try:
        mod.patch_loss_functions(lambda *a, **k: None, torch_compile = False)
        assert mod._loss_shifts_labels(trainer, causal, False) is True, (
            "patching LOSS_MAPPING switched the causal signal off, which silently "
            "disables the count for every custom loss on this transformers"
        )
        assert mod._loss_shifts_labels(trainer, masked, False) is False
    finally:
        lu.LOSS_MAPPING.clear()
        lu.LOSS_MAPPING.update(saved)


def _two_rank_trainer(model, peer_count, peer_flags):
    """This rank plus one simulated peer; the count path makes one collective over [count, degenerate, all_short], so the stub answers with the peer's triple."""
    torch = pytest.importorskip("torch")
    t = _fake_trainer(model, True)
    t.args.average_tokens_across_devices = True
    t.args.world_size = 2
    calls = []

    def gather(x):
        calls.append(tuple(x.shape))
        peer = torch.tensor([peer_count, *peer_flags], dtype = x.dtype)
        return torch.cat([x.reshape(-1), peer])
    t.accelerator.gather = gather
    t.gather_calls = calls
    return t


def test_the_distributed_count_path_makes_exactly_one_collective():
    """Exactly one collective: a second gather deadlocks ranks whose collective counts differ."""
    torch = pytest.importorskip("torch")
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()

    ids = torch.randint(0, 11, (2, 6))
    trainer = _two_rank_trainer(_tiny_model(), peer_count = 10, peer_flags = [0, 0])
    mod._unsloth_get_batch_samples(trainer, iter([{"input_ids": ids, "labels": ids.clone()}]), 1)
    assert trainer.gather_calls == [(3,)], (
        f"expected one gather of [count, degenerate, all_short], got {trainer.gather_calls}"
    )


def test_a_locally_short_rank_keeps_the_gathered_count():
    """all_short is rank-local but the gathered count is global: a rank holding only [B, 1] batches must keep it, or the ranks normalise differently."""
    torch = pytest.importorskip("torch")
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()

    short = {"input_ids": torch.randint(0, 11, (2, 1)), "labels": torch.randint(0, 11, (2, 1))}
    trainer = _two_rank_trainer(_tiny_model(), peer_count = 10, peer_flags = [0, 0])
    _, count = mod._unsloth_get_batch_samples(trainer, iter([short]), 1)
    assert count is not None and int(count) == 10, (
        f"the short rank dropped the gathered count and got {count}"
    )


def test_an_all_short_world_still_declines_the_zero_count():
    """If every rank is short the gathered total really is 0; returning it would be a division by zero in the custom loss, so the count is declined."""
    torch = pytest.importorskip("torch")
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()

    short = {"input_ids": torch.randint(0, 11, (2, 1)), "labels": torch.randint(0, 11, (2, 1))}
    trainer = _two_rank_trainer(_tiny_model(), peer_count = 0, peer_flags = [0, 1])
    _, count = mod._unsloth_get_batch_samples(trainer, iter([short]), 1)
    assert count is None, f"an all-short world handed back {count}"


def test_one_degenerate_rank_makes_every_rank_decline():
    """A layout uncountable on one rank is declined on all: peers keeping a divisor that rank dropped would scale gradients differently."""
    torch = pytest.importorskip("torch")
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()

    ids = torch.randint(0, 11, (2, 6))
    healthy = {"input_ids": ids, "labels": ids.clone()}
    trainer = _two_rank_trainer(_tiny_model(), peer_count = 10, peer_flags = [1, 0])
    _, count = mod._unsloth_get_batch_samples(trainer, iter([healthy]), 1)
    assert count is None, (
        f"a healthy rank kept {count} while its peer dropped the count"
    )


def test_a_short_microbatch_does_not_void_the_whole_accumulation_group():
    """A [B, 1] member adds 0 targets but the group total stays positive; voiding the group would pass None to a custom loss and lose GA invariance."""
    torch = pytest.importorskip("torch")
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()

    short = {"input_ids": torch.randint(0, 11, (2, 1)), "labels": torch.randint(0, 11, (2, 1))}
    ids = torch.randint(0, 11, (2, 6))
    normal = {"input_ids": ids, "labels": ids.clone()}
    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(_tiny_model(), True), iter([short, normal]), 2,
    )
    assert count is not None and int(count) == 10, (
        f"expected the group total of 10 from the normal member, got {count}"
    )

    # Every member short means the total really is 0, and that must stay a no count.
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(_tiny_model(), True), iter([short, short]), 2,
    )
    assert count is None, f"an all-short group must not hand back 0, got {count}"


def test_token_classification_labels_are_not_silently_miscounted():
    """Unshifted token-classification labels make a causal count one short per row; nothing raises."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()

    def LlamaModel_fast_forward(self, input_ids, **kwargs): return None

    class Backbone(nn.Module):
        forward = LlamaModel_fast_forward

    class LlamaForTokenClassification(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()

        def forward(self, input_ids, **kwargs): return None

    batch = {
        "input_ids": torch.randint(0, 11, (2, 5)),
        "attention_mask": torch.ones(2, 5, dtype = torch.long),
        "labels": torch.randint(0, 3, (2, 5)),
    }
    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(LlamaForTokenClassification(), True), iter([batch]), 1,
    )
    assert count is None, (
        f"token-classification targets were counted as shifted causal ones and "
        f"returned {count}, where the true unshifted target count is 10"
    )


def test_causal_model_with_a_single_label_column_degrades_to_no_count():
    """labels[..., 1:] of one column is empty; the count would be 0 and sum/count losses divide by it."""
    torch = pytest.importorskip("torch")
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    batch = {
        "input_ids": torch.randint(0, 11, (2, 1)),
        "labels": torch.randint(0, 11, (2, 1)),
    }
    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(_tiny_model(), True), iter([batch]), 1,
    )
    assert count is None, f"expected no count for a single label column, got {count}"


@pytest.mark.parametrize("forward_has_kwargs", [True, False])
@pytest.mark.parametrize("custom_loss", [True, False])
@pytest.mark.parametrize("accepts", [True, False])
def test_eligibility_truth_table_for_a_causal_model(forward_has_kwargs, custom_loss, accepts):
    """Needs a causal model and a consumer; accepts only suppresses a **kwargs forward with no
    custom loss."""
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    if forward_has_kwargs:
        model = _tiny_model()
    else:
        class ExplicitForCausalLM(type(_tiny_model())):
            def forward(self, input_ids):
                return self.lm_head(self.embed(input_ids))
        model = ExplicitForCausalLM()

    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(model, accepts, (lambda *a, **k: None) if custom_loss else None),
        iter(_microbatches(2, 5)), 2,
    )
    expected = (forward_has_kwargs or custom_loss) and (accepts or custom_loss)
    if expected:
        assert count is not None and int(count) == 20, f"expected 20 targets, got {count}"
    else:
        assert count is None, f"expected no count, got {count}"


def test_a_vlm_with_an_explicit_forward_and_a_custom_loss_still_counts():
    """The VLM branch sets the causal flag too, so widening reaches it as well."""
    torch = pytest.importorskip("torch")
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()

    class TinyForConditionalGeneration(type(_tiny_model())):
        def forward(self, input_ids):
            return self.lm_head(self.embed(input_ids))

    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(TinyForConditionalGeneration(), False, lambda *a, **k: None),
        iter(_microbatches(2, 5)), 2,
    )
    assert count is not None and int(count) == 20, f"expected 20 targets, got {count}"


@pytest.mark.parametrize("forward_has_kwargs", [True, False])
@pytest.mark.parametrize("custom_loss", [True, False])
def test_seq2seq_is_never_run_through_the_causal_counter(forward_has_kwargs, custom_loss):
    """Seq2seq models must skip the causal counter: encoder mask length differs and the AND raises."""
    torch = pytest.importorskip("torch")
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()

    if forward_has_kwargs:
        class Seq2SeqForConditionalGeneration(type(_tiny_model())):
            def __init__(self):
                super().__init__()
                self.config = type("Config", (), {"is_encoder_decoder": True})()
            def forward(self, input_ids, **kwargs):
                return self.lm_head(self.embed(input_ids))
    else:
        class Seq2SeqForConditionalGeneration(type(_tiny_model())):
            def __init__(self):
                super().__init__()
                self.config = type("Config", (), {"is_encoder_decoder": True})()
            def forward(self, input_ids):
                return self.lm_head(self.embed(input_ids))

    batch = {
        # Encoder input_ids and attention_mask are longer than the decoder labels, the shape mismatch that kills the run.
        "input_ids": torch.randint(0, 11, (2, 9)),
        "attention_mask": torch.ones(2, 9, dtype = torch.long),
        "labels": torch.randint(0, 11, (2, 4)),
    }
    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(Seq2SeqForConditionalGeneration(), True,
                      (lambda *a, **k: None) if custom_loss else None),
        iter([batch]), 1,
    )
    # Either way no count: with **kwargs the batch already dies on main (encoder mask won't
    # broadcast), so the mean beats RuntimeError; without **kwargs only the widened gate admits one.
    assert count is None, f"seq2seq returned {count}"


def test_a_seq2seq_batch_carrying_no_encoder_mask_counts_exactly_as_before():
    """Whisper-style batches (no attention_mask) are counted today, off by one row; keep it unchanged."""
    torch = pytest.importorskip("torch")
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()

    class WhisperForConditionalGeneration(type(_tiny_model())):
        def __init__(self):
            super().__init__()
            self.config = type("Config", (), {"is_encoder_decoder": True})()
        def forward(self, input_ids, **kwargs):
            return self.lm_head(self.embed(input_ids))

    batch = {"labels": torch.randint(0, 11, (2, 4))}
    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(WhisperForConditionalGeneration(), True), iter([batch]), 1,
    )
    assert count is not None and int(count) == 6, (
        f"the pre-existing seq2seq count changed from 6 to {count}; that rescales "
        f"every live Whisper and Florence2 run"
    )


@pytest.mark.parametrize("shifts, expected", [(True, 10), (None, None)])
def test_an_lm_head_model_follows_the_shifted_label_signal(shifts, expected):
    """GPT2LMHeadModel is unmatched by the walk; counts only when Trainer._loss_shifts_labels is True."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()

    class GPT2LMHeadModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Module()

        def forward(self, input_ids): return None

    ids = torch.randint(0, 11, (2, 6))
    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(GPT2LMHeadModel(), False, lambda *a, **k: None, shifts = shifts),
        iter([{"input_ids": ids, "labels": ids.clone()}]), 1,
    )
    assert (None if count is None else int(count)) == expected, (
        f"shifts={shifts}: expected {expected}, got {count}"
    )


def test_unequal_microbatch_counts_stay_grad_accum_invariant():
    """Equal token counts cannot tell sum/N from a mean of batch means; counts of 3 and 17 can."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    class ExplicitForCausalLM(type(_tiny_model())):
        def forward(self, input_ids):
            return self.lm_head(self.embed(input_ids))

    def compute_loss(logits, labels, num_items_in_batch = None):
        total = F.cross_entropy(
            logits[..., :-1, :].reshape(-1, logits.size(-1)),
            labels[..., 1:].reshape(-1),
            ignore_index = -100,
            reduction = "sum",
        )
        count = (labels[..., 1:] != -100).sum() if num_items_in_batch is None else num_items_in_batch
        return total / count

    model = ExplicitForCausalLM()
    batches = _microbatches(2, 10)
    # 2 rows x 10 shifted targets each; masking leaves 3 live in the first batch and 17 in the second, 3 + 17 = 20 total, deliberately lopsided.
    batches[0]["labels"][0, 1:] = -100
    batches[0]["labels"][1, 4:] = -100
    batches[1]["labels"][0, 1:4] = -100

    full_input = torch.cat([batch["input_ids"] for batch in batches])
    full_labels = torch.cat([batch["labels"] for batch in batches])
    compute_loss(model(full_input), full_labels).backward()
    reference_grad = model.lm_head.weight.grad.clone()
    model.zero_grad(set_to_none = True)

    mod = _loss_utils()
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    _, count = mod._unsloth_get_batch_samples(
        _fake_trainer(model, False, compute_loss), iter(batches), len(batches),
    )
    counts = [int((b["labels"][..., 1:] != -100).sum()) for b in batches]
    assert counts[0] != counts[1], "the microbatches must be lopsided or this proves nothing"
    assert int(count) == sum(counts)

    for batch in batches:
        compute_loss(model(batch["input_ids"]), batch["labels"], count).backward()
    torch.testing.assert_close(model.lm_head.weight.grad, reference_grad)


# Subtracting N-1 boundaries double counts ones TRL >= 0.23.1 masks to -100: must be idempotent, not
# version-detected; packed_seq_lengths is attached even unpacked (LoRA, batch > 1).


def _padding_free_batch(lengths, premask_starts = False, completion_only = 0):
    """Padding-free row of documents; premask_starts mimics TRL >= 0.23.1 (-100 at position_ids == 0); completion_only
    masks the first N tokens of each document on every TRL version."""
    torch = pytest.importorskip("torch")
    total = int(sum(int(x) for x in lengths))
    g = torch.Generator().manual_seed(11)
    ids = torch.randint(1, 11, (1, total), generator = g)
    labels = ids.clone()
    offset = 0
    for length in lengths:
        length = int(length)
        if length <= 0: continue
        if premask_starts:
            labels[0, offset] = -100
        for i in range(min(completion_only, length)):
            labels[0, offset + i] = -100
        offset += length
    # Padding-free batches carry no attention_mask; unsloth's collator pops it.
    return {
        "input_ids": ids,
        "labels": labels,
        "packed_seq_lengths": torch.tensor([int(x) for x in lengths], dtype = torch.int32),
    }


def _true_target_count(labels, lengths):
    """Independent oracle: a shifted slot is a target unless labeled -100 or starting a document."""
    rows = labels.tolist()
    if not isinstance(rows[0], list): rows = [rows]
    width = len(rows[0])
    starts = set()
    offset = 0
    for length in lengths:
        length = int(length)
        if length <= 0: continue
        starts.add(offset)
        offset += length
    count = 0
    for r, row in enumerate(rows):
        for col in range(1, width):
            if (r * width + col) in starts: continue
            if row[col] == -100: continue
            count += 1
    return count


def _counted(batch, model = None):
    """A stale ALLOWED_NUM_ITEMS_IN_BATCH entry (keyed by class name) skips counting, so tests clear it."""
    mod = _loss_utils()
    fn = getattr(mod, "_unsloth_get_batch_samples", None)
    if fn is None: pytest.skip("_unsloth_get_batch_samples not present")
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    _, count = fn(_fake_trainer(model if model is not None else _tiny_model(), True), iter([batch]), 1)
    return None if count is None else int(count)


def _normalizer():
    mod = _loss_utils()
    fn = getattr(mod, "_normalize_packed_seq_lengths", None)
    if fn is None: pytest.fail("_normalize_packed_seq_lengths is gone; the counting path relies on it")
    return fn


@pytest.mark.parametrize("metadata", [None, "attention_mask", "packed_seq_lengths"])
@pytest.mark.parametrize("width", [1, 6])
def test_explicit_shift_labels_are_the_authoritative_count(metadata, width):
    torch = pytest.importorskip("torch")
    labels = torch.tensor([[0, 1, 2, 3, 4, 5]])[:, :width]
    targets = torch.tensor([[1, 2, -100, 4, 5, -100]])[:, :width]
    batch = {"input_ids": labels.clone(), "labels": labels, "shift_labels": targets}
    if metadata == "attention_mask":
        batch[metadata] = torch.zeros_like(labels)
    elif metadata == "packed_seq_lengths":
        batch[metadata] = [3, 3]
    before = targets.clone()
    assert _counted(batch) == (1 if width == 1 else 4)
    torch.testing.assert_close(targets, before)


@pytest.mark.parametrize("microbatches", [1, 2])
def test_explicit_target_count_preserves_fused_loss_and_gradients(microbatches):
    torch = pytest.importorskip("torch")
    from unsloth_zoo.fused_losses.forward_adapter import unsloth_fused_lm_head_loss

    mod = _loss_utils()
    trainer = _fake_trainer(_tiny_model(), True)
    batches = [
        {"labels": torch.tensor([[0, 1, 2, 3, 4, 5]]),
         "shift_labels": torch.tensor([[1, 2, -100, 4, 5, -100]])}
        for _ in range(microbatches)
    ]
    if microbatches > 1: batches[1]["shift_labels"][0, 0] = -100
    mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
    _, count = mod._unsloth_get_batch_samples(trainer, iter(batches), microbatches)
    assert int(count) == (4 if microbatches == 1 else 7)
    head = torch.nn.Linear(4, 8)
    hidden = torch.randn(microbatches, 6, 4, requires_grad = True)
    targets = torch.cat([batch["shift_labels"] for batch in batches])
    reference = torch.nn.functional.cross_entropy(
        head(hidden).reshape(-1, 8), targets.reshape(-1),
    )
    actual = sum(
        unsloth_fused_lm_head_loss(
            hidden[i:i + 1], head, batch["labels"],
            shift_labels = batch["shift_labels"], num_items_in_batch = count,
            torch_compile = False, n_chunks = 2,
        )
        for i, batch in enumerate(batches)
    )
    params = (hidden, head.weight, head.bias)
    torch.testing.assert_close(actual, reference)
    for got, expected in zip(torch.autograd.grad(actual, params), torch.autograd.grad(reference, params)):
        torch.testing.assert_close(got, expected)


def test_normalize_accepts_every_shape_a_collator_can_emit():
    torch = pytest.importorskip("torch")
    normalize = _normalizer()
    expected = [4, 3, 3]
    candidates = [
        torch.tensor(expected, dtype = torch.int32),
        torch.tensor(expected, dtype = torch.int64),
        list(expected),
        tuple(expected),
    ]
    numpy = pytest.importorskip("numpy")
    candidates.append(numpy.array(expected, dtype = "int32"))
    for candidate in candidates:
        out = normalize(candidate)
        assert out is not None, f"{type(candidate).__name__} was rejected"
        assert out.dtype == torch.int64 and out.device.type == "cpu"
        assert out.tolist() == expected


def test_normalize_treats_unusable_metadata_as_absent():
    """Must degrade, never raise: the caller turns any error into RuntimeError, killing the run."""
    normalize = _normalizer()
    for junk in (None, "not lengths", object(), [[1, 2], [3]], {"a": 1}):
        assert normalize(junk) is None, f"{junk!r} should have been treated as absent"


def test_normalize_drops_nonpositive_and_short_circuits_one_document():
    torch = pytest.importorskip("torch")
    normalize = _normalizer()
    assert normalize(torch.tensor([4, 0, 3, 0, 3])).tolist() == [4, 3, 3]
    # One document has no internal boundary, so there is nothing to drop.
    assert normalize(torch.tensor([7])) is None
    assert normalize(torch.tensor([7, 0, 0])) is None
    assert normalize(torch.tensor([], dtype = torch.int64)) is None
    assert normalize(torch.tensor(7)) is None


def test_count_is_identical_whether_or_not_the_collator_premasked():
    """Count is the same whether TRL >= 0.23.1 or completion-only masking pre-masked the document starts."""
    lengths = [4, 3, 3]
    plain = _counted(_padding_free_batch(lengths))
    masked = _counted(_padding_free_batch(lengths, premask_starts = True))
    assert plain == masked == 7, (
        f"pre-masked batch counted {masked} against {plain} unmasked; the boundary "
        "slots are being removed twice on whichever collator already masked them"
    )


def test_count_equals_total_tokens_minus_document_count():
    for lengths in ([4, 3, 3], [8] * 4, [256, 256], [5, 1, 9, 2]):
        total = sum(lengths)
        for premask in (False, True):
            batch = _padding_free_batch(lengths, premask_starts = premask)
            counted = _counted(batch)
            assert counted == _true_target_count(batch["labels"], lengths)
            assert counted == total - len(lengths), (
                f"lengths={lengths} premask={premask}: counted {counted}, "
                f"expected {total - len(lengths)}"
            )


def test_completion_only_masking_is_not_double_subtracted():
    """completion_only_loss masks document starts on every TRL version, so a version gate would break SFT."""
    lengths = [5, 5, 5, 5]
    batch = _padding_free_batch(lengths, completion_only = 3)
    counted = _counted(batch)
    assert counted == _true_target_count(batch["labels"], lengths)
    # 4 documents x 5 tokens with the first 3 of each masked, so the boundary targets already sit inside masked prefixes.
    assert counted == 8, f"counted {counted}, expected 8"


def test_single_document_batch_is_untouched():
    """N = 1 has no internal boundary. Provable no-op, not an approximate one."""
    lengths = [12]
    batch = _padding_free_batch(lengths)
    counted = _counted(batch)
    assert counted == _true_target_count(batch["labels"], lengths) == 11


def test_zero_length_entries_are_ignored():
    torch = pytest.importorskip("torch")
    lengths = [4, 0, 3, 0, 3]
    batch = _padding_free_batch(lengths)
    assert batch["input_ids"].shape[-1] == 10
    counted = _counted(batch)
    assert counted == _true_target_count(batch["labels"], lengths) == 7


def test_lengths_overrunning_the_batch_do_not_kill_live_targets():
    """Boundaries past the batch end must be dropped, not wrapped onto a real row; metadata can overrun."""
    torch = pytest.importorskip("torch")
    # Flat 15 is past the batch; only n_rows filters it, else IndexError becomes RuntimeError.
    for overrun in ([4, 3, 3, 5, 50], [4, 3, 3, 50, 50], [4, 3, 3, 1]):
        batch = _padding_free_batch([4, 3, 3])
        batch["packed_seq_lengths"] = torch.tensor(overrun, dtype = torch.int32)
        counted = _counted(batch)
        assert counted == 7, f"lengths={overrun}: counted {counted}, expected 7"


def test_metadata_shorter_than_the_batch_never_targets_the_trailing_boundary():
    """Uses cumsum[:-1] not full cumsum: the trailing boundary of truncated metadata is a live target."""
    torch = pytest.importorskip("torch")
    batch = _padding_free_batch([4, 3, 3])
    batch["packed_seq_lengths"] = torch.tensor([4, 3], dtype = torch.int32)
    counted = _counted(batch)
    assert counted == 8, f"counted {counted}, expected 8 (10 tokens, 1 row start, 1 boundary)"


def test_a_document_starting_at_a_row_boundary_is_not_dropped_twice():
    """A row-start document is already dropped by labels[..., 1:] slice; don't zero it again."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(1, 11, (2, 6), generator = g)
    lengths = [6, 6]
    batch = {
        "input_ids": ids,
        "labels": ids.clone(),
        "packed_seq_lengths": torch.tensor(lengths, dtype = torch.int32),
    }
    counted = _counted(batch)
    assert counted == _true_target_count(batch["labels"], lengths) == 10, (
        f"counted {counted}, expected 10: both rows keep all 5 shifted targets"
    )


def test_multi_row_boundaries_map_row_major():
    """Documents tile the batch row-major, so flat boundary s lands at row s // width, column s % width."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(1, 11, (3, 4), generator = g)
    lengths = [3, 5, 4]
    batch = {
        "input_ids": ids,
        "labels": ids.clone(),
        "packed_seq_lengths": torch.tensor(lengths, dtype = torch.int32),
    }
    counted = _counted(batch)
    # 12 tokens with 3 row starts dropped by the slice; boundaries at flat 3 and 8, but 8 is a row start already gone, so only flat 3 is live.
    assert counted == _true_target_count(batch["labels"], lengths) == 8, (
        f"counted {counted}, expected 8"
    )


def test_applying_the_boundary_removal_twice_is_idempotent():
    """Removing boundary slots twice is idempotent, so no TRL version check is needed."""
    torch = pytest.importorskip("torch")
    lengths = [4, 3, 3]
    # Boundary slots are pre-masked before the counting path touches them; removing them a second time is exactly the bug.
    batch = _padding_free_batch(lengths, premask_starts = True)
    first = _counted(batch)
    second = _counted(batch)
    assert first == second == 7, f"first {first}, second {second}"
    assert int((batch["labels"] != -100).sum()) == 7, (
        "the counting path mutated the caller's labels"
    )


def test_batch_without_packed_seq_lengths_is_unchanged():
    """The no-metadata path must be bit identical to before the fix."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(9)
    ids = torch.randint(1, 11, (4, 7), generator = g)
    labels = ids.clone()
    labels[0, 3] = -100
    counted = _counted({"input_ids": ids, "labels": labels})
    assert counted == int((labels[..., 1:] != -100).sum()) == 23


def test_a_plain_list_of_lengths_does_not_kill_the_run():
    """seq_lengths > 0 raises on a plain list, and the enclosing except turns that into a dead run."""
    lengths = [4, 3, 3]
    batch = _padding_free_batch(lengths)
    batch["packed_seq_lengths"] = list(lengths)
    assert _counted(batch) == 7


def test_int32_metadata_counts_like_int64():
    torch = pytest.importorskip("torch")
    lengths = [4, 3, 3]
    counted = []
    for dtype in (torch.int32, torch.int64):
        batch = _padding_free_batch(lengths)
        batch["packed_seq_lengths"] = torch.tensor(lengths, dtype = dtype)
        counted.append(_counted(batch))
    assert counted == [7, 7], f"int32 and int64 metadata disagreed: {counted}"


def test_unusable_metadata_degrades_instead_of_raising():
    batch = _padding_free_batch([4, 3, 3])
    batch["packed_seq_lengths"] = "garbage"
    # Falls back to the plain shifted count rather than raising RuntimeError.
    assert _counted(batch) == 9


def test_normalize_does_not_raise_when_the_length_filter_cannot_run():
    """Boolean length filter lowers to aten.nonzero, which FakeTensorMode rejects; the whole body must sit inside the try, or an escape there kills the run."""
    torch = pytest.importorskip("torch")
    fake = pytest.importorskip("torch._subclasses.fake_tensor")
    normalize = _normalizer()
    with fake.FakeTensorMode():
        # Positive lengths are valid input, so a raise under FakeTensorMode would come from the length filter, not from rejecting the input.
        assert normalize(torch.tensor([4, 3, 3])) is None


def test_the_counting_path_does_not_raise_on_a_traced_tensor():
    """Same escape via the public counting entry point; its except turns it into RuntimeError."""
    torch = pytest.importorskip("torch")
    fake = pytest.importorskip("torch._subclasses.fake_tensor")
    mod = _loss_utils()
    fn = getattr(mod, "_unsloth_get_batch_samples", None)
    if fn is None: pytest.skip("_unsloth_get_batch_samples not present")
    with fake.FakeTensorMode():
        ids = torch.randint(1, 11, (1, 10))
        batch = {
            "input_ids": ids,
            "labels": ids.clone(),
            "packed_seq_lengths": torch.tensor([4, 3, 3], dtype = torch.int32),
        }
        mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
        # Called directly: int(count).item() fails on fakes; only 'run not ended' is checked.
        fn(_fake_trainer(_tiny_model(), True), iter([batch]), 1)


def test_the_count_can_never_go_negative():
    """Subtracting N-1 can go <= 0: clamp at zero, never decline (all cases have targets)."""
    torch = pytest.importorskip("torch")
    # (lengths, completion_only, premask, true target count)
    cases = [
        ([4, 3, 3],       3, False, 1),
        ([1, 1, 2],       1, True,  1),
        ([5, 3],          4, False, 1),
        ([2, 5, 2],       4, False, 1),
        ([1, 5, 6, 3, 3], 4, True,  3),
        ([5, 3, 4, 2],    3, False, 3),
    ]
    for lengths, completion_only, premask, expected in cases:
        batch = _padding_free_batch(
            lengths, premask_starts = premask, completion_only = completion_only,
        )
        counted = _counted(batch)
        # Check the counted > 0 bound first: after the equality below it would be dead, since every expected value here is >= 1.
        assert counted is not None and counted > 0, (
            f"lengths={lengths} completion_only={completion_only}: num_items_in_batch "
            f"came back {counted}. A non-positive count makes the loss divide by zero "
            "or flip sign, which is what subtracting an unbounded N-1 allowed"
        )
        assert counted == _true_target_count(batch["labels"], lengths)
        assert counted == expected, (
            f"lengths={lengths} completion_only={completion_only}: "
            f"counted {counted}, expected {expected}"
        )


def test_the_real_installed_trl_collator_is_counted_correctly():
    """Checks the installed TRL collator end to end, so synthesised regimes cannot drift from real output."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    # Moved between trl.trainer.utils and trl.trainer.sft_trainer across releases.
    cls = None
    for module in ("trl.trainer.sft_trainer", "trl.trainer.utils"):
        try: candidate = __import__(module, fromlist = ["DataCollatorForLanguageModeling"])
        except Exception: continue
        cls = getattr(candidate, "DataCollatorForLanguageModeling", None)
        if cls is not None: break
    if cls is None: pytest.skip("this TRL has no DataCollatorForLanguageModeling")
    # return_position_ids only exists on some releases; padding_free implies it elsewhere.
    collator = None
    for kwargs in ({"return_position_ids": True}, {}):
        try:
            collator = cls(pad_token_id = 0, padding_free = True, **kwargs)
            break
        except TypeError:
            continue
    if collator is None: pytest.skip("this TRL's collator does not take padding_free")

    lengths = [4, 3, 3]
    examples = [{"input_ids": list(range(1, n + 1))} for n in lengths]
    batch = collator(examples)
    if "position_ids" not in batch: pytest.skip("collator returned no position_ids")
    if batch["labels"].shape[-1] != sum(lengths): pytest.skip("collator did not flatten the batch")
    batch = dict(batch)
    batch.pop("attention_mask", None)
    batch["packed_seq_lengths"] = torch.tensor(lengths, dtype = torch.int32)

    counted = _counted(batch)
    assert counted == _true_target_count(batch["labels"], lengths), (
        f"counted {counted} against an independently computed "
        f"{_true_target_count(batch['labels'], lengths)} on the real collator"
    )
    assert counted == 7, (
        f"counted {counted}, expected 10 tokens minus 3 document starts"
    )


def test_the_counting_path_never_branches_on_the_trl_version():
    """Do not branch on TRL version: inspect.getsource raises on frozen, zipped or -OO installs."""
    import ast

    mod = _loss_utils()
    src = inspect.getsource(mod)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.split(".")[0] == "trl", "loss_utils must not import trl"
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").split(".")[0] == "trl", "loss_utils must not import trl"

    counting = inspect.getsource(mod._unsloth_get_batch_samples)
    counting += inspect.getsource(mod._normalize_packed_seq_lengths)
    # Strip comments: the rationale above is allowed to name versions, the code is not.
    code = "\n".join(line.split("#", 1)[0] for line in counting.splitlines())
    for banned in ("__version__", "Version(", "getsource", "trl"):
        assert banned not in code, (
            f"the packed-boundary count branches on {banned!r}; it must be "
            "idempotent instead, because completion-only masking regresses the "
            "same slots on every TRL version"
        )


def _stock_counts_shifted_labels(stock):
    """Reads transformers source (not version) for labels[..., 1:] counting; forks and backports work."""
    import inspect
    try:
        return "_loss_shifts_labels" in inspect.getsource(stock)
    except (OSError, TypeError):
        return False

def test_guard_returns_a_count_exactly_when_stock_transformers_would():
    """Mirrors stock Trainer: no count while the flag is False, or training_step divides by GA twice."""
    from transformers import Trainer

    mod = _loss_utils()
    fn = getattr(mod, "_unsloth_get_batch_samples", None)
    if fn is None: pytest.skip("_unsloth_get_batch_samples not present")
    stock = getattr(Trainer, "_get_num_items_in_batch", None)
    if stock is None: pytest.skip("no _get_num_items_in_batch on this transformers")
    torch = pytest.importorskip("torch")

    model = _tiny_model()
    microbatches = _microbatches(2, 5)
    device = torch.device("cpu")
    for accepts in (True, False):
        for loss_func in (None, lambda *a, **k: None):
            trainer = _fake_trainer(model, accepts, loss_func)
            mod.ALLOWED_NUM_ITEMS_IN_BATCH.clear()
            _, ours = fn(trainer, iter(microbatches), 2, device)
            theirs = stock(trainer, microbatches, device)
            assert (ours is None) == (theirs is None), (
                f"accepts={accepts} compute_loss_func={loss_func is not None}: "
                f"we returned {ours!r} where stock returned {theirs!r}"
            )
            # Counts match where stock shifts labels; pre-5.x they legitimately differ by one.
            if _stock_counts_shifted_labels(stock) and ours is not None:
                assert int(ours) == int(theirs), (
                    f"accepts={accepts} compute_loss_func={loss_func is not None}: "
                    f"counted {int(ours)} where stock counted {int(theirs)}"
                )
