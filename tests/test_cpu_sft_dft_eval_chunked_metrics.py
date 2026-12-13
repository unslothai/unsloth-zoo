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

"""TRL < 1.15 SFTTrainer computes entropy and accuracy from dense [B, L, V] logits. On CPU, DFT training with a frozen
head and loss-only evaluation score the head in row chunks instead: same loss, gradients and metrics, no logits."""

import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny_qwen3 import tiny_snapshot  # noqa: E402

# Under pytest the conftest's CUDA-shaped spoof imports unsloth's GPU backend, which swaps in its own SFTTrainer; the
# checks run in a fresh driverless CPU process, as a CPU user's training does.
_SCRIPT = r'''

import sys
import pytest
import torch

# The local snapshot the parent resolved (tiny_snapshot): a repo id would go back to the hub, which fails offline.
TINY = sys.argv[1]


class _Skip(Exception):
    pass


def _legacy_trl():
    import inspect
    from trl.trainer import sft_trainer
    if "entropy_from_logits" not in inspect.unwrap(sft_trainer.SFTTrainer.compute_loss).__code__.co_names:
        print("SKIP fused head"); sys.exit(0)


def _trainer(tmp_path, loss_type, lora = True):
    from datasets import Dataset
    from unsloth_zoo.cpu import loader
    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
    install_cpu_training_defaults()
    _legacy_trl()
    import trl
    from trl import SFTConfig
    field = SFTConfig.__dataclass_fields__.get("loss_type")
    if loss_type == "dft" and "dft" not in str(getattr(field, "metadata", "")):
        raise _Skip("this TRL has no DFT loss")
    # The parent checked the snapshot (tiny_snapshot): a loader error here is a failure, not a skip.
    model, tokenizer = loader.FastCPUModel.from_pretrained(TINY, dtype = torch.float32, full_finetuning = not lora,
                                                           load_in_4bit = False)
    if lora:
        model = loader.FastCPUModel.get_peft_model(model, r = 8, target_modules = ["q_proj", "v_proj"])
    g = torch.Generator().manual_seed(0)
    # Ragged rows: padding and a masked prompt, so entropy (attended) and accuracy (targets) masks differ.
    rows = [{"input_ids": torch.randint(10, 5000, (n,), generator = g).tolist()} for n in (200, 160, 180, 120)]
    args = SFTConfig(output_dir = str(tmp_path), per_device_train_batch_size = 2, per_device_eval_batch_size = 2,
                     max_length = 256, report_to = "none", bf16 = False, use_cpu = True,
                     **({"loss_type": loss_type} if field is not None else {}), learning_rate = 1e-3, max_steps = 1, save_strategy = "no", dataset_num_proc = 1)
    trainer = trl.SFTTrainer(model = model, args = args, train_dataset = Dataset.from_list(rows),
                             eval_dataset = Dataset.from_list(rows), processing_class = tokenizer)
    return trainer, model


def _batch(trainer):
    inputs = next(iter(trainer.get_train_dataloader()))
    inputs["labels"][0, :40] = -100
    return inputs


def _run(trainer, model, inputs, chunked, monkeypatch, grad = True):
    from unsloth_zoo.cpu import trainer as cpu_trainer
    calls = []
    real = getattr(cpu_trainer._cpu_sft_token_metrics, "real", cpu_trainer._cpu_sft_token_metrics)

    def counted(*args, **kwargs):
        loss = real(*args, **kwargs) if chunked else None
        calls.append(loss is not None)
        return loss

    counted.real = real
    monkeypatch.setattr(cpu_trainer, "_cpu_sft_token_metrics", counted)
    for key in trainer._metrics:
        trainer._metrics[key].clear()
    model.zero_grad(set_to_none = True)
    if grad:
        model.train()
        loss = trainer.compute_loss(model, dict(inputs), num_items_in_batch = (inputs["labels"][:, 1:] != -100).sum())
        loss.backward()
    else:
        model.eval()
        with torch.no_grad():
            loss = trainer.compute_loss(model, dict(inputs))
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    mode = "train" if grad else "eval"
    metrics = {k: v[-1] for k, v in trainer._metrics[mode].items() if v and k in ("entropy", "mean_token_accuracy")}
    return loss.detach(), grads, metrics, calls


def test_chunked_sft_scoring_matches_dense(tmp_path, monkeypatch, loss_type, grad):
    trainer, model = _trainer(tmp_path, loss_type)
    inputs = _batch(trainer)
    dense = _run(trainer, model, inputs, False, monkeypatch, grad)
    chunked = _run(trainer, model, inputs, True, monkeypatch, grad)
    assert chunked[3] == [True], chunked[3]
    torch.testing.assert_close(chunked[0], dense[0], rtol = 2e-5, atol = 1e-6)
    assert chunked[1].keys() == dense[1].keys() and (len(dense[1]) > 0) == grad
    for name in dense[1]:
        torch.testing.assert_close(chunked[1][name], dense[1][name], rtol = 1e-4, atol = 1e-6)
    assert chunked[2].keys() == dense[2].keys() == {"entropy", "mean_token_accuracy"}
    for key in dense[2]:
        assert chunked[2][key] == pytest.approx(dense[2][key], rel = 1e-5, abs = 1e-6), key


def test_nll_training_keeps_its_path(tmp_path, monkeypatch):
    """Gradient-enabled NLL steps keep the chunked cross entropy route (no scorer call)."""
    trainer, model = _trainer(tmp_path, "nll")
    _, _, _, calls = _run(trainer, model, _batch(trainer), True, monkeypatch, True)
    assert calls == []


def test_evaluate_scores_without_logits_and_prediction_keeps_them(tmp_path, monkeypatch):
    from unsloth_zoo.cpu import trainer as cpu_trainer
    trainer, model = _trainer(tmp_path, "nll")
    calls = []
    real = cpu_trainer._cpu_sft_token_metrics
    monkeypatch.setattr(cpu_trainer, "_cpu_sft_token_metrics", lambda *a, **k: calls.append(1) or real(*a, **k))
    chunked = trainer.evaluate()
    assert len(calls) == 2, calls
    monkeypatch.setattr(cpu_trainer, "_cpu_sft_token_metrics", lambda *a, **k: None)
    dense = trainer.evaluate()
    keys = ("eval_loss", "eval_entropy", "eval_mean_token_accuracy")
    # TRL 0.29 returns only eval_loss from evaluate() (its SFT metrics go to log() alone).
    assert "eval_loss" in dense and [k for k in keys if k in chunked] == [k for k in keys if k in dense]
    for key in (k for k in keys if k in dense):
        assert chunked[key] == pytest.approx(dense[key], rel = 1e-5, abs = 1e-6), key
    calls.clear()
    monkeypatch.setattr(cpu_trainer, "_cpu_sft_token_metrics", lambda *a, **k: calls.append(1) or real(*a, **k))
    output = trainer.predict(trainer.eval_dataset)
    assert calls == [] and output.predictions.shape[-1] == model.get_output_embeddings().weight.shape[0]


def test_trainable_head_dft_keeps_the_dense_forward(tmp_path, monkeypatch):
    trainer, model = _trainer(tmp_path, "dft", lora = False)
    assert model.get_output_embeddings().weight.requires_grad
    _, _, _, calls = _run(trainer, model, _batch(trainer), True, monkeypatch, True)
    assert calls == [False]


def test_unsafe_inputs_keep_the_dense_path(tmp_path, monkeypatch):
    """Multi-process runs, a custom model loss, global hooks, all-masked batches and num_logits_to_keep stand down."""
    from unsloth_zoo.cpu.trainer import _cpu_sft_token_metrics, _chunked_head_target
    trainer, model = _trainer(tmp_path, "nll")
    inputs = _batch(trainer)
    model.eval()
    target = _chunked_head_target(trainer, model)
    score = lambda batch: _cpu_sft_token_metrics(trainer, model, batch, None)  # noqa: E731
    with torch.no_grad():
        assert score(dict(inputs)) is not None
        with monkeypatch.context() as mp:
            mp.setattr(type(trainer.accelerator), "num_processes", property(lambda self: 2))
            assert score(dict(inputs)) is None
        handle = torch.nn.modules.module.register_module_forward_hook(lambda m, i, o: None)
        try:
            assert score(dict(inputs)) is None
        finally:
            handle.remove()
        masked = dict(inputs, labels = torch.full_like(inputs["labels"], -100))
        assert score(masked) is None
        assert score(dict(inputs, num_logits_to_keep = 0)) is None
        assert score(dict(inputs)) is not None
        # Last: the loss_function setter leaves _loss_function behind, which keeps the stock forward from then on.
        target.loss_function = lambda *a, **k: torch.tensor(42.0)
        assert score(dict(inputs)) is None


def test_subclass_reading_logits_keeps_them(tmp_path, monkeypatch):
    trainer, model = _trainer(tmp_path, "nll")
    seen = []
    base = type(trainer)

    class Custom(base):
        def compute_loss(self, model, inputs, return_outputs = False, num_items_in_batch = None):
            loss, outputs = super().compute_loss(model, inputs, return_outputs = True, num_items_in_batch = num_items_in_batch)
            seen.append(outputs.logits.shape[-1])
            return (loss, outputs) if return_outputs else loss

    trainer.__class__ = Custom
    result = trainer.evaluate()
    assert "eval_loss" in result and seen and set(seen) == {model.get_output_embeddings().weight.shape[0]}


def test_compiled_forward_scores_without_breaks(tmp_path, monkeypatch):
    """fullgraph compile of the patched forward with the SFT scorer: no data-dependent branch, same values."""
    from unsloth_zoo.cpu.trainer import _chunked_head_target
    trainer, model = _trainer(tmp_path, "dft")
    inputs = _batch(trainer)
    target = _chunked_head_target(trainer, model)
    shifted = torch.nn.functional.pad(inputs["labels"], (0, 1), value = -100)[:, 1:]
    target._unsloth_cpu_sft_targets = shifted.clamp_min(0)
    model.eval()
    # transformers < 5's enable_input_require_grads hook calls output.requires_grad_(), which fullgraph refuses; it
    # is a no-op under no_grad and not part of the patched forward under test, so it is off for this check (each
    # copy: enable_input_require_grads may have run more than once, and disable removes only the last).
    hooks = model.get_input_embeddings()._forward_hooks
    held = {k: h for k, h in hooks.items() if getattr(h, "__name__", "") == "make_inputs_require_grads"}
    for k in held:
        del hooks[k]
    try:
        with torch.no_grad():
            eager = model(input_ids = inputs["input_ids"], attention_mask = inputs["attention_mask"], use_cache = False)
            torch._dynamo.reset()
            compiled = torch.compile(model, backend = "eager", fullgraph = True)
            got = compiled(input_ids = inputs["input_ids"], attention_mask = inputs["attention_mask"], use_cache = False)
    finally:
        target.__dict__.pop("_unsloth_cpu_sft_targets", None)
        torch._dynamo.reset()
        hooks.update(held)
    for key in ("log_probs", "entropy"):
        torch.testing.assert_close(got[key], eager[key], rtol = 1e-5, atol = 1e-5)
    assert torch.equal(got["correct"], eager["correct"])


if __name__ == "__main__":
    import tempfile
    from _pytest.monkeypatch import MonkeyPatch
    cases = {
        "dft-True": lambda tmp, mp: test_chunked_sft_scoring_matches_dense(tmp, mp, "dft", True),
        "dft-False": lambda tmp, mp: test_chunked_sft_scoring_matches_dense(tmp, mp, "dft", False),
        "nll-False": lambda tmp, mp: test_chunked_sft_scoring_matches_dense(tmp, mp, "nll", False),
        "nll_train": test_nll_training_keeps_its_path,
        "evaluate": test_evaluate_scores_without_logits_and_prediction_keeps_them,
        "trainable_head": test_trainable_head_dft_keeps_the_dense_forward,
        "unsafe_inputs": test_unsafe_inputs_keep_the_dense_path,
        "subclass": test_subclass_reading_logits_keeps_them,
        "compiled": test_compiled_forward_scores_without_breaks,
    }
    for case, check in cases.items():
        with MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as tmp:
            try:
                check(tmp, mp)
            except _Skip as reason:
                print("CASE_SKIP", case, reason, flush = True)
                continue
        print("CASE_OK", case, flush = True)
'''


def test_chunked_sft_scoring_matches_the_dense_trl_path(tmp_path):
    model_dir = tiny_snapshot()
    script = tmp_path / "check.py"
    script.write_text(_SCRIPT)
    tree = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # ~52-row chunks at the tiny model's 152K vocabulary: several chunks per batch, ragged last chunk.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "4", UNSLOTH_CPU_CE_CHUNK_ELEMENTS = "8000000",
               PYTHONPATH = os.pathsep.join(filter(None, [tree, os.environ.get("PYTHONPATH")])))
    env.pop("UNSLOTH_ALLOW_CPU", None)
    done = subprocess.run([sys.executable, str(script), model_dir], capture_output = True, text = True, timeout = 900,
                          env = env, cwd = str(tmp_path))
    if done.returncode != 0:
        # pytest.fail keeps the child's traceback readable; a tuple in the assert message is cut to one line.
        pytest.fail(f"child exited {done.returncode}\n--- stdout ---\n{done.stdout[-3000:]}\n--- stderr ---\n"
                    f"{done.stderr[-5000:]}", pytrace = False)
    if "SKIP" in done.stdout and "CASE_OK" not in done.stdout:
        # TRL >= 1.15 scores through the fused head (no dense path to replace), or the tiny model is not cached.
        pytest.skip(reason = "legacy TRL SFT path not under test: " + done.stdout.strip().splitlines()[-1])
    assert done.stdout.count("CASE_OK") + done.stdout.count("CASE_SKIP") == 9, done.stdout[-3000:]
    # TRL 0.21 - 0.23 have no DFT; loss-only evaluation is checked on every TRL < 1.15.
    for case in ("nll-False", "nll_train", "evaluate", "unsafe_inputs", "subclass"):
        assert f"CASE_OK {case}\n" in done.stdout, done.stdout[-3000:]


def test_scoring_rows_floor(monkeypatch):
    from unsloth_zoo.cpu.ops import sft_scoring_rows
    monkeypatch.delenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", raising = False)
    assert sft_scoring_rows(151936) == 512 and sft_scoring_rows(32000) == 524 and sft_scoring_rows(8192) == 2048
    monkeypatch.setenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", "8000000")
    assert sft_scoring_rows(151936) == 52
