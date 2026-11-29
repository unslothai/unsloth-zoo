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

"""The CPU trainer's max_grad_norm clip folded into the fused AdamW step's grad_scale (unsloth_zoo/cpu/clip_fold.py):
the same logged norm, the same update up to rounding, bit-identical below the threshold, and torch's own clip
wherever something could read the gradients between the clip and the step."""

import subprocess
import sys

import pytest
import torch
from torch.nn.utils import clip_grad as _clip_grad

pytest.importorskip("transformers")
if not hasattr(torch, "_fused_adamw_"):
    pytest.skip("torch without fused AdamW", allow_module_level = True)

if not hasattr(_clip_grad, "_get_total_norm"):
    pytest.skip("torch < 2.6: the fold is not installed", allow_module_level = True)


def _bf16_matmul_runs():
    code = "import torch; a = torch.ones(16, 16, dtype = torch.bfloat16); print(float((a @ a).sum()))"
    try:
        return subprocess.run([sys.executable, "-c", code], capture_output = True, timeout = 300).returncode == 0
    except Exception:
        return False


_BF16 = _bf16_matmul_runs()


def _train(tmp_path, monkeypatch, fold = True, max_grad_norm = 0.05, dtype = torch.bfloat16, steps = 6,
           accumulation = 1, optim = "adamw_torch_fused", callbacks = None):
    """Full finetuning of a tiny Llama through Trainer with the CPU defaults; returns (model, torch optimizer,
    logged grad norms)."""
    from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments
    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
    monkeypatch.setenv("UNSLOTH_CPU_SDPA_GQA", "0")
    monkeypatch.setenv("UNSLOTH_CPU_CLIP_FOLD", "1" if fold else "0")
    install_cpu_training_defaults()
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                         num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64)
    model = LlamaForCausalLM(config).to(dtype)
    ids = torch.randint(0, 128, (32, 32), generator = torch.Generator().manual_seed(0))
    data = [{"input_ids": row, "labels": row} for row in ids]
    args = TrainingArguments(output_dir = str(tmp_path), max_steps = steps, per_device_train_batch_size = 2,
                             gradient_accumulation_steps = accumulation, learning_rate = 1e-3,
                             lr_scheduler_type = "constant", logging_steps = 1, save_strategy = "no", report_to = [],
                             use_cpu = True, bf16 = False, optim = optim, seed = 0, dataloader_num_workers = 0,
                             max_grad_norm = max_grad_norm)
    trainer = Trainer(model = model, args = args, train_dataset = data, callbacks = callbacks)
    trainer.train()
    norms = [h["grad_norm"] for h in trainer.state.log_history if "grad_norm" in h]
    return model, getattr(trainer.optimizer, "optimizer", trainer.optimizer), norms


def _ulps(a, b):
    """Largest distance in bfloat16 steps (representable values apart) of two bfloat16 tensors."""
    def ordered(x):
        bits = x.detach().contiguous().view(torch.int16).to(torch.int32)
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)
    return int((ordered(a) - ordered(b)).abs().max())


def _weights(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


@pytest.mark.parametrize("accumulation", [1, 2])
@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_trainer_clip_is_folded_into_the_step(tmp_path, monkeypatch, accumulation, dtype):
    """Clipping active (norm far above max_grad_norm) on every step: each step takes the fold, and the run tracks
    torch's clip: first-step norm identical, later norms and weights within rounding drift."""
    if dtype == "bf16" and not _BF16:
        pytest.skip("bfloat16 matmul does not run on this CPU")
    torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
    fold_model, fold_opt, fold_norms = _train(tmp_path / "f", monkeypatch, True, dtype = torch_dtype,
                                              accumulation = accumulation)
    ref_model, ref_opt, ref_norms = _train(tmp_path / "r", monkeypatch, False, dtype = torch_dtype,
                                           accumulation = accumulation)
    assert getattr(fold_opt, "_unsloth_cpu_clip_fold_steps", 0) == 6
    assert getattr(ref_opt, "_unsloth_cpu_clip_fold_steps", 0) == 0
    assert len(fold_norms) == len(ref_norms) == 6 and min(ref_norms) > 0.05  # every step clipped
    assert fold_norms[0] == ref_norms[0]
    for a, b in zip(fold_norms, ref_norms):
        assert abs(a - b) <= 2e-2 * b
    fold_w, ref_w = _weights(fold_model), _weights(ref_model)
    for name in ref_w:
        diff = (fold_w[name].float() - ref_w[name].float()).abs().max().item()
        assert diff <= 1e-2, name  # lr 1e-3 x 6 steps: a rounding-level drift, not a different update
    # After the step the gradients are the clipped ones, as with torch's clip.
    for (n, p), q in zip(fold_model.named_parameters(), ref_model.parameters()):
        if p.grad is not None and q.grad is not None:
            assert torch.allclose(p.grad.float(), q.grad.float(), rtol = 5e-2, atol = 1e-3), n


def _optimizer_pair(sr, coef_value, seed = 0):
    from unsloth_zoo.cpu.clip_fold import enable_cpu_clip_fold_step
    from unsloth_zoo.cpu.stochastic_rounding import enable_cpu_bf16_stochastic_rounding
    g = torch.Generator().manual_seed(seed)
    shapes = [(300, 70), (70,), (5000,)]
    weights = [(torch.randn(s, generator = g) * 0.05).to(torch.bfloat16) for s in shapes]
    grads = [(torch.randn(s, generator = g) * 1e-2).to(torch.bfloat16) for s in shapes]
    out = []
    for _ in range(2):
        ps = [torch.nn.Parameter(w.clone()) for w in weights]
        opt = torch.optim.AdamW(ps, lr = 1e-3, weight_decay = 0.01, fused = True)
        if sr:
            assert enable_cpu_bf16_stochastic_rounding(opt)
        assert enable_cpu_clip_fold_step(opt)
        out.append((ps, opt))
    return out, grads, torch.tensor(coef_value, dtype = torch.bfloat16)


def _fold_pending(opt, ps, coef):
    from unsloth_zoo.cpu import clip_fold
    scale = torch.reciprocal(coef.double()).float().reshape(())
    opt.__dict__[clip_fold._PENDING] = (scale, coef, [(p, p.grad, p.grad._version) for p in ps])


@pytest.mark.parametrize("sr", [True, False])
def test_one_step_moments_and_weights_within_one_ulp(sr):
    """A folded step against torch's clip then step: moments, weights (a stochastic or nearest rounding at the
    threshold) and the gradient left behind (clipped) each within one bfloat16 step of torch's."""
    (explicit, folded), grads, coef = _optimizer_pair(sr, 0.37109375)
    for _ in range(1):
        for p, gr in zip(explicit[0], grads):
            p.grad = gr.clone()
        torch._foreach_mul_([p.grad for p in explicit[0]], coef)
        explicit[1].step()
        for p, gr in zip(folded[0], grads):
            p.grad = gr.clone()
        _fold_pending(folded[1], folded[0], coef)
        folded[1].step()
    assert folded[1]._unsloth_cpu_clip_fold_steps == 1
    for a, b in zip(explicit[0], folded[0]):
        assert _ulps(a, b) <= 1
        assert _ulps(a.grad, b.grad) <= 1
        # torch's clip rounds grad * coef to bfloat16 (half a step), which the square in exp_avg_sq doubles.
        assert _ulps(explicit[1].state[a]["exp_avg"], folded[1].state[b]["exp_avg"]) <= 1
        assert _ulps(explicit[1].state[a]["exp_avg_sq"], folded[1].state[b]["exp_avg_sq"]) <= 2
    assert getattr(folded[1], "grad_scale", None) is None


@pytest.mark.parametrize("sr", [True, False])
def test_unclipped_step_is_bit_identical(sr):
    """Norm below max_grad_norm: coefficient 1, grad / 1 is exact, the folded step is torch's bit for bit."""
    (explicit, folded), grads, coef = _optimizer_pair(sr, 1.0)
    for _ in range(2):
        for p, gr in zip(explicit[0], grads):
            p.grad = gr.clone()
        torch._foreach_mul_([p.grad for p in explicit[0]], coef)
        explicit[1].step()
        for p, gr in zip(folded[0], grads):
            p.grad = gr.clone()
        _fold_pending(folded[1], folded[0], coef)
        folded[1].step()
    for a, b in zip(explicit[0], folded[0]):
        assert torch.equal(a, b)
        assert torch.equal(explicit[1].state[a]["exp_avg"], folded[1].state[b]["exp_avg"])
        assert torch.equal(explicit[1].state[a]["exp_avg_sq"], folded[1].state[b]["exp_avg_sq"])


def test_gradients_written_after_the_clip_get_torch_clip():
    """A gradient replaced or written in place between the clip and the step: the step multiplies what is there
    by the coefficient (torch's clip) and does not fold."""
    (explicit, folded), grads, coef = _optimizer_pair(False, 0.5)
    for p, gr in zip(folded[0], grads):
        p.grad = gr.clone()
    _fold_pending(folded[1], folded[0], coef)
    folded[0][0].grad.add_(1.0)
    for p, gr in zip(explicit[0], grads):
        p.grad = gr.clone()
    explicit[0][0].grad.add_(1.0)
    torch._foreach_mul_([p.grad for p in explicit[0]], coef)
    explicit[1].step()
    folded[1].step()
    assert getattr(folded[1], "_unsloth_cpu_clip_fold_steps", 0) == 0
    for a, b in zip(explicit[0], folded[0]):
        assert torch.equal(a, b)


@pytest.mark.skipif(not _BF16, reason = "bfloat16 matmul does not run on this CPU")
def test_a_callback_before_the_step_sees_clipped_gradients(tmp_path, monkeypatch):
    """A callback overriding on_pre_optimizer_step may read .grad: torch's clip runs, so it sees the clipped
    gradients (total norm max_grad_norm)."""
    from transformers import TrainerCallback
    seen = []

    class Reader(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model = None, **kwargs):
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            seen.append(float(torch.linalg.vector_norm(torch.stack([g.float().norm() for g in grads]))))

    _, optimizer, norms = _train(tmp_path, monkeypatch, True, steps = 3, callbacks = [Reader()])
    assert getattr(optimizer, "_unsloth_cpu_clip_fold_steps", 0) == 0
    assert len(seen) == 3 and all(abs(s - 0.05) < 2e-3 for s in seen) and min(norms) > 0.05


class _Accelerator:
    def __init__(self, scaler = None):
        self.scaler, self.num_processes, self.distributed_type = scaler, 1, "NO"
        self.calls = 0

    def clip_grad_norm_(self, parameters, max_norm, norm_type = 2):
        self.calls += 1
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type)


class _Trainer:
    def __init__(self, optimizer, scaler = None):
        self.optimizer, self.accelerator = optimizer, _Accelerator(scaler)
        self.callback_handler = type("H", (), {"callbacks": []})()


def _stub(scaler = None, fused = True):
    from unsloth_zoo.cpu.clip_fold import enable_cpu_clip_fold_step, install_cpu_clip_fold
    p = torch.nn.Parameter(torch.ones(64, dtype = torch.bfloat16))
    opt = torch.optim.AdamW([p], lr = 1e-3, fused = fused, foreach = False if not fused else None)
    assert enable_cpu_clip_fold_step(opt)
    trainer = _Trainer(opt, scaler)
    assert install_cpu_clip_fold(trainer) and install_cpu_clip_fold(trainer)  # idempotent
    p.grad = torch.full((64,), 2.0, dtype = torch.bfloat16)
    return trainer, p


def _inner_training_loop(trainer, p, max_norm = 1.0):
    return trainer.accelerator.clip_grad_norm_(p if isinstance(p, list) else [p], max_norm)


def test_only_the_training_loop_folds_and_the_norm_is_torch_norm(monkeypatch):
    trainer, p = _stub()
    norm = trainer.accelerator.clip_grad_norm_([p], 1.0)  # a user's own call: torch's clip
    assert float(p.grad.float().norm()) == pytest.approx(1.0, rel = 1e-2)
    assert getattr(trainer.optimizer, "_unsloth_cpu_clip_fold_clips", 0) == 0
    p.grad = torch.full((64,), 2.0, dtype = torch.bfloat16)
    folded = _inner_training_loop(trainer, p)
    assert trainer.optimizer._unsloth_cpu_clip_fold_clips == 1 and torch.equal(folded, norm)  # no multiply yet
    assert torch.equal(p.grad, torch.full((64,), 2.0, dtype = torch.bfloat16))
    # A fold no step took is applied by the next clip, so those gradients are not left unclipped.
    _inner_training_loop(trainer, p)
    assert float(p.grad.float().norm()) == pytest.approx(1.0, rel = 1e-2)
    monkeypatch.setenv("UNSLOTH_CPU_CLIP_FOLD", "0")
    p.grad = torch.full((64,), 2.0, dtype = torch.bfloat16)
    _inner_training_loop(trainer, p)
    assert trainer.optimizer._unsloth_cpu_clip_fold_clips == 2
    assert float(p.grad.float().norm()) == pytest.approx(1.0, rel = 1e-2)


def _clip_grad_norm(trainer, p):
    return trainer.accelerator.clip_grad_norm_([p], 1.0)


def _run_epoch(trainer, p):
    return _clip_grad_norm(trainer, p)


def test_transformers_5_delegated_clip_folds_and_an_override_does_not():
    """transformers 5.x: _run_epoch -> Trainer._clip_grad_norm -> accelerator. A _clip_grad_norm called from
    anywhere else (a subclass override wrapping the base one) keeps torch's clip."""
    trainer, p = _stub()
    _run_epoch(trainer, p)
    assert trainer.optimizer._unsloth_cpu_clip_fold_clips == 1
    trainer.optimizer.step()
    assert trainer.optimizer._unsloth_cpu_clip_fold_steps == 1
    p.grad = torch.full((64,), 2.0, dtype = torch.bfloat16)
    _clip_grad_norm(trainer, p)
    assert trainer.optimizer._unsloth_cpu_clip_fold_clips == 1
    assert float(p.grad.float().norm()) == pytest.approx(1.0, rel = 1e-2)


def test_grad_scaler_keeps_torch_clip():
    trainer, p = _stub(scaler = torch.amp.GradScaler("cpu"))
    _inner_training_loop(trainer, p)
    assert getattr(trainer.optimizer, "_unsloth_cpu_clip_fold_clips", 0) == 0
    assert float(p.grad.float().norm()) == pytest.approx(1.0, rel = 1e-2)
    trainer.optimizer.step()
    assert getattr(trainer.optimizer, "_unsloth_cpu_clip_fold_steps", 0) == 0


def test_optimizer_pre_hook_keeps_torch_clip():
    trainer, p = _stub()
    handle = trainer.optimizer.register_step_pre_hook(lambda *a: None)
    try:
        _inner_training_loop(trainer, p)
    finally:
        handle.remove()
    assert getattr(trainer.optimizer, "_unsloth_cpu_clip_fold_clips", 0) == 0


def test_non_fused_optimizer_keeps_torch_clip():
    """foreach / single-tensor AdamW ignores grad_scale: torch's clip."""
    trainer, p = _stub(fused = False)
    _inner_training_loop(trainer, p)
    assert getattr(trainer.optimizer, "_unsloth_cpu_clip_fold_clips", 0) == 0
    assert float(p.grad.float().norm()) == pytest.approx(1.0, rel = 1e-2)


class _ReorderingAccelerator(_Accelerator):
    """Resolves the parameters itself (as zoo's fast_grad_params does with a cached list) before torch's clip."""

    def clip_grad_norm_(self, parameters, max_norm, norm_type = 2):
        self.calls += 1
        return torch.nn.utils.clip_grad_norm_(list(parameters)[::-1], max_norm, norm_type)


def test_norm_and_parameters_are_the_accelerators_own():
    """The fold takes over only torch's final multiply, so the logged norm is bit-identical to the explicit clip's
    even when the accelerator chain resolves the parameter list itself."""
    from unsloth_zoo.cpu.clip_fold import enable_cpu_clip_fold_step, install_cpu_clip_fold
    g = torch.Generator().manual_seed(0)
    ps = [torch.nn.Parameter(torch.randn(s, generator = g)) for s in ((4096, 64), (64,), (300, 7))]
    opt = torch.optim.AdamW(ps, lr = 1e-3, fused = True)
    assert enable_cpu_clip_fold_step(opt)
    trainer = _Trainer(opt)
    trainer.accelerator = _ReorderingAccelerator()
    assert install_cpu_clip_fold(trainer)
    grads = [torch.randn(p.shape, generator = g) for p in ps]
    for p, gr in zip(ps, grads):
        p.grad = gr.clone()
    reference = torch.nn.utils.clip_grad_norm_([p for p in ps][::-1], 1.0)
    for p, gr in zip(ps, grads):
        p.grad = gr.clone()
    folded = _inner_training_loop(trainer, list(ps))
    assert trainer.accelerator.calls == 1 and torch.equal(folded, reference)
    assert all(torch.equal(p.grad, gr) for p, gr in zip(ps, grads))  # the multiply moved into the step
    opt.step()
    assert opt._unsloth_cpu_clip_fold_steps == 1


def test_concurrent_clips_restore_torch_functions():
    """Two trainers clipping at once in two threads: torch's clip functions are torch's again afterwards."""
    import threading
    import torch.nn.utils as nn_utils
    real, public = _clip_grad._clip_grads_with_norm_, nn_utils.clip_grads_with_norm_
    stubs = [_stub() for _ in range(2)]

    def run(trainer, p):
        for _ in range(200):
            p.grad = torch.full((64,), 2.0, dtype = torch.bfloat16)
            _inner_training_loop(trainer, p)
            trainer.optimizer.step()

    threads = [threading.Thread(target = run, args = stub) for stub in stubs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert _clip_grad._clip_grads_with_norm_ is real and nn_utils.clip_grads_with_norm_ is public
    q = torch.nn.Parameter(torch.ones(2))
    q.grad = torch.ones(2)
    torch.nn.utils.clip_grad_norm_([q], 0.1)
    assert float(q.grad.norm()) == pytest.approx(0.1, rel = 1e-3)
