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

"""CPU bfloat16 stochastic rounding AdamW keeps float32 moments, so the variance decays."""

import pytest
import torch

sr = pytest.importorskip("unsloth_zoo.cpu.stochastic_rounding")

if not hasattr(torch, "_fused_adamw_"):
    pytest.skip(reason = "torch without fused AdamW", allow_module_level = True)

N = 4096


def _native_or_skip(native_on, monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", "1" if native_on else "0")
    if native_on:
        from unsloth_zoo.cpu import stochastic_rounding_native as native
        if not native.native_sr_available():
            pytest.skip(reason = "native step not built here (no C++ compiler, or Windows)")


def _adamw(p, lr = 1e-3, install = True, **kwargs):
    opt = torch.optim.AdamW([p], lr = lr, weight_decay = 0.0, fused = True, **kwargs)
    if install:
        assert sr.enable_cpu_bf16_stochastic_rounding(opt, seed = 0) is True
    return opt


@pytest.mark.parametrize("native_on", [False, True])
def test_variance_decays_with_zero_gradients(native_on, monkeypatch):
    _native_or_skip(native_on, monkeypatch)
    p = torch.nn.Parameter(torch.ones(N, dtype = torch.bfloat16))
    opt = _adamw(p)
    p.grad = torch.ones_like(p)
    opt.step()
    v1 = opt.state[p]["exp_avg_sq"].double().clone()
    for _ in range(100):
        p.grad = torch.zeros_like(p)
        opt.step()
    ratio = (opt.state[p]["exp_avg_sq"].double() / v1).mean().item()
    assert abs(ratio - 0.999 ** 100) < 1e-4, ratio  # bfloat16 moments stay at 1.0
    assert opt.state[p]["exp_avg"].dtype == torch.float32 and opt.state[p]["exp_avg_sq"].dtype == torch.float32
    assert opt._unsloth_cpu_sr_weights == 1


def test_bfloat16_moments_opt_out(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_SR_BF16_MOMENTS", "1")
    p = torch.nn.Parameter(torch.ones(N, dtype = torch.bfloat16))
    opt = _adamw(p)
    p.grad = torch.ones_like(p)
    opt.step()
    assert opt.state[p]["exp_avg_sq"].dtype == torch.bfloat16


@pytest.mark.parametrize("amsgrad", [False, True])
def test_bfloat16_checkpoint_resumes_in_float32(amsgrad):
    w0 = torch.ones(N, dtype = torch.bfloat16)
    old = torch.nn.Parameter(w0.clone())
    plain = _adamw(old, install = False, amsgrad = amsgrad)
    old.grad = torch.full_like(old, 0.5)
    plain.step()
    saved = plain.state_dict()
    assert saved["state"][0]["exp_avg_sq"].dtype == torch.bfloat16

    p = torch.nn.Parameter(old.detach().clone())
    opt = _adamw(p, amsgrad = amsgrad)
    opt.load_state_dict(saved)
    expected = {key: opt.state[p][key].float() for key in sr._MOMENT_KEYS if key in opt.state[p]}
    p.grad = torch.zeros_like(p)
    opt.step()
    state = opt.state[p]
    for key in expected:
        assert state[key].dtype == torch.float32, key
    torch.testing.assert_close(state["exp_avg_sq"], expected["exp_avg_sq"] * 0.999, rtol = 1e-6, atol = 0)
    assert state["step"].item() == 2

    again = torch.nn.Parameter(p.detach().clone())
    resumed = _adamw(again, amsgrad = amsgrad)
    resumed.load_state_dict(opt.state_dict())
    again.grad = torch.zeros_like(again)
    resumed.step()
    assert resumed.state[again]["exp_avg_sq"].dtype == torch.float32


def test_kill_switch_after_float32_state_uses_torch_layout(monkeypatch):
    p = torch.nn.Parameter(torch.ones(N, dtype = torch.bfloat16))
    opt = _adamw(p)
    p.grad = torch.ones_like(p)
    opt.step()
    assert opt.state[p]["exp_avg"].dtype == torch.float32
    monkeypatch.setenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "0")
    p.grad = torch.ones_like(p)
    opt.step()  # torch's fused bfloat16 step: moments back to the weight's dtype instead of a dtype error
    assert opt.state[p]["exp_avg"].dtype == torch.bfloat16 and opt.state[p]["step"].item() == 2
    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING")
    opt.step()
    assert opt.state[p]["exp_avg"].dtype == torch.float32 and opt.state[p]["step"].item() == 3


def test_overflowing_step_skips_float32_moments():
    p = torch.nn.Parameter(torch.ones(N, dtype = torch.bfloat16))
    opt = _adamw(p)
    opt.grad_scale, opt.found_inf = torch.tensor(128.0), torch.tensor(0.0)
    p.grad = torch.full_like(p, 16.0)
    opt.step()
    before = p.detach().clone(), {key: value.clone() for key, value in opt.state[p].items()}
    opt.found_inf = torch.tensor(1.0)
    p.grad = torch.full_like(p, float("inf"))
    opt.step()
    assert torch.equal(p.detach(), before[0])
    for key, value in before[1].items():
        assert opt.state[p][key].dtype == value.dtype and torch.equal(opt.state[p][key], value), key
    assert bool(torch.isinf(p.grad).all())  # handed back


@pytest.mark.parametrize("native_on", [False, True])
@pytest.mark.parametrize("amsgrad", [False, True])
def test_resume_keeps_the_checkpoints_float32_moments(native_on, amsgrad, monkeypatch):
    _native_or_skip(native_on, monkeypatch)
    import copy

    torch.manual_seed(0)
    n = 4 * N
    grads = [torch.randn(n, dtype = torch.bfloat16) for _ in range(8)]
    p = torch.nn.Parameter(torch.randn(n, dtype = torch.bfloat16))
    opt = _adamw(p, amsgrad = amsgrad)
    for g in grads[:7]:
        p.grad = g.clone()
        opt.step()
    saved = copy.deepcopy(opt.state_dict())
    weight = p.detach().clone()
    for key in sr._MOMENT_KEYS:
        if key in saved["state"][0]:
            assert saved["state"][0][key].dtype == torch.float32, key

    again = torch.nn.Parameter(weight.clone())
    resumed = _adamw(again, amsgrad = amsgrad)
    resumed.load_state_dict(saved)
    for key, value in opt.state[p].items():
        assert resumed.state[again][key].dtype == value.dtype, key
        assert torch.equal(resumed.state[again][key], value), key  # bfloat16-rounded on the plain torch load

    p.grad, again.grad = grads[7].clone(), grads[7].clone()
    opt.step()
    resumed.step()
    assert torch.equal(again.detach(), p.detach())
    for key, value in opt.state[p].items():
        assert torch.equal(resumed.state[again][key], value), key


def test_resume_with_bfloat16_moments_opt_out_keeps_torch_cast(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_SR_BF16_MOMENTS", "1")
    p = torch.nn.Parameter(torch.ones(N, dtype = torch.bfloat16))
    opt = _adamw(p)
    p.grad = torch.ones_like(p)
    opt.step()
    again = torch.nn.Parameter(p.detach().clone())
    resumed = _adamw(again)
    resumed.load_state_dict(opt.state_dict())
    assert resumed.state[again]["exp_avg"].dtype == torch.bfloat16


@pytest.mark.parametrize("native_on", [False, True])
def test_group_added_mid_run_gets_the_noise_of_a_rebuilt_optimizer(native_on, monkeypatch):
    """q's noise after add_param_group([p, q]) must match an optimizer built with both groups (a resume)."""
    _native_or_skip(native_on, monkeypatch)
    g = torch.Generator().manual_seed(0)
    start = [torch.randn(N, generator = g).to(torch.bfloat16) for _ in range(3)]
    grad = torch.randn(N, generator = g).to(torch.bfloat16)

    def run(late):
        w, p, q = (torch.nn.Parameter(x.clone()) for x in start)
        groups = [{"params": [w]}] if late else [{"params": [w]}, {"params": [p, q]}]
        opt = torch.optim.AdamW(groups, lr = 1e-2, weight_decay = 0.0, fused = True)
        assert sr.enable_cpu_bf16_stochastic_rounding(opt, seed = 0) is True
        if late:
            opt.add_param_group({"params": [p, q]})
        q.grad = grad.clone()
        opt.step()
        p.grad = grad.clone()
        opt.step()
        return p.detach().clone(), q.detach().clone()

    late, built = run(True), run(False)
    assert not torch.equal(late[1], start[2])  # the step moved q
    assert torch.equal(late[0], built[0]) and torch.equal(late[1], built[1])


def _bfloat16_moment_casts(opt, saved, n):
    """Weight-sized float32 -> bfloat16 copies made while loading the checkpoint."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Count(TorchDispatchMode):
        casts = 0

        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            out = func(*args, **(kwargs or {}))
            if func is torch.ops.aten._to_copy.default and torch.is_tensor(out) \
                    and out.dtype == torch.bfloat16 and out.numel() == n and args[0].dtype == torch.float32:
                Count.casts += 1
            return out

    with Count():
        opt.load_state_dict(saved)
    return Count.casts


@pytest.mark.parametrize("amsgrad", [False, True])
@pytest.mark.parametrize("extra_hook", [False, True])
def test_resume_skips_throwaway_bfloat16_moment_casts(amsgrad, extra_hook):
    import copy

    torch.manual_seed(0)
    n = 4 * N
    p = torch.nn.Parameter(torch.randn(n, dtype = torch.bfloat16))
    fp32 = torch.nn.Parameter(torch.randn(16))
    opt = torch.optim.AdamW([{"params": [p]}, {"params": [fp32]}], lr = 1e-3, fused = True, amsgrad = amsgrad)
    assert sr.enable_cpu_bf16_stochastic_rounding(opt, seed = 0) is True
    for _ in range(3):
        p.grad, fp32.grad = torch.randn_like(p), torch.randn_like(fp32)
        opt.step()
    saved = copy.deepcopy(opt.state_dict())
    reference = copy.deepcopy(saved)

    again, fp32_again = torch.nn.Parameter(p.detach().clone()), torch.nn.Parameter(fp32.detach().clone())
    resumed = torch.optim.AdamW([{"params": [again]}, {"params": [fp32_again]}], lr = 1e-3, fused = True,
                                amsgrad = amsgrad)
    assert sr.enable_cpu_bf16_stochastic_rounding(resumed, seed = 0) is True
    seen = []
    if extra_hook:  # falls back to torch's load path
        resumed.register_load_state_dict_post_hook(lambda o: seen.append(o.state[again]["exp_avg"].numel()))
    casts = _bfloat16_moment_casts(resumed, saved, n)
    moments = 3 if amsgrad else 2
    assert casts == (moments if extra_hook else 0)
    assert seen == ([n] if extra_hook else [])

    for key in (0, 1):
        for name, value in reference["state"][key].items():
            assert torch.equal(saved["state"][key][name], value), (key, name)
    for name, value in opt.state[p].items():
        assert resumed.state[again][name].dtype == value.dtype, name
        assert torch.equal(resumed.state[again][name], value), name
    for name, value in opt.state[fp32].items():
        assert torch.equal(resumed.state[fp32_again][name], value), name
    grad, grad32 = torch.randn_like(p), torch.randn_like(fp32)
    p.grad, again.grad, fp32.grad, fp32_again.grad = grad, grad.clone(), grad32, grad32.clone()
    opt.step()
    resumed.step()
    assert torch.equal(again.detach(), p.detach()) and torch.equal(fp32_again.detach(), fp32.detach())
