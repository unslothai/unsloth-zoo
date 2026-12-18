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

"""CPU bfloat16 AdamW with stochastic rounding: unbiased, deterministic, moments as torch's, and the trainer
installs it (round to nearest never moves a norm weight at lr 2e-5; this does)."""

import math
import os

import pytest
import torch

sr = pytest.importorskip("unsloth_zoo.cpu.stochastic_rounding")

if not hasattr(torch, "_fused_adamw_"):
    pytest.skip("torch without fused AdamW", allow_module_level = True)

ULP_ONE = 2.0 ** -7  # bfloat16 spacing in [1, 2)


def _adamw(params, lr, wd = 0.0, install = True, seed = 0, **kwargs):
    opt = torch.optim.AdamW(params, lr = lr, weight_decay = wd, fused = True, **kwargs)
    if install:
        assert sr.enable_cpu_bf16_stochastic_rounding(opt, seed = seed) is True
    return opt


def _sign_step(value, grad_sign, n, lr, steps = 1, seed = 0):
    """bfloat16 weights at `value`; at step 1 Adam's update is exactly lr against the gradient's sign."""
    p = torch.nn.Parameter(torch.full((n,), value, dtype = torch.bfloat16))
    opt = _adamw([p], lr, eps = 1e-30, seed = seed)
    for _ in range(steps):
        p.grad = torch.full_like(p, grad_sign)
        opt.step()
    return p.detach().float()


def test_noise_table_is_uniform_and_periodic():
    table = sr._noise_table()
    period = sr._period()
    assert period >= sr._CHUNK and table.dtype == torch.int32 and table.numel() == period + sr._CHUNK
    assert int(table.min()) == 0 and int(table.max()) == 65535
    for block in range(period >> 16):
        counts = torch.bincount(table[block << 16 : (block + 1) << 16].long(), minlength = 65536)
        assert bool((counts == 1).all())
    assert torch.equal(table[period :], table[: sr._CHUNK])
    # neighbouring elements are not correlated, nor are blocks copies of each other
    assert not torch.equal(table[: 1 << 16], table[1 << 16 : 2 << 16])
    x = table[: period].double()
    lag1 = torch.corrcoef(torch.stack([x[:-1], x[1:]]))[0, 1].item()
    assert abs(lag1) < 0.01


@pytest.mark.parametrize("value, grad_sign", [(1.0, -1.0), (-1.0, 1.0), (1.5, 1.0)])
def test_rounding_is_unbiased_across_elements(value, grad_sign):
    lr, n = 3e-4, 1 << 21
    target = value - grad_sign * lr
    got = _sign_step(value, grad_sign, n, lr)
    lo, hi = sorted((value, value - grad_sign * ULP_ONE))
    assert bool(((got == lo) | (got == hi)).all())
    frac = lr / ULP_ONE
    moved = (got != value).double().mean().item()
    sigma = math.sqrt(frac * (1 - frac) / n)
    assert abs(moved - frac) < 5 * sigma
    assert abs(got.double().mean().item() - target) < 5 * sigma * ULP_ONE


def test_rounding_is_unbiased_across_steps_for_each_element():
    # 64 elements, one Adam update per seed: every element on its own rounds up with the right frequency.
    lr, n, draws = 1e-3, 64, 2000
    ups = torch.zeros(n, dtype = torch.float64)
    for seed in range(draws):
        ups += (_sign_step(1.0, -1.0, n, lr, seed = seed) != 1.0).double()
    frac = lr / ULP_ONE
    sigma = math.sqrt(frac * (1 - frac) / draws)
    assert (ups / draws - frac).abs().max().item() < 5 * sigma


def test_keeps_the_exact_update_on_average_with_weight_decay(monkeypatch):
    # Random weights and gradients over 30 steps. The exact trajectory applies, in float64, the update the bfloat16
    # moments give (moments depend on the gradients only, so they are the same in every arm). Stochastic rounding
    # keeps that whole trajectory on average (regression slope 1); round to nearest loses most of it. With
    # bfloat16 moments kept, they are exactly torch's fused bfloat16 kernel's.
    monkeypatch.setenv("UNSLOTH_CPU_SR_BF16_MOMENTS", "1")
    g = torch.Generator().manual_seed(0)
    n, lr, wd, steps, (b1, b2), eps = 1 << 19, 2e-5, 0.1, 30, (0.9, 0.999), 1e-8
    w0 = (torch.randn(n, generator = g) * 0.05).to(torch.bfloat16)
    p, rtn = torch.nn.Parameter(w0.clone()), torch.nn.Parameter(w0.clone())
    opt, rtn_opt = _adamw([p], lr, wd), _adamw([rtn], lr, wd, install = False)
    exact = w0.double()
    for t in range(1, steps + 1):
        grad = (torch.randn(n, generator = g) * 1e-3).to(torch.bfloat16)
        p.grad, rtn.grad = grad.clone(), grad.clone()
        opt.step(), rtn_opt.step()
        m, v = (opt.state[p][key].double() for key in ("exp_avg", "exp_avg_sq"))
        exact = exact * (1 - lr * wd) - lr * (m / (1 - b1 ** t)) / (v.sqrt() / math.sqrt(1 - b2 ** t) + eps)
    drift = exact - w0.double()
    slope = lambda w: ((w.detach().double() - w0.double()) * drift).sum().item() / (drift * drift).sum().item()  # noqa: E731
    assert abs(slope(p) - 1) < 0.03
    assert slope(rtn) < 0.7  # what round to nearest keeps here
    error = p.detach().double() - exact
    assert abs(error.mean().item()) < 5 * error.std().item() / math.sqrt(n)
    for key in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(opt.state[p][key], rtn_opt.state[rtn][key])
    assert opt.state[p]["step"].item() == steps


def test_chunk_boundaries_and_shapes(monkeypatch):
    # A 2-D weight longer than one chunk: every chunk is stepped, moments (bfloat16 kept) equal torch's.
    monkeypatch.setenv("UNSLOTH_CPU_SR_BF16_MOMENTS", "1")
    g = torch.Generator().manual_seed(1)
    shape = (sr._CHUNK // 1024 * 2 + 3, 1024)  # two and a bit chunks
    w0 = (torch.randn(shape, generator = g) * 0.02).to(torch.bfloat16)
    grad = (torch.randn(shape, generator = g) * 1e-3).to(torch.bfloat16)
    a, b = torch.nn.Parameter(w0.clone()), torch.nn.Parameter(w0.clone())
    oa, ob = _adamw([a], 1e-2), _adamw([b], 1e-2, install = False)
    a.grad, b.grad = grad.clone(), grad.clone()
    oa.step(), ob.step()
    # lr 1e-2 is far above every spacing here: stochastic and nearest rounding agree to one bfloat16 step
    diff = (a.detach().float() - b.detach().float()).abs()
    assert diff.max().item() <= b.detach().float().abs().max().item() * 2 ** -7
    assert (a.detach() != w0).flatten()[-1024:].float().mean().item() > 0.9  # the tail chunk moved
    assert torch.equal(oa.state[a]["exp_avg"], ob.state[b]["exp_avg"])


def test_deterministic_per_seed_and_fresh_noise_per_step():
    def run(seed, steps = 3):
        p = torch.nn.Parameter(torch.ones(1 << 16, dtype = torch.bfloat16))
        opt = _adamw([p], 1e-3, seed = seed)
        history = []
        for _ in range(steps):
            p.grad = torch.full_like(p, -1.0)
            opt.step()
            history.append(p.detach().clone())
        return history
    first, again, other = run(0), run(0), run(1)
    assert all(torch.equal(x, y) for x, y in zip(first, again))
    assert not torch.equal(first[0], other[0])
    # per-step moves are not the same elements every step
    moved = [(h != w).float() for h, w in zip(first[1:], first[:-1])]
    assert not torch.equal(moved[0], moved[1])


def test_unchanged_weight_never_moves():
    # A zero update leaves every weight bit-identical, zeros of either sign included (never a NaN).
    g = torch.Generator().manual_seed(2)
    w0 = (torch.randn(1 << 20, generator = g)).to(torch.bfloat16)
    w0[:1024], w0[1024:2048] = 0.0, -0.0
    p = torch.nn.Parameter(w0.clone())
    opt = _adamw([p], 0.0)
    p.grad = torch.zeros_like(p)
    opt.step()
    assert torch.equal(p.detach(), w0)  # -0.0 may come back as +0.0, as from 0.0 + -0.0


def test_updates_that_cancel_a_weight_stay_finite():
    # weight -0.01 plus an update of +0.01 lands on (or next to) zero: never a NaN
    p = torch.nn.Parameter(torch.full((1 << 16,), -0.01, dtype = torch.bfloat16))
    opt = _adamw([p], float(torch.tensor(0.01, dtype = torch.bfloat16)), eps = 1e-30)
    p.grad = torch.full_like(p, -1.0)
    opt.step()
    assert bool(torch.isfinite(p.detach()).all())
    assert p.detach().float().abs().max().item() < 1e-4


def test_kill_switch_is_torch_round_to_nearest(monkeypatch):
    monkeypatch.setenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "0")
    g = torch.Generator().manual_seed(3)
    w0 = (torch.randn(4096, generator = g) * 0.02).to(torch.bfloat16)
    a, b = torch.nn.Parameter(w0.clone()), torch.nn.Parameter(w0.clone())
    oa, ob = _adamw([a], 2e-5, 0.01), _adamw([b], 2e-5, 0.01, install = False)
    for _ in range(3):
        grad = (torch.randn(4096, generator = g) * 1e-3).to(torch.bfloat16)
        a.grad, b.grad = grad.clone(), grad.clone()
        oa.step(), ob.step()
    assert torch.equal(a.detach(), b.detach())
    assert torch.equal(oa.state[a]["exp_avg_sq"], ob.state[b]["exp_avg_sq"])


def test_float32_weights_keep_torch_step_and_state_round_trips():
    w32 = torch.nn.Parameter(torch.randn(64))
    w16 = torch.nn.Parameter(torch.ones(64, dtype = torch.bfloat16))
    ref32 = torch.nn.Parameter(w32.detach().clone())
    opt = _adamw([w32, w16], 1e-3)
    ref = torch.optim.AdamW([ref32], lr = 1e-3, weight_decay = 0.0, fused = True)
    for _ in range(2):
        w32.grad, ref32.grad, w16.grad = torch.ones(64), torch.ones(64), torch.ones(64, dtype = torch.bfloat16)
        opt.step(), ref.step()
    assert torch.equal(w32.detach(), ref32.detach())
    assert w16.grad is not None  # gradients are handed back after the step
    # torch's own state layout: loads into a plain AdamW
    plain = torch.optim.AdamW([torch.nn.Parameter(w32.detach().clone()), torch.nn.Parameter(w16.detach().clone())])
    plain.load_state_dict(opt.state_dict())
    assert plain.state_dict()["state"][1]["exp_avg"].dtype == torch.bfloat16
    assert opt._unsloth_cpu_sr_steps == 2 and opt._unsloth_cpu_sr_weights == 1


def test_not_installed_without_cpu_bfloat16_weights():
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.randn(8))])
    assert sr.enable_cpu_bf16_stochastic_rounding(opt) is False
    opt = torch.optim.SGD([torch.nn.Parameter(torch.randn(8, dtype = torch.bfloat16))], lr = 0.1)
    assert sr.enable_cpu_bf16_stochastic_rounding(opt) is False


def test_lr_scheduler_wraps_the_step():
    # torch's LR schedulers re-wrap optimizer.step.__func__: the installed step must be a bound method.
    p = torch.nn.Parameter(torch.ones(1 << 12, dtype = torch.bfloat16))
    opt = _adamw([p], 1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda epoch: 0.5)
    p.grad = torch.full_like(p, -1.0)
    opt.step()
    scheduler.step()
    assert getattr(opt, "_opt_called", False) and opt._unsloth_cpu_sr_steps == 1
    assert sr.enable_cpu_bf16_stochastic_rounding(opt) is True  # idempotent on the re-wrapped step


def test_grad_scaler_unscales_and_skips_overflowing_steps(monkeypatch):
    # GradScaler steps a fused optimizer through its grad_scale / found_inf attributes (bfloat16 moments kept, to
    # compare with torch's).
    monkeypatch.setenv("UNSLOTH_CPU_SR_BF16_MOMENTS", "1")
    w0 = torch.ones(1 << 12, dtype = torch.bfloat16)
    a, b = torch.nn.Parameter(w0.clone()), torch.nn.Parameter(w0.clone())
    oa, ob = _adamw([a], 1e-3), _adamw([b], 1e-3, install = False)
    oa.grad_scale, oa.found_inf = torch.tensor(128.0), torch.tensor(0.0)
    a.grad, b.grad = torch.full_like(a, 0.125 * 128), torch.full_like(b, 0.125)
    oa.step(), ob.step()
    assert torch.equal(oa.state[a]["exp_avg"], ob.state[b]["exp_avg"])
    assert torch.equal(oa.state[a]["exp_avg_sq"], ob.state[b]["exp_avg_sq"])
    before = a.detach().clone(), oa.state[a]["exp_avg"].clone(), oa.state[a]["step"].clone()
    oa.found_inf = torch.tensor(1.0)
    a.grad = torch.full_like(a, float("inf"))
    oa.step()
    assert torch.equal(a.detach(), before[0]) and torch.equal(oa.state[a]["exp_avg"], before[1])
    assert torch.equal(oa.state[a]["step"], before[2])


def test_step_hooks_run_once_and_before_the_update():
    p = torch.nn.Parameter(torch.ones(1 << 12, dtype = torch.bfloat16))
    opt = _adamw([p], 1e-3)
    seen = []

    def pre(optimizer, args, kwargs):
        seen.append(("pre", bool((p.detach() == 1).all())))
        p.grad.mul_(0)  # a pre-hook may edit gradients: the update must see it

    def post(optimizer, args, kwargs):
        seen.append(("post", bool((p.detach() == 1).all())))

    opt.register_step_pre_hook(pre)
    opt.register_step_post_hook(post)
    p.grad = torch.full_like(p, -1.0)
    opt.step()
    assert seen == [("pre", True), ("post", True)]  # zeroed gradient: nothing moved


def _native():
    from unsloth_zoo.cpu import stochastic_rounding_native as native
    if not native.native_sr_available():
        pytest.skip("native step not built here (no C++ compiler, or Windows)")
    return native


def _float32_state(opt, p, amsgrad):
    opt.state[p] = {"step": torch.zeros((), dtype = torch.float32), "exp_avg": torch.zeros(p.shape),
                    "exp_avg_sq": torch.zeros(p.shape), **({"max_exp_avg_sq": torch.zeros(p.shape)} if amsgrad else {})}


def _two_groups(kwargs, steps, native_on, monkeypatch, threads, moments = "bf16"):
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", "1" if native_on else "0")
    # "default": the step creates float32 moments itself; bf16 / mixed keep bfloat16 ones.
    if moments in ("bf16", "mixed"):
        monkeypatch.setenv("UNSLOTH_CPU_SR_BF16_MOMENTS", "1")
    else:
        monkeypatch.delenv("UNSLOTH_CPU_SR_BF16_MOMENTS", raising = False)
    torch.set_num_threads(threads)
    g = torch.Generator().manual_seed(3)
    shapes = [(1,), (31,), (4099,), (64, 129), (sr._CHUNK + 37,), (2, sr._CHUNK // 2 + 5)]
    params = [torch.nn.Parameter((torch.randn(s, generator = g) * 0.02).to(torch.bfloat16)) for s in shapes]
    params[1].data[:4] = torch.tensor([0.0, -0.0, 1.0, -1.0])
    groups = [{"params": params[:3]}, {"params": params[3:], "lr": kwargs["lr"] / 2, "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, fused = True, **kwargs)
    for i, p in enumerate(params):
        if moments == "fp32" or (moments == "mixed" and i % 2 == 0):
            _float32_state(opt, p, kwargs.get("amsgrad", False))
    assert sr.enable_cpu_bf16_stochastic_rounding(opt, seed = 1234)
    for t in range(steps):
        gg = torch.Generator().manual_seed(100 + t)
        for p in params:
            p.grad = (torch.randn(p.shape, generator = gg) * 1e-3).to(torch.bfloat16)
        opt.step()
    assert opt._unsloth_cpu_sr_weights == len(params)
    calls = (4 if moments == "mixed" else 2) * steps
    assert opt.__dict__.get("_unsloth_cpu_sr_native_calls", 0) == (calls if native_on else 0)
    return params, opt


@pytest.mark.parametrize("kwargs", [
    dict(lr = 2e-5, weight_decay = 0.0), dict(lr = 1e-3, weight_decay = 0.01),
    dict(lr = 3e-4, weight_decay = 0.1, amsgrad = True), dict(lr = 1e-4, weight_decay = 0.05, maximize = True),
])
@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("moments", ["bf16", "fp32", "mixed", "default"])
def test_native_step_is_bit_identical_to_the_eager_step(kwargs, threads, moments, monkeypatch):
    _native()
    before = torch.get_num_threads()
    try:
        a, oa = _two_groups(kwargs, 3, False, monkeypatch, threads, moments)
        b, ob = _two_groups(kwargs, 3, True, monkeypatch, threads, moments)
    finally:
        torch.set_num_threads(before)
    for p, q in zip(a, b):
        assert torch.equal(p.detach().view(torch.int16), q.detach().view(torch.int16))
        assert q._version >= 3 and ob.state[q]["exp_avg"]._version >= 3  # in-place updates are visible to autograd
        for key, value in oa.state[p].items():
            other = ob.state[q][key]
            assert value.dtype == other.dtype
            assert torch.equal(value.reshape(-1).view(torch.int16) if value.dtype == torch.bfloat16 else value,
                               other.reshape(-1).view(torch.int16) if other.dtype == torch.bfloat16 else other)


@pytest.mark.parametrize("native_on", [False, True], ids = ["eager", "native"])
def test_float32_moments_decay_and_match_float32_adamw(native_on, monkeypatch):
    if native_on:
        _native()
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", "1" if native_on else "0")
    n, steps = sr._CHUNK + 4099, 1000
    p = torch.nn.Parameter((torch.randn(n) * 0.02).to(torch.bfloat16))
    q = torch.nn.Parameter(p.detach().float().clone())
    kwargs = dict(lr = 1e-6, betas = (0.9, 0.999), eps = 1e-8, weight_decay = 0.0)
    opt, ref = torch.optim.AdamW([p], fused = True, **kwargs), torch.optim.AdamW([q], **kwargs)
    _float32_state(opt, p, False)
    _float32_state(ref, q, False)
    for o, x in ((opt, p), (ref, q)):
        o.state[x]["exp_avg_sq"].fill_(1.0)
        o.state[x]["step"].fill_(10.0)
    assert sr.enable_cpu_bf16_stochastic_rounding(opt, seed = 5)
    g = torch.Generator().manual_seed(0)
    for t in range(steps + 1):
        # zero gradients (v only decays), then a small one
        grad = torch.zeros(n, dtype = torch.bfloat16) if t < steps else (torch.randn(n, generator = g) * 1e-4).bfloat16()
        p.grad, q.grad = grad, grad.float()
        opt.step()
        ref.step()
    assert opt._unsloth_cpu_sr_weights == 1
    assert opt.__dict__.get("_unsloth_cpu_sr_native_calls", 0) == ((steps + 1) if native_on else 0)
    v = opt.state[p]["exp_avg_sq"]
    assert v.dtype == torch.float32
    assert abs(v.mean().item() - 0.999 ** (steps + 1)) < 1e-3
    assert torch.equal(v, ref.state[q]["exp_avg_sq"]) and torch.equal(opt.state[p]["exp_avg"], ref.state[q]["exp_avg"])
    assert ((p.detach().float() - q.detach()).abs() <= q.detach().abs() * ULP_ONE).all()


def test_native_step_keeps_the_grad_scaler_contract(monkeypatch):
    _native()
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", "1")
    monkeypatch.setenv("UNSLOTH_CPU_SR_BF16_MOMENTS", "1")  # compared with torch's bfloat16 moments
    a = torch.nn.Parameter(torch.ones(1 << 12, dtype = torch.bfloat16))
    b = torch.nn.Parameter(torch.ones(1 << 12, dtype = torch.bfloat16))
    oa, ob = _adamw([a], 1e-3), _adamw([b], 1e-3, install = False)
    oa.grad_scale, oa.found_inf = torch.tensor(128.0), torch.tensor(0.0)
    a.grad, b.grad = torch.full_like(a, 0.125 * 128), torch.full_like(b, 0.125)
    oa.step(), ob.step()
    assert oa._unsloth_cpu_sr_native_calls == 1
    assert torch.equal(oa.state[a]["exp_avg"], ob.state[b]["exp_avg"])
    assert torch.equal(oa.state[a]["exp_avg_sq"], ob.state[b]["exp_avg_sq"])


def test_native_step_under_torch_compile(monkeypatch):
    _native()
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", "1")
    a = torch.nn.Parameter(torch.ones(1 << 12, dtype = torch.bfloat16))
    b = torch.nn.Parameter(torch.ones(1 << 12, dtype = torch.bfloat16))
    oa, ob = _adamw([a], 1e-3), _adamw([b], 1e-3)
    a.grad, b.grad = torch.full_like(a, -1.0), torch.full_like(b, -1.0)
    torch.compile(oa.step, backend = "eager")()
    ob.step()
    assert oa._unsloth_cpu_sr_native_calls == 1
    assert torch.equal(a.detach(), b.detach()) and bool((a.detach() > 1).any())


def test_native_build_failure_falls_back_to_the_eager_step(monkeypatch, tmp_path):
    from unsloth_zoo.cpu import stochastic_rounding_native as native
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    monkeypatch.setenv("CXX", str(tmp_path / "no-such-compiler"))
    monkeypatch.setattr(native, "_msvc_env", lambda: {"PATH": str(tmp_path)})  # Windows: MSVC without cl.exe
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", "1")
    native._load.cache_clear()
    try:
        p = torch.nn.Parameter(torch.ones(1 << 12, dtype = torch.bfloat16))
        opt = _adamw([p], 1e-3)
        p.grad = torch.full_like(p, -1.0)
        opt.step()
        assert opt._unsloth_cpu_sr_weights == 1 and opt.__dict__.get("_unsloth_cpu_sr_native_calls", 0) == 0
        assert bool((p.detach() > 1).any())
    finally:
        monkeypatch.undo()
        native._load.cache_clear()


def _msvc_installed():
    from unsloth_zoo.cpu import stochastic_rounding_native as native
    return native._msvc_env() is not None


@pytest.mark.skipif(os.name != "nt" or not _msvc_installed(), reason = "Windows with Visual Studio only")
@pytest.mark.skipif(bool(getattr(torch.version, "hip", None)) or "rocm" in str(torch.__version__).lower(),
                    reason = "ROCm torch on Windows keeps the eager step (its c10.lib cannot link the native op)")
def test_native_step_builds_with_msvc_on_windows(monkeypatch):
    from unsloth_zoo.cpu import stochastic_rounding_native as native
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", "1")
    assert native.native_sr_available()
    p = torch.nn.Parameter(torch.ones(1 << 12, dtype = torch.bfloat16))
    opt = _adamw([p], 1e-3)
    p.grad = torch.full_like(p, -1.0)
    opt.step()
    assert opt._unsloth_cpu_sr_native_calls == 1 and bool((p.detach() > 1).any())


def test_windows_rocm_torch_keeps_the_eager_step_without_building(monkeypatch, tmp_path, capsys):
    from unsloth_zoo.cpu import stochastic_rounding_native as native
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", "1")
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "ext"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(native, "_windows_rocm_torch", lambda: True)
    monkeypatch.setattr(native, "_msvc_env", lambda: pytest.fail("looked for MSVC on ROCm torch"))
    monkeypatch.setattr(native, "_build", lambda path: pytest.fail("built against ROCm torch on Windows"))
    monkeypatch.setattr(native.os, "name", "nt")
    native._load.cache_clear()
    try:
        assert native._load() is None
    finally:
        monkeypatch.undo()
        native._load.cache_clear()
    assert "Unsloth" not in capsys.readouterr().out


def test_windows_rocm_gate_reads_the_torch_build(monkeypatch):
    from unsloth_zoo.cpu import stochastic_rounding_native as native
    monkeypatch.setattr(native.torch.version, "hip", "7.14.0", raising = False)
    assert native._windows_rocm_torch()
    monkeypatch.setattr(native.torch.version, "hip", None, raising = False)
    monkeypatch.setattr(native.torch, "__version__", "2.11.0+cpu")
    assert not native._windows_rocm_torch()


def test_windows_without_msvc_keeps_the_eager_step_silently(monkeypatch, tmp_path, capsys):
    from unsloth_zoo.cpu import stochastic_rounding_native as native
    monkeypatch.setenv("UNSLOTH_CPU_SR_NATIVE", "1")
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "ext"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(native, "_msvc_env", lambda: None)
    monkeypatch.setattr(native, "_build", lambda path: pytest.fail("built without a compiler"))
    monkeypatch.setattr(native.os, "name", "nt")
    native._load.cache_clear()
    try:
        assert native._load() is None
    finally:
        monkeypatch.undo()
        native._load.cache_clear()
    assert "Unsloth" not in capsys.readouterr().out
    for cmd in native._windows_commands():
        assert "/fp:precise" in cmd and not any(c.startswith("/fp:fast") for c in cmd)


def test_vcvars_environment_keeps_a_non_ascii_profile_path(monkeypatch):
    # Western European Windows: cmd writes `set` to a pipe in the OEM code page (cp850), or UTF-16LE under /u, while
    # Python's text mode decodes with the ANSI one (cp1252).
    import platform
    import shutil
    import subprocess
    from types import SimpleNamespace
    from unsloth_zoo.cpu import stochastic_rounding_native as native
    temp = "C:\\Users\\Zo\u00eb\\AppData\\Local\\Temp"

    def run(cmd, **kwargs):
        if isinstance(cmd, list):  # vswhere
            return SimpleNamespace(stdout = "C:\\VS\n", returncode = 0)
        raw = f"PATH=C:\\VS\\bin\r\nTEMP={temp}\r\n".encode("utf-16-le" if "/u " in cmd.lower() else "cp850")
        if "/d " not in cmd.lower():  # an AutoRun `chcp` prints its line as single bytes first
            raw = b"Active code page: 65001\r\n" + raw
        if kwargs.get("text") or kwargs.get("encoding"):
            raw = raw.decode(kwargs.get("encoding") or "cp1252", kwargs.get("errors") or "strict").replace("\r\n", "\n")
        return SimpleNamespace(stdout = raw, returncode = 0)

    monkeypatch.setattr(shutil, "which", lambda *args, **kwargs: None)
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(native.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(subprocess, "run", run)
    native._msvc_env.cache_clear()
    try:
        env = native._msvc_env()
    finally:
        monkeypatch.undo()
        native._msvc_env.cache_clear()
    assert env is not None and env["TEMP"] == temp, env
