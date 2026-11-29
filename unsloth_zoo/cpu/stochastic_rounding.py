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

"""Stochastically rounded torch AdamW updates for bfloat16 weights on CPU, with no RNG call.

bfloat16 keeps 8 mantissa bits, so torch's fused bf16 AdamW, which rounds every weight update to nearest, drops
updates below half a weight's spacing: Qwen3-0.6B full finetuning at lr 2e-5 kept 22% of the probed weight updates
and never moved the norm weights (20-step loss 1.216, against 0.346 with float32 master weights).

Each bfloat16 weight is stepped in chunks that stay in cache: torch's fused AdamW writes the update into a bfloat16
scratch chunk of zeros (moments exactly as before), the decayed weight plus that update is formed in float32, a
16-bit noise value is added to its bits and the low 16 bits are dropped, which rounds up with probability equal to
the fractional part (16 random bits per element). The noise is a counter-based hash of (seed, step,
weight, element): a fixed table holding every 16-bit value equally often, read at an offset hashed from (seed,
optimizer step, weight index, chunk index) in Python. torch's CPU RNG (single-threaded, about 4 ns per element)
is never called, the draws are the same on every run with one seed and replicas, and a resumed run draws what an
uninterrupted one would.

UNSLOTH_BF16_STOCHASTIC_ROUNDING=0 keeps torch's round-to-nearest step (the switch the GPU route reads).
"""

__all__ = ["enable_cpu_bf16_stochastic_rounding", "cpu_bf16_stochastic_rounding_enabled"]

import functools
import os
import platform
import types

import torch


def _chunk_log2():
    """Elements per chunk (log2). Measured per optimizer step on Qwen3-0.6B: x86 is fastest at 2**19 (the scratch
    stays in L2), Arm (Cobalt 100) at 2**21 (its per-call overhead dominates smaller chunks). UNSLOTH_CPU_SR_CHUNK_LOG2
    overrides."""
    try:
        return min(24, max(12, int(os.environ["UNSLOTH_CPU_SR_CHUNK_LOG2"])))
    except (KeyError, ValueError):
        return 21 if platform.machine().lower() in ("arm64", "aarch64") else 19


_CHUNK = 1 << _chunk_log2()
_PERIOD = 1 << 20  # least noise table period: blocks of 65536 entries, each a permutation of the 16-bit values
_MASK64 = (1 << 64) - 1
_MARK = "_unsloth_cpu_bf16_stochastic_rounding"


def cpu_bf16_stochastic_rounding_enabled():
    value = os.environ.get("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _mix64(x):
    """splitmix64's finalizer: a bijection on 64-bit integers."""
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & _MASK64
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & _MASK64
    return x ^ (x >> 31)


def _chunk_offset(seed, step, index, chunk):
    """Where in the noise table chunk `chunk` of weight `index` reads at optimizer step `step`."""
    x = _mix64((int(seed) * 0x9E3779B97F4A7C15 + int(step)) & _MASK64)
    x = _mix64((x + int(index) * 0xD1B54A32D192ED03) & _MASK64)
    x = _mix64((x + int(chunk) * 0x8CB92BA72F3D8DD7) & _MASK64)
    return x % _period()


def _period():
    """Noise table period: at least one chunk, so no two elements of a chunk read the same entry."""
    return max(_PERIOD, _CHUNK)


@functools.cache
def _noise_table():
    """int32 noise in [0, 65535], _period() + _CHUNK long (periodic, so any offset below _period() reads a whole
    chunk). Block b of 65536 entries holds a bijective 16-bit mix of the element index: every value equally often
    per period, so an offset drawn uniformly gives every element exactly uniform noise. Non-negative: added to the
    bits of a zero (or float32 subnormal) value, negative noise would wrap into the sign and exponent (a NaN).
    Integer arithmetic only: the same table on every platform and torch version."""
    i = torch.arange(_period() + _CHUNK, dtype = torch.int64)
    block = (i >> 16) & ((_period() >> 16) - 1)
    x = (i + block * 0x3C6F) & 0xFFFF
    for multiplier, shift in ((0x2B4F, 7), (0x9E35, 9), (0x6A0B, 8), (0xC2B3, 7)):
        x = (x * multiplier) & 0xFFFF
        x = x ^ (x >> shift)
    x = x ^ ((block * 0x1F3D) & 0xFFFF)
    return x.to(torch.int32)


def _tracked(p, state):
    """A CPU bfloat16 weight the fused step can take: contiguous, its gradient and moments bfloat16 and alike."""
    g = p.grad
    if g is None or p.dtype != torch.bfloat16 or p.device.type != "cpu" or not p.is_contiguous():
        return False
    if hasattr(p, "_local_tensor") or hasattr(g, "_local_tensor"):  # DTensor shards keep the optimizer's step
        return False
    if g.dtype != torch.bfloat16 or g.is_sparse or g.shape != p.shape or not g.is_contiguous():
        return False
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        value = state.get(key)
        if value is not None and (not torch.is_tensor(value) or value.dtype != torch.bfloat16
                                  or value.shape != p.shape or not value.is_contiguous()):
            return False
    return True


def _scratch(optimizer):
    scratch = optimizer.__dict__.get("_unsloth_cpu_sr_scratch")
    if scratch is None:
        scratch = (torch.empty(_CHUNK, dtype = torch.bfloat16), torch.empty(_CHUNK, dtype = torch.float32))
        optimizer.__dict__["_unsloth_cpu_sr_scratch"] = scratch
    return scratch


@torch.no_grad()
def _step_bf16_weight(optimizer, p, index, group, seed):
    """One AdamW update of bfloat16 weight p, rounded stochastically; moments stay bfloat16, rounded to nearest by
    torch's fused kernel as before."""
    state = optimizer.state[p]
    amsgrad = bool(group.get("amsgrad", False))
    if len(state) == 0:
        # torch AdamW's own state layout: a checkpoint saved here resumes under torch's step and vice versa.
        state["step"] = torch.zeros((), dtype = torch.float32)
        state["exp_avg"] = torch.zeros_like(p, memory_format = torch.preserve_format)
        state["exp_avg_sq"] = torch.zeros_like(p, memory_format = torch.preserve_format)
        if amsgrad:
            state["max_exp_avg_sq"] = torch.zeros_like(p, memory_format = torch.preserve_format)
    step = state["step"]
    step += 1
    lr = float(group["lr"])
    beta1, beta2 = (float(b) for b in group["betas"])
    eps, weight_decay = float(group["eps"]), float(group["weight_decay"])
    maximize = bool(group.get("maximize", False))
    weight, grad = p.detach().view(-1), p.grad.view(-1)
    exp_avg, exp_avg_sq = state["exp_avg"].view(-1), state["exp_avg_sq"].view(-1)
    max_sq = state["max_exp_avg_sq"].view(-1) if amsgrad else None
    update, total = _scratch(optimizer)
    bits = total.view(torch.int32)
    table = _noise_table()
    decay = 1.0 - lr * weight_decay
    t = int(step.item())
    n = weight.numel()
    for chunk, start in enumerate(range(0, n, _CHUNK)):
        end = min(n, start + _CHUNK)
        size = end - start
        u, f = update[:size], total[:size]
        # AdamW of a zero weight is the update itself; weight decay is applied below, on the real weight.
        u.zero_()
        torch._fused_adamw_(
            [u], [grad[start:end]], [exp_avg[start:end]], [exp_avg_sq[start:end]],
            [max_sq[start:end]] if amsgrad else [], [step],
            lr = lr, beta1 = beta1, beta2 = beta2, weight_decay = 0.0, eps = eps, amsgrad = amsgrad,
            maximize = maximize,
        )
        f.copy_(u)
        f.add_(weight[start:end], alpha = decay)
        offset = _chunk_offset(seed, t, index, chunk)
        b = bits[:size]
        b.add_(table[offset : offset + size])
        b.bitwise_and_(-65536)  # truncate: the float32 to bfloat16 copy below is then exact
        weight[start:end].copy_(f)


def enable_cpu_bf16_stochastic_rounding(optimizer, seed = 3407):
    """Round torch AdamW's updates of CPU bfloat16 weights stochastically. Other weights (float32, CUDA, sparse or
    float32-moment ones) keep the optimizer's own step. Returns True when installed (idempotent)."""
    if getattr(optimizer, _MARK, False):
        return True
    if type(optimizer) is not torch.optim.AdamW or not hasattr(torch, "_fused_adamw_"):
        return False
    if any(group.get("differentiable", False) for group in optimizer.param_groups):
        return False
    if not any(p.dtype == torch.bfloat16 and p.device.type == "cpu" and p.requires_grad
               for group in optimizer.param_groups for p in group["params"]):
        return False
    # Weight index in parameter order: stable across a resume, as the optimizer's state_dict keys are.
    indices = {}
    for group in optimizer.param_groups:
        for p in group["params"]:
            indices.setdefault(id(p), len(indices))
    original = optimizer.step

    @functools.wraps(original)
    def step(self, closure = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not cpu_bf16_stochastic_rounding_enabled():
            original()  # the closure already ran
            return loss
        taken = []
        try:
            for group in optimizer.param_groups:
                for p in group["params"]:
                    if _tracked(p, optimizer.state.get(p, {})):
                        _step_bf16_weight(optimizer, p, indices.setdefault(id(p), len(indices)), group, seed)
                        taken.append((p, p.grad))
                        p.grad = None  # torch's step skips weights without a gradient
            original()  # the rest, and the step hooks / scheduler bookkeeping torch's step runs
        finally:
            for p, grad in taken:
                p.grad = grad
        optimizer.__dict__["_unsloth_cpu_sr_steps"] = optimizer.__dict__.get("_unsloth_cpu_sr_steps", 0) + 1
        optimizer.__dict__["_unsloth_cpu_sr_weights"] = len(taken)
        return loss

    # A bound method, as torch's LR schedulers re-wrap `optimizer.step.__func__`.
    optimizer.step = types.MethodType(step, optimizer)
    setattr(optimizer, _MARK, True)
    return True
