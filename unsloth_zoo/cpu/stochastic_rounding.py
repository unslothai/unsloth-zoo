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

"""Stochastically rounded torch AdamW updates for CPU bfloat16 weights, with no RNG call.

torch's fused bf16 AdamW rounds each update to nearest, so updates below half a weight's bfloat16 spacing are lost
(Qwen3-0.6B at lr 2e-5: 22% of weights ever move, norm weights never do).

Each weight is stepped in cache-sized chunks: the fused kernel writes the update into a zero bf16 chunk (moments as
before), weight * (1 - lr * wd) + update is formed in float32, 16 noise bits are added to its bits and the low half
dropped, which rounds up with probability equal to the fractional part. The noise is a fixed table holding every
16-bit value equally often, read at an offset hashed from (seed, step, weight index, chunk index): deterministic per
seed, alike on replicas and after a resume, and never torch's single-threaded CPU RNG.

DTensor weights step their local shard; their noise index mixes in the shard's start, so replicas round alike and shards draw different noise.

Moments are float32: bfloat16 ones round 0.999 * v back to v, so the variance never decays. A checkpoint's float32
moments survive load_state_dict's bfloat16 cast; bfloat16 ones (older checkpoints) are upcast at the next step.
UNSLOTH_CPU_SR_BF16_MOMENTS=1 keeps bfloat16.

UNSLOTH_BF16_STOCHASTIC_ROUNDING=0 keeps round to nearest (the switch the GPU route reads).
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
    """int32 noise in [0, 65535], periodic with one extra chunk so any offset below _period() reads a whole chunk.
    Each 65536-entry block is a bijective mix of the index, so every value occurs equally often and a uniform offset
    gives each element uniform noise. Non-negative: negative noise on the bits of a zero would wrap into a NaN.
    Integer ops only, so the table is the same on every platform."""
    i = torch.arange(_period() + _CHUNK, dtype = torch.int64)
    block = (i >> 16) & ((_period() >> 16) - 1)
    x = (i + block * 0x3C6F) & 0xFFFF
    for multiplier, shift in ((0x2B4F, 7), (0x9E35, 9), (0x6A0B, 8), (0xC2B3, 7)):
        x = (x * multiplier) & 0xFFFF
        x = x ^ (x >> shift)
    x = x ^ ((block * 0x1F3D) & 0xFFFF)
    return x.to(torch.int32)


def _is_dtensor(t):
    return t is not None and (type(t).__name__ == "DTensor" or hasattr(t, "_local_tensor"))


def _local(t):
    local = getattr(t, "_local_tensor", None) if t is not None else None
    return t if local is None else local


def _same_layout(p, g):
    try:
        same = tuple(g.placements) == tuple(p.placements) and g.device_mesh == p.device_mesh
    except Exception:
        return False
    return same and _local(g).shape == _local(p).shape


# Both step paths take float32 moments; callers check this before keeping them.
FLOAT32_MOMENTS = True
_MOMENT_KEYS = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")


def _float32_moments():
    value = os.environ.get("UNSLOTH_CPU_SR_BF16_MOMENTS", "0").strip().lower()
    return value in ("", "0", "false", "no", "off")


def _moment_dtype(state):
    dtypes = {value.dtype for key in _MOMENT_KEYS if torch.is_tensor(value := state.get(key))}
    if not dtypes:
        return torch.float32 if _float32_moments() else torch.bfloat16
    return dtypes.pop() if len(dtypes) == 1 and dtypes <= {torch.bfloat16, torch.float32} else None


def _tracked(p, state):
    g = p.grad
    if g is None or p.dtype != torch.bfloat16:
        return False
    dtensor = _is_dtensor(p)
    if dtensor != _is_dtensor(g) or (dtensor and not _same_layout(p, g)):
        return False
    w, g = _local(p), _local(g)
    if w.dtype != torch.bfloat16 or w.device.type != "cpu" or not w.is_contiguous():
        return False
    if g.dtype != torch.bfloat16 or g.is_sparse or g.shape != w.shape or not g.is_contiguous():
        return False
    if _moment_dtype(state) is None:
        return False
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        value = state.get(key)
        if value is not None and (not torch.is_tensor(value) or _is_dtensor(value) != dtensor
                                  or _local(value).shape != w.shape
                                  or not _local(value).is_contiguous()):
            return False
    return True


def _shard_offset(optimizer, p):
    if not _is_dtensor(p):
        return 0
    offsets = optimizer.__dict__.setdefault("_unsloth_cpu_sr_shard_offsets", {})
    if id(p) not in offsets:
        try:
            try:
                from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
            except ImportError:
                from torch.distributed._tensor._utils import compute_local_shape_and_global_offset
            _, offset = compute_local_shape_and_global_offset(p.shape, p.device_mesh, p.placements)
            offsets[id(p)] = sum(int(o) * int(s) for o, s in zip(offset, p.stride()))
        except Exception:
            # Fallback: mesh coordinate over sharded dims only, so replicas still agree.
            coordinate = p.device_mesh.get_coordinate() or ()
            offsets[id(p)] = 1 + sum(int(c) * 7919 ** i for i, (c, placement)
                                     in enumerate(zip(coordinate, p.placements)) if placement.is_shard())
    return offsets[id(p)]


def _noise_index(optimizer, indices, p):
    index = indices.setdefault(id(p), len(indices))
    offset = _shard_offset(optimizer, p)
    return index if offset == 0 else (index + offset * 0x9E3779B97F4A7C15) & 0x7FFFFFFFFFFFFFFF


def _written(p):
    """Bump the DTensor's own version too, so a graph saved before the step refuses backward, as for a plain weight."""
    if _is_dtensor(p):
        increment = getattr(torch.autograd.graph, "increment_version", None)
        if increment is not None:
            increment(p)


def _scratch(optimizer):
    scratch = optimizer.__dict__.get("_unsloth_cpu_sr_scratch")
    if scratch is None:
        scratch = (torch.empty(_CHUNK, dtype = torch.bfloat16), torch.empty(_CHUNK, dtype = torch.float32),
                   torch.empty(0, dtype = torch.float32))
        optimizer.__dict__["_unsloth_cpu_sr_scratch"] = scratch
    return scratch


def _init_state(optimizer, p, group):
    state = optimizer.state[p]
    if len(state) == 0:
        # torch AdamW's state keys: checkpoints load both ways (torch casts moments to the weight's dtype).
        dtype = torch.float32 if _float32_moments() else p.dtype
        state["step"] = torch.zeros((), dtype = torch.float32)
        state["exp_avg"] = torch.zeros_like(p, dtype = dtype, memory_format = torch.preserve_format)
        state["exp_avg_sq"] = torch.zeros_like(p, dtype = dtype, memory_format = torch.preserve_format)
        if group.get("amsgrad", False):
            state["max_exp_avg_sq"] = torch.zeros_like(p, dtype = dtype, memory_format = torch.preserve_format)
    return state


def _upcast_moments(state):
    for key in _MOMENT_KEYS:
        value = state.get(key)
        if torch.is_tensor(value) and value.dtype == torch.bfloat16:
            state[key] = value.float()


def _keep_float32_moments(optimizer, state_dict):
    """load_state_dict pre-hook: torch rounds a CPU bfloat16 weight's float32 moments to bfloat16 (too late to upcast
    later); note them, mapped to weights as torch maps them, for the post-hook."""
    optimizer.__dict__.pop("_unsloth_cpu_sr_loaded_moments", None)
    if not _float32_moments():
        return None
    saved_state, saved_groups = state_dict.get("state"), state_dict.get("param_groups")
    if not isinstance(saved_state, dict) or not isinstance(saved_groups, (list, tuple)) \
            or len(saved_groups) != len(optimizer.param_groups):
        return None  # torch raises on the mismatch itself
    # Empty stand-ins skip torch's throwaway bfloat16 casts; only safe when no other hook can see them.
    hooks = lambda name: tuple(getattr(optimizer, name, {}).values())
    private = hooks("_optimizer_load_state_dict_pre_hooks") == (_keep_float32_moments,) and \
        hooks("_optimizer_load_state_dict_post_hooks") == (_restore_float32_moments,)
    if private:
        ids = [key for group in saved_groups for key in group.get("params", ())]
        private = len(ids) == len(set(ids))
    kept, stand_in = [], None
    for saved_group, group in zip(saved_groups, optimizer.param_groups):
        if len(saved_group.get("params", ())) != len(group["params"]):
            return None
        for key, p in zip(saved_group["params"], group["params"]):
            state = saved_state.get(key)
            if not isinstance(state, dict) or p.dtype != torch.bfloat16 or _local(p).device.type != "cpu":
                continue
            moments = {name: value for name in _MOMENT_KEYS
                       if torch.is_tensor(value := state.get(name)) and value.dtype == torch.float32}
            if not moments:
                continue
            kept.append((p, moments))
            if not private or type(p) not in (torch.Tensor, torch.nn.Parameter):
                continue
            for name, value in moments.items():
                if type(value) is torch.Tensor and value.device.type == "cpu" and value.layout == torch.strided \
                        and value.shape == p.shape:
                    if stand_in is None:
                        stand_in = dict(saved_state)  # never mutate the caller's checkpoint
                    if stand_in[key] is state:
                        stand_in[key] = dict(state)
                    stand_in[key][name] = value.new_empty(0)
    if kept:
        optimizer.__dict__["_unsloth_cpu_sr_loaded_moments"] = kept
        if stand_in is not None:
            return {**state_dict, "state": stand_in}
    return None


def _restore_float32_moments(optimizer):
    """load_state_dict post-hook: the noted float32 moments replace torch's bfloat16 casts."""
    kept = optimizer.__dict__.pop("_unsloth_cpu_sr_loaded_moments", None) or ()
    for p, moments in kept:
        state = optimizer.state.get(p)
        if not state:
            continue
        for name, value in moments.items():
            if torch.is_tensor(state.get(name)):
                state[name] = value.to(device = p.device)


def _leave_to_torch(optimizer, overflow):
    """torch's AdamW steps a bfloat16 weight only with bfloat16 moments: hide the gradient on an overflowing step
    (torch skips it anyway; returned to hand back), else cast the float32 moments to the weight's dtype."""
    hidden = []
    for group in optimizer.param_groups:
        for p in group["params"]:
            state = optimizer.state.get(p)
            if p.grad is None or not state or p.dtype != torch.bfloat16:
                continue
            moments = [key for key in _MOMENT_KEYS if torch.is_tensor(state.get(key))
                       and state[key].dtype == torch.float32]
            if not moments:
                continue
            if overflow:
                hidden.append((p, p.grad))
                p.grad = None
            else:
                for key in moments:
                    state[key] = state[key].to(p.dtype)
    return hidden


def _slice_size():
    """Elements per native worker slice (log2 env override UNSLOTH_CPU_SR_SLICE_LOG2), at most one chunk."""
    try:
        log2 = min(24, max(10, int(os.environ["UNSLOTH_CPU_SR_SLICE_LOG2"])))
    except (KeyError, ValueError):
        log2 = 17
    return min(_CHUNK, 1 << log2)


@torch.no_grad()
def _step_group_native(optimizer, params, indices, group, seed):
    """The same update as _step_bf16_weight for every weight in params, in one native call. False when the native
    step is unavailable (nothing changed then)."""
    from .stochastic_rounding_native import native_sr_available, native_sr_step
    if not native_sr_available():
        return False
    amsgrad = bool(group.get("amsgrad", False))
    states = [_init_state(optimizer, p, group) for p in params]
    steps = [state["step"] for state in states]
    torch._foreach_add_(steps, 1)
    native_sr_step(
        [_local(p).detach() for p in params], [_local(p.grad) for p in params],
        [_local(state["exp_avg"]) for state in states], [_local(state["exp_avg_sq"]) for state in states],
        [_local(state["max_exp_avg_sq"]) for state in states] if amsgrad else [],
        steps, [_noise_index(optimizer, indices, p) for p in params], group,
        getattr(optimizer, "grad_scale", None), seed, _CHUNK, _period(), _slice_size(),
    )
    for p in params:
        _written(p)
    optimizer.__dict__["_unsloth_cpu_sr_native_calls"] = optimizer.__dict__.get("_unsloth_cpu_sr_native_calls", 0) + 1
    return True


@torch.no_grad()
def _step_bf16_weight(optimizer, p, index, group, seed):
    state = _init_state(optimizer, p, group)
    amsgrad = bool(group.get("amsgrad", False))
    step = state["step"]
    step += 1
    lr = float(group["lr"])
    beta1, beta2 = (float(b) for b in group["betas"])
    eps, weight_decay = float(group["eps"]), float(group["weight_decay"])
    maximize = bool(group.get("maximize", False))
    weight, grad = _local(p.detach()).view(-1), _local(p.grad).view(-1)
    exp_avg, exp_avg_sq = _local(state["exp_avg"]).view(-1), _local(state["exp_avg_sq"]).view(-1)
    max_sq = _local(state["max_exp_avg_sq"]).view(-1) if amsgrad else None
    update, total, grad32 = _scratch(optimizer)
    f32 = exp_avg.dtype == torch.float32
    if f32 and grad32.numel() == 0:
        grad32 = torch.empty(_CHUNK, dtype = torch.float32)
        optimizer.__dict__["_unsloth_cpu_sr_scratch"] = (update, total, grad32)
    bits = total.view(torch.int32)
    table = _noise_table()
    decay = 1.0 - lr * weight_decay
    t = int(step.item())
    n = weight.numel()
    for chunk, start in enumerate(range(0, n, _CHUNK)):
        end = min(n, start + _CHUNK)
        size = end - start
        u, f = (total if f32 else update)[:size], total[:size]
        g = grad32[:size].copy_(grad[start:end]) if f32 else grad[start:end]
        # AdamW of a zero weight is the update itself; weight decay is applied below, on the real weight.
        u.zero_()
        torch._fused_adamw_(
            [u], [g], [exp_avg[start:end]], [exp_avg_sq[start:end]],
            [max_sq[start:end]] if amsgrad else [], [step],
            lr = lr, beta1 = beta1, beta2 = beta2, weight_decay = 0.0, eps = eps, amsgrad = amsgrad,
            maximize = maximize, grad_scale = getattr(optimizer, "grad_scale", None),
        )
        if not f32:
            f.copy_(u)
        f.add_(weight[start:end], alpha = decay)
        offset = _chunk_offset(seed, t, index, chunk)
        b = bits[:size]
        b.add_(table[offset : offset + size])
        b.bitwise_and_(-65536)  # truncate: the float32 to bfloat16 copy below is then exact
        weight[start:end].copy_(f)
    _written(p)


def enable_cpu_bf16_stochastic_rounding(optimizer, seed = 3407):
    """Round torch AdamW's updates of CPU bfloat16 weights stochastically. Other weights (float32, CUDA, sparse or
    float32-moment ones) keep the optimizer's own step. Returns True when installed (idempotent)."""
    if getattr(optimizer, _MARK, False):
        return True
    if type(optimizer) is not torch.optim.AdamW or not hasattr(torch, "_fused_adamw_"):
        return False
    if any(group.get("differentiable", False) for group in optimizer.param_groups):
        return False
    if not any(p.dtype == torch.bfloat16 and _local(p).device.type == "cpu" and p.requires_grad
               for group in optimizer.param_groups for p in group["params"]):
        return False
    # Weight index in parameter order: stable across a resume, as the optimizer's state_dict keys are.
    indices = {}
    for group in optimizer.param_groups:
        for p in group["params"]:
            indices.setdefault(id(p), len(indices))
    indexed_groups = [len(optimizer.param_groups)]
    original = optimizer.step
    hooked = type(optimizer).step
    # torch wraps the class's step in its pre / post hook runner: take the step body underneath, and wrap the whole
    # stochastic step in that runner below, so hooks run once and before any weight changes.
    plain = getattr(original, "__func__", None) is hooked and hasattr(hooked, "__wrapped__") \
        and hasattr(torch.optim.Optimizer, "profile_hook_step")
    body = types.MethodType(hooked.__wrapped__, optimizer) if plain else original

    def step(self, closure = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        found_inf = getattr(self, "found_inf", None)  # set by GradScaler, which steps fused optimizers this way
        overflow = found_inf is not None and bool(found_inf.item())
        if not cpu_bf16_stochastic_rounding_enabled() or overflow:
            hidden = _leave_to_torch(optimizer, overflow)
            try:
                body()  # the closure already ran; an overflowing step is torch's to skip
            finally:
                for p, grad in hidden:
                    p.grad = grad
            return loss
        if indexed_groups[0] < len(optimizer.param_groups):
            # add_param_group: index new groups in parameter order, as a resumed optimizer does.
            for group in optimizer.param_groups[indexed_groups[0]:]:
                for p in group["params"]:
                    indices.setdefault(id(p), len(indices))
            indexed_groups[0] = len(optimizer.param_groups)
        taken = []
        try:
            for group in optimizer.param_groups:
                params = [p for p in group["params"] if _tracked(p, optimizer.state.get(p, {}))]
                if not params:
                    continue
                if _float32_moments():
                    for p in params:
                        _upcast_moments(optimizer.state.get(p, {}))
                # The native step takes one moment dtype per call.
                for dtype in (torch.bfloat16, torch.float32):
                    same = [p for p in params if _moment_dtype(optimizer.state.get(p, {})) == dtype]
                    if same and not _step_group_native(optimizer, same, indices, group, seed):
                        for p in same:
                            _step_bf16_weight(optimizer, p, _noise_index(optimizer, indices, p), group, seed)
                for p in params:
                    taken.append((p, p.grad))
                    p.grad = None  # torch's step skips weights without a gradient
            _leave_to_torch(optimizer, False)
            body()  # the other weights
        finally:
            for p, grad in taken:
                p.grad = grad
        optimizer.__dict__["_unsloth_cpu_sr_steps"] = optimizer.__dict__.get("_unsloth_cpu_sr_steps", 0) + 1
        optimizer.__dict__["_unsloth_cpu_sr_weights"] = len(taken)
        return loss

    if plain:
        step = torch.optim.Optimizer.profile_hook_step(step)
    # A bound method, as torch's LR schedulers re-wrap `optimizer.step.__func__`.
    optimizer.step = types.MethodType(functools.wraps(original)(step), optimizer)
    if hasattr(optimizer, "register_load_state_dict_pre_hook") and \
            hasattr(optimizer, "register_load_state_dict_post_hook"):
        # A resume (Trainer loads the optimizer after creating it) keeps the checkpoint's float32 moments.
        optimizer.register_load_state_dict_pre_hook(_keep_float32_moments)
        optimizer.register_load_state_dict_post_hook(_restore_float32_moments)
    setattr(optimizer, _MARK, True)
    return True
