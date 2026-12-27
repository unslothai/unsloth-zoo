# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""ROCm before 10.1 on gfx12: a 16-bit product summed over the tokens reads up to 126 bytes past an input (unsloth#22051)."""

__all__ = ["KTAIL_DEVICES", "ktail_pad", "lora_ktail_forward", "spare_rows", "token_parts", "tokens_addmm_", "tokens_mm"]

import os

import torch

from unsloth_zoo.rocm_build import is_rocm_torch, rocm_version

_KTAIL = 64
_MODE = os.environ.get("UNSLOTH_ROCM_GEMM_KTAIL_PAD", "auto").strip().lower()
KTAIL_FORCE = _MODE in ("1", "true", "yes", "on")
KTAIL_OFF = _MODE in ("0", "false", "no", "off")


def _rocm_repaired(version):
    """AMD repaired it in ROCm 10.1 (HIP 7.16; ROCm 10.0 is HIP 7.15). A wheel without a HIP version names ROCm's own."""
    try:
        version = tuple(int(part) for part in str(version).split(".")[:2])
    except ValueError:
        return False
    return (7, 16) <= version < (10,) or version >= (10, 1)


def _gfx12_device_indices():
    """Read once at import: a lazy fill inside a compiled block is a graph break."""
    if KTAIL_OFF or not is_rocm_torch(torch) or _rocm_repaired(rocm_version(torch)):
        return frozenset()
    try:
        count = torch.cuda.device_count()
    except Exception:
        return frozenset()
    indices = set()
    for index in range(count):
        try:
            arch = str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", ""))
        except Exception:
            continue
        if arch.startswith("gfx12"):
            indices.add(index)
    return frozenset(indices)


KTAIL_DEVICES = _gfx12_device_indices()


def ktail_pad(x):
    if KTAIL_OFF:
        return False
    if KTAIL_FORCE:
        return True
    return bool(KTAIL_DEVICES) and x.is_cuda and x.device.index in KTAIL_DEVICES


# Bytes that must follow an input, and PyTorch's rounding of every allocation: up to there the memory is ours.
_SPARE = 128
_ROUND = 512


def _with_spare(x):
    """x, or a copy with spare memory behind it when x ends too close to the end of its memory."""
    rows, cols = x.shape
    down, along = x.stride()
    fast = cols if along == 1 else rows
    if not KTAIL_FORCE:
        if x.numel() == 0 or fast % _KTAIL == 0:
            return x
        # PyTorch clones any other layout (expanded, every second value), and that clone has no spare memory.
        as_is = down >= cols if along == 1 else down == 1 and along >= rows
        last = x.data_ptr() + ((rows - 1) * down + (cols - 1) * along + 1) * x.element_size()
        if as_is and -last % _ROUND >= _SPARE:
            return x
    room = x.new_empty(rows * cols + _SPARE // x.element_size())[: rows * cols]
    return (room.view(rows, cols) if along == 1 else room.view(cols, rows).t()).copy_(x)


@torch._disable_dynamo
def _tokens_addmm_impl(out, a, b, alpha):
    if a.shape[1] % _KTAIL:
        a, b = _with_spare(a), _with_spare(b)
    out.addmm_(a, b, alpha = alpha, beta = 0)


@torch._disable_dynamo
def _tokens_mm_impl(a, b, alpha):
    out = a.new_empty((a.shape[0], b.shape[1]))
    _tokens_addmm_impl(out, a, b, alpha)
    return out


def _define_ops():
    """Compiled graphs call the op: only there, at run time, are the addresses known."""
    global _LIB
    if hasattr(torch.ops.unsloth_zoo, "tokens_mm"):
        return True  # a re-executed module: the first definition stays registered
    try:
        _LIB = torch.library.Library("unsloth_zoo", "FRAGMENT")
        _LIB.define("tokens_mm(Tensor a, Tensor b, float alpha) -> Tensor")
        for key in ("CPU", "CUDA"):
            _LIB.impl("tokens_mm", _tokens_mm_impl, key)
        torch.library.register_fake("unsloth_zoo::tokens_mm", lambda a, b, alpha: a.new_empty((a.shape[0], b.shape[1])), lib = _LIB)
        return True
    except Exception:
        return False


_HAS_OPS = _define_ops()


def tokens_addmm_(out, a, b, alpha = 1.0):
    """out = alpha * a @ b, summed over the tokens, in one product. Eager only; compiled code takes tokens_mm."""
    _tokens_addmm_impl(out, a, b, alpha)
    return out


def _tokens_mm_padded(a, b, alpha = 1.0):
    """alpha * a @ b over K = tokens; no addmm (torch 2.8/2.9 inductor miscompiles addmm with alpha, unsloth#3271)."""
    K = a.shape[1]
    K0 = K - K % _KTAIL
    tail_a = a.new_zeros((a.shape[0], _KTAIL))
    tail_a[:, : K - K0] = a[:, K0:]
    tail_b = b.new_zeros((_KTAIL, b.shape[1]))
    tail_b[: K - K0] = b[K0:]
    out = torch.mm(tail_a, tail_b) + torch.mm(a[:, :K0], b[:K0])
    return out if alpha == 1.0 else out * alpha


def tokens_mm(a, b, alpha = 1.0):
    """alpha * a @ b, summed over the tokens."""
    if _HAS_OPS:
        return torch.ops.unsloth_zoo.tokens_mm(a, b, float(alpha))
    return _tokens_mm_padded(a, b, alpha)


def spare_rows(x):
    """x with memory behind it that x.T @ g may read. Only widths off 64 fault."""
    if not ktail_pad(x) or x.shape[-1] % _KTAIL == 0:
        return x
    if torch.compiler.is_compiling() or type(x) not in (torch.Tensor, torch.nn.Parameter):
        return torch.cat((x, x.new_zeros((_KTAIL, x.shape[-1]))))[: x.shape[0]]
    return _with_spare(x)


def token_parts(a, b):
    """Pairs whose products sum to a @ b: one, or on ROCm gfx12 the full 64s of tokens and a zero-padded rest."""
    # Device first: elsewhere a traced backward must not guard (recompile) on the token count.
    if not ktail_pad(a):
        return ((a, b),)
    K = a.shape[1]
    rest = K % _KTAIL
    if not rest or not (a.shape[0] % _KTAIL or b.shape[1] % _KTAIL):
        return ((a, b),)
    tail_a, tail_b = a.new_zeros((a.shape[0], _KTAIL)), b.new_zeros((_KTAIL, b.shape[1]))
    tail_a[:, :rest], tail_b[:rest] = a[:, K - rest:], b[K - rest:]
    tail = (tail_a, tail_b)
    return ((a[:, :K - rest], b[:K - rest]), tail) if K > rest else (tail,)


class _LoRAKTail(torch.autograd.Function):

    @staticmethod
    def forward(ctx, result, x, A, B, scaling, no_addmm):
        xA = x @ A.t()
        if result is None:
            out = torch.addmm(xA.new_zeros(1), xA, B.t(), alpha = scaling, beta = 0)
        elif no_addmm:
            out = result + scaling * (xA @ B.t())
        else:
            out = torch.addmm(result, xA, B.t(), alpha = scaling, beta = 1)
        ctx.save_for_backward(x, A, B, xA)
        ctx.scaling, ctx.one_row = scaling, result is not None and result.dim() == 1
        return out

    @staticmethod
    def backward(ctx, grad):
        x, A, B, xA = ctx.saved_tensors
        # Backward runs outside autocast: redo the forward's casts (xA has the compute dtype).
        dt = xA.dtype
        d_result = grad.sum(0) if ctx.one_row else grad
        grad, x, A, B = grad.to(dt), x.to(dt), A.to(dt), B.to(dt)
        s = ctx.scaling
        need_result, need_x, need_A, need_B = ctx.needs_input_grad[:4]
        d_xA = torch.mm(grad, B).mul_(s)
        d_B = tokens_mm(grad.t(), xA, s) if need_B else None
        d_A = tokens_mm(d_xA.t(), x) if need_A else None
        d_x = d_xA @ A if need_x else None
        return (d_result if need_result else None), d_x, d_A, d_B, None, None


def lora_ktail_forward(result, xd, A, B, scaling, no_addmm = False):
    """result None or a bias [out]: the LoRA [tokens, out], with the bias if any; the caller adds the base product."""
    if result is None or result.dim() < xd.dim():
        return _LoRAKTail.apply(result, xd.reshape(-1, xd.shape[-1]), A, B, scaling, no_addmm)
    shape = result.shape
    out = _LoRAKTail.apply(result.reshape(-1, shape[-1]), xd.reshape(-1, xd.shape[-1]), A, B, scaling, no_addmm)
    return out.view(shape)
