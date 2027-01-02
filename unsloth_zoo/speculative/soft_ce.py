# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os

import torch

__all__ = ["fused_soft_kl", "fused_soft_kl_enabled", "fused_soft_kl_may_run"]

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def _load_is_rocm_torch():
    if __package__:
        from unsloth_zoo.rocm_build import is_rocm_torch
        return is_rocm_torch
    # Load by path, as importing the package would run its __init__.
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rocm_build.py")
    try:
        spec = importlib.util.spec_from_file_location("_speculative_rocm_build", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception:
        return lambda torch_mod: True
    return module.is_rocm_torch


_is_rocm_torch = _load_is_rocm_torch()


def _rocm():
    return _is_rocm_torch(torch)


def fused_soft_kl_enabled():
    return (
        triton is not None and os.environ.get("UNSLOTH_FUSED_SOFT_KL", "1") != "0"
        and not _rocm()
    )


if triton is not None:

    @triton.jit
    def _same_argmax(x, t, m_x, m_t, offs, BLOCK: tl.constexpr):  # columns in the winning tile
        # The first column attaining either maximum decides the match.
        # Encode a mismatch in its low bit to break ties with one reduction.
        a = x == m_x
        b = t == m_t
        first = tl.min(tl.where(a | b, 2 * offs + (a != b).to(tl.int32), 2 * BLOCK), 0)
        return (first & 1) == 0

    @triton.jit(noinline = True)
    def _index_for_invalid_row(ptr, V, BLOCK: tl.constexpr):  # vocab columns per reduction
        # NaN does not compare equal to a maximum. Mirror the original indexed
        # reductions on these rows so a non-finite loss cannot change hit counts.
        offs = tl.arange(0, BLOCK)
        x = tl.load(ptr + offs, mask = offs < V, other = -float("inf")).to(tl.float32)
        m, a = tl.max(x, 0, return_indices = True, return_indices_tie_break_left = True)
        for start in range(BLOCK, V, BLOCK):
            cols = start + offs
            x = tl.load(ptr + cols, mask = cols < V, other = -float("inf")).to(tl.float32)
            b, i = tl.max(x, 0, return_indices = True, return_indices_tie_break_left = True)
            a = tl.where(b > m, start + i, a)
            m = tl.maximum(m, b)
        return a

    @triton.jit
    def _pack_stats(log_s, tile):
        # s is a sum of centered exponentials. A finite s is at least 1.
        # The smallest positive log_s comes from the FP32 successor of 1
        # and exceeds 2**-24. Even log(2**63) is less than 64.
        # Subtract the bits of 2**-25 to store log_s exactly in 28 bits.
        # Codes 0, 1 and 2 cover one-hot, fully masked and NaN rows.
        bits = log_s.to(tl.int32, bitcast = True) - 0x33000000
        special = tl.where(log_s == 0.0, 0, tl.where(log_s == -float("inf"), 1, 2))
        return tl.where(log_s > 0.0, bits, special) | ((tile & 15) << 28)

    @triton.jit
    def _unpack_log_s(bits):
        value = (bits + 0x33000000).to(tl.float32, bitcast = True)
        special = tl.where(bits == 0, 0.0, tl.where(bits == 1, -float("inf"), float("nan")))
        return tl.where(bits > 2, value, special)

    @triton.jit
    def _soft_kl_fwd_kernel(
        X, T, LOSS, STATS, HIT,
        stride_x, stride_t, V,
        BLOCK: tl.constexpr,  # vocab columns per loop step (power of two)
    ):
        row = tl.program_id(0).to(tl.int64)
        x_ptr = X + row * stride_x
        t_ptr = T + row * stride_t
        offs = tl.arange(0, BLOCK)
        # An all -inf first block shifts by 0, so no -inf - -inf appears.
        mask = offs < V
        x = tl.load(x_ptr + offs, mask = mask, other = float("-inf")).to(tl.float32)
        t = tl.load(t_ptr + offs, mask = mask, other = float("-inf")).to(tl.float32)
        m_x = tl.max(x, 0)
        m_t = tl.max(t, 0)
        tile_x = tl.full((), 0, tl.int32)
        tile_t = tl.full((), 0, tl.int32)
        z_x = tl.where(m_x == float("-inf"), 0.0, m_x)
        z_t = tl.where(m_t == float("-inf"), 0.0, m_t)
        s_x = tl.sum(tl.exp(x - z_x), 0)
        e_t = tl.exp(t - z_t)
        s_t = tl.sum(e_t, 0)
        # Shifted by both maxima, so a large student / teacher offset cancels.
        d = tl.sum(tl.where(mask & (e_t > 0.0), e_t * ((t - z_t) - (x - z_x)), 0.0), 0)
        for start in range(BLOCK, V, BLOCK):
            cols = start + offs
            mask = cols < V
            x = tl.load(x_ptr + cols, mask = mask, other = float("-inf")).to(tl.float32)
            t = tl.load(t_ptr + cols, mask = mask, other = float("-inf")).to(tl.float32)
            b_x = tl.max(x, 0)
            b_t = tl.max(t, 0)
            # A tie keeps the first occurrence, including across blocks.
            bucket = start // BLOCK
            tile_x = tl.where(b_x > m_x, bucket, tile_x)
            tile_t = tl.where(b_t > m_t, bucket, tile_t)
            n_x = tl.maximum(m_x, b_x)
            n_t = tl.maximum(m_t, b_t)
            z_x = tl.where(n_x == float("-inf"), 0.0, n_x)
            z_t = tl.where(n_t == float("-inf"), 0.0, n_t)
            c_x = tl.where(m_x == float("-inf"), 0.0, tl.exp(m_x - n_x))
            c_t = tl.where(m_t == float("-inf"), 0.0, tl.exp(m_t - n_t))
            dm_x = tl.where(m_x == float("-inf"), 0.0, m_x - n_x)
            s_x = s_x * c_x + tl.sum(tl.exp(x - z_x), 0)
            e_t = tl.exp(t - z_t)
            # c_t > 0 bounds m_t - n_t; mass that underflowed to 0 contributes 0 (no 0 * inf).
            d = tl.where(c_t > 0.0, (d + s_t * ((m_t - n_t) - dm_x)) * c_t, 0.0)
            d += tl.sum(tl.where(mask & (e_t > 0.0), e_t * ((t - z_t) - (x - z_x)), 0.0), 0)
            s_t = s_t * c_t + tl.sum(e_t, 0)
            m_x = n_x
            m_t = n_t
        if (s_x != s_x) | (s_t != s_t):
            a_x = _index_for_invalid_row(x_ptr, V, BLOCK)
            a_t = _index_for_invalid_row(t_ptr, V, BLOCK)
            hit = a_x == a_t
        else:
            # Different winning blocks cannot have the same first maximum.
            # Revisit just the common block, without reducing indices inside the loop.
            hit = tile_x == tile_t
            if hit:
                cols = tile_x * BLOCK + offs
                x = tl.load(x_ptr + cols, mask = cols < V, other = float("-inf")).to(tl.float32)
                t = tl.load(t_ptr + cols, mask = cols < V, other = float("-inf")).to(tl.float32)
                hit = _same_argmax(x, t, m_x, m_t, offs, BLOCK)
        log_s_x = tl.log(s_x)
        log_s_t = tl.log(s_t)
        # KL = E_p[(t - m_t) - (x - m_x)] - log s_t + log s_x
        tl.store(LOSS + row, d / s_t - log_s_t + log_s_x)
        # Adding log_s to a large maximum rounds away normalization in backward.
        tl.store(STATS + 2 * row, _pack_stats(log_s_x, tile_x))
        tl.store(STATS + 2 * row + 1, _pack_stats(log_s_t, tile_t))
        tl.store(HIT + row, hit.to(tl.int8))

    @triton.jit
    def _recover(ptr, stats, V, BLOCK: tl.constexpr):  # tile width used in forward
        # The high nibble identifies the winning block modulo 16. Scanning
        # that residue class recovers the exact max without a full second pass.
        tile = (stats >> 28) & 15
        bits = stats & 0x0fffffff
        values = tl.full((BLOCK,), -float("inf"), tl.float32)
        for start in range(tile * BLOCK, V, 16 * BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(ptr + cols, mask = cols < V, other = -float("inf")).to(tl.float32)
            values = tl.maximum(values, x)
        m = tl.max(values, 0)
        return tl.where(m == -float("inf"), 0.0, m), _unpack_log_s(bits)

    @triton.jit
    def _soft_kl_bwd_kernel(
        X, T, STATS, GRAD,
        stride_x, stride_t, V,
        BLOCK: tl.constexpr,  # vocab columns per loop step (power of two)
    ):
        row = tl.program_id(0).to(tl.int64)
        x_ptr = X + row * stride_x
        t_ptr = T + row * stride_t
        z_x, log_s_x = _recover(x_ptr, tl.load(STATS + 2 * row), V, BLOCK)
        z_t, log_s_t = _recover(t_ptr, tl.load(STATS + 2 * row + 1), V, BLOCK)
        g = tl.load(GRAD).to(tl.float32)
        offs = tl.arange(0, BLOCK)
        for start in range(0, V, BLOCK):
            cols = start + offs
            mask = cols < V
            x = tl.load(x_ptr + cols, mask = mask, other = 0.0).to(tl.float32)
            t = tl.load(t_ptr + cols, mask = mask, other = 0.0).to(tl.float32)
            dx = (tl.exp((x - z_x) - log_s_x) - tl.exp((t - z_t) - log_s_t)) * g
            tl.store(x_ptr + cols, dx.to(X.dtype.element_ty), mask = mask)


def _launch_cfg(V):
    block = min(4096, triton.next_power_of_2(V))
    return block, (8 if block >= 2048 else 4)


class _SoftKLSum(torch.autograd.Function):
    """Backward overwrites the student logits with their gradient: nothing else may need them after this op."""

    @staticmethod
    def forward(ctx, student, teacher):
        N, V = student.shape
        loss = torch.empty(N, dtype = torch.float32, device = student.device)
        stats = torch.empty((N, 2), dtype = torch.int32, device = student.device)
        hit = torch.empty(N, dtype = torch.int8, device = student.device)
        block, warps = _launch_cfg(V)
        with torch.cuda.device(student.device):
            _soft_kl_fwd_kernel[(N,)](
                student, teacher, loss, stats, hit,
                student.stride(0), teacher.stride(0), V,
                BLOCK = block, num_warps = warps, enable_fp_fusion = True,
            )
        ctx.save_for_backward(student, teacher, stats)
        ctx.mark_non_differentiable(hit)
        ctx.set_materialize_grads(False)
        return loss.sum(), hit

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss, grad_hit):
        if grad_loss is None:
            return None, None
        student, teacher, stats = ctx.saved_tensors
        N, V = student.shape
        grad_loss = grad_loss.to(torch.float32).reshape(1).contiguous()
        block, warps = _launch_cfg(V)
        with torch.cuda.device(student.device):
            _soft_kl_bwd_kernel[(N,)](
                student, teacher, stats, grad_loss,
                student.stride(0), teacher.stride(0), V,
                BLOCK = block, num_warps = warps, enable_fp_fusion = True,
            )
        # Autograd misses the raw write: bump the version so reusing saved logits raises (saved-tensor hooks skip it)
        _increment_version(student)
        return student, None


_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


# Plain user modes keep the kernel: one absent in checkpoint recompute would switch backends mid step.
_MODE_KEYS = getattr(torch._C, "_TorchDispatchModeKey", None)
_INFRA_MODES = tuple(_MODE_KEYS.__members__.values()) if _MODE_KEYS is not None else ()
# The pre-dispatch slot is shared by all threads: read it only when this thread has PreDispatch on.
_pre_dispatch_mode = getattr(torch._ops, "_get_dispatch_mode_pre_dispatch", None)
_PRE_DISPATCH_KEY = getattr(torch._C.DispatchKey, "PreDispatch", None)
if _PRE_DISPATCH_KEY is None:
    _pre_dispatch_mode = None
_PRE_DISPATCH_KEYS = tuple(getattr(_MODE_KEYS, k) for k in ("PROXY", "FUNCTIONAL") if hasattr(_MODE_KEYS, k)) \
    if _pre_dispatch_mode is not None else ()
_increment_version = (
    getattr(torch.autograd.graph, "increment_version", None) or torch._C._autograd._unsafe_increment_version
)
# is_compiling() is process wide on recent torch: another thread's compile would flip the backend.
_is_compiling = (
    getattr(torch.compiler, "is_dynamo_compiling", None) or getattr(torch.compiler, "is_compiling", None)
    or torch._dynamo.is_compiling
)


def _traced():
    """The raw Triton reads and writes would bypass an active tracer or transform."""
    if torch.jit.is_tracing():
        return True
    if any(torch._C._get_dispatch_mode(k) is not None for k in _INFRA_MODES):
        return True
    if _PRE_DISPATCH_KEYS and torch._C._dispatch_tls_is_dispatch_key_included(_PRE_DISPATCH_KEY) and any(
        _pre_dispatch_mode(k) is not None for k in _PRE_DISPATCH_KEYS
    ):
        return True
    return torch._C._functorch.maybe_current_level() is not None


def _plain(t):
    # Raw storage loses subclasses and neg / conj view bits; _SoftKLSum has no jvp for forward-mode duals.
    return (
        type(t) in (torch.Tensor, torch.nn.Parameter) and not (t.is_neg() or t.is_conj())
        and torch.autograd.forward_ad.unpack_dual(t).tangent is None
    )


def _fusable(student, teacher):
    if not (
        _plain(student) and _plain(teacher) and not _traced()
        and student.is_cuda and teacher.device == student.device
        and student.dim() == 2 and teacher.shape == student.shape
        and student.shape[0] > 0 and student.shape[1] > 0
        and student.stride(-1) == 1 and teacher.stride(-1) == 1
        # Backward writes over the student rows: they must not overlap each other or the teacher.
        and (student.shape[0] == 1 or student.stride(0) >= student.shape[1])
        and student.untyped_storage().data_ptr() != teacher.untyped_storage().data_ptr()
        and student.dtype in _DTYPES and teacher.dtype in _DTYPES
    ):
        return False
    # Triton emits bf16 conversions ptxas rejects below sm_80 (T4 fails to compile).
    if torch.bfloat16 in (student.dtype, teacher.dtype):
        return torch.cuda.get_device_capability(student.device)[0] >= 8
    return True


@torch._dynamo.disable
def _fused_soft_kl(student, teacher):
    if not (fused_soft_kl_enabled() and _fusable(student, teacher)):
        return None
    loss, hit = _SoftKLSum.apply(student, teacher)
    return loss, hit.sum()


def fused_soft_kl(student, teacher):
    """None means use the torch path; student must be a fresh tensor nothing else saves: backward overwrites it."""
    if not fused_soft_kl_may_run(student):
        return None
    return _fused_soft_kl(student, teacher.detach())


def fused_soft_kl_may_run(student):
    """Checked first, so compiled callers trace the torch path with no graph break."""
    return not _is_compiling() and fused_soft_kl_enabled() and student.is_cuda
