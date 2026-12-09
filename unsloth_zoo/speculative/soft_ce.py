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

"""Forward KL(softmax(teacher) || softmax(student)) per row in one pass over the vocabulary.

The torch path materializes log_softmax(student), softmax(teacher), the elementwise KL and the gradient as fp32
[rows, V] tensors. The Triton path keeps an online logsumexp for both distributions in registers, saves only the
two per-row logsumexps, and writes the student gradient over the student logits in backward. Rows also return the
argmax hit (student argmax == teacher argmax) so callers need no extra pass. UNSLOTH_FUSED_SOFT_KL=0 turns it off.
"""

import os

import torch

__all__ = ["fused_soft_kl", "fused_soft_kl_enabled"]

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU only installs
    triton = None


def _load_is_rocm_torch():
    if __package__:  # imported as unsloth_zoo.speculative.soft_ce
        from unsloth_zoo.rocm_build import is_rocm_torch
        return is_rocm_torch
    # Loaded on its own: importing the package would run its __init__, so load rocm_build.py (no imports) by path.
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rocm_build.py")
    try:
        spec = importlib.util.spec_from_file_location("_speculative_rocm_build", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception:  # cannot rule ROCm out: keep the torch path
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
    def _soft_kl_fwd_kernel(
        X, T, LOSS, LSE_X, LSE_T, HIT,
        stride_x, stride_t, V,
        BLOCK: tl.constexpr,  # vocab columns per loop step (power of two)
    ):
        row = tl.program_id(0).to(tl.int64)
        x_ptr = X + row * stride_x
        t_ptr = T + row * stride_t
        offs = tl.arange(0, BLOCK)
        # Running maxima start from the first block so no -inf - -inf appears.
        mask = offs < V
        x = tl.load(x_ptr + offs, mask = mask, other = float("-inf")).to(tl.float32)
        t = tl.load(t_ptr + offs, mask = mask, other = float("-inf")).to(tl.float32)
        m_x, a_x = tl.max(x, 0, return_indices = True, return_indices_tie_break_left = True)
        m_t, a_t = tl.max(t, 0, return_indices = True, return_indices_tie_break_left = True)
        s_x = tl.sum(tl.exp(x - m_x), 0)
        e_t = tl.exp(t - m_t)
        s_t = tl.sum(e_t, 0)
        # d = sum e_t * ((t - m_t) - (x - m_x)): shifted by both maxima, so a large student / teacher offset cancels
        d = tl.sum(tl.where(mask & (e_t > 0.0), e_t * ((t - m_t) - (x - m_x)), 0.0), 0)
        for start in range(BLOCK, V, BLOCK):
            cols = start + offs
            mask = cols < V
            x = tl.load(x_ptr + cols, mask = mask, other = float("-inf")).to(tl.float32)
            t = tl.load(t_ptr + cols, mask = mask, other = float("-inf")).to(tl.float32)
            b_x, i_x = tl.max(x, 0, return_indices = True, return_indices_tie_break_left = True)
            b_t, i_t = tl.max(t, 0, return_indices = True, return_indices_tie_break_left = True)
            # Strictly greater keeps the first maximal index, as torch.argmax does.
            a_x = tl.where(b_x > m_x, start + i_x, a_x)
            a_t = tl.where(b_t > m_t, start + i_t, a_t)
            n_x = tl.maximum(m_x, b_x)
            n_t = tl.maximum(m_t, b_t)
            s_x = s_x * tl.exp(m_x - n_x) + tl.sum(tl.exp(x - n_x), 0)
            c_t = tl.exp(m_t - n_t)
            e_t = tl.exp(t - n_t)
            d = (d + s_t * ((m_t - n_t) - (m_x - n_x))) * c_t
            d += tl.sum(tl.where(mask & (e_t > 0.0), e_t * ((t - n_t) - (x - n_x)), 0.0), 0)
            s_t = s_t * c_t + tl.sum(e_t, 0)
            m_x = n_x
            m_t = n_t
        log_s_x = tl.log(s_x)
        log_s_t = tl.log(s_t)
        lse_x = m_x + log_s_x
        lse_t = m_t + log_s_t
        # KL = E_p[(t - m_t) - (x - m_x)] - log s_t + log s_x
        tl.store(LOSS + row, d / s_t - log_s_t + log_s_x)
        tl.store(LSE_X + row, lse_x)
        tl.store(LSE_T + row, lse_t)
        tl.store(HIT + row, (a_x == a_t).to(tl.int8))

    @triton.jit
    def _soft_kl_bwd_kernel(
        X, T, LSE_X, LSE_T, GRAD,
        stride_x, stride_t, V,
        BLOCK: tl.constexpr,  # vocab columns per loop step (power of two)
    ):
        row = tl.program_id(0).to(tl.int64)
        x_ptr = X + row * stride_x
        t_ptr = T + row * stride_t
        lse_x = tl.load(LSE_X + row)
        lse_t = tl.load(LSE_T + row)
        g = tl.load(GRAD).to(tl.float32)
        offs = tl.arange(0, BLOCK)
        for start in range(0, V, BLOCK):
            cols = start + offs
            mask = cols < V
            x = tl.load(x_ptr + cols, mask = mask, other = 0.0).to(tl.float32)
            t = tl.load(t_ptr + cols, mask = mask, other = 0.0).to(tl.float32)
            dx = (tl.exp(x - lse_x) - tl.exp(t - lse_t)) * g
            tl.store(x_ptr + cols, dx.to(X.dtype.element_ty), mask = mask)


def _launch_cfg(V):
    block = min(4096, triton.next_power_of_2(V))
    return block, (8 if block >= 2048 else 4)


class _SoftKLSum(torch.autograd.Function):
    """sum over rows of KL(softmax(teacher) || softmax(student)); backward overwrites the student logits in place
    with their gradient, so the student logits must not be needed by anything else after this op."""

    @staticmethod
    def forward(ctx, student, teacher):
        N, V = student.shape
        loss = torch.empty(N, dtype = torch.float32, device = student.device)
        lse_x = torch.empty_like(loss)
        lse_t = torch.empty_like(loss)
        hit = torch.empty(N, dtype = torch.int8, device = student.device)
        block, warps = _launch_cfg(V)
        with torch.cuda.device(student.device):
            _soft_kl_fwd_kernel[(N,)](
                student, teacher, loss, lse_x, lse_t, hit,
                student.stride(0), teacher.stride(0), V,
                BLOCK = block, num_warps = warps, enable_fp_fusion = True,
            )
        ctx.save_for_backward(student, teacher, lse_x, lse_t)
        ctx.mark_non_differentiable(hit)
        return loss.sum(), hit

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss, grad_hit):
        student, teacher, lse_x, lse_t = ctx.saved_tensors
        N, V = student.shape
        grad_loss = grad_loss.to(torch.float32).reshape(1).contiguous()
        block, warps = _launch_cfg(V)
        with torch.cuda.device(student.device):
            _soft_kl_bwd_kernel[(N,)](
                student, teacher, lse_x, lse_t, grad_loss,
                student.stride(0), teacher.stride(0), V,
                BLOCK = block, num_warps = warps, enable_fp_fusion = True,
            )
        return student, None


_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _fusable(student, teacher):
    if not (
        student.is_cuda and teacher.device == student.device
        and student.dim() == 2 and teacher.shape == student.shape
        and student.shape[0] > 0 and student.shape[1] > 0
        and student.stride(-1) == 1 and teacher.stride(-1) == 1
        # backward writes the gradient over the student rows: they must not overlap each other or the teacher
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
def fused_soft_kl(student, teacher):
    """(sum over rows of KL(softmax(teacher) || softmax(student)) in fp32, number of rows whose argmax agree), or
    None when the fused kernel cannot run (callers keep their torch path). `student` [rows, V] must be a fresh logits
    tensor nothing else saves: backward reuses its storage for the gradient. `teacher` is treated as a constant."""
    teacher = teacher.detach()
    if not (fused_soft_kl_enabled() and _fusable(student, teacher)):
        return None
    loss, hit = _SoftKLSum.apply(student, teacher)
    return loss, hit.sum()
