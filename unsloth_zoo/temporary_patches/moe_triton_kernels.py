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
"""Triton MoE kernels (NF4 dequant, weighted unpermute), bit-identical to the eager
paths they replace. Launched with enable_fp_fusion=False because the eager paths round
each product before adding it; libdevice mul_rn/add_rn is not an alternative since the
HIP backend does not ship it. Returns None / disables itself on any failure, so every
caller keeps its eager path.
"""
import os
import logging
import torch
# Absolute: this module is also loaded by path, outside the package.
from unsloth_zoo.triton_specialize import jit_any_alignment as _jit_any_alignment

__all__ = [
    "moe_triton_kernels_available",
    "nf4_dequant_triton",
    "weighted_unpermute",
]

logger = logging.getLogger(__name__)

_TRITON = None          # None: not probed yet; True/False: importable on a CUDA/ROCm device
_DISABLED_REASON = None # set on the first failed launch; everything falls back afterwards
_K = None               # compiled kernels, built on first use


def _probe_triton() -> bool:
    try:
        import triton  # noqa: F401
        import triton.language  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


# Probed at import: a compiled frame that read _TRITON as None would recompile once a later eager call cached it.
_TRITON = _probe_triton()


def moe_triton_kernels_available(device = None) -> bool:
    global _TRITON
    if _DISABLED_REASON is not None or os.environ.get("UNSLOTH_MOE_TRITON_KERNELS", "1") == "0":
        return False
    if device is not None and getattr(device, "type", None) != "cuda":
        return False
    if _TRITON is None:
        available = _probe_triton()
        # Writing the global inside a traced autograd.Function is a graph break.
        if torch.compiler.is_compiling():
            return available
        _TRITON = available
    return _TRITON


def _autograd_control_flow_errors():
    from torch.utils import checkpoint
    return tuple(
        cls for cls in (
            getattr(checkpoint, "_StopRecomputationError", None),
            getattr(checkpoint, "CheckpointError", None),
        ) if cls is not None
    )


def _disable(where, exc):
    global _DISABLED_REASON
    # Checkpoint early stop raises from our save_for_backward; swallowing it trips early_stop's assertion. An OOM is
    # not a kernel fault either: disabling the kernels for it would only move the OOM to the eager path.
    if isinstance(exc, _autograd_control_flow_errors() + (torch.cuda.OutOfMemoryError,)):
        try:
            raise exc
        finally:
            # exc's traceback holds this frame: keeping exc here is a cycle that pins the failed call's tensors.
            del exc
    _DISABLED_REASON = f"{where}: {type(exc).__name__}: {exc}"
    logger.warning(
        "Unsloth: the Triton MoE kernels failed to compile or launch and are disabled "
        "for this process; the bitsandbytes / eager path is used instead. "
        f"Set UNSLOTH_MOE_TRITON_KERNELS=0 to silence this. Reason: {_DISABLED_REASON}"
    )


def _kernels():
    # Triton < 3.4 resolves names in a kernel body from the module globals, not the enclosing function, so a
    # function-local `tl` is a NameError at compile there and the kernels would turn off.
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _nf4_dequant_kernel(
        q_ptr, out_ptr, code_ptr,
        absmax_ptr, code2_ptr, absmax2_ptr, offset_ptr,
        n_bytes,
        NESTED: tl.constexpr, BLOCKSIZE2: tl.constexpr, BLOCK: tl.constexpr, LONG_INDEXING: tl.constexpr,  # NESTED: nested absmax; BLOCKSIZE2: its block; BLOCK: 1024 bytes; LONG_INDEXING: int64 offsets
    ):
        pid = tl.program_id(0)
        if LONG_INDEXING:
            pid = pid.to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_bytes
        qw = tl.load(q_ptr + offs, mask = mask, other = 0)
        blk = offs // 32                      # 64 elements = 32 bytes per absmax block
        if NESTED:
            aq = tl.load(absmax_ptr + blk, mask = mask, other = 0).to(tl.int32)
            am2 = tl.load(absmax2_ptr + blk // BLOCKSIZE2, mask = mask, other = 0.0).to(tl.float32)
            # Multiply then add, two roundings, as bitsandbytes does.
            am = tl.load(code2_ptr + aq) * am2 + tl.load(offset_ptr).to(tl.float32)
        else:
            am = tl.load(absmax_ptr + blk, mask = mask, other = 0.0).to(tl.float32)
        hi = (qw >> 4).to(tl.int32)
        lo = (qw & 15).to(tl.int32)
        vh = (tl.load(code_ptr + hi) * am).to(out_ptr.dtype.element_ty)
        vl = (tl.load(code_ptr + lo) * am).to(out_ptr.dtype.element_ty)
        w = tl.reshape(tl.join(vh, vl), (2 * BLOCK,))
        offs2 = pid * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
        # Not offs2 < 2 * n_bytes (int32 wraps for 2**31..2**32 weights) nor offs2 // 2 (~15% slower).
        tl.store(out_ptr + offs2, w, mask = (offs2 - n_bytes) < n_bytes)

    # T / N: tokens / routed slots per call; == 1 kept, no % 16 binary.
    @_jit_any_alignment("T")
    def _combine_fwd_kernel(y_ptr, inv_ptr, w_ptr, out_ptr, T, H: tl.constexpr, TOPK: tl.constexpr,  # H: hidden size; TOPK: experts per token
                            BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr, ROUND_PRODUCT: tl.constexpr):  # BLOCK_T: 8 tokens; BLOCK_H: 512 cols; ROUND_PRODUCT: round w * y to y dtype
        pid_t = tl.program_id(0).to(tl.int64)
        hb = tl.program_id(1)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        t_mask = offs_t < T
        offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = offs_h < H
        # Same ((a0 + a1) + a2) + a3 partial-sum order as torch.sum over top_k: bit-identical to eager.
        acc0 = tl.zeros((BLOCK_T, BLOCK_H), dtype = tl.float32)
        acc1 = tl.zeros((BLOCK_T, BLOCK_H), dtype = tl.float32)
        acc2 = tl.zeros((BLOCK_T, BLOCK_H), dtype = tl.float32)
        acc3 = tl.zeros((BLOCK_T, BLOCK_H), dtype = tl.float32)
        for k in tl.static_range(TOPK):
            slot = tl.load(inv_ptr + offs_t * TOPK + k, mask = t_mask, other = 0).to(tl.int64)
            wk = tl.load(w_ptr + slot, mask = t_mask, other = 0.0).to(tl.float32)
            y = tl.load(y_ptr + slot[:, None] * H + offs_h[None, :], mask = t_mask[:, None] & h_mask[None, :], other = 0.0)
            p = wk[:, None] * y.to(tl.float32)
            if ROUND_PRODUCT:
                p = p.to(y_ptr.dtype.element_ty).to(tl.float32)
            if k % 4 == 0:
                acc0 += p
            elif k % 4 == 1:
                acc1 += p
            elif k % 4 == 2:
                acc2 += p
            else:
                acc3 += p
        acc = ((acc0 + acc1) + acc2) + acc3
        tl.store(out_ptr + offs_t[:, None] * H + offs_h[None, :], acc.to(out_ptr.dtype.element_ty),
                 mask = t_mask[:, None] & h_mask[None, :])

    @_jit_any_alignment("N")
    def _combine_bwd_dy_kernel(dout_ptr, sorted_ptr, w_ptr, dy_ptr, N, H: tl.constexpr, TOPK: tl.constexpr,  # H: hidden size; TOPK: experts per token
                               BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr):  # BLOCK_T: 16 slots; BLOCK_H: 512 cols
        pid = tl.program_id(0).to(tl.int64)
        hb = tl.program_id(1)
        offs_i = pid * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        i_mask = offs_i < N
        offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = offs_h < H
        t = tl.load(sorted_ptr + offs_i, mask = i_mask, other = 0).to(tl.int64) // TOPK
        wk = tl.load(w_ptr + offs_i, mask = i_mask, other = 0.0).to(tl.float32)
        g = tl.load(dout_ptr + t[:, None] * H + offs_h[None, :], mask = i_mask[:, None] & h_mask[None, :], other = 0.0).to(tl.float32)
        tl.store(dy_ptr + offs_i[:, None] * H + offs_h[None, :], (wk[:, None] * g).to(dy_ptr.dtype.element_ty),
                 mask = i_mask[:, None] & h_mask[None, :])

    @triton.jit
    def _combine_bwd_dw_kernel(y_ptr, dout_ptr, sorted_ptr, dw_ptr, H: tl.constexpr, TOPK: tl.constexpr, BLOCK_H: tl.constexpr,  # H: hidden size; TOPK: experts per token; BLOCK_H: 1024 col chunk
                               ROUND_PRODUCT: tl.constexpr):  # round y * dout to y dtype, as eager does
        i = tl.program_id(0).to(tl.int64)
        t = tl.load(sorted_ptr + i).to(tl.int64) // TOPK
        acc = tl.zeros((BLOCK_H,), dtype = tl.float32)
        for hb in range(0, tl.cdiv(H, BLOCK_H)):
            offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
            h_mask = offs_h < H
            y = tl.load(y_ptr + i * H + offs_h, mask = h_mask, other = 0.0)
            g = tl.load(dout_ptr + t * H + offs_h, mask = h_mask, other = 0.0)
            p = y.to(tl.float32) * g.to(tl.float32)
            if ROUND_PRODUCT:
                p = p.to(y_ptr.dtype.element_ty).to(tl.float32)
            acc += p
        tl.store(dw_ptr + i, tl.sum(acc, axis = 0))

    return triton, _nf4_dequant_kernel, _combine_fwd_kernel, _combine_bwd_dy_kernel, _combine_bwd_dw_kernel


def _get_kernels():
    global _K
    if _K is None:
        _K = _kernels()
    return _K


def _build_kernels_eagerly():
    """At import, not lazily: under torch.compile(fullgraph=True) Dynamo cannot trace @triton.jit."""
    global _K
    if _K is not None:
        return
    try:
        import triton  # noqa: F401
    except Exception:
        return
    try:
        _K = _kernels()
    except Exception:
        _K = None


_build_kernels_eagerly()


def _on_device(device, *tensors):
    return all(isinstance(t, torch.Tensor) and t.device == device for t in tensors)


def _launch_device(device):
    """Triton launches on the current device, not the pointers' one; needed for multi-GPU device_map."""
    return torch.cuda.device(device)


def nf4_dequant_triton(packed, quant_state, out_shape = None, out = None):
    """NF4 blocksize-64 dequant in quant_state.dtype; None for any other state so bitsandbytes takes over.
    out: a contiguous tensor of that dtype and size to decode into."""
    if not moe_triton_kernels_available(packed.device):
        return None
    if (getattr(quant_state, "quant_type", None) != "nf4" or quant_state.blocksize != 64
            or quant_state.code.numel() != 16):
        return None
    shape = tuple(out_shape) if out_shape is not None else tuple(quant_state.shape)
    numel = 1
    for s in shape:
        numel *= s
    q = packed.contiguous().reshape(-1)
    if q.dtype != torch.uint8:
        q = q.view(torch.uint8)
    n_bytes = q.numel()
    if numel != 2 * n_bytes:
        return None
    device = packed.device
    if out is not None and (
        out.numel() != numel or out.dtype != quant_state.dtype or out.device != device or not out.is_contiguous()
    ):
        return None
    code = quant_state.code
    absmax = quant_state.absmax
    nested = bool(quant_state.nested)
    if nested:
        s2 = quant_state.state2
        code2, absmax2 = s2.code, s2.absmax
        offset = quant_state.offset
        if not isinstance(offset, torch.Tensor):   # older bitsandbytes kept a python float
            offset = torch.tensor(float(offset), dtype = torch.float32, device = device)
        offset = offset.reshape(1)
        if not _on_device(device, code, absmax, code2, absmax2, offset):
            return None
    else:
        if not _on_device(device, code, absmax):
            return None
        code2 = absmax2 = offset = absmax   # unused pointers, must still be valid
    if code.dtype != torch.float32:
        code = code.float()
    if nested and code2.dtype != torch.float32:
        code2 = code2.float()
    BLOCK = 1024
    try:
        triton, kernel, _, _, _ = _get_kernels()
        out = torch.empty(numel, dtype = quant_state.dtype, device = device) if out is None else out.view(-1)
        with _launch_device(device):
            kernel[(triton.cdiv(n_bytes, BLOCK),)](
                q, out, code, absmax, code2, absmax2, offset, n_bytes,
                NESTED = nested, BLOCKSIZE2 = (quant_state.state2.blocksize if nested else 1),
                BLOCK = BLOCK, LONG_INDEXING = 2 * n_bytes + 2 * BLOCK > 2**31, num_warps = 4,
                enable_fp_fusion = False,
            )
    except Exception as exc:
        _disable("nf4_dequant_triton", exc)
        return None
    return out.view(shape)


def _round_product(w, y) -> bool:
    """Eager w * y rounds each product when the promoted dtype is narrower than fp32."""
    return torch.promote_types(w.dtype, y.dtype) != torch.float32


class _WeightedUnpermute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, sorted_indices, w_perm, num_tokens, top_k, out_dtype, inv = None):
        triton, _, fwd, _, _ = _get_kernels()
        H = y.shape[1]
        if inv is None:
            inv = torch.empty_like(sorted_indices)
            inv.scatter_(0, sorted_indices, torch.arange(sorted_indices.numel(), device = y.device, dtype = sorted_indices.dtype))
        out = torch.empty((num_tokens, H), device = y.device, dtype = out_dtype or y.dtype)
        BLOCK_T, BLOCK_H = 8, 512
        with _launch_device(y.device):
            fwd[(triton.cdiv(num_tokens, BLOCK_T), triton.cdiv(H, BLOCK_H))](
                y, inv, w_perm, out, num_tokens, H, top_k, BLOCK_T, BLOCK_H,
                ROUND_PRODUCT = _round_product(w_perm, y), num_warps = 4, enable_fp_fusion = False,
            )
        # Save y only for the routing-weight grad; the gate-grad path detaches w so Y is not pinned.
        ctx.needs_w = w_perm.requires_grad
        ctx.save_for_backward(*((y, sorted_indices, w_perm) if ctx.needs_w else (sorted_indices, w_perm)))
        ctx.y_meta = (y.shape, y.dtype, y.device)
        ctx.top_k = top_k
        ctx.round_product = _round_product(w_perm, y)
        return out

    @staticmethod
    def backward(ctx, dout):
        if ctx.needs_w:
            y, sorted_indices, w_perm = ctx.saved_tensors
        else:
            y = None
            sorted_indices, w_perm = ctx.saved_tensors
        (T, H), y_dtype, y_device = ctx.y_meta
        top_k = ctx.top_k
        dout = dout.contiguous()
        # Backward kernels compile lazily here, outside the forward's fallback. create_graph=True (grad mode on in
        # backward) needs the differentiable eager replay: the raw kernels' outputs carry no graph.
        if not torch.is_grad_enabled() and moe_triton_kernels_available(dout.device):
            try:
                triton, _, _, bwd_dy, bwd_dw = _get_kernels()
                BLOCK_T, BLOCK_H = 16, 512
                dy = torch.empty((T, H), dtype = y_dtype, device = y_device)
                dw = None
                with _launch_device(y_device):
                    bwd_dy[(triton.cdiv(T, BLOCK_T), triton.cdiv(H, BLOCK_H))](
                        dout, sorted_indices, w_perm, dy, T, H, top_k, BLOCK_T, BLOCK_H,
                        num_warps = 4, enable_fp_fusion = False)
                    if ctx.needs_w:
                        dw32 = torch.empty((T,), device = y_device, dtype = torch.float32)
                        bwd_dw[(T,)](y, dout, sorted_indices, dw32, H, top_k, 1024,
                                     ROUND_PRODUCT = ctx.round_product, enable_fp_fusion = False)
                        dw = dw32.to(w_perm.dtype)
                return dy, None, dw, None, None, None, None
            except Exception as exc:
                _disable("weighted_unpermute backward", exc)
        return _weighted_unpermute_backward_eager(ctx, dout, y, sorted_indices, w_perm, y_dtype, top_k) + (None,)


def _weighted_unpermute_backward_eager(ctx, dout, y, sorted_indices, w_perm, y_dtype, top_k):
    token_rows = dout.float().index_select(0, torch.div(sorted_indices, top_k, rounding_mode = "floor"))
    dy = (token_rows * w_perm.float().unsqueeze(-1)).to(y_dtype)
    dw = None
    if ctx.needs_w:
        dw = (y.float() * token_rows).sum(-1).to(w_perm.dtype)
    return dy, None, dw, None, None, None


def weighted_unpermute(permuted_output, sorted_indices, permuted_weights, num_tokens, top_k, out_dtype = None, inv = None):
    """out[t] = sum_k w[i] * y[i] over token t's slots, fp32 accumulate; None if Triton is unavailable."""
    if not moe_triton_kernels_available(permuted_output.device):
        return None
    if permuted_output.dim() != 2 or sorted_indices.numel() != permuted_output.shape[0]:
        return None
    # Odd hidden sizes are not bit-identical to eager (H == 1 reduces in warp-tree order; odd H with top_k 5/6); no MoE uses one.
    if permuted_output.shape[1] % 2 == 1:
        return None
    if inv is not None and (inv.numel() != sorted_indices.numel() or inv.device != permuted_output.device):
        inv = None
    try:
        return _WeightedUnpermute.apply(
            permuted_output.contiguous(), sorted_indices.contiguous(),
            permuted_weights.reshape(-1).contiguous(), int(num_tokens), int(top_k), out_dtype,
            inv.contiguous() if inv is not None else None,
        )
    except Exception as exc:
        _disable("weighted_unpermute", exc)
        return None
