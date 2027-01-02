# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Kimi-K3 compressed-tensors MXFP4 MoE experts kept as packed stacks."""

import os
import weakref
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mxfp4_dequant import Mxfp4ExpertParam, is_mxfp4_expert_param, mxfp4_dequantize
from .mxfp4_gemm import _gemv_rows, mxfp4_gemm_available, mxfp4_grouped_gemv_available, mxfp4_grouped_matmul
from .rocm_build import is_rocm_torch
from .rocm_expert_tiles import KERNEL_MAX_ROWS
from unsloth_zoo.out_of_memory import out_of_memory_errors

try:
    # Bit-identical to the eager combine; returns None off CUDA or without Triton.
    from unsloth_zoo.temporary_patches.moe_triton_kernels import weighted_unpermute as _weighted_unpermute
except Exception:
    _weighted_unpermute = None

__all__ = [
    "Mxfp4StackedExperts",
    "dense_expert_modules",
    "mxfp4_grouped_linear",
    "stack_packed_experts",
]

_DEFAULT_CHUNK_BYTES = 1 << 31


def _chunk_bytes():
    try:
        return max(1, int(os.environ.get("UNSLOTH_MXFP4_EXPERT_CHUNK_MB", "")) << 20)
    except ValueError:
        return _DEFAULT_CHUNK_BYTES


def _expert_bytes(param, dtype):
    E, K, N = param._original_shape
    return K * N * torch.empty((), dtype = dtype).element_size()


def _packed_rows_cols(param):
    """(N, K) of the packed (E, N, K) rows, whatever the logical orientation."""
    dims = getattr(param, "packed_dims", None)
    if dims is not None:
        _, N, K = dims()
        return N, K
    E, A, B = param._original_shape
    return (B, A) if param.mxfp4_transposed else (A, B)


def _experts_per_chunk(param, dtype, budget = None):
    per_expert = _expert_bytes(param, dtype)
    return max(1, min(param._original_shape[0], (_chunk_bytes() if budget is None else budget) // per_expert))


# Per GPU: [chunk bytes, calls left before a full-budget retry, smallest failed chunk bytes].
_CHUNK_BUDGET = {}
_CHUNK_RETRY_CALLS = 1024


def _grouped_mm(inputs, weight, offsets, addend = None):
    """addend: a tensor of the product's shape, added to it before the result is rounded."""
    if addend is not None:
        from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg, moe_utils as mu
        M, (E, K, N) = inputs.shape[0], weight.shape
        if M and inputs.is_cuda and not torch.compiler.is_compiling() and mg.triton_grouped_available(inputs.device) \
                and mu._triton_grouped_mm_rows_ok(inputs.device, M, E, K, N):  # else torch's own product is faster
            out = inputs.new_empty((M, N))
            return mg.grouped_gemm(
                inputs, weight, offsets, inputs.dtype, b_trans = False, num_experts = E, out = out,
                config = mg.generic_gemm_config(M, E, N, K, inputs.device, inputs.dtype), backend = "triton", ends = True,
                acc_in = True, acc_src = addend.contiguous(),
            )
        if inputs.device.type == "cpu":
            out, start = inputs.new_empty((M, N)), 0
            with torch.autocast("cpu", enabled = False):
                for e, end in enumerate(offsets.tolist()):
                    out[start:end] = (inputs[start:end].float() @ weight[e].float()).add_(addend[start:end])
                    start = end
            return out
        return _grouped_mm(inputs, weight, offsets).add_(addend)
    # Imported late: moe_utils imports this package's mxfp4_dequant at module load.
    from unsloth_zoo.temporary_patches.moe_utils import _grouped_mm_with_backward_fix
    return _grouped_mm_with_backward_fix(inputs, weight, offsets)


def _add_after(out, addend):
    return out if addend is None else out.add_(addend)


def _dequantize_chunk(param, start, end, dtype, transpose, counts):
    if hasattr(param, "dequantize_experts"):  # NVFP4 / MXFP8 stacks (packed_experts.py)
        from unsloth_zoo.packed_experts import PACKED_EXPERT_STATS
        if not torch.compiler.is_compiling():
            PACKED_EXPERT_STATS["chunks"] += 1
        # Contiguous rows used transposed: same GEMM layout as 16-bit path, agreeing bitwise.
        rows = param.dequantize_experts(start, end, dtype, False, counts[start:end])
        return rows.transpose(-2, -1) if transpose else rows
    scales = param.mxfp4_scales
    if scales.device != param.device:
        scales = param.mxfp4_scales = scales.to(param.device)
    return mxfp4_dequantize(
        param.data[start:end], scales[start:end], dtype = dtype, transpose = transpose,
        token_counts = counts[start:end],
    )


def _active_dequant_enabled():
    return os.environ.get("UNSLOTH_MOE_SELECTIVE_DEQUANT", "auto").strip() != "0"


ACTIVE_DEQUANT_STATS = {"calls": 0, "experts_dequantized": 0, "experts_total": 0}


def _active_experts(counts, rows):
    """Sync-free: routed ids sort first; at most `rows` experts are routed, so `[:rows]` holds them all."""
    E = counts.shape[0]
    unrouted_last = (counts == 0).to(torch.int64) * E + torch.arange(E, device = counts.device)
    experts = torch.argsort(unrouted_last)[:rows]
    sub_counts = counts.index_select(0, experts)
    return experts, sub_counts


def _dequantize_experts_by_id(param, experts, dtype, transpose, sub_counts):
    if hasattr(param, "dequantize_experts"):
        from unsloth_zoo.packed_experts import PACKED_EXPERT_STATS
        if not torch.compiler.is_compiling():
            PACKED_EXPERT_STATS["chunks"] += 1
        rows = param.dequantize_experts_by_id(experts, dtype, False, sub_counts)
        return rows.transpose(-2, -1) if transpose else rows
    scales = _scales(param)
    return mxfp4_dequantize(
        param.data.index_select(0, experts), scales.index_select(0, experts), dtype = dtype, transpose = transpose,
        token_counts = sub_counts,
    )


def _packed_expert_bytes(param):
    E = param._original_shape[0]
    nbytes = getattr(param, "nbytes_packed", None)
    if nbytes is not None:
        return nbytes() / E
    scales = param.mxfp4_scales
    return (param.data.numel() * param.data.element_size() + scales.numel() * scales.element_size()) / E


def _active_grouped_mm(inputs, param, counts, dtype, transpose, out_dim, budget = None, addend = None):
    """Decode only the M routed experts, or None; an OOM lowers the learned budget so later calls skip it."""
    M = inputs.shape[0]
    E = param._original_shape[0]
    if not (0 < M < E and _active_dequant_enabled()):
        return None
    if hasattr(param, "dequantize_experts") and not hasattr(param, "dequantize_experts_by_id"):
        return None
    dense = _expert_bytes(param, dtype)
    packed = _packed_expert_bytes(param)
    if 8 * M * (dense + packed) > 7 * E * dense:
        return None
    if M * (dense + packed) > (_chunk_bytes() if budget is None else budget):
        return None
    try:
        experts, sub_counts = _active_experts(counts, M)
        ends = torch.cumsum(sub_counts, 0, dtype = torch.int32)
        weight = _dequantize_experts_by_id(param, experts, dtype, transpose, sub_counts)
        if _no_host_sync(inputs.device) and not _grouped_mm_capture_safe(inputs, weight):
            out = _add_after(_masked_grouped_mm(inputs, weight, ends, 0, inputs.new_zeros((M, out_dim))), addend)
        else:
            out = _grouped_mm(inputs, weight, ends, addend)
    except out_of_memory_errors():
        if _tracing_or_capturing(inputs.device):
            raise
        _CHUNK_BUDGET[inputs.device.index] = [max(1, M // 2) * dense, _CHUNK_RETRY_CALLS, M * dense]
        return None
    if not torch.compiler.is_compiling():
        ACTIVE_DEQUANT_STATS["calls"] += 1
        ACTIVE_DEQUANT_STATS["experts_dequantized"] += M
        ACTIVE_DEQUANT_STATS["experts_total"] += E
    return out


def _chunk_budget(device):
    state = _CHUNK_BUDGET.get(device.index)
    if state is None:
        return None
    state[1] -= 1
    if state[1] <= 0:
        _CHUNK_BUDGET.pop(device.index, None)
        return None
    return state


class _HostEnds:
    """One layer's host expert ends, reused only for identical `counts`; held weakly so offload hooks can free it."""

    __slots__ = ("counts", "ends")

    def __init__(self, counts):
        self.counts = weakref.ref(counts)
        self.ends = None

    def adopt(self, counts):
        self.counts = weakref.ref(counts)
        return self

    def read(self, counts):
        if counts is not self.counts():
            return torch.cumsum(counts, 0).tolist()
        if self.ends is None:
            self.ends = torch.cumsum(counts, 0).tolist()
        return self.ends


def _read_host_ends(counts, host_ends):
    return torch.cumsum(counts, 0).tolist() if host_ends is None else host_ends.read(counts)


def _chunked_grouped_mm(inputs, param, counts, ends, dtype, transpose, host_ends = None, addend = None):
    """addend: a tensor of the product's shape, added to it before the result is rounded."""
    E = param._original_shape[0] if ends is None else len(ends)
    rows, cols = _packed_rows_cols(param)
    out_dim = rows if transpose else cols
    out = None   # allocated on the first multi-chunk write
    device = inputs.device
    adaptive = device.type == "cuda"
    state = _chunk_budget(device) if adaptive else None
    budget = None if state is None else state[0]
    if state is not None and _expert_bytes(param, dtype) >= state[2] and _fused_fallback_ok(inputs, param):
        # One expert of this size or less already failed to allocate: skip straight to the fused kernel.
        del out
        return mxfp4_grouped_matmul(inputs, param.data, _scales(param), counts, trans = not transpose, addend = addend)
    if adaptive and ends is None:
        result = _active_grouped_mm(inputs, param, counts, dtype, transpose, out_dim, budget, addend)
        if result is not None:
            return result
        state = _CHUNK_BUDGET.get(device.index)
        budget = None if state is None else state[0]
    step = _experts_per_chunk(param, dtype, budget)
    ends_device = None
    active = None
    if not adaptive and inputs.shape[0] and not _no_host_sync(device):
        # Off CUDA the offsets cost no device sync: skip experts that got no rows.
        if ends is None:
            ends = _read_host_ends(counts, host_ends)
        active = [end > (ends[e - 1] if e else 0) for e, end in enumerate(ends)]
    first = 0
    while first < E:
        if active is not None:
            while first < E and not active[first]:
                first += 1
            if first == E:
                break
            last = first + 1
            while last < E and last - first < step and active[last]:
                last += 1
        else:
            last = min(E, first + step)
        if ends is None and (first > 0 or last < E):
            if _no_host_sync(device):
                # A CUDA graph capture (or a decode step planned for one) cannot read the offsets on the host.
                return _chunked_grouped_mm_on_device(inputs, param, counts, dtype, transpose, step, out_dim, addend)
            ends = _read_host_ends(counts, host_ends)
        if ends is None:
            # One chunk covers every expert and every row: no host offsets needed.
            if inputs.shape[0] == 0:
                return inputs.new_empty((0, out_dim))
            ends_device = torch.cumsum(counts, 0, dtype = torch.int32)
            try:
                weight = _dequantize_chunk(param, 0, E, dtype, transpose, counts)
                if _no_host_sync(device) and not _grouped_mm_capture_safe(inputs, weight):
                    out = _masked_grouped_mm(inputs, weight, ends_device, 0, inputs.new_zeros((inputs.shape[0], out_dim)))
                    return _add_after(out, addend)
                return _grouped_mm(inputs, weight, ends_device, addend)
            except out_of_memory_errors():
                if not adaptive:
                    raise
                weight = None
            if E == 1:
                # One expert cannot be split; the fused kernel never builds its 16-bit copy.
                if not _fused_fallback_ok(inputs, param):
                    raise torch.cuda.OutOfMemoryError(
                        f"Unsloth: one dequantized MXFP4 expert ({_expert_bytes(param, dtype)} bytes) does not fit"
                    )
                _CHUNK_BUDGET[device.index] = [0, _CHUNK_RETRY_CALLS, _expert_bytes(param, dtype)]
                return mxfp4_grouped_matmul(inputs, param.data, _scales(param), counts, trans = not transpose, addend = addend)
            step = max(1, E // 2)
            _CHUNK_BUDGET[device.index] = [step * _expert_bytes(param, dtype), _CHUNK_RETRY_CALLS,
                                           E * _expert_bytes(param, dtype)]
            continue
        row_start = ends[first - 1] if first > 0 else 0
        row_end = ends[last - 1]
        if row_end == row_start:
            first = last
            continue
        if ends_device is None:
            ends_device = torch.cumsum(counts, 0, dtype = torch.int32)
        offsets = ends_device[first:last] - row_start
        if out is None and (row_start > 0 or row_end < inputs.shape[0]):
            out = inputs.new_empty((inputs.shape[0], out_dim))
        try:
            weight = _dequantize_chunk(param, first, last, dtype, transpose, counts)
            result = _grouped_mm(
                inputs[row_start:row_end], weight, offsets, None if addend is None else addend[row_start:row_end],
            )
            if out is None:
                # One window holds every row, so its GEMM output is the result.
                return result
            out[row_start:row_end] = result
            del result
        except out_of_memory_errors():
            if not adaptive:
                raise
            weight = None
        if weight is None:
            # Halve a chunk that does not fit and keep that size; below one expert, use the fused kernel.
            failed = step * _expert_bytes(param, dtype)
            if step > 1:
                step //= 2
                _CHUNK_BUDGET[device.index] = [step * _expert_bytes(param, dtype), _CHUNK_RETRY_CALLS, failed]
                continue
            if not _fused_fallback_ok(inputs, param):
                raise torch.cuda.OutOfMemoryError(
                    f"Unsloth: one dequantized MXFP4 expert ({_expert_bytes(param, dtype)} bytes) does not fit"
                )
            _CHUNK_BUDGET[device.index] = [0, _CHUNK_RETRY_CALLS, failed]
            del out
            return mxfp4_grouped_matmul(inputs, param.data, _scales(param), counts, trans = not transpose, addend = addend)
        del weight
        first = last
    return out if out is not None else inputs.new_empty((inputs.shape[0], out_dim))


def _no_host_sync(device):
    """Also true in the eager warm-up of a planned capture: it must take the same kernels to validate bitwise."""
    if _tracing_or_capturing(device):
        return True
    try:
        from unsloth_zoo.decode_graph_state import in_graph_decode_step
    except Exception:
        return False
    return in_graph_decode_step()


# Capture-safety verdicts taken outside a capture, reused inside it.
_CAPTURE_SAFE = {}


def _grouped_mm_capture_safe(inputs, weight):
    """Whether the grouped GEMM reads no host offsets; a real capture never probes, it reuses the warm-up verdict."""
    if inputs.device.type != "cuda":
        return False
    key = (inputs.device.index, inputs.dtype, weight.dtype, tuple(inputs.shape), tuple(weight.shape),
           tuple(weight.stride()))
    if _tracing_or_capturing(inputs.device):
        return _CAPTURE_SAFE.get(key, False)
    try:
        from unsloth_zoo.temporary_patches import moe_utils
        safe = not moe_utils.grouped_mm_backend_reads_host_offsets(inputs, weight)
    except Exception:
        safe = False
    if len(_CAPTURE_SAFE) > 4096:
        _CAPTURE_SAFE.clear()
    _CAPTURE_SAFE[key] = safe
    return safe


def _masked_grouped_mm(inputs, weight, ends, first, out):
    """`weight` is (C, K, N) from expert `first`; `ends` are absolute, on device; `out` has other experts' rows."""
    row = torch.arange(inputs.shape[0], device = inputs.device, dtype = torch.int32)[:, None]
    for i in range(weight.shape[0]):
        e = first + i
        lo = ends[e - 1] if e > 0 else ends.new_zeros(())
        keep = (row >= lo) & (row < ends[e])
        out = torch.where(keep, inputs @ weight[i].to(inputs.dtype), out)
    return out


def _chunked_grouped_mm_on_device(inputs, param, counts, dtype, transpose, step, out_dim, addend = None):
    """Each chunk's GEMM runs over every row with absolute ends as offsets; only the chunk's own rows are kept."""
    E = param._original_shape[0]
    M = inputs.shape[0]
    if M == 0:
        return inputs.new_empty((0, out_dim))
    device = inputs.device
    capturing = _tracing_or_capturing(device)
    ends = torch.cumsum(counts, 0, dtype = torch.int32)
    row = torch.arange(M, device = device, dtype = torch.int32)[:, None]
    out = inputs.new_zeros((M, out_dim))
    first = 0
    while first < E:
        last = min(E, first + step)
        weight = part = None
        try:
            weight = _dequantize_chunk(param, first, last, dtype, transpose, counts)
            if not _grouped_mm_capture_safe(inputs, weight):
                out = _masked_grouped_mm(inputs, weight, ends, first, out)
            else:
                part = _grouped_mm(inputs, weight, ends[first:last].contiguous())
                if part.shape[0] < M:
                    # The per-expert loop fallback returns rows only through the chunk's last end.
                    part = torch.nn.functional.pad(part, (0, 0, 0, M - part.shape[0]))
                lo = ends[first - 1] if first > 0 else ends.new_zeros(())
                keep = (row >= lo) & (row < ends[last - 1])
                out = torch.where(keep, part, out)
        except out_of_memory_errors():
            if capturing:
                raise
            weight = part = None
            failed = step * _expert_bytes(param, dtype)
            if step == 1:
                if not _fused_fallback_ok(inputs, param):
                    raise
                if device.type == "cuda":
                    _CHUNK_BUDGET[device.index] = [0, _CHUNK_RETRY_CALLS, failed]
                return mxfp4_grouped_matmul(inputs, param.data, _scales(param), counts, trans = not transpose, addend = addend)
            step //= 2
            if device.type == "cuda":
                _CHUNK_BUDGET[device.index] = [step * _expert_bytes(param, dtype), _CHUNK_RETRY_CALLS, failed]
            continue
        del weight, part
        first = last
    return _add_after(out, addend)


def _fused_fallback_ok(inputs, param):
    # Below sm_80 the tile kernel is slow but needs only its output: still better than an OOM.
    return (
        is_mxfp4_expert_param(param)
        and mxfp4_grouped_gemv_available(inputs.device, inputs.dtype)
    )


def _fused(inputs, param, transpose = True):
    # `mxfp4_transposed` only names the logical shape: packed rows are the output features either way.
    if not (inputs.is_cuda and is_mxfp4_expert_param(param)):
        return False
    if (
        is_rocm_torch(torch) and inputs.shape[0] >= KERNEL_MAX_ROWS * param.shape[0]
        and os.environ.get("UNSLOTH_MXFP4_FUSED_GEMM", "auto") != "1" and not _tracing_or_capturing(inputs.device)
    ):
        return False
    if mxfp4_gemm_available(inputs.device, inputs.dtype):
        return True
    # On sm_75 only decode rows take the GEMV, except in compile or capture, where host offsets are unreadable.
    return (
        (_gemv_rows(inputs.shape[0], param.shape[0], transpose) or _tracing_or_capturing(inputs.device))
        and mxfp4_grouped_gemv_available(inputs.device, inputs.dtype)
    )


def _tracing_or_capturing(device = None):
    if torch.compiler.is_compiling():
        return True
    # A capture needs an initialized CUDA context.
    if not torch.cuda.is_initialized():
        return False
    if torch.cuda.is_current_stream_capturing():
        return True
    # The query only sees the current device; a split-device model may capture on another GPU.
    if device is None or device.type != "cuda" or device.index in (None, torch.cuda.current_device()):
        return False
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _scales(param):
    scales = param.mxfp4_scales
    if scales.device != param.device:
        scales = param.mxfp4_scales = scales.to(param.device)
    return scales


def _grouped(inputs, param, counts, ends, transpose, host_ends = None, addend = None):
    if _fused(inputs, param, transpose):
        return mxfp4_grouped_matmul(inputs, param.data, _scales(param), counts, trans = not transpose, addend = addend)
    return _chunked_grouped_mm(inputs, param, counts, ends, inputs.dtype, transpose, host_ends, addend)


class _Mxfp4GroupedLinear(torch.autograd.Function):

    @staticmethod
    def forward(ctx, inputs, param, counts, ends, host_ends = None, addend = None):
        ctx.param = param
        ctx.ends = ends
        ctx.host_ends = host_ends
        ctx.save_for_backward(counts)
        with torch.no_grad():
            return _grouped(inputs, param, counts, ends, True, host_ends, addend)

    @staticmethod
    def backward(ctx, grad_output):
        (counts,) = ctx.saved_tensors
        grad_input = None
        if ctx.needs_input_grad[0]:
            host_ends = None if ctx.host_ends is None else ctx.host_ends.adopt(counts)
            with torch.no_grad():
                grad_input = _grouped(grad_output.contiguous(), ctx.param, counts, ctx.ends, False, host_ends)
        return grad_input, None, None, None, None, grad_output if ctx.needs_input_grad[5] else None


def mxfp4_grouped_linear(inputs, param, counts, ends = None, host_ends = None, addend = None):
    """Grouped `inputs @ W_e` over expert-sorted rows; `ends` is the host cumsum of `counts`, or None.
    addend: a tensor of the product's shape, added to it before the result is rounded."""
    if not is_mxfp4_expert_param(param):
        offsets = torch.cumsum(counts, 0, dtype = torch.int32)
        out = _grouped_mm(inputs.contiguous(), param.to(inputs.dtype), offsets)
        return out if addend is None else out + addend
    inputs = inputs.contiguous()
    if not (torch.is_grad_enabled() and (inputs.requires_grad or (addend is not None and addend.requires_grad))):
        with torch.no_grad():
            return _grouped(inputs, param, counts, ends, True, host_ends, addend)
    return _Mxfp4GroupedLinear.apply(inputs, param, counts, ends, host_ends, addend)


def _lora_delta(experts, name, inputs, ends_device):
    from unsloth_zoo.temporary_patches.moe_utils import _apply_lora_grouped_mm, take_moe_lora_stash
    lora = take_moe_lora_stash(experts, name)
    if lora is None:
        return None
    # Use the rows' dtype: upcasting them to fp32 would save an fp32 copy for backward.
    dtype = inputs.dtype
    first, second, scaling = lora[0].to(dtype), lora[1].to(dtype), lora[2]
    return _apply_lora_grouped_mm(inputs, first, second, ends_device, scaling).to(dtype)


class _ExpertView:
    def __init__(self, experts, index):
        self.experts = experts
        self.index = index

    def _weight(self, param, dtype):
        if not is_mxfp4_expert_param(param):
            return param[self.index].t().to(dtype)
        start, end = self.index, self.index + 1
        return mxfp4_dequantize(
            param.data[start:end], param.mxfp4_scales.to(param.device)[start:end],
            dtype = dtype, transpose = False,
        )[0]

    def __call__(self, hidden_states):
        experts = self.experts
        dtype = hidden_states.dtype
        gate_up = F.linear(hidden_states, self._weight(experts.gate_up_proj, dtype))
        return F.linear(experts._activate(gate_up), self._weight(experts.down_proj, dtype))


def _stack_put_on_disk(blocks, scales):
    """(DiskRef of the blocks or None, the scales): offload_layers may have spilled either while loading."""
    if all(getattr(p, "_unsloth_disk", None) is None for p in (blocks, scales)):
        return None, scales.data
    from unsloth_zoo import block_swap_disk as disk

    blocks_ref, ref = disk.disk_ref(blocks), disk.disk_ref(scales)
    if ref is None:
        return blocks_ref, scales.data
    # Block swap reads only the blocks from disk and keeps the scales on the card.
    data, _owner = disk.read_bytes(ref.store, ref.offset, ref.nbytes)
    return blocks_ref, data.view(ref.dtype).view(ref.shape).to(scales.device, copy = True)


class Mxfp4StackedExperts(nn.Module):
    """One MoE layer's experts as packed stacks; forward follows DeepSeek `moe_infer`."""

    _unsloth_mxfp4_stacked_experts = True
    _unsloth_grouped_mm_format = True

    def __init__(self, num_experts, hidden_size, intermediate_size, act_fn, fused_gate_up_act,
                 dtype = torch.bfloat16, device = "meta"):
        super().__init__()
        if hidden_size % 32 or intermediate_size % 32:
            raise ValueError("Unsloth: MXFP4 expert dims must be multiples of 32")
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.act_fn = act_fn
        # Kimi's SiTU takes the concatenated [gate, up] and returns act(gate) * up itself.
        self.fused_gate_up_act = bool(fused_gate_up_act)
        self.mxfp4_dtype = dtype
        E, H, I = num_experts, hidden_size, intermediate_size

        def _raw(*shape):
            return nn.Parameter(torch.empty(shape, dtype = torch.uint8, device = device), requires_grad = False)

        self.gate_up_blocks = _raw(E, 2 * I, H // 32, 16)
        self.gate_up_scales = _raw(E, 2 * I, H // 32)
        self.down_blocks = _raw(E, H, I // 32, 16)
        self.down_scales = _raw(E, H, I // 32)

    def __len__(self):
        return self.num_experts

    def __getitem__(self, index):
        self.finalize()
        if index < 0:
            index += self.num_experts
        if not 0 <= index < self.num_experts:
            raise IndexError(index)
        return _ExpertView(self, index)

    def finalize(self):
        if "gate_up_blocks" not in self._parameters:
            return self
        for name in ("gate_up", "down"):
            if any(self._parameters[f"{name}_{kind}"].is_meta for kind in ("blocks", "scales")):
                raise RuntimeError(f"Unsloth: MXFP4 expert stack `{name}` was never loaded")
        stacks = []
        for name in ("gate_up", "down"):
            blocks, scales = (self._parameters[f"{name}_{kind}"] for kind in ("blocks", "scales"))
            stacks.append((name, blocks, *_stack_put_on_disk(blocks, scales)))
        # Nothing above changed the module, so a failed disk read leaves it whole.
        for name, blocks, disk_ref, scales in stacks:
            for kind in ("blocks", "scales"):
                del self._parameters[f"{name}_{kind}"]
            param = Mxfp4ExpertParam(blocks.data, mxfp4_scales = scales, mxfp4_dtype = self.mxfp4_dtype)
            if disk_ref is not None:
                param._unsloth_disk = disk_ref
            # Without this flag transformers' init pass would treat the stack as missing when finalized mid-load.
            if hasattr(blocks, "_is_hf_initialized"):
                param._is_hf_initialized = blocks._is_hf_initialized
            self.register_parameter(f"{name}_proj", param)
        return self

    def finalized_values(self, values):
        values = dict(values)
        for name in ("gate_up", "down"):
            if f"{name}_blocks" in values and f"{name}_scales" in values:
                blocks, scales = values.pop(f"{name}_blocks"), values.pop(f"{name}_scales")
                values[f"{name}_proj"] = Mxfp4ExpertParam(
                    blocks.data, mxfp4_scales = scales.data, mxfp4_dtype = self.mxfp4_dtype,
                )
        return values

    def finalize_packed(self):
        """`finalize` once all four raw tensors are loaded, else a no-op; expert parallel loading calls it per tensor."""
        raw = [self._parameters.get(f"{n}_{k}") for n in ("gate_up", "down") for k in ("blocks", "scales")]
        if any(p is None or p.is_meta for p in raw):
            return self
        return self.finalize()

    def _activate(self, gate_up):
        if self.fused_gate_up_act:
            return self.act_fn(gate_up)
        gate, up = gate_up.chunk(2, dim = -1)
        return self.act_fn(gate) * up

    def _product(self, name, rows, counts, ends, host_ends, ends_device):
        from unsloth_zoo.temporary_patches.moe_utils import _lora_joins_packed_base
        param = getattr(self, name)
        delta = _lora_delta(self, name, rows, ends_device)
        if delta is not None and _lora_joins_packed_base(rows):
            return mxfp4_grouped_linear(rows, param, counts, ends, host_ends, delta)
        out = mxfp4_grouped_linear(rows, param, counts, ends, host_ends)
        return out if delta is None else out + delta

    def forward(self, hidden_states, topk_idx, topk_weight):
        self.finalize()
        num_tokens, top_k = topk_idx.shape
        flat_idx = topk_idx.reshape(-1)
        order = torch.argsort(flat_idx, stable = True)
        rows = hidden_states[order // top_k]
        # scatter_add, not bincount: bincount reads max() back to the host, a sync per MoE layer.
        flat_idx = flat_idx.long()
        counts = torch.zeros(self.num_experts, dtype = torch.int64, device = flat_idx.device)
        counts.scatter_add_(0, flat_idx, torch.ones_like(flat_idx))
        ends_device = torch.cumsum(counts, 0, dtype = torch.int32)
        # Chunked experts read host offsets lazily, only when they need several chunks.
        ends = None
        if (
            os.environ.get("UNSLOTH_MXFP4_EAGER_HOST_ENDS", "0") == "1"
            and is_mxfp4_expert_param(self.gate_up_proj) and not _fused(rows, self.gate_up_proj)
        ):
            ends = ends_device.tolist()
        host_ends = None if ends is not None or torch.compiler.is_compiling() else _HostEnds(counts)

        gate_up = self._product("gate_up_proj", rows, counts, ends, host_ends, ends_device)
        hidden = self._activate(gate_up).to(rows.dtype)
        out = self._product("down_proj", hidden, counts, ends, host_ends, ends_device)

        # Avoids a [T, top_k, H] fp32 product.
        if _weighted_unpermute is not None and out.is_cuda and num_tokens > 0:
            combined = _weighted_unpermute(
                out, order, topk_weight.to(torch.float32).reshape(-1)[order], num_tokens, top_k,
                out_dtype = hidden_states.dtype,
            )
            if combined is not None:
                return combined
        unsorted = torch.empty_like(out)
        unsorted[order] = out
        weighted = unsorted.view(num_tokens, top_k, out.shape[-1]).to(torch.float32) * topk_weight.to(
            torch.float32
        ).unsqueeze(-1)
        return weighted.sum(dim = 1).to(hidden_states.dtype)

    def extra_repr(self):
        return (
            f"num_experts={self.num_experts}, hidden_size={self.hidden_size}, "
            f"intermediate_size={self.intermediate_size}, packed=mxfp4"
        )


def _dense_stack(param, dtype, device):
    if not is_mxfp4_expert_param(param):
        return param.detach().to(dtype).to(device)
    # Chunked into `device`: a whole bf16 stack per layer does not fit on the GPU.
    scales = param.mxfp4_scales
    if scales.device != param.device:
        scales = param.mxfp4_scales = scales.to(param.device)
    E, step, out = param.data.shape[0], _experts_per_chunk(param, dtype), None
    for start in range(0, E, step):
        end = min(E, start + step)
        piece = mxfp4_dequantize(
            param.data[start:end], scales[start:end], dtype = dtype, transpose = param.mxfp4_transposed,
        )
        if out is None:
            out = torch.empty((E, *piece.shape[1:]), dtype = dtype, device = device)
        out[start:end].copy_(piece)
    return out


def dense_expert_modules(experts, device = "cpu"):
    """Per-expert ``w1`` / ``w2`` / ``w3`` Linears, so a full save writes keys the remote code reloads."""
    experts.finalize()
    dtype = experts.mxfp4_dtype
    I = experts.intermediate_size
    gate_up = _dense_stack(experts.gate_up_proj, dtype, device)
    down = _dense_stack(experts.down_proj, dtype, device)
    out = nn.ModuleList()
    for e in range(experts.num_experts):
        expert = nn.Module()
        for proj, weight in (("w1", gate_up[e, :, :I]), ("w3", gate_up[e, :, I:]), ("w2", down[e])):
            linear = nn.Linear(weight.shape[0], weight.shape[1], bias = False, device = "meta")
            linear.weight = nn.Parameter(weight.t().contiguous(), requires_grad = False)
            setattr(expert, proj, linear)
        out.append(expert)
    return out


def stack_packed_experts(per_expert_lists, blocks = True):
    """Per-projection lists of E (out, n) uint8 -> (E, sum(out), n); `blocks` reshapes to (..., in / 32, 16)."""
    stacks = [torch.stack(list(tensors), dim = 0) for tensors in per_expert_lists]
    stacked = stacks[0] if len(stacks) == 1 else torch.cat(stacks, dim = 1)
    if blocks:
        stacked = stacked.reshape(*stacked.shape[:2], -1, 16)
    return stacked.contiguous()
