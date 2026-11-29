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

"""Unsloth's NF4 kernels for vLLM's bitsandbytes 4-bit linear layers.

vllm-bnb-plugin (and vLLM <= 0.27's in-tree bitsandbytes) runs every shard of a 4-bit linear through
bitsandbytes.matmul_4bit, which at decode sizes ends in bitsandbytes' fused gemm_4bit kernels. On A100 those
reach a small fraction of HBM bandwidth: a Qwen3-1.7B QLoRA GRPO step spent 37% of its time in them. Here the
same per-shard loop takes Unsloth's NF4 GEMV or Unsloth's NF4 dequantize plus a cuBLAS GEMM where they were
faster for that shard shape and row count; everything else stays on bitsandbytes.

The loop runs inside vllm::unsloth_apply_nf4, a custom op with a fake implementation, like the plugin's
vllm::apply_bnb_4bit: vLLM's torch.compile keeps it opaque and its CUDA graphs capture the kernels it launches
for each captured batch size. UNSLOTH_VLLM_NF4_KERNELS=0 keeps bitsandbytes everywhere (the op then runs the
plugin's loop, bit for bit); =1 takes the A100 routing on any CUDA GPU.
"""

import os

import torch

__all__ = ["apply_nf4", "STATS"]

_GEMV, _GEMV_WIDE, _DEQUANT = 1, 2, 3


def _gemv_k_waste(K):
    # Share of the GEMV's K tiles (BLOCK_K = min(2048, next power of 2)) that is padding.
    block_k = max(64, min(2048, 1 << (K - 1).bit_length()))
    return 1 - K / (-(-K // block_k) * block_k)


def _a100_route(N, K, M):
    """_GEMV, _GEMV_WIDE (all rows in one program), _DEQUANT or None (bitsandbytes) for an N x K shard at M rows.
    Colab A100 40GB, CUDA graph replay of 16 copies of each shard, 32 shapes of 0.6B to 14B dense models, 1 to 64
    rows: every (shape, rows) this picks was as fast as bitsandbytes or faster (median 0.74x to 0.83x of its time
    at 2 to 64 rows). The GEMV loses where its K tiles are a quarter padding or more (K = 2560), at one row
    on large weights, and from 5 rows on the wide gate / up shards; dequantize + GEMM loses on large weights."""
    waste = _gemv_k_waste(K)
    if M == 1:
        if (waste == 0 and N * K <= 26_000_000) or (waste <= 0.13 and N * K <= 13_000_000):
            return _GEMV
        return None
    if M <= 4:
        # Dequantize + GEMM writes and reads a 16-bit copy of the weight: slower than bitsandbytes this small.
        return _GEMV if waste <= 0.25 else None
    if M <= 8 and N < 6144 and waste <= 0.25:
        # Odd rows would run one row per program in groups; wider shards prefer one pass over the weight.
        return _GEMV_WIDE if (M % 2 or N >= 3072) else _GEMV
    if M <= 64 and N * K <= 13_000_000:
        return _DEQUANT
    return None


_ARCH_ROUTES = {(8, 0): _a100_route}
_FORCE_ARCH = (8, 0)
# Calls per kernel, counted in eager Python (CUDA graph captures count once, replays do not).
STATS = {"gemv": 0, "dequant": 0, "bnb": 0}

_OP = None
# Why vllm::unsloth_apply_nf4 could not be registered (the plugin's op runs instead).
_OP_ERROR = None
_KERNELS = None
_DEVICE_ROUTES = {}
_SHAPE_ROUTES = {}


def _reset():
    """Forget the per-device routes (tests flip UNSLOTH_VLLM_NF4_KERNELS)."""
    _DEVICE_ROUTES.clear()
    _SHAPE_ROUTES.clear()


def _env():
    return os.environ.get("UNSLOTH_VLLM_NF4_KERNELS", "auto")


def _load_kernels():
    """Unsloth's NF4 GEMV and dequantize, or False when they are unavailable (no unsloth, no Triton, ROCm)."""
    global _KERNELS
    if _KERNELS is None:
        try:
            if torch.version.hip is not None:
                raise ImportError("ROCm")
            import inspect
            from unsloth.kernels.nf4_gemv import gemv_nf4, gemv_nf4_rows
            from unsloth.kernels import utils as _utils
            # An older unsloth beside this zoo: its GEMV lacks the arguments used here.
            if "max_rows" not in inspect.signature(gemv_nf4_rows).parameters or "out" not in inspect.signature(
                gemv_nf4
            ).parameters:
                raise ImportError("unsloth's NF4 GEMV is too old")
            _KERNELS = (gemv_nf4, gemv_nf4_rows, _utils.fast_dequantize, _utils._unpack_quant_state)
        except Exception:
            _KERNELS = False
    return _KERNELS


def _route(device):
    """The shape router for this device, or None to keep bitsandbytes."""
    index = device.index
    route = _DEVICE_ROUTES.get(index, 0)
    if route == 0:
        route = None
        env = _env()
        if env != "0" and device.type == "cuda" and _load_kernels():
            try:
                arch = torch.cuda.get_device_capability(device)
            except Exception:
                arch = None
            route = _ARCH_ROUTES.get(_FORCE_ARCH if env == "1" else arch)
        _DEVICE_ROUTES[index] = route
    return route


def _shard_ok(qs, W, x, unpack):
    absmax, shape, dtype, blocksize, code, code2, absmax2, offset, blocksize2 = unpack(qs)
    return (
        getattr(qs, "quant_type", None) == "nf4"
        and dtype == x.dtype
        and len(shape) == 2
        and int(shape[1]) == x.shape[1]
        and int(shape[1]) % int(blocksize) == 0
        and W.numel() * 2 == int(shape[0]) * int(shape[1])
        # int32 element offsets in the kernels: no dense shard comes near this.
        and int(shape[0]) * int(shape[1]) < 2**31
        and W.device == x.device
        and all(t is None or t.device == x.device for t in (absmax, code, code2, absmax2))
    )


def _run_kernel(kind, kernels, x, W, qs, view, M, size):
    """One shard straight into its columns of out (row stride = all shards): no copy kernel per shard."""
    gemv_nf4, gemv_nf4_rows, fast_dequantize, unpack = kernels
    if kind == _DEQUANT:
        torch.mm(x, fast_dequantize(W, qs).t(), out = view)
        STATS["dequant"] += 1
        return
    absmax, shape, dtype, blocksize, code, code2, absmax2, offset, blocksize2 = unpack(qs)
    if M == 1:
        gemv_nf4(
            x.view(1, 1, -1), W, absmax, code2, absmax2, offset, code, blocksize, blocksize2, shape, dtype,
            out = view.view(1, 1, size),
        )
    else:
        gemv_nf4_rows(
            x.view(M, 1, -1), W, absmax, code2, absmax2, offset, code, blocksize, blocksize2, shape,
            view.unsqueeze(1), max_rows = M if kind == _GEMV_WIDE else None,
        )
    STATS["gemv"] += 1


def _apply_nf4(x: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor) -> None:
    from bitsandbytes import matmul_4bit

    quant_states = weight.bnb_quant_state
    M = x.shape[0]
    route = _route(x.device) if x.is_cuda else None
    kernels = _KERNELS if route is not None else None
    if kernels:
        unpack = kernels[3]
        if x.dtype not in (torch.float16, torch.bfloat16) or not x.is_contiguous() or M > 64:
            kernels = None
    current = 0
    for i in range(len(quant_states)):
        qs = quant_states[i]
        size = int(qs.shape[0])
        W = weight[offsets[i] : offsets[i + 1]]
        kind = None
        if kernels:
            key = (x.device.index, size, x.shape[1], M)
            kind = _SHAPE_ROUTES.get(key, 0)
            if kind == 0:
                kind = _SHAPE_ROUTES[key] = route(size, x.shape[1], M)
            if kind is not None and not _shard_ok(qs, W, x, unpack):
                kind = None
        if kind is not None:
            try:
                _run_kernel(kind, kernels, x, W, qs, out[:, current : current + size], M, size)
            except Exception as error:
                if isinstance(error, torch.cuda.OutOfMemoryError):
                    raise
                # A kernel that cannot launch here: bitsandbytes for the rest of this process on this device.
                _DEVICE_ROUTES[x.device.index] = None
                kernels = None
                kind = None
                print(f"Unsloth: vLLM 4-bit layers keep bitsandbytes ({type(error).__name__}: {error})")
        if kind is None:
            out[:, current : current + size] = matmul_4bit(x, W.t(), qs)
            STATS["bnb"] += 1
        current += size


def _apply_nf4_fake(x: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor) -> None:
    return None


def apply_nf4():
    """torch.ops.vllm.unsloth_apply_nf4 (x, weight, offsets, out), registered on first use; None when vLLM cannot
    register custom ops (the caller keeps vllm::apply_bnb_4bit). Registered whatever UNSLOTH_VLLM_NF4_KERNELS says:
    vLLM's compile cache does not key on it, so a graph traced with the op must find it in every later process; the
    switch acts inside the op. Queries no GPU: the route is picked per device on the op's first real call."""
    global _OP, _OP_ERROR
    if _OP is None:
        try:
            if not hasattr(torch.ops.vllm, "unsloth_apply_nf4"):
                try:
                    from vllm.utils.torch_utils import direct_register_custom_op
                except ImportError:
                    from vllm.utils import direct_register_custom_op
                direct_register_custom_op(
                    op_name = "unsloth_apply_nf4",
                    op_func = _apply_nf4,
                    mutates_args = ["out"],
                    fake_impl = _apply_nf4_fake,
                )
            _OP = torch.ops.vllm.unsloth_apply_nf4
        except Exception as error:
            _OP, _OP_ERROR = False, f"{type(error).__name__}: {error}"
    return _OP or None
