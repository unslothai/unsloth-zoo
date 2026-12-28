# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Unsloth's NF4 kernels for vLLM's bitsandbytes 4-bit layers, in a custom op that torch.compile keeps opaque."""

import os
import re
import sys

import torch

from unsloth_zoo.rocm_build import is_rocm_torch

__all__ = ["apply_nf4", "serves_without_bitsandbytes", "STATS"]

_GEMV, _GEMV_WIDE, _DEQUANT, _ONE_LAUNCH = 1, 2, 3, 4


def _gemv_k_waste(K):
    block_k = max(64, min(2048, 1 << (K - 1).bit_length()))
    return 1 - K / (-(-K // block_k) * block_k)


def _a100_route(N, K, M):
    """_GEMV, _GEMV_WIDE, _DEQUANT or None (bitsandbytes) for an N x K shard at M rows; thresholds measured on A100."""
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


def _one_launch_route(N, K, M):
    return _ONE_LAUNCH if M <= 32 and _base_linear() else None


def _rtx_40_route(N, K, M):
    # Two rows are 5% slower on an RTX 4060 Ti, three are not timed.
    return None if M in (2, 3) else _one_launch_route(N, K, M)


def _l4_route(N, K, M):
    # One and two rows are 1% and 3% slower, three are not timed.
    return _one_launch_route(N, K, M) if M >= 4 else None


def _card_route(name, arch):
    if name in _CARD_ROUTES:
        return _CARD_ROUTES[name]
    if name == "Tesla T4" or name.startswith("NVIDIA GeForce RTX 50"):
        return _one_launch_route
    return _GEFORCE_RTX_ROUTES.get(arch) if name.startswith("NVIDIA GeForce RTX") else None


_ARCH_ROUTES = {(8, 0): _a100_route}
_GEFORCE_RTX_ROUTES = {(8, 6): _one_launch_route, (8, 9): _rtx_40_route}
_FORCE_ARCH = (8, 0)
_CARD_ROUTES = {
    # These two also gain at 2 rows, which _rtx_40_route leaves to bitsandbytes.
    "NVIDIA GeForce RTX 4080": _one_launch_route, "NVIDIA GeForce RTX 4090": _one_launch_route,
    "NVIDIA A10": _one_launch_route, "NVIDIA L4": _l4_route,
}
# Whole GRPO steps were timed without the package on the T4, A100 40GB and RTX 5060 Ti; elsewhere only with it.
_WITHOUT_PACKAGE = re.compile(r"Tesla T4$|NVIDIA (GeForce RTX [345]0\d\d\b|A100\b|A10$|L4$)")
# Calls per kernel, counted in eager Python (CUDA graph captures count once, replays do not).
STATS = {"gemv": 0, "dequant": 0, "one_launch": 0, "bnb": 0}

_OP = None
_OP_ERROR = None
_KERNELS = None
_BASE_LINEAR = None
_DEVICE_ROUTES = {}
_SHAPE_ROUTES = {}


def _reset():
    _DEVICE_ROUTES.clear()
    _SHAPE_ROUTES.clear()


def _env():
    # Same words as UNSLOTH_VLLM_REPLAYSSM: off -> "0", on -> "1" (force).
    env = os.environ.get("UNSLOTH_VLLM_NF4_KERNELS", "auto").strip().lower()
    if env in ("0", "false", "no", "off"):
        return "0"
    if env in ("1", "true", "yes", "on"):
        return "1"
    return env


def _load_kernels():
    global _KERNELS
    if _KERNELS is None:
        try:
            if is_rocm_torch(torch):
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


def _base_linear():
    global _BASE_LINEAR
    if _BASE_LINEAR is None:
        try:
            from unsloth.kernels.nf4_lora_rows_cuda import nf4_base_linear as _BASE_LINEAR
        except Exception:  # an older unsloth beside this zoo
            _BASE_LINEAR = False
    return _BASE_LINEAR


def _timed_route(device):
    """This card's choices with bitsandbytes installed, or None: all layers stay with it."""
    env = _env()
    if env == "0" or device.type != "cuda" or not _load_kernels():
        return None
    if env == "1":
        return _ARCH_ROUTES[_FORCE_ARCH]
    try:
        arch = torch.cuda.get_device_capability(device)
        name = torch.cuda.get_device_name(device)
    except Exception:
        return None
    return _card_route(name or "", arch) or _ARCH_ROUTES.get(arch)


def serves_without_bitsandbytes():
    """Whether vLLM can load 4-bit models on this card with Unsloth's stand-in for bitsandbytes; where not,
    Unsloth's own generation replaces vLLM."""
    if not torch.cuda.is_available():
        return False
    device = torch.device("cuda", torch.cuda.current_device())
    route = _timed_route(device)
    if route is None or not _base_linear():
        return False
    name = torch.cuda.get_device_name(device)
    # UNSLOTH_VLLM_NF4_KERNELS=1 takes the A100's choices on every card; only there they were timed.
    if route is _a100_route and not name.startswith("NVIDIA A100"):
        return False
    return _WITHOUT_PACKAGE.match(name) is not None


def _route(device):
    index = device.index
    route = _DEVICE_ROUTES.get(index, 0)
    if route == 0:
        route = _DEVICE_ROUTES[index] = _timed_route(device)
    return route


def _choice(route, N, K, M):
    kind = route(N, K, M)
    if kind is None and getattr(sys.modules.get("bitsandbytes"), "__unsloth_shim__", False):
        return _one_launch_route(N, K, M)  # the package would be faster, but it is not there
    return kind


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
    gemv_nf4, gemv_nf4_rows, fast_dequantize, unpack = kernels
    if kind == _ONE_LAUNCH:
        if _base_linear()(x, W, qs, view) is None:
            return False
        STATS["one_launch"] += 1
        return True
    if kind == _DEQUANT:
        torch.mm(x, fast_dequantize(W, qs).t(), out = view)
        STATS["dequant"] += 1
        return True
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
    return True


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
                kind = _SHAPE_ROUTES[key] = _choice(route, size, x.shape[1], M)
            if kind is not None and not _shard_ok(qs, W, x, unpack):
                kind = None
        if kind is not None:
            try:
                if not _run_kernel(kind, kernels, x, W, qs, out[:, current : current + size], M, size):
                    kind = None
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
    """The op, or None if vLLM cannot register it. Always registered: vLLM's compile cache ignores the env var."""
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
