# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Unsloth's NF4 kernels for vLLM's bitsandbytes 4-bit layers, in a custom op that torch.compile keeps opaque."""

import os

import torch

from unsloth_zoo.rocm_build import is_rocm_torch

__all__ = ["apply_nf4", "STATS"]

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


_ROWS = (1, 2, 4, 8, 16)
# Per _ROWS entry on RTX 4090, keyed (N, K): kernel taking <= 0.97x of bitsandbytes 0.49.2's time, else 0.
_RTX_4090_KERNELS = {
    (4096, 4096): (0, 1, 1, 2, 3),
    (1024, 4096): (1, 1, 1, 1, 3),
    (14336, 4096): (0, 1, 1, 2, 0),
    (4096, 14336): (0, 1, 1, 2, 0),
    (12288, 4096): (0, 1, 1, 2, 0),
    (4096, 12288): (0, 1, 1, 2, 0),
    (2048, 2048): (0, 1, 1, 2, 2),
    (256, 2048): (1, 1, 1, 1, 2),
    (11008, 2048): (0, 1, 1, 2, 3),
    (2048, 11008): (0, 1, 1, 2, 3),
    (5120, 5120): (0, 0, 1, 2, 3),
    (1280, 5120): (0, 1, 1, 2, 3),
    (17920, 5120): (0, 0, 1, 2, 0),
    (5120, 17920): (1, 1, 1, 2, 0),
    (3584, 3584): (0, 1, 1, 2, 3),
    (512, 3584): (1, 1, 1, 1, 2),
    (18944, 3584): (0, 1, 1, 2, 0),
    (3584, 18944): (0, 1, 1, 2, 0),
    (4096, 2560): (0, 0, 1, 2, 3),
    (1024, 2560): (0, 1, 1, 1, 0),
    (2560, 4096): (0, 0, 0, 1, 3),
    (9728, 2560): (0, 0, 0, 3, 0),
    (2560, 9728): (0, 1, 0, 1, 3),
    (3072, 3072): (0, 0, 0, 2, 3),
    (1024, 3072): (1, 1, 1, 1, 0),
    (3072, 8192): (0, 0, 1, 1, 3),
    (2304, 2304): (0, 0, 0, 0, 2),
    (1024, 2304): (0, 1, 1, 1, 2),
    (9216, 2304): (0, 0, 0, 3, 3),
    (2304, 9216): (0, 0, 0, 1, 3),
    (1536, 1536): (1, 1, 1, 2, 2),
    (256, 1536): (1, 1, 1, 1, 2),
    (8960, 1536): (1, 1, 1, 3, 3),
    (1536, 8960): (0, 1, 1, 2, 3),
    (6144, 6144): (0, 0, 1, 2, 3),
    (1024, 6144): (1, 1, 1, 1, 3),
    (16384, 6144): (0, 1, 1, 2, 0),
    (6144, 16384): (0, 0, 1, 2, 0),
}


def _rtx_4090_route(N, K, M):
    """No simple rule kept every measured shape ahead of bitsandbytes, hence this table."""
    kernels = _RTX_4090_KERNELS.get((N, K))
    return (kernels[_ROWS.index(M)] or None) if kernels and M in _ROWS else None


def _one_launch_route(N, K, M):
    """Ahead of bitsandbytes at 1 to 32 rows on a T4 and an RTX 5060 Ti, whole answers of Llama-3.2-3B."""
    return _ONE_LAUNCH if M <= 32 and _base_linear() else None


def _rtx_3060_route(N, K, M):
    # Whole answers of Llama-3.2-3B: 1.5 to 2.5 times as fast. One row gains nothing, more than 16 are not timed.
    return _one_launch_route(N, K, M) if 2 <= M <= 16 else None


def _card_route(name):
    if name in _CARD_ROUTES:
        return _CARD_ROUTES[name]
    # Professional cards of the same chips are not measured.
    return _one_launch_route if name == "Tesla T4" or name.startswith("NVIDIA GeForce RTX 50") else None


_ARCH_ROUTES = {(8, 0): _a100_route}
_FORCE_ARCH = (8, 0)
# By full name: an L4 or a smaller RTX 40 shares the architecture, not the speeds.
_CARD_ROUTES = {
    "NVIDIA GeForce RTX 3060": _rtx_3060_route,
    "NVIDIA GeForce RTX 4090": _rtx_4090_route,
}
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


def _route(device):
    index = device.index
    route = _DEVICE_ROUTES.get(index, 0)
    if route == 0:
        route = None
        env = _env()
        if env != "0" and device.type == "cuda" and _load_kernels():
            arch = name = None
            try:
                arch = torch.cuda.get_device_capability(device)
                name = torch.cuda.get_device_name(device)
            except Exception:
                pass
            route = _ARCH_ROUTES.get(_FORCE_ARCH if env == "1" else arch) or _card_route(name or "")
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
                kind = _SHAPE_ROUTES[key] = route(size, x.shape[1], M)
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
