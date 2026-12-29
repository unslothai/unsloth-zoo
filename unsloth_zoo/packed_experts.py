# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Frozen NVFP4 / MXFP8 routed-expert stacks kept packed for LoRA; scale blocks run along K."""

import copy
import os

import torch

from unsloth_zoo.rocm_build import is_rocm_torch

__all__ = [
    "Nvfp4ExpertParam",
    "Mxfp8ExpertParam",
    "Fp8BlockExpertParam",
    "is_packed_expert_param",
    "is_new_packed_expert_param",
    "nvfp4_experts_dequantize",
    "nvfp4_experts_dequantize_torch",
    "mxfp8_experts_dequantize",
    "mxfp8_experts_dequantize_torch",
    "packed_expert_grouped_linear",
    "quantize_experts_nvfp4",
    "nvfp4_weight_quant_method",
    "mxfp4_weight_quant_method",
    "quantize_experts_mxfp4",
    "quantize_experts_mxfp8",
    "quantize_experts_fp8_block",
    "PACKED_EXPERT_STATS",
    "PACKED_EXPERT_OWN_GROUPED_LINEAR",
    "PACKED_EXPERT_OWN_GROUPED_MM",
    "PACKED_EXPERT_OWN_GROUPED_OP",
]

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

NVFP4_GROUP = 16
MXFP8_GROUP = 32
MX_GROUP = 32
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MAX = 6.0
_E4M3_MAX = 448.0

PACKED_EXPERT_STATS = {"calls": 0, "chunks": 0, "fused": 0}
# cpu_bf16_supported(), None until read; kept here so moe_utils' compile-cache copy shares it.
CPU_BF16_NATIVE = [None]

_TORCH_CHUNK_ELEMS = 1 << 24


# FP4 expert packing tile in FP32 values (128 MiB).
_EXPERT_TILE_ELEMS = 1 << 25


def _expert_row_step(experts, K):
    return max(1, _EXPERT_TILE_ELEMS // max(1, experts * K))


def _use_triton(t):
    return _HAS_TRITON and t.device.type == "cuda" and os.environ.get("UNSLOTH_PACKED_EXPERTS_TRITON", "1") != "0"


if _HAS_TRITON:
    @triton.jit
    def _e2m1_value(code):
        # fp32 bits of an E2M1 code: mag >= 2 is (1 + m / 2) * 2^(e - 1), mag 1 is 0.5; bit 3 is the sign.
        mag = code & 7
        bits = tl.where(
            mag >= 2, (((mag >> 1) + 126) << 23) | ((mag & 1) << 22), tl.where(mag == 1, 126 << 23, 0)
        )
        return (bits | ((code & 8) << 28)).to(tl.float32, bitcast = True)

    @triton.jit
    def _e4m3_value(b):
        # E4M3 bytes by hand (no float8e4nv before sm_89): bias 7, exp 0 subnormal, 0x7F / 0xFF NaN, as torch.
        exp = (b >> 3) & 15
        man = b & 7
        normal = (((exp + 120) << 23) | (man << 20)).to(tl.float32, bitcast = True)
        value = tl.where(exp == 0, man.to(tl.float32) * 0.001953125, normal)
        value = tl.where((b & 127) == 127, float("nan"), value)
        return (value.to(tl.int32, bitcast = True) | ((b & 128) << 24)).to(tl.float32, bitcast = True)

    @triton.jit
    def _e8m0_value(s):
        # 2 ** (s - 127) as fp32 bits, what exp2(s - 127.0) gives: s = 0 is the subnormal 2^-127, s = 255 is inf.
        bits = tl.where(s == 0, 0x00400000, tl.where(s == 255, 0x7F800000, s << 23))
        return bits.to(tl.float32, bitcast = True)

    @triton.jit
    def _nvfp4_experts_kernel(
        codes_ptr, scale_ptr, global_ptr, out_ptr, counts_ptr,
        N, HALF, SCALE_COLS, ROWS_PER_PART, PARTS,
        s_oe, s_or, s_oc,
        BLOCK_R: tl.constexpr,  # expert rows per program
        BLOCK_C: tl.constexpr,  # packed code bytes per program (two FP4 values each)
        USE_COUNTS: tl.constexpr,  # skip experts with no routed tokens
        MULTIPLY: tl.constexpr,  # global scale multiplies (True) or divides the block scale
    ):
        e = tl.program_id(0).to(tl.int64)
        if USE_COUNTS:
            if tl.load(counts_ptr + e) == 0:
                return
        r = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
        c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
        g = tl.program_id(2) * (BLOCK_C // 8) + tl.arange(0, BLOCK_C // 8)
        row_ok = r[:, None] < N
        byte = tl.load(
            codes_ptr + e * N * HALF + r[:, None].to(tl.int64) * HALF + c[None, :],
            mask = row_ok & (c[None, :] < HALF), other = 0,
        ).to(tl.int32)
        scale = tl.load(
            scale_ptr + e * N * SCALE_COLS + r[:, None].to(tl.int64) * SCALE_COLS + g[None, :],
            mask = row_ok & (g[None, :] < SCALE_COLS), other = 0,
        ).to(tl.int32)
        scale = _e4m3_value(scale)
        glob = tl.load(global_ptr + e * PARTS + r // ROWS_PER_PART, mask = r < N, other = 1.0).to(tl.float32)
        if MULTIPLY:
            group = scale * glob[:, None]
        else:
            group = tl.math.div_rn(scale, glob[:, None])
        values = tl.reshape(tl.join(_e2m1_value(byte & 15), _e2m1_value(byte >> 4)), (BLOCK_R, BLOCK_C // 8, 16))
        values = tl.reshape(values * group[:, :, None], (BLOCK_R, 2 * BLOCK_C))
        oc = tl.program_id(2) * (2 * BLOCK_C) + tl.arange(0, 2 * BLOCK_C)
        tl.store(
            out_ptr + e * s_oe + r[:, None].to(tl.int64) * s_or + oc[None, :].to(tl.int64) * s_oc,
            values.to(out_ptr.dtype.element_ty),
            mask = row_ok & (oc[None, :] < 2 * HALF),
        )

    @triton.jit
    def _nvfp4_experts_flat_kernel(
        codes_ptr, scale_ptr, global_ptr, out_ptr, counts_ptr,
        GROUPS, SCALE_COLS, N, ROWS_PER_PART, PARTS,
        BLOCK_G: tl.constexpr,  # 16-value scale groups per program
        USE_COUNTS: tl.constexpr,  # skip experts with no routed tokens
        MULTIPLY: tl.constexpr,  # global scale multiplies (True) or divides the block scale
    ):
        # Row-major output only: one 16-value group = one int64 of codes + one scale byte. Same arithmetic as the tile kernel.
        start = tl.program_id(0).to(tl.int64) * BLOCK_G
        if USE_COUNTS:
            # Use one division: two vectorise and lose the 32-bit divide fast path.
            per_expert = tl.cast(SCALE_COLS, tl.int64) * N
            first = start // per_expert
            if (tl.minimum(start + BLOCK_G, GROUPS) <= (first + 1) * per_expert) & (tl.load(counts_ptr + first) == 0):
                return
        gi = start + tl.arange(0, BLOCK_G).to(tl.int64)
        ok = gi < GROUPS
        row = gi // SCALE_COLS
        e = row // N
        if USE_COUNTS:
            ok = ok & (tl.load(counts_ptr + e, mask = ok, other = 0) != 0)
        word = tl.load(codes_ptr + gi, mask = ok, other = 0)
        shift = (tl.arange(0, 16) * 4).to(tl.int64)
        code = ((word[:, None] >> shift[None, :]) & 15).to(tl.int32)
        scale = _e4m3_value(tl.load(scale_ptr + gi, mask = ok, other = 0).to(tl.int32))
        glob = tl.load(global_ptr + e * PARTS + (row % N) // ROWS_PER_PART, mask = ok, other = 1.0).to(tl.float32)
        if MULTIPLY:
            group = scale * glob
        else:
            group = tl.math.div_rn(scale, glob)
        values = _e2m1_value(code) * group[:, None]
        tl.store(
            out_ptr + gi[:, None] * 16 + tl.arange(0, 16)[None, :].to(tl.int64),
            values.to(out_ptr.dtype.element_ty),
            mask = ok[:, None],
        )

    @triton.jit
    def _mxfp8_experts_kernel(
        codes_ptr, scale_ptr, out_ptr, counts_ptr,
        N, K, SCALE_COLS,
        s_oe, s_or, s_oc,
        BLOCK_R: tl.constexpr,  # expert rows per program
        BLOCK_K: tl.constexpr,  # FP8 codes per program (a multiple of the 32-wide scale block)
        USE_COUNTS: tl.constexpr,  # skip experts with no routed tokens
    ):
        e = tl.program_id(0).to(tl.int64)
        if USE_COUNTS:
            if tl.load(counts_ptr + e) == 0:
                return
        r = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
        k = tl.program_id(2) * BLOCK_K + tl.arange(0, BLOCK_K)
        g = tl.program_id(2) * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
        row_ok = r[:, None] < N
        byte = tl.load(
            codes_ptr + e * N * K + r[:, None].to(tl.int64) * K + k[None, :],
            mask = row_ok & (k[None, :] < K), other = 0,
        ).to(tl.int32)
        s = tl.load(
            scale_ptr + e * N * SCALE_COLS + r[:, None].to(tl.int64) * SCALE_COLS + g[None, :],
            mask = row_ok & (g[None, :] < SCALE_COLS), other = 127,
        ).to(tl.int32)
        values = tl.reshape(_e4m3_value(byte), (BLOCK_R, BLOCK_K // 32, 32)) * _e8m0_value(s)[:, :, None]
        values = tl.reshape(values, (BLOCK_R, BLOCK_K))
        tl.store(
            out_ptr + e * s_oe + r[:, None].to(tl.int64) * s_or + k[None, :].to(tl.int64) * s_oc,
            values.to(out_ptr.dtype.element_ty),
            mask = row_ok & (k[None, :] < K),
        )


def _out_buffer(E, N, K, dtype, device, transpose, out):
    shape = (E, K, N) if transpose else (E, N, K)
    if out is not None and tuple(out.shape) == shape and out.dtype == dtype and out.is_contiguous():
        return out
    return torch.empty(shape, dtype = dtype, device = device)


def _counts_arg(token_counts, E, device):
    if token_counts is None or token_counts.numel() != E or token_counts.device != device:
        return None
    return token_counts.contiguous()


def _parts(global_scale, E, N):
    parts = global_scale.numel() // E
    if parts < 1 or global_scale.numel() != E * parts or N % parts:
        raise ValueError(
            f"Unsloth: NVFP4 expert global scale {tuple(global_scale.shape)} does not split {E} experts x {N} rows"
        )
    return parts


def nvfp4_experts_dequantize_torch(codes, scales, global_scale, dtype = torch.bfloat16, transpose = False,
                                   multiply = False, out = None):
    """Reference decode with the kernel's rounding: the group scale and product are fp32, then one cast."""
    E, N, half = codes.shape
    K = half * 2
    parts = _parts(global_scale, E, N)
    buf = _out_buffer(E, N, K, dtype, codes.device, transpose, out)
    lut = torch.tensor(_E2M1, dtype = torch.float32, device = codes.device)
    glob = global_scale.reshape(E, parts).to(torch.float32).repeat_interleave(N // parts, dim = 1)  # (E, N)
    rows = max(1, _TORCH_CHUNK_ELEMS // max(1, K))
    for e in range(E):
        for r0 in range(0, N, rows):
            r1 = min(N, r0 + rows)
            byte = codes[e, r0:r1]
            code = torch.stack((byte & 0x0F, byte >> 4), dim = -1).reshape(r1 - r0, K)
            values = lut[(code & 7).long()]
            values = torch.where((code & 8).bool(), -values, values)
            scale = scales[e, r0:r1].view(torch.float8_e4m3fn).to(torch.float32) if scales.dtype == torch.uint8 \
                else scales[e, r0:r1].to(torch.float32)
            g = glob[e, r0:r1, None]
            group = scale * g if multiply else scale / g
            dense = (values.view(r1 - r0, K // NVFP4_GROUP, NVFP4_GROUP) * group[:, :, None]).reshape(r1 - r0, K)
            if transpose:
                buf[e, :, r0:r1] = dense.t().to(dtype)
            else:
                buf[e, r0:r1] = dense.to(dtype)
    return buf


_FLAT_BLOCK_G = 256


_FLAT_ARCH_OK = {}


def _flat_arch_ok(device):
    """Flat decode is only timed faster on sm_120; other GPUs and ROCm keep the tile kernel."""
    ok = _FLAT_ARCH_OK.get(device.index)
    if ok is None:
        ok = _FLAT_ARCH_OK[device.index] = (
            device.type == "cuda" and not is_rocm_torch(torch)
            and tuple(torch.cuda.get_device_capability(device)) == (12, 0)
        )
    return ok


def _flat_decode_ok(codes):
    if torch.compiler.is_compiling():
        return False  # data_ptr() is not traceable
    mode = os.environ.get("UNSLOTH_NVFP4_FLAT_DEQUANT", "").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return False
    if mode not in ("1", "true", "yes", "on") and not _flat_arch_ok(codes.device):
        return False
    return codes.is_contiguous() and codes.shape[2] % 8 == 0 and codes.data_ptr() % 8 == 0


def nvfp4_experts_dequantize(codes, scales, global_scale, dtype = torch.bfloat16, transpose = False,
                             multiply = False, token_counts = None, out = None):
    """Dense (E, N, K), or (E, K, N) if transpose; experts with zero token_counts are left undecoded."""
    if codes.dim() != 3 or codes.dtype != torch.uint8:
        raise ValueError("Unsloth: NVFP4 expert codes must be uint8 (E, N, K / 2)")
    E, N, half = codes.shape
    if tuple(scales.shape) != (E, N, half * 2 // NVFP4_GROUP):
        raise ValueError(f"Unsloth: NVFP4 expert scales {tuple(scales.shape)} do not match codes {tuple(codes.shape)}")
    if not _use_triton(codes):
        return nvfp4_experts_dequantize_torch(codes, scales, global_scale, dtype, transpose, multiply, out)
    K = half * 2
    parts = _parts(global_scale, E, N)
    buf = _out_buffer(E, N, K, dtype, codes.device, transpose, out)
    if E == 0 or N == 0 or K == 0:
        return buf
    counts = _counts_arg(token_counts, E, codes.device)
    sc = scales.view(torch.uint8) if scales.dtype != torch.uint8 else scales
    codes = codes.contiguous()
    if not transpose and _flat_decode_ok(codes):
        groups = E * N * (K // NVFP4_GROUP)
        with torch.cuda.device(codes.device):
            _nvfp4_experts_flat_kernel[(triton.cdiv(groups, _FLAT_BLOCK_G),)](
                codes.view(torch.int64), sc.contiguous(), global_scale.to(torch.float32).contiguous(), buf,
                counts if counts is not None else codes,
                groups, K // NVFP4_GROUP, N, N // parts, parts,
                BLOCK_G = _FLAT_BLOCK_G, USE_COUNTS = counts is not None, MULTIPLY = bool(multiply),
                num_warps = 8, enable_fp_fusion = True,
            )
        return buf
    s_oe = N * K
    s_or, s_oc = (1, N) if transpose else (K, 1)
    BLOCK_R, BLOCK_C = (32, 64) if transpose else (8, 128)
    with torch.cuda.device(codes.device):
        _nvfp4_experts_kernel[(E, triton.cdiv(N, BLOCK_R), triton.cdiv(half, BLOCK_C))](
            codes, sc.contiguous(), global_scale.to(torch.float32).contiguous(), buf,
            counts if counts is not None else codes,
            N, half, K // NVFP4_GROUP, N // parts, parts, s_oe, s_or, s_oc,
            BLOCK_R = BLOCK_R, BLOCK_C = BLOCK_C, USE_COUNTS = counts is not None, MULTIPLY = bool(multiply),
            num_warps = 4, enable_fp_fusion = True,
        )
    return buf


def mxfp8_experts_dequantize_torch(codes, scales, dtype = torch.bfloat16, transpose = False, out = None):
    """Reference decode: float(e4m3) * 2 ** (e8m0 - 127) in fp32, then one cast."""
    E, N, K = codes.shape
    buf = _out_buffer(E, N, K, dtype, codes.device, transpose, out)
    rows = max(1, _TORCH_CHUNK_ELEMS // max(1, K))
    for e in range(E):
        for r0 in range(0, N, rows):
            r1 = min(N, r0 + rows)
            q = codes[e, r0:r1].view(torch.float8_e4m3fn).to(torch.float32)
            s = (scales[e, r0:r1].to(torch.float32) - 127.0).exp2()
            dense = (q.view(r1 - r0, K // MXFP8_GROUP, MXFP8_GROUP) * s[:, :, None]).reshape(r1 - r0, K)
            if transpose:
                buf[e, :, r0:r1] = dense.t().to(dtype)
            else:
                buf[e, r0:r1] = dense.to(dtype)
    return buf


def mxfp8_experts_dequantize(codes, scales, dtype = torch.bfloat16, transpose = False, token_counts = None,
                             out = None):
    """Dense (E, N, K), or (E, K, N) if transpose, from e4m3 bytes with e8m0 1x32 scales."""
    if codes.dim() != 3 or codes.dtype != torch.uint8:
        raise ValueError("Unsloth: MXFP8 expert codes must be uint8 (E, N, K) e4m3 bytes")
    E, N, K = codes.shape
    if tuple(scales.shape) != (E, N, K // MXFP8_GROUP) or K % MXFP8_GROUP:
        raise ValueError(f"Unsloth: MXFP8 expert scales {tuple(scales.shape)} do not match codes {tuple(codes.shape)}")
    if not _use_triton(codes):
        return mxfp8_experts_dequantize_torch(codes, scales, dtype, transpose, out)
    buf = _out_buffer(E, N, K, dtype, codes.device, transpose, out)
    if E == 0 or N == 0 or K == 0:
        return buf
    counts = _counts_arg(token_counts, E, codes.device)
    s_oe = N * K
    s_or, s_oc = (1, N) if transpose else (K, 1)
    BLOCK_R, BLOCK_K = (32, 64) if transpose else (8, 256)
    with torch.cuda.device(codes.device):
        _mxfp8_experts_kernel[(E, triton.cdiv(N, BLOCK_R), triton.cdiv(K, BLOCK_K))](
            codes.contiguous(), scales.contiguous(), buf, counts if counts is not None else codes,
            N, K, K // MXFP8_GROUP, s_oe, s_or, s_oc,
            BLOCK_R = BLOCK_R, BLOCK_K = BLOCK_K, USE_COUNTS = counts is not None, num_warps = 4, enable_fp_fusion = True,
        )
    return buf


# Stack classes by a name a traced graph can carry as a constant, so the op can rebuild the stack.
_OWN_CLASSES = {}


def _register_own_class(cls):
    key = f"{cls.__module__}.{cls.__qualname__}"
    if _OWN_CLASSES.get(key, cls) is not cls:
        # Two classes of one name (a factory, a reloaded module): the later one gets its own key.
        n = 2
        while f"{key}#{n}" in _OWN_CLASSES:
            n += 1
        key = f"{key}#{n}"
    cls._unsloth_own_key = key
    _OWN_CLASSES[key] = cls


class _PackedExpertParam(torch.nn.Parameter):
    """Frozen packed expert stack; accelerate rebuilds it as cls(data, requires_grad, **__dict__)."""

    packed_format = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _register_own_class(cls)

    def __new__(
        cls, data, requires_grad = False, packed_scales = None, packed_global = None, packed_transposed = False,
        packed_dtype = torch.bfloat16, packed_global_mode = "divide", **_ignored,
    ):
        if packed_scales is None and isinstance(data, _PackedExpertParam):
            # accelerate's set_module_tensor_to_device rebuilds as cls(value.to(device), requires_grad = ...).
            kwargs = data._init_kwargs()
            packed_scales, packed_global = kwargs["packed_scales"], kwargs["packed_global"]
            packed_transposed, packed_dtype = kwargs["packed_transposed"], kwargs["packed_dtype"]
            packed_global_mode = kwargs["packed_global_mode"]
        if data.dtype != torch.uint8 or data.dim() != 3 or packed_scales is None:
            raise ValueError(f"Unsloth: {cls.__name__} needs uint8 (E, N, *) codes and their block scales")
        param = torch.Tensor._make_subclass(cls, data, False)
        param.packed_scales = packed_scales
        param.packed_global = packed_global
        param.packed_transposed = bool(packed_transposed)
        param.packed_dtype = packed_dtype
        param.packed_global_mode = str(packed_global_mode)
        cls._validate(param)
        E, N, K = param.packed_dims()
        param._original_shape = torch.Size((E, K, N) if packed_transposed else (E, N, K))
        return param

    @classmethod
    def _validate(cls, param):
        pass

    def packed_dims(self):
        raise NotImplementedError

    def _init_kwargs(self):
        return dict(
            packed_scales = self.packed_scales, packed_global = self.packed_global,
            packed_transposed = self.packed_transposed, packed_dtype = self.packed_dtype,
            packed_global_mode = self.packed_global_mode,
        )

    def _companions(self):
        # accelerate rebuilds the param on a new device but leaves the companion tensors where they were.
        if self.packed_scales.device != self.device:
            self.packed_scales = self.packed_scales.to(self.device)
        if self.packed_global is not None and self.packed_global.device != self.device:
            self.packed_global = self.packed_global.to(self.device)
        return self.packed_scales, self.packed_global

    def _decode(self, codes, scales, glob, dtype, transpose, token_counts):
        raise NotImplementedError

    def dequantize(self, dtype = None, token_counts = None, out = None, transpose = None):
        """Logical layout by default; transpose overrides it (False gives (E, N, K) packed-row order)."""
        scales, glob = self._companions()
        transpose = self.packed_transposed if transpose is None else bool(transpose)
        return self._decode(self.data, scales, glob, dtype or self.packed_dtype, transpose, token_counts, out)

    def dequantize_experts(self, start, end, dtype = None, transpose = None, token_counts = None):
        scales, glob = self._companions()
        transpose = self.packed_transposed if transpose is None else bool(transpose)
        g = None if glob is None else glob[start:end]
        counts = None if token_counts is None else token_counts
        return self._decode(self.data[start:end], scales[start:end], g, dtype or self.packed_dtype, transpose, counts)

    def dequantize_experts_by_id(self, experts, dtype = None, transpose = None, token_counts = None):
        """Decodes only the gathered packed bytes of the ids in experts, in that order."""
        scales, glob = self._companions()
        transpose = self.packed_transposed if transpose is None else bool(transpose)
        E = self.data.shape[0]
        experts = experts.to(self.device)
        if scales is not None and scales.dim() > 0 and scales.shape[0] == E:
            scales = scales.index_select(0, experts)
        if glob is not None and glob.numel() and glob.numel() % E == 0:
            glob = glob.reshape(E, -1).index_select(0, experts)
        return self._decode(self.data.index_select(0, experts), scales, glob, dtype or self.packed_dtype, transpose,
                            token_counts)

    def nbytes_packed(self):
        total = self.data.numel() * self.data.element_size() + self.packed_scales.numel() * self.packed_scales.element_size()
        if self.packed_global is not None:
            total += self.packed_global.numel() * self.packed_global.element_size()
        return total

    def to(self, *args, **kwargs):
        # Only device moves apply: a dtype cast would destroy the packed bytes. copy is popped: _parse_to refuses it.
        copy = bool(kwargs.pop("copy", False))
        device, _, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if self.data.dim() != 3:
            # Evicted by offload_layers: the swapper's host copy holds the bytes, and a rebuild would refuse this shell.
            return self
        same = device is None or torch.device(device) == self.device
        if same and not copy:
            return self
        device = self.device if same else device
        move = (lambda t: t.clone()) if same else (lambda t: t.to(device, non_blocking = non_blocking))
        kwargs = self._init_kwargs()
        kwargs["packed_scales"] = move(self.packed_scales)
        if self.packed_global is not None:
            kwargs["packed_global"] = move(self.packed_global)
        return type(self)(move(self.data), **kwargs)

    def copy_(self, src, non_blocking = False):
        if type(src) is not type(self):
            raise RuntimeError(
                f"Unsloth: cannot copy {type(src).__name__} into a packed {self.packed_format} expert stack: its "
                "scales would be left stale. Load a state_dict taken from a packed model."
            )
        if src.packed_transposed != self.packed_transposed or src.packed_scales.shape != self.packed_scales.shape \
                or src._layout() != self._layout() or src._global_layout() != self._global_layout():
            # A new global mode or shape would leave a detached snapshot decoding stale scales.
            raise RuntimeError(f"Unsloth: {self.packed_format} expert stacks with different layouts cannot be copied")
        torch.Tensor.copy_(self, src, non_blocking = non_blocking)
        # Copy in place when possible: a detached snapshot shares these tensors and must see the new scales.
        self.packed_scales = _copy_companion(self.packed_scales, src.packed_scales, self.device, non_blocking)
        if src.packed_global is not None:
            self.packed_global = _copy_companion(self.packed_global, src.packed_global, self.device, non_blocking)
        self.packed_dtype = src.packed_dtype
        self.packed_global_mode = src.packed_global_mode
        return self

    def _layout(self):
        return {k: v for k, v in self._init_kwargs().items()
                if k not in ("packed_dtype", "packed_global_mode") and not isinstance(v, torch.Tensor) and v is not None}

    def _global_layout(self):
        glob = self.packed_global
        return (self.packed_global_mode, None if glob is None else tuple(glob.shape))

    def _evicted(self):
        return self.data.dim() != 3

    def detach(self):
        # nn.Module._apply re-wraps meta moves as a Parameter, which needs detach() to keep the subtype.
        if self._evicted():
            return _rebuild_evicted_shell(type(self), torch.Tensor.detach(self), self.__dict__)
        return type(self)(torch.Tensor.detach(self), **self._init_kwargs())

    def __deepcopy__(self, memo):
        if self._evicted():
            return _rebuild_evicted_shell(type(self), self.data.clone(), copy.deepcopy(self.__dict__, memo))
        kwargs = self._init_kwargs()
        kwargs["packed_scales"] = self.packed_scales.clone()
        if self.packed_global is not None:
            kwargs["packed_global"] = self.packed_global.clone()
        return type(self)(self.data.clone(), **kwargs)

    def __reduce_ex__(self, protocol):
        if self._evicted():
            return (_rebuild_evicted_shell, (type(self), self.data, dict(self.__dict__)))
        return (_rebuild_packed_expert_param, (type(self), self.data, self._init_kwargs()))

    def __repr__(self):
        return f"{type(self).__name__}(logical_shape={tuple(self._original_shape)}, device={self.device})"


def _copy_companion(dst, src, device, non_blocking):
    if dst is not None and dst.shape == src.shape and dst.dtype == src.dtype and dst.device == device:
        return dst.copy_(src, non_blocking = non_blocking)
    return src.to(device, non_blocking = non_blocking, copy = True)


def _rebuild_packed_expert_param(cls, data, kwargs):
    return cls(data, **kwargs)


def _rebuild_evicted_shell(cls, data, state):
    """Bypasses the constructor, which refuses the empty placeholder."""
    shell = torch.Tensor._make_subclass(cls, data, False)
    shell.__dict__.update(state)
    return shell


class Nvfp4ExpertParam(_PackedExpertParam):
    """Codes (E, N, K / 2), low nibble = even column; e4m3 scales (E, N, K / 16) as uint8; fp32 global (E, P)."""

    packed_format = "nvfp4"

    @classmethod
    def _validate(cls, param):
        E, N, half = param.data.shape
        scales = param.packed_scales
        if tuple(scales.shape) != (E, N, half * 2 // NVFP4_GROUP) or (half * 2) % NVFP4_GROUP:
            raise ValueError(f"Unsloth: NVFP4 scales {tuple(scales.shape)} do not match codes {tuple(param.data.shape)}")
        if scales.dtype not in (torch.float8_e4m3fn, torch.uint8):
            raise ValueError("Unsloth: NVFP4 block scales must be float8_e4m3fn")
        if scales.dtype == torch.float8_e4m3fn:
            # Kept as the raw bytes: plain pickle of an fp8 tensor fails (torch 2.14), and the kernels read bytes.
            param.packed_scales = scales.view(torch.uint8)
        glob = param.packed_global
        if glob is None or glob.dtype != torch.float32:
            raise ValueError("Unsloth: NVFP4 expert stacks need fp32 global scales")
        if glob.dim() == 1:
            param.packed_global = glob = glob.reshape(E, -1) if E else glob.reshape(0, 1)
        _parts(glob, E, N)
        if param.packed_global_mode not in ("divide", "multiply"):
            raise ValueError(f"Unsloth: unknown NVFP4 global scale mode {param.packed_global_mode!r}")

    def packed_dims(self):
        E, N, half = self.data.shape
        return E, N, half * 2

    def _decode(self, codes, scales, glob, dtype, transpose, token_counts, out = None):
        return nvfp4_experts_dequantize(
            codes, scales, glob, dtype = dtype, transpose = transpose,
            multiply = self.packed_global_mode == "multiply", token_counts = token_counts, out = out,
        )


class Mxfp8ExpertParam(_PackedExpertParam):
    """e4m3 bytes (E, N, K), stored uint8 so .half() never casts them; e8m0 packed_scales (E, N, K / 32)."""

    packed_format = "mxfp8"

    @classmethod
    def _validate(cls, param):
        E, N, K = param.data.shape
        if K % MXFP8_GROUP or tuple(param.packed_scales.shape) != (E, N, K // MXFP8_GROUP):
            raise ValueError(
                f"Unsloth: MXFP8 scales {tuple(param.packed_scales.shape)} do not match codes {tuple(param.data.shape)}"
            )
        if param.packed_scales.dtype != torch.uint8:
            raise ValueError("Unsloth: MXFP8 block scales must be uint8 e8m0 exponents")

    def packed_dims(self):
        return tuple(self.data.shape)

    def _decode(self, codes, scales, glob, dtype, transpose, token_counts, out = None):
        return mxfp8_experts_dequantize(codes, scales, dtype = dtype, transpose = transpose,
                                        token_counts = token_counts, out = out)


class Fp8BlockExpertParam(_PackedExpertParam):
    """e4m3 bytes (E, N, K) sharing the checkpoint's storage; fp32 scales (E, ceil(N / bn), ceil(K / bk))."""

    packed_format = "fp8_block"

    def __new__(cls, data, requires_grad = False, packed_block = None, **kwargs):
        if packed_block is None and isinstance(data, Fp8BlockExpertParam):
            packed_block = data.packed_block
        param = super().__new__(cls, data, requires_grad, **kwargs)
        E, N, K = param.data.shape
        p, q = param.packed_scales.shape[1:]
        if packed_block is None:
            packed_block = (-(-N // max(p, 1)), -(-K // max(q, 1)))
        packed_block = (int(packed_block[0]), int(packed_block[1]))
        if p != -(-N // packed_block[0]) or q != -(-K // packed_block[1]):
            raise ValueError(f"Unsloth: FP8 block scales {(p, q)} do not match codes {(N, K)} at block {packed_block}")
        param.packed_block = packed_block
        return param

    @classmethod
    def _validate(cls, param):
        E = param.data.shape[0]
        scales = param.packed_scales
        if scales.dim() != 3 or scales.shape[0] != E or scales.dtype != torch.float32:
            raise ValueError(f"Unsloth: FP8 block scales must be fp32 (E, rows / bn, cols / bk), got {tuple(scales.shape)}")

    def packed_dims(self):
        return tuple(self.data.shape)

    def _init_kwargs(self):
        kwargs = super()._init_kwargs()
        kwargs["packed_block"] = self.packed_block
        return kwargs

    def _decode(self, codes, scales, glob, dtype, transpose, token_counts, out = None):
        from unsloth_zoo.temporary_patches.moe_fp8_grouped import _dequant_stack
        dense = _dequant_stack(codes.view(torch.float8_e4m3fn), scales, self.packed_block, dtype)
        return dense.transpose(-2, -1).contiguous() if transpose else dense


def is_new_packed_expert_param(param) -> bool:
    return isinstance(param, _PackedExpertParam)


def is_packed_expert_param(param) -> bool:
    if isinstance(param, _PackedExpertParam):
        return True
    from unsloth_zoo.mxfp4_dequant import is_mxfp4_expert_param
    return is_mxfp4_expert_param(param)


def packed_param_transposed(param) -> bool:
    if isinstance(param, _PackedExpertParam):
        return param.packed_transposed
    return bool(getattr(param, "mxfp4_transposed", True))


def packed_param_dtype(param):
    if isinstance(param, _PackedExpertParam):
        return param.packed_dtype
    return getattr(param, "mxfp4_dtype", torch.bfloat16)



def _rebuild(fmt, codes, scales, glob, transposed, multiply):
    if fmt == "nvfp4":
        return Nvfp4ExpertParam(codes, packed_scales = scales, packed_global = glob, packed_transposed = transposed,
                                packed_global_mode = "multiply" if multiply else "divide")
    return Mxfp8ExpertParam(codes, packed_scales = scales, packed_transposed = transposed)


def _out_dim(codes, fmt, transpose_b):
    N = codes.shape[1]
    K = codes.shape[2] * 2 if fmt == "nvfp4" else codes.shape[2]
    return N if transpose_b else K


def _fused_grouped_ok(inputs, codes, fmt):
    """In auto mode, decode-in-GEMM runs below the per-expert row cutoff; past it cuBLAS on dense chunks wins."""
    if not inputs.is_cuda or inputs.dtype not in (torch.bfloat16, torch.float16):
        return False
    from unsloth_zoo import mxfp4_gemm
    mode = mxfp4_gemm.packed_grouped_mm_mode()
    if mode == "0":
        return False
    if mode == "auto" and inputs.shape[0] >= mxfp4_gemm.packed_grouped_mm_max_rows(inputs.device, fmt) * codes.shape[0]:
        return False
    return mxfp4_gemm.packed_grouped_mm_available(inputs.device, fmt, inputs.dtype)


def _grouped_impl(inputs, codes, scales, glob, counts, fmt, transpose_b, multiply, addend = None):
    if _fused_grouped_ok(inputs, codes, fmt):
        from unsloth_zoo.mxfp4_gemm import packed_grouped_mm
        PACKED_EXPERT_STATS["fused"] += 1
        return packed_grouped_mm(
            inputs.contiguous(), codes, scales, glob, counts, fmt, transpose_b, multiply, addend = addend,
        )
    from unsloth_zoo.mxfp4_stacked_experts import _chunked_grouped_mm
    param = _rebuild(fmt, codes, scales, glob, False, multiply)
    # Contiguous like the fake: an unaligned N comes back as a column slice of a padded GEMM output.
    return _chunked_grouped_mm(
        inputs.contiguous(), param, counts, None, inputs.dtype, transpose_b, addend = addend,
    ).contiguous()


def _grouped_fake(inputs, codes, scales, glob, counts, fmt, transpose_b, multiply):
    return inputs.new_empty((inputs.shape[0], _out_dim(codes, fmt, transpose_b)))


_OP = None
_ADD_OPS = {}  # the same products with a tensor added before they are rounded: {name: op}


def _keep_add_op(name, define):
    """define() registers it; a second copy of this module finds the first one's."""
    try:
        _ADD_OPS[name] = getattr(torch.ops.unsloth_zoo, name).default
    except (AttributeError, RuntimeError):
        try:
            _ADD_OPS[name] = define()
        except Exception:
            _ADD_OPS[name] = None  # added to the rounded product, as before


def _define_add_op(custom_op, tags, name):
    @custom_op(f"unsloth_zoo::{name}", mutates_args = (), **tags)
    def packed_experts_add_mm(
        addend: torch.Tensor, inputs: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, glob: torch.Tensor,
        counts: torch.Tensor, fmt: str, transpose_b: bool, multiply: bool,
    ) -> torch.Tensor:
        return _grouped_impl(inputs, codes, scales, None if glob.numel() == 0 else glob, counts, fmt,
                             transpose_b, multiply, addend)

    @packed_experts_add_mm.register_fake
    def _(addend, inputs, *rest):
        return _grouped_fake(inputs, *rest)

    def _setup(ctx, inputs, output):
        _, _, codes, scales, glob, counts, ctx.fmt, ctx.transpose_b, ctx.multiply = inputs
        ctx.save_for_backward(codes, scales, glob, counts)

    def _backward(ctx, grad):
        codes, scales, glob, counts = ctx.saved_tensors
        dx = None
        if ctx.needs_input_grad[1]:
            dx = torch.ops.unsloth_zoo.packed_experts_mm_v2(
                grad.contiguous(), codes, scales, glob, counts, ctx.fmt, not ctx.transpose_b, ctx.multiply,
            )
        return (grad if ctx.needs_input_grad[0] else None, dx, *[None] * 7)

    packed_experts_add_mm.register_autograd(_backward, setup_context = _setup)
    return getattr(torch.ops.unsloth_zoo, name).default


def _register_op():
    global _OP
    if _OP is not None:
        return _OP or None
    _OP = False
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None or not hasattr(torch.library, "register_autograd"):
        return None
    try:
        op = torch.ops.unsloth_zoo.packed_experts_mm_v2.default
    except (AttributeError, RuntimeError):
        op = None
    # Multi-chunk path syncs counts to host: keep out of CUDA graphs.
    tags = {}
    if hasattr(torch, "Tag") and hasattr(torch.Tag, "cudagraph_unsafe"):
        import inspect
        if "tags" in inspect.signature(custom_op).parameters:
            tags = {"tags": (torch.Tag.cudagraph_unsafe,)}
    if op is None:
        try:
            # _v2: tags are not in Inductor's FX cache key, so the old name would replay untagged cached graphs.
            @custom_op("unsloth_zoo::packed_experts_mm_v2", mutates_args = (), **tags)
            def packed_experts_mm(
                inputs: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, glob: torch.Tensor,
                counts: torch.Tensor, fmt: str, transpose_b: bool, multiply: bool,
            ) -> torch.Tensor:
                return _grouped_impl(inputs, codes, scales, None if glob.numel() == 0 else glob, counts, fmt,
                                     transpose_b, multiply)

            @packed_experts_mm.register_fake
            def _(inputs, codes, scales, glob, counts, fmt, transpose_b, multiply):
                return _grouped_fake(inputs, codes, scales, glob, counts, fmt, transpose_b, multiply)

            def _setup(ctx, inputs, output):
                _, codes, scales, glob, counts, fmt, transpose_b, multiply = inputs
                ctx.save_for_backward(codes, scales, glob, counts)
                ctx.fmt, ctx.transpose_b, ctx.multiply = fmt, transpose_b, multiply

            def _backward(ctx, grad):
                codes, scales, glob, counts = ctx.saved_tensors
                dx = torch.ops.unsloth_zoo.packed_experts_mm_v2(
                    grad.contiguous(), codes, scales, glob, counts, ctx.fmt, not ctx.transpose_b, ctx.multiply,
                )
                return dx, None, None, None, None, None, None, None

            packed_experts_mm.register_autograd(_backward, setup_context = _setup)
            op = torch.ops.unsloth_zoo.packed_experts_mm_v2.default
        except Exception:
            return None
    _keep_add_op("packed_experts_add_mm_v1", lambda: _define_add_op(custom_op, tags, "packed_experts_add_mm_v1"))
    _OP = op
    return op


# Registered at import: a trace must never be the first caller, as global writes break the graph.
try:
    _register_op()
except Exception:  # pragma: no cover
    _OP = False


class _PackedGroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, codes, scales, glob, counts, fmt, transpose_b, multiply, addend = None):
        ctx.save_for_backward(codes, scales, glob, counts)
        ctx.fmt, ctx.transpose_b, ctx.multiply = fmt, transpose_b, multiply
        with torch.no_grad():
            return _grouped_impl(inputs, codes, scales, glob, counts, fmt, transpose_b, multiply, addend)

    @staticmethod
    def backward(ctx, grad):
        codes, scales, glob, counts = ctx.saved_tensors
        dx = None
        if ctx.needs_input_grad[0]:
            with torch.no_grad():
                dx = _grouped_impl(grad.contiguous(), codes, scales, glob, counts, ctx.fmt, not ctx.transpose_b,
                                   ctx.multiply)
        return dx, None, None, None, None, None, None, None, grad if ctx.needs_input_grad[8] else None


# Callers check these flags before relying on stacks of other formats running through this module.
PACKED_EXPERT_OWN_GROUPED_LINEAR = True
PACKED_EXPERT_OWN_GROUPED_MM = True
PACKED_EXPERT_OWN_GROUPED_OP = True
_BUILTIN_FORMATS = ("nvfp4", "mxfp8")


def _own_product(own, inputs, param, counts, transpose_b, addend):
    """packed_grouped_mm takes no addend, so the GGUF kernels read it from grouped_addend. Other kernels leave it to us."""
    if addend is None:
        return own(param, inputs, counts, transpose_b)
    scales = getattr(param, "packed_scales", None)
    if inputs.dtype == torch.float16 and scales is not None and scales.numel():
        # Such a stack multiplies its fp16 product by a power of two afterwards.
        out = own(param, inputs, counts, transpose_b)
        return None if out is None else out + addend
    from unsloth_zoo.gguf_kernels.ops import grouped_addend
    with grouped_addend(addend) as box:
        out = own(param, inputs, counts, transpose_b)
    return out if out is None or box.used else out + addend


def _own_grouped_impl(inputs, param, counts, transpose_b, addend = None):
    # A stack class may bring its own packed_grouped_mm, which returns None to decline.
    own = getattr(type(param), "packed_grouped_mm", None)
    if own is not None:
        out = _own_product(own, inputs.contiguous(), param, counts, transpose_b, addend)
        if out is not None:
            return out.contiguous()
    from unsloth_zoo.mxfp4_stacked_experts import _chunked_grouped_mm
    return _chunked_grouped_mm(
        inputs.contiguous(), param, counts, None, inputs.dtype, transpose_b, addend = addend,
    ).contiguous()


class _OwnPackedGroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, param, counts, transpose_b, addend = None):
        ctx.save_for_backward(counts)
        ctx.param, ctx.transpose_b = param, transpose_b
        with torch.no_grad():
            return _own_grouped_impl(inputs, param, counts, transpose_b, addend)

    @staticmethod
    def backward(ctx, grad):
        (counts,) = ctx.saved_tensors
        dx = None
        if ctx.needs_input_grad[0]:
            with torch.no_grad():
                dx = _own_grouped_impl(grad.contiguous(), ctx.param, counts, not ctx.transpose_b)
        return dx, None, None, None, grad if ctx.needs_input_grad[4] else None


# The op takes a stack's bytes and companions as tensors, its other constructor arguments as one constant string.
_COMPANIONS = ("packed_scales", "packed_global")


def _symbolic_names(param):
    # Values are passed as the op's `ints` in `packed_symbolic_ints` order; meta holds `@<i>` slots for them.
    return tuple(getattr(type(param), "packed_symbolic_ints", ()) or ())


def _own_op_meta(param):
    kwargs = param._init_kwargs()
    symbolic = _symbolic_names(param)
    parts = []
    for name in sorted(kwargs):
        if name in _COMPANIONS:
            continue
        if name in symbolic:
            parts.append(f"{name}=@{symbolic.index(name)}")
            continue
        value = kwargs[name]
        if isinstance(value, bool):
            parts.append(f"{name}=b{int(value)}")
        elif isinstance(value, int):
            parts.append(f"{name}=i{value}")
        elif isinstance(value, torch.dtype):
            parts.append(f"{name}=d{str(value)[6:]}")
        elif isinstance(value, str) and ";" not in value:
            parts.append(f"{name}=s{value}")
        elif value is None:
            parts.append(f"{name}=n")
        else:
            return None
    scales = kwargs.get("packed_scales")
    glob = kwargs.get("packed_global")
    if not isinstance(scales, torch.Tensor) or not (glob is None or isinstance(glob, torch.Tensor)):
        return None
    parts.append(f"~glob=b{int(glob is not None)}")
    return ";".join(parts)


_PARSED_META = {}


def _parse_own_meta(meta):
    parsed = _PARSED_META.get(meta)
    if parsed is None:
        kwargs, has_glob = {}, False
        for part in meta.split(";") if meta else ():
            name, value = part.split("=", 1)
            tag, body = value[:1], value[1:]
            if tag == "b":
                value = body == "1"
            elif tag == "i":
                value = int(body)
            elif tag == "d":
                value = getattr(torch, body)
            elif tag == "s":
                value = body
            elif tag == "@":
                value = _SymbolicSlot(int(body))
            else:
                value = None
            if name == "~glob":
                has_glob = value
            else:
                kwargs[name] = value
        parsed = _PARSED_META[meta] = (kwargs, has_glob)
    return parsed


class _SymbolicSlot(int):
    """A meta value that is the op's `ints[index]`."""


def _resolve(kwargs, ints):
    if not any(type(v) is _SymbolicSlot for v in kwargs.values()):
        return kwargs
    return {k: int(ints[v]) if type(v) is _SymbolicSlot else v for k, v in kwargs.items()}


def _own_rebuild(key, codes, scales, glob, meta, ints = ()):
    cls = _OWN_CLASSES[key]
    kwargs, has_glob = _parse_own_meta(meta)
    kwargs = _resolve(kwargs, ints)
    return cls(codes, packed_scales = scales, packed_global = glob if has_glob else None, **kwargs)


def _autocast_dtype(inputs):
    if inputs.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    device_type = inputs.device.type
    try:
        if not torch.is_autocast_enabled(device_type):
            return None
        dtype = torch.get_autocast_dtype(device_type)
    except Exception:
        return None
    return dtype if dtype != inputs.dtype and dtype != torch.float32 else None


def _autocast_off(device_type):
    try:
        return torch.autocast(device_type, enabled = False)
    except Exception:
        import contextlib
        return contextlib.nullcontext()


def _is_the_stack(codes, scales, glob, key, meta, ints = ()):
    if type(codes) is not _OWN_CLASSES.get(key) or codes.packed_scales is not scales:
        return False
    if (codes.packed_global is not glob) if codes.packed_global is not None else glob.numel():
        return False
    symbolic = _symbolic_names(codes)
    if len(symbolic) != len(ints) or any(int(getattr(codes, n)) != int(v) for n, v in zip(symbolic, ints)):
        return False
    return _own_op_meta(codes) == meta


def _own_op_impl(inputs, codes, scales, glob, counts, key, meta, rows, cols, transpose_b, ints = (), addend = None):
    # Eager calls run under the caller's autocast and compiled ones do not: keep it off so both agree.
    with torch.no_grad(), _autocast_off(inputs.device.type):
        if _is_the_stack(codes, scales, glob, key, meta, ints):
            # Run the stack itself so its cross-call caches (GGUF fp16 lift bounds: one full decode) survive.
            param = codes
        else:
            if type(codes) is not torch.Tensor:
                codes = codes.as_subclass(torch.Tensor)
            param = _own_rebuild(key, codes, scales, glob, meta, ints)
        return _own_grouped_impl(inputs, param, counts, transpose_b, addend)


_OWN_OP = None


def _own_add_setup(ctx, inputs, output):
    _, _, codes, scales, glob, counts, *ctx.rest, ctx.transpose_b = inputs
    ctx.save_for_backward(codes, scales, glob, counts)


def _own_add_backward(op_name, constants):
    def backward(ctx, grad):
        codes, scales, glob, counts = ctx.saved_tensors
        dx = None
        if ctx.needs_input_grad[1]:
            dx = getattr(torch.ops.unsloth_zoo, op_name)(
                grad.contiguous(), codes, scales, glob, counts, *ctx.rest, not ctx.transpose_b,
            )
        return (grad if ctx.needs_input_grad[0] else None, dx, *[None] * (4 + constants))
    return backward


def _define_own_add_op(custom_op, name):
    @custom_op(f"unsloth_zoo::{name}", mutates_args = ())
    def packed_experts_own_add_mm(
        addend: torch.Tensor, inputs: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, glob: torch.Tensor,
        counts: torch.Tensor, key: str, meta: str, rows: int, cols: int, transpose_b: bool,
    ) -> torch.Tensor:
        return _own_op_impl(inputs, codes, scales, glob, counts, key, meta, rows, cols, transpose_b, (), addend)

    @packed_experts_own_add_mm.register_fake
    def _(addend, inputs, codes, scales, glob, counts, key, meta, rows, cols, transpose_b):
        return inputs.new_empty((inputs.shape[0], rows if transpose_b else cols))

    packed_experts_own_add_mm.register_autograd(
        _own_add_backward("packed_experts_own_mm_v1", 5), setup_context = _own_add_setup,
    )
    return getattr(torch.ops.unsloth_zoo, name).default


def _register_own_op():
    global _OWN_OP
    if _OWN_OP is not None:
        return _OWN_OP or None
    _OWN_OP = False
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None or not hasattr(torch.library, "register_autograd"):
        return None
    try:
        op = torch.ops.unsloth_zoo.packed_experts_own_mm_v1.default
    except (AttributeError, RuntimeError):
        op = None
    if op is None:
        try:
            # Not cudagraph_unsafe: under a capture every route is free of host syncs.
            @custom_op("unsloth_zoo::packed_experts_own_mm_v1", mutates_args = ())
            def packed_experts_own_mm_v1(
                inputs: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, glob: torch.Tensor,
                counts: torch.Tensor, key: str, meta: str, rows: int, cols: int, transpose_b: bool,
            ) -> torch.Tensor:
                return _own_op_impl(inputs, codes, scales, glob, counts, key, meta, rows, cols, transpose_b)

            @packed_experts_own_mm_v1.register_fake
            def _(inputs, codes, scales, glob, counts, key, meta, rows, cols, transpose_b):
                # (E, rows, cols) packed rows: x @ W_e^T has `rows` features, x @ W_e has `cols`.
                return inputs.new_empty((inputs.shape[0], rows if transpose_b else cols))

            def _setup(ctx, inputs, output):
                _, codes, scales, glob, counts, key, meta, rows, cols, transpose_b = inputs
                ctx.save_for_backward(codes, scales, glob, counts)
                ctx.key, ctx.meta, ctx.rows, ctx.cols, ctx.transpose_b = key, meta, rows, cols, transpose_b

            def _backward(ctx, grad):
                codes, scales, glob, counts = ctx.saved_tensors
                dx = None
                if ctx.needs_input_grad[0]:
                    dx = torch.ops.unsloth_zoo.packed_experts_own_mm_v1(
                        grad.contiguous(), codes, scales, glob, counts, ctx.key, ctx.meta, ctx.rows, ctx.cols,
                        not ctx.transpose_b,
                    )
                return dx, None, None, None, None, None, None, None, None, None

            packed_experts_own_mm_v1.register_autograd(_backward, setup_context = _setup)
            op = torch.ops.unsloth_zoo.packed_experts_own_mm_v1.default
        except Exception:
            return None
    _keep_add_op("packed_experts_own_add_mm_v1", lambda: _define_own_add_op(custom_op, "packed_experts_own_add_mm_v1"))
    _OWN_OP = op
    return op


try:
    _register_own_op()
except Exception:  # pragma: no cover
    _OWN_OP = False


_OWN_OP_V2 = None


def _define_own_add_op_v2(custom_op, name):
    from typing import List

    @custom_op(f"unsloth_zoo::{name}", mutates_args = ())
    def packed_experts_own_add_mm(
        addend: torch.Tensor, inputs: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, glob: torch.Tensor,
        counts: torch.Tensor, key: str, meta: str, ints: List[int], rows: int, cols: int, transpose_b: bool,
    ) -> torch.Tensor:
        return _own_op_impl(inputs, codes, scales, glob, counts, key, meta, rows, cols, transpose_b, ints, addend)

    @packed_experts_own_add_mm.register_fake
    def _(addend, inputs, codes, scales, glob, counts, key, meta, ints, rows, cols, transpose_b):
        return inputs.new_empty((inputs.shape[0], rows if transpose_b else cols))

    packed_experts_own_add_mm.register_autograd(
        _own_add_backward("packed_experts_own_mm_v2", 6), setup_context = _own_add_setup,
    )
    return getattr(torch.ops.unsloth_zoo, name).default


def _register_own_op_v2():
    global _OWN_OP_V2
    if _OWN_OP_V2 is not None:
        return _OWN_OP_V2 or None
    _OWN_OP_V2 = False
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None or not hasattr(torch.library, "register_autograd"):
        return None
    try:
        op = torch.ops.unsloth_zoo.packed_experts_own_mm_v2.default
    except (AttributeError, RuntimeError):
        op = None
    if op is None:
        try:
            from typing import List

            @custom_op("unsloth_zoo::packed_experts_own_mm_v2", mutates_args = ())
            def packed_experts_own_mm_v2(
                inputs: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, glob: torch.Tensor,
                counts: torch.Tensor, key: str, meta: str, ints: List[int], rows: int, cols: int, transpose_b: bool,
            ) -> torch.Tensor:
                return _own_op_impl(inputs, codes, scales, glob, counts, key, meta, rows, cols, transpose_b, ints)

            @packed_experts_own_mm_v2.register_fake
            def _(inputs, codes, scales, glob, counts, key, meta, ints, rows, cols, transpose_b):
                return inputs.new_empty((inputs.shape[0], rows if transpose_b else cols))

            def _setup(ctx, inputs, output):
                _, codes, scales, glob, counts, key, meta, ints, rows, cols, transpose_b = inputs
                ctx.save_for_backward(codes, scales, glob, counts)
                ctx.key, ctx.meta, ctx.ints = key, meta, ints
                ctx.rows, ctx.cols, ctx.transpose_b = rows, cols, transpose_b

            def _backward(ctx, grad):
                codes, scales, glob, counts = ctx.saved_tensors
                dx = None
                if ctx.needs_input_grad[0]:
                    dx = torch.ops.unsloth_zoo.packed_experts_own_mm_v2(
                        grad.contiguous(), codes, scales, glob, counts, ctx.key, ctx.meta, ctx.ints, ctx.rows,
                        ctx.cols, not ctx.transpose_b,
                    )
                return dx, None, None, None, None, None, None, None, None, None, None

            packed_experts_own_mm_v2.register_autograd(_backward, setup_context = _setup)
            op = torch.ops.unsloth_zoo.packed_experts_own_mm_v2.default
        except Exception:
            return None
    _keep_add_op("packed_experts_own_add_mm_v2", lambda: _define_own_add_op_v2(custom_op, "packed_experts_own_add_mm_v2"))
    _OWN_OP_V2 = op
    return op


try:
    _register_own_op_v2()
except Exception:  # pragma: no cover
    _OWN_OP_V2 = False


@torch.compiler.disable
def _companions_eagerly(param):
    return param._companions()


# Kill switch, read at every eager call; a compiled region keeps the value its trace saw.
_OWN_OP_ENABLED = [True]


def _own_op_enabled():
    if not torch.compiler.is_compiling():
        _OWN_OP_ENABLED[0] = os.environ.get("UNSLOTH_PACKED_EXPERT_OWN_OP", "1").strip().lower() not in ("0", "false", "no", "off")
    return _OWN_OP_ENABLED[0]


def _own_grouped_linear(inputs, param, counts, transpose_b, addend = None):
    if not torch.compiler.is_compiling():
        PACKED_EXPERT_STATS["calls"] += 1
    counts = counts.to(device = inputs.device)
    symbolic = _symbolic_names(param)
    if not _own_op_enabled():
        op = None
    elif symbolic:
        op = _register_own_op_v2()
    else:
        op = _register_own_op()
    key = getattr(type(param), "_unsloth_own_key", None)
    autocast_dtype = None if op is None else _autocast_dtype(inputs)
    if autocast_dtype is not None:
        # Cast before the op so eager and compiled calls agree: a custom op's fake output keeps its input dtype.
        inputs = inputs.to(autocast_dtype)
    meta = None if op is None or key is None else _own_op_meta(param)
    if meta is None:
        return torch.compiler.disable(_OwnPackedGroupedLinear.apply)(inputs, param, counts, bool(transpose_b), addend)
    if torch.compiler.is_compiling():
        # Dynamo before torch 2.7 cannot trace .data / .device of a param subclass: read plain attributes.
        scales, glob = param.packed_scales, param.packed_global
        if scales.device != inputs.device or (glob is not None and glob.device != inputs.device):
            # Move companions on the stack itself (one graph break) so later calls and captures never copy them again.
            scales, glob = _companions_eagerly(param)
    else:
        scales, glob = param._companions()
    if glob is None:
        glob = scales.new_empty((0,))
    # Logical (E, N, K) rows, or (E, K, N) for a transposed stack; the packed rows are (E, N, *).
    shape = param._original_shape
    rows, cols = (shape[2], shape[1]) if param.packed_transposed else (shape[1], shape[2])
    if symbolic:
        values = getattr(param, "packed_symbolic_values", None)
        ints = list(values()) if values is not None else [getattr(param, n) for n in symbolic]
        args = (inputs, param, scales, glob, counts, key, meta, ints, int(rows), int(cols), bool(transpose_b))
        return _call_op(op, "packed_experts_own_add_mm_v2", addend, args)
    args = (inputs, param, scales, glob, counts, key, meta, int(rows), int(cols), bool(transpose_b))
    return _call_op(op, "packed_experts_own_add_mm_v1", addend, args)


def _call_op(op, adding, addend, args):
    if addend is None:
        return op(*args)
    adding = _ADD_OPS.get(adding)
    return op(*args) + addend if adding is None else adding(addend, *args)


def packed_expert_grouped_linear(inputs, param, counts, transpose_b, addend = None):
    """Rows of inputs must be expert-sorted; transpose_b computes x @ W_e^T. Forward and dX only (frozen base).
    addend: a tensor of the product's shape, added to it before the result is rounded."""
    if param.packed_format == "fp8_block":
        from unsloth_zoo.temporary_patches.moe_fp8_grouped import fp8_block_grouped_linear
        return fp8_block_grouped_linear(inputs, param, counts, transpose_b, addend = addend)
    if param.packed_format not in _BUILTIN_FORMATS:
        return _own_grouped_linear(inputs, param, counts, transpose_b, addend)
    if not torch.compiler.is_compiling():
        PACKED_EXPERT_STATS["calls"] += 1
    scales, glob = param._companions()
    fmt = param.packed_format
    multiply = param.packed_global_mode == "multiply"
    codes = param.data
    counts = counts.to(device = inputs.device)
    op = _register_op()
    if op is not None:
        g = glob if glob is not None else codes.new_empty((0,), dtype = torch.float32)
        args = (inputs, codes, scales, g, counts, fmt, bool(transpose_b), multiply)
        return _call_op(op, "packed_experts_add_mm_v1", addend, args)
    return torch.compiler.disable(_PackedGroupedLinear.apply)(
        inputs, codes, scales, glob, counts, fmt, bool(transpose_b), multiply, addend,
    )


# RTN quantizers: rows quantized along K, the last dim of (E, N, K); pass the stack in that layout.

def _round_e2m1(y):
    a = y.abs().clamp(max = _E2M1_MAX)
    grid = torch.tensor(_E2M1, dtype = a.dtype, device = a.device)
    # Index of the nearest grid point; ties go to the lower index unless it is odd (round half to even code).
    idx = torch.bucketize(a, (grid[1:] + grid[:-1]) / 2, right = False)
    mid = (grid[1:] + grid[:-1]) / 2
    tie = (idx < 7) & (a == mid[idx.clamp(max = 6)]) & (idx % 2 == 1)
    idx = torch.where(tie, idx + 1, idx)
    sign = (y < 0) & (idx > 0)
    return (idx | (sign.to(idx.dtype) << 3)).to(torch.uint8)


def _pack_nibbles(codes):
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()


NVFP4_WEIGHT_QUANT_ENV = "UNSLOTH_NVFP4_WEIGHT_QUANT"   # same name and values as Studio's NVFP4 quantiser
_E4M3_MAX_4OVER6 = 256.0   # 4over6 E4M3 top: the largest max/4 block scale (256 * 6 / 4 = 384) still fits 448
_NVFP4_METHODS = {
    "max6": "max6", "max/6": "max6", "rtn": "max6", "torchao": "max6", "off": "max6", "0": "max6",
    "4over6": "4over6", "4/6": "4over6", "four_over_six": "4over6", "fouroversix": "4over6", "on": "4over6",
    "1": "4over6",
}


def nvfp4_weight_quant_method(method = None):
    """max6: block max mapped to 6; 4over6 (default): per block the lower-MSE of max to 6 or 4, arXiv 2512.02010."""
    raw = method if method is not None else os.environ.get(NVFP4_WEIGHT_QUANT_ENV, "")
    value = str(raw).strip().lower().replace("-", "_").replace(" ", "")
    if value == "":
        return "4over6"
    if value not in _NVFP4_METHODS:
        raise ValueError(f"Unsloth: {NVFP4_WEIGHT_QUANT_ENV}={raw!r} is not one of max6, 4over6")
    return _NVFP4_METHODS[value]


def _nvfp4_block_candidate(blocks, bmax, g, top):
    """Codes, e4m3 scales and fp32 decode with the block max mapped to top; g broadcasts to bmax."""
    s = (bmax / top * g).clamp(max = _E4M3_MAX).to(torch.float8_e4m3fn)
    decode = s.to(torch.float32) / g
    y = torch.where(decode[..., None] > 0, blocks / decode[..., None], torch.zeros_like(blocks))
    return _round_e2m1(y), s, decode


def _e2m1_codes_to_float(codes):
    lut = torch.tensor(_E2M1, dtype = torch.float32, device = codes.device)
    values = lut[(codes & 7).long()]
    return torch.where((codes & 8).bool(), -values, values)


def _e2m1_magnitude(a):
    """Nearest E2M1 value of a >= 0: steps 0.5, 1, 2; round-half-even lands on the even code at midpoints."""
    a = a.clamp(max = _E2M1_MAX)
    step = torch.where(a < 2.0, 0.5, torch.where(a < 4.0, 1.0, 2.0)).to(a.dtype)
    return torch.round(a / step) * step


def _block_error(ax, decode):
    """Squared error per block of |x| (ax); the sign drops out, so it equals the error of the signed codes."""
    d = decode[..., None]
    y = torch.where(d > 0, ax / d, torch.zeros_like(ax))
    return ((_e2m1_magnitude(y) * d - ax) ** 2).sum(dim = -1)


def _nvfp4_pick_scales(blocks, bmax, g, method):
    """Per-block codes and e4m3 scales under global scale g; 4over6 ties keep max mapped to 6."""
    if method == "max6":
        q, s, _ = _nvfp4_block_candidate(blocks, bmax, g, _E2M1_MAX)
        return q, s
    codes6 = (bmax / _E2M1_MAX * g).clamp(max = _E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
    codes4 = (bmax / 4.0 * g).clamp(max = _E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
    ax = blocks.abs()
    err6 = _block_error(ax, codes6.view(torch.float8_e4m3fn).to(torch.float32) / g)
    err4 = _block_error(ax, codes4.view(torch.float8_e4m3fn).to(torch.float32) / g)
    s = torch.where(err4 < err6, codes4, codes6).view(torch.float8_e4m3fn)
    del ax, err6, err4
    d = (s.to(torch.float32) / g)[..., None]
    return _round_e2m1(torch.where(d > 0, blocks / d, torch.zeros_like(blocks))), s


def quantize_experts_nvfp4(rows, dtype = torch.bfloat16, transposed = False, chunk_experts = 8, method = None):
    """compressed-tensors NVFP4 of (E, N, K), one global scale per expert; decode is e2m1 * scale / global."""
    method = nvfp4_weight_quant_method(method)
    top = _E4M3_MAX_4OVER6 if method == "4over6" else _E4M3_MAX
    E, N, K = rows.shape
    if K % NVFP4_GROUP:
        raise ValueError(f"Unsloth: NVFP4 needs K divisible by {NVFP4_GROUP}, got {K}")
    codes = torch.empty((E, N, K // 2), dtype = torch.uint8, device = rows.device)
    scales = torch.empty((E, N, K // NVFP4_GROUP), dtype = torch.float8_e4m3fn, device = rows.device)
    glob = torch.empty((E, 1), dtype = torch.float32, device = rows.device)
    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        n = e1 - e0
        step = _expert_row_step(n, K)
        if N <= step:
            w = rows[e0:e1].to(torch.float32)
            amax = w.abs().amax(dim = (1, 2))
        else:
            # Max is exact in any order, so the tiled amax gives the same global scale.
            w = None
            amax = torch.zeros(n, dtype = torch.float32, device = rows.device)
            for r0 in range(0, N, step):
                amax = torch.maximum(amax, rows[e0:e1, r0:r0 + step].to(torch.float32).abs().amax(dim = (1, 2)))
        g = torch.where(amax > 0, (top * _E2M1_MAX) / amax, torch.ones_like(amax))
        # A tiny amax overflows the global scale to inf, and zero blocks would then decode 0 * inf = NaN.
        g = g.clamp(max = 2.0 ** 127)
        glob[e0:e1, 0] = g
        for r0 in range(0, N, step):
            r1 = min(N, r0 + step)
            tile = w if w is not None else rows[e0:e1, r0:r1].to(torch.float32)
            blocks = tile.view(n, r1 - r0, K // NVFP4_GROUP, NVFP4_GROUP)
            bmax = blocks.abs().amax(dim = -1)
            q, s = _nvfp4_pick_scales(blocks, bmax, g[:, None, None], method)
            codes[e0:e1, r0:r1] = _pack_nibbles(q.reshape(n, r1 - r0, K))
            scales[e0:e1, r0:r1] = s
            del tile, blocks, bmax, q, s
        del w
    return Nvfp4ExpertParam(codes, packed_scales = scales, packed_global = glob, packed_transposed = transposed,
                            packed_dtype = dtype)


def _mx_exponent(bmax, emax_elem):
    # OCP MX: shared exponent floor(log2(amax)) - emax of the element type, clamped to e8m0 [-127, 127].
    e = torch.floor(torch.log2(bmax.clamp(min = 2.0 ** -126))) - emax_elem
    e = torch.where(bmax > 0, e, torch.full_like(e, -127.0))
    return e.clamp(-127, 127)


def _mx_scale_down(w, e):
    # Scale by powers >= 1: subnormal 2**-127 may flush to 0 (0 / 0 = NaN), and CUDA exp2(-127) returns 2**-126.
    return w * torch.exp2((-e).clamp_min(0))[..., None] / torch.exp2(e.clamp_min(0))[..., None]


MXFP4_WEIGHT_QUANT_ENV = "UNSLOTH_MXFP4_WEIGHT_QUANT"   # same name and values as unsloth's MXFP4 quantiser
_MXFP4_METHODS = {
    "rtn": "rtn", "ocp": "rtn", "off": "rtn", "0": "rtn",
    "mse": "mse", "search": "mse", "on": "mse", "1": "mse",
}
_MXFP4_DEFAULT_METHOD = "mse"


def mxfp4_weight_quant_method(method = None):
    """mse (default): per block the lower-error of the OCP exponent and the next up; rtn: OCP exponent only."""
    raw = method if method is not None else os.environ.get(MXFP4_WEIGHT_QUANT_ENV, "")
    value = str(raw).strip().lower().replace("-", "_").replace(" ", "")
    if value == "":
        return _MXFP4_DEFAULT_METHOD
    if value not in _MXFP4_METHODS:
        raise ValueError(f"Unsloth: {MXFP4_WEIGHT_QUANT_ENV}={raw!r} is not one of rtn, mse")
    return _MXFP4_METHODS[value]


def _mxfp4_pick_exponents(w, method):
    """Codes and e8m0 exponents of fp32 (..., 32) blocks w."""
    bmax = w.abs().amax(dim = -1)
    e = _mx_exponent(bmax, 2)
    if method == "mse":
        # Only a block whose max clips at e can gain from e + 1: below that the e + 1 grid is a subset of the e grid.
        idx = ((bmax > _E2M1_MAX * torch.exp2(e)) & (e < 127)).nonzero(as_tuple = True)
        if idx[0].numel():
            ax, ec = w[idx].abs(), e[idx]
            e[idx] = torch.where(_block_error(ax, torch.exp2(ec + 1)) < _block_error(ax, torch.exp2(ec)), ec + 1, ec)
    return _round_e2m1(_mx_scale_down(w, e)), e


def quantize_experts_mxfp4(rows, dtype = torch.bfloat16, transposed = False, chunk_experts = 8, method = None):
    from unsloth_zoo.mxfp4_dequant import Mxfp4ExpertParam
    method = mxfp4_weight_quant_method(method)
    E, N, K = rows.shape
    if K % MX_GROUP:
        raise ValueError(f"Unsloth: MXFP4 needs K divisible by {MX_GROUP}, got {K}")
    G = K // MX_GROUP
    blocks = torch.empty((E, N, G, 16), dtype = torch.uint8, device = rows.device)
    scales = torch.empty((E, N, G), dtype = torch.uint8, device = rows.device)
    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        step = _expert_row_step(e1 - e0, K)
        for r0 in range(0, N, step):
            r1 = min(N, r0 + step)
            w = rows[e0:e1, r0:r1].to(torch.float32).view(e1 - e0, r1 - r0, G, MX_GROUP)
            q, e = _mxfp4_pick_exponents(w, method)
            blocks[e0:e1, r0:r1] = _pack_nibbles(q)
            scales[e0:e1, r0:r1] = (e + 127).to(torch.uint8)
            del w, q, e
    return Mxfp4ExpertParam(blocks, mxfp4_scales = scales, mxfp4_transposed = transposed, mxfp4_dtype = dtype)


def quantize_experts_mxfp8(rows, dtype = torch.bfloat16, transposed = False, chunk_experts = 8):
    """RTN MXFP8 (OCP: e4m3 + e8m0 per 32) of an (E, N, K) stack."""
    E, N, K = rows.shape
    if K % MXFP8_GROUP:
        raise ValueError(f"Unsloth: MXFP8 needs K divisible by {MXFP8_GROUP}, got {K}")
    G = K // MXFP8_GROUP
    codes = torch.empty((E, N, K), dtype = torch.uint8, device = rows.device)
    scales = torch.empty((E, N, G), dtype = torch.uint8, device = rows.device)
    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        w = rows[e0:e1].to(torch.float32).view(e1 - e0, N, G, MXFP8_GROUP)
        e = _mx_exponent(w.abs().amax(dim = -1), 8)
        y = _mx_scale_down(w, e).clamp(-_E4M3_MAX, _E4M3_MAX)
        codes[e0:e1] = y.to(torch.float8_e4m3fn).view(torch.uint8).reshape(e1 - e0, N, K)
        scales[e0:e1] = (e + 127).to(torch.uint8)
    return Mxfp8ExpertParam(codes, packed_scales = scales, packed_transposed = transposed, packed_dtype = dtype)



FP8_BLOCK = (128, 128)


def quantize_experts_fp8_block(rows, dtype = torch.bfloat16, transposed = False, block = FP8_BLOCK, chunk_experts = 8):
    E, N, K = rows.shape
    bn, bk = int(block[0]), int(block[1])
    P, Q = -(-N // bn), -(-K // bk)
    codes = torch.empty((E, N, K), dtype = torch.uint8, device = rows.device)
    scales = torch.empty((E, P, Q), dtype = torch.float32, device = rows.device)
    # Native half reductions are costly on some CPUs. Keep the original fp32
    # path for autograd as well, including the division of tied amax gradients.
    native = rows.is_cuda and not rows.requires_grad and rows.dtype in (torch.float16, torch.bfloat16)
    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        w = rows[e0:e1] if native else rows[e0:e1].float()
        if P * bn != N or Q * bk != K:  # ragged edge tiles: zero padding never raises a tile's amax
            w = torch.nn.functional.pad(w, (0, Q * bk - K, 0, P * bn - N))
        tiles = w.view(e1 - e0, P, bn, Q, bk)
        # The maximum is an input magnitude. Widen only the maxima, then let
        # the fp32 scale promote the division without a full fp32 input copy.
        amax = tiles.abs().amax(dim = (2, 4)).float()
        scale = torch.where(amax > 0, amax / _E4M3_MAX, torch.ones_like(amax))
        q = (tiles / scale[:, :, None, :, None]).clamp_(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
        codes[e0:e1] = q.view(torch.uint8).view(e1 - e0, P * bn, Q * bk)[:, :N, :K]
        scales[e0:e1] = scale
        del w, tiles, q
    return Fp8BlockExpertParam(
        codes, packed_scales = scales, packed_block = (bn, bk), packed_transposed = transposed, packed_dtype = dtype,
    )


EXPERTS_QUANTIZE_ENV = "UNSLOTH_MOE_EXPERTS_QUANTIZE"
EXPERTS_QUANTIZE_FORMATS = ("nvfp4", "mxfp4", "nf4", "fp8_block")
_STACK_NAMES = (("gate_up_proj", "gate_up"), ("down_proj", "down"))


def experts_quantize_format():
    value = os.environ.get(EXPERTS_QUANTIZE_ENV, "").strip().lower()
    if value in ("", "0", "off", "false", "none", "no"):
        return None
    if value not in EXPERTS_QUANTIZE_FORMATS:
        raise ValueError(
            f"Unsloth: {EXPERTS_QUANTIZE_ENV}={value!r} is not one of {', '.join(EXPERTS_QUANTIZE_FORMATS)}"
        )
    return value


def stack_rows_are_transposed(experts, name, proj_type, param = None):
    """True for an (E, K, N) stack (gpt-oss), False for (E, N, K) (Qwen / Mixtral), None when unknown."""
    from unsloth_zoo.temporary_patches.moe_utils import preprocess_weight
    param = getattr(experts, name, None) if param is None else param
    shape = tuple(getattr(param, "_original_shape", None) or param.shape)
    hidden = getattr(experts, "hidden_dim", None) or getattr(experts, "hidden_size", None)
    if hidden is None:
        down = getattr(experts, "down_proj", None)
        dshape = tuple(getattr(down, "_original_shape", None) or down.shape)
        hidden = dshape[1] if proj_type == "down" else None
        if hidden is None:
            return None
    meta = torch.empty(shape, device = "meta")
    try:
        weight = preprocess_weight(meta, proj_type, int(hidden), getattr(experts, "_unsloth_model_type", None),
                                   experts_module = experts)
    except Exception:
        return None
    if weight is meta or (weight.shape == meta.shape and weight.stride() == meta.stride()):
        return True
    flipped = meta.transpose(-2, -1)
    if weight.shape == flipped.shape and weight.stride() == flipped.stride():
        return False
    return None


def iter_dense_expert_stacks(model):
    for name, module in model.named_modules():
        params = module._parameters
        stacks = [params.get(n) for n, _ in _STACK_NAMES]
        if any(p is None for p in stacks):
            continue
        if all(
            type(p) is torch.nn.Parameter and p.dim() == 3 and p.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and p.device.type != "meta"
            for p in stacks
        ):
            yield name, module


def _quantize_nf4_stack(value, dtype, module):
    from unsloth_zoo.temporary_patches.moe_utils_bnb4bit import _make_expert_params4bit
    p = _make_expert_params4bit(
        value.to(dtype).contiguous(), requires_grad = False, blocksize = 64, quant_type = "nf4",
        compress_statistics = False, quant_storage = torch.uint8, module = module,
    )
    p._original_shape = value.shape
    return p


def _nf4_device_ok(param):
    return param.is_cuda


def quantize_moe_expert_stacks(model, fmt, dtype = None, summary = None):
    """Quantizes frozen 16-bit expert stacks in place, returns the count; summary gets converted, dense, unrouted."""
    if fmt not in EXPERTS_QUANTIZE_FORMATS:
        raise ValueError(f"Unsloth: unknown expert quantization {fmt!r}")
    replaced = 0
    dense = {}
    unrouted = []

    def keep_dense(reason, experts):
        stacks = [experts._parameters[name] for name, _ in _STACK_NAMES]
        entry = dense.setdefault(reason, [0, 0])
        entry[0] += len(stacks)
        entry[1] += sum(p.numel() * p.element_size() for p in stacks)

    for module_name, experts in list(iter_dense_expert_stacks(model)):
        plan = []
        for name, proj in _STACK_NAMES:
            param = experts._parameters[name]
            transposed = stack_rows_are_transposed(experts, name, proj)
            if transposed is None:
                plan = []
                break
            plan.append((name, param, transposed))
        if not plan:
            keep_dense("unknown layout", experts)
            continue
        if fmt == "nf4" and not _nf4_device_ok(plan[0][1]):
            keep_dense("not on a CUDA device (bitsandbytes quantizes there)", experts)
            continue
        if fmt in ("nvfp4", "mxfp4"):
            mult = 16 if fmt == "nvfp4" else 32
            if any((p.shape[-2] if t else p.shape[-1]) % mult for _, p, t in plan):
                keep_dense(f"contraction dim not a multiple of {mult}", experts)
                continue
        new = {}
        had_quant_state = "quant_state" in experts.__dict__
        with torch.no_grad():
            for name, param, transposed in plan:
                compute = dtype or param.dtype
                if fmt == "nf4":
                    new[name] = _quantize_nf4_stack(param.data, compute, experts)
                    continue
                rows = param.data.transpose(-2, -1) if transposed else param.data
                quantize = {
                    "nvfp4": quantize_experts_nvfp4, "mxfp4": quantize_experts_mxfp4, "fp8_block": quantize_experts_fp8_block,
                }[fmt]
                new[name] = quantize(rows, compute, transposed = transposed)
        for name, value in new.items():
            experts._parameters[name] = value
        if fmt == "nf4":
            try:
                from unsloth_zoo.temporary_patches.moe_utils_bnb4bit import _expert_forward_is_handled
                failure = None if _expert_forward_is_handled(experts) else "forward not routed for 4-bit stacks"
            except Exception as error:
                failure = f"{type(error).__name__}: {error}"
            if failure is not None:
                # A 4-bit stack under a forward that was not routed for it would compute garbage.
                for name, param, _ in plan:
                    experts._parameters[name] = param
                if not had_quant_state:
                    experts.__dict__.pop("quant_state", None)
                keep_dense("NF4 routing failed", experts)
                unrouted.append(f"{module_name or type(experts).__name__}: {failure}")
                continue
        replaced += len(new)
    if summary is not None:
        summary["converted"] = replaced
        summary["dense"] = dense
        summary["unrouted"] = unrouted
    return replaced


def packed_expert_memory(model):
    out = {}
    for module in model.modules():
        for param in module._parameters.values():
            if isinstance(param, _PackedExpertParam):
                out[param.packed_format] = out.get(param.packed_format, 0) + param.nbytes_packed()
    return out
