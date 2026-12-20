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

"""Apple GPU neural accelerators (NAX) and the MLX dispatch gaps unsloth routes around."""

import functools
import hashlib
import itertools
import json
import logging
import mmap
import os
import platform
import re
import subprocess
import sys
from contextvars import ContextVar
from threading import Lock
from typing import NamedTuple

import mlx.core as mx


logger = logging.getLogger(__name__)


def _source_probe_key(prefix, *files):
    h = hashlib.sha256()
    for path in files:
        with open(path, "rb") as f:
            h.update(f.read())
    return f"{prefix}:{h.hexdigest()[:12]}"


_SCOPED_MOE_TRACE = ContextVar("scoped_moe_trace", default = False)


def _first_use(probe, *args):
    if not _SCOPED_MOE_TRACE.get():
        return probe(*args)


class _DeferredFirstUse(Exception):
    pass


def _cache_first_use(probe):
    @functools.cache
    def cached(*args):
        verdict = _first_use(probe, *args)
        if verdict is None:
            raise _DeferredFirstUse
        return verdict

    @functools.wraps(probe)
    def verified(*args):
        try:
            return cached(*args)
        except _DeferredFirstUse:
            return False

    verified.cache_clear, verified.cache_info = cached.cache_clear, cached.cache_info
    return verified


# Mirrors MLX's `is_nax_available`, which Python cannot call: needs macOS 26.2 and GPU generation 17, or 18 for the `p` class.
_MIN_MACOS = (26, 2)
_GPU_ARCHITECTURE_PATTERN = re.compile(r"applegpu_g(\d+)([a-z])")


def _gpu_architecture():
    try:
        info = mx.device_info(mx.gpu)
    except RuntimeError:
        return ""
    return str(info.get("architecture", ""))


def _gpu_generation():
    match = _GPU_ARCHITECTURE_PATTERN.fullmatch(_gpu_architecture())
    return int(match.group(1)) if match else None


@functools.cache
def _nax_gpu():
    if platform.system() != "Darwin" or not mx.metal.is_available():
        return False
    try:
        release = tuple(int(part) for part in platform.mac_ver()[0].split(".")[:2])
    except ValueError:
        return False
    match = _GPU_ARCHITECTURE_PATTERN.fullmatch(_gpu_architecture())
    if match is None or release < _MIN_MACOS:
        return False
    return int(match.group(1)) >= (18 if match.group(2) == "p" else 17)


@functools.cache
def _stock_nax_kernels():
    # A wheel built for macOS below 26.2 compiles MLX_METAL_NO_NAX and ships none.
    path = os.path.join(os.path.dirname(mx.__file__), "lib", "mlx.metallib")
    try:
        with open(path, "rb") as file, mmap.mmap(file.fileno(), 0, access = mmap.ACCESS_READ) as data:
            return data.find(b"_nax_") >= 0
    except (OSError, ValueError):
        return False


def nax_available():
    """Whether stock MLX dispatches its NAX kernels here. `UNSLOTH_MLX_NAX=0` turns every route off."""
    return _nax_gpu() and _stock_nax_kernels() and os.environ.get("UNSLOTH_MLX_NAX", "1") != "0"


class Gap(NamedTuple):
    open_in: tuple  # MLX releases measured to leave the gap open
    closed_on_main: bool


# MLX releases whose stock dispatch zoo mirrors were checked against: one per mlx pin in pyproject.toml.
MLX_DISPATCH_VERSIONS = ("0.32.5", "0.33.0")


def stock_qmm_mirrored():
    """Whether zoo's copies of stock NAX quantized matmul dispatch hold; mlx 0.33.0's opt-in MLX_ENABLE_INT8_QMM sends
    it through int8 kernels they do not model."""
    from .attention import mlx_setting

    if mx.__version__ not in MLX_DISPATCH_VERSIONS:
        return False
    return mx.__version__ == "0.32.5" or not mlx_setting("MLX_ENABLE_INT8_QMM", 0)   # 0.32.5 has no int8 qmm


def stock_few_rows(N, K, group_size, bits):
    """The fewest half-precision rows, up to 16, where stock's affine `qmv_nax` measured faster than the lane kernel, or None."""
    if (not _nax_gpu() or not _stock_nax_kernels() or not stock_qmm_mirrored() or bits not in (4, 5, 6, 8)
            or group_size not in (32, 64) or N < 512 or N % 32 or K < 1024 or K % 128):
        return None
    return 4 if bits == 4 else 6


# A gap stays open only while MLX main has not closed it; releases absent from `open_in`, including the first fixed one
# and older unmeasured ones, turn the route off.
_GAPS = {
    # Without NAX, mlx runs qmv_mma up to 16 rows on large aligned layers (4787), then qmv_wide or qmm_t_splitk.
    "small_m_qmm_simd": Gap(open_in = MLX_DISPATCH_VERSIONS, closed_on_main = False),
    # MLX's sorted gather kernel runs 32-row tiles below 64 rows per expert, with two barriers per K step.
    "sorted_gather_qmm": Gap(open_in = MLX_DISPATCH_VERSIONS, closed_on_main = False),
    # Without NAX, training-sized qmm runs 32x32 tiles; 64x64 ones (open PR 4826) or a dense GEMM run faster.
    "dense_train_qmm": Gap(open_in = MLX_DISPATCH_VERSIONS, closed_on_main = False),
}


def gap_open(name):
    gap = _GAPS[name]
    return mx.__version__ in gap.open_in or not gap.closed_on_main


_PROBE_PATH = os.path.join(os.path.expanduser("~"), ".cache", "unsloth", "mlx_nax_probes.json")
_PROBE_TIMEOUT = 60
_PROBES = {}
_PROBE_LOCK = Lock()


@functools.cache
def _os_build():
    try:
        return subprocess.run(["sysctl", "-n", "kern.osversion"], capture_output = True,
                              text = True, timeout = 5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _stored_probes():
    try:
        with open(_PROBE_PATH) as file:
            stored = json.load(file)
        return stored if isinstance(stored, dict) else {}
    except (OSError, ValueError):
        return {}


def _store_probe(entry, passed):
    stored = _stored_probes()
    stored[entry] = passed
    try:
        os.makedirs(os.path.dirname(_PROBE_PATH), exist_ok = True)
        temporary = f"{_PROBE_PATH}.{os.getpid()}"
        with open(temporary, "w") as file:
            json.dump(stored, file)
        os.replace(temporary, _PROBE_PATH)
    except OSError:
        pass


def _run_probe(module, function):
    # `-I` keeps the working directory off the child's path: it imports only what this process can.
    paths = [os.path.abspath(path) for path in sys.path if path]
    code = (f"import sys; sys.path[:] = {paths!r}; import importlib; "
            f"getattr(importlib.import_module({module!r}), {function!r})()")
    try:
        # Stored verdicts are about stock's float dispatch, which an inherited opt-in int8 qmm would replace.
        result = subprocess.run([sys.executable, "-I", "-c", code], capture_output = True, text = True,
                                timeout = _PROBE_TIMEOUT, env = {**os.environ, "MLX_ENABLE_INT8_QMM": "0"})
    except subprocess.TimeoutExpired:
        return None
    except OSError as error:
        return f"{type(error).__name__}: {error}"
    if result.returncode == 0:
        return ""
    lines = (result.stderr or result.stdout or "").strip().splitlines()
    return lines[-1] if lines else f"exit code {result.returncode}"


@functools.cache  # read per call, a verify block of a sparse model spends more time here than on the GPU
def _probe_build():
    return f"{platform.mac_ver()[0]}|{_os_build()}|{mx.__version__}|{_gpu_architecture()}"


def kernel_probe_passed(key: str, module: str, function: str, available = None) -> bool:
    """Run the probe in a subprocess to isolate Metal build aborts."""
    try:
        if not (available or nax_available)():
            return False
        reader = "tensor" if nax_available() else "simd"
        entry = f"{_probe_build()}|{reader}|{module}.{function}|{key}"
        with _PROBE_LOCK:
            if entry not in _PROBES:
                passed = _stored_probes().get(entry)
                if not isinstance(passed, bool):
                    failure = _run_probe(module, function)
                    passed = failure == ""
                    if failure is not None:  # a timeout is retried by the next process
                        _store_probe(entry, passed)
                    if not passed:
                        logger.warning("kernel %s failed its probe (%s); the native path stays in use",
                                       key, failure or "timed out")
                _PROBES[entry] = passed
            return _PROBES[entry]
    except Exception as error:
        logger.warning("kernel %s could not be probed (%s); the native path stays in use", key, error)
        return False


_QMM_HEADER = """
#include <metal_tensor>
#include <metal_type_traits>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""


# Prefill x @ W^T with int8 activations (oMLX QxA8 design); activation groups at most 64 wide become int8 codes with
# fp32 scale sa; codes under 8 bits enter as is, bias unchanged; 8-bit codes centred (q - 128) with bias b + 128 * s,
# applied as two matmuls so it is never rounded.
_INT8_QMM_GROUP_SIZES = (32, 64, 128)
_INT8_QMM_BITS = (2, 3, 4, 5, 6, 8)


def _int8_qmm_activation_group(group_size):
    return min(group_size, 64)


_INT8_QMM_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
"""

# With 32-bit K and 8-bit codes, two factors bounded by 2**32 leave ample FP32 headroom.
_INT8_BF16_OPERAND_LIMIT = 2.0 ** 32
# One threadgroup per row, a simdgroup per quant group; each lane reads a quarter of a group (16 codes, or 8 for 32-wide
# groups); 4-bit even and odd nibbles are separate steps, so activations are stored k, k+2, k+4, k+6; a non-finite group
# gets a NaN scale so output keeps NaN.
_INT8_ACTIVATION_QUANTIZE_SOURCE = """
    constexpr int GW = K / GS;
    constexpr int GP = (GW + 15) / 16 * 16;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.x;
    const uint M = x_shape[0];
    const device T* xr = x + ulong(row) * K;
    device int8_t* qr = qa + ulong(row) * K;
    auto slot = [](uint k) {
        if (BITS != 4) return k;
        const uint r = k & 15;
        return (k & ~15u) | (((r >> 3) * 2 + (r & 1)) * 4 + ((r & 7) >> 1));
    };
    bool in_range = true;
    for (uint gw = simd; gw < GW; gw += 8) {
        float u = 0.0f;
        for (uint g = gw * (GS / AG); g < (gw + 1) * (GS / AG); ++g) {
            float v[AG / 32];
            uint amax_bits = 0;
            bool finite = true;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < AG / 32; ++i) {
                v[i] = float(xr[g * AG + lane + 32 * i]);
                amax_bits = max(amax_bits, as_type<uint>(v[i]) & 0x7fffffffu);
                finite = finite && isfinite(v[i]);
            }
            // Preserve a nonzero magnitude even when Metal arithmetic flushes subnormals.
            amax_bits = simd_max(amax_bits);
            const float amax = as_type<float>(amax_bits);
            finite = !simd_any(!finite);
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            int sum = 0;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < AG / 32; ++i) {
                const int q = int(clamp(rint(v[i] * inv), -127.0f, 127.0f));
                qr[g * AG + slot(lane + 32 * i)] = int8_t(q);
                sum += q;
            }
            const float scale = finite ? amax / 127.0f : NAN;
            in_range &= finite && amax <= LIMIT &&
                (amax_bits == 0 || (isfinite(scale) && scale > 0.0f && isfinite(inv) && inv > 0.0f));
            u += scale * float(simd_sum(sum));
            if (lane == 0) sa[ulong(g) * M + row] = scale;
        }
        if (lane == 0) {
            uh[ulong(row) * GP + gw] = bfloat(u);
            ul[ulong(row) * GP + gw] = bfloat(u - float(bfloat(u)));
        }
    }
    if (simd == 0 && lane < GP - GW) {
        uh[ulong(row) * GP + GW + lane] = bfloat(0.0f);
        ul[ulong(row) * GP + GW + lane] = bfloat(0.0f);
    }
    if (lane == 0) valid[ulong(row) * 8 + simd] = in_range;
"""

# A simdgroup computes 2 x 16 rows by 32 columns; bias matmul needs bf16 operands (fp32 would change it); GATHER: rows
# sorted by expert, starts/tiles mark each expert; MAP: row i uses row `rmap[i]` of quantized x; rows past the valid
# range reload the last valid row and are never stored.
_INT8_QMM_SOURCE = """
    static_assert(sizeof(T) == 2, "16-bit activations, scales and biases only");
    constexpr int G = K / AG;
    constexpr int GW = K / GS;
    constexpr int WORDS = AG * BITS / 32;
    constexpr int RUN = WORDS / 4;   // words of a lane's run, at 4 and 8 bits
    constexpr bool STREAM = BITS != 4 && BITS != 8;
    constexpr int RUN_BITS = AG / 4 * BITS;
    constexpr int BM = 32 * WM;
    constexpr int BN = 32 * WN;
    const int M = qa_shape[0];
    const int N = GATHER ? w_shape[1] : w_shape[0];
    const uint simd = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const int tile = int(threadgroup_position_in_grid.y);

    int row_lo = tile * BM, row_hi = min(row_lo + BM, M);
    const device uint* wp = w;
    const device T* sp = scales;
    const device T* bp = biases;
    if (GATHER) {
        const int E = w_shape[0];
        if (tile >= tiles[E]) return;
        int lo = 0, hi = E;   // tiles[lo] <= tile < tiles[hi]
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            if (tiles[mid] <= tile) lo = mid; else hi = mid;
        }
        row_lo = starts[lo] + (tile - tiles[lo]) * BM;
        row_hi = min(row_lo + BM, starts[lo + 1]);
        wp += ulong(lo) * N * (G * WORDS);
        sp += ulong(lo) * N * GW;
        bp += ulong(lo) * N * GW;
    }

    // The matmul fragments' lane layout.
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const int cx = fn >> 2;
    const int row_base = row_lo + int(simd % WM) * 32 + fm;
    const int col_base = int(threadgroup_position_in_grid.x) * BN + int(simd / WM) * 32;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();
    auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();

    int rows[4];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 4; ++i) rows[i] = min(row_base + i * 8, row_hi - 1);   // rows +0, +8, +16, +24
    int arow[4];   // where each row's activations were quantized
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 4; ++i) arow[i] = MAP ? int(rmap[rows[i]]) : rows[i];
    float out[2][16];
    _Pragma("clang loop unroll(full)")
    for (int h = 0; h < 2; ++h)
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 16; ++e) out[h][e] = 0.0f;
    const device uint* wlane = wp + ulong(col_base + fm) * (G * WORDS);
    const device T* slane = sp + ulong(col_base + fn) * GW;
    float s[8], scale[4];
    auto load_scales = [&](int g) {
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 8; ++j)   // columns fn + (j & 3) + (j >> 2) * 16
            s[j] = float(slane[((j & 3) + (j >> 2) * 16) * GW + g / (GS / AG)]);
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) scale[i] = sa[ulong(g) * M + arow[i]];
    };

    for (int g = 0; g < G; ++g) {
        constexpr bool EARLY = BITS == 4 || BITS == 6;   // scales before the matmuls or after them: measured
        if (EARLY) load_scales(g);
        uint4 wv[4];
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < 4; ++q) {   // columns +0, +8, +16, +24
            const device uint* wr = wlane + ulong((q & 1) * 8 + (q >> 1) * 16) * (G * WORDS) + g * WORDS;
            wv[q] = uint4(0u);
            if (STREAM) {   // 2-, 3-, 5- and 6-bit codes: the words holding the run, realigned to its first bit
                const device uint* p = wr + (cx * RUN_BITS >> 5);
                const uint s0 = cx * RUN_BITS & 31;
                wv[q].x = p[0];
                if (s0 + RUN_BITS > 32) wv[q].y = p[1];
                if (s0 + RUN_BITS > 64) wv[q].z = p[2];
                if (s0) wv[q] = uint4((wv[q].x >> s0) | (wv[q].y << (32 - s0)),
                                      (wv[q].y >> s0) | (wv[q].z << (32 - s0)), wv[q].z >> s0, 0u);
            }
            else if (RUN == 4) wv[q] = ((const device uint4*)wr)[cx];
            else if (RUN == 2) wv[q].xy = ((const device uint2*)wr)[cx];
            else wv[q].x = wr[cx];
            if (BITS == 8) wv[q] ^= uint4(0x80808080u);
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < AG / 16; ++t) {
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < 4; ++q) {
                const int base = (q >> 1) * 8 + (q & 1) * 4;
                char4 c;
                if (STREAM) {
                    const int o = t * 4 * BITS, i = o >> 5, sh = o & 31;
                    const uint f = sh ? (wv[q][i] >> sh) | (wv[q][i + 1] << (32 - sh)) : wv[q][i];
                    constexpr uint m = (1u << BITS) - 1;
                    c = as_type<char4>((f & m) | ((f << (8 - BITS)) & (m << 8))
                                       | ((f << (16 - 2 * BITS)) & (m << 16)) | ((f << (24 - 3 * BITS)) & (m << 24)));
                }
                else c = BITS == 8 ? as_type<char4>(wv[q][t])
                                   : as_type<char4>(((t & 1) ? wv[q][t >> 1] >> 4 : wv[q][t >> 1]) & 0x0f0f0f0fu);
                ct_b[base] = c.x; ct_b[base + 1] = c.y; ct_b[base + 2] = c.z; ct_b[base + 3] = c.w;
            }
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < 2; ++h) {
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < 2; ++r) {
                    const char4 c = as_type<char4>(*(const device uint*)(qa + ulong(arow[h * 2 + r]) * K
                                                                        + g * AG + cx * (AG / 4) + t * 4));
                    ct_a[r * 4] = c.x; ct_a[r * 4 + 1] = c.y; ct_a[r * 4 + 2] = c.z; ct_a[r * 4 + 3] = c.w;
                }
                if (t == 0) { if (h == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1); }
                else if (h == 0) op.run(ct_a, ct_b, acc0);
                else op.run(ct_a, ct_b, acc1);
            }
        }
        if (!EARLY) load_scales(g);
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 16; ++e) {
            const int j = (e & 3) + (e >> 3) * 4, r = (e >> 2) & 1;
            out[0][e] = metal::fma(scale[r], s[j] * float(acc0[e]), out[0][e]);
            out[1][e] = metal::fma(scale[2 + r], s[j] * float(acc1[e]), out[1][e]);
        }
    }
    {
        constexpr int GP = (GW + 15) / 16 * 16;
        constexpr auto bdesc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<bdesc, metal::execution_simdgroup> bop;
        auto bt_a = bop.template get_left_input_cooperative_tensor<bfloat, T, float>();
        auto bt_b = bop.template get_right_input_cooperative_tensor<bfloat, T, float>();
        auto bt_s = bop.template get_right_input_cooperative_tensor<bfloat, T, float>();
        auto bo0 = bop.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(bt_a)>, metal::remove_addrspace_t<decltype(bt_b)>, float>();
        auto bo1 = bop.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(bt_a)>, metal::remove_addrspace_t<decltype(bt_b)>, float>();
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 16; ++e) { bo0[e] = out[0][e]; bo1[e] = out[1][e]; }
        for (int g0 = 0; g0 < GP; g0 += 16) {
            const int k = g0 + cx * 4;
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < 4; ++q) {
                const int base = (q >> 1) * 8 + (q & 1) * 4;
                const ulong at = ulong(col_base + fm + (q & 1) * 8 + (q >> 1) * 16) * GW + k;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) {
                    bt_b[base + i] = k + i < GW ? bp[at + i] : T(0);
                    if (BITS == 8) bt_s[base + i] = k + i < GW ? T(128) * sp[at + i] : T(0);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int part = 0; part < 2; ++part) {
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < 2; ++h) {
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < 2; ++r) {
                        const device bfloat* ur = (part ? ul : uh) + ulong(arow[h * 2 + r]) * GP + k;
                        _Pragma("clang loop unroll(full)")
                        for (int i = 0; i < 4; ++i) bt_a[r * 4 + i] = ur[i];
                    }
                    if (h == 0) bop.run(bt_a, bt_b, bo0); else bop.run(bt_a, bt_b, bo1);
                    if (BITS == 8) { if (h == 0) bop.run(bt_a, bt_s, bo0); else bop.run(bt_a, bt_s, bo1); }
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 16; ++e) { out[0][e] = bo0[e]; out[1][e] = bo1[e]; }
    }
#ifdef UNSLOTH_CHECK_INT8_OUTPUT
    bool finite = true;
#endif
    _Pragma("clang loop unroll(full)")
    for (int h = 0; h < 2; ++h) {
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 16; ++e) {
            const int m = row_base + h * 16 + ((e >> 2) & 1) * 8;
            if (m < row_hi) {
                const T value = T(out[h][e]);
                y[ulong(m) * N + col_base + (e >> 3) * 16 + fn + (e & 3)] = value;
#ifdef UNSLOTH_CHECK_INT8_OUTPUT
                finite &= (as_type<ushort>(value) & EXPONENT) != EXPONENT;
#endif
            }
        }
    }
#ifdef UNSLOTH_CHECK_INT8_OUTPUT
    finite = simd_all(finite);
    if (lane == 0)
        valid[ulong(tile) * (N / 32) * WM + threadgroup_position_in_grid.x * (WM * WN) + simd] = finite;
#endif
"""

_W8A8_ACT_CACHE = ContextVar("w8a8_act_cache", default = None)
_W8A8_CALL_OPTS = ContextVar("w8a8_call_opts", default = (None, None))


def _int8_rowwise_default(gather, bits, group_size, swiglu = False):
    """Single activation-layout predicate shared by every A8 route."""
    return (gather and swiglu) or (not gather and bits == 8 and group_size in _INT8_QMM_GROUP_SIZES)

_W8A8_ACT_SOURCE = """
    constexpr int G = K / GS;
    constexpr int E = GS / 32;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.x;
    const uint M = x_shape[0];
    const device T* xr = x + ulong(row) * K;
    device int8_t* qr = qa + ulong(row) * K;
    if (ROWWISE) {
        threadgroup uint tg_max[8];
        threadgroup bool tg_fin[8];
        uint amax_bits = 0;
        bool finite = true;
        for (uint g = simd; g < G; g += 8) {
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < E; ++e) {
                const float v = float(xr[g * GS + lane + e * 32]);
                amax_bits = max(amax_bits, as_type<uint>(v) & 0x7fffffffu);
                finite = finite && isfinite(v);
            }
        }
        amax_bits = simd_max(amax_bits);
        finite = !simd_any(!finite);
        if (lane == 0) { tg_max[simd] = amax_bits; tg_fin[simd] = finite; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        amax_bits = 0;
        finite = true;
        _Pragma("clang loop unroll(full)")
        for (int s = 0; s < 8; ++s) {
            amax_bits = max(amax_bits, tg_max[s]);
            finite = finite && tg_fin[s];
        }
        const float amax = as_type<float>(amax_bits);
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const float scale = finite ? amax / 127.0f : NAN;
        const bool in_range = finite && amax <= LIMIT &&
            (amax_bits == 0 || (isfinite(scale) && scale > 0.0f && isfinite(inv) && inv > 0.0f));
        for (uint g = simd; g < G; g += 8) {
            int sum = 0;
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < E; ++e) {
                const float v = float(xr[g * GS + lane + e * 32]);
                const int q = int(clamp(rint(v * inv), -127.0f, 127.0f));
                qr[g * GS + lane + e * 32] = int8_t(q);
                sum += q;
            }
            const int gsum = simd_sum(sum);
            if (lane == 0) ra[ulong(g) * M + row] = short(gsum);
        }
        if (simd == 0 && lane == 0) sa[row] = scale;
        if (lane == 0) valid[ulong(row) * 8 + simd] = in_range;
    } else {
        bool in_range = true;
        for (uint g = simd; g < G; g += 8) {
            float vf[E];
            uint amax_bits = 0;
            bool finite = true;
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < E; ++e) {
                vf[e] = float(xr[g * GS + lane + e * 32]);
                amax_bits = max(amax_bits, as_type<uint>(vf[e]) & 0x7fffffffu);
                finite = finite && isfinite(vf[e]);
            }
            amax_bits = simd_max(amax_bits);
            const float amax = as_type<float>(amax_bits);
            finite = !simd_any(!finite);
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            int sum = 0;
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < E; ++e) {
                const int q = int(clamp(rint(vf[e] * inv), -127.0f, 127.0f));
                qr[g * GS + lane + e * 32] = int8_t(q);
                sum += q;
            }
            const float scale = finite ? amax / 127.0f : NAN;
            in_range &= finite && amax <= LIMIT &&
                (amax_bits == 0 || (isfinite(scale) && scale > 0.0f && isfinite(inv) && inv > 0.0f));
            const int gsum = simd_sum(sum);
            if (lane == 0) {
                sa[ulong(g) * M + row] = scale;
                ra[ulong(g) * M + row] = short(gsum);
            }
        }
        if (lane == 0) valid[ulong(row) * 8 + simd] = in_range;
    }
"""

# Transposed W8A8 NAX GEMM (A = 16x16 centered int8 weights, B = 32x16 int8 activations) with in-loop
# affine correction across all MLX affine group sizes and M-first grid ordering for L2 activation reuse.
_W8A8_QMM_SOURCE = """
    static_assert(sizeof(T) == 2, "16-bit activations, scales and biases only");
    constexpr int G = K / GS;
    constexpr int WORDS = GS / 4;
    constexpr int SUBS = GS == 128 ? 2 : 1;
    constexpr int TSTEPS = GS == 32 ? 2 : 4;
    constexpr int LANE_K = GS == 32 ? 8 : 16;
    constexpr int BM = 32 * WM;
    constexpr int BN = 32 * WN;
    constexpr uint32_t CENTER = 0x80808080u;
    const int M = qa_shape[0];
    const int N = w_shape[0];
    const uint simd = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const int sg_m = int(simd) % WM;
    const int sg_n = int(simd) / WM;
    const int tok_base = int(threadgroup_position_in_grid.x) * BM + sg_m * 32;
    const int n_base = int(threadgroup_position_in_grid.y) * BN + sg_n * 32;

    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const int cx = fn >> 2;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();
    auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();

    float cf[2][16];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; ++i)
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 16; ++e) cf[i][e] = 0.0f;

    const int n_lane = n_base + fm;
    const int w_row = G * WORDS;
    const device uint* wbase = w + ulong(n_lane) * w_row;
    const device T* srow = scales + ulong(n_lane) * G;
    const device T* brow = biases + ulong(n_lane) * G;
    const bool vec_ok = (M & 3) == 0;

    int arow[4];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < 4; ++q) arow[q] = min(tok_base + fm + (q & 1) * 8 + (q >> 1) * 16, M - 1);

    for (int g = 0; g < G; ++g) {
        _Pragma("clang loop unroll(full)")
        for (int sub = 0; sub < SUBS; ++sub) {
            uint4 wg[4];
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < 4; ++q) {
                const device uint* wr = wbase + ulong((q & 1) * 8 + (q >> 1) * 16) * w_row + g * WORDS;
                if (GS == 32) {
                    const uint2 w2 = ((const device uint2*)wr)[cx];
                    wg[q] = uint4(w2.x, w2.y, 0u, 0u);
                } else {
                    wg[q] = ((const device uint4*)(wr + sub * 16))[cx];
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TSTEPS; ++t) {
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < 4; ++q) {
                    const int base = (q >> 1) * 8 + (q & 1) * 4;
                    const char4 quad = as_type<char4>(*(const device uint*)(
                        qa + ulong(arow[q]) * K + g * GS + sub * 64 + cx * LANE_K + t * 4));
                    ct_b[base] = quad.x; ct_b[base + 1] = quad.y; ct_b[base + 2] = quad.z; ct_b[base + 3] = quad.w;
                }
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; ++i) {
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < 2; ++r) {
                        const char4 quad = as_type<char4>(wg[i * 2 + r][t] ^ CENTER);
                        ct_a[r * 4] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
                    }
                    if (sub == 0 && t == 0) { if (i == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1); }
                    else if (i == 0) op.run(ct_a, ct_b, acc0);
                    else op.run(ct_a, ct_b, acc1);
                }
            }
        }
        const device short* rrow = ra + ulong(g) * M;
        float r_g[2][4];
        _Pragma("clang loop unroll(full)")
        for (int h = 0; h < 2; ++h) {
            const int t0 = tok_base + h * 16 + fn;
            if (vec_ok) {
                const short4 rv = *(const device short4*)(rrow + min(t0, M - 4));
                _Pragma("clang loop unroll(full)")
                for (int c = 0; c < 4; ++c) r_g[h][c] = float(rv[c]);
            } else {
                _Pragma("clang loop unroll(full)")
                for (int c = 0; c < 4; ++c) r_g[h][c] = float(rrow[min(t0 + c, M - 1)]);
            }
        }
        float swv[2][2], bwv[2][2], cbv[2][2];
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 2; ++i)
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 2; ++r) {
                const ulong off = ulong(r * 8 + i * 16) * G + g;
                swv[i][r] = float(srow[off]);
                bwv[i][r] = float(brow[off]);
                cbv[i][r] = metal::fma(swv[i][r], 128.0f, bwv[i][r]);
            }
        if (ROWWISE) {
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < 16; ++e) {
                const int h = e >> 3, r = (e & 7) >> 2, c = e & 3;
                cf[0][e] = metal::fma(swv[0][r], float(acc0[e]), metal::fma(cbv[0][r], r_g[h][c], cf[0][e]));
                cf[1][e] = metal::fma(swv[1][r], float(acc1[e]), metal::fma(cbv[1][r], r_g[h][c], cf[1][e]));
            }
        } else {
            const device float* arow_s = sa + ulong(g) * M;
            float s_g[2][4];
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < 2; ++h) {
                const int t0 = tok_base + h * 16 + fn;
                if (vec_ok) {
                    const float4 sv = *(const device float4*)(arow_s + min(t0, M - 4));
                    _Pragma("clang loop unroll(full)")
                    for (int c = 0; c < 4; ++c) s_g[h][c] = sv[c];
                } else {
                    _Pragma("clang loop unroll(full)")
                    for (int c = 0; c < 4; ++c) s_g[h][c] = arow_s[min(t0 + c, M - 1)];
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < 16; ++e) {
                const int h = e >> 3, r = (e & 7) >> 2, c = e & 3;
                cf[0][e] = metal::fma(s_g[h][c], metal::fma(swv[0][r], float(acc0[e]), cbv[0][r] * r_g[h][c]), cf[0][e]);
                cf[1][e] = metal::fma(s_g[h][c], metal::fma(swv[1][r], float(acc1[e]), cbv[1][r] * r_g[h][c]), cf[1][e]);
            }
        }
    }
#ifdef UNSLOTH_CHECK_INT8_OUTPUT
    bool finite = true;
#endif
    float sr[2][4];
    if (ROWWISE) {
        _Pragma("clang loop unroll(full)")
        for (int h = 0; h < 2; ++h) {
            const int t0 = tok_base + h * 16 + fn;
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < 4; ++c) sr[h][c] = sa[min(t0 + c, M - 1)];
        }
    }
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; ++i) {
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 16; ++e) {
            const int h = e >> 3, r = (e & 7) >> 2, c = e & 3;
            const int m = tok_base + h * 16 + fn + c;
            if (m < M) {
                const T value = T(ROWWISE ? sr[h][c] * cf[i][e] : cf[i][e]);
                y[ulong(m) * N + n_base + i * 16 + fm + r * 8] = value;
#ifdef UNSLOTH_CHECK_INT8_OUTPUT
                finite &= (as_type<ushort>(value) & EXPONENT) != EXPONENT;
#endif
            }
        }
    }
#ifdef UNSLOTH_CHECK_INT8_OUTPUT
    finite = simd_all(finite);
    if (lane == 0)
        valid[ulong(threadgroup_position_in_grid.x) * (N / 32) * WM
              + threadgroup_position_in_grid.y * (WM * WN) + simd] = finite;
#endif
"""

_QXA8_ACT_SOURCE = """
    constexpr int G = K / GS;
    constexpr int E = GS / 32;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.x;
    const uint M = x_shape[0];
    const device T* xr = x + ulong(row) * K;
    device int8_t* qr = qa + ulong(row) * K;
    auto slot = [](uint k) {
        if (BITS != 4) return k;
        const uint r = k & 15;
        return (k & ~15u) | (((r >> 3) * 2 + (r & 1)) * 4 + ((r & 7) >> 1));
    };
    if (ROWWISE) {
        threadgroup uint tg_max[8];
        threadgroup bool tg_fin[8];
        uint amax_bits = 0;
        bool finite = true;
        for (uint g = simd; g < G; g += 8) {
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < E; ++e) {
                const float v = float(xr[g * GS + lane + e * 32]);
                amax_bits = max(amax_bits, as_type<uint>(v) & 0x7fffffffu);
                finite = finite && isfinite(v);
            }
        }
        amax_bits = simd_max(amax_bits);
        finite = !simd_any(!finite);
        if (lane == 0) { tg_max[simd] = amax_bits; tg_fin[simd] = finite; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        amax_bits = 0;
        finite = true;
        _Pragma("clang loop unroll(full)")
        for (int s = 0; s < 8; ++s) {
            amax_bits = max(amax_bits, tg_max[s]);
            finite = finite && tg_fin[s];
        }
        const float amax = as_type<float>(amax_bits);
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const float scale = finite ? amax / 127.0f : NAN;
        const bool in_range = finite && amax <= LIMIT &&
            (amax_bits == 0 || (isfinite(scale) && scale > 0.0f && isfinite(inv) && inv > 0.0f));
        for (uint g = simd; g < G; g += 8) {
            int sum = 0;
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < E; ++e) {
                const float v = float(xr[g * GS + lane + e * 32]);
                const int q = int(clamp(rint(v * inv), -127.0f, 127.0f));
                qr[g * GS + slot(lane + e * 32)] = int8_t(q);
                sum += q;
            }
            const int gsum = simd_sum(sum);
            if (lane == 0) ra[ulong(g) * M + row] = short(gsum);
        }
        if (simd == 0 && lane == 0) sa[row] = scale;
        if (lane == 0) valid[ulong(row) * 8 + simd] = in_range;
    } else {
        bool in_range = true;
        for (uint g = simd; g < G; g += 8) {
            float vf[E];
            uint amax_bits = 0;
            bool finite = true;
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < E; ++e) {
                vf[e] = float(xr[g * GS + lane + e * 32]);
                amax_bits = max(amax_bits, as_type<uint>(vf[e]) & 0x7fffffffu);
                finite = finite && isfinite(vf[e]);
            }
            amax_bits = simd_max(amax_bits);
            const float amax = as_type<float>(amax_bits);
            finite = !simd_any(!finite);
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            int sum = 0;
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < E; ++e) {
                const int q = int(clamp(rint(vf[e] * inv), -127.0f, 127.0f));
                qr[g * GS + slot(lane + e * 32)] = int8_t(q);
                sum += q;
            }
            const float scale = finite ? amax / 127.0f : NAN;
            in_range &= finite && amax <= LIMIT &&
                (amax_bits == 0 || (isfinite(scale) && scale > 0.0f && isfinite(inv) && inv > 0.0f));
            const int gsum = simd_sum(sum);
            if (lane == 0) {
                sa[ulong(g) * M + row] = scale;
                ra[ulong(g) * M + row] = short(gsum);
            }
        }
        if (lane == 0) valid[ulong(row) * 8 + simd] = in_range;
    }
"""

# Transposed QxA8 NAX sorted gather GEMM (64x64 tiles, 2x2 simdgroups, swizzled grid)
# with TGEM-staged [G, 64] scales/biases, in-loop affine correction across all MLX affine bits/group sizes, and optional fused SwiGLU.
_QXA8_GATHER_SOURCE = """
    static_assert(sizeof(T) == 2, "16-bit activations, scales and biases only");
    constexpr int G = K / GS;
    constexpr int W_ROW = K * BITS / 32;
    constexpr int SUBS = GS == 128 ? 2 : 1;
    constexpr int TSTEPS = GS == 32 ? 2 : 4;
    constexpr int LANE_K = GS == 32 ? 8 : 16;
    constexpr uint MASK = (1u << BITS) - 1u;
    constexpr uint32_t CENTER8 = 0x80808080u;
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int SG_CAP = STAGED ? G : 1;
    const int E = w_shape[0];
    const int N = w_shape[1];
    const int H = N / 2;
    const int NB = N / 64;
    const int M_tok = ra_shape[1];
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const int tile = int(threadgroup_position_in_grid.y / NB) * GX + int(threadgroup_position_in_grid.x);
    const int col_tile = int(threadgroup_position_in_grid.y % NB);
    if (tile >= tiles[E]) {
#ifdef UNSLOTH_CHECK_INT8_OUTPUT
        if (lane == 0) valid[ulong(tile) * (NB * 4) + col_tile * 4 + sg] = true;
#endif
        return;
    }
    int lo = 0, hi = E;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (tiles[mid] <= tile) lo = mid; else hi = mid;
    }
    const int tile_lo = starts[lo] + (tile - tiles[lo]) * BM;
    const int tile_hi = min(tile_lo + BM, starts[lo + 1]);
    const device uint* wp = w + ulong(lo) * N * W_ROW;
    const device T* sp = scales + ulong(lo) * N * G;
    const device T* bp = biases + ulong(lo) * N * G;

    threadgroup T meta_s[SG_CAP * BN];
    threadgroup T meta_b[SG_CAP * BN];
    if (STAGED) {
        const int c64 = int(tid & 63);
        const int wrow_t = SWIGLU ? (col_tile * 32 + (c64 & 31) + (c64 >> 5) * H) : (col_tile * BN + c64);
        for (int g = int(tid >> 6); g < G; g += 2) {
            meta_s[g * BN + c64] = sp[ulong(wrow_t) * G + g];
            meta_b[g * BN + c64] = bp[ulong(wrow_t) * G + g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int sg_m = int(sg >> 1), sg_n = int(sg & 1);
    const int row_lo = tile_lo + sg_m * 32;
    const int row_hi = min(row_lo + 32, tile_hi);
    if (row_lo >= row_hi) {
#ifdef UNSLOTH_CHECK_INT8_OUTPUT
        if (lane == 0) valid[ulong(tile) * (NB * 4) + col_tile * 4 + sg] = true;
#endif
        return;
    }

    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const int cx = fn >> 2;
    const int col_base = SWIGLU ? (col_tile * 32 + sg_n * 16) : (col_tile * BN + sg_n * 32);
    const int frag_step = SWIGLU ? H : 16;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();
    auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, int32_t>();

    float cf[2][16];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; ++i)
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 16; ++e) cf[i][e] = 0.0f;

    int arow[4];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < 4; ++q) {
        const int r = min(row_lo + fm + (q & 1) * 8 + (q >> 1) * 16, row_hi - 1);
        arow[q] = MAP ? int(rmap[r]) : r;
    }
    int carow[2][4];
    _Pragma("clang loop unroll(full)")
    for (int h = 0; h < 2; ++h)
        _Pragma("clang loop unroll(full)")
        for (int c = 0; c < 4; ++c) {
            const int r = min(row_lo + h * 16 + fn + c, row_hi - 1);
            carow[h][c] = MAP ? int(rmap[r]) : r;
        }

    const device uint* wbase0 = wp + ulong(col_base + fm) * W_ROW;
    const device uint* wbase1 = wp + ulong(col_base + frag_step + fm) * W_ROW;
    const int loc0 = SWIGLU ? (sg_n * 16 + fm) : (sg_n * 32 + fm);
    const int loc1 = SWIGLU ? (32 + sg_n * 16 + fm) : (sg_n * 32 + 16 + fm);

    for (int g = 0; g < G; ++g) {
        _Pragma("clang loop unroll(full)")
        for (int sub = 0; sub < SUBS; ++sub) {
            const int k_sub = g * GS + sub * 64;
            if (BITS == 4) {
                uint2 wg[4];
                if (GS == 32) {
                    const int w_off = g * 4;
                    wg[0] = uint2((wbase0 + w_off)[cx], 0u);
                    wg[1] = uint2((wbase0 + ulong(8) * W_ROW + w_off)[cx], 0u);
                    wg[2] = uint2((wbase1 + w_off)[cx], 0u);
                    wg[3] = uint2((wbase1 + ulong(8) * W_ROW + w_off)[cx], 0u);
                } else {
                    const int w_off = (k_sub * 4) / 32;
                    wg[0] = ((const device uint2*)(wbase0 + w_off))[cx];
                    wg[1] = ((const device uint2*)(wbase0 + ulong(8) * W_ROW + w_off))[cx];
                    wg[2] = ((const device uint2*)(wbase1 + w_off))[cx];
                    wg[3] = ((const device uint2*)(wbase1 + ulong(8) * W_ROW + w_off))[cx];
                }
                uint4 aq[4];
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < 4; ++q) {
                    if (GS == 32) {
                        const uint2 a2 = ((const device uint2*)(qa + ulong(arow[q]) * K + k_sub))[cx];
                        aq[q] = uint4(a2.x, a2.y, 0u, 0u);
                    } else {
                        aq[q] = ((const device uint4*)(qa + ulong(arow[q]) * K + k_sub))[cx];
                    }
                }
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TSTEPS; ++t) {
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < 4; ++q) {
                        const int base = (q >> 1) * 8 + (q & 1) * 4;
                        const char4 quad = as_type<char4>(aq[q][t]);
                        ct_b[base] = quad.x; ct_b[base + 1] = quad.y; ct_b[base + 2] = quad.z; ct_b[base + 3] = quad.w;
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 2; ++i) {
                        _Pragma("clang loop unroll(full)")
                        for (int r = 0; r < 2; ++r) {
                            const uint word = wg[i * 2 + r][t >> 1];
                            const char4 quad = as_type<char4>(((t & 1) ? (word >> 4) : word) & 0x0f0f0f0fu);
                            ct_a[r * 4] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
                        }
                        if (sub == 0 && t == 0) { if (i == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1); }
                        else if (i == 0) op.run(ct_a, ct_b, acc0);
                        else op.run(ct_a, ct_b, acc1);
                    }
                }
            } else {
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < TSTEPS; ++t) {
                    const int k_off = k_sub + cx * LANE_K + t * 4;
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < 4; ++q) {
                        const int base = (q >> 1) * 8 + (q & 1) * 4;
                        const char4 quad = as_type<char4>(*(const device uint*)(qa + ulong(arow[q]) * K + k_off));
                        ct_b[base] = quad.x; ct_b[base + 1] = quad.y; ct_b[base + 2] = quad.z; ct_b[base + 3] = quad.w;
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 2; ++i) {
                        const device uint* wb = (i == 0) ? wbase0 : wbase1;
                        _Pragma("clang loop unroll(full)")
                        for (int r = 0; r < 2; ++r) {
                            const device uint* wr = wb + ulong(r * 8) * W_ROW;
                            if (BITS == 8) {
                                const char4 quad = as_type<char4>(wr[k_off >> 2] ^ CENTER8);
                                ct_a[r * 4] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
                            } else {
                                const int bit0 = k_off * BITS;
                                const int wi = bit0 >> 5;
                                const int sh = bit0 & 31;
                                const uint p = (sh + 4 * BITS <= 32) ? (wr[wi] >> sh)
                                    : ((wr[wi] >> sh) | (wr[wi + 1] << (32 - sh)));
                                ct_a[r * 4 + 0] = int8_t(p & MASK);
                                ct_a[r * 4 + 1] = int8_t((p >> BITS) & MASK);
                                ct_a[r * 4 + 2] = int8_t((p >> (2 * BITS)) & MASK);
                                ct_a[r * 4 + 3] = int8_t((p >> (3 * BITS)) & MASK);
                            }
                        }
                        if (sub == 0 && t == 0) { if (i == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1); }
                        else if (i == 0) op.run(ct_a, ct_b, acc0);
                        else op.run(ct_a, ct_b, acc1);
                    }
                }
            }
        }
        const device short* rrow = ra + ulong(g) * M_tok;
        float r_g[2][4];
        _Pragma("clang loop unroll(full)")
        for (int h = 0; h < 2; ++h)
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < 4; ++c)
                r_g[h][c] = float(rrow[carow[h][c]]);
        float swv[2][2], bwv[2][2], cbv[2][2];
        if (STAGED) {
            const int gbase = g * BN;
            swv[0][0] = float(meta_s[gbase + loc0]);     bwv[0][0] = float(meta_b[gbase + loc0]);
            swv[0][1] = float(meta_s[gbase + loc0 + 8]); bwv[0][1] = float(meta_b[gbase + loc0 + 8]);
            swv[1][0] = float(meta_s[gbase + loc1]);     bwv[1][0] = float(meta_b[gbase + loc1]);
            swv[1][1] = float(meta_s[gbase + loc1 + 8]); bwv[1][1] = float(meta_b[gbase + loc1 + 8]);
        } else {
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 2; ++r) {
                const ulong o0 = ulong(col_base + fm + r * 8) * G + g;
                const ulong o1 = ulong(col_base + frag_step + fm + r * 8) * G + g;
                swv[0][r] = float(sp[o0]); bwv[0][r] = float(bp[o0]);
                swv[1][r] = float(sp[o1]); bwv[1][r] = float(bp[o1]);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 2; ++i)
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 2; ++r)
                cbv[i][r] = (BITS == 8) ? metal::fma(swv[i][r], 128.0f, bwv[i][r]) : bwv[i][r];
        if (ROWWISE) {
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < 16; ++e) {
                const int h = e >> 3, r = (e & 7) >> 2, c = e & 3;
                cf[0][e] = metal::fma(swv[0][r], float(acc0[e]), metal::fma(cbv[0][r], r_g[h][c], cf[0][e]));
                cf[1][e] = metal::fma(swv[1][r], float(acc1[e]), metal::fma(cbv[1][r], r_g[h][c], cf[1][e]));
            }
        } else {
            const device float* srow_a = sa + ulong(g) * M_tok;
            float s_g[2][4];
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < 2; ++h)
                _Pragma("clang loop unroll(full)")
                for (int c = 0; c < 4; ++c)
                    s_g[h][c] = srow_a[carow[h][c]];
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < 16; ++e) {
                const int h = e >> 3, r = (e & 7) >> 2, c = e & 3;
                cf[0][e] = metal::fma(s_g[h][c], metal::fma(swv[0][r], float(acc0[e]), cbv[0][r] * r_g[h][c]), cf[0][e]);
                cf[1][e] = metal::fma(s_g[h][c], metal::fma(swv[1][r], float(acc1[e]), cbv[1][r] * r_g[h][c]), cf[1][e]);
            }
        }
    }
    if (ROWWISE) {
        float s_tok[2][4];
        _Pragma("clang loop unroll(full)")
        for (int h = 0; h < 2; ++h)
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < 4; ++c)
                s_tok[h][c] = sa[carow[h][c]];
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 16; ++e) {
            const int h = e >> 3, c = e & 3;
            cf[0][e] *= s_tok[h][c];
            cf[1][e] *= s_tok[h][c];
        }
    }
#ifdef UNSLOTH_CHECK_INT8_OUTPUT
    bool finite = true;
#endif
    if (SWIGLU) {
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 16; ++e) {
            const int h = e >> 3, r = (e & 7) >> 2, c = e & 3;
            const int m = row_lo + h * 16 + fn + c;
            if (m < row_hi) {
                const float g = cf[0][e], u = cf[1][e];
                const float sig = g >= 0.0f ? 1.0f / (1.0f + metal::fast::exp(-g))
                                            : (metal::fast::exp(g) / (1.0f + metal::fast::exp(g)));
                const T value = T((g * sig) * u);
                y[ulong(m) * H + col_base + fm + r * 8] = value;
#ifdef UNSLOTH_CHECK_INT8_OUTPUT
                finite &= (as_type<ushort>(value) & EXPONENT) != EXPONENT;
#endif
            }
        }
    } else {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 2; ++i)
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < 16; ++e) {
                const int h = e >> 3, r = (e & 7) >> 2, c = e & 3;
                const int m = row_lo + h * 16 + fn + c;
                if (m < row_hi) {
                    const T value = T(cf[i][e]);
                    y[ulong(m) * N + col_base + i * 16 + fm + r * 8] = value;
#ifdef UNSLOTH_CHECK_INT8_OUTPUT
                    finite &= (as_type<ushort>(value) & EXPONENT) != EXPONENT;
#endif
                }
            }
    }
#ifdef UNSLOTH_CHECK_INT8_OUTPUT
    finite = simd_all(finite);
    if (lane == 0)
        valid[ulong(tile) * (NB * 4) + col_tile * 4 + sg] = finite;
#endif
"""

INT8_QMM_PROBE_KEY = _source_probe_key("int8_qmm_v5", __file__, os.path.join(os.path.dirname(__file__), "inference.py"))
# The dense kernel reading `lane_pack`'s layout: 32 rows of a group's codes, then their scales and biases.
# A threadgroup's columns start a 32-row block, which `PT` T values per group advance.
_INT8_QMM_PACKED = (
    ("constexpr int GW = K / GS;", "constexpr int GW = K / GS;\n    constexpr ulong CT = 32 * GS * BITS / 8 / sizeof(T), PT = CT + 64;"),
    ("const device uint* wp = w;", "const device uint* wp = w + (WG - GW) * PT * sizeof(T) / 4;"),
    ("const device T* sp = scales;", "const device T* sp = (const device T*)wp;"),
    ("const device T* bp = biases;", "const device T* bp = sp + CT + 32;"),
    ("wp + ulong(col_base + fm) * (G * WORDS);", "wp + ulong(col_base / 32) * WG * PT * sizeof(T) / 4 + fm * (GS / AG * WORDS);"),
    ("sp + ulong(col_base + fn) * GW;", "sp + ulong(col_base / 32) * WG * PT + CT + fn;"),
    ("slane[((j & 3) + (j >> 2) * 16) * GW + g / (GS / AG)]", "slane[(j & 3) + (j >> 2) * 16 + g / (GS / AG) * PT]"),
    ("wlane + ulong((q & 1) * 8 + (q >> 1) * 16) * (G * WORDS) + g * WORDS;",
     "wlane + ulong((q & 1) * 8 + (q >> 1) * 16) * (GS / AG * WORDS) "
     "+ g / (GS / AG) * PT * sizeof(T) / 4 + g % (GS / AG) * WORDS;"),
    ("ulong(col_base + fm + (q & 1) * 8 + (q >> 1) * 16) * GW + k;", "ulong(col_base / 32 * WG + k) * PT + fm + (q & 1) * 8 + (q >> 1) * 16;"),
    ("bp[at + i]", "bp[at + i * PT]"), ("T(128) * sp[at + i]", "T(128) * sp[CT + at + i * PT]"))
assert all(old in _INT8_QMM_SOURCE for old, _ in _INT8_QMM_PACKED)


@functools.cache
def _int8_qmm_kernels(packed = False, check_finite = False):
    source = functools.reduce(lambda text, pair: text.replace(*pair), _INT8_QMM_PACKED if packed else (), _INT8_QMM_SOURCE)
    return (mx.fast.metal_kernel(name = "unsloth_nax_int8_activation_quantize",
                                 input_names = ["x", "LIMIT"], output_names = ["qa", "sa", "uh", "ul", "valid"],
                                 source = _INT8_ACTIVATION_QUANTIZE_SOURCE),
            mx.fast.metal_kernel(name = "unsloth_nax_int8_qmm" + "_packed" * packed + "_checked" * check_finite,
                                 input_names = ["qa", "sa", "uh", "ul", "w", *(() if packed else ("scales", "biases")),
                                                "starts", "tiles", "rmap"],
                                 output_names = ["y", *(("valid",) if check_finite else ())],
                                 header = "#define UNSLOTH_CHECK_INT8_OUTPUT\n" * check_finite + _INT8_QMM_HEADER,
                                 source = source))


def int8_qmm_supported(N, K, group_size, bits, mode):
    """Whether the int8-activation kernel covers an `[N, K]` weight quantized this way."""
    return (mode == "affine" and bits in _INT8_QMM_BITS and group_size in _INT8_QMM_GROUP_SIZES
            and N > 0 and N % 64 == 0 and K > 0 and K % group_size == 0)


def _int8_quantize_activations(x, group_size, bits, bounded = False):
    M, K = x.shape
    span, padded = _int8_qmm_activation_group(group_size), -(-(K // group_size) // 16) * 16
    limit = mx.array(_INT8_BF16_OPERAND_LIMIT if bounded else float("inf"), mx.float32)
    return _int8_qmm_kernels()[0](
        inputs = [x, limit], template = [("T", x.dtype), ("K", K), ("BITS", bits), ("GS", group_size), ("AG", span)],
        grid = (M * 256, 1, 1), threadgroup = (256, 1, 1),
        output_shapes = [(M, K), (K // span, M), (M, padded), (M, padded), (M, 8)],
        output_dtypes = [mx.int8, mx.float32, mx.bfloat16, mx.bfloat16, mx.bool_])


_W8A8_QMM_PACKED = (
    ("constexpr int G = K / GS;",
     "constexpr int G = K / GS;\n    constexpr ulong CT = 32 * GS / sizeof(T), PT = CT + 64, PW = PT * sizeof(T) / 4;"),
    ("const device uint* wbase = w + ulong(n_lane) * w_row;\n"
     "    const device T* srow = scales + ulong(n_lane) * G;\n"
     "    const device T* brow = biases + ulong(n_lane) * G;",
     "const device uint* wbase = w + (WG - G) * PW + ulong(n_base / 32) * WG * PW;"),
    ("const device uint* wr = wbase + ulong((q & 1) * 8 + (q >> 1) * 16) * w_row + g * WORDS;",
     "const device uint* wr = wbase + ulong(g) * PW + ulong(fm + (q & 1) * 8 + (q >> 1) * 16) * WORDS;"),
    ("const ulong off = ulong(r * 8 + i * 16) * G + g;\n"
     "                swv[i][r] = float(srow[off]);\n"
     "                bwv[i][r] = float(brow[off]);",
     "const device T* spg = (const device T*)(wbase + ulong(g) * PW) + CT;\n"
     "                swv[i][r] = float(spg[fm + r * 8 + i * 16]);\n"
     "                bwv[i][r] = float(spg[32 + fm + r * 8 + i * 16]);"),
)
assert all(old in _W8A8_QMM_SOURCE for old, _ in _W8A8_QMM_PACKED)


@functools.cache
def _w8a8_qmm_kernels(packed = False, check_finite = False):
    source = functools.reduce(lambda text, pair: text.replace(*pair), _W8A8_QMM_PACKED if packed else (), _W8A8_QMM_SOURCE)
    return (mx.fast.metal_kernel(name = "unsloth_nax_w8a8_act",
                                 input_names = ["x", "LIMIT"], output_names = ["qa", "sa", "ra", "valid"],
                                 source = _W8A8_ACT_SOURCE),
            mx.fast.metal_kernel(name = "unsloth_nax_w8a8_qmm" + "_packed" * packed + "_checked" * check_finite,
                                 input_names = ["qa", "sa", "ra", "w", *(() if packed else ("scales", "biases"))],
                                 output_names = ["y", *(("valid",) if check_finite else ())],
                                 header = "#define UNSLOTH_CHECK_INT8_OUTPUT\n" * check_finite + _INT8_QMM_HEADER,
                                 source = source))


@functools.cache
def _qxa8_gather_kernels(check_finite = False):
    return (mx.fast.metal_kernel(name = "unsloth_nax_qxa8_act",
                                 input_names = ["x", "LIMIT"], output_names = ["qa", "sa", "ra", "valid"],
                                 source = _QXA8_ACT_SOURCE),
            mx.fast.metal_kernel(name = "unsloth_nax_qxa8_gather" + "_checked" * check_finite,
                                 input_names = ["qa", "sa", "ra", "w", "scales", "biases", "starts", "tiles", "rmap"],
                                 output_names = ["y", *(("valid",) if check_finite else ())],
                                 header = "#define UNSLOTH_CHECK_INT8_OUTPUT\n" * check_finite + _INT8_QMM_HEADER,
                                 source = _QXA8_GATHER_SOURCE))


def _int8_qmm(x, w, scales, biases, group_size, bits, simdgroups, starts = None, tiles = None, row_tiles = None,
             token_rows = None, *, check_finite = False, bounded = False, swiglu = False):
    if not _int8_dtype_ok(x.dtype):
        return None
    gather = starts is not None
    M, K = x.shape if token_rows is None else (token_rows.shape[0], x.shape[1])
    N = w.shape[-2]
    rows_per_simdgroup, columns = simdgroups
    packed = scales is None
    if gather and not packed:
        M_tok = x.shape[0]
        rowwise = _int8_rowwise_default(True, bits, group_size, swiglu)
        limit = mx.array(_INT8_BF16_OPERAND_LIMIT if bounded else float("inf"), mx.float32)
        act_k, qmm_k = _qxa8_gather_kernels(check_finite)
        qa, sa, ra, valid = act_k(
            inputs = [x, limit], template = [("T", x.dtype), ("K", K), ("BITS", bits), ("GS", group_size), ("ROWWISE", rowwise)],
            grid = (M_tok * 256, 1, 1), threadgroup = (256, 1, 1),
            output_shapes = [(M_tok, K), (M_tok,) if rowwise else (K // group_size, M_tok), (K // group_size, M_tok), (M_tok, 8)],
            output_dtypes = [mx.int8, mx.float32, mx.int16, mx.bool_])
        mapped = token_rows is not None
        staged = (K // group_size) <= 80
        per_x = _SORTED_GATHER_TILES_PER_X
        outputs, dtypes = [(M, N // 2 if swiglu else N)], [x.dtype]
        extra = []
        if check_finite:
            outputs.append((-(-row_tiles // per_x) * per_x, (N // 64) * 4))
            dtypes.append(mx.bool_)
            extra.append(("EXPONENT", 0x7F80))
        result = qmm_k(
            inputs = [qa, sa, ra, w, scales, biases, starts, tiles, token_rows if mapped else starts],
            template = [("T", x.dtype), ("K", K), ("BITS", bits), ("GS", group_size), ("GX", per_x),
                        ("MAP", mapped), ("SWIGLU", swiglu), ("STAGED", staged), ("ROWWISE", rowwise), *extra],
            grid = (per_x * 128, -(-row_tiles // per_x) * (N // 64), 1), threadgroup = (128, 1, 1),
            output_shapes = outputs, output_dtypes = dtypes)
        return result[0], (valid, *result[1:])
    if not gather and bits == 8 and group_size in _INT8_QMM_GROUP_SIZES:
        opt_rowwise, act_cache_key = _W8A8_CALL_OPTS.get()
        rowwise = _int8_rowwise_default(False, bits, group_size) if opt_rowwise is None else opt_rowwise
        row_tiles = -(-M // (32 * rows_per_simdgroup))
        act_k, qmm_k = _w8a8_qmm_kernels(packed, check_finite)
        slot = _W8A8_ACT_CACHE.get()
        cached = slot[0] if slot is not None and act_cache_key is not None else None
        if (cached is not None and cached[0] is act_cache_key and cached[1] == (M, K, group_size, x.dtype, bounded, rowwise)):
            qa, sa, ra, valid = cached[2]
        else:
            limit = mx.array(_INT8_BF16_OPERAND_LIMIT if bounded else float("inf"), mx.float32)
            qa, sa, ra, valid = act_k(
                inputs = [x, limit], template = [("T", x.dtype), ("K", K), ("GS", group_size), ("ROWWISE", rowwise)],
                grid = (M * 256, 1, 1), threadgroup = (256, 1, 1),
                output_shapes = [(M, K), (M,) if rowwise else (K // group_size, M), (K // group_size, M), (M, 8)],
                output_dtypes = [mx.int8, mx.float32, mx.int16, mx.bool_])
            if slot is not None and act_cache_key is not None:
                slot[0] = (act_cache_key, (M, K, group_size, x.dtype, bounded, rowwise), (qa, sa, ra, valid))
        outputs, dtypes = [(M, N)], [x.dtype]
        extra = [("WG", w.size * w.itemsize // (N * (group_size * bits // 8 + 4)))] if packed else []
        if check_finite:
            outputs.append((row_tiles, N // 32 * rows_per_simdgroup))
            dtypes.append(mx.bool_)
            extra.append(("EXPONENT", 0x7F80))
        result = qmm_k(
            inputs = [qa, sa, ra, w, *(() if packed else (scales, biases))],
            template = [("T", x.dtype), ("K", K), ("GS", group_size), ("WM", rows_per_simdgroup),
                        ("WN", columns), ("ROWWISE", rowwise), *extra],
            grid = (row_tiles * 32 * rows_per_simdgroup * columns, N // (32 * columns), 1),
            threadgroup = (32 * rows_per_simdgroup * columns, 1, 1),
            output_shapes = outputs, output_dtypes = dtypes)
        return result[0], (valid, *result[1:])
    qa, sa, uh, ul, valid = _int8_quantize_activations(x, group_size, bits, bounded)
    if not gather:
        starts = tiles = mx.zeros((1,), mx.int32)
        row_tiles = -(-M // (32 * rows_per_simdgroup))
    mapped = token_rows is not None
    layout = [("WG", w.size * w.itemsize // (N * (group_size * bits // 8 + 4)))] if packed else []
    outputs, dtypes = [(M, N)], [x.dtype]
    if check_finite:
        outputs.append((row_tiles, N // 32 * rows_per_simdgroup))
        dtypes.append(mx.bool_)
        layout.append(("EXPONENT", 0x7F80))
    result = _int8_qmm_kernels(packed, check_finite)[1](
        inputs = [qa, sa, uh, ul, w, *(() if packed else (scales, biases)), starts, tiles, token_rows if mapped else starts],
        template = [("T", x.dtype), ("K", K), ("BITS", bits), ("GS", group_size),
                    ("AG", _int8_qmm_activation_group(group_size)), ("WM", rows_per_simdgroup), ("WN", columns),
                    ("GATHER", gather), ("MAP", mapped), *layout],
        grid = (N // (32 * columns) * 32 * rows_per_simdgroup * columns, row_tiles, 1),
        threadgroup = (32 * rows_per_simdgroup * columns, 1, 1),
        output_shapes = outputs, output_dtypes = dtypes)
    return result[0], (valid, *result[1:])


# (row, column) simdgroups per threadgroup: 32 x 64 tiles under 8 bits, 64 x 64 for 8-bit; expert kernels use 32-row
# tiles, which waste fewer rows on short segments.
_INT8_QMM_SIMDGROUPS = {2: (1, 2), 3: (1, 2), 4: (1, 2), 5: (1, 2), 6: (1, 2), 8: (2, 2)}
_INT8_GATHER_QMM_SIMDGROUPS = {bits: (1, 2) for bits in _INT8_QMM_BITS}


def _stock_qmm(x, w, scales, biases, group_size, bits, indices = None, token_rows = None, swiglu = False):
    if indices is None:
        return mx.quantized_matmul(x, w, scales, biases, transpose = True, group_size = group_size, bits = bits)
    x = x if token_rows is None else x[token_rows]
    out = mx.gather_qmm(x[:, None], w, scales, biases, rhs_indices = indices, transpose = True,
                        group_size = group_size, bits = bits, sorted_indices = True)[:, 0]
    if swiglu:
        gate, up = mx.split(out, 2, axis = -1)
        return (gate * mx.sigmoid(gate)) * up
    return out


@functools.cache
def _differentiable_qmm(group_size, bits, gather, int8 = True, swiglu = False):
    """The kernel call with the stock op's vjp for x, scales and biases (Metal kernels have none); packed
    weights and indices, which stock cannot differentiate, get zeros."""
    @mx.custom_function
    def routed(x, w, scales, biases, *indices):
        if not int8:
            return _sorted_gather_qmm(x, w, scales, biases, group_size, bits, *indices, swiglu = swiglu)
        if gather:
            return _int8_gather_qmm(x, w, scales, biases, group_size, bits, *indices, swiglu = swiglu)
        return _int8_qmm(x, w, scales, biases, group_size, bits, _INT8_QMM_SIMDGROUPS[bits])

    @routed.vjp
    def routed_vjp(primals, cotangent, output):
        x, w, scales, biases, *indices = primals
        stock = lambda x, s, b: _stock_qmm(x, w, s, b, group_size, bits, *indices, swiglu = swiglu)
        _, (dx, ds, db) = mx.vjp(stock, (x, scales, biases), (cotangent[0] if int8 else cotangent,))
        return (dx, mx.zeros_like(w), ds, db, *map(mx.zeros_like, indices))

    return routed


def _int8_dtype_ok(dtype):
    """All int8-activation NAX routes are BF16-only; FP16 activations can overflow representable outputs."""
    return dtype == mx.bfloat16


def _int8_project(x, w, scales, biases, bits, args, fallback, swiglu = False, rowwise = None, act_cache_key = None):
    from .inference import _checked_int8_result

    group_size = x.shape[-1] // scales.shape[-1]
    if not _int8_dtype_ok(x.dtype):
        return _stock_qmm(x, w, scales, biases, group_size, bits, *args, swiglu = swiglu) if fallback else None
    routed = (_differentiable_qmm(group_size, bits, bool(args), True, True) if swiglu
              else _differentiable_qmm(group_size, bits, bool(args)))
    token = _W8A8_CALL_OPTS.set((rowwise, act_cache_key)) if (rowwise is not None or act_cache_key is not None) else None
    try:
        result = routed(x, w, scales, biases, *args)
    finally:
        if token is not None:
            _W8A8_CALL_OPTS.reset(token)
    value = _checked_int8_result(result)
    if value is None and fallback:
        return _stock_qmm(x, w, scales, biases, group_size, bits, *args, swiglu = swiglu)
    return value


def int8_qmm(x, w, scales, biases, bits, *, fallback = True, rowwise = None, act_cache_key = None):
    """`quantized_matmul(x, w, scales, biases, transpose=True)` for 2-D bfloat16 x with int8 activations; group size is
    implied by scales; float16 inputs return stock output when `fallback=True`, else None."""
    return _int8_project(x, w, scales, biases, bits, (), fallback, rowwise = rowwise, act_cache_key = act_cache_key)


def int8_gather_qmm(x, w, scales, biases, indices, bits, token_rows = None, *, fallback = True, swiglu = False):
    """`gather_qmm` with sorted expert indices for bfloat16 x [T, K] and int8 activations, returns [T, N] (or [T, N // 2]
    with fused SwiGLU across supported affine bits/group sizes); float16 returns stock or None; `token_rows` maps row i
    to `x[token_rows[i]]`, so each row of x is quantized once however many experts route to it."""
    args = (indices,) if token_rows is None else (indices, token_rows)
    return _int8_project(x, w, scales, biases, bits, args, fallback, swiglu = swiglu)


def _expert_tiles(indices, E, rows):
    """Each expert's first sorted row and first `rows`-row tile, and a bound on the tile count."""
    zero = mx.zeros((1,), mx.int32)
    counts = mx.zeros((E,), mx.int32).at[indices].add(1)
    starts = mx.concatenate([zero, mx.cumsum(counts)])
    tiles = mx.concatenate([zero, mx.cumsum((counts + rows - 1) // rows)])
    # Each expert adds at most one partial tile; threadgroups past the last tile return at once.
    return starts, tiles, indices.shape[0] // rows + min(E, indices.shape[0])


def _int8_gather_qmm(x, w, scales, biases, group_size, bits, indices, token_rows = None, *, swiglu = False):
    starts, tiles, row_tiles = _expert_tiles(indices, w.shape[0], 64)
    if swiglu:
        return _int8_qmm(x, w, scales, biases, group_size, bits, _INT8_GATHER_QMM_SIMDGROUPS[bits], starts, tiles,
                         row_tiles, token_rows, swiglu = True)
    return _int8_qmm(x, w, scales, biases, group_size, bits, _INT8_GATHER_QMM_SIMDGROUPS[bits], starts, tiles,
                     row_tiles, token_rows)


# M5 Pro thresholds, used on every NAX GPU since the route is opt-in; heads over 64K wide run at one prefill position.
# Rows start past stock's few-row qmv_nax, which serves up to 16.
_INT8_PREFILL_MIN_ROWS = 17
_INT8_PREFILL_MIN_N = _INT8_PREFILL_MIN_K = 1024
_INT8_PREFILL_MAX_N = 65536
# Rows per routed expert by bits, as (calls quantizing each token once for all its experts, other calls); down
# projections lose at 12 rows per expert except at 2 and 4 bits.
_INT8_PREFILL_EXPERT_ROWS = {2: (8, 8), 3: (8, 32), 4: (8, 8), 5: (8, 32), 6: (8, 32), 8: (16, 32)}


def int8_prefill_min_rows(N, K):
    """The fewest rows at which the int8 route speeds up prefill for an `[N, K]` weight, or 0."""
    return _INT8_PREFILL_MIN_ROWS if _INT8_PREFILL_MIN_N <= N <= _INT8_PREFILL_MAX_N and K >= _INT8_PREFILL_MIN_K else 0


_INT8_PREFILL_W8A8_MIN_N = 384
_INT8_PREFILL_W8A8_MIN_K = _INT8_PREFILL_MIN_K


def int8_prefill_dense_min_rows(N, K, bits, group_size = 64):
    """Row minimum for a dense projection; W8A8 uses the Stage-A amortization product N * K."""
    low = int8_prefill_min_rows(N, K)
    if low:
        return low
    min_work = _INT8_PREFILL_MIN_N * _INT8_PREFILL_MIN_K
    if (bits == 8 and group_size in _INT8_QMM_GROUP_SIZES
            and _INT8_PREFILL_W8A8_MIN_N <= N <= _INT8_PREFILL_MAX_N
            and K >= _INT8_PREFILL_W8A8_MIN_K and N * K >= min_work):
        return _INT8_PREFILL_MIN_ROWS
    return 0


def int8_prefill_expert_min_rows(E, bits, per_token = False):
    """Fewest sorted rows per call where the gathered int8 route measured faster (0 if none); `per_token` selects the
    variant whose rows read one quantized copy per token."""
    return _INT8_PREFILL_EXPERT_ROWS.get(bits, (0, 0))[not per_token] * E


def int8_gather_beats_a16(N, K, bits, per_token):
    """Whether QxA8 gather amortizes Stage-A quantization and per-step unpack over A16 sorted gather."""
    if per_token:
        return True
    if bits & 1:
        return False
    return N * K >= _INT8_PREFILL_MIN_N * _INT8_PREFILL_MIN_K


def probe_int8_qmm():
    """Subprocess probe of the int8 kernels: bit widths, full and ragged row tiles (per expert, with empty experts), two
    column tile counts, every group size, dense, gathered and token-mapped, bf16."""
    dtype = mx.bfloat16
    for bits in _INT8_QMM_BITS:
        for (N, K), group_size in itertools.product(((384, 512), (320, 256)), _INT8_QMM_GROUP_SIZES):
            w = mx.random.normal((4, N, K), key = mx.random.key(group_size)) * 0.05
            w, scales, biases = mx.quantize(w.astype(dtype), group_size = group_size, bits = bits)
            for M in (64, 70):
                x = mx.random.normal((M, K), key = mx.random.key(M)).astype(dtype)
                indices = mx.array([0] * (M - 6) + [2] * 6, mx.uint32)
                tokens = mx.random.randint(0, M, (M,), key = mx.random.key(3)).astype(mx.uint32)
                ref_gu = mx.gather_qmm(x[tokens][:, None], w, scales, biases, rhs_indices = indices,
                                       transpose = True, group_size = group_size, bits = bits,
                                       sorted_indices = True)[:, 0]
                g_ref, u_ref = mx.split(ref_gu, 2, axis = -1)
                pairs = [
                    (int8_qmm(x, w[0], scales[0], biases[0], bits, fallback = False),
                     mx.quantized_matmul(x, w[0], scales[0], biases[0], transpose = True,
                                         group_size = group_size, bits = bits)),
                    (int8_gather_qmm(x, w, scales, biases, indices, bits, fallback = False),
                     mx.gather_qmm(x[:, None], w, scales, biases, rhs_indices = indices, transpose = True,
                                   group_size = group_size, bits = bits, sorted_indices = True)[:, 0]),
                    (int8_gather_qmm(x, w, scales, biases, indices, bits, tokens, fallback = False), ref_gu),
                    (int8_gather_qmm(x, w, scales, biases, indices, bits, tokens, fallback = False, swiglu = True),
                     (g_ref * mx.sigmoid(g_ref)) * u_ref),
                ]
                for got, native in pairs:
                    assert got is not None, f"int8 probe launch declined for {dtype} q{bits} g{group_size} {M}x{K}x{N}"
                    native = native.astype(mx.float32)
                    error = mx.abs(got.astype(mx.float32) - native).max().item()
                    assert error <= 0.05 * mx.abs(native).max().item(), (bits, group_size, M, error)


# Bit-identical to MLX's sorted NAX gather (same ops, same K order), only the schedule differs; MAP reads row i from row `rmap[i]` of x.
_SORTED_GATHER_BITS = (2, 3, 4, 5, 6, 8)
_SORTED_GATHER_GROUP_SIZES = (32, 64, 128)
_SORTED_GATHER_TILE = 64
_SORTED_GATHER_TALL_TILE = 96
_SORTED_GATHER_TILES_PER_X = 32
# What `mx.fast.metal_kernel` already prepends to a kernel.
_MLX_KERNEL_PREAMBLE = ("utils.h", "bf16.h", "bf16_math.h", "complex.h", "defines.h", "logging.h")

_SORTED_GATHER_SOURCE = """
    static_assert(sizeof(T) == 2, "16-bit activations, scales and biases only");
    constexpr int KW = K * BITS / 32;   // packed words per weight row
    constexpr int KG = K / GS;
    constexpr int STEPS = K / 64;
    constexpr int LD = 72;              // padded row stride of a dequantized weight tile
    const int E = w_shape[0];
    const int N = w_shape[1];
    const int H = N / 2;
    const int NB = (N + 63) / 64;
    const uint simd = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const int tile = int(threadgroup_position_in_grid.y / NB) * GX + int(threadgroup_position_in_grid.x);
    if (tile >= tiles[E]) return;
    int lo = 0, hi = E;   // tiles[lo] <= tile < tiles[hi]
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (tiles[mid] <= tile) lo = mid; else hi = mid;
    }
    const int row_lo = starts[lo] + (tile - tiles[lo]) * TR;
    const int rows = min(TR, starts[lo + 1] - row_lo);
    const int col = int(threadgroup_position_in_grid.y % NB) * (SWIGLU ? 32 : 64);
    const int tm = int(simd / 2) * 32;   // the simdgroup's 32 x 32 block of the tile
    const bool loads = TR == 64 || simd < 4;   // four simdgroups stage the 64-column weight tile
    const int tn = int(simd % 2) * 32;

    // Each thread dequantizes 32 codes of one weight row per K step.
    threadgroup T tgw[2 * 64 * LD];
    const int wn = int(simd * 32 + lane) >> 1;
    const int wk = int(lane & 1) * 32;
    const int wcol = SWIGLU ? (min(col + (wn >> 5) * 16 + (wn & 15), H - 1) + ((wn >> 4) & 1) * H)
                            : min(col + wn, N - 1);
    const ulong wrow = ulong(lo) * N + wcol;
    const device uint* wp = w + wrow * KW + wk * BITS / 32;
    const device T* sp = scales + wrow * KG;
    const device T* bp = biases + wrow * KG;
    uint codes[BITS];
    float wscale = 0.0f, wbias = 0.0f;
    auto fetch = [&](int step) {
        const int k_base = step * 64 + wk;
        const device uint* p = wp + step * (64 * BITS / 32);
        if (BITS % 4 == 0) {
            const device packed_uint4* p4 = (const device packed_uint4*)p;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < BITS / 4; ++i) {
                const uint4 v = p4[i];
                codes[i * 4 + 0] = v.x; codes[i * 4 + 1] = v.y;
                codes[i * 4 + 2] = v.z; codes[i * 4 + 3] = v.w;
            }
        } else if (BITS == 2) {
            const uint2 v = *(const device uint2*)p;
            codes[0] = v.x; codes[1] = v.y;
        } else {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < BITS; ++i) codes[i] = p[i];
        }
        const int g = k_base / GS;
        wscale = float(sp[g]);
        wbias = float(bp[g]);
    };
    auto put = [&](int step, int buffer) {
        threadgroup T* dst = tgw + buffer * (64 * LD) + wn * LD + wk;
        constexpr uint MASK = (1u << BITS) - 1u;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 32; ++i) {
            const int bit = i * BITS, widx = bit >> 5, sh = bit & 31;
            uint q = (codes[widx] >> sh) & MASK;
            if ((32 % BITS) != 0) {
                if (sh + BITS > 32) q |= (codes[widx + 1] << (32 - sh)) & MASK;
            }
            dst[i] = static_cast<T>(wscale * float(q) + wbias);
        }
    };

    // Rows past the tile read its last row and are never stored.
    const short2 coord = mlx::steel::BaseNAXFrag::get_coord();
    const device T* xr[2][2];
    bool active[2];
    _Pragma("clang loop unroll(full)")
    for (int mm = 0; mm < 2; ++mm) {
        active[mm] = tm + mm * 16 < rows;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 2; ++i) {
            const int r = min(row_lo + tm + mm * 16 + coord.y + i * 8, row_lo + rows - 1);
            xr[mm][i] = x + ulong(MAP ? int(rmap[r]) : r) * K + coord.x;
        }
    }
    mlx::steel::NAXTile<float, 1, 2> acc[2];
    acc[0].clear();
    acc[1].clear();

    if (loads) {
        fetch(0);
        put(0, 0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int step = 0; step < STEPS; ++step) {
        const bool more = step + 1 < STEPS;
        if (more && loads) fetch(step + 1);
        const threadgroup T* wt = tgw + (step & 1) * (64 * LD) + tn * LD;
        for (int kk = 0; kk < 64; kk += 32) {
            mlx::steel::NAXTile<T, 2, 2> wtile;
            wtile.template load<T, LD, 1>(wt + kk);
            _Pragma("clang loop unroll(full)")
            for (int mm = 0; mm < 2; ++mm) {
                if (!active[mm]) continue;
                mlx::steel::NAXTile<T, 1, 2> xtile;
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < 2; ++f)
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 2; ++i)
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < 4; ++j)
                            xtile.frag_at(0, f)[i * 4 + j] = xr[mm][i][step * 64 + kk + f * 16 + j];
                mlx::steel::tile_matmad_nax(acc[mm], xtile, metal::bool_constant<false>{}, wtile,
                                            metal::bool_constant<true>{});
            }
        }
        if (more && loads) put(step + 1, (step + 1) & 1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (SWIGLU) {
        const int out_col = col + int(simd % 2) * 16 + coord.x;
        _Pragma("clang loop unroll(full)")
        for (int mm = 0; mm < 2; ++mm) {
            if (!active[mm]) continue;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 2; ++i) {
                const int r_local = tm + mm * 16 + coord.y + i * 8;
                if (r_local >= rows) continue;
                device T* dst = y + ulong(row_lo + r_local) * H + out_col;
                if (out_col + 3 < H) {
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; ++j) {
                        const T g = static_cast<T>(acc[mm].frag_at(0, 0)[i * 4 + j]);
                        const T u = static_cast<T>(acc[mm].frag_at(0, 1)[i * 4 + j]);
                        dst[j] = Multiply()(Multiply()(g, static_cast<T>(Sigmoid()(g))), u);
                    }
                } else {
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 4; ++j) {
                        if (out_col + j < H) {
                            const T g = static_cast<T>(acc[mm].frag_at(0, 0)[i * 4 + j]);
                            const T u = static_cast<T>(acc[mm].frag_at(0, 1)[i * 4 + j]);
                            dst[j] = Multiply()(Multiply()(g, static_cast<T>(Sigmoid()(g))), u);
                        }
                    }
                }
            }
        }
    } else {
        const int n_rem = max(0, min(32, N - (col + tn)));
        if (n_rem > 0) {
            _Pragma("clang loop unroll(full)")
            for (int mm = 0; mm < 2; ++mm) {
                if (!active[mm]) continue;
                device T* dst = y + ulong(row_lo + tm + mm * 16) * N + col + tn;
                if (n_rem == 32 && tm + mm * 16 + 16 <= rows) acc[mm].store(dst, N);
                else acc[mm].store_safe(dst, N, short2(short(n_rem), short(rows - tm - mm * 16)));
            }
        }
    }
"""

SORTED_GATHER_PROBE_KEY = _source_probe_key("sorted_gather_qmm_v2", __file__)


@functools.cache
def _mlx_kernel_header(name, stop = None):
    """An installed MLX kernel header with the MLX headers it includes inlined, or None without them; with `stop`,
    only what precedes its top-level declaration of `stop`."""
    root, kernels = os.path.join(os.path.dirname(mx.__file__), "include"), "mlx/backend/metal/kernels/"
    seen = {kernels + preamble for preamble in _MLX_KERNEL_PREAMBLE}

    def inline(path):
        if path in seen:
            return []
        seen.add(path)
        lines = []
        with open(os.path.join(root, path)) as file:
            for line in file.read().splitlines():
                if line.strip().startswith('#include "mlx/'):
                    lines += inline(line.split('"')[1])
                elif line.strip() != "#pragma once":
                    lines.append(line)
        return lines

    try:
        text = "\n".join(inline(kernels + name)) + "\n"
    except OSError:
        return None
    if stop is None:
        return text
    found = re.search(rf"^(?:[\w[].*\b)?{stop}\s*\(", text, re.M)   # the name may open its own line
    # From the line after the previous top-level closing brace, so a template line goes with its declaration.
    return found and text[: text.index("\n", text.rfind("\n}", 0, found.start()) + 1) + 1]


@functools.cache
def _sorted_gather_kernel():
    header = _mlx_kernel_header("steel/gemm/nax.h")
    unary = header and _mlx_kernel_header("unary_ops.h")
    binary = unary and _mlx_kernel_header("binary_ops.h")
    return binary and mx.fast.metal_kernel(
        name = "unsloth_nax_sorted_gather_qmm", input_names = ["x", "w", "scales", "biases", "starts", "tiles", "rmap"],
        output_names = ["y"], header = header + unary + binary, source = _SORTED_GATHER_SOURCE)


def sorted_gather_qmm_supported(N, K, group_size, bits, mode):
    # Upstream gather_qmm_rhs_nax (BK=64) overreads past K when K % 64 != 0.
    return (mode == "affine" and bits in _SORTED_GATHER_BITS and group_size in _SORTED_GATHER_GROUP_SIZES
            and N > 0 and K > 0 and K % max(64, group_size) == 0)


def sorted_gather_qmm(x, w, scales, biases, indices, bits, token_rows = None, swiglu = False):
    K, groups = x.shape[-1], scales.shape[-1]
    group_size = K // groups if groups and K % groups == 0 else 0
    if not sorted_gather_qmm_supported(w.shape[1], K, group_size, bits, "affine") or (swiglu and w.shape[1] % 2):
        raise ValueError(f"unsupported sorted_gather_qmm shape: N={w.shape[1]}, K={K}, gs={group_size}, bits={bits}")
    routed = _differentiable_qmm(group_size, bits, True, False, swiglu)
    if token_rows is None:
        return routed(x, w, scales, biases, indices)
    return routed(x, w, scales, biases, indices, token_rows)


def _sorted_gather_tile_rows(K, rows, experts):
    # A 96-row tile (six simdgroups, four staging the weights) amortizes each dequantized weight tile over more rows;
    # it pays once K is deep and experts average a full 64-row tile, and loses on short or sparse routing.
    return _SORTED_GATHER_TALL_TILE if K >= 2048 and rows >= _SORTED_GATHER_TILE * experts else _SORTED_GATHER_TILE


def _sorted_gather_qmm(x, w, scales, biases, group_size, bits, indices, token_rows = None, *, swiglu = False):
    N, K = w.shape[1], x.shape[1]
    if not sorted_gather_qmm_supported(N, K, group_size, bits, "affine") or (swiglu and N % 2):
        raise ValueError(f"unsupported sorted_gather_qmm shape: N={N}, K={K}, gs={group_size}, bits={bits}")
    rows = _sorted_gather_tile_rows(K, indices.shape[0], w.shape[0])
    starts, tiles, row_tiles = _expert_tiles(indices, w.shape[0], rows)
    mapped = token_rows is not None
    per_x = _SORTED_GATHER_TILES_PER_X
    nb = -(-N // 64)
    return _sorted_gather_kernel()(
        inputs = [x, w, scales, biases, starts, tiles, token_rows if mapped else starts],
        template = [("T", x.dtype), ("K", K), ("GS", group_size), ("BITS", bits), ("GX", per_x),
                    ("MAP", mapped), ("SWIGLU", swiglu), ("TR", rows)],
        grid = (per_x * 32, -(-row_tiles // per_x) * nb * 2, rows // 32), threadgroup = (32, 2, rows // 32),
        output_shapes = [(indices.shape[0], N // 2 if swiglu else N)], output_dtypes = [x.dtype])[0]


_SORTED_GATHER_ROWS = {bits: (4, 128) for bits in _SORTED_GATHER_BITS}
# Below these rows per expert and per call MLX runs per-row kernels, which round differently.
_SORTED_GATHER_STOCK_MIN_ROWS, _SORTED_GATHER_STOCK_MIN_CALL = 4, 16
# Stock sorted gather_qmm was wrong past this before mlx 0.32.3 (ml-explore/mlx#3856); unmeasured beyond it.
_SORTED_GATHER_MAX_CALL = 32768


def sorted_gather_row_range(E, bits):
    low, high = _SORTED_GATHER_ROWS.get(bits, (0, -1))
    return (max(max(low, _SORTED_GATHER_STOCK_MIN_ROWS) * E, _SORTED_GATHER_STOCK_MIN_CALL),
            min(high * E, _SORTED_GATHER_MAX_CALL))


def probe_sorted_gather_qmm():
    """Subprocess probe: every kernel variant bitwise against stock."""
    assert _sorted_gather_kernel(), "the installed MLX ships no kernel headers"
    for dtype in (mx.bfloat16, mx.float16):
        for bits in _SORTED_GATHER_BITS:
            for (N, K), group_size in itertools.product(((128, 256), (96, 384), (128, 2048)), _SORTED_GATHER_GROUP_SIZES):
                w = mx.random.normal((40, N, K), key = mx.random.key(group_size)) * 0.05
                w, scales, biases = mx.quantize(w.astype(dtype), group_size = group_size, bits = bits)
                counts = [70, 0, 5, 33, 64, 17, 140, 11] + [9] * 32
                if K >= 2048:   # rows enough for the 96-row tile
                    counts = [5 * count for count in counts]
                indices = mx.array([e for e, count in enumerate(counts) for _ in range(count)], mx.uint32)
                M = indices.shape[0]
                assert (_sorted_gather_tile_rows(K, M, len(counts)) == _SORTED_GATHER_TALL_TILE) == (K >= 2048)
                x = mx.random.normal((M, K), key = mx.random.key(M)).astype(dtype)
                tokens = mx.random.randint(0, M, (M,), key = mx.random.key(3)).astype(mx.uint32)
                for rows, token_rows in ((x, None), (x[tokens], tokens)):
                    native = mx.gather_qmm(rows[:, None], w, scales, biases, rhs_indices = indices, transpose = True,
                                           group_size = group_size, bits = bits, sorted_indices = True)[:, 0]
                    got = sorted_gather_qmm(x, w, scales, biases, indices, bits, token_rows)
                    assert mx.array_equal(got.view(mx.uint16), native.view(mx.uint16)).item(), (bits, group_size, N)
                    if token_rows is not None and N % 2 == 0:
                        gate, up = mx.split(native, 2, axis = -1)
                        native_act = (gate * mx.sigmoid(gate)) * up
                        got_act = sorted_gather_qmm(x, w, scales, biases, indices, bits, token_rows, True)
                        assert mx.array_equal(got_act.view(mx.uint16), native_act.view(mx.uint16)).item(), (bits, group_size, N, "swiglu")
