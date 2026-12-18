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

"""Native single-pass step for stochastic_rounding.py, built at first use where a C++ compiler exists.

The eager step makes about five passes over every weight chunk around torch's fused AdamW (zero, copy, add, add
noise, and, copy back). This step runs the same chunks in one C++ call per parameter group: worker threads each
take a cache-sized slice, call torch's own fused AdamW kernel on it (so moments and the update are torch's, bit for
bit) and then form weight * (1 - lr * wd) + update, add the same table noise (computed in registers rather than read)
and truncate in a single pass. The result is bit-identical to the eager step.

Never needed: a missing or failing compiler, or UNSLOTH_CPU_SR_NATIVE=0 keep the eager step. On Windows the compiler
is MSVC (cl.exe on PATH, else the newest Visual Studio with the C++ tools, found by vswhere); without one the eager
step stays, silently. The build is cached under TORCH_EXTENSIONS_DIR, never from a folder another account can write.
"""

__all__ = ["native_sr_step", "native_sr_available", "native_adamw4bit_step"]

import functools
import hashlib
import os
import platform
import subprocess
import sys
import tempfile

import torch

_SOURCE = r"""
#include <ATen/core/Tensor.h>
#include <ATen/Functions.h>
#include <ATen/Parallel.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <torch/library.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cmath>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

inline uint64_t mix64(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

// stochastic_rounding._chunk_offset
inline uint64_t chunk_offset(uint64_t seed, uint64_t step, uint64_t index, uint64_t chunk, uint64_t period) {
  uint64_t x = mix64(seed * 0x9E3779B97F4A7C15ULL + step);
  x = mix64(x + index * 0xD1B54A32D192ED03ULL);
  x = mix64(x + chunk * 0x8CB92BA72F3D8DD7ULL);
  return x % period;
}

// stochastic_rounding._noise_table entry j, in block b = (j >> 16) & block_mask, is
//   mix((j + b * 0x3C6F) & 0xFFFF) ^ ((b * 0x1F3D) & 0xFFFF),
// so one 65536-entry table of mix() serves every block, and a run of consecutive j reads it contiguously.
const uint16_t* mix_table() {
  static const std::vector<uint16_t> table = [] {
    std::vector<uint16_t> t(65536);
    for (uint32_t y = 0; y < 65536; y++) {
      uint32_t x = y;
      x = (x * 0x2B4Fu) & 0xFFFFu; x ^= x >> 7;
      x = (x * 0x9E35u) & 0xFFFFu; x ^= x >> 9;
      x = (x * 0x6A0Bu) & 0xFFFFu; x ^= x >> 8;
      x = (x * 0xC2B3u) & 0xFFFFu; x ^= x >> 7;
      t[y] = uint16_t(x);
    }
    return t;
  }();
  return table.data();
}

inline float as_float(uint16_t x) {
  uint32_t b = uint32_t(x) << 16;
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}
inline float as_float(float x) { return x; }

// w = truncate(bits(fma(w, decay, u)) + (mix[k] ^ last)) to bfloat16; u (bfloat16 bits, or float32 when the moments
// are float32) is zeroed for the next slice.
template <typename U>
inline void round_run(uint16_t* __restrict w, U* __restrict u, const uint16_t* __restrict mix, uint16_t last,
                      int64_t n, float decay) {
  for (int64_t k = 0; k < n; k++) {
    float uf = as_float(u[k]), wf = as_float(w[k]);
#ifdef _MSC_VER
    float f = std::fmaf(wf, decay, uf);  // a true fused multiply-add, as __builtin_fmaf (built with /fp:precise)
#else
    float f = __builtin_fmaf(wf, decay, uf);  // torch's add_(other, alpha) is fmadd(other, alpha, self)
#endif
    uint32_t b;
    std::memcpy(&b, &f, 4);
    w[k] = uint16_t((b + uint16_t(mix[k] ^ last)) >> 16);
    u[k] = U(0);
  }
}

template <typename U>
void round_pass(uint16_t* w, U* u, int64_t n, float decay, uint32_t j0, uint32_t block_mask) {
  const uint16_t* mix = mix_table();
  for (int64_t k = 0; k < n;) {
    const uint32_t j = j0 + uint32_t(k), block = (j >> 16) & block_mask;
    const uint32_t y = (j + block * 0x3C6Fu) & 0xFFFFu;
    // up to the end of j's block and of the mix table, whichever is first
    const int64_t run = std::min<int64_t>({n - k, int64_t(65536 - (j & 0xFFFFu)), int64_t(65536 - y)});
    round_run(w + k, u + k, mix + y, uint16_t(block * 0x1F3Du), run, decay);
    k += run;
  }
}

// torch's intra-op kernels open an OpenMP team unless omp_in_parallel() or their thread's OpenMP thread count is 1.
// These workers are not OpenMP threads, so each sets its own count to 1, through the OpenMP runtime torch loaded.
using SetThreads = void (*)(int);
SetThreads omp_set_threads() {
  static SetThreads fn = []() -> SetThreads {
#ifdef _WIN32
    // torch's Windows wheels load Intel's OpenMP (libiomp5md); MSVC's and LLVM's runtimes for other builds.
    for (const char* name : {"libiomp5md.dll", "vcomp140.dll", "libomp140.x86_64.dll", "libomp140.aarch64.dll"})
      if (HMODULE lib = GetModuleHandleA(name))
        if (FARPROC f = GetProcAddress(lib, "omp_set_num_threads")) return reinterpret_cast<SetThreads>(f);
    return nullptr;
#else
    if (void* f = dlsym(RTLD_DEFAULT, "omp_set_num_threads")) return reinterpret_cast<SetThreads>(f);
    Dl_info info;
    if (dladdr(reinterpret_cast<void*>(&at::in_parallel_region), &info) && info.dli_fname) {
      if (void* lib = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD)) {
        void* f = dlsym(lib, "omp_set_num_threads");
        dlclose(lib);
        return reinterpret_cast<SetThreads>(f);
      }
    }
    return nullptr;
#endif
  }();
  return fn;
}

struct Slice {
  int64_t param, start, size;
  uint32_t j0;
};

void adamw_step(at::TensorList weights, at::TensorList grads, at::TensorList exp_avgs, at::TensorList exp_avg_sqs,
                at::TensorList max_exp_avg_sqs, at::TensorList steps, at::IntArrayRef indices, double lr,
                double beta1, double beta2, double eps, double weight_decay, bool amsgrad, bool maximize,
                const std::optional<at::Tensor>& grad_scale, int64_t seed, int64_t chunk, int64_t period,
                int64_t slice) {
  const int64_t np = int64_t(weights.size());
  TORCH_CHECK(int64_t(grads.size()) == np && int64_t(exp_avgs.size()) == np && int64_t(exp_avg_sqs.size()) == np
              && int64_t(steps.size()) == np && int64_t(indices.size()) == np, "length mismatch");
  TORCH_CHECK(!amsgrad || int64_t(max_exp_avg_sqs.size()) == np, "max_exp_avg_sqs length mismatch");
  TORCH_CHECK(chunk > 0 && slice > 0 && chunk % slice == 0 && period > 0, "bad chunk / slice / period");
  std::vector<at::Tensor> w(np), g(np), m(np), v(np), ms(amsgrad ? np : 0);
  std::vector<Slice> work;
  // bfloat16 weights and gradients; the moments are all bfloat16 or all float32 (then the gradient slice is upcast
  // and the update stays float32 until the weight is rounded).
  const bool f32 = np > 0 && exp_avgs[0].scalar_type() == at::kFloat;
  const auto moment_type = f32 ? at::kFloat : at::kBFloat16;
  for (int64_t i = 0; i < np; i++) {
    for (const at::Tensor* t : {&weights[i], &grads[i], &exp_avgs[i], &exp_avg_sqs[i]})
      TORCH_CHECK(t->scalar_type() == ((t == &exp_avgs[i] || t == &exp_avg_sqs[i]) ? moment_type : at::kBFloat16)
                  && t->is_contiguous() && t->device().is_cpu() && t->numel() == weights[i].numel(),
                  "expected contiguous CPU bfloat16 tensors (moments all bfloat16 or all float32) of one size");
    if (amsgrad)
      TORCH_CHECK(max_exp_avg_sqs[i].scalar_type() == moment_type && max_exp_avg_sqs[i].is_contiguous()
                  && max_exp_avg_sqs[i].numel() == weights[i].numel(), "max_exp_avg_sqs must match the moments");
    w[i] = weights[i].view({-1}); g[i] = grads[i].view({-1});
    m[i] = exp_avgs[i].view({-1}); v[i] = exp_avg_sqs[i].view({-1});
    if (amsgrad) ms[i] = max_exp_avg_sqs[i].view({-1});
    const uint64_t t = uint64_t(steps[i].item<double>());
    const int64_t n = w[i].numel();
    for (int64_t c = 0, s0 = 0; s0 < n; c++, s0 += chunk) {
      const uint64_t off = chunk_offset(uint64_t(seed), t, uint64_t(indices[i]), uint64_t(c), uint64_t(period));
      for (int64_t s = s0; s < std::min(n, s0 + chunk); s += slice)
        work.push_back({i, s, std::min(slice, n - s), uint32_t(off + uint64_t(s - s0))});
    }
  }
  if (work.empty()) return;
  const float decay = float(1.0 - lr * weight_decay);
  const uint32_t block_mask = uint32_t((period >> 16) - 1);
  const SetThreads set_threads = omp_set_threads();
  // Without a reachable OpenMP runtime, one worker (this thread) lets torch's kernel parallelize itself.
  const int64_t nthreads = set_threads == nullptr ? 1
      : std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), int64_t(work.size())));
  std::vector<at::Tensor> scratch(nthreads), scratch_grad(f32 ? nthreads : 0);
  for (auto& s : scratch) s = at::zeros({slice}, at::TensorOptions().dtype(moment_type));
  for (auto& s : scratch_grad) s = at::empty({slice}, at::TensorOptions().dtype(at::kFloat));
  std::atomic<size_t> next{0};
  std::exception_ptr error;
  std::mutex error_lock;
  auto worker = [&](int64_t tid) {
    try {
      if (set_threads != nullptr) {
        at::get_num_threads();  // torch's per-thread lazy init first, which would reset the count below
        set_threads(1);
      }
      c10::impl::ExcludeDispatchKeyGuard no_autograd(c10::autograd_dispatch_keyset_with_ADInplaceOrView);
      at::Tensor& buf = scratch[tid];
      for (size_t k = next++; k < work.size(); k = next++) {
        const Slice& s = work[k];
        at::Tensor u = buf.narrow(0, 0, s.size);
        std::vector<at::Tensor> mx;
        if (amsgrad) mx.push_back(ms[s.param].narrow(0, s.start, s.size));
        at::Tensor gs = g[s.param].narrow(0, s.start, s.size);
        if (f32) gs = scratch_grad[tid].narrow(0, 0, s.size).copy_(gs);
        at::_fused_adamw_({u}, {gs}, {m[s.param].narrow(0, s.start, s.size)},
                          {v[s.param].narrow(0, s.start, s.size)}, mx, {steps[s.param]}, lr, beta1, beta2, 0.0,
                          eps, amsgrad, maximize, grad_scale, std::nullopt);
        uint16_t* wp = reinterpret_cast<uint16_t*>(w[s.param].data_ptr<at::BFloat16>()) + s.start;
        if (f32)
          round_pass(wp, u.data_ptr<float>(), s.size, decay, s.j0, block_mask);
        else
          round_pass(wp, reinterpret_cast<uint16_t*>(u.data_ptr<at::BFloat16>()), s.size, decay, s.j0, block_mask);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(error_lock);
      if (!error) error = std::current_exception();
      next = work.size();
    }
  };
  if (set_threads == nullptr) {
    worker(0);
  } else {  // all on fresh threads: this one's OpenMP thread count stays as it was
    std::vector<std::thread> pool;
    for (int64_t tid = 0; tid < nthreads; tid++) pool.emplace_back(worker, tid);
    for (auto& t : pool) t.join();
  }
  if (error) std::rethrow_exception(error);
  // Written outside the dispatcher's in-place bookkeeping: bump versions as the eager copy_ / fused step would.
  for (int64_t i = 0; i < np; i++) {
    weights[i].unsafeGetTensorImpl()->bump_version();
    exp_avgs[i].unsafeGetTensorImpl()->bump_version();
    exp_avg_sqs[i].unsafeGetTensorImpl()->bump_version();
    if (amsgrad) max_exp_avg_sqs[i].unsafeGetTensorImpl()->bump_version();
  }
}


// ---- AdamW4bit (unsloth/optimizers/adamw_4bit.py, optim = "adamw_4bit_unsloth") on CPU: one fused pass per weight.
// The torch path makes about 60 full-size passes per 1M-element chunk (unpack, gathers, 15-way compares, int64 hash).
// This is the same arithmetic per element, in the same order, float32, no contraction; sqrt is correctly rounded.

inline uint32_t a4_hash(uint64_t idx, uint32_t mix) {
  uint32_t x = uint32_t(idx & 0xFFFFFFFFull) ^ mix;
  x ^= x >> 16;
  x *= 0x7FEB352Du;
  x ^= x >> 15;
  x *= 0x846CA68Bu;
  return x ^ (x >> 16);
}
// torch.maximum / minimum / amax: a NaN on either side wins.
inline float a4_max(float a, float b) {
  const float r = a > b ? a : b;
  return a != a ? a : (b != b ? b : r);
}
inline float a4_min(float a, float b) {
  const float r = a < b ? a : b;
  return a != a ? a : (b != b ? b : r);
}
inline float a4_load(const float* p, int64_t i) { return p[i]; }
inline float a4_load(const uint16_t* p, int64_t i) { return as_float(p[i]); }

template <typename F>
void a4_parallel(int64_t n, int64_t grain, F fn) {
  const int64_t parts = std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), (n + grain - 1) / grain));
  if (parts == 1) return fn(int64_t(0), n, int64_t(0));
  std::exception_ptr error;
  std::mutex error_lock;
  std::vector<std::thread> pool;
  const int64_t per = (n + parts - 1) / parts;
  for (int64_t t = 0; t < parts; t++)
    pool.emplace_back([&, t]() {
      try {
        fn(t * per, std::min(n, (t + 1) * per), t);
      } catch (...) {
        std::lock_guard<std::mutex> lock(error_lock);
        if (!error) error = std::current_exception();
      }
    });
  for (auto& t : pool) t.join();
  if (error) std::rethrow_exception(error);
}

// Every per-element loop below runs over one 128-element block with no branches, so the compiler vectorizes it.
template <typename T>
inline void a4_sqrt_v(const T* __restrict g, const uint8_t* __restrict vb, const float* __restrict nb,
                      const float* __restrict lv, float b2, float omb2, int64_t e0, float* __restrict sq,
                      float* __restrict gg, float* __restrict s) {
  constexpr int64_t B = 128;
  alignas(64) int32_t code[B];
  for (int64_t j = 0; j < 64; j++) {
    code[j] = vb[j] & 15;
    code[j + 64] = vb[j] >> 4;
  }
  for (int64_t j = 0; j < B; j++) sq[j] = lv[code[j]] * nb[j];
  for (int64_t j = 0; j < B; j++) gg[j] = a4_load(g, e0 + j);
  for (int64_t j = 0; j < B; j++) s[j] = std::sqrt(b2 * (sq[j] * sq[j]) + omb2 * (gg[j] * gg[j]));
}

inline float a4_amax(const float* x, int64_t n) {  // torch.amax: NaN if any element is NaN
  float m = x[0];
  int32_t nan = 0;
  for (int64_t j = 0; j < n; j++) {
    nan |= x[j] != x[j];
    m = x[j] > m ? x[j] : m;
  }
  return nan ? std::numeric_limits<float>::quiet_NaN() : m;
}

template <typename T>
void a4_run(T* __restrict p, const T* __restrict g, uint8_t* mc, float* ms, uint8_t* vc, float* vs, float* vcol,
            int64_t n, int64_t cols, const float* tab, float b1, float omb1, float b2, float omb2, float eps,
            float wdf, float step_size, float inv_bc2, uint32_t mix_code, uint32_t mix_round) {
  constexpr int64_t B = 128;
  const float* nf4 = tab;
  const float* mids = tab + 16;
  const float* lv = tab + 32;
  std::vector<float> col_old, col_new;
  if (cols) {  // column normalizer: max over rows of the new sqrt(v), from the old normalizers
    col_old.assign(vcol, vcol + cols);
    col_new.assign(cols, 0.0f);
    const int64_t rows = n / cols;
    std::mutex lock;
    a4_parallel(rows, std::max<int64_t>(1, 65536 / cols), [&](int64_t r0, int64_t r1, int64_t) {
      std::vector<float> local(cols, 0.0f);
      alignas(64) float nb[B], sq[B], gg[B], s[B];
      for (int64_t r = r0; r < r1; r++)
        for (int64_t c0 = 0; c0 < cols; c0 += B) {
          const int64_t e0 = r * cols + c0;
          const float vsc = vs[e0 / B];
          for (int64_t j = 0; j < B; j++) nb[j] = a4_min(vsc, col_old[c0 + j]);
          a4_sqrt_v(g, vc + e0 / 2, nb, lv, b2, omb2, e0, sq, gg, s);
          float* lc = local.data() + c0;
          for (int64_t j = 0; j < B; j++) lc[j] = a4_max(lc[j], s[j]);
        }
      std::lock_guard<std::mutex> guard(lock);
      for (int64_t c = 0; c < cols; c++) col_new[c] = a4_max(col_new[c], local[c]);
    });
  }
  a4_parallel(n / B, 256, [&](int64_t b0, int64_t b1_, int64_t) {
    alignas(64) float nb[B], sq[B], gg[B], s[B], m[B], x[B], nn[B], r[B], lo[B], hi[B], u[B];
    alignas(64) int32_t code[B], k[B], q[B];
    for (int64_t blk = b0; blk < b1_; blk++) {
      const int64_t e0 = blk * B;
      const int64_t c0 = cols ? e0 % cols : 0;
      uint8_t* vb = vc + blk * 64;
      uint8_t* mb = mc + blk * 64;
      const float vsc = vs[blk], msc = ms[blk];
      if (cols)
        for (int64_t j = 0; j < B; j++) nb[j] = a4_min(vsc, col_old[c0 + j]);
      else
        for (int64_t j = 0; j < B; j++) nb[j] = vsc;
      a4_sqrt_v(g, vb, nb, lv, b2, omb2, e0, sq, gg, s);
      for (int64_t j = 0; j < 64; j++) {
        code[j] = mb[j] & 15;
        code[j + 64] = mb[j] >> 4;
      }
      for (int64_t j = 0; j < B; j++) m[j] = b1 * ((nf4[code[j]] * msc) * (sq[j] + eps)) + omb1 * gg[j];
      for (int64_t j = 0; j < B; j++) x[j] = a4_load(p, e0 + j) * wdf - step_size * m[j] / (s[j] * inv_bc2 + eps);
      if constexpr (std::is_same<T, float>::value) {
        std::memcpy(p + e0, x, sizeof(x));
      } else {  // stochastic rounding to bfloat16 from the hash of (element, seed + 1)
        for (int64_t j = 0; j < B; j++) {
          uint32_t bits;
          std::memcpy(&bits, &x[j], 4);
          p[e0 + j] = uint16_t(((bits + (a4_hash(uint64_t(e0 + j), mix_round) & 0xFFFFu)) & 0xFFFF0000u) >> 16);
        }
      }
      const float vsn = a4_amax(s, B);
      if (cols)
        for (int64_t j = 0; j < B; j++) nn[j] = a4_min(vsn, col_new[c0 + j]);
      else
        for (int64_t j = 0; j < B; j++) nn[j] = vsn;
      for (int64_t j = 0; j < B; j++) k[j] = 0;
      for (int c = 1; c < 16; c++) {
        const float level = lv[c];
        for (int64_t j = 0; j < B; j++) k[j] += s[j] >= nn[j] * level;
      }
      for (int64_t j = 0; j < B; j++) k[j] = nn[j] > 0.0f ? k[j] : 0;
      for (int64_t j = 0; j < B; j++) {
        lo[j] = nn[j] * lv[k[j]];
        hi[j] = nn[j] * lv[k[j] < 15 ? k[j] + 1 : 15];
      }
      for (int64_t j = 0; j < B; j++)
        u[j] = float(a4_hash(uint64_t(e0 + j), mix_code) >> 8) * (1.0f / 16777216.0f);
      for (int64_t j = 0; j < B; j++) q[j] = k[j] + ((hi[j] > lo[j]) & (u[j] * (hi[j] - lo[j]) < s[j] - lo[j]));
      for (int64_t j = 0; j < B; j++) r[j] = m[j] / (lv[q[j]] * nn[j] + eps);
      for (int64_t j = 0; j < 64; j++) vb[j] = uint8_t(q[j] | (q[j + 64] << 4));
      for (int64_t j = 0; j < B; j++) u[j] = std::fabs(r[j]);
      const float msn = a4_amax(u, B);
      for (int64_t j = 0; j < B; j++) k[j] = 0;
      for (int c = 0; c < 15; c++) {
        const float bound = msn * mids[c];
        for (int64_t j = 0; j < B; j++) k[j] += r[j] > bound;
      }
      for (int64_t j = 0; j < 64; j++) mb[j] = uint8_t(k[j] | (k[j + 64] << 4));
      vs[blk] = vsn;
      ms[blk] = msn;
    }
  });
  if (cols) std::memcpy(vcol, col_new.data(), size_t(cols) * sizeof(float));
}

void adamw4bit_step(const at::Tensor& weight, const at::Tensor& grad, const at::Tensor& m_codes,
                    const at::Tensor& m_scale, const at::Tensor& v_codes, const at::Tensor& v_scale,
                    const std::optional<at::Tensor>& v_col, const at::Tensor& table, double beta1, double beta2,
                    double eps, double wd_factor, double step_size, double inv_sqrt_bc2, int64_t seed) {
  const int64_t n = weight.numel();
  const bool bf16 = weight.scalar_type() == at::kBFloat16;
  TORCH_CHECK(bf16 || weight.scalar_type() == at::kFloat, "adamw4bit_step: float32 or bfloat16 weights");
  TORCH_CHECK(grad.scalar_type() == weight.scalar_type() && grad.numel() == n, "adamw4bit_step: grad like weight");
  TORCH_CHECK(weight.is_contiguous() && grad.is_contiguous() && n % 128 == 0, "adamw4bit_step: contiguous, 128 | n");
  TORCH_CHECK(m_codes.numel() == n / 2 && v_codes.numel() == n / 2 && m_scale.numel() == n / 128 &&
              v_scale.numel() == n / 128 && table.numel() >= 48, "adamw4bit_step: state sizes");
  const int64_t cols = v_col.has_value() ? v_col->numel() : 0;
  TORCH_CHECK(cols == 0 || (cols % 128 == 0 && n % cols == 0), "adamw4bit_step: v_col");
  const uint64_t s = uint64_t(seed);
  const uint32_t mix_code = uint32_t((s * 0x9E3779B9ull) & 0xFFFFFFFFull);
  const uint32_t mix_round = uint32_t(((s + 1) * 0x9E3779B9ull) & 0xFFFFFFFFull);
  float* vcp = cols ? v_col->data_ptr<float>() : nullptr;
  const at::Tensor tab = table.to(at::kFloat).contiguous();
  const float fb1 = float(beta1), fomb1 = float(1.0 - beta1), fb2 = float(beta2), fomb2 = float(1.0 - beta2);
  if (bf16)
    a4_run(reinterpret_cast<uint16_t*>(weight.data_ptr<at::BFloat16>()),
           reinterpret_cast<const uint16_t*>(grad.data_ptr<at::BFloat16>()), m_codes.data_ptr<uint8_t>(),
           m_scale.data_ptr<float>(), v_codes.data_ptr<uint8_t>(), v_scale.data_ptr<float>(), vcp, n, cols,
           tab.data_ptr<float>(), fb1, fomb1, fb2, fomb2, float(eps), float(wd_factor), float(step_size),
           float(inv_sqrt_bc2), mix_code, mix_round);
  else
    a4_run(weight.data_ptr<float>(), grad.data_ptr<float>(), m_codes.data_ptr<uint8_t>(), m_scale.data_ptr<float>(),
           v_codes.data_ptr<uint8_t>(), v_scale.data_ptr<float>(), vcp, n, cols, tab.data_ptr<float>(), fb1, fomb1,
           fb2, fomb2, float(eps), float(wd_factor), float(step_size), float(inv_sqrt_bc2), mix_code, mix_round);
  weight.unsafeGetTensorImpl()->bump_version();
  for (const at::Tensor* t : {&m_codes, &m_scale, &v_codes, &v_scale}) t->unsafeGetTensorImpl()->bump_version();
  if (cols) v_col->unsafeGetTensorImpl()->bump_version();
}

}  // namespace

TORCH_LIBRARY(unsloth_cpu_sr, lib) {
  lib.def("adamw_step(Tensor(a!)[] weights, Tensor[] grads, Tensor(b!)[] exp_avgs, Tensor(c!)[] exp_avg_sqs, "
          "Tensor(d!)[] max_exp_avg_sqs, Tensor[] steps, int[] indices, float lr, float beta1, float beta2, "
          "float eps, float weight_decay, bool amsgrad, bool maximize, Tensor? grad_scale, int seed, int chunk, "
          "int period, int slice) -> ()");
  lib.impl("adamw_step", c10::DispatchKey::CPU, TORCH_FN(adamw_step));
  lib.def("adamw4bit_step(Tensor(a!) weight, Tensor grad, Tensor(b!) m_codes, Tensor(c!) m_scale, "
          "Tensor(d!) v_codes, Tensor(e!) v_scale, Tensor(f!)? v_col, Tensor table, float beta1, float beta2, "
          "float eps, float wd_factor, float step_size, float inv_sqrt_bc2, int seed) -> ()");
  lib.impl("adamw4bit_step", c10::DispatchKey::CPU, TORCH_FN(adamw4bit_step));
}
"""


def _enabled():
    value = os.environ.get("UNSLOTH_CPU_SR_NATIVE", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _arch_flags():
    machine = platform.machine().lower()
    return ["-mcpu=native"] if machine in ("arm64", "aarch64") else ["-march=native", "-mprefer-vector-width=512"]


def _cpu_key():
    """Identifies the CPU the -march=native build is for (a shared cache must not hand it to another CPU)."""
    text = platform.machine() + platform.processor()
    if os.name == "nt":
        return text + _msvc_arch()
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith(("flags", "features", "model name", "cpu part", "cpu implementer")):
                    text += line
    except OSError:
        try:
            text += subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output = True,
                                   text = True, timeout = 10).stdout
        except Exception:  # noqa: BLE001
            pass
    return text


def _msvc_arch():
    """The /arch flag for this CPU (MSVC has no -march=native): torch's own runtime dispatch level."""
    try:
        level = torch.backends.cpu.get_cpu_capability()
    except Exception:  # noqa: BLE001
        return ""
    return {"AVX512": "/arch:AVX512", "AVX2": "/arch:AVX2"}.get(level, "")


@functools.cache
def _msvc_env():
    """The environment cl.exe runs in: this one when cl is on PATH, else that of vcvarsall from the newest Visual
    Studio with the C++ tools for this machine (found by vswhere). None when there is no MSVC."""
    import shutil
    if shutil.which("cl"):
        return dict(os.environ)
    arm = platform.machine().lower() in ("arm64", "aarch64")
    vswhere = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                           "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if not os.path.isfile(vswhere):
        return None
    tools = "Microsoft.VisualStudio.Component.VC.Tools." + ("ARM64" if arm else "x86.x64")
    found = subprocess.run([vswhere, "-latest", "-products", "*", "-requires", tools, "-property",
                            "installationPath", "-utf8"], capture_output = True, encoding = "utf-8", errors = "replace",
                           timeout = 60).stdout.strip()
    vcvars = os.path.join(found.splitlines()[0], "VC", "Auxiliary", "Build", "vcvarsall.bat") if found else ""
    if not os.path.isfile(vcvars):
        return None
    # cmd pipes `set` in the OEM code page, not the ANSI one Python decodes: /u makes it UTF-16 (as setuptools does).
    # /d: an AutoRun command printing single bytes (chcp) would misalign that UTF-16 stream.
    # VSCMD_SKIP_SENDTELEMETRY: see loader._load_msvc_environment.
    run = subprocess.run(f'cmd /d /u /s /c ""{vcvars}" {"arm64" if arm else "x64"} >nul && set"', capture_output = True,
                         encoding = "utf-16-le", errors = "replace", timeout = 300,
                         env = {**os.environ, "VSCMD_SKIP_SENDTELEMETRY": "1"})
    env = dict(line.split("=", 1) for line in run.stdout.splitlines() if "=" in line and not line.startswith("="))
    return env if run.returncode == 0 and any(k.upper() == "PATH" for k in env) else None


def _windows_commands():
    """cl.exe command lines to try in order: /fp:precise keeps every float operation as written (the fused
    multiply-add is the explicit std::fmaf), so the result is the eager step's bit for bit."""
    from torch.utils import cpp_extension
    lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
    flags = ["/nologo", "/O2", "/fp:precise", "/DNDEBUG", "/LD", *cpp_extension.COMMON_MSVC_FLAGS]
    flags += [f"/I{p}" for p in cpp_extension.include_paths()]
    links = ["/link", f"/LIBPATH:{lib_dir}", "c10.lib", "torch_cpu.lib"]
    archs = [[_msvc_arch()], []] if _msvc_arch() else [[]]
    # Relative names in the build folder: no quoting of a profile path with spaces in /Fe or /Fo.
    return [["cl", std, *a, *flags, "sr.cpp", "/Fesr.dll", "/Fosr.obj", *links]
            for std in ("/std:c++20", "/std:c++17") for a in archs]


def _windows_rocm_torch():
    """MSVC link fails on ROCm torch (LNK1120): c10.lib lacks a symbol ATen headers use."""
    from unsloth_zoo.rocm_build import is_rocm_torch
    return is_rocm_torch(torch)


def _build_windows(path):
    env = _msvc_env()
    if env is None:
        raise RuntimeError("no MSVC (Visual Studio C++ build tools)")
    with tempfile.TemporaryDirectory(dir = os.path.dirname(path)) as tmp:
        src = os.path.join(tmp, "sr.cpp")
        with open(src, "w") as fh:
            fh.write(_SOURCE)
        out = os.path.join(tmp, "sr.dll")
        error = None
        # CreateProcess finds a bare "cl" on this process's PATH, not on vcvars' one: pass its full path.
        import shutil
        cl = shutil.which("cl", path = next((v for k, v in env.items() if k.upper() == "PATH"), None))
        if cl is None:
            raise RuntimeError("cl.exe is not on the Visual Studio PATH")
        for cmd in _windows_commands():
            cmd = [cl, *cmd[1:]]
            try:
                run = subprocess.run(cmd, capture_output = True, text = True, errors = "replace", env = env,
                                     cwd = tmp, timeout = 600)
            except (OSError, subprocess.SubprocessError) as exc:
                raise RuntimeError(f"cannot run cl: {exc}") from exc
            if run.returncode == 0:
                try:
                    os.replace(out, path)
                except PermissionError:  # another process built and loaded it first (a loaded DLL is locked)
                    if not os.path.isfile(path):
                        raise
                return
            error = (run.stdout + run.stderr)[-2000:]
        raise RuntimeError(f"build failed: {error}")


def _cxx_standards():
    """torch 2.12+ headers need C++20 (as its cpp_extension uses), so a C++17 attempt only costs failed compiles."""
    try:
        major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    except ValueError:
        return ("-std=c++20", "-std=c++17")
    return ("-std=c++20", "-std=c++17") if (major, minor) >= (2, 12) else ("-std=c++17", "-std=c++20")


def _build(path):
    if os.name == "nt":
        return _build_windows(path)
    from torch.utils import cpp_extension
    compiler = os.environ.get("CXX", "c++")
    lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
    # -ffp-contract=off: every float operation as written (gcc and clang otherwise fuse a * b + c into an FMA).
    flags = ["-O3", "-ffp-contract=off", "-shared", "-fPIC", "-DNDEBUG",
             f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"]
    flags += [f"-I{p}" for p in cpp_extension.include_paths()]
    links = [f"-L{lib_dir}", "-lc10", "-ltorch_cpu", f"-Wl,-rpath,{lib_dir}"]
    if sys.platform == "darwin":
        links += ["-undefined", "dynamic_lookup"]
    else:
        links += ["-pthread", "-ldl"]
    with tempfile.TemporaryDirectory(dir = os.path.dirname(path)) as tmp:
        src = os.path.join(tmp, "sr.cpp")
        with open(src, "w") as fh:
            fh.write(_SOURCE)
        out = os.path.join(tmp, "sr.so")
        error = None
        for std in _cxx_standards():
            for arch in (_arch_flags(), []):
                cmd = [compiler, std, *arch, *flags, src, "-o", out, *links]
                try:
                    run = subprocess.run(cmd, capture_output = True, text = True, timeout = 600)
                except (OSError, subprocess.SubprocessError) as exc:
                    raise RuntimeError(f"cannot run {compiler}: {exc}") from exc
                if run.returncode == 0:
                    os.replace(out, path)  # atomic: concurrent builders each finish their own temporary
                    return
                error = run.stderr[-2000:]
        raise RuntimeError(f"build failed: {error}")


def _windows_trusted_dir(path):
    """Windows: inside this account's profile, whose folders only it (and administrators) can write by default."""
    profile = os.environ.get("USERPROFILE") or os.path.expanduser("~")
    try:
        real, home = os.path.realpath(path), os.path.realpath(profile)
        return os.path.isdir(real) and os.path.commonpath([os.path.normcase(real), os.path.normcase(home)]) \
            == os.path.normcase(home)
    except (OSError, ValueError):
        return False


def _trusted_dir(path):
    """No foreign-owned, group/other-writable, non-sticky ancestor: another account could swap this folder or plant the .so."""
    import stat
    if os.name == "nt":
        return _windows_trusted_dir(path)
    try:
        st = os.lstat(path)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid():
            return False
        current = os.path.dirname(os.path.abspath(path))
        while True:
            parent = os.stat(current)
            # a same-owner group-writable ancestor is fine: umask 002 makes ~/.cache 0775
            if parent.st_mode & 0o022 and not parent.st_mode & stat.S_ISVTX and parent.st_uid != os.geteuid():
                return False
            if os.path.dirname(current) == current:
                break
            current = os.path.dirname(current)
        if stat.S_IMODE(st.st_mode) & 0o077:
            os.chmod(path, 0o700)
        return True
    except OSError:
        return False


def _private_root(configured, default):
    for base in dict.fromkeys(b for b in (configured, default) if b):
        root = os.path.join(base, "unsloth_cpu_sr")
        try:
            os.makedirs(base, exist_ok = True)
            os.makedirs(root, mode = 0o700, exist_ok = True)
        except OSError:
            continue
        if _trusted_dir(root):
            return root
    raise RuntimeError("the extension cache folder can be written by another account")


def _owned_regular_file(path):
    import stat
    try:
        st = os.lstat(path)
    except OSError:
        return False
    # Folder is ours and 0700, so file mode bits don't matter (umask 002 builds stay reused). Windows has no uid:
    # the folder sits in this account's profile.
    if not stat.S_ISREG(st.st_mode) or (os.name != "nt" and st.st_uid != os.geteuid()):
        try:
            os.unlink(path)
        except OSError:
            pass
        return False
    return True


@functools.cache
def _load():
    """The op, or None (and why, once) when it cannot be built here."""
    try:
        from torch.utils import cpp_extension
        key = hashlib.sha256("\n".join([_SOURCE, torch.__version__, sys.version, _cpu_key(),
                                        os.environ.get("CXX", "")]).encode()).hexdigest()[:16]
        root = _private_root(os.environ.get("TORCH_EXTENSIONS_DIR"), cpp_extension.get_default_build_root())
        path = os.path.join(root, f"unsloth_cpu_sr_{key}.{'dll' if os.name == 'nt' else 'so'}")
        if not _owned_regular_file(path):
            if os.name == "nt" and _windows_rocm_torch():
                return None
            if os.name == "nt" and _msvc_env() is None:
                return None  # most Windows machines: the eager step is the expected route, nothing to report
            print("Unsloth: building the native CPU stochastic rounding step (once per machine, under a minute).")
            _build(path)
        torch.ops.load_library(path)
        return torch.ops.unsloth_cpu_sr.adamw_step
    except Exception as exc:  # noqa: BLE001
        print(f"Unsloth: CPU stochastic rounding uses the eager step (native step unavailable: "
              f"{str(exc).strip().splitlines()[-1] if str(exc).strip() else type(exc).__name__}).")
        return None


def _as_int64(seed):
    """The seed modulo 2**64 as a signed 64-bit value: the C++ side's unsigned arithmetic then matches _chunk_offset."""
    seed = int(seed) & ((1 << 64) - 1)
    return seed - (1 << 64) if seed >= (1 << 63) else seed


def native_sr_available():
    """Read per step, so UNSLOTH_CPU_SR_NATIVE=0 switches back to the eager step at once."""
    return _enabled() and _load() is not None


def _compiler_disable(fn):
    disable = getattr(getattr(torch, "compiler", None), "disable", None)
    return disable(fn) if disable is not None else fn


@_compiler_disable  # a graph break under torch.compile: the op works on raw CPU memory, never on fake tensors
def native_sr_step(weights, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, steps, indices, group, grad_scale,
                   seed, chunk, period, slice_size):
    """One stochastically rounded AdamW step over a parameter group's tracked weights. Returns False (nothing done)
    when the native op is unavailable."""
    op = _load() if _enabled() else None
    if op is None:
        return False
    beta1, beta2 = (float(b) for b in group["betas"])
    op(weights, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, steps, indices, float(group["lr"]), beta1, beta2,
       float(group["eps"]), float(group["weight_decay"]), bool(group.get("amsgrad", False)),
       bool(group.get("maximize", False)), grad_scale, _as_int64(seed), int(chunk), int(period), int(slice_size))
    return True


def _adamw4bit_enabled():
    value = os.environ.get("UNSLOTH_CPU_ADAMW4BIT_NATIVE", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


@_compiler_disable
def native_adamw4bit_step(weight, grad, state, table, beta1, beta2, eps, wd_factor, step_size, inv_sqrt_bc2,
                          seed, columns):
    """One AdamW4bit step (unsloth/optimizers/adamw_4bit.py, optim = "adamw_4bit_unsloth") of a contiguous CPU
    float32 / bfloat16 weight in one fused pass, in place on the weight and its 4-bit state. `columns` is the
    weight's last dim when the state keeps a column normalizer (v_col), else 0. Returns False (nothing done) when
    the native op is unavailable or does not apply; UNSLOTH_CPU_ADAMW4BIT_NATIVE=0 keeps the torch path."""
    if not _adamw4bit_enabled():
        return False
    if weight.device.type != "cpu" or weight.dtype not in (torch.float32, torch.bfloat16) or grad.dtype != weight.dtype:
        return False
    if not weight.is_contiguous() or weight.numel() % 128 or "m_codes" not in state:
        return False
    if (columns != 0) != ("v_col" in state):
        return False
    # The op walks the state at unit stride: a strided view would be misread and its neighbours overwritten.
    names = ("m_codes", "m_scale", "v_codes", "v_scale") + (("v_col",) if columns else ())
    if not all(
        isinstance(state.get(name), torch.Tensor)
        and state[name].device.type == "cpu"
        and state[name].is_contiguous()
        for name in names
    ):
        return False
    op = _load()
    op = getattr(torch.ops.unsloth_cpu_sr, "adamw4bit_step", None) if op is not None else None
    if op is None:
        return False
    op(weight, grad.contiguous(), state["m_codes"], state["m_scale"], state["v_codes"], state["v_scale"],
       state["v_col"] if columns else None, table, float(beta1), float(beta2), float(eps), float(wd_factor),
       float(step_size), float(inv_sqrt_bc2), _as_int64(seed))
    return True
