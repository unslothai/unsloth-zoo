# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Embedded copies of the vendored third-party license and provenance text.

The vendored components under ``unsloth_zoo/_vendored`` keep their upstream
``LICENSE``, ``NOTICE`` and ``MANIFEST`` as plain files in the source tree, which
are the canonical copies. A built wheel, however, installs only importable
``.py`` modules (setuptools ``packages.find`` with ``include-package-data =
false``), so those plain files do not travel inside the wheel. Redistributing the
MIT-licensed ``fla`` sources requires the license and copyright notice to ship
with them, so this module mirrors that text as importable module-level strings.
It is discovered and packaged like any other module, so the attribution ships in
the wheel without a ``pyproject.toml`` package-data entry. A test asserts these
strings stay byte-identical to the canonical files so the two cannot drift.
"""

# fla-core 0.5.1 upstream license, verbatim from unsloth_zoo/_vendored/fla/LICENSE.
FLA_LICENSE = """MIT License

Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

# Bundled-components summary, verbatim from unsloth_zoo/_vendored/NOTICE.
NOTICE = """Unsloth Zoo
Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team.

This product bundles the following third-party components. Each is redistributed
under its own license, a copy of which is included alongside the vendored source.

--------------------------------------------------------------------------------
flash-linear-attention (fla-core)
--------------------------------------------------------------------------------
  Version:   0.5.1
  Tag:       v0.5.1
  Upstream:  https://github.com/fla-org/flash-linear-attention
  PyPI:      https://pypi.org/project/fla-core/0.5.1/
  License:   MIT
  Copyright: (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
  Location:  unsloth_zoo/_vendored/fla/
  License text + provenance: unsloth_zoo/_vendored/fla/LICENSE and
                             unsloth_zoo/_vendored/fla/MANIFEST
                             (also embedded verbatim in the shipped module
                             unsloth_zoo/_vendored/_licenses.py, so the license
                             travels inside wheel installs too).

  Only the minimal transitive file closure required by the gated-delta-rule fast
  path is vendored (FusedRMSNormGated, chunk_gated_delta_rule and
  fused_recurrent_gated_delta_rule), so the Qwen3.5 / Qwen3.6 / Qwen3-Next
  gated-deltanet models get the Triton kernels without an extra
  `pip install flash-linear-attention`. Package __init__ exports were narrowed;
  all other files retain their original upstream MIT headers verbatim.

--------------------------------------------------------------------------------
vLLM (Gated DeltaNet ReplaySSM decode kernel)
--------------------------------------------------------------------------------
  Source:    https://github.com/vllm-project/vllm/pull/48792
  Commit:    ccd8197ae9818607cb7e904ffbb83a7ce0fe31fa
  License:   Apache-2.0
  Copyright: Copyright contributors to the vLLM project
  Location:  unsloth_zoo/_vendored/vllm/
  License text + provenance: unsloth_zoo/_vendored/vllm/LICENSE and
                             unsloth_zoo/_vendored/vllm/MANIFEST
                             (also embedded verbatim in the shipped module
                             unsloth_zoo/_vendored/_licenses.py).

  One Triton kernel file (gdn_replayssm_decode.py), with its launch-config lookup
  inlined; see the MANIFEST for the exact change.

--------------------------------------------------------------------------------
attention-gym (sparse gather attention)
--------------------------------------------------------------------------------
  Upstream:  https://github.com/meta-pytorch/attention-gym
  Commit:    26beb363c6d1328851bfc5c9c8691fa2066bd1fa
  License:   BSD-3-Clause
  Copyright: (c) 2023, Driss Guessous; (c) 2025 Meta Platforms, Inc. and affiliates
  Location:  unsloth_zoo/_vendored/attn_gym/
  License text + provenance: unsloth_zoo/_vendored/attn_gym/LICENSE and
                             unsloth_zoo/_vendored/attn_gym/MANIFEST
                             (also embedded verbatim in the shipped module
                             unsloth_zoo/_vendored/_licenses.py).

  The Triton closure of gather_attn only (forward + backward, custom ops); the
  CuTe backend is pruned and the tuner rewritten; see the MANIFEST.
"""

# fla-core snapshot provenance, verbatim from unsloth_zoo/_vendored/fla/MANIFEST.
FLA_MANIFEST = """name = flash-linear-attention (fla-core)
version = 0.5.1
tag = v0.5.1
upstream = https://github.com/fla-org/flash-linear-attention
pypi = https://pypi.org/project/fla-core/0.5.1/
license = MIT
license_file = LICENSE
copyright = 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li

description =
    Minimal, pinned, pruned snapshot of fla-core 0.5.1. Only the transitive file
    closure needed by the gated-delta-rule fast path is vendored, so Unsloth can
    enable the Triton kernels for the Qwen3.5 / Qwen3.6 / Qwen3-Next
    gated-deltanet models, the GLM-5.3-Flash / Kimi-Linear Kimi delta
    attention models and the Ling 2.5 / 2.6 / 3.0 remote-code models without
    requiring `pip install flash-linear-attention`.

exported_api =
    fla.modules.FusedRMSNormGated
    fla.modules.ShortConvolution
    fla.ops.gated_delta_rule.chunk_gated_delta_rule
    fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule
    fla.ops.kda.chunk_kda
    fla.ops.kda.fused_recurrent_kda
    fla.ops.simple_gla.chunk.chunk_simple_gla
    fla.ops.simple_gla.fused_recurrent.fused_recurrent_simple_gla

modifications =
    - Adapted fla PR #2056 in ops/common/chunk_o.py: scale shrinking FP16
      scores before the cast, but keep amplifying scales after the dot.
      Use one key tile for ungated FP16 width 64 on Turing.
    - Narrowed package __init__ exports for fla, fla.ops, fla.modules and
      fla.ops.gated_delta_rule so importing the package does not eagerly pull
      fla.layers / fla.models / "import every op" (see the "Modified by Unsloth"
      note atop each narrowed __init__.py). All other files are verbatim upstream
      with their original MIT headers preserved, except the backported fixes below.
    - Backported three post-v0.5.1 upstream correctness fixes (each marked with an
      inline "Unsloth: backported from fla PR #..." comment):
        * PR #953 (issue #945) in ops/common/chunk_delta_h.py: pin the Blackwell
          fwd-h kernel to num_warps=2 (the 4-warp config hits a Triton tl.dot
          recurrence race that silently corrupts h / v_new on B200).
        * PR #1000 (issue #999) in ops/gated_delta_rule/wy_fast.py: restrict the
          Blackwell prepare_wy_repr_bwd_kernel autotune to the B200-validated
          config (unstable configs can hang / misaligned-address the bwd).
          Narrowed by Unsloth: PR #1000 pins num_warps=2 AND num_stages=4, but only
          num_warps was implicated by #999 and the report was on triton 3.3.1, while
          num_stages=4 is the expensive half. Measured on one B200 (torch 2.12.1+cu130,
          triton 3.7.1), chunk_gated_delta_rule fwd+bwd B=2 T=8192 H=48 D=128 bf16:
          the full pin costs 0.733 ms of 5.309 ms and num_stages alone accounts for
          0.624 ms of that. So the warp pin is kept unconditionally and num_stages is
          allowed to autotune from triton 3.6 onward; below 3.6 the exact upstream pin
          is kept, since that is the era #999 was reported against.
        * PR #983 (issue #640) in ops/common/chunk_o.py (+ TRITON_ABOVE_3_7_1 in
          utils/_compat.py and utils/__init__.py): narrow the Hopper gated
          chunk_bwd_dqkwg guard to Triton [3.4.0, 3.7.1); 3.7.1 fixes the bug.
          Unsloth goes one step further than upstream here and does not merely
          narrow the guard, it removes the need for it. Issue #640's own root-cause
          bisection pins the miscompile to BK == 64 on Hopper (BK 32 and BK 128 both
          measured clean; the autotune config space was explicitly ruled out), and
          Hopper's CONST_TILING of 128 only reaches BK 64 for head dims 33..64. So
          chunk_bwd_dqkwg steps those down to BK 32 and keeps the Triton fast path,
          and the RuntimeError is retained only as an unreachable fence. Its
          remediation text was also rewritten: upstream points at
          `pip install tilelang`, which cannot work here because the TileLang
          kernels are pruned (below) and _inject_vendored_fla force-sets
          FLA_TILELANG=0.
          The Hopper test is also widened from upstream's ``IS_NVIDIA_HOPPER``
          alone, which fla/utils/_device.py freezes at import from device 0, to
          that OR a probe of ``k.device`` (``_device_is_nvidia_hopper``): the
          launcher already picks CONST_TILING from ``k.device.index``, so on a
          mixed host a Hopper card at a nonzero index would otherwise keep the
          miscompiled tile. The probe uses compute capability 9, not
          ``check_shared_mem('hopper')``, which is a >=232448-byte shared-memory
          tier test that Blackwell B200 also passes.
    - Added the fla.ops.simple_gla closure for remote-code lightning-attention
      models that import it directly (inclusionAI Ling 2.5 / 2.6,
      BailingMoeV2_5: `from fla.ops.simple_gla.chunk import chunk_simple_gla`,
      `from fla.ops.simple_gla.fused_recurrent import fused_recurrent_simple_gla`):
      ops/simple_gla/{chunk,fused_recurrent}.py and ops/common/{chunk_h,
      fused_recurrent}.py verbatim from fla-core 0.5.1. ops/simple_gla/__init__.py
      is narrowed to those two entry points (upstream also imports fused_chunk and
      parallel, whose closures are not vendored). The backward reuses the vendored
      ops/common/chunk_o.py, so it keeps the Hopper chunk_bwd_dqkwg fix above.
    - Added the fla.ops.kda closure for the Kimi delta attention models
      (transformers glm5_next and kimi_linear resolve `chunk_kda` /
      `fused_recurrent_kda` from fla through their kernel-hub wrappers):
      ops/kda/{__init__,chunk,chunk_bwd,chunk_fwd,chunk_intra,
      chunk_intra_token_parallel,fused_recurrent,gate,wy_fast}.py,
      ops/kda/backends/flashkda.py and ops/gla/{__init__,chunk,fused_chunk,
      fused_recurrent}.py (chunk_kda reuses chunk_gla_fwd_o_gk) verbatim from
      fla-core 0.5.1. ops/kda/backends/__init__.py is narrowed to register only
      the FlashKDA backend (optional `flash_kda` package, inference only); the
      TileLang KDA backend and its kernel backends/tilelang/chunk_bwd_dqkg.py
      are not vendored. ops/kda/naive.py and ops/gla/naive.py are dropped
      (reference implementations; the first needs einops). The KDA files share
      the vendored ops/common/chunk_delta_h.py, ops/cp and ops/utils, so they
      run on the #953 fix above.
    - Added the fla.modules ShortConvolution closure for Ling 3.0
      (BailingMoeV3) remote code, which imports it beside the KDA ops
      (`from fla.modules import FusedRMSNormGated, ShortConvolution`):
      modules/conv/{short_conv,causal_conv1d}.py, modules/conv/triton/{__init__,
      kernels,ops}.py, modules/conv/cp/{__init__,ops}.py and
      modules/conv/cuda/{__init__,ops}.py verbatim from fla-core 0.5.1, plus
      two upstream fixes in short_conv.py: fla PR #1257 (FLA_CONV_BACKEND=cuda
      without causal-conv1d installed now falls back to Triton instead of
      calling the missing function) and the short_conv hunk of fla PR #1203
      (a packed batch takes the single-token decode shortcut only when every
      sequence has exactly one token).
      modules/conv/__init__.py is narrowed to ShortConvolution and
      causal_conv1d (long_conv.py is not vendored), and modules/backends/
      __init__.py registers no backend, since the Triton-Ascend NPU kernels
      under modules/backends/triton_ascend are not vendored and the tree is
      only injected on CUDA. fla.modules resolves ShortConvolution lazily: its
      files import einops, which the gated-deltanet path does not need. Later
      upstream conv fixes are not backported, as none reaches Ling 3.0's
      training or decode path: #1097 (more than 65535 sequences per decode
      launch) and #1139 / #1141 (gradients into a conv cache state, which
      training never builds). The
      conv kernels already load varlen sequence starts as int64; offsets
      inside one sequence stay int32 as in 0.5.1 (upstream #1082), as for KDA
      above.
    - Backported fla PR #1109 in ops/kda/chunk_bwd.py (+ IS_NVIDIA_SM100 in
      utils/_device.py and utils/__init__.py, each marked with an inline
      "Unsloth: backported from fla PR #1109" comment): on SM100 the
      chunk_kda_bwd_kernel_wy_dqkg_fused autotune drops the BK=32 configs with
      4 or 8 warps. Reproduced on B200 with torch 2.7.1 / triton 3.3.1: every
      such config hits an illegal memory access, so the default KDA backward
      crashes while autotuning. Narrowed by Unsloth to triton < 3.4: on B200 the
      default KDA backward and the forced BK=32 / 4-warp config both run cleanly
      on triton 3.4.0, 3.5.1, 3.6.0 and 3.7.1 (torch 2.8.0 to 2.13.0), and on
      3.7.1 the autotuner picks one of those configs, so excluding them there
      cost up to 2.7% of a KDA layer fwd+bwd (B 1, T 8192, H 64, D 128).
    - Backported fla PR #1242 and the KDA hunk of fla PR #1554 in
      ops/kda/chunk_intra.py (+ inline "Unsloth: backported from fla PR
      #1242" / "#1554" comments), safe_gate path only: the 16x16 diagonal
      blocks anchor on the block's first cumulative gate shifted by a fixed
      amount (GATE_SHIFT) instead of the middle token's gate, so earlier
      causal scores never read future gates, and the four safe-gate backward
      dots use bf16x3 (ieee before Triton 3.6). Without them the safe_gate dg
      error against an fp32 recurrence is 5e-2 to 2.6e-1 with GLM-5.3-Flash
      style gates (T 256 to 2048, gates down to the -5 lower bound); with
      them it is 3e-3 to 5e-3, as safe_gate=False. The safe_gate=False
      code is unchanged (identical outputs and gradients under the same
      autotuned configs).
      unsloth_zoo (temporary_patches/fla_vendor.py) passes safe_gate=True
      only from GLM-5.3-Flash (glm5_next), whose forget gate is
      linear_lower_bound * sigmoid(.) with linear_lower_bound in [-5, 0).
    - Backported fla PR #1229 in ops/common/chunk_o.py (+ inline "Unsloth:
      backported from fla PR #1229" comment): on Blackwell the chunk_fwd_kernel_o
      autotune drops its 8-warp BK=BV=128 config, which hits a Triton tl.dot
      recurrence race. Reproduced on B200 with triton 3.7.1: with cu_seqlens and
      48 or 64 value heads the autotuner picks that config, and o differs from
      the dense path by up to 0.08 and between identical runs.
    - Backported fla PR #1399 (fla issue #1327, triton-lang/triton#10590) in
      ops/common/chunk_o.py (+ TRITON_ABOVE_3_8_0 in utils/_compat.py and
      utils/__init__.py): on Blackwell with Triton < 3.8 the
      chunk_bwd_kernel_dv_local autotune is limited to 2 / 4 warps
      (BLACKWELL_8_WARP_RACE), since its 8-warp configs race (TMEM read vs
      zero-fill with no barrier) and give nondeterministic dv. Reproduced on B200
      with triton 3.7.1 (T=65536, 48 heads, dense: 2 of 19 repeat calls differ at
      8 warps / 2 or 3 stages; 2 / 4 warps and triton 3.6.0 / 3.8.0 clean). Triton
      3.8+ and other GPUs keep the full NUM_WARPS list. The chunk_fwd_kernel_o
      8-warp drop above stays unconditional (not narrowed to Triton < 3.8 as
      upstream does) until the #1229 repro is re-run on Triton 3.8. ops/utils/cache.py
      ignores an FLA_CACHE_MODE disk config whose num_warps the kernel's config
      list no longer offers, so a cached 8-warp entry cannot bring the race back.
    - Sequence start offsets past 2**31 elements (fixed upstream after 0.5.1 by
      fla PR #1329, which forces int64 program ids everywhere). In
      ops/gated_delta_rule/chunk_fwd.py, ops/kda/{chunk_bwd,chunk_intra,
      chunk_intra_token_parallel,gate,wy_fast}.py, ops/utils/cumsum.py,
      ops/common/chunk_delta_h.py and ops/common/chunk_h.py (the simple_gla /
      GLA state kernels), kernels that add `bos * H * K`-style
      sequence start offsets in int32 take a LONG_INDEXING constexpr that
      widens `bos` to int64 only when the launcher's shapes can pass 2**31
      elements (LONG_INDEXING_THRESHOLD in utils/_config.py, exported from
      fla.utils), so normal sizes keep the int32 code (forced int64 is slower).
      Without it a packed batch or a batch whose later sequences start past
      2**31 / (heads * 128) tokens silently returned wrong outputs and
      gradients (KDA: non-finite). Offsets inside one sequence are unchanged:
      a single KDA sequence past 2**31 / (heads * 128) tokens still indexes
      in-chunk raw pointers in int32, as in 0.5.1.
    - Block pointers removed (fla PR #1062, after 0.5.1): triton main deleted
      tl.make_block_ptr / tl.advance (triton-lang/triton#10833; both raise
      NotImplementedError), so every kernel in the 19 files that used them
      (modules/{fused_norm_gate,l2norm}.py, modules/conv/triton/kernels.py,
      ops/common/{chunk_delta_h,chunk_h,chunk_o}.py, ops/cp/chunk_delta_h.py,
      ops/gated_delta_rule/{chunk_fwd,gate,wy_fast}.py, ops/gla/chunk.py,
      ops/kda/{chunk_bwd,chunk_intra,chunk_intra_token_parallel,gate,wy_fast}.py,
      ops/utils/{cumsum,pooling,solve_tril}.py) loads and stores through plain
      pointer arithmetic with explicit masks instead. #1062 was applied as a
      three-way merge (base fla 7e46dffc, theirs fla 02e27033) so every
      Unsloth change above stays in place. Plain pointers compile on every
      triton, old and new. Block pointers computed offsets in int64, so the
      loop-derived in-chunk offsets are kept int64 as upstream did afterwards:
      fla PRs #1173 / #1188 in ops/common/{chunk_delta_h,chunk_h}.py (a fresh
      i_t_int64 rather than retyping the loop variable, which torch 2.7 /
      triton 3.3 rejects) and the #1082 o_t lines in
      modules/conv/triton/kernels.py, plus the same widening of the loop-derived
      o_t / last_idx in ops/cp/chunk_delta_h.py and of o_t in the
      chunk_global_cumsum kernels of ops/utils/cumsum.py (neither fixed
      upstream; bitwise neutral at normal sizes). Without them one sequence longer than
      2**31 / (heads * head_dim) tokens hit an illegal memory access. Also
      fla PR #1330 in ops/cp/chunk_delta_h.py: merge_fwd_bwd_kernel's autotune
      key named BT, which is not a kernel argument; triton main rejects that at
      import, which made the whole vendored tree fail to inject.
    - Backported fla PR #1388 (with the #1154 key change it completes) in
      modules/conv/triton/{kernels,ops}.py: NB = cdiv(B*T, 1024) is dropped from
      the causal_conv1d forward / backward autotune keys, signatures and
      launches (neither kernel reads it), so every new 1024-token bucket no
      longer re-tunes and recompiles both kernels.
    - Backported fla PR #1514 in ops/common/chunk_o.py (inline "Unsloth: backported
      from fla PR #1514" comments): chunk_bwd_dv, chunk_bwd_dv_local and
      chunk_bwd_dqkwg take 128-wide K/V tiles on A100-class GPUs (shared memory
      >= the 'ampere' tier, below 'hopper') when every tensor the wrapper loads is
      16-bit, and keep 64 otherwise. Measured on a Colab A100-SXM4-40GB (torch
      2.14.1, triton 3.8.0), Qwen3.5 GDN fwd+bwd, B=1 T=8192 HV=32/64 and packed:
      chunk_bwd_kernel_dqkwg 952 -> 773 us, layer fwd+bwd 1.04-1.05x; parity vs an
      fp32 recurrence unchanged. Every other GPU keeps its tile (the branch is not
      reached on Hopper / Blackwell / Ada / Turing / AMD).
    - Synced ops/kda/fused_recurrent.py (the KDA decode kernel GLM-5.3-Flash,
      Kimi-Linear and Kimi K3 reach through transformers'
      recurrent_kimi_delta_attention) to fla 54ab79ec, minus the API-only
      #1107 (optional A_log) and #1347 (fla.backends dispatch) hunks, each change
      marked with an inline "Unsloth: backported from fla PR #..." comment:
        * PR #1415: BV 32 -> 8 with 1 warp / 3 stages (the gated delta rule
          decode kernel's config). Upstream, H200 / Triton 3.5: 9-20% lower
          kernel latency on dense decode shapes (B 1-32, H 16-32, K=V=128).
          Unsloth gates it by device (_kda_decode_config): A100 measured 5-10%
          slower at batch 8-128, T4 2-14% faster, so sm8x and ROCm keep BV=32 /
          4 warps / 2 stages.
        * PR #1416: dense calls allocate the output with empty_like instead of
          zeros_like (every row is overwritten); packed calls keep the zero fill.
          Upstream, H200: 4-26% lower latency on the same shapes.
        * PR #1329 (this kernel's hunk): int64 program id, so a decode batch
          past 2**31 / (HV * K * V) sequences no longer overflows the int32
          state offsets.
        * PR #1135: mask the g load for K that is not a power of 2.
        * PR #1571: empty packed sequences write their final state (a copy of
          h0, or zeros) instead of leaving it uninitialised.
        * PR #1414: strided state-index tables, per-token states for indexed
          out-of-place storage, and no state-pool writeback when
          output_final_state is off (continuous batching only).
    - Backported fla PR #1582 in ops/gla/chunk.py (chunk_gla_fwd_kernel_o, the
      output kernel of chunk_kda's forward): the causal mask is applied in the
      score load instead of a where() after it. Fixes a CUDA "misaligned
      address" on GB200 / Triton 3.6 (8-warp BK=BV=64 config); upstream measured
      the output kernel at 68.3 -> 59.5 us (B 1, T 8192, H 16, K=V=128, GB200).
      Identical arithmetic.
    - Backported fla PR #996 in ops/backends/__init__.py (+ find_spec_cached in
      utils/_compat.py and utils/__init__.py): BaseBackend.is_available() caches
      its package probe. The dispatch loop calls it on every dispatched call, so
      chunk_kda's forward and its fused WY backward each re-ran an uncached
      find_spec("flash_kda") (about 50 us of host time each when flash_kda is
      not installed).
    - Modified by Unsloth in modules/l2norm.py and modules/fused_norm_gate.py (not
      upstream as of fla 9d478fa), the same change as the #1388 conv backport above:
      NB = cdiv(T, 65536) is dropped from the l2norm_{fwd,bwd}_kernel and
      layer_norm_gated_{fwd,bwd}_kernel autotune keys, signatures and launches
      (no kernel reads it; zoo's _ReuseBestCache already reuses one config across
      buckets), so a new 65536-row bucket no longer recompiles them. The three
      layer_norm_gated kernels also get do_not_specialize=['T'], as upstream has.
    - Modified by Unsloth in ops/utils/cumsum.py (inline "Unsloth:" comment, not
      upstream as of fla 9d478fa): B is dropped from the autotune keys and
      constexpr arguments of the four chunk_{local,global}_cumsum_{scalar,vector}
      kernels (none reads it; the grid carries B * H), so padded batches no
      longer re-tune and recompile per batch size.
    - Modified by Unsloth in ops/common/chunk_o.py (inline "Unsloth:" comment, not
      upstream as of fla 9d478fa): chunk_bwd_kernel_dqkwg takes B as a runtime
      argument in do_not_specialize (it only feeds the dg offset B * T), so the
      GDN / KDA backward no longer compiles one variant per batch size.
    - Modified by Unsloth (inline "Unsloth:" comments), gate-gradient numerics:
        * ops/common/chunk_o.py (chunk_bwd_kernel_dqkwg) and ops/kda/chunk_bwd.py
          (chunk_kda_bwd_kernel_wy_dqkg_fused): the h * dh tile product that feeds
          the gate gradient is cast to fp32 before tl.sum. h / dh are stored in
          k.dtype, so the [BV, BK] product and its tree sum ran in bf16 / fp16
          (fp16 overflowed to inf for large states).
        * ops/common/chunk_h.py (chunk_fwd_kernel_h, g_gamma path): rows past the
          end of a partial last chunk are masked out of exp2(b_g_last - b_g), which
          overflows there and turned h into NaN (0 * inf).
        * ops/gated_delta_rule/gate.py and ops/kda/gate.py: the dt_bias gradient is
          summed from the fp32 dg before dg is cast to g.dtype.
        * ops/kda/gate.py (lower-bound gate backward): sigmoid'(x) is computed as
          r / (1 + r)^2 with r = exp(-|x|); s * (1 - s) was 0 once sigmoid rounded
          to 1.0 in fp32.
        * ops/utils/index.py: prepare_sequence_ids counts segment ends with
          searchsorted, so zero-length segments in cu_seqlens no longer shift the
          ids of every later sequence (also fixes prepare_token_indices).
    - Backported fla PR #1868 (utils/env.py restore_cuda_stack) in
      ops/utils/cache.py (+ inline "Unsloth: backported from fla PR #1868"
      comment): CachedAutotuner._bench reads the CUDA per-thread stack limit
      (cuCtxGetLimit) before each benchmark and sets it back (cuCtxSetLimit) when
      a spilling candidate grew it. The driver otherwise keeps the stack sized for
      every resident thread for the rest of the process: on a B200 a cold Qwen3.5
      style GDN forward + backward left 22,720 B per thread (about 6.1 GB) held
      by chunk_bwd_kernel_dqkwg / l2norm_bwd_kernel candidates the autotuner did
      not pick. utils/_compat.py adds the same restore to autotune_cache_kwargs
      as do_bench for the plain triton.autotune kernels (fla_cache_autotune
      drops it; CachedAutotuner._bench already restores). No change on ROCm,
      without libcuda, or with UNSLOTH_FLA_RESTORE_CUDA_STACK=0.
    - Backported fla PR #1873 in ops/common/chunk_delta_h.py (+ inline "Unsloth:
      backported from fla PR #1873" comment): every multi-stage config of
      chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64 (the GDN / KDA state
      backward) needs 176 KB (K <= 192) or 225 KB (K <= 256) of shared memory
      with fp32 inputs and keys wider than 128, above an A100's 163 KB, so the
      backward raised OutOfResources there. Its config list also offers
      num_stages=1 and an early_config_prune keeps only the single-stage configs
      in that case and only the multi-stage ones everywhere else, so every other
      GPU / dtype / K autotunes over the same candidates as before.
    - Backported fla PR #1930 in modules/fused_norm_gate.py (+ inline "Unsloth:
      backported from fla PR #1930" comment): layer_norm_gated_bwd allocates dg
      with g's dtype, so with residual_in_fp32 / an fp32 gate the gate gradient is
      no longer rounded to x's dtype (bf16) before it returns to autograd.
    - Modified by Unsloth in ops/common/chunk_o.py (inline "Unsloth:" comment):
      chunk_bwd_kernel_dqkwg also offers num_stages=1 (num_warps 4, and 8 off
      Hopper), kept by an early_config_prune only when a loaded operand is
      4-byte and V spans more than one BV block. Every multi-stage config
      overflowed shared memory there (fp32 V = 256 on a B200 asked for
      458896 B), so the GDN backward raised OutOfResources. A call whose
      operands are all 16-bit, or whose V fits one block, autotunes over the
      same candidates as before.
    - Modified by Unsloth in ops/common/chunk_o.py (inline "Unsloth:" comment,
      from fla 6486267): the gated (USE_G) dq / dk dots of chunk_bwd_kernel_dqkwg
      use input_precision tf32x3 (ieee without TF32), so fp32 q / k keep the
      diagonal QK cancellation in dg under strong decay. 16-bit operands are
      unaffected.
    - Modified by Unsloth in ops/utils/cache.py (inline "Unsloth:" comment):
      fla_cache_autotune passes warmup / rep / do_bench to Triton's Autotuner
      only where its signature takes them (Triton 3.0, the torch 2.4 floor, has
      no do_bench and defaults warmup / rep to 25 / 100), and CachedAutotuner
      skips the None-safe hook override when Triton has no
      user_defined_pre_hook / user_defined_post_hook. Newer Triton gets the
      same arguments as before. CachedAutotuner also keeps the key names as
      `keys` when Triton's Autotuner does not (Triton < 3.2 stores only key_idx),
      so an FLA_CACHE_MODE other than disabled no longer raises AttributeError
      at the first launch there.
    - Synced the KDA backward's two KDA-only kernels to fla 717820a (inline
      "Unsloth: synced from fla 717820a" comments), forward and shared files
      unchanged:
        * ops/kda/chunk_bwd.py chunk_kda_bwd_kernel_wy_dqkg_fused + wrapper:
          fla PRs #1870 (implicit adjoint WY), #1913 (dvb reuse through the dead
          dv buffer, restore_value=['dv'] while autotuning) and #1815 (fp32 state
          product, the same as the Unsloth change above), with BK=128 configs on
          A100-class shared memory and a K / V aware config prune. The #1109
          SM100 drop stays narrowed to Triton < 3.4.
        * ops/kda/chunk_intra.py chunk_kda_bwd_intra + its kernels: fla PRs #1869
          (BK=64, one safe_gate diagonal), #1912 (dq / dk / dg updated in place),
          #1924 (merged non-safe diagonal loop, fused dq / dk cast) and #1937
          (separate safe_gate kernel). #1242 / #1554 are upstream there; the
          forward and backward share the same lower_bound GATE_SHIFT anchor and
          the four safe-gate dots keep SAFE_GATE_DOT_PRECISION. These kernels
          index in int64 everywhere (fla #1329), so they take no LONG_INDEXING.
        * ops/utils/op.py: unflatten_program_id from fla 717820a.
      The CUDA graph (USE_GRAPH) path of those kernels is dropped. Not synced:
      the forward's hierarchical 32x32 solve (#1885, with #1889's solve_tril
      helpers, shared with the gated delta rule) and the unified gate cumsum
      (#1880). A100-SXM4-80GB, B 1, H 32, K = V = 128, bf16: the KDA fwd+bwd of
      upstream main is 1.21-1.38x the vendored one, nearly all of it in the
      backward.
    - Backported upstream fixes (2026-12-05): utils/_decorators.py tensor_cache
      matches tensor mutation versions and skips inference tensors (fla
      39e6195; identity only while tracing); ops/utils/cumsum.py and
      ops/gated_delta_rule/gate.py reverse cumsum by reversed indices instead
      of sum - cumsum + s (the reverse-index part of fla 6d9a924);
      ops/utils/solve_tril.py int64 program / chunk / sequence indices as
      upstream main; modules/conv/triton: causal_conv1d final-state gradient
      slot index (fla c89ae76, #1992), compute_dh0_kernel with dht pass-through
      for short sequences and states_fwd_kernel with int64 offsets on a 1-D
      grid, as upstream at c89ae76.
    - Dropped fla/ops/gated_delta_rule/naive.py (the only einops dependency; the
      reference implementation is unused on the fast path).
    - Dropped the three heavy tilelang kernel files
      fla/ops/common/backends/tilelang/{chunk_bwd,parallel_attn_fwd,
      parallel_attn_bwd}.py. The guarded tilelang/__init__.py wrapper is kept;
      its lazy imports of those files execute only when the optional `tilelang`
      package is installed and its backend is selected (not the default path).

file_count = 73 python modules + this MANIFEST + LICENSE
closure_measured = 43 python modules for gated_delta_rule (includes naive.py);
    vendored set drops naive.py, leaving 42, plus 5 for simple_gla (its __init__,
    chunk.py, fused_recurrent.py, common/chunk_h.py, common/fused_recurrent.py),
    plus 15 for kda (11 under ops/kda, 4 under ops/gla), plus 11 for
    ShortConvolution (10 under modules/conv, modules/backends/__init__.py).

vendored_by = Unsloth (unsloth_zoo/_vendored/fla)
"""

# vLLM (Apache-2.0), verbatim from unsloth_zoo/_vendored/vllm/LICENSE.
VLLM_LICENSE = """                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

# Provenance, verbatim from unsloth_zoo/_vendored/vllm/MANIFEST.
VLLM_MANIFEST = """name = vLLM
pull_request = https://github.com/vllm-project/vllm/pull/48792
commit = ccd8197ae9818607cb7e904ffbb83a7ce0fe31fa (refs/pull/48792/head)
upstream = https://github.com/vllm-project/vllm
license = Apache-2.0
license_file = LICENSE
copyright = Copyright contributors to the vLLM project

description =
    The Gated DeltaNet ReplaySSM standard-decode Triton kernel from vLLM PR
    #48792 ("ReplaySSM: cache SSM inputs for faster Gated DeltaNet standard
    decode"), which closed unmerged when its fork was deleted. Released vLLM ships
    ReplaySSM for Mamba2 only; unsloth_zoo.vllm_gdn_replayssm backports the GDN
    path onto released vLLM at runtime and launches this kernel.

exported_api =
    gdn_replayssm_decode.fused_recurrent_gated_delta_rule_replayssm

modifications =
    - gdn_replayssm_decode.py is vllm/third_party/flash_linear_attention/ops/
      fused_recurrent_replayssm.py from the commit above with one change, marked
      "Modified by Unsloth": the launch-config lookup imported from
      vllm.model_executor.layers.mamba.ops.replayssm_config is inlined (released
      vLLM has no "gdn_decode" entry), with the same values as the PR plus a
      T4 (sm75) entry (32, 1, 1, 4) and a per-device cache, a table nk is
      clamped so BK // nk stays >= 16 for small key dims, and the kernel
      imports triton directly instead of vllm.triton_utils.
    - The runtime integration (state page, metadata builder, layer dispatch) is
      Unsloth's own code in unsloth_zoo/vllm_gdn_replayssm.py, ported from the
      same PR.

file_count = 1 python module + __init__.py + this MANIFEST + LICENSE

vendored_by = Unsloth (unsloth_zoo/_vendored/vllm)
"""

# attention-gym upstream license, verbatim from unsloth_zoo/_vendored/attn_gym/LICENSE.
ATTN_GYM_LICENSE = """BSD 3-Clause License

Copyright (c) 2023, Driss Guessous

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

# attention-gym snapshot provenance, verbatim from unsloth_zoo/_vendored/attn_gym/MANIFEST.
ATTN_GYM_MANIFEST = """name = attention-gym (attn_gym)
commit = 26beb363c6d1328851bfc5c9c8691fa2066bd1fa
upstream = https://github.com/meta-pytorch/attention-gym
license = BSD-3-Clause
license_file = LICENSE
copyright = Copyright (c) 2023, Driss Guessous; Copyright (c) 2025 Meta Platforms, Inc. and affiliates

description =
    The sparse gather-attention operator of attention-gym (attn_gym/sparse/
    gather_attn): one softmax over a causal local window plus explicitly indexed
    KV rows, a single shared KV head, an optional per-head attention sink, Triton
    forward and backward kernels registered as torch.library custom ops with fake
    implementations. unsloth_zoo.sparse_attention runs DeepSeek-V4.1 index-gather
    attention and Qwen3.8-Flash-Next QSA attention on it for training.

exported_api =
    attn_gym.sparse.gather_attn.gather_attn
    attn_gym.sparse.gather_attn.RopePair
    attn_gym.sparse.gather_attn.AuxRequest

modifications =
    - Only the Triton closure of gather_attn is vendored: types.py, _cu_seqlens.py,
      _backends/triton/{utils,tune}.py, sparse/gather_attn/{api,impl/__init__,
      impl/ops,impl/reference,impl/triton/*}.py. Pruned: the CuTe backend
      (impl/cute.py, impl/packed_kv.py, impl/indices.py, _backends/cute/*; they
      need cutlass-dsl and tvm_ffi), the lightning indexer and every other
      attention family. Files keep their upstream text except the changes below,
      each marked "Modified by Unsloth".
    - Absolute "attn_gym." imports are package-absolute
      "unsloth_zoo._vendored.attn_gym." imports, so nothing is injected into
      sys.modules and a user's own attention-gym install is untouched.
    - impl/ops.py: the custom-op namespace attn_gym:: is unsloth_attn_gym::, so a
      real attention-gym imported in the same process cannot define the same
      operators twice.
    - sparse/gather_attn/api.py: _select_backend always returns "triton" (CuTe is
      not vendored).
    - _backends/triton/tune.py is rewritten: upstream TritonTuner delegates to the
      CuTe run_tunable machinery (on-disk winner cache, parallel compile). The
      vendored TritonTuner keeps the interface (configs, key, prune, reset) and
      times the surviving candidates in process with triton.testing.do_bench on
      the first launch per key, restoring mutated outputs through reset, and
      memoizes the winner; UNSLOTH_ATTN_GYM_AUTOTUNE=0 pins the first candidate
      that launches. An untimed selection's launch is the call's launch (no second
      launch on a cold key).
    - Python 3.9 (unsloth_zoo requires-python >= 3.9): "from __future__ import
      annotations" added to types.py, _backends/triton/utils.py,
      sparse/gather_attn/impl/{__init__,ops,reference}.py and
      impl/triton/{backward,forward,primitives}.py; the runtime aliases
      AttentionInput (api.py) and Grid (tune.py) use typing.Union; the
      dataclass(slots=True) in api.py and types.py passes slots only on 3.10+.
      The Triton kernel modules need triton >= 3.5 (no Python 3.9 wheels): where
      gather_attn cannot be imported, unsloth_zoo.sparse_attention never selects
      it.
    - Relative imports whose target is a package or a dotted submodule are
      spelled absolutely (sparse/__init__.py: gather_attn; gather_attn/api.py:
      impl; gather_attn/impl/ops.py: triton.backward, triton.forward), because
      transformers' custom_object_save opens relative-import targets as files.
    - __init__.py, sparse/__init__.py and sparse/gather_attn/__init__.py are
      narrowed to the vendored closure.
    - 64-bit addressing at long context: _backends/triton/utils.py
      requires_int64_offsets widens at an extent of 2**31 (was above 2**31) and
      adds query_map_offset_dtype; triton/backward.py _build_index_query_map and
      the impl/ops.py fake store the reverse-map CSR offsets (which reach
      seq_len * topk) as int64 once they pass int32 instead of wrapping.
    - Reverse map at 2**31 selections: query_map_offset_dtype widens 1024
      entries before 2**31 so the int32 BLOCK_M tile walk cannot wrap, and
      _build_index_query_map sorts a row longer than INT_MAX (CUDA torch.sort's
      limit up to torch 2.15) in chunks with a stable counting placement.
    - Fewer than 16 heads on the shared-KV schedule: primitives.py
      can_use_shared_kv_schedule accepts 1-128 heads for bare and paired inputs and
      treats a singleton KV head as shared whatever its stride; the forward and
      dQ head tiles (forward.py, backward.py) are at least 16 rows, masked past H.
    - Deterministic paired backward: triton/backward.py _gather_attn_bwd_dsparse_kv
      takes optional RoPE operands (ROPE_DIM, part of its tuning key), and
      _launch_backward runs it (building the reverse map when the forward did not
      save one) instead of raising under torch.use_deterministic_algorithms.
    - Grid limits: impl/__init__.py gather_attn runs batches whose batch * heads
      exceeds 65535 (CUDA grid Y / Z) in slabs and rejects more than 65535 heads.
    - triton/backward.py _gather_attn_bwd_dlocal_kv_tma forms its tile starts at
      the offset width (int64 when selected) and narrows only tensor-map
      coordinates to int32.
    - _backends/triton/tune.py: under torch.use_deterministic_algorithms the tuner
      pins the first config that launches (keyed apart from timed winners), so
      tile sizes and accumulation order do not vary between processes.
    - primitives.py cat_vectors / cat_rows replace tl.cat(..., dim=0) in the dK/dV
      kernels (backward.py, shared_backward.py) with order-preserving join,
      permute and reshape: tl.cat's dim keyword needs Triton >= 3.7.
    - triton/backward.py: shared-KV selections whose atomic sparse-KV grid Z would
      pass 65535 take the output-owned kernels instead.
    - triton/backward.py: shared-KV per-head sparse-KV partials run in head chunks
      of at most 1 GiB, reduced in FP32, when all heads would not fit that budget.
      The chunk is a power of two heads (_head_chunk), so H (a constexpr) takes
      few values instead of compiling new kernels per sequence length.
    - primitives.py can_use_shared_kv_schedule takes fewer than 16 heads only on
      capability 10.x / 11.x (SM12x shared memory fits no width-512 forward config).
    - triton/backward.py _index_query_map_keys puts query positions and selection
      tiles together on grid X, so packed selections past 65535 tiles launch.
    - impl/__init__.py: shared-KV calls split batches only past 65535 batch elements
      when every launch puts only the batch on grid Y (forward-only calls, and bare
      inputs without a window at latent width != 512). Zero-width RoPE counts as absent
      and forward-only stride-zero KV keeps one launch, as in the forward launcher.

file_count = 18 python modules + this MANIFEST + LICENSE

vendored_by = Unsloth (unsloth_zoo/_vendored/attn_gym)
"""

__all__ = ["FLA_LICENSE", "NOTICE", "FLA_MANIFEST", "VLLM_LICENSE", "VLLM_MANIFEST", "ATTN_GYM_LICENSE", "ATTN_GYM_MANIFEST"]
