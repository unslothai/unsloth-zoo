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

"""Upstream flash-linear-attention fixes ported to the vendored 0.5.1 snapshot (CPU):

* tensor_cache keys on each tensor's mutation version and skips inference tensors (fla 39e6195): an in-place
  edit of cu_seqlens used to return the stale chunk metadata;
* reverse chunk cumsum loads in reversed order and runs the forward cumsum (fla 6d9a924) instead of
  sum - cumsum + s, which cancelled next to a large value (the GDN / KDA gate backward);
* solve_tril indexes with int64 like upstream (int32 wraps at T = 524288 with H = 64), keeping the TMA
  descriptor coordinates int32 (Triton rejects int64 tensor descriptor offsets);
* causal_conv1d final-state gradients (fla c89ae76 / #1992 and the upstream kernels it builds on): dht[..., 0]
  reaches dx, short sequences pass dht through to dh0, and the states kernel uses int64 offsets.

The kernels run under TRITON_INTERPRET=1 in a child process, with the vendored package importable as `fla`."""

import json
import os
import pathlib
import re
import subprocess
import sys
import textwrap

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
VENDORED = ROOT / "unsloth_zoo" / "_vendored"

_PRELUDE = textwrap.dedent(
    f"""
    import os, sys, json, types
    os.environ["TRITON_INTERPRET"] = "1"
    # stub the parents so fla's `unsloth_zoo._vendored.fla` import skips unsloth_zoo/__init__
    for name, path in (("unsloth_zoo", {str(VENDORED.parent)!r}), ("unsloth_zoo._vendored", {str(VENDORED)!r})):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = [path]
    sys.path.insert(0, {str(VENDORED)!r})
    import torch
    import fla
    assert fla.__file__.startswith({str(VENDORED)!r}), fla.__file__
    """
)


def _child(body):
    pytest.importorskip("triton")
    env = {k: v for k, v in os.environ.items() if k != "FLA_DISABLE_TENSOR_CACHE"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    out = subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(body)],
        capture_output = True, text = True, env = env, timeout = 600,
    )
    line = [x for x in out.stdout.splitlines() if x.startswith("RESULT ")]
    assert out.returncode == 0 and line, out.stderr[-3000:]
    return json.loads(line[-1][len("RESULT "):])


def test_tensor_cache_sees_in_place_edits_and_skips_inference_tensors():
    res = _child(
        """
        from fla.utils import _decorators as D
        calls = []

        @D.tensor_cache
        def meta(cu):
            calls.append(1)
            return cu.tolist()

        cu = torch.tensor([0, 64, 128])
        first = meta(cu)
        again = meta(cu)        # unchanged: a hit
        cu[1] = 32              # in place: same object, new version
        edited = meta(cu)
        with torch.inference_mode():
            inf = torch.tensor([0, 16])
        meta(inf); meta(inf)    # inference tensors have no version: never cached
        print("RESULT", json.dumps({"first": first, "again": again, "edited": edited, "calls": len(calls)}))
        """
    )
    assert res["first"] == res["again"] == [0, 64, 128]
    assert res["edited"] == [0, 32, 128], res
    assert res["calls"] == 4, res


def test_reverse_cumsum_has_no_cancellation_next_to_a_spike():
    res = _child(
        """
        from fla.ops.utils import cumsum as C
        from fla.ops.gated_delta_rule import gate as G

        def jit(k):
            while type(k).__name__ not in ("JITFunction", "InterpretedFunction"):
                k = getattr(k, "fn", None) or getattr(k, "__wrapped__")
            return k

        def rev(x):
            return torch.flip(torch.cumsum(torch.flip(x.double(), [1]), 1), [1])

        def rel(o, ref):
            return ((o.double() - ref).abs() / ref.abs()).max().item()

        T, H, BT = 64, 2, 64
        s = torch.full((1, T, H), -1e-4)
        s[0, 0, :] = -1e4                       # one spike at the chunk head
        out = {}
        o = torch.empty_like(s)
        jit(C.chunk_local_cumsum_scalar_kernel)[(1, H)](
            s, o, None, None, None, T, H = H, BT = BT, REVERSE = True, HAS_SCALE = False, IS_VARLEN = False,
            HEAD_FIRST = False)
        out["local"] = rel(o, rev(s))
        o = torch.empty_like(s)
        jit(C.chunk_global_cumsum_scalar_kernel)[(H,)](
            s, o, None, None, T, H = H, BT = 16, REVERSE = True, HAS_SCALE = False, IS_VARLEN = False,
            HEAD_FIRST = False)
        out["global"] = rel(o, rev(s))
        o = torch.empty_like(s)                 # forward direction unchanged
        jit(C.chunk_local_cumsum_scalar_kernel)[(1, H)](
            s, o, None, None, None, T, H = H, BT = BT, REVERSE = False, HAS_SCALE = False, IS_VARLEN = False,
            HEAD_FIRST = False)
        out["forward"] = rel(o, torch.cumsum(s.double(), 1))
        g = torch.full((1, T, H), -9.0)
        g[0, 0, :] = 1e4                        # gate = -softplus(g): -1e4 then about -1.2e-4
        o = torch.empty_like(g)
        jit(G.gdn_gate_chunk_cumsum_scalar_kernel)[(1, H)](
            g, torch.zeros(H), None, o, None, None, None, T, H = H, BT = BT, REVERSE = True, HAS_BIAS = False,
            HAS_SCALE = False, IS_VARLEN = False)
        out["gate"] = rel(o, rev(-torch.nn.functional.softplus(g.double())))
        # Partial last chunk (T not a multiple of BT): the reversed loads start in the masked tail.
        T2 = 40
        torch.manual_seed(0)
        s2 = torch.randn(1, T2, H)
        o = torch.empty_like(s2)
        jit(C.chunk_local_cumsum_scalar_kernel)[(1, H)](
            s2, o, None, None, None, T2, H = H, BT = BT, REVERSE = True, HAS_SCALE = False, IS_VARLEN = False,
            HEAD_FIRST = False)
        # Scaled by the largest sum: the reverse sums reach about 28, where 1e-5 absolute is 2-3 fp32 ulps (CI saw
        # 1.1e-5 on a correct kernel). A masked-tail bug is off by about the size of the values themselves.
        ref = rev(s2)
        out["partial"] = ((o.double() - ref).abs().max() / ref.abs().max()).item()
        g2 = torch.randn(1, T2, H)
        o = torch.empty_like(g2)
        jit(G.gdn_gate_chunk_cumsum_scalar_kernel)[(1, H)](
            g2, torch.zeros(H), None, o, None, None, None, T2, H = H, BT = BT, REVERSE = True, HAS_BIAS = False,
            HAS_SCALE = False, IS_VARLEN = False)
        ref = rev(-torch.nn.functional.softplus(g2.double()))
        out["gate_partial"] = ((o.double() - ref).abs().max() / ref.abs().max()).item()
        print("RESULT", json.dumps(out))
        """
    )
    assert res["local"] < 1e-5 and res["global"] < 1e-5, res   # main: about 58x relative error
    assert res["forward"] < 1e-5, res
    assert res["gate"] < 1e-3, res                              # main: about 55x
    assert res["partial"] < 1e-5, res
    assert res["gate_partial"] < 1e-5, res


def test_causal_conv1d_final_state_gradients_match_torch():
    # fla.modules.conv imports einops, an optional dependency (not installed on Apple Silicon or in lean CI images).
    pytest.importorskip("einops")
    res = _child(
        """
        import triton.runtime.autotuner as AT
        _orig = AT.Autotuner.prune_configs
        AT.Autotuner.prune_configs = lambda self, kwargs, *a, **k: _orig(self, kwargs, *a, **k)[:1]  # no bench
        from fla.modules.conv.causal_conv1d import causal_conv1d

        def ref(x, w, h0, W):
            T = x.shape[1]
            xp = torch.cat([h0[..., 1:].transpose(1, 2), x], 1) if h0 is not None else \
                torch.nn.functional.pad(x, (0, 0, W - 1, 0))
            y = torch.stack([(xp[:, t:t + W] * w.t()).sum(1) for t in range(T)], 1)
            full = torch.cat([h0.transpose(1, 2), x], 1) if h0 is not None else \
                torch.nn.functional.pad(x, (0, 0, W, 0))
            return y, full[:, -W:].transpose(1, 2)

        out = {}
        torch.manual_seed(0)
        D, W = 16, 4
        for name, T, use_h0 in (("long", 37, False), ("long_h0", 37, True), ("short_h0", 2, True)):
            x = torch.randn(1, T, D, requires_grad = True)
            w = torch.randn(D, W)
            h0 = torch.randn(1, D, W, requires_grad = True) if use_h0 else None
            y, ht = causal_conv1d(x, w, initial_state = h0, output_final_state = True, backend = "triton")
            xr = x.detach().clone().requires_grad_()
            h0r = h0.detach().clone().requires_grad_() if use_h0 else None
            yr, htr = ref(xr, w, h0r, W)
            dy, dht = torch.randn_like(yr), torch.randn_like(htr)
            dht[..., 0] = 1.0
            g = torch.autograd.grad((y * dy).sum() + (ht * dht).sum(), [x] + ([h0] if use_h0 else []))
            gr = torch.autograd.grad((yr * dy).sum() + (htr * dht).sum(), [xr] + ([h0r] if use_h0 else []))
            out[name] = {"y": (y - yr).abs().max().item(), "ht": (ht - htr).abs().max().item(),
                         "dx": (g[0] - gr[0]).abs().max().item()}
            if use_h0:
                out[name]["dh0"] = (g[1][..., 1:] - gr[1][..., 1:]).abs().max().item()
        print("RESULT", json.dumps(out))
        """
    )
    for name, errs in res.items():
        for key, err in errs.items():
            assert err < 1e-5, (name, key, res)   # main: dx 1.0 (long), dx 2.9 / dh0 1.7 (short)


def test_causal_conv1d_states_kernel_offsets_are_int64():
    src = (VENDORED / "fla" / "modules" / "conv" / "triton" / "kernels.py").read_text()
    body = src[src.index("def causal_conv1d_states_fwd_kernel("):]
    body = body[: body.index("\n\n\n")]
    assert "tl.cast(seq_len, tl.int64) - BW" in body
    assert "(pid // ND).to(tl.int64)" in body


def test_solve_tril_indexes_in_int64():
    src = (VENDORED / "fla" / "ops" / "utils" / "solve_tril.py").read_text()
    assert len(re.findall(r"tl\.program_id\(0\)\.to\(tl\.int64\)", src)) == 3
    assert not re.search(r"chunk_indices \+ i_t \* 2 \+ 1\)\.to\(tl\.int32\)", src)
    assert not re.search(r"cu_seqlens \+ i_n\)\.to\(tl\.int32\)", src)


def test_solve_tril_tma_branches_compile_for_sm90():
    # FLA_USE_TMA=1 on sm90+ takes the tensor descriptor branches, whose load / store coordinates must be
    # int32 even though i_t is int64. Compile (no launch) every kernel for sm90 with and without TMA.
    triton = pytest.importorskip("triton")
    try:
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
    except ImportError:
        pytest.skip("triton has no GPUTarget / ASTSource")
    if not hasattr(triton, "compile"):
        pytest.skip("triton has no compile")
    res = _child(
        """
        os.environ.pop("TRITON_INTERPRET", None)
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        import importlib
        ST = importlib.import_module("fla.ops.utils.solve_tril")

        def unwrap(k):
            while type(k).__name__ != "JITFunction":
                k = getattr(k, "fn", None) or getattr(k, "__wrapped__")
            return k

        signature = {
            "A": "*bf16", "Ai": "*bf16", "cu_seqlens": "*i32", "chunk_indices": "*i32", "T": "i32",
            "H": "constexpr", "BT": "constexpr", "USE_TMA": "constexpr", "IS_VARLEN": "constexpr",
            "DOT_PRECISION": "constexpr",
        }
        errors = {}
        for kernel, BT in ((ST.solve_tril_16x16_kernel, 16), (ST.merge_16x16_to_32x32_inverse_kernel, 32),
                           (ST.merge_16x16_to_64x64_inverse_kernel, 64)):
            for is_varlen in (False, True):
                for use_tma in (False, True):
                    constexprs = {"H": 16, "BT": BT, "USE_TMA": use_tma, "IS_VARLEN": is_varlen, "DOT_PRECISION": "ieee"}
                    try:
                        triton.compile(ASTSource(fn = unwrap(kernel), signature = signature, constexprs = constexprs),
                                       target = GPUTarget("cuda", 90, 32))
                    except Exception as e:
                        errors[f"BT={BT} varlen={is_varlen} tma={use_tma}"] = str(e).strip().splitlines()[-1][:200]
        print("RESULT", json.dumps(errors))
        """
    )
    assert res == {}, res   # main: every tma=True variant fails "Block pointers only support 32 bit offsets"
