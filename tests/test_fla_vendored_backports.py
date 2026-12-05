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
* solve_tril indexes with int64 like upstream (int32 wraps at T = 524288 with H = 64).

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
    import os, sys, json
    os.environ["TRITON_INTERPRET"] = "1"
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
    line = [l for l in out.stdout.splitlines() if l.startswith("RESULT ")]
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
        s2 = torch.randn(1, T2, H)
        o = torch.empty_like(s2)
        jit(C.chunk_local_cumsum_scalar_kernel)[(1, H)](
            s2, o, None, None, None, T2, H = H, BT = BT, REVERSE = True, HAS_SCALE = False, IS_VARLEN = False,
            HEAD_FIRST = False)
        out["partial"] = (o.double() - rev(s2)).abs().max().item()
        print("RESULT", json.dumps(out))
        """
    )
    assert res["local"] < 1e-5 and res["global"] < 1e-5, res   # main: about 58x relative error
    assert res["forward"] < 1e-5, res
    assert res["gate"] < 1e-3, res                              # main: about 55x
    assert res["partial"] < 1e-5, res


def test_solve_tril_indexes_in_int64():
    src = (VENDORED / "fla" / "ops" / "utils" / "solve_tril.py").read_text()
    assert len(re.findall(r"tl\.program_id\(0\)\.to\(tl\.int64\)", src)) == 3
    assert not re.search(r"chunk_indices \+ i_t \* 2 \+ 1\)\.to\(tl\.int32\)", src)
    assert not re.search(r"cu_seqlens \+ i_n\)\.to\(tl\.int32\)", src)
