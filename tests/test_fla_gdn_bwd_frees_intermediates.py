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

"""The vendored gated delta rule backward must not keep its recomputed intermediates alive (CPU).

u (B*T*Hv*V) is only read by chunk_gated_delta_rule_fwd_h, and w / h / dh / v_new are not read by
prepare_wy_repr_bwd, but as locals they stayed allocated until the function returned, raising each GDN
layer's backward peak at long context. The kernels are replaced with fakes that record weak references,
so the real control flow of chunk_gated_delta_rule_bwd runs without Triton or a GPU."""

import json
import pathlib
import subprocess
import sys
import textwrap

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
VENDORED = ROOT / "unsloth_zoo" / "_vendored"

_BODY = textwrap.dedent(
    f"""
    import os, sys, json, types, weakref
    for name, path in (("unsloth_zoo", {str(VENDORED.parent)!r}), ("unsloth_zoo._vendored", {str(VENDORED)!r})):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = [path]
    sys.path.insert(0, {str(VENDORED)!r})
    import torch
    import fla.ops.gated_delta_rule.chunk as C
    assert C.__file__.startswith({str(VENDORED)!r}), C.__file__

    B, T, H, K, V = 1, 128, 2, 16, 16
    refs = {{}}
    def track(name, t):
        refs[name] = weakref.ref(t)
        return t
    def recompute_w_u_fwd(k, v, **kw):
        return track("w", torch.zeros(B, T, H, K)), track("u", torch.zeros(B, T, H, V))
    def fwd_h(k, w, u, **kw):
        return track("h", torch.zeros(B, 2, H, K, V)), track("v_new", torch.zeros(B, T, H, V)), None
    def dv_local(q, k, g, do, **kw):
        return torch.zeros(B, T, H, V)
    def bwd_dhu(**kw):
        return track("dh", torch.zeros(B, 2, H, K, V)), None, torch.zeros(B, T, H, V)
    def dqkwg(**kw):
        return torch.zeros(B, T, H, K), torch.zeros(B, T, H, K), torch.zeros(B, T, H, K), torch.zeros(B, T, H)
    alive = {{}}
    def prepare_wy_repr_bwd(**kw):
        alive.update({{n: r() is not None for n, r in refs.items()}})
        return torch.zeros(B, T, H, K), torch.zeros(B, T, H, V), torch.zeros(B, T, H), torch.zeros(B, T, H)
    def cumsum(dg, **kw):
        return dg
    C.recompute_w_u_fwd = recompute_w_u_fwd
    C.chunk_gated_delta_rule_fwd_h = fwd_h
    C.chunk_bwd_dv_local = dv_local
    C.chunk_gated_delta_rule_bwd_dhu = bwd_dhu
    C.chunk_bwd_dqkwg = dqkwg
    C.prepare_wy_repr_bwd = prepare_wy_repr_bwd
    C.chunk_local_cumsum = cumsum
    z = lambda *s: torch.zeros(*s)
    C.chunk_gated_delta_rule_bwd(
        q=z(B, T, H, K), k=z(B, T, H, K), v=z(B, T, H, V), g=z(B, T, H), beta=z(B, T, H), A=z(B, T, H, 64),
        scale=1.0, initial_state=None, do=z(B, T, H, V), dht=None,
    )
    print("RESULT " + json.dumps(alive))
    """
)


def test_gdn_bwd_frees_intermediates_before_wy_bwd():
    pytest.importorskip("triton")
    proc = subprocess.run([sys.executable, "-c", _BODY], capture_output = True, text = True, timeout = 300)
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stderr[-3000:]
    alive = json.loads(lines[-1][len("RESULT "):])
    assert set(alive) == {"w", "u", "h", "v_new", "dh"}, alive
    assert not any(alive.values()), f"still referenced in prepare_wy_repr_bwd: {alive}"
