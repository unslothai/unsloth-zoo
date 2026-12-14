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

"""Vendored fla chunk_h (simple_gla / GLA state kernels) launch on a 1-D grid.

CUDA caps grid y / z at 65535, so the old (K / BK, V / BV, N * H) grid failed to launch for packed
varlen batches with more than 65535 sequence-heads. The kernels now unflatten one program id.
The CPU tests run the kernels under TRITON_INTERPRET=1 in a child process with the vendored
package importable as `fla`; the CUDA test launches N * H > 65535 for real."""

import json
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
VENDORED = ROOT / "unsloth_zoo" / "_vendored"
CHUNK_H = VENDORED / "fla" / "ops" / "common" / "chunk_h.py"

_PRELUDE = textwrap.dedent(
    f"""
    import os, sys, json, types
    os.environ["TRITON_INTERPRET"] = "1"
    for name, path in (("unsloth_zoo", {str(VENDORED.parent)!r}), ("unsloth_zoo._vendored", {str(VENDORED)!r})):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = [path]
    sys.path.insert(0, {str(VENDORED)!r})
    import torch
    torch.set_num_threads(4)
    import triton
    import fla
    assert fla.__file__.startswith({str(VENDORED)!r}), fla.__file__
    from fla.ops.common import chunk_h as CH

    GRIDS = []

    class Spy:
        # Records each launch grid for the given tile, then launches (or not).
        def __init__(self, kernel, meta, launch = True):
            self.kernel, self.meta, self.launch = kernel, meta, launch
        def __getitem__(self, grid):
            def run(**kwargs):
                GRIDS.append(tuple(grid(self.meta)))
                if self.launch:
                    return self.kernel[grid](**kwargs)
            return run
    """
)


def _child(body):
    pytest.importorskip("triton")
    env = {k: v for k, v in os.environ.items() if k != "FLA_DISABLE_TENSOR_CACHE"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.setdefault("OMP_NUM_THREADS", "4")
    out = subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(body)],
        capture_output = True, text = True, env = env, timeout = 900,
    )
    line = [x for x in out.stdout.splitlines() if x.startswith("RESULT ")]
    assert out.returncode == 0 and line, out.stderr[-3000:]
    return json.loads(line[-1][len("RESULT "):])


def test_launch_grid_is_one_dimensional_past_65535_sequence_heads():
    # 40000 packed sequences x 2 heads = 80000 sequence-heads: past CUDA's grid-z limit.
    res = _child(
        """
        meta = {"BK": 32, "BV": 32}
        CH.chunk_fwd_kernel_h = Spy(CH.chunk_fwd_kernel_h, meta, launch = False)
        CH.chunk_bwd_kernel_dh = Spy(CH.chunk_bwd_kernel_dh, meta, launch = False)
        N, L, H, K, V = 40000, 4, 2, 64, 64
        cu = torch.arange(0, N * L + 1, L, dtype = torch.long)
        k = torch.zeros(1, N * L, H, K)
        v = torch.zeros(1, N * L, H, V)
        h, _ = CH.chunk_fwd_h(k = k, v = v, cu_seqlens = cu)
        CH.chunk_bwd_dh(q = k, k = k, v = v, do = v, h0 = None, dht = None, scale = 1.0, cu_seqlens = cu)
        print("RESULT", json.dumps({"grids": GRIDS, "NS": h.shape[1]}))
        """
    )
    assert res["NS"] == 40000
    assert len(res["grids"]) == 2, res
    for grid in res["grids"]:
        assert len(grid) == 1, grid
        assert grid[0] == 2 * 2 * 40000 * 2, grid


def test_chunk_indices_gives_the_state_count_without_a_sync():
    res = _child(
        """
        CH.chunk_fwd_kernel_h = Spy(CH.chunk_fwd_kernel_h, {"BK": 32, "BV": 32}, launch = False)
        from fla.ops.utils import prepare_chunk_indices
        cu = torch.tensor([0, 10, 74, 200], dtype = torch.long)
        k = torch.zeros(1, 200, 2, 32)
        idx = prepare_chunk_indices(cu, 64)
        h, _ = CH.chunk_fwd_h(k = k, v = k, cu_seqlens = cu, chunk_indices = idx)
        h_ref, _ = CH.chunk_fwd_h(k = k, v = k, cu_seqlens = cu)
        print("RESULT", json.dumps({"NS": h.shape[1], "NS_ref": h_ref.shape[1], "rows": len(idx)}))
        """
    )
    assert res["NS"] == res["NS_ref"] == res["rows"] == 1 + 1 + 2, res


def test_autotune_keys_separate_head_dims():
    src = CHUNK_H.read_text(encoding = "utf-8")
    assert "key=['BT', 'USE_G', 'USE_GK', 'USE_GV', 'STATE_V_FIRST', 'K', 'V']," in src
    assert "key=['HQ', 'H', 'K', 'V', 'BT', 'USE_G', 'USE_GK', 'USE_GV', 'IS_VARLEN', 'STATE_V_FIRST']," in src


def test_simple_gla_and_gla_forward_chunk_indices():
    for rel in ("simple_gla/chunk.py", "gla/chunk.py"):
        src = (VENDORED / "fla" / "ops" / rel).read_text(encoding = "utf-8")
        for call in ("chunk_fwd_h(", "chunk_bwd_dh("):
            start = 0
            while (start := src.find(call, start)) != -1:
                if not src[:start].endswith("def "):
                    end = src.index("\n    )", start)
                    assert "chunk_indices=chunk_indices" in src[start:end], (rel, src[start:end])
                start += len(call)


_GPU = textwrap.dedent(
    """
    import os, sys
    os.environ["UNSLOTH_IS_PRESENT"] = "1"
    os.environ["UNSLOTH_VENDORED_FLA_NO_AUTORUN"] = "1"
    import torch
    from unsloth_zoo.temporary_patches.fla_vendor import patch_vendor_fla, _vendored_fla_dir
    patch_vendor_fla()
    import fla
    assert os.path.realpath(fla.__file__).startswith(os.path.realpath(_vendored_fla_dir()))
    from fla.ops.common.chunk_h import chunk_bwd_dh, chunk_fwd_h
    from fla.ops.simple_gla import chunk_simple_gla

    dev = "cuda"
    dt = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation = False) else torch.float16

    # Ungated states against an exact prefix sum: V 96 never divides into whole 64 tiles and
    # K 128 spans several BK tiles, so a mis-strided unflatten writes the wrong tiles.
    torch.manual_seed(0)
    lens = [70, 64, 5, 130, 1]
    H, K, V, BT = 3, 128, 96, 64
    T = sum(lens)
    cu = torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype = torch.int32, device = dev)
    k, q = (torch.randn(1, T, H, K, device = dev).to(dt) for _ in range(2))
    v, do = (torch.randn(1, T, H, V, device = dev).to(dt) for _ in range(2))
    dht = torch.randn(len(lens), H, K, V, device = dev)
    h, ht = chunk_fwd_h(k = k, v = v, cu_seqlens = cu, output_final_state = True, states_in_fp32 = True)
    dh, _ = chunk_bwd_dh(q = q, k = k, v = v, do = do, h0 = None, dht = dht, scale = 0.5,
                         cu_seqlens = cu, states_in_fp32 = True)
    rel = 0.0
    row = 0
    def rerr(x, ref):
        return ((x.double() - ref).abs().max() / ref.abs().max().clamp_min(1e-6)).item()
    for n, (s, e) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist())):
        kv = torch.einsum("thk,thv->thkv", k[0, s:e].double(), v[0, s:e].double())
        qdo = torch.einsum("thk,thv->thkv", q[0, s:e].double(), do[0, s:e].double()) * 0.5
        nc = (e - s + BT - 1) // BT
        for c in range(nc):
            if c:
                rel = max(rel, rerr(h[0, row + c], kv[:c * BT].sum(0)))
            rel = max(rel, rerr(dh[0, row + c], dht[n].double() + qdo[(c + 1) * BT:].sum(0)))
        rel = max(rel, rerr(ht[n], kv.sum(0)))
        row += nc
    print(f"reference_rel_err {rel}")
    assert rel < 1e-2, rel

    # 34000 packed sequences x 2 heads = 68000 sequence-heads (> 65535).
    N, L, H, K, V = 34000, 16, 2, 32, 32
    torch.manual_seed(0)
    cu = torch.arange(0, N * L + 1, L, dtype = torch.int32, device = dev)
    q, k = (torch.randn(1, N * L, H, K, device = dev, dtype = dt) * 0.2 for _ in range(2))
    v = torch.randn(1, N * L, H, V, device = dev, dtype = dt)
    g = torch.nn.functional.logsigmoid(torch.randn(1, N * L, H, device = dev)) * 0.1
    do = torch.randn_like(v)

    def run(sl, c):
        ts = [x[:, sl].detach().clone().requires_grad_(True) for x in (q, k, v, g)]
        o, ht = chunk_simple_gla(*ts, cu_seqlens = c, output_final_state = True)
        o.backward(do[:, sl])
        return [o, ht] + [t.grad for t in ts]

    full = run(slice(None), cu)
    half = N // 2 * L
    a = run(slice(0, half), cu[:N // 2 + 1])
    b = run(slice(half, None), cu[N // 2:] - half)
    err = 0.0
    for i, (f, x, y) in enumerate(zip(full, a, b)):
        cat = torch.cat([x, y], 0 if i == 1 else 1)
        err = max(err, (f.float() - cat.float()).abs().max().item())
    print(f"max_abs_diff {err}")
    assert err == 0.0, err
    print("CHUNK_H_GRID_OK")
    """
)


def test_simple_gla_runs_past_65535_sequence_heads_on_cuda():
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    os.environ.setdefault("UNSLOTH_VENDORED_FLA_NO_AUTORUN", "1")
    try:
        from unsloth_zoo.temporary_patches import fla_vendor
    except ImportError as e:
        pytest.skip(reason = f"unsloth_zoo unavailable: {e}")
    if not fla_vendor._vendored_injection_supported() or fla_vendor._gpu_lacks_dot_instructions():
        pytest.skip(reason = "vendored fla kernels need CUDA + torch>=2.7 + triton>=3.3")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run([sys.executable, "-c", _GPU], env = env, capture_output = True, text = True)
    assert "CHUNK_H_GRID_OK" in proc.stdout, f"stdout=\n{proc.stdout}\nstderr=\n{proc.stderr[-4000:]}"
