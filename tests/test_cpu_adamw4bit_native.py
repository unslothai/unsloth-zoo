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

"""Native CPU step of unsloth's AdamW4bit (optim = "adamw_4bit_unsloth"): bit for bit the torch path of
unsloth/optimizers/adamw_4bit.py (copied below as the reference, sqrt correctly rounded: torch's vectorized float
sqrt is up to 1 ulp off on AVX-512)."""

import math

import pytest
import torch

native = pytest.importorskip("unsloth_zoo.cpu.stochastic_rounding_native")

BLOCK = 128
_NF4 = (
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
)  # fmt: skip
_M32 = 0xFFFFFFFF


def _table():
    nf4 = torch.tensor(_NF4, dtype = torch.float64)
    lv = torch.tensor([2.0 ** (-5 * (15 - c) / 15) for c in range(16)], dtype = torch.float64)
    out = torch.zeros(64, dtype = torch.float64)
    out[0:16] = nf4
    out[16:31] = (nf4[1:] + nf4[:-1]) / 2
    out[32:48] = lv
    out[31] = float("inf")
    return out.float()


def _hash(idx, seed):
    x = (idx & _M32) ^ ((seed * 0x9E3779B9) & _M32)
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & _M32
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & _M32
    return x ^ (x >> 16)


def _unpack(codes):
    c = codes.view(-1, 64).to(torch.int64)
    return torch.cat([c & 15, c >> 4], 1)


def _pack(q):
    q = q.view(-1, 2, 64).to(torch.uint8)
    return (q[:, 0] | (q[:, 1] << 4)).reshape(-1)


def _reference_step(p, g, st, tab, b1, b2, eps, wd_factor, step_size, inv_sqrt_bc2, seed):
    """unsloth/optimizers/adamw_4bit.py _step_4bit_torch, one chunk (the chunking does not change the result)."""
    nf4, mids, lv = tab[0:16], tab[16:31], tab[32:48]
    cols = p.shape[-1] if "v_col" in st else 0
    width = cols if cols else BLOCK
    pf, gg = p.view(-1), g.reshape(-1).float()
    nb = st["v_scale"].repeat_interleave(BLOCK)
    if cols:
        nb = torch.minimum(nb.view(-1, cols), st["v_col"][None, :]).reshape(-1)
    sq = lv[_unpack(st["v_codes"])].reshape(-1) * nb
    s = (b2 * (sq * sq) + (1.0 - b2) * (gg * gg)).double().sqrt().float()
    if cols:
        col_new = torch.maximum(torch.zeros(cols), s.view(-1, cols).amax(0))
    idx = torch.arange(pf.numel(), dtype = torch.int64)
    m = nf4[_unpack(st["m_codes"])].reshape(-1) * st["m_scale"].repeat_interleave(BLOCK)
    m = b1 * (m * (sq + eps)) + (1.0 - b1) * gg
    x = pf.float() * wd_factor - step_size * m / (s * inv_sqrt_bc2 + eps)
    if p.dtype == torch.bfloat16:
        noise = (_hash(idx, seed + 1) & 0xFFFF).to(torch.int32)
        pf.copy_(((x.view(torch.int32) + noise) & -65536).view(torch.float32))
    else:
        pf.copy_(x)
    vsn = s.view(-1, BLOCK).amax(1)
    nn = vsn.repeat_interleave(BLOCK)
    if cols:
        nn = torch.minimum(nn.view(-1, cols), col_new[None, :]).reshape(-1)
    k = torch.zeros(s.shape, dtype = torch.int64)
    for c in range(1, 16):
        k += (s >= nn * lv[c]).to(torch.int64)
    k = torch.where(nn > 0, k, torch.zeros_like(k))
    lo, hi = nn * lv[k], nn * lv[(k + 1).clamp(max = 15)]
    u = (_hash(idx, seed) >> 8).to(torch.float32) * (1.0 / 16777216.0)
    q = k + ((hi > lo) & (u * (hi - lo) < s - lo)).to(torch.int64)
    st["v_codes"].copy_(_pack(q))
    st["v_scale"].copy_(vsn)
    r = (m / (lv[q] * nn + eps)).view(-1, BLOCK)
    msn = r.abs().amax(1)
    qm = torch.zeros(r.shape, dtype = torch.int64)
    for j in range(15):
        qm += (r > msn[:, None] * mids[j]).to(torch.int64)
    st["m_codes"].copy_(_pack(qm))
    st["m_scale"].copy_(msn)
    if cols:
        st["v_col"].copy_(col_new)


def _state(p, columns):
    n = p.numel()
    st = {"m_codes": torch.full((n // 2,), 0x77, dtype = torch.uint8), "m_scale": torch.zeros(n // BLOCK),
          "v_codes": torch.zeros(n // 2, dtype = torch.uint8), "v_scale": torch.zeros(n // BLOCK)}
    if columns:
        st["v_col"] = torch.zeros(p.shape[-1])
    return st


def _native_or_skip():
    if not native.native_sr_available():
        pytest.skip("native step not built here (no C++ compiler)")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape,columns", [((256, 384), True), ((256, 384), False), ((130, 256), True),
                                           ((3, 4096), True), ((8192,), False), ((64, 1024), True)])
def test_native_adamw4bit_step_matches_the_torch_path(dtype, shape, columns):
    _native_or_skip()
    tab = _table()
    torch.manual_seed(0)
    w0 = torch.randn(*shape).to(dtype)
    ref, nat = w0.clone(), w0.clone()
    st_ref, st_nat = _state(ref, columns), _state(nat, columns)
    b1, b2, eps, lr, wd = 0.9, 0.999, 1e-8, 1e-3, 0.01
    for t in range(1, 6):
        torch.manual_seed(100 + t)
        g = (torch.randn(*shape) * 10.0 ** (t - 4)).to(dtype)
        if t == 3:
            g.view(-1)[:300] = 0  # zero-gradient elements and whole blocks
        if t == 4 and len(shape) == 2:
            g[:, 0] = 1e3  # one outlier column
        args = (b1, b2, eps, 1.0 - lr * wd, lr / (1.0 - b1 ** t), 1.0 / math.sqrt(1.0 - b2 ** t), 1000 * t + 7)
        _reference_step(ref, g, st_ref, tab, *args)
        assert native.native_adamw4bit_step(nat, g, st_nat, tab, *args, shape[-1] if columns else 0)
        assert torch.equal(ref, nat), f"weights differ at step {t}"
        for key in st_ref:
            assert torch.equal(st_ref[key], st_nat[key]), f"{key} differs at step {t}"


def test_native_adamw4bit_step_declines_what_it_does_not_cover(monkeypatch):
    _native_or_skip()
    tab = _table()
    w = torch.randn(256, 256)
    st = _state(w, True)
    args = (0.9, 0.999, 1e-8, 1.0, 1e-3, 1.0, 1)
    assert not native.native_adamw4bit_step(w.t(), torch.randn(256, 256).t(), st, tab, *args, 256)  # strided
    assert not native.native_adamw4bit_step(w.half(), torch.randn(256, 256).half(), st, tab, *args, 256)
    assert not native.native_adamw4bit_step(w, torch.randn(256, 256), st, tab, *args, 0)  # v_col vs columns
    monkeypatch.setenv("UNSLOTH_CPU_ADAMW4BIT_NATIVE", "0")
    assert not native.native_adamw4bit_step(w, torch.randn(256, 256), st, tab, *args, 256)
    assert torch.equal(st["v_scale"], torch.zeros(512))  # nothing written


@pytest.mark.parametrize("name", ["m_codes", "m_scale", "v_codes", "v_scale", "v_col"])
def test_native_adamw4bit_step_declines_a_strided_state_tensor(name):
    # A strided state view must not reach the op (unit-stride pointers): it would clobber the view's neighbours.
    _native_or_skip()
    tab = _table()
    w = torch.randn(256, 256)
    st = _state(w, True)
    backing = torch.full((st[name].numel(), 2), 7, dtype = st[name].dtype)
    backing[:, 0] = st[name]
    st[name] = backing[:, 0]
    assert not st[name].is_contiguous()
    args = (0.9, 0.999, 1e-8, 1.0, 1e-3, 1.0, 1)
    w0 = w.clone()
    assert not native.native_adamw4bit_step(w, torch.randn(256, 256), st, tab, *args, 256)
    assert torch.equal(w, w0) and bool((backing[:, 1] == 7).all())
