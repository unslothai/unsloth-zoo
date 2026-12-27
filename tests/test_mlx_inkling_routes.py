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

import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture
def fusion(monkeypatch):
    from mlx_simulation import mlx_is_simulated

    if mlx_is_simulated():
        pytest.skip(reason = "Requires native MLX array and quantization operations")
    from unsloth_zoo.mlx import inference as fusion
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    return fusion


@pytest.mark.parametrize("k,width", [(4, 32), (2, 2)])
def test_combine_checks_each_metal_address_space(monkeypatch, fusion, k, width):

    def stock(y, w):
        return (y * w[..., None]).sum(axis = -2)

    def kernel(inputs, **kwargs):
        y, w = inputs
        return [stock(y, w) + (w.shape[1] == 1)]

    monkeypatch.setattr(fusion, "_COMBINE_ROUTES_LAUNCHES", {})
    monkeypatch.setattr(fusion, "_COMBINE_ROUTES_VERDICTS", {})
    monkeypatch.setattr(fusion, "_combine_routes_kernel", lambda: kernel)
    for rows in (2, 1, 2):
        y = mx.ones((1, rows, k, width))
        w = mx.ones((1, rows, k))
        for _ in range(3):
            result = fusion._combine_routes_fused(stock, y, w)
            if result is not None:
                assert mx.array_equal(result, stock(y, w)).item()
        assert (result is None) == (rows == 1)


@pytest.mark.parametrize("corrupt", [False, True])
@pytest.mark.parametrize("grouped", [True, "runs"])
def test_verify_checks_tied_expert_order(monkeypatch, fusion, corrupt, grouped):
    indices = mx.array([[[3, 1], [2, 1]]], dtype = mx.uint32)
    stock = indices, mx.ones(indices.shape)
    expected = tuple(mx.array(v, dtype = mx.uint32) for v in (
        [1, 1, 2, 3], [0, 1, 1, 0], [0, 1, 2, 3], [1, 3, 2, 0]
    ))
    order = mx.array([3, 1, 2, 0], dtype = mx.uint32) if corrupt else expected[-1]
    candidate = (*stock, *expected[:-1], order)
    if grouped == "runs":
        runs = mx.array([0x02000001, 0x01020002, 0x01030003, 0, 3], dtype = mx.uint32)
        expected = (*expected, runs)
        candidate = (*candidate, runs)
    monkeypatch.setattr(fusion, "_ROUTE_TOPK_VERDICTS", {})
    monkeypatch.setattr(fusion, "_route_topk_launch", lambda key: lambda *args: candidate)
    args = (lambda *args: stock, mx.ones((1, 2, 4)), mx.ones((32, 4)), mx.zeros(32), 2, 8.0)
    first = fusion._route_topk(*args, grouped = grouped)
    assert len(first) == len(candidate)
    for actual, want in zip(first[2:], expected):
        assert mx.array_equal(actual, want).item()
    assert list(fusion._ROUTE_TOPK_VERDICTS.values()) == [not corrupt]
    assert fusion._route_topk(*args, grouped = grouped) is (None if corrupt else candidate)


@pytest.mark.parametrize("rows,k", [(4, 1), (7, 1), (8, 8)])
def test_verify_run_layout(fusion, rows, k):
    _, indices, grouping = fusion._verify_experts_probe_inputs(32, rows, k, 64)
    experts, source, identity, order, runs = (a.tolist() for a in grouping)
    flat = indices.reshape(-1).tolist()
    assert order == sorted(range(rows * k), key = flat.__getitem__)
    assert source == [i // k for i in order]
    assert identity == list(range(rows * k))
    assert experts == sorted(flat)
    unique = sorted(set(flat), key = lambda e: (-flat.count(e), e))
    assert runs[-1] == len(unique)
    for word, expert in zip(runs, unique):
        assert (word & 65535, (word >> 16) & 255, word >> 24) == (
            expert, experts.index(expert), flat.count(expert)
        )
    assert not any(runs[len(unique):-1])


def test_verify_plain_expert_callable_falls_back(fusion, monkeypatch):
    switch = pytest.importorskip("mlx_vlm.models.switch_layers")
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    x = mx.ones((1, 4, 64), mx.bfloat16)
    assert list(fusion._verify_route_modes(switch, lambda x, ids: x, x, 2, True)) == [None]


@pytest.mark.parametrize("packed", [False, True])
def test_verify_rechecks_affine_dispatch(fusion, monkeypatch, packed):
    switch = pytest.importorskip("mlx_vlm.models.switch_layers")
    mlp = switch.SwitchGLU(64, 64, 4)
    mlp.set_dtype(mx.bfloat16)
    for name in ("up_proj", "gate_proj", "down_proj"):
        setattr(mlp, name, getattr(mlp, name).to_quantized())
    mlp.eval()
    if packed:
        spec = fusion._moe_switch_specs()[switch.SwitchGLU]
        mlp.__class__ = fusion._fused_moe_gate_up_class(switch.SwitchGLU, *spec)
    x, indices, grouping = fusion._verify_experts_probe_inputs(4, 4, 2, 64)
    key = fusion._verify_experts_key(switch, mlp, 64, 64, 8, 4)
    monkeypatch.setattr(fusion, "_VERIFY_EXPERTS_VERDICTS", {key: True})
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(fusion, "_verify_experts_kernels", lambda mode: object())
    cached = mx.zeros((1, 4, 2, 64), mx.bfloat16)
    monkeypatch.setattr(fusion, "_run_verify_experts", lambda *args: cached)
    args = (switch, mlp, x, indices, grouping)
    assert fusion._verify_experts_fused(*args) is cached
    monkeypatch.setattr(type(mlp), "__call__", lambda self, x, indices: cached + 1)
    assert fusion._verify_experts_fused(*args) is None
    assert mx.all(mlp(x, indices) == 1).item()


def test_nvfp4_eager_probe_defers_staged_rows(fusion, monkeypatch):
    from types import SimpleNamespace

    spec, x = object(), mx.ones(16)
    def launch(value):
        fusion._NVFP4_T1_TRACE.seen = True
        return value + 1

    monkeypatch.setitem(fusion._NVFP4_T1_VERDICTS, spec, True)
    monkeypatch.setattr(fusion, "_nvfp4_t1_launch", lambda spec: launch)
    monkeypatch.setattr(fusion, "_nvfp4_t1_kernels", lambda: SimpleNamespace(dummy = x))
    pending, submissions = [lambda: None], []
    monkeypatch.setattr(fusion.offload.STAGED_FILLS, "fills", pending, raising = False)
    monkeypatch.setattr(mx, "async_eval", lambda y: submissions.append(bool(pending)))
    disabled = fusion._nvfp4_compile_disabled()
    try:
        mx.disable_compile()
        result = fusion._nvfp4_t1_run(spec, (x,), None)
        assert not submissions and result is None
        pending.clear()
        assert fusion._nvfp4_t1_run(spec, (x,), None) is not None
        assert submissions == [False]
    finally:
        if not disabled:
            mx.enable_compile()


def test_nvfp4_marker_requires_original_dispatch(fusion, monkeypatch):
    switch = pytest.importorskip("mlx_vlm.models.switch_layers")
    base = switch.SwitchGLU
    mlp = base(64, 64, 4)
    pack = fusion._NVFP4GateUp(mlp, switch.QuantizedSwitchLinear)
    pack.active_scopes = 1
    monkeypatch.setitem(fusion._MOE_GATE_UP_PACKS, id(mlp), pack)
    mlp.__class__ = fusion._fused_moe_gate_up_class(
        base, *fusion._moe_switch_specs()[base], scaled_bindings = ()
    )
    assert fusion._is_grouped_switch(switch, mlp)
    monkeypatch.setattr(type(mlp), "__call__", lambda self, x, indices: x)
    assert not fusion._is_grouped_switch(switch, mlp)


@pytest.mark.parametrize("mode,group", [("nvfp4", 16), ("affine", 64)])
def test_packed_gate_up_reuses_token_indices(fusion, monkeypatch, mode, group):
    from unittest.mock import Mock

    weights = mx.random.normal((8, 32, 64), key = mx.random.key(12))
    quant = mx.quantize(weights, group_size = group, bits = 4, mode = mode)
    x = mx.random.normal((1, 2, 1, 1, 64), key = mx.random.key(13))
    indices = mx.array([[[1, 5], [3, 1]]], dtype = mx.uint32)
    stock = mx.gather_qmm(x, *quant, rhs_indices = indices, group_size = group, bits = 4, mode = mode)
    pack = object.__new__(fusion._PackedMoEGateUp)
    pack.metadata = (group, 4, mode)
    pack.arrays = dict(zip(("weight", "scales", "biases"), quant))
    pack.gate = None
    monkeypatch.setattr(mx, "gather_qmm", Mock(wraps = mx.gather_qmm))
    for _ in range(2):
        actual = mx.concatenate(pack.project(x, indices, False), axis = -1)
        assert mx.array_equal(actual, stock).item()
    first, second = (call.kwargs.get("lhs_indices") for call in mx.gather_qmm.call_args_list)
    assert first is not None and first is second
    assert first.tolist() == [[[0], [1]]]


def test_compile_probe_without_metal_kernels(fusion, monkeypatch):
    def unexpected_kernels():
        pytest.fail("The compile probe must not initialize NVFP4 Metal kernels")

    monkeypatch.setattr(fusion, "_nvfp4_t1_kernels", unexpected_kernels)
    disabled = fusion._nvfp4_compile_disabled()
    try:
        mx.disable_compile()
        assert fusion._nvfp4_compile_disabled()
        mx.enable_compile()
        assert not fusion._nvfp4_compile_disabled()
    finally:
        if disabled:
            mx.disable_compile()
        else:
            mx.enable_compile()


@pytest.mark.parametrize("mode,group", [("nvfp4", 16), ("affine", 64)])
def test_compiled_switch_uses_current_weights(fusion, mode, group):
    from mlx import nn

    p = nn.Module()
    p.mode, p.group_size, p.bits = mode, group, 4
    x = mx.random.normal((1, 1, 1, 1, 64), key = mx.random.key(10))
    indices = mx.array([[[3, 1]]], dtype = mx.uint32)
    lhs = mx.zeros((1, 1, 1), dtype = mx.uint32)
    @mx.compile
    def compiled(arrays, x, indices, lhs):
        return fusion._inkling2_apply_proj(spec, arrays, x, indices, lhs)

    for seed in (11, 12):
        w = mx.random.normal((4, 32, 64), key = mx.random.key(seed))
        quant = mx.quantize(w, group_size = group, bits = 4, mode = mode)
        for name, array in zip(("weight", "scales", "biases"), quant):
            setattr(p, name, array)
        spec, arrays = fusion._inkling2_extract_proj(p, True)
        actual = compiled(arrays, x, indices, lhs)
        expected = mx.gather_qmm(x, *quant, rhs_indices = indices, group_size = group, bits = 4, mode = mode)
        assert mx.array_equal(actual, expected).item()
