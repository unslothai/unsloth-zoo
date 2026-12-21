# SPDX-License-Identifier: AGPL-3.0-only
import contextlib
import functools
import gc
import inspect
import sys
import textwrap
import threading
import weakref
from copy import copy
from types import FunctionType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from mlx_simulation import mlx_is_simulated

if mlx_is_simulated():
    pytest.skip("Requires native MLX", allow_module_level = True)
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason = "Requires Metal")

import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models import gemma4_text as lm_gemma
from mlx_lm.models import qwen3_next as lm_qwen
from mlx_lm.models import switch_layers as lm
try:
    from mlx_lm.models.activations import SwigluOAI as SwiGLU
except ImportError:  # mlx-lm < 0.32
    from mlx_lm.models.gpt_oss import SwiGLU
from mlx_vlm.models import switch_layers as vlm
from mlx_vlm.models.gemma4 import language as vlm_gemma
from mlx_vlm.models.gemma4.language import GeGLU
from mlx_vlm.models.qwen3_5_moe import language as vlm_qwen
try:
    from mlx_vlm.models.inkling2 import language as vlm_inkling
except ImportError:  # mlx-vlm without Inkling 2
    vlm_inkling = None
from unsloth_zoo.mlx import inference as fusion
from unsloth_zoo.mlx.generate import generation_mode
from unsloth_zoo.mlx.inference import fused_moe_gate_up


QWEN, GEMMA = fusion._QWEN_ROUTING, fusion._GEMMA_ROUTING
_requires_tensor = pytest.mark.skipif(not fusion.nax.nax_available(), reason = "requires the tensor reader")
_requires_inkling = pytest.mark.skipif(vlm_inkling is None, reason = "Requires mlx-vlm with Inkling 2")

@pytest.fixture(autouse = True)
def _fresh_plain_moe_verdicts(monkeypatch):
    monkeypatch.setattr(fusion, "_PLAIN_MOE_VERDICTS", {})   # a forced mismatch must not leak into later tests
    monkeypatch.setattr(fusion, "_ROUTE_TOPK_VERDICTS", {})  # as must Inkling's routing verdicts and launches
    monkeypatch.setattr(fusion, "_ROUTE_TOPK_LAUNCHES", {})
    monkeypatch.setattr(fusion, "_COMBINE_ROUTES_VERDICTS", {})
    monkeypatch.setattr(fusion, "_COMBINE_ROUTES_LAUNCHES", {})


QUANTIZATIONS = [(8, "affine", 64), (4, "affine", 64), (4, "affine", 32), (6, "affine", 32),
                 (4, "mxfp4", 32), (8, "mxfp8", 32), (4, "nvfp4", 16)]


def _model(native, dtype = mx.bfloat16, dims = (2048, 512), quantization = (8, "affine", 64),
           activation = None, bias = True):
    mx.random.seed(19)
    bits, mode, group_size = quantization
    model = native.SwitchGLU(*dims, 8, bias = bias, **({} if activation is None else {"activation": activation}))
    model.set_dtype(dtype)
    nn.quantize(model, bits = bits, group_size = group_size, mode = mode,
                # a hidden width the group size does not divide leaves down_proj native, which the pack ignores
                class_predicate = lambda _, m: hasattr(m, "to_quantized") and not m.weight.shape[-1] % group_size)
    model.eval()
    model.freeze()
    mx.eval(model.parameters())
    return model

def _equal(a, b):
    assert np.array_equal(np.array(a.view(mx.uint8)), np.array(b.view(mx.uint8)))


def _identical(a, b, nan_payload_may_differ = False):
    assert a.dtype == b.dtype
    if nan_payload_may_differ and mx.issubdtype(a.dtype, mx.floating):
        # NaN payload bits vary by hardware (bfloat16 0x7FFF on M1, 0x7FC0 on M3 Max), so only NaN positions are compared; all else stays bit-exact.
        assert mx.array_equal(mx.isnan(a), mx.isnan(b)), "the poisoned positions differ"
        quiet = mx.array(float("nan"), dtype = a.dtype)
        a, b = mx.where(mx.isnan(a), quiet, a), mx.where(mx.isnan(b), quiet, b)
    _equal(a, b)


def _plain_qwen4(width, dtype = mx.bfloat16, quantization = (4, 32), shared_gate = (8, 64), shared = None, router = (8, 64), down = None, **config):
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock
    if fusion._plain_moe_kernels() is None:
        pytest.skip("plain MoE kernels require the pinned MLX on a supported Apple GPU")
    mx.random.seed(21)
    args = SimpleNamespace(hidden_size = 512, moe_intermediate_size = width, shared_expert_intermediate_size = width,
                           num_experts = 512, num_experts_per_tok = 10, norm_topk_prob = True)
    vars(args).update(config)
    block = Qwen4ExpSparseMoeBlock(args); block.set_dtype(dtype)
    if router is not None: block.gate = block.gate.to_quantized(group_size = router[1], bits = router[0])
    block.shared_expert_gate = block.shared_expert_gate.to_quantized(group_size = shared_gate[1], bits = shared_gate[0])
    if shared is not None: nn.quantize(block.shared_expert, group_size = shared[1], bits = shared[0])
    if down is not None: block.switch_mlp.down_proj = block.switch_mlp.down_proj.to_quantized(group_size = down[1], bits = down[0])
    nn.quantize(block, group_size = quantization[1], bits = quantization[0],
                class_predicate = lambda p, m: hasattr(m, "to_quantized") and not isinstance(m, nn.QuantizedLinear) and (router is not None or p != "gate"))
    block.eval(); block.freeze(); mx.eval(block.parameters())
    return block


# Hidden 576 leaves the 8-bit shared gate's last 128-value qmv block half full: lanes past K skip it, as stock does.
@pytest.mark.parametrize("hidden,width,packed,config", [(512, 256, True, {}), (1536, 640, True, {}), (576, 256, True, {}), (512, 256, False, {}),
                                                        (512, 256, True, {"num_experts": 256, "num_experts_per_tok": 8})])
@pytest.mark.parametrize("rows", [1, 2, 3, 7])
def test_plain_moe_qwen4_matches_stock_without_gather_graph(hidden, width, packed, config, rows, monkeypatch):
    block = _plain_qwen4(width, hidden_size = hidden, **config)
    inputs = [mx.ones((1, rows, hidden), mx.bfloat16),
              *(mx.random.normal((1, rows, hidden)).astype(mx.bfloat16) * scale for scale in (3, -2)),
              mx.random.normal((1, rows, hidden * 2)).astype(mx.bfloat16)[..., ::2],
              mx.random.normal((1, rows * 2, hidden)).astype(mx.bfloat16)[:, ::2]]
    expected = [mx.concatenate([block(x[:, i:i + 1]) for i in range(rows)], axis = 1) for x in inputs]
    other = mx.random.normal((1, rows + 1, hidden)).astype(mx.bfloat16)
    other_expected = mx.concatenate([block(other[:, i:i + 1]) for i in range(rows + 1)], axis = 1)
    mx.eval(inputs, expected, other, other_expected); assert memoryview(inputs[-2]).strides[-1] == 2 * inputs[-2].itemsize
    with fusion.inference_scopes(block):
        if not packed: block.switch_mlp.__class__ = fusion._moe_gate_up_pack(block.switch_mlp).original_class
        experts = block._unsloth_moe_routed
        built, factory = [], fusion._plain_moe_plan
        monkeypatch.setattr(fusion, "_plain_moe_plan", lambda *a, **k: built.append(1) or factory(*a, **k))
        call = lambda x, ref: experts.verify(block, x, lambda: ref) if rows > 1 else block(x)
        _equal(call(inputs[0], expected[0]), expected[0])
        plan = experts.verify_plans[rows] if rows > 1 else experts.plain_plan
        assert plan is not None and plan.verdict is True and (plan.router_kernel is None) == (rows == 1)
        if rows > 1:
            checked = []
            _equal(experts.verify(block, other, lambda: checked.append(1) or other_expected), other_expected)
            assert checked == [1] and built == [1]
        calls = _counting_gather_qmm(monkeypatch)
        # Verify widths route in their own launch; one row routes inside gate/up.
        projected, stage = [], "gate_up" if rows == 1 else "route"
        kernel = getattr(plan, stage)
        setattr(plan, stage, lambda *, inputs, **kwargs: projected.append(inputs[stage == "gate_up"]) or kernel(inputs = inputs, **kwargs))
        for x, y in zip(inputs[1:], expected[1:]):
            _equal(call(x, y), y)
            _equal(projected.pop(), mx.concatenate([block.gate(x[:, i:i + 1]) for i in range(rows)], axis = 1))
        assert calls == []


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("matches", [True, False])
def test_plain_moe_qwen4_reuses_a_settled_check_in_a_later_scope(rows, matches, monkeypatch):
    block, x = _plain_qwen4(256), mx.ones((1, rows, 512), mx.bfloat16)
    reference = mx.concatenate([block(x[:, i:i + 1]) for i in range(rows)], axis = 1)
    checks, run = [], fusion._PlainMoE.run
    mx.eval(reference)
    if not matches:
        monkeypatch.setattr(fusion._PlainMoE, "run", lambda self, x: run(self, x) + 1)
    monkeypatch.setattr(fusion, "_settled", functools.partial(lambda real, verdict: checks.append(verdict) or real(verdict), fusion._settled))
    for scope in range(2):
        with fusion.inference_scopes(block):
            experts = block._unsloth_moe_routed
            out = (experts.verify if rows > 1 else experts.plain)(block, x, lambda: reference)
            plan = experts.verify_plans[rows] if rows > 1 else experts.plain_plan
            _equal(out, reference)
            assert plan.verdict is matches and checks == [matches]   # the second scope's plan takes the first's verdict
    with fusion.inference_scopes(block), monkeypatch.context() as patch:
        experts = block._unsloth_moe_routed
        patch.setattr(mx, "default_device", lambda: mx.Device(mx.cpu))   # a native graph on another device rounds its own way
        _equal((experts.verify if rows > 1 else experts.plain)(block, x, lambda: reference), reference)
        assert checks == [matches, matches]


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("change", [None, "replaced", "in_place", "projection", "projection_class", "shared", "training", "contract", "plain_off", "copy"])
def test_plain_moe_qwen4_keeps_its_plans_across_scopes_until_they_change(change, rows, monkeypatch):
    import copy as copies
    block, x = _plain_qwen4(256), mx.random.normal((1, rows, 512)).astype(mx.bfloat16)
    native = lambda b, x = x: mx.concatenate([b(x[:, i:i + 1]) for i in range(x.shape[1])], axis = 1)
    routed = lambda b: vars(b).get("_unsloth_moe_routed")
    run = lambda b, reference: (routed(b).verify if rows > 1 else routed(b).plain)(b, x, lambda: reference) if routed(b) else b(x)
    scopes = fusion.fused_moe_routed_experts if change == "training" else fusion.inference_scopes   # alone: its own `_training` binding turns it away
    if change == "shared": block.shared_expert.down_proj.__class__ = type("Sub", (nn.QuantizedLinear,), {})
    plan_of = lambda b: routed(b) and (routed(b).verify_plans.get(rows) if rows > 1 else routed(b).plain_plan)
    reference = native(block)
    with scopes(block):
        _equal(run(block, reference), reference)
        first = plan_of(block)
        assert first is not None and first.verdict is True
    assert vars(copies.deepcopy(block)).get("_unsloth_moe_routed_kept") is None   # scope state stays with its block
    built, factory = [], fusion._plain_moe_plan
    monkeypatch.setattr(fusion, "_plain_moe_plan", lambda *a, **k: built.append(1) or factory(*a, **k))
    target, common, down = block, block.shared_expert, block.switch_mlp.down_proj
    old, old_projection = down.weight, common.down_proj
    if change == "replaced": down.weight = mx.zeros_like(down.weight)
    elif change == "in_place": down.weight[0] = 0
    elif change == "projection": common.down_proj = copies.copy(common.down_proj)   # the same arrays, another module
    elif change == "projection_class": common.down_proj.__class__ = type("Other", (type(common.down_proj),), {})
    elif change == "shared": type(common.down_proj).__contains__ = lambda self, key: dict.__contains__(self, key)
    elif change == "training": common.down_proj.train()
    elif change == "plain_off": monkeypatch.setenv("UNSLOTH_MLX_PLAIN_MOE", "0")
    elif change == "contract":
        call = type(block.switch_mlp).__call__
        monkeypatch.setattr(type(block.switch_mlp), "__call__", lambda self, *a, **kw: call(self, *a, **kw))
    elif change == "copy": target = copies.copy(block)
    mx.eval(down.weight)
    reference, narrow = native(target), rows > 1 and native(target, x[:, 1:])
    with scopes(target):
        assert change != "replaced" or not any(t is old for plan in routed(target).plans() for group in plan.weights for t in group)
        assert change != "projection" or not any(p is old_projection for plan in routed(target).plans() for p in plan.projections)
        out = run(target, reference)
        _equal(reference if out is None else out, reference)
        plan = plan_of(target)
        assert (plan is first) == (change is None) and (change is not None or built == [])   # kept: nothing built
        assert (plan is None) == (change in ("training", "contract", "plain_off"))
        assert plan is None or plan.verdict is True
        if change is None and rows > 1:   # a new width beside a kept one serves as in a fresh scope
            _equal(routed(target).verify(target, x[:, 1:], lambda: narrow), narrow)
            assert routed(target).verify_plans[rows - 1].verdict is True
    if change == "copy":   # the copy took nothing from the block it was copied from
        with scopes(block):
            _equal(run(block, reference), reference)
            assert plan_of(block) is first
    assert (vars(block).get("_unsloth_moe_routed_kept") is None) == (change in ("training", "contract", "plain_off"))   # a table without plans is not kept
    held = sys.getrefcount(weight := block.shared_expert.down_proj.weight)
    from unsloth_zoo.mlx import repack
    monkeypatch.setattr(repack, "_target_repackable", lambda model: True)
    monkeypatch.setattr(fusion, "_lane_coverage", lambda *a: (None, None, [], ()))   # nothing to pack past the release
    repack.repack_target(block)   # whose ownership checks the kept references would fail
    assert sys.getrefcount(weight) < held or change in ("training", "contract", "plain_off")


def test_repack_target_releases_plans_adopted_into_an_open_scope(monkeypatch):
    from unsloth_zoo.mlx import repack
    block, x = _plain_qwen4(256), mx.ones((1, 1, 512), mx.bfloat16)
    reference = block(x)
    mx.eval(reference)
    with fusion.inference_scopes(block):
        block._unsloth_moe_routed.plain(block, x, lambda: reference)
    weight = block.shared_expert.down_proj.weight
    monkeypatch.setattr(repack, "_target_repackable", lambda model: True)
    monkeypatch.setattr(fusion, "_lane_coverage", lambda *a: (None, None, [], ()))
    with fusion.inference_scopes(block):
        experts = block._unsloth_moe_routed
        assert experts.plain_plan is not None   # adopted from the first scope
        held = sys.getrefcount(weight)
        repack.repack_target(block)
        assert experts.plain_plan is None and sys.getrefcount(weight) < held
        _equal(experts.plain(block, x, lambda: reference), reference)   # rebuilt as a fresh scope would


def test_plain_moe_qwen4_checks_batched_rows_apart_from_a_settled_verify_width(monkeypatch):
    monkeypatch.setattr(fusion, "_verify_nax_gpu", lambda: True)
    block, x = _plain_qwen4(256), mx.random.normal((3, 1, 512)).astype(mx.bfloat16)
    reference = mx.concatenate([block(x[i:i + 1]) for i in range(3)])
    mx.eval(reference)
    with fusion.inference_scopes(block):
        experts = block._unsloth_moe_routed
        _equal(experts.verify(block, x.reshape(1, 3, 512), lambda: reference.reshape(1, 3, 512)), reference.reshape(1, 3, 512))
        assert experts.verify_plans[3].verdict is True
        assert experts.verify_plans[3].first["threadgroup"] == (32, 1, 1)
        assert experts._width_plan(block, 4, batched = True).first["threadgroup"] == (32, 4, 1)
    with fusion.inference_scopes(block):
        experts, off = block._unsloth_moe_routed, reference + 1   # a native graph that disagrees at the batched shape
        _equal(experts.batch(block, x, lambda: off), off)
        assert experts.batch_plans[3].verdict is False and experts.batch(block, x, lambda: off) is None
        assert experts.batch_plans[3].first["threadgroup"] == (32, 4, 1)
    with fusion.inference_scopes(block):
        experts = block._unsloth_moe_routed
        _equal(experts.batch(block, x[:2], lambda: reference[:2]), reference[:2])
        assert experts.batch_plans[2].verdict is True


@pytest.mark.parametrize("rows", [1, 3])
def test_plain_moe_qwen4_runs_on_tensor_unit_gpus(rows, monkeypatch):
    block, x = _plain_qwen4(256), mx.ones((1, rows, 512), mx.bfloat16)
    reference = mx.concatenate([block(x[:, i:i + 1]) for i in range(rows)], axis = 1)
    mx.eval(reference)
    monkeypatch.setattr(fusion, "_simd_matrix_gpu", lambda: False)
    fusion._plain_moe_kernels.cache_clear(); fusion._union_down_kernels.cache_clear()
    try:
        with fusion.inference_scopes(block):
            experts = block._unsloth_moe_routed
            for p in (experts.mlp.gate_proj, experts.mlp.up_proj, experts.mlp.down_proj):   # as the tensor-unit swap does
                p.__class__ = type("Swapped", (type(p),), {"_unsloth_nax_qmm_native": fusion._native_type(p)})
            _equal((experts.verify if rows > 1 else experts.plain)(block, x, lambda: reference), reference)
            plan = experts.verify_plans[rows] if rows > 1 else experts.plain_plan
            assert plan is not None and plan.verdict is True
    finally:
        fusion._plain_moe_kernels.cache_clear(); fusion._union_down_kernels.cache_clear()


@pytest.mark.parametrize("config", [{}, {"quantization": (4, 64), "shared": (8, 64), "down": (5, 64), "num_experts": 256, "num_experts_per_tok": 8}])
@pytest.mark.parametrize("broken", [None, "scale", "place", "mates"])
def test_union_moe_down_serves_fast_verify_blocks_row_by_row(config, broken, monkeypatch):
    if fusion._union_down_kernels() is None:
        pytest.skip("the union down needs a SIMD-group-matrix GPU without tensor units")
    monkeypatch.setattr(fusion, "_UNION_MOE_VERDICTS", {})
    monkeypatch.delenv("UNSLOTH_MLX_UNION_MOE", raising = False)
    rows, narrow = 8, fusion._UNION_DOWN_MIN_ROWS - 1
    block = _plain_qwen4(256, **config)
    x = mx.random.normal((1, rows, 512)).astype(mx.bfloat16) * 2
    other = mx.concatenate([x[:, :1], mx.random.normal((1, rows - 1, 512)).astype(mx.bfloat16)], axis = 1)
    native = lambda x: mx.concatenate([block(x[:, i:i + 1]) for i in range(x.shape[1])], axis = 1)
    expected, other_expected, narrow_expected = native(x), native(other), native(x[:, :narrow])
    mx.eval(expected, other_expected, narrow_expected)
    unions, run = [], fusion._PlainMoE.run

    def spied(self, x, union = False):
        out = run(self, x, union)
        unions.append(union)
        if union and broken == "scale":
            return out * 1.5
        # Rounding-close changes to four elements of the block's last row: always, or by its difference from the row before.
        nudge = lambda row, by: mx.concatenate([row[..., :4] * (1 + by / 64), row[..., 4:]], axis = -1)
        if union and broken == "place":
            return mx.concatenate([out[:, :-1], nudge(out[:, -1:], 1)], axis = 1)
        if union and broken == "mates":
            return mx.concatenate([out[:, :-1], nudge(out[:, -1:], mx.tanh(out[:, -2:-1, :4] - out[:, -1:, :4]))], axis = 1)
        return out
    monkeypatch.setattr(fusion._PlainMoE, "run", spied)
    tiles, down, combine = fusion._union_down_kernels()
    launched, failing = [], []

    def launch(**kwargs):
        launched.append(1)
        if failing:
            raise ValueError("a launch that cannot run")
        return down(**kwargs)
    monkeypatch.setattr(fusion, "_union_down_kernels", lambda: (tiles, launch, combine))
    with fusion.inference_scopes(block):
        experts = block._unsloth_moe_routed
        exact = experts.verify(block, x, lambda: expected)
        plan = experts.verify_plans[rows]
        plain_down, plan.down = plan.down, lambda **kwargs: unions.append(False) or plain_down(**kwargs)
        _equal(exact, expected)   # Exact keeps the plan
        assert plan.union is not None and plan.union_verdict is None and unions and not any(unions)
        unions.clear()
        monkeypatch.setattr(fusion._VERIFY_STATE, "lane", True, raising = False)
        fast = experts.verify(block, x, lambda: expected)
        assert plan.union_verdict is (broken is None) and any(unions)
        if broken:
            _equal(fast, exact)
            assert unions[-1] is False
            return
        assert fusion.attention.rounding_close(fast, exact) and all(unions) and launched   # served, the plan never ran
        unions.clear()
        _equal(experts.verify(block, other, lambda: other_expected)[:, 0], fast[:, 0])   # its tile mates changed
        _equal(experts.verify(block, x[:, :narrow], lambda: narrow_expected), narrow_expected)
        assert unions == [True, False] and experts.verify_plans[narrow].union is None
        failing.append(1)   # an admitted union that stops running falls back to the plan
        _equal(experts.verify(block, x, lambda: expected), exact)
        assert plan.union_verdict is False
    monkeypatch.setenv("UNSLOTH_MLX_UNION_MOE", "0")
    failing.clear()
    with fusion.inference_scopes(block):
        unions.clear()
        _equal(block._unsloth_moe_routed.verify(block, x, lambda: expected), exact)
        assert unions and not any(unions)


def test_verify_moe_qwen4_dispatch_pins_through_stdlib_helpers():
    # The verifier path reads os.environ.get, i.e. Mapping.get, whose module names itself collections.abc; an
    # unpinned dispatch sends every verify step down the native graph. Needs no Metal, unlike the plan tests below.
    language = pytest.importorskip("mlx_vlm.models.qwen4_exp.language")
    cls = fusion._exact_verify_class(language.Qwen4ExpBatchInvariantForward, "qwen4_exp")
    dispatch = fusion._MOE_VERIFY_DISPATCH.get(cls)
    assert dispatch is not None and dispatch.check()


def test_verify_moe_qwen4_refuses_strided_native_router():
    block = _plain_qwen4(256)
    block.gate.weight = mx.stack([block.gate.weight] * 2, axis = -1)[..., 0]
    x = mx.ones((1, 3, 512), mx.bfloat16)
    reference = block(x)
    with fusion.inference_scopes(block):
        experts = block._unsloth_moe_routed
        assert fusion._plain_moe_plan(block, experts, 3) is None
        assert experts.verify(block, x, lambda: reference) is None  # the caller's routed path takes it


@pytest.mark.parametrize("method,where", [(m, w) for m in ("_linear", "_linears", "_switch_glu") for w in ("instance", "class")]
                         + [("swiglu", "global"), ("_linear", "mro"), ("_linear", "before_instance"), ("_linear", "before_class"), ("_linear", "cached_instance"), ("_linear", "code"), ("_linear", "closure"), ("_linear", "namespace"), ("_linear", "body"), ("_linear", "repack")])
def test_verify_moe_qwen4_guards_native_verifier_dispatch(method, where, monkeypatch):
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpBatchInvariantForward as Native
    block, x, shift = _plain_qwen4(256), mx.ones((1, 3, 512), mx.bfloat16), [0]
    before = where.startswith("before") or where in ("namespace", "body")
    if where == "closure": monkeypatch.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", "0")
    if where == "repack" and not fusion.repack.install_verify():
        pytest.skip("the repack verifier contract does not resolve for this package")
    with fusion.inference_scopes(block), contextlib.ExitStack() as restore:
        if where == "namespace":
            fn = Native._linear.__globals__["_target_verify_linear"]
            monkeypatch.setitem(Native._linear.__globals__, "_target_verify_linear", FunctionType(fn.__code__, dict(fn.__globals__), closure = fn.__closure__))
        if where == "body":
            fn = Native._linear.__globals__["_target_verify_linear"]
            def unverified(linear, x): return True
            monkeypatch.setitem(fn.__globals__, "_use_target_verify_dense", FunctionType(unverified.__code__, fn.__globals__))
        if where == "before_class":
            linear = Native._linear
            monkeypatch.setattr(Native, "_linear", lambda self, *a: linear(self, *a) + shift[0])
        verifier = fusion._exact_verify_class(Native, "qwen4_exp", Native._linear, where)()
        if where == "mro": restore.callback(setattr, type(verifier), "__bases__", type(verifier).__bases__)
        monkeypatch.setattr(fusion._VERIFY_STATE, "serving", True, raising = False)
        monkeypatch.setattr(fusion._VERIFY_STATE, "plain_decode", False, raising = False)
        original = Native._feed_forward.__globals__[method] if where == "global" else getattr(verifier, method)
        def changed(*args):
            result = original(*args)
            return tuple(v + shift[0] for v in result) if isinstance(result, tuple) else result + shift[0]
        def replace():
            if where == "global": monkeypatch.setitem(Native._feed_forward.__globals__, method, changed)
            elif where == "repack":
                from mlx_vlm.speculative.ops import linear as ops
                installed = ops._target_verify_optimized_affine_linear
                foreign = FunctionType(installed.__code__, installed.__globals__, closure = installed.__closure__)
                foreign._unsloth_exact_route_of = installed._unsloth_exact_route_of
                monkeypatch.setattr(ops, "_target_verify_optimized_affine_linear", foreign)
                assert fusion._exact_verify_class(Native, "qwen4_exp", object()) is None
            elif where == "closure":
                fn = verifier._linear.__func__
                cell = dict(zip(fn.__code__.co_freevars, fn.__closure__))["projected"]
                projected = cell.cell_contents
                monkeypatch.setattr(cell, "cell_contents", lambda *a: projected(*a) + 16)
            elif where == "code":
                def code():
                    base = eligible = projected = None
                    def changed(self, p, x):
                        (base, eligible, projected)
                        return projected(self, p, x) + 16
                    return changed.__code__
                replacement = code()
                assert replacement.co_freevars == verifier._linear.__func__.__code__.co_freevars
                monkeypatch.setattr(verifier._linear.__func__, "__code__", replacement)
            elif where == "mro": type(verifier).__bases__ = (type("Changed", (Native,), {method: lambda self, *a: changed(*a)}),)
            elif where.endswith("instance"): monkeypatch.setattr(verifier, method, changed)
            else: monkeypatch.setattr(type(verifier), method, lambda self, *a: changed(*a))
        if where == "before_instance": replace()
        _equal(verifier._feed_forward(block, x), Native._feed_forward(verifier, block, x))
        plan = block._unsloth_moe_routed.verify_plans.get(3)
        assert plan is None if before else plan.verdict is True
        if where == "cached_instance":
            context = fusion._moe_verifier_context(verifier)
            monkeypatch.setattr(fusion._VERIFY_STATE, "moe_verifier", (verifier, context, True), raising = False)
        if not before: replace()
        shift[0] = 16
        calls, run = [], fusion._PlainMoE.run
        monkeypatch.setattr(fusion._PlainMoE, "run", lambda self, x: (calls.append(1), run(self, x))[1])
        _equal(verifier._feed_forward(block, x), Native._feed_forward(verifier, block, x))
        assert calls == []


def test_verify_moe_dispatch_needs_no_unrelated_family(monkeypatch):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward
    monkeypatch.delitem(sys.modules, "mlx_vlm.models.qwen4_exp.language", raising = False)
    cls = type("OtherFamily", (Qwen3_5BatchInvariantForward,), {})
    assert fusion._moe_verifier_class(cls) is cls and cls not in fusion._MOE_VERIFY_DISPATCH


@pytest.mark.parametrize("change", ["training", "weight", "activation", "top_k", "projection", "quantization", "router_class", "shared_class", "mlp_class", "bias", "combine", "shared_gate", "router_bias", "router_training", "scale_global", "scale_namespace", "scale_shadow", "router_global", "switch_call", "mro_call", "instance_call", "pack_call", "pack_global", "bases",
    *((path, "__call__") for path in ("", "_unsloth_router_native", "switch_mlp", "shared_expert", "gate", "shared_expert_gate", "switch_mlp.activation",
                                      *(f"{parent}.{projection}" for parent in ("switch_mlp", "shared_expert") for projection in ("gate_proj", "up_proj", "down_proj"))))])
@pytest.mark.parametrize("rows", [1, 3])
def test_plain_moe_qwen4_refuses_changed_plan(change, rows, monkeypatch):
    block, x = _plain_qwen4(256), mx.ones((1, rows, 512), mx.bfloat16)
    reference = mx.concatenate([block(x[:, i:i + 1]) for i in range(rows)], axis = 1)
    if change == "scale_namespace":
        method = type(block)._shared_expert_scale
        monkeypatch.setattr(type(block), "_shared_expert_scale", FunctionType(method.__code__, dict(method.__globals__)))
    with fusion.inference_scopes(block), contextlib.ExitStack() as restore:
        if change == "bases": restore.callback(setattr, type(block.switch_mlp), "__bases__", type(block.switch_mlp).__bases__)
        routed = block._unsloth_moe_routed
        mx.eval(routed.verify(block, x, lambda: reference) if rows > 1 else block(x))
        plan = routed.verify_plans[rows] if rows > 1 else routed.plain_plan
        assert plan.verdict is True
        if change == "training": block.train()
        elif change == "weight": block.switch_mlp.down_proj.weight = mx.zeros_like(block.switch_mlp.down_proj.weight)
        elif change == "activation": block.switch_mlp.activation = lambda a, b: a + b
        elif change == "top_k": block.top_k = 9
        elif change == "quantization": block.shared_expert.down_proj.group_size = 64
        elif change == "router_class": block.gate.__class__ = type("ChangedRouter", (type(block.gate),), {})
        elif change == "shared_class": block.shared_expert.__class__ = type("ChangedShared", (type(block.shared_expert),), {})
        elif change == "mlp_class": block.switch_mlp.__class__ = type("EqualType", (type,), {"__eq__": lambda *a: True, "__hash__": type.__hash__})("ChangedMLP", (type(block.switch_mlp),), {})
        elif change == "bias": block.shared_expert.down_proj.bias = mx.ones((512,), mx.bfloat16)
        elif change == "combine": block.switch_mlp._combine = lambda *args: x
        elif change == "shared_gate": block.shared_expert_gate = block.gate
        elif change == "router_bias": block.gate.bias = mx.ones((512,), mx.float32)
        elif change == "router_training": block.gate.train()
        elif isinstance(change, tuple):
            target = fusion._resolve_dotted(block, change[0]) if change[0] else block
            monkeypatch.setattr(target if isinstance(target, type) else type(target), change[1], lambda *a, **kw: x, raising = False)
        elif change == "switch_call":
            call = type(block.switch_mlp).__call__
            monkeypatch.setattr(type(block.switch_mlp), "__call__", lambda self, *a, **kw: call(self, *a, **kw) + 16)
        elif change == "mro_call": monkeypatch.setattr(nn.Module, "__call__", lambda *a: x, raising = False)
        elif change == "instance_call": monkeypatch.setitem(vars(block.switch_mlp), "__call__", lambda *a: x)
        elif change == "pack_global": monkeypatch.setattr(fusion, "_nax_sorted_gather", lambda *a, **kw: None)
        elif change == "bases": type(block.switch_mlp).__bases__ = (type("ChangedMRO", type(block.switch_mlp).__bases__, {}),)
        elif change == "pack_call":
            pack = type(fusion._moe_gate_up_pack(block.switch_mlp))
            project = pack.project
            monkeypatch.setattr(pack, "project", lambda self, *a, **kw: tuple(y + 16 for y in project(self, *a, **kw)))
        elif change == "scale_shadow": monkeypatch.setattr(type(block), "_shared_expert_scale", lambda self, a: mx.ones((1, 1, 1)), raising = False)
        elif change == "router_global": monkeypatch.setitem(nn.QuantizedLinear.__call__.__globals__, "mx", SimpleNamespace(**vars(mx)))
        elif change in ("scale_global", "scale_namespace"):
            method = type(block)._shared_expert_scale
            monkeypatch.setitem(method.__globals__, "_row_invariant_quantized_projection", lambda linear, a: linear(a) + 1)
        else: block.shared_expert.down_proj = block.shared_expert.gate_proj
        assert plan(block, x, lambda: None) is None
        assert change == "training" or (routed.verify if rows > 1 else routed.plain)(block, x, lambda: x) is x
        if change in ("scale_global", "scale_namespace", "switch_call", "pack_call", "pack_global"): _equal(block(x), type(block)._unsloth_router_native.__call__(block, x))


@pytest.mark.parametrize("config", [{"num_experts": 192}, {"num_experts": 1152}, {"num_experts_per_tok": 32},
                                    {"norm_topk_prob": False}, {"shared_expert_intermediate_size": 128}, {"hidden_size": 128},
                                    {"shared_expert_intermediate_size": 384}, {"training": True}, {"dtype": mx.float16},
                                    {"router_dtype": mx.float32}, {"router": None, "router_dtype": mx.float32},
                                    *({"mismatch": m} for m in (("switch_mlp", 8, 32), ("switch_mlp", 4, 64), ("shared_expert", 8, 32), ("shared_expert", 4, 64))),
                                    *({"narrow": (m, p)} for m, p in (("switch_mlp", "up_proj"), ("shared_expert", "up_proj"), ("shared_expert", "down_proj")))])
@pytest.mark.parametrize("rows", [1, 3])
def test_plain_moe_qwen4_leaves_other_configs_native(config, rows):
    config = dict(config)
    narrow, training, router_dtype, mismatch = config.pop("narrow", None), config.pop("training", False), config.pop("router_dtype", None), config.pop("mismatch", None)
    block = _plain_qwen4(256, **config)
    if router_dtype and isinstance(block.gate, nn.QuantizedLinear): block.gate.scales, block.gate.biases = block.gate.scales.astype(router_dtype), block.gate.biases.astype(router_dtype)
    elif router_dtype: block.gate.weight = block.gate.weight.astype(router_dtype)
    if mismatch:
        src = vlm.SwitchLinear(512, 256, 512, bias = False) if mismatch[0] == "switch_mlp" else nn.Linear(512, 256, bias = False)
        src.set_dtype(mx.bfloat16); getattr(block, mismatch[0]).up_proj = src.to_quantized(bits = mismatch[1], group_size = mismatch[2]); block.eval(); block.freeze()
    if narrow:
        projection = getattr(getattr(block, narrow[0]), narrow[1])
        for name in ("weight", "scales", "biases"): projection[name] = projection[name][..., :1, :]
    if training: block.shared_expert.gate_proj.train()
    hidden = block.gate.weight.shape[1] * 32 // block.gate.bits if isinstance(block.gate, nn.QuantizedLinear) else block.gate.weight.shape[1]
    mx.eval(block(mx.ones((1, 1, hidden), block.switch_mlp.gate_proj.scales.dtype)))
    with fusion.inference_scopes(block):
        assert fusion._plain_moe_plan(block, block._unsloth_moe_routed, rows) is None


@pytest.mark.parametrize("spec", [dict(width = 256, hidden_size = 512, num_experts = 512, num_experts_per_tok = 10, quantization = (4, 64), shared = (8, 128), shared_gate = (8, 64), router = None),
                                  dict(width = 256, hidden_size = 384, num_experts = 256, num_experts_per_tok = 8, quantization = (2, 32), shared = (6, 64), shared_gate = (3, 64), router = (4, 64)),
                                  dict(width = 256, hidden_size = 2048, num_experts = 128, num_experts_per_tok = 4, quantization = (4, 64), down = (5, 64), shared = (8, 128), shared_gate = (6, 128), router = None)])
@pytest.mark.parametrize("rows", [1, 3, 4, 8])
def test_plain_moe_qwen4_mixed_precision_and_linear_router(spec, rows, monkeypatch):
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpBatchInvariantForward
    from unsloth_zoo.mlx.offload import OffloadSwitchGLU
    block, x = _plain_qwen4(**spec), (mx.random.normal((1, rows, spec["hidden_size"])) * 2).astype(mx.bfloat16); x2 = -x
    if spec["router"] is None and rows in (1, 8):
        # One row: +-2**25 sit in lanes 0 and 16 of MLX's one-row gemv and cancel at its first shuffle, before lane 1's term joins.
        k2, small = (64, 4) if rows == 1 else (1024 if spec["hidden_size"] >= 16 * spec["num_experts"] else 128, 64); w = mx.array(block.gate.weight)
        w[:, 0] = 1; w[:, k2] = 1; w[:, small] = (mx.arange(spec["num_experts"]) / spec["num_experts"]).astype(mx.bfloat16)
        block.gate.weight = w; x2 = mx.zeros_like(x); x2[:, :, 0] = float(1 << 25); x2[:, :, small] = 1.0; x2[:, :, k2] = -float(1 << 25)
    elif spec["hidden_size"] == 384 and rows == 1:
        g = block.shared_expert_gate; g.weight = mx.zeros_like(g.weight); g.scales = mx.ones_like(g.scales); g.biases = mx.ones_like(g.biases)
        x2 = mx.zeros_like(x); x2[:, :, 0] = float(1 << 25); x2[:, :, 8] = 1.0; x2[:, :, 256] = -float(1 << 25)
    ref = lambda t: block(t) if rows == 1 else Qwen4ExpBatchInvariantForward()._feed_forward(block, t); expected, expected2 = ref(x), ref(x2); mx.eval(x, x2, expected, expected2)
    with fusion.inference_scopes(block):
        experts = block._unsloth_moe_routed; call = lambda t, r: block(t) if rows == 1 else experts.verify(block, t, lambda: r)
        out = call(x, expected); plan = experts.plain_plan if rows == 1 else experts.verify_plans[rows]
        assert plan is not None and plan.verdict is True; _equal(out, expected)
        # One bf16 row in MLX's one-row gemv layout routes through the plan's router kernel.
        assert (plan.router_gemv is not None) == (rows == 1 and spec["router"] is None and spec["hidden_size"] < 16 * spec["num_experts"])
        calls = _counting_gather_qmm(monkeypatch); _equal(call(x2, expected2), expected2)
        assert calls == [] and (rows == 1 or not bool(mx.array_equal(out[:, 0], out[:, -1]).item()))
        if spec["router"] is None and rows == 3 and spec["num_experts"] == 512:
            for mut in (lambda c: setattr(c.gate, "weight", mx.zeros_like(c.gate.weight)), lambda c: setattr(c.gate, "bias", mx.ones((spec["num_experts"],), mx.bfloat16)), lambda c: c.gate.train()):
                clone = _plain_qwen4(**spec)
                with fusion.inference_scopes(clone):
                    _equal(clone._unsloth_moe_routed.verify(clone, x, lambda: expected), expected)
                    cplan = clone._unsloth_moe_routed.verify_plans[rows]; assert cplan is not None and cplan.verdict is True
                    mut(clone); assert cplan(clone, x, lambda: None) is None
            off = _plain_qwen4(**spec); off.switch_mlp = OffloadSwitchGLU(off.switch_mlp, 2, spec["num_experts"])
            with fusion.inference_scopes(off): assert "_unsloth_moe_routed" not in vars(off)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("change", ["class", "global", "instance"])
def test_plain_moe_qwen4_rechecks_shared_bindings_between_steps(change, rows, nested, monkeypatch):
    from mlx_vlm.models.qwen4_exp.language import LanguageModel, Qwen4ExpBatchInvariantForward
    owner = LanguageModel.__new__(LanguageModel)
    nn.Module.__init__(owner)
    owner.blocks = [_plain_qwen4(256) for _ in range(2)]
    owner.eval()
    root = nn.Module() if nested else owner   # nested: the language model below the root, as in a VLM, beside a block of its own
    if nested: root.language_model, root.other = owner, _plain_qwen4(256)
    x, ids = mx.ones((1, rows, 512), mx.bfloat16), mx.ones((1, rows), mx.int32)
    if rows > 1:
        monkeypatch.setenv("UNSLOTH_MLX_VERIFY_MOE", "1")
        owner._unsloth_speculative_call = True
    entered = fusion._exact_verify_class(type("Steps", (Qwen4ExpBatchInvariantForward,), {"__call__": lambda self, lm, inputs: tuple(self._feed_forward(block, x) for block in lm.blocks)}), "qwen4_exp")()
    with fusion.inference_scopes(root):
        mx.eval(entered(owner, ids))
        plans = [block._unsloth_moe_routed.plain_plan if rows == 1 else block._unsloth_moe_routed.verify_plans[rows] for block in owner.blocks]
        shared = plans[0].shared
        assert not nested or vars(root.other)["_unsloth_moe_routed"].shared is None
        assert all(plan.verdict is True for plan in plans) and shared is plans[1].shared is owner._unsloth_plain_moe_shared and all(a[0] is b[0] for a, b in zip(plans[0].shared_bindings, plans[1].shared_bindings))
        checks, check = [], fusion._PlainMoEShared.check
        guards = [entered._unsloth_moe_verify_context[1].shared, shared] if rows > 1 else [shared]
        monkeypatch.setattr(fusion._PlainMoEShared, "check", lambda self: (checks.append(self), check(self))[1])
        mx.eval(entered(owner, ids))
        assert checks == guards
        if change == "class":
            call = type(owner.blocks[1].switch_mlp).__call__
            monkeypatch.setattr(type(owner.blocks[1].switch_mlp), "__call__", lambda self, *a, **kw: call(self, *a, **kw) + 16)
        elif change == "global": monkeypatch.setattr(nn, "silu", lambda a: a + 1)
        else: owner.blocks[1].switch_mlp.down_proj.weight = mx.zeros_like(owner.blocks[1].switch_mlp.down_proj.weight)
        monkeypatch.setattr(fusion._PlainMoE, "run", lambda self, rows, run = fusion._PlainMoE.run: (checks.append(self), run(self, rows))[1])
        _equal(mx.stack(entered(owner, ids)), mx.stack([Qwen4ExpBatchInvariantForward()._feed_forward(block, x) for block in owner.blocks]))
        assert checks == guards + guards + ([plans[0]] if change == "instance" else [])
        assert getattr(fusion._VERIFY_STATE, "plain_moe", None) is None
    assert "_unsloth_plain_moe_shared" not in vars(owner)


@pytest.mark.parametrize("shared_gate", [False, True, "shared", "router", "scale", "scale_helper", "scale_namespace", "switch_call", "router_call", "switch_bases", "pack_call"])
def test_plain_moe_qwen4_keeps_custom_shared_projections_native(shared_gate, monkeypatch):
    block, x = _plain_qwen4(256), mx.ones((1, 1, 512), mx.bfloat16)
    projection = block.switch_mlp if shared_gate in ("switch_call", "switch_bases", "pack_call") else block if shared_gate in ("scale", "scale_helper", "scale_namespace", "router_call") else block.gate if shared_gate == "router" else block.shared_expert if shared_gate == "shared" else block.shared_expert_gate if shared_gate else block.shared_expert.gate_proj
    name = "_shared_expert_scale" if shared_gate in ("scale", "scale_helper", "scale_namespace") else "__call__"
    native = getattr(type(projection), name)
    if shared_gate == "scale":
        shifted = lambda self, a: native(self, a) + self.shift
        monkeypatch.setattr(type(projection), name, FunctionType(shifted.__code__, native.__globals__, closure = shifted.__closure__))
    elif shared_gate == "scale_helper":
        monkeypatch.setitem(native.__globals__, "_row_invariant_quantized_projection", lambda linear, a: linear(a) + block.shift)
    elif shared_gate == "scale_namespace":
        monkeypatch.setattr(type(block), name, FunctionType(native.__code__, {**native.__globals__, "_row_invariant_quantized_projection": lambda linear, a: linear(a) + block.shift}))
    elif shared_gate == "pack_call":
        project = fusion._PackedMoEGateUp.project
        monkeypatch.setattr(fusion._PackedMoEGateUp, "project", lambda self, *a, **kw: tuple(y + block.switch_mlp.shift for y in project(self, *a, **kw)))
    elif shared_gate not in ("switch_call", "router_call", "switch_bases"):
        projection.__class__ = type("ShiftedProjection", (type(projection),), {name: lambda self, a: native(self, a) + self.shift})
    projection.shift = 0
    with fusion.inference_scopes(block), contextlib.ExitStack() as restore:
        if shared_gate == "switch_bases": restore.callback(setattr, type(projection), "__bases__", type(projection).__bases__)
        if shared_gate == "switch_bases": type(projection).__bases__ = (type("ChangedMRO", type(projection).__bases__, {}),)
        if shared_gate in ("switch_call", "router_call"):
            native = type(projection).__call__
            monkeypatch.setattr(type(projection), name, lambda self, *a, **kw: native(self, *a, **kw) + self.shift)
        mx.eval(block(x))
        assert getattr(getattr(block, "_unsloth_moe_routed", None), "plain_plan", None) is None
        projection.shift = 1
        expected = type(block)._unsloth_router_native.__call__(block, x)
        _equal(block(x), expected + projection.shift if shared_gate == "router_call" else expected)


@pytest.mark.parametrize("target,name", [("shared_expert.__class__", "__call__"), ("_unsloth_router_native", "_shared_expert_scale"), ("QuantizedLinear", "__call__"), ("_unsloth_router_native", "__call__"),
    ("pack.original_class", "__call__"), ("switch_mlp.activation.__class__", "__call__"), ("pack.original_class", "_combine"), ("__class__", "__call__"), ("switch_mlp.__class__", "__call__"), ("pack.__class__", "project")])
def test_plain_moe_qwen4_refuses_cached_contract_drift(target, name, monkeypatch):
    block = _plain_qwen4(256)
    with fusion.inference_scopes(block):
        experts = block._unsloth_moe_routed
        assert (initial := fusion._plain_moe_plan(block, experts)) is not None
        resolve, contract = fusion._resolved_bindings, {**fusion._PLAIN_MOE_CONTRACT, **fusion._DENSE_QMM_CONTRACT}
        monkeypatch.setattr(fusion, "_resolved_bindings", lambda query, snapshot = resolve(contract): snapshot if query == contract else resolve(query))
        if target.startswith("pack."):
            holder = fusion._resolve_dotted(fusion._moe_gate_up_pack(block.switch_mlp), target.removeprefix("pack."))
        else:
            holder = fusion._resolve_dotted(nn if target == "QuantizedLinear" else block, target)
        original, raw, shift = getattr(holder, name), inspect.getattr_static(holder, name), [0]
        def changed(*args, **kwargs):
            output = original(*args, **kwargs)
            return tuple(value + shift[0] for value in output) if isinstance(output, tuple) else output + shift[0]
        replacement = FunctionType(changed.__code__, original.__globals__, closure = changed.__closure__)
        monkeypatch.setattr(holder, name, staticmethod(replacement) if isinstance(raw, staticmethod) else replacement)
        assert fusion._plain_moe_plan(block, experts) is None
        assert not fusion._PlainMoE(block, experts, initial.shared_bindings).shared.check()


def test_plain_moe_shared_plan_identity():
    shared, a, b = fusion._PlainMoEShared(), {}, {}
    prefix, last = (a, "x", a), (b, "y", b)
    first = shared.add((prefix, last), ())
    assert shared.version == 1 and shared.add((prefix, last), ()) is first and shared.version == 1
    assert all(shared.add(row, ()) is row for row in ((prefix,), (prefix, (a, "y", b)), (prefix, (b, "x", b)), (prefix, (b, "y", a))))


def test_plain_moe_qwen4_layers_in_one_scope_share_the_binding_walk():
    model, x = nn.Module(), mx.ones((1, 1, 512), mx.bfloat16)
    model.layers = [_plain_qwen4(256), _plain_qwen4(256)]
    with fusion.inference_scopes(model):
        experts = [layer._unsloth_moe_routed for layer in model.layers]
        traces = [(mx.eval(e.plain(layer, x, lambda: layer(x))), dict(e.walks))[1] for e, layer in zip(experts, model.layers)]
        assert all(e.plain_plan for e in experts) and traces[0].keys() == traces[1].keys() and len(traces[1]) == 1
        assert all(traces[1][k] is v for k, v in traces[0].items())


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("failure", ["bits", "build", "compile", "plan"])
def test_plain_moe_qwen4_failed_actual_verdict_stays_native(monkeypatch, failure, rows):
    block, x = _plain_qwen4(256), mx.ones((1, rows, 512), mx.bfloat16)
    reference = mx.concatenate([block(x[:, i:i + 1]) for i in range(rows)], axis = 1)
    run, ready, staged = fusion._PlainMoE.run, [], fusion._staged_ready
    monkeypatch.setattr(fusion, "_staged_ready", lambda: ready.append(True) or staged())
    def wrong(self, value, *args):
        assert failure == "plan" or ready
        if failure in ("build", "plan"): raise ValueError("candidate construction failed")
        if failure == "compile":
            kernel = mx.fast.metal_kernel(name = "unsloth_plain_moe_test_failure", input_names = ["x"], output_names = ["y"], source = "invalid_plain_moe_source;")
            return kernel(inputs = [value], grid = (32, 1, 1), threadgroup = (32, 1, 1), output_shapes = [value.shape], output_dtypes = [value.dtype])[0]
        return run(self, value) + 1
    monkeypatch.setattr(fusion._PlainMoE, "__init__" if failure == "plan" else "run", wrong)
    with fusion.inference_scopes(block):
        ready.clear()
        experts = block._unsloth_moe_routed
        call = lambda: experts.verify(block, x, lambda: reference) if rows > 1 else block(x)
        def check():  # an unplanned verify block returns None: the caller's routed path takes it
            out = call()
            assert out is None if failure == "plan" and rows > 1 else _equal(out, reference) is None
        check()
        plan = experts.verify_plans[rows] if rows > 1 else experts.plain_plan
        assert (plan is None if failure == "plan" else plan.verdict is False)
        check()


def test_plain_moe_keeps_qwen35_on_its_existing_route():
    block = _expert_block(vlm_qwen, (4, "affine", 32), mx.bfloat16, experts = 512)
    with fusion.inference_scopes(block):
        assert not block._unsloth_moe_routed.plain_enabled


def test_plain_moe_qwen4_serves_a_speculative_calls_decode_steps():
    block, x = _plain_qwen4(256), mx.random.normal((3, 1, 512)).astype(mx.bfloat16)
    reference, single = block(x), block(x[:1])
    mx.eval(reference, single)
    with fusion.inference_scopes(block):
        block.__dict__["_unsloth_speculative_call"] = 1
        routed = block._unsloth_moe_routed
        _equal(routed.plain(block, x[:1], lambda: single), single)
        _equal(routed.batch(block, x, lambda: reference), reference)
        assert routed.plain_plan.verdict is True and routed.batch_plans[3].verdict is True


@pytest.mark.parametrize("low", [0, 4])
@pytest.mark.parametrize("targets", ["shared", "router"])
def test_verify_moe_qwen4_takes_fast_verify_blocks_unless_lanes_hold_them(low, targets, monkeypatch):
    block = _plain_qwen4(256)
    inputs = {rows: mx.ones((1, rows, 512), mx.bfloat16) for rows in (3, 5)}
    references = {rows: mx.concatenate([block(x[:, i:i + 1]) for i in range(rows)], axis = 1) for rows, x in inputs.items()}
    mx.eval(references)
    monkeypatch.setattr(fusion, "_LANE_LOW_ROWS", low)
    with fusion.inference_scopes(block):
        for p in ((block.gate,) if targets == "router" else (block.shared_expert.gate_proj, block.shared_expert.up_proj, block.shared_expert.down_proj)):
            p._unsloth_lane_verify_scopes = 1
            p.__class__ = fusion._lane_module_class(type(p))
        experts = block._unsloth_moe_routed
        assert (fusion._plain_moe_plan(block, experts, 3) is not None) == bool(low)
        # Without tensor units verify itself leaves Fast Verify widths up to 8 to the plan.
        wide = bool(low) and fusion._simd_matrix_gpu()
        for rows in (3, 5):   # otherwise a plan admitted within the threshold is not reused past it
            out = experts.verify(block, inputs[rows], lambda: references[rows])
            assert out is None if not (low and (rows == 3 or wide)) else _equal(out, references[rows]) is None
        assert [experts.verify_plans[rows] is not None for rows in (3, 5)] == [bool(low), wide]


@pytest.mark.parametrize("width", [64, 128])
def test_plain_moe_qwen4_keeps_native_quad_shared_projection(width):
    block, x = _plain_qwen4(width), mx.ones((1, 1, 512), mx.bfloat16)
    expected = block(x)
    with fusion.inference_scopes(block):
        _equal(block(x), expected)
        assert block._unsloth_moe_routed.plain_plan is None


def _samples(model, dtype, width, shapes):
    built = []
    for batch, length in shapes:
        x, indices = mx.random.normal((batch, length, width)).astype(dtype), mx.random.randint(0, 8, (batch, length, 8))
        built.append((x, indices, model(x, indices)))
    mx.eval(built)
    return built


def _counting_gather_qmm(monkeypatch):
    native_gather_qmm, calls = mx.gather_qmm, []
    monkeypatch.setattr(mx, "gather_qmm", lambda *a, **k: calls.append(None) or native_gather_qmm(*a, **k))
    return calls


def _sample(width = 2048):
    # past the upstream decode window, so eligibility is what decides the path taken, not length
    length = getattr(vlm, "DECODE_BLOCK_SIZE", 0) + 2
    rows = mx.array([[7, 2, 0, 5], [6, 4, 1, 3]])
    return (mx.random.normal((1, length, width)).astype(mx.bfloat16),
            mx.tile(rows, ((length + 1) // 2, 1))[None, :length])


@pytest.mark.parametrize("native", [lm, vlm])
@pytest.mark.parametrize("dtype, dims", [(mx.bfloat16, (2048, 512)), (mx.float16, (4096, 1408))])
@pytest.mark.parametrize("quantization", QUANTIZATIONS)
def test_fusion_preserves_outputs_parameters_and_native_class(native, dtype, dims, quantization, monkeypatch):
    model = _model(native, dtype, dims, quantization)
    original_call = native.SwitchGLU.__call__
    decode_block = getattr(native, "DECODE_BLOCK_SIZE", 0)
    names = {name for name, _ in tree_flatten(model.parameters())}
    samples = _samples(model, dtype, dims[0], [(1, 1), (2, 1), (1, 8), (1, 64), (1, 256)])
    calls, clears = _counting_gather_qmm(monkeypatch), []
    monkeypatch.setattr(mx, "clear_cache", lambda: clears.append(None))
    with fused_moe_gate_up(model):
        assert type(model) is not native.SwitchGLU
        assert native.SwitchGLU.__call__ is original_call
        assert {name for name, _ in tree_flatten(model.parameters())} == names
        for x, indices, expected in samples:
            calls.clear()
            original_call(model, x, indices)
            native_calls = len(calls)
            calls.clear()
            _equal(model(x, indices), expected)
            # Packing folds gate and up into one projection, except short sequences belonging to an upstream decode path this body does not reimplement.
            assert len(calls) == (native_calls if 1 < x.shape[1] <= decode_block else 2)
        monkeypatch.setattr(native, "_gather_sort", None)  # a rebound switch layer function falls back per call
        calls.clear()
        _equal(model(*samples[0][:2]), samples[0][2])
        assert len(calls) == 3
    assert type(model) is native.SwitchGLU
    assert {name for name, _ in tree_flatten(model.parameters())} == names
    assert clears == []  # the scope never clears the allocator other models share


def test_inverse_route_permutation_matches_the_argsort_it_replaces():
    for size, seed in ((64, 0), (2048 * 8, 1), (1000, 2)):
        order = mx.argsort(mx.random.randint(0, 256, (size,), key = mx.random.key(seed)))
        inverse = fusion._inverse_permutation(order)
        assert inverse.dtype == order.dtype and mx.array_equal(inverse, mx.argsort(order)).item()


def test_each_contract_resolution_gets_its_own_bindings():
    # one list shared between resolutions would vouch for helpers a cached fused class never captured
    first, second = fusion._moe_switch_specs(), fusion._moe_switch_specs()
    assert first[lm.SwitchGLU][-1] is not second[lm.SwitchGLU][-1]
    fused = [fusion._fused_moe_gate_up_class(lm.SwitchGLU, kind, None, 0, []) for kind in
             (lm.QuantizedSwitchLinear, type("Other", (lm.QuantizedSwitchLinear,), {}))]
    assert fused[0] is not fused[1]  # one class cached across projection types would guard the wrong one


@pytest.mark.parametrize("native", [lm, vlm])
def test_nested_scopes_restore_all_modules_after_exception(native):
    first, second = _model(native), _model(native)
    root = nn.Sequential(first, second)
    root.eval()
    before = [set(module.__dict__) for module in (first, second)]
    x, indices = _sample()
    expected = [module(x, indices) for module in (first, second)]
    mx.eval(expected)
    with pytest.raises(RuntimeError, match = "injected"):
        with fused_moe_gate_up(root):
            outer_classes = [type(module) for module in (first, second)]
            assert all(cls is not native.SwitchGLU for cls in outer_classes)
            with fused_moe_gate_up(root):
                assert [type(module) for module in (first, second)] == outer_classes
            assert [type(module) for module in (first, second)] == outer_classes
            for module, answer in zip((first, second), expected):
                _equal(module(x, indices), answer)
            raise RuntimeError("injected")
    for module, keys, answer in zip((first, second), before, expected):
        assert type(module) is native.SwitchGLU
        assert set(module.__dict__) == keys
        _equal(module(x, indices), answer)


@pytest.mark.parametrize("native", [lm, vlm])
def test_packing_that_fails_partway_leaves_every_module_native(native, monkeypatch):
    """A refused scope must put back the modules it had already patched."""
    first, second = _model(native), _model(native)
    root = nn.Sequential(first, second)
    root.eval()
    before = [set(module.__dict__) for module in (first, second)]
    x, indices = _sample()
    expected = [module(x, indices) for module in (first, second)]
    mx.eval(expected)

    native_init, built = fusion._PackedMoEGateUp.__init__, []

    def refuse_the_second(self, module):
        built.append(module)
        if len(built) > 1:
            raise RuntimeError("injected: no headroom")
        native_init(self, module)

    monkeypatch.setattr(fusion._PackedMoEGateUp, "__init__", refuse_the_second)
    with pytest.raises(RuntimeError, match = "injected"):
        with fused_moe_gate_up(root):
            pass  # pragma: no cover
    assert len(built) == 2
    for module, keys, answer in zip((first, second), before, expected):
        assert type(module) is native.SwitchGLU
        assert set(module.__dict__) == keys
        _equal(module(x, indices), answer)


def _cache_limit():
    current = mx.set_cache_limit(0)
    mx.set_cache_limit(current)
    return current


@pytest.mark.parametrize("native", [lm, vlm])
def test_packing_retains_nothing_it_replaces(native, monkeypatch):
    """Packing must retain nothing it replaces: replaced arrays cached rather than returned would be a second copy of the packed half of the model."""
    modules = [_model(native) for _ in range(4)]
    root = nn.Sequential(*modules)
    root.eval()
    one_layer = max(
        sum(module.gate_proj[name].nbytes + module.up_proj[name].nbytes
            for name in fusion._MOE_PROJECTION_FIELDS if module.gate_proj.get(name) is not None)
        for module in modules
    )

    footprints = []
    attach = fusion._PackedMoEGateUp.attach

    def record(self):
        attach(self)
        footprints.append(mx.get_active_memory() + mx.get_cache_memory())

    monkeypatch.setattr(fusion._PackedMoEGateUp, "attach", record)
    gc.collect()
    mx.clear_cache()
    # room for every layer, so no inherited limit explains a flat footprint
    previous_limit = mx.set_cache_limit(8 * one_layer)
    try:
        before = mx.get_active_memory() + mx.get_cache_memory()
        with fused_moe_gate_up(root):
            end = mx.get_active_memory() + mx.get_cache_memory()
            fused = [type(module) for module in modules]
    finally:
        mx.set_cache_limit(previous_limit)

    assert all(cls is not native.SwitchGLU for cls in fused)
    assert len(footprints) == len(modules)
    assert [footprint - before for footprint in footprints] == [0] * len(modules)
    assert end == before


@pytest.mark.parametrize("native", [lm, vlm])
def test_packing_restores_the_cache_limit_it_borrowed(native):
    """Process-global: left at zero it would stop MLX reusing any buffer at all."""
    root = nn.Sequential(_model(native))
    root.eval()
    borrowed = 8 << 20
    previous_limit = mx.set_cache_limit(borrowed)
    try:
        with fused_moe_gate_up(root):
            assert _cache_limit() == borrowed
        assert _cache_limit() == borrowed
    finally:
        mx.set_cache_limit(previous_limit)


@pytest.mark.parametrize("native", [lm, vlm])
@pytest.mark.parametrize("first_exit", [0, 1])
def test_overlapping_scopes_keep_shared_modules_patched(native, first_exit):
    modules = [_model(native), _model(native)]
    root = nn.Sequential(*modules)
    root.eval()
    x, indices = _sample()
    expected = [module(x, indices) for module in modules]
    mx.eval(expected)
    scopes = [fused_moe_gate_up(root), fused_moe_gate_up(modules[1])]
    entered = []
    try:
        for scope in scopes:
            scope.__enter__()
            entered.append(scope)
        bound_call = modules[1].__call__
        entered.remove(scopes[first_exit])
        scopes[first_exit].__exit__(None, None, None)
        for index, module in enumerate(modules):
            still_active = first_exit == 1 or index == 1
            assert (type(module) is not native.SwitchGLU) == still_active
            assert (fusion._moe_gate_up_pack(module) is not None) == still_active
            _equal(module(x, indices), expected[index])
        _equal(bound_call(x, indices), expected[1])
    finally:
        for scope in reversed(entered):
            scope.__exit__(None, None, None)
    for module, answer in zip(modules, expected):
        assert type(module) is native.SwitchGLU
        assert fusion._moe_gate_up_pack(module) is None
        _equal(module(x, indices), answer)


@pytest.mark.parametrize("native", [lm, vlm])
def test_inplace_edits_between_scopes_are_used(native):
    model = _model(native)
    x, indices = _sample()
    with fused_moe_gate_up(model):
        mx.eval(before := model(x, indices))
    for projection in (model.gate_proj, model.up_proj):
        weight = projection.weight
        weight[-1, -64:, :] = 0
        projection.scales[-2, :, :] *= 1.5
        projection.bias[-1, :] += 0.25
        assert projection.weight is weight
        mx.eval(expected := model(x, indices))
        assert not np.array_equal(np.array(before.view(mx.uint8)), np.array(expected.view(mx.uint8)))
        with fused_moe_gate_up(model):
            _equal(model(x, indices), expected)
        _equal(model(x, indices), expected)
        before = expected


@pytest.mark.parametrize("native", [lm, vlm])
def test_training_replacement_and_adapters_use_native_path(native, monkeypatch):
    model = _model(native)
    x, indices = _sample()
    original_call = native.SwitchGLU.__call__
    calls = _counting_gather_qmm(monkeypatch)

    class AdaptedProjection(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def __call__(self, inputs, indices, sorted_indices = False):
            return self.base(inputs, indices, sorted_indices = sorted_indices) + 0.5

    def assert_native_path():
        calls.clear()
        actual = model(x, indices)
        observed = len(calls)
        calls.clear()
        expected = original_call(model, x, indices)
        assert observed == len(calls)  # packing would fold two projections into one call
        _equal(actual, expected)

    with fused_moe_gate_up(model):
        model.train()
        assert_native_path()
        model.eval()
        model.gate_proj.scales = model.gate_proj.scales * 1.25
        assert_native_path()
    with fused_moe_gate_up(model):
        model.up_proj = AdaptedProjection(model.up_proj)
        assert_native_path()


@pytest.mark.parametrize("reason", ["rows", "mixed", "partial", "stale", "helper", "custom", "training", "trainable", "distributed"])
def test_ineligible_models_stay_native(reason, monkeypatch):
    # 516 rows pack to 1032, which MLX sends to the aligned kernel the 516-row pair cannot use.
    model = _model(vlm, dims = (2048, 516) if reason == "rows" else (2048, 512),
                   quantization = (4, "affine", 64) if reason == "partial" else (8, "affine", 64))
    if reason == "mixed":
        model.up_proj = _model(vlm, quantization = (4, "affine", 64)).up_proj
    elif reason == "partial":
        model.gate_proj.biases = None  # one projection carrying a field the other lacks cannot pack
    elif reason == "stale":
        monkeypatch.setitem(fusion._MOE_SWITCH_GLU_CALLS, "mlx_vlm.models.switch_layers", ("stale",))
    elif reason == "helper":  # a sort helper whose body is not the one the fused call was written against
        monkeypatch.setattr(vlm, "_gather_sort", vlm._scatter_unsort)
    elif reason == "custom":
        class CustomSwitch(vlm.SwitchGLU):
            pass
        model.__class__ = CustomSwitch
    elif reason == "training":
        model.train()
    elif reason == "trainable":
        model.up_proj.unfreeze()
    elif reason == "distributed":
        model._unsloth_mlx_distributed_parallel_mode = "tensor"
    original_class = type(model)
    with fused_moe_gate_up(model):
        assert type(model) is original_class


def test_generation_mode_applies_fusion_and_restores_training():
    model = _model(lm)
    (x, indices, expected), = _samples(model, mx.bfloat16, 2048, [(1, 2)])
    model.train()
    with generation_mode(model):
        assert type(model) is not lm.SwitchGLU
        assert not model.training
        _equal(model(x, indices), expected)
    assert type(model) is lm.SwitchGLU and model.training


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("family", ["gemma", "gpt_oss"])
@pytest.mark.parametrize("bias", [False, True])
def test_family_activation_is_preserved(dtype, family, bias):
    activation, dims = (GeGLU(), (2816, 704)) if family == "gemma" else (SwiGLU(), (2880, 2880))
    model = _model(vlm, dtype, dims, activation = activation, bias = bias)
    samples = _samples(model, dtype, dims[0], [(1, 1), (2, 1), (1, 32)])
    with fused_moe_gate_up(model):
        assert type(model) is not vlm.SwitchGLU
        for x, indices, expected in samples:
            _equal(model(x, indices), expected)


def test_accepted_switch_glu_bodies_cover_the_installed_packages():
    # the fused body reimplements these; an unlisted body must be caught here, not by wrong numbers
    for path, accepted in fusion._MOE_SWITCH_GLU_CALLS.items():
        native = {"mlx_lm.models.switch_layers": lm, "mlx_vlm.models.switch_layers": vlm}[path]
        assert fusion._ast_fingerprint(native.SwitchGLU.__call__) in accepted


@pytest.mark.skipif("global_scale" not in inspect.signature(lm.SwitchLinear.to_quantized).parameters,
                    reason = "Requires an mlx-lm with nvfp4 global scales")
def test_global_scale_projections_keep_the_native_path():
    # gate and up each carry their own per-expert scale, which one packed matmul cannot apply
    mx.random.seed(19)
    model = lm.SwitchGLU(2048, 512, 8, bias = False)
    model.set_dtype(mx.bfloat16)
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(model, name, getattr(model, name).to_quantized(16, 4, mode = "nvfp4", global_scale = True))
    model.eval()
    model.freeze()
    samples = _samples(model, mx.bfloat16, 2048, [(1, 1), (1, 32)])
    with fused_moe_gate_up(model):
        assert type(model) is lm.SwitchGLU
        for x, indices, expected in samples:
            _equal(model(x, indices), expected)


def test_a_ranks_share_of_the_experts_keeps_the_native_path():
    # the fused body does not reimplement how mlx-vlm 0.8.0 sorts a partitioned layer's routes
    mx.random.seed(23)
    model = vlm.SwitchGLU(512, 256, 8, bias = False)
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(model, name, getattr(model, name).to_quantized(64, 4))
    model.num_experts = 16
    model.eval()
    model.freeze()
    with fused_moe_gate_up(model):
        assert type(model) is vlm.SwitchGLU
    model.num_experts = 8
    with fused_moe_gate_up(model):
        assert type(model) is not vlm.SwitchGLU


def test_routing_bodies_cover_the_installed_packages():
    # an unlisted routing body keeps its native call without a word, so it has to fail here
    from mlx_vlm.models.gemma4_text import language as vlm_gemma_text
    from mlx_vlm.models.qwen3_next import language as vlm_next
    for router in (vlm_qwen.Qwen3_5MoeSparseMoeBlock, vlm_next.Qwen3NextSparseMoeBlock,
                   lm_qwen.Qwen3NextSparseMoeBlock, vlm_gemma.Router, vlm_gemma_text.Router, lm_gemma.Router):
        assert fusion._moe_router_class(router) is not None, router.__module__
    assert vlm_inkling is None or fusion._moe_router_class(vlm_inkling.SparseMoE) is not None


@pytest.mark.skipif("weights" not in vlm.SwitchGLU.__call__.__code__.co_varnames,
                    reason = "Requires an mlx-vlm that combines routing weights")
@pytest.mark.parametrize("with_shared", [False, True])
def test_combined_arguments_fall_back_to_the_native_path(with_shared, monkeypatch):
    model = _model(vlm)
    # longer than the upstream decode path covers, so only the combined arguments can defer
    length = getattr(vlm, "DECODE_BLOCK_SIZE", 0) + 8
    x = mx.random.normal((1, length, 2048)).astype(mx.bfloat16)
    indices = mx.random.randint(0, 8, (1, length, 4))
    original_call = vlm.SwitchGLU.__call__
    kwargs = {"weights": mx.random.normal(indices.shape).astype(mx.bfloat16)}
    if with_shared:  # upstream weights the routed experts before adding the shared one
        kwargs["shared"] = mx.random.normal((1, length, 2048)).astype(mx.bfloat16)
    mx.eval((x, indices, kwargs))
    expected = original_call(model, x, indices, **kwargs)
    calls = _counting_gather_qmm(monkeypatch)
    with fused_moe_gate_up(model):
        assert type(model) is not vlm.SwitchGLU
        calls.clear()
        actual = model(x, indices, **kwargs)
        observed = len(calls)
        calls.clear()
        original_call(model, x, indices, **kwargs)
        assert observed == len(calls)  # packing here would drop the combine the native call performs
    _equal(actual, expected)
    _equal(model(x, indices, **kwargs), expected)


def _inputs(dtype, experts, rows, mode):
    scale = mx.random.uniform(0.5, 1.5, (experts,)).astype(dtype) if mode == GEMMA else fusion._MOE_ROUTER_NO_SCALE
    logits = (mx.random.randint(0, 4, (rows, experts)) if rows == 8 else mx.random.normal((rows, experts)) * 3).astype(dtype)
    if rows == 4096:  # 8 integer rows tie at the top-k boundary; the large arm carries a poisoned expert and a poisoned row
        logits[0, 5], logits[1] = float("nan"), float("nan")
    return logits, scale


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("experts, top_k", [(32, 1), (64, 5), (128, 8), (160, 3), (256, 8), (288, 8), (512, 10), (1024, 8), (1024, 16)])
@pytest.mark.parametrize("mode, normalize", [(QWEN, True), (QWEN, False), (GEMMA, False)])
def test_kernel_reproduces_native_routing(dtype, experts, top_k, mode, normalize):
    for rows in (0, 1, 8, 4096):
        mx.random.seed(rows + experts + top_k)
        logits, scale = _inputs(dtype, experts, rows, mode)
        if rows == 8 and mode == QWEN:
            logits[2, 0] = 2048   # all remaining slots tie at zero probability
        fused = fusion._fused_moe_router(logits, scale, top_k, mode, normalize)
        if rows == 0 or (mode == GEMMA and top_k > 8):
            assert fused is None
            continue
        assert fused is not None
        assert fusion._fused_moe_router(logits[0], scale, top_k, mode, normalize) is None  # rank-1 takes the native chain
        for a, b in zip(fusion._native_moe_router(logits, scale, top_k, mode, normalize), fused):
            _identical(a, b, nan_payload_may_differ = True)


def _prepared(module):
    module.set_dtype(mx.bfloat16)
    nn.quantize(module, bits = 8, group_size = 32)
    module.eval()
    mx.eval(module.parameters())
    return module


def _block(native, experts = 256, top_k = 8, norm_topk_prob = True, cls = None):
    mx.random.seed(7)
    args = SimpleNamespace(hidden_size = 64, moe_intermediate_size = 32, num_experts = experts,
                           num_experts_per_tok = top_k, shared_expert_intermediate_size = 32,
                           norm_topk_prob = norm_topk_prob)
    cls = cls or (vlm_qwen.Qwen3_5MoeSparseMoeBlock if native is vlm_qwen else lm_qwen.Qwen3NextSparseMoeBlock)
    return _prepared(cls(args))


def _router(native, experts = 128, top_k = 8, scale_dtype = mx.bfloat16):
    mx.random.seed(11)
    config = SimpleNamespace(hidden_size = 64, num_experts = experts, top_k_experts = top_k, rms_norm_eps = 1e-6)
    router = _prepared(native.Router(config))
    router.scale = mx.random.uniform(0.5, 1.5, (64,)).astype(mx.bfloat16)
    router.per_expert_scale = mx.random.uniform(0.5, 1.5, (experts,)).astype(scale_dtype)
    return router


def _routing_samples(module):
    xs = [mx.random.normal(shape).astype(mx.bfloat16) for shape in ((1, 1, 64), (2, 3, 64), (1, 70, 64))]
    return [(x, module(x)) for x in xs]


def _check(module, samples):
    as_tuple = lambda out: out if isinstance(out, tuple) else (out,)
    for x, expected in samples:
        for a, b in zip(as_tuple(module(x)), as_tuple(expected)):
            _identical(a, b)


def _counting_argpartition(monkeypatch):
    partitions, argpartition = [], mx.argpartition
    monkeypatch.setattr(mx, "argpartition", lambda *a, **k: partitions.append(None) or argpartition(*a, **k))
    return partitions


def _skip_unless_gate_up_resolves(native):
    if native.SwitchGLU not in fusion._moe_switch_specs():
        pytest.skip("the gate/up contract does not resolve for this package")


@pytest.mark.parametrize("native", [vlm_qwen, lm_qwen])
@pytest.mark.parametrize("gate_up_first", [False, True])
def test_scope_fuses_routing_composes_with_gate_up_in_either_order_and_restores(native, gate_up_first, monkeypatch):
    _skip_unless_gate_up_resolves(native)
    block = _block(native)
    samples = _routing_samples(block)
    base = type(block)
    partitions = _counting_argpartition(monkeypatch)
    outer, inner = (fusion.fused_moe_gate_up, fusion.fused_moe_router) if gate_up_first else (fusion.fused_moe_router, fusion.fused_moe_gate_up)
    with outer(block):
        with inner(block):
            assert type(block) is not base and isinstance(block, base)
            assert type(block.switch_mlp) is not native.SwitchGLU
            mx.eval(block(samples[0][0]))  # the first fused call verifies the kernel against the native chain
            partitions.clear()
            _check(block, samples)
            assert not partitions
        _check(block, samples)
        assert bool(partitions) is gate_up_first  # the routing stays fused until its own scope exits
    assert type(block) is base and type(block.switch_mlp) is native.SwitchGLU
    _check(block, samples)
    assert partitions


def test_unnormalized_wide_and_subclass_bodies_are_fused(monkeypatch):
    class Scaled(vlm_qwen.Qwen3_5MoeSparseMoeBlock):  # qwen4_exp inherits the body and overrides the shared gate
        def _shared_expert_scale(self, x):
            return 2 * super()._shared_expert_scale(x)

    partitions = _counting_argpartition(monkeypatch)
    # qwen3_next and qwen4_exp route 512 experts to 10
    for block in (_block(lm_qwen, norm_topk_prob = False), _block(vlm_qwen, norm_topk_prob = False),
                  _block(vlm_qwen, cls = Scaled), _block(lm_qwen, experts = 512, top_k = 10),
                  _block(vlm_qwen, experts = 512, top_k = 10, cls = Scaled)):
        samples = _routing_samples(block)
        base = type(block)
        with fusion.fused_moe_router(block):
            assert type(block) is not base and isinstance(block, base)
            mx.eval(block(samples[0][0]))
            partitions.clear()
            _check(block, samples)
            assert not partitions


def _native_combine(y, inv_order, scores):
    return (y[inv_order].reshape(*scores.shape, y.shape[-1]) * scores[..., None]).sum(axis = -2)


@pytest.mark.parametrize("dtype", fusion._MOE_COMBINE_DTYPES)
@pytest.mark.parametrize("top_k, width", [(8, 2048), (3, 96), (10, 2560)])  # past eight routes MLX sums in lanes
def test_combine_kernel_reproduces_the_native_weighted_sum(dtype, top_k, width):
    for tokens in (1, 300):
        mx.random.seed(tokens + top_k)
        y = (mx.random.normal((tokens * top_k, 1, width)) * 3).astype(dtype)
        scores = mx.softmax(mx.random.normal((1, tokens, top_k)) * 2, axis = -1).astype(dtype)
        y[..., 0] = -0.0
        inv_order = mx.random.permutation(tokens * top_k)
        routed = _native_combine(y, inv_order, scores)
        shared = mx.random.normal(routed.shape).astype(dtype)
        scale = mx.random.uniform(shape = (1, tokens, 1)).astype(dtype)
        _identical(fusion._run_moe_combine(y, inv_order, scores, mx.zeros_like(shared), scale), routed)
        _identical(fusion._run_moe_combine(y, inv_order, scores, shared, scale), routed + scale * shared)
    assert not fusion._moe_combine_verified(dtype, 1, width)  # one route is not summed, so its zero keeps its sign
    fusion._moe_combine_verified.cache_clear()


def test_sorted_combine_leaves_broadcast_and_promoted_shared_terms_to_mlx():
    x = mx.ones((1, 70, 64), mx.bfloat16)
    inds = mx.zeros((1, 70, 8), mx.uint32)
    scores = mx.ones(inds.shape, x.dtype)
    scale = x[..., :1]
    class Switch:
        def sorted_experts(self, x, inds):
            return mx.ones((inds.size, 1, 64), x.dtype), mx.arange(inds.size)
    for shared, gate in ((x, scale[:, :1]), (x[:, :1], scale), (x, scale.astype(mx.float32)),
                         (x.astype(mx.float32), scale), (x[..., :1], scale), (x, 1.0)):
        assert fusion._fused_moe_combine(Switch(), x, inds, scores, shared, gate) is None


@pytest.mark.parametrize("native", [vlm_qwen, lm_qwen])
@pytest.mark.parametrize("verified", [True, False])
def test_prefill_combines_sorted_expert_rows_under_the_gate_up_pack(native, verified, monkeypatch):
    _skip_unless_gate_up_resolves(native)
    block = _block(native)
    prefill, decode = (mx.random.normal(shape).astype(mx.bfloat16) for shape in ((2, 70, 64), (9, 1, 64)))
    expected = block(prefill), block(decode)
    combines, run = [], fusion._run_moe_combine
    monkeypatch.setattr(fusion, "_run_moe_combine",
                        lambda *a: combines.append(None) or run(*a) + (0 if verified else 1))
    fusion._moe_combine_verified.cache_clear()
    with fusion.fused_moe_router(block):
        _identical(block(prefill), expected[0])
        assert not combines  # without the pack the experts are not reachable in sorted order
        with fusion.fused_moe_gate_up(block):
            mx.eval(block(prefill))  # the first call verifies the kernel against the native chain
            combines.clear()
            _identical(block(prefill), expected[0])
            assert bool(combines) is verified
            combines.clear()
            _identical(block(decode), expected[1])
            with monkeypatch.context() as capped:  # past 32-bit indexing the native chain runs
                capped.setattr(fusion, "_MOE_COMBINE_MAX_ELEMENTS", 2 * 70 * 8 * 64 - 1)
                _identical(block(prefill), expected[0])
                assert not combines
            switch = vlm if native is vlm_qwen else lm
            sort = switch._gather_sort
            with monkeypatch.context() as rebound:  # a pinned helper replaced after the scope resolved it
                rebound.setattr(switch, "_gather_sort", lambda *a: sort(*a))
                _identical(block(prefill), expected[0])
            block.switch_mlp.gate_proj.scales = block.switch_mlp.gate_proj.scales * 1.25  # the pack is now stale
            stale = block(prefill)
            assert not combines
    _identical(stale, block(prefill))
    fusion._moe_combine_verified.cache_clear()


@contextlib.contextmanager
def _routed(block):
    with fusion.fused_moe_router(block), fusion.fused_moe_routed_experts(block):
        yield


@contextlib.contextmanager
def _routed_speculative(block):
    with _routed(block), fusion.speculative_call(block):
        yield


def _expert_block(native, quantization, dtype, widths = (512, 512), experts = 32, down = None):
    mx.random.seed(23)
    args = SimpleNamespace(hidden_size = widths[0], moe_intermediate_size = widths[1], num_experts = experts, num_experts_per_tok = 8,
                           shared_expert_intermediate_size = 512, norm_topk_prob = True)
    block = (vlm_qwen.Qwen3_5MoeSparseMoeBlock if native is vlm_qwen else lm_qwen.Qwen3NextSparseMoeBlock)(args)
    block.set_dtype(dtype)
    bits, mode, group_size = quantization
    wider = lambda path, module: hasattr(module, "to_quantized") and (
        dict(bits = down[0], group_size = down[1], mode = mode) if down and path.endswith("down_proj") else True)
    nn.quantize(block.switch_mlp, bits = bits, group_size = group_size, mode = mode, class_predicate = wider)
    nn.quantize(block, bits = 8, group_size = 32)
    block.eval()
    mx.eval(block.parameters())
    return block


def _moe_layer(experts = 48, gate_up = (4, "affine", 64), widths = (1536, 1024), down = None, decoder = False, seed = None, block = None):
    if seed is not None:
        mx.random.seed(seed)
    if block is None:
        block = _expert_block(vlm_qwen, gate_up, mx.bfloat16, widths, experts, down = down or ((4, 64) if not decoder and gate_up[0] != 4 else None))
    layer = vlm_qwen.Qwen3_5MoeDecoderLayer.__new__(vlm_qwen.Qwen3_5MoeDecoderLayer) if decoder else nn.Module()
    if decoder:
        nn.Module.__init__(layer)
        layer.input_layernorm, layer.is_linear, layer.linear_attn = nn.RMSNorm(widths[0]), True, nn.Identity()
    layer.mlp, layer.post_attention_layernorm = block, nn.RMSNorm(widths[0])
    layer.post_attention_layernorm.set_dtype(mx.bfloat16)
    return layer.eval().freeze()


def _scoped_verifier(monkeypatch, tag, *, nax = None, bindings = True, qmv_rows = False):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward as native
    monkeypatch.setattr(fusion, "_VERIFY_STATE", SimpleNamespace(lane = True, serving = True))
    if nax is not None:
        monkeypatch.setattr(fusion.nax, "_nax_gpu", lambda: nax)
    if qmv_rows:
        monkeypatch.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", "1")
    verifier = fusion._lane_verify_class(fusion._exact_verify_class(native, "qwen3_5", tag))()
    if bindings:
        verifier._unsloth_lane_bindings = fusion._resolved_bindings(fusion._NAX_QMM_CONTRACT)
    return verifier, native


@_requires_tensor
def test_shared_norm_layout_follows_active_tensor_readers(monkeypatch):
    layer, hidden = _moe_layer(32, (4, "affine", 64)), mx.zeros((1, 7, 1536), mx.bfloat16)
    layout = functools.partial(fusion._lane_post_layout, layer.mlp, hidden)
    assert layout() == (None, False)
    for name, group in (("gate_proj", 128), ("up_proj", 64)):
        p = nn.QuantizedLinear(1536, group, False, group, 8).eval()
        p.set_dtype(hidden.dtype)
        p._unsloth_lane_qmm = True
        setattr(layer.mlp.shared_expert, name, p)
    routes = [fusion._small_m_runtime_key(fusion._LANE_QMM_ROUTE, 7, group, 1536, group, 8, hidden.dtype, False) for group in (128, 64)]
    monkeypatch.setattr(fusion, "_NAX_QMM_VERIFIED", {routes[1]: False})
    residual = functools.partial(fusion._lane_residual_normalized, layer.post_attention_layernorm, hidden, hidden)
    with patch.object(fusion, "_lane_norm_launch", side_effect = AssertionError), residual(*layout()):
        assert layout() == (None, False)
    fusion._NAX_QMM_VERIFIED.update(dict.fromkeys(routes, True))
    monkeypatch.setattr(fusion._VERIFY_STATE, "lane", True, raising = False)
    with residual(*layout()) as (_, y), patch.object(fusion.matmul, "_lane_sums_launch", side_effect = AssertionError):
        assert fusion._verify_lane(layer.mlp.shared_expert.gate_proj, y, fusion._resolved_bindings(fusion._NAX_QMM_CONTRACT)) is not None
    layer.mlp.shared_expert.gate_proj._unsloth_lane_qmm = False
    assert layout() == (64, True)


@pytest.mark.parametrize("tensor, rows, bits, group_size, down", [
    (False, 5, 4, 64, None),
    (False, 7, 4, 64, None),
    pytest.param(False, 8, 3, 64, None, marks = _requires_tensor),
    pytest.param(False, 8, 2, 32, (4, 64), marks = _requires_tensor),
    *(pytest.param(True, rows, bits, gs, down, marks = _requires_tensor) for rows, bits, gs, down in (
        (8, 2, 64, None), (8, 2, 32, (4, 64)), (8, 3, 64, None), (7, 4, 64, None),
        (8, 4, 64, None), (9, 5, 64, None), (8, 6, 64, None), (6, 8, 64, None))),
])
def test_scoped_moe_ffn_matches_eager_and_expires(monkeypatch, tensor, rows, bits, group_size, down):
    toggle = not tensor and rows == 8
    layer = _moe_layer(32 if tensor or toggle else 48, (bits, "affine", group_size), down = down, decoder = True)
    block = layer.mlp
    if rows == 5:
        p = block.shared_expert.gate_proj
        p.__class__ = fusion._lane_module_class(type(p))
        p._unsloth_lane_verify_scopes, p._unsloth_lane_qmm = 1, True
    if toggle:
        monkeypatch.setattr(fusion, "_lane_norm_fits", lambda *args: False)
    verifier, native = _scoped_verifier(monkeypatch, "scoped_moe_ffn_test", nax = tensor or toggle, qmv_rows = True)
    hidden, residual = [mx.random.normal((1, rows, 1536)).astype(mx.bfloat16) for _ in range(2)]
    verifier._gated_delta = lambda *args: residual
    select = lambda x: fusion._scoped_moe_ffn(verifier, layer, x, tensor_norm = tensor)
    with fusion.fused_residual_norm_handoff(layer), _routed_speculative(block), fused_moe_gate_up(block):
        args = (layer, hidden, None, None, None, None)
        _equal(verifier._layer(*args), native._layer(verifier, *args))
        if tensor:
            with monkeypatch.context() as exact_state:
                exact_state.setattr(fusion._VERIFY_STATE, "lane", False)
                assert select(hidden) is None and not fusion._lane_norm_fits(layer, hidden)
                assert fusion._scoped_moe_ffn(verifier, layer, hidden) is None
        plan = select(hidden)
        assert not any(hasattr(plan, name) for name in ("modules", "bindings", "settings", "frozen"))
        assert select(hidden) is plan and plan.graphs and all(type(graph) is not FunctionType for graph in plan.graphs.values())
        assert select(hidden[:, :4]) is None and (tensor or toggle or rows == 5 or select(hidden[:, :5]) is None)
        modified = hidden * 0.5 + 0.25
        expected = plan.finish(modified, residual)
        assert rows != 5 or fusion._SCOPED_MOE_FFN_GRAPHS[plan._graph_key(hidden)] in plan.graphs.values()
        with patch.object(plan, "finish", side_effect = AssertionError), patch.object(plan, "_graph_key", side_effect = AssertionError):
            _equal(plan(modified, residual), expected)
        if tensor:
            monkeypatch.setattr(fusion, "_SCOPED_MOE_FFN_CACHE_LIMIT", 2)
            for _ in range(2):
                with patch.object(fusion, "_lane_norm_launch", wraps = fusion._lane_norm_launch):
                    _equal(plan(modified, residual), expected)
            assert len(plan.graphs) == 2
        if toggle:
            original = next(iter(plan.graphs.values()))
            grouped, verdicts = len(fusion._MOE_GROUPED_CHOICES), len(fusion._VERIFY_VERDICTS)
            with monkeypatch.context() as off:
                off.setenv("UNSLOTH_MLX_NAX", "0")
                off.setattr(fusion._VERIFY_STATE, "verify_checks", {}, raising = False)
                plan.finish(modified, residual)
                assert (len(fusion._MOE_GROUPED_CHOICES), len(fusion._VERIFY_VERDICTS)) == (grouped + 1, verdicts + 1)
                for _ in range(2):
                    plan(modified, residual)
                    assert original is not next(reversed(plan.graphs.values()))
                    plan.graphs.clear()
        if not tensor:
            names = ("_MOE_GROUPED_CHOICES",) if toggle else ("_MOE_ROUTED_VERDICTS", "_VERIFY_VERDICTS")
            for name in names:
                cache = getattr(fusion, name)
                plan.graphs.clear()
                with patch.dict(cache, dict.fromkeys(cache, False)):
                    assert plan._graph_key(hidden) is None
                    plan(modified, residual)
                    [graph] = plan.graphs.values()
                    _equal(graph(modified, residual, plan.arrays), expected)
        layer.post_attention_layernorm.weight[1:3] = 0
        block.switch_mlp.down_proj.scales[3:7] = 0
        _equal(plan(modified, residual), plan.finish(modified, residual))
        with monkeypatch.context() as switches:
            switches.setenv("UNSLOTH_MLX_VERIFY_MOE", "0")
            assert select(hidden) is (None if tensor else plan)
            switches.setenv("UNSLOTH_MLX_VERIFY_MOE", "1")
            switches.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", "0")
            assert select(hidden) is None
            switches.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", "1")
            switches.setattr(nn.QuantizedEmbedding, "as_linear", lambda self, x: x)
            assert select(hidden) is None
        assert select(hidden) is not None
        for module, name in ((layer, "post_attention_layernorm"), (block, "shared_expert")):   # a class part shadows the stored one
            with monkeypatch.context() as shadow:
                shadow.delitem(vars(fusion._moe_gate_up_pack(block.switch_mlp)), "verify_ffn_tensor" if tensor else "verify_ffn")   # admit afresh, not by the cached plan
                shadow.setattr(module, "__class__", type("Shadowing", (type(module),), {name: property(lambda self: nn.Identity())}))
                assert select(hidden) is None
        layer.post_attention_layernorm.weight = layer.post_attention_layernorm.weight * 2
        assert select(hidden) is None
    expired, plan = weakref.ref(plan), None
    assert select(hidden) is None and expired() is None
    with _routed_speculative(block), fused_moe_gate_up(block):
        common, block.shared_expert = block.shared_expert, nn.Identity()
        assert select(hidden) is None and select(hidden[:, :5]) is None
        block.shared_expert = common
        common.gate_proj.__class__ = fusion._lane_module_class(nn.QuantizedLinear)
        assert select(hidden[:, :5]) is not None
        assert not (not tensor and not toggle and rows == 7) or ((x8 := mx.concatenate([hidden, hidden[:, :1]], axis = 1)) is not None and all((vars(fusion._moe_gate_up_pack(block.switch_mlp, active = False)).pop("verify_ffn", None), monkeypatch.setattr(block, "top_k", tk), (select(bx) is not None) is ok)[-1] for bx, tk, ok in ((hidden, 9, True), (x8, 8, True), (hidden[:, :5], 13, False))) and (lambda s16: (with_s := contextlib.ExitStack(), with_s.enter_context(_routed_speculative(s16.mlp)), with_s.enter_context(fused_moe_gate_up(s16.mlp)), ok16 := (fusion._scoped_moe_ffn(verifier, s16, hidden) is not None and fusion._scoped_moe_ffn(verifier, s16, x8) is None and s16.mlp._unsloth_moe_routed._probe(mx.bfloat16, 8) is True), with_s.close(), ok16)[-1])(_moe_layer(16, (bits, "affine", group_size), decoder = True)))


@pytest.mark.parametrize("scoped", [False, True])
@pytest.mark.parametrize("tensor, gate_up, rows, linear_gate", [(False, (4, "affine", 64), 7, False), (False, (2, "affine", 32), 8, False), (False, (4, "affine", 64), 5, True), (False, (4, "affine", 64), 8, True), pytest.param(True, (4, "affine", 64), 8, False, marks = _requires_tensor), pytest.param(True, (4, "affine", 64), 12, True, marks = _requires_tensor)])
def test_scoped_moe_ffn_shares_compiled_graph_and_promotes_lane_ready(monkeypatch, tensor, gate_up, rows, linear_gate, scoped):
    layer_a, layer_b = _moe_layer(32 if tensor else 48, gate_up), _moe_layer(32 if tensor else 48, gate_up)
    for p in ((layer_a.mlp, layer_b.mlp) if linear_gate else ()):
        p.gate = nn.Linear(1536, 32 if tensor else 48, bias = False)
        p.gate.set_dtype(mx.bfloat16) or p.gate.eval().freeze()
        rows == 5 and (setattr(p.shared_expert.gate_proj, "__class__", fusion._lane_module_class(nn.QuantizedLinear)), setattr(p.shared_expert.gate_proj, "_unsloth_lane_verify_scopes", 1), setattr(p.shared_expert.gate_proj, "_unsloth_lane_qmm", True))
    vars(layer_a.mlp.shared_expert.gate_proj)["_derived_weight"] = (derived := mx.contiguous(layer_a.mlp.shared_expert.gate_proj.weight[None]),)
    vars(layer_a.mlp.shared_expert_gate)["_unsloth_lane_qmm_ready"] = {(0,): (7, None, *(layer_a.mlp.shared_expert_gate[f] for f in ("weight", "scales", "biases")))}
    layer_b.post_attention_layernorm.weight *= 0.5
    for p in (layer_b.mlp.switch_mlp.down_proj, layer_b.mlp.shared_expert.down_proj, layer_b.mlp.shared_expert_gate):
        p.scales *= 0.5
    scopes = contextlib.ExitStack()
    [scopes.enter_context(scope(layer)) for scope in (fusion.dense_prefill_linear, fusion.singleton_quantized_decode) if scoped for layer in (layer_a, layer_b)]
    monkeypatch.setattr(fusion, "_SCOPED_MOE_FFN_GRAPHS", {})
    verifier, _ = _scoped_verifier(monkeypatch, "scoped_moe_ffn_share_test", nax = tensor)
    hidden, residual = [mx.random.normal((1, rows, 1536)).astype(mx.bfloat16) for _ in range(2)]
    select = lambda layer: fusion._scoped_moe_ffn(verifier, layer, hidden, tensor_norm = tensor)
    with _routed_speculative(layer_a.mlp), _routed_speculative(layer_b.mlp), fused_moe_gate_up(layer_a.mlp), fused_moe_gate_up(layer_b.mlp):
        plan_a = select(layer_a)
        expected_a = plan_a.finish(hidden, residual)
        _equal(plan_a(hidden, residual), expected_a)
        plan_b = select(layer_b)
        with patch.object(plan_b, "finish", side_effect = AssertionError), patch.object(plan_b, "_compile", side_effect = AssertionError):
            out_b = plan_b(hidden, residual)
        _equal(out_b, plan_b.finish(hidden, residual))
        shared_graph, plan_a, plan_b = next(iter(plan_b.graphs.values())), None, None
        assert not mx.array_equal(out_b, expected_a).item() and type(layer_b.mlp.shared_expert_gate).__name__ == ("_Singleton_DensePrefillQuantizedLinear" if scoped else "QuantizedLinear")
    with _routed_speculative(layer_b.mlp), fused_moe_gate_up(layer_b.mlp):
        reopened = select(layer_b)
        with patch.object(reopened, "finish", side_effect = AssertionError), patch.object(reopened, "_compile", side_effect = AssertionError):
            out_reopened = reopened(hidden, residual)
        _equal(out_reopened, reopened.finish(hidden, residual))
        for flag in ("_unsloth_tiled_qmm",):   # each route-choosing prefill flag is in the key
            with patch.dict(vars(layer_b.mlp.shared_expert_gate), {flag: not vars(layer_b.mlp.shared_expert_gate).get(flag)}):
                assert list(reopened.graphs.values()) == [shared_graph] and not reopened.matches(verifier, layer_b)
        for mutate, block_admit in (((lambda c, g: c.setitem(g, "weight", g.weight * 2), False), (lambda c, g: c.setitem(g, "bias", mx.zeros((g.weight.shape[0],), mx.bfloat16)), True), (lambda c, g: c.setattr(g, "__class__", type("Sub", (nn.Linear,), {})), False), (lambda c, g: c.setattr(g, "_no_grad", set()), False), (lambda c, g: c.setattr(g, "_training", True), True)) if linear_gate else ()):
            with monkeypatch.context() as ctx:
                assert len(fusion._SCOPED_MOE_FFN_GRAPHS) == 1 and ("linear", layer_b.mlp.gate.weight.shape, mx.bfloat16) in reopened._graph_key(hidden)[-1] and (mutate(ctx, layer_b.mlp.gate) is None) and not reopened.matches(verifier, layer_b) and (not block_admit or (ctx.delitem(vars(fusion._moe_gate_up_pack(layer_b.mlp.switch_mlp, active = False)), "verify_ffn_tensor" if tensor else "verify_ffn"), select(layer_b) is None)[1])
    layer_b.post_attention_layernorm.eps = 0.3
    with _routed_speculative(layer_b.mlp), fused_moe_gate_up(layer_b.mlp):
        _equal((changed := select(layer_b))(hidden, residual), changed.finish(hidden, residual))
        monkeypatch.setattr(fusion, "_VERIFY_VERDICTS", {})
        assert shared_graph not in changed.graphs.values() and changed._graph_key(hidden) is None
    scopes.close()
    weights = [weakref.ref(a) for layer in (layer_a, layer_b) for _, a in tree_flatten(layer.parameters())] + [weakref.ref(derived)]
    if not tensor:
        p1, p2 = layer_a.mlp.shared_expert.gate_proj, layer_a.mlp.shared_expert.up_proj
        for p in (p1, p2):
            p._unsloth_lane_qmm = True
            p.__dict__.pop("_unsloth_lane_qmm_ready", None)
        vkey = fusion._small_m_runtime_key(fusion._LANE_QMM_ROUTE, hidden.shape[1], p1.weight.shape[0], 1536, p1.group_size, p1.bits, hidden.dtype, False)
        with monkeypatch.context() as ctx:
            ctx.setitem(verdicts := fusion._packing_cache(fusion._NAX_QMM_VERIFIED), vkey, False)
            assert fusion._lane_projections((p1, p2), hidden, verifier._unsloth_lane_bindings) == {}
            ctx.setitem(verdicts, vkey, True)
            served = fusion._lane_projections((p1, p2), hidden, verifier._unsloth_lane_bindings)
            assert set(served) == {0, 1} and hidden.shape in p1.__dict__.get("_unsloth_lane_qmm_ready", {})
        del p1, p2, served
    del p, layer_a, layer_b, derived, reopened, changed
    gc.collect()
    assert fusion._SCOPED_MOE_FFN_GRAPHS and not any(ref() is not None for ref in weights)


def test_scoped_moe_graph_key_isolates_codes_guarded_ready_entries(monkeypatch):
    always = type("Always", (dict,), {"get": lambda self, k, d = None: True, "__contains__": lambda self, k: True, "__getitem__": lambda self, k: True})()
    layer = _moe_layer(4, (6, "affine", 64), (4096, 64), decoder = True)
    block = layer.mlp
    p = nn.QuantizedLinear(4096, 64, group_size = 64, bits = 6, bias = False)
    p.set_dtype(mx.bfloat16)
    block.shared_expert.gate_proj = p.eval().freeze()
    verifier, _ = _scoped_verifier(monkeypatch, "codes_guarded_key_test", nax = True, bindings = False)
    routed = (block.switch_mlp.gate_proj, block.switch_mlp.up_proj, block.switch_mlp.down_proj)
    shared = (block.shared_expert.gate_proj, block.shared_expert.up_proj, block.shared_expert.down_proj)
    router = (block.gate, block.shared_expert_gate)
    p._unsloth_lane_qmm = True
    monkeypatch.setattr(fusion.nax, "nax_available", lambda: True)
    monkeypatch.setattr(fusion.matmul, "_lane_guarded_probe_passed", lambda: True)
    for name in ("_MOE_ROUTED_VERDICTS", "_MOE_GROUPED_CHOICES", "_VERIFY_VERDICTS"):
        monkeypatch.setattr(fusion, name, always)
    shape = (1, 12, 4096)
    hidden = mx.zeros(shape, dtype = mx.bfloat16)
    key = fusion._lane_ready_shape(shape)   # tagged with tensor-unit availability
    @contextlib.contextmanager
    def _fast_verify(flag):
        token = fusion.matmul.fast_lane_verify.set(flag)
        try:
            yield
        finally:
            fusion.matmul.fast_lane_verify.reset(token)
    with _routed_speculative(block):
        plan = fusion._ScopedMoEFFN(verifier, layer, block, layer.post_attention_layernorm, (*routed, *router, *shared), tensor_norm = False, nax_gpu = True)
        verdicts = {}
        monkeypatch.setattr(fusion, "_NAX_QMM_VERIFIED", verdicts)
        # Direction 1: plain entry recorded with fast_lane_verify=False must not be reused for codes_guarded (True).
        with _fast_verify(False):
            plain_vkey = fusion._small_m_runtime_key(fusion._LANE_QMM_ROUTE, 12, 64, 4096, 64, 6, mx.bfloat16, False)
            verdicts[plain_vkey] = True
            assert plan._graph_key(hidden) is not None
            assert set(p.__dict__["_unsloth_lane_qmm_ready"]) == {key}
        with _fast_verify(True):
            assert plan._graph_key(hidden) is None
            guarded_vkey = fusion._small_m_runtime_key(fusion._LANE_QMM_ROUTE, 12, 64, 4096, 64, 6, mx.bfloat16, False)
            assert guarded_vkey != plain_vkey
            verdicts[guarded_vkey] = True
            assert plan._graph_key(hidden) is not None
            assert set(p.__dict__["_unsloth_lane_qmm_ready"]) == {key, (key, "codes_guarded")}
        # Direction 2: codes_guarded entry recorded with fast_lane_verify=True must not be reused for plain (False).
        p.__dict__.pop("_unsloth_lane_qmm_ready", None)
        verdicts.clear()
        with _fast_verify(True):
            verdicts[guarded_vkey] = True
            assert plan._graph_key(hidden) is not None
            assert set(p.__dict__["_unsloth_lane_qmm_ready"]) == {(key, "codes_guarded")}
        with _fast_verify(False):
            assert plan._graph_key(hidden) is None


def test_scoped_moe_ffn_host_fast_paths_respect_invalidation_hazards(monkeypatch):
    layer_a, layer_b = _moe_layer(48, decoder = True, seed = 31), _moe_layer(48, decoder = True, seed = 32)
    v_a, _ = _scoped_verifier(monkeypatch, "scoped_moe_ffn_hazard_test", nax = False, qmv_rows = True)
    v_b, _ = _scoped_verifier(monkeypatch, "scoped_moe_ffn_hazard_test")
    hidden = mx.random.normal((1, 7, 1536)).astype(mx.bfloat16)
    with _routed_speculative(layer_a.mlp), _routed_speculative(layer_b.mlp), fused_moe_gate_up(layer_a.mlp), fused_moe_gate_up(layer_b.mlp):
        assert layer_a.mlp._unsloth_moe_routed.bindings is layer_b.mlp._unsloth_moe_routed.bindings
        plan_a = fusion._scoped_moe_ffn(v_a, layer_a, hidden)
        plan_b = fusion._scoped_moe_ffn(v_b, layer_b, hidden)
        assert plan_a is not None and plan_b is not None and plan_a is not plan_b
        assert not plan_a.matches(v_b, layer_a) and not plan_a.matches(v_a, layer_b)
        calls = []
        orig_intact = fusion._verify_bindings_intact
        with monkeypatch.context() as ctx:
            ctx.setattr(fusion, "_verify_bindings_intact", lambda b: calls.append(id(b)) or orig_intact(b))
            ctx.setattr(fusion._VERIFY_STATE, "verify_checks", {}, raising = False)
            assert plan_a.matches(v_a, layer_a) and plan_a.matches(v_a, layer_a)
            assert plan_b.matches(v_b, layer_b) and calls.count(id(plan_a.expert_bindings)) == 2   # once per verifier
        with monkeypatch.context() as ctx:
            ctx.setattr(nn.QuantizedEmbedding, "as_linear", lambda self, x: x)
            assert not plan_a.matches(v_a, layer_a)
        p = layer_a.mlp.shared_expert.gate_proj
        p._unsloth_lane_qmm = True
        p.__dict__.pop("_unsloth_lane_qmm_ready", None)
        verdicts = fusion._packing_cache(fusion._NAX_QMM_VERIFIED)
        keys = [fusion._small_m_runtime_key(fusion._LANE_QMM_ROUTE, r, p.weight.shape[0], 1536, p.group_size, p.bits, mx.bfloat16, False)
                for r in (6, 7, 8)]
        with monkeypatch.context() as ctx:
            for k in keys[::2]:
                ctx.setitem(verdicts, k, True)
            fields = ("weight", "scales", "biases")
            for refresh in (False, True):   # ready entries never pin weights, new or refreshed for same-signature ones
                refresh and p.update({f: mx.array(p[f]) for f in fields})
                held = [sys.getrefcount(p[f]) for f in fields]
                assert fusion._lane_plain_ready(p, (1, 6, 1536), 6, 1536, mx.bfloat16, verdicts) is not None
                assert [sys.getrefcount(p[f]) for f in fields] == held
            ctx.delitem(verdicts, keys[1], raising = False)
            for verdict in (None, False, True):   # a width promoted from another needs its own accepted verdict
                verdict is None or ctx.setitem(verdicts, keys[1], verdict)
                assert (fusion._lane_plain_ready(p, (1, 7, 1536), 7, 1536, mx.bfloat16, verdicts) is not None) is bool(verdict)
            p.set_dtype(mx.float16)
            assert fusion._lane_plain_ready(p, (1, 6, 1536), 6, 1536, mx.bfloat16, verdicts) is None
            assert fusion._lane_plain_ready(p, (1, 8, 1536), 8, 1536, mx.bfloat16, verdicts) is None
            for f in fields:   # an entry whose weights are gone never matches their absence
                del p[f]
            assert fusion._lane_plain_ready(p, (1, 6, 1536), 6, 1536, mx.bfloat16, verdicts) is None
            assert fusion._lane_plain_ready(p, (1, 8, 1536), 8, 1536, mx.bfloat16, verdicts) is None
        assert not plan_a.matches(v_a, layer_a)
        orig_cls = type(layer_b.mlp.shared_expert.gate_proj)
        layer_b.mlp.shared_expert.gate_proj.__class__ = fusion._lane_module_class(nn.QuantizedLinear)
        assert not plan_b.matches(v_b, layer_b)
        layer_b.mlp.shared_expert.gate_proj.__class__ = orig_cls
        assert plan_b.matches(v_b, layer_b)
        layer_b.mlp.shared_expert.gate_proj.unfreeze()
        assert not plan_b.matches(v_b, layer_b)
        layer_b.mlp.shared_expert.gate_proj.freeze()
        assert plan_b.matches(v_b, layer_b)
        layer_b.mlp.shared_expert.gate_proj = nn.Identity()
        assert not plan_b.matches(v_b, layer_b)


def test_a_forwards_contract_checks_live_only_while_it_runs(monkeypatch):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpBatchInvariantForward
    state, outer, seen = fusion._VERIFY_STATE, {"outer": None}, []
    look = lambda *a, **k: seen.append(state.verify_checks) or SimpleNamespace(hidden_states = None)
    monkeypatch.setattr(state, "verify_checks", outer, raising = False)
    lm, inputs = SimpleNamespace(training = False), mx.zeros((1, 2), mx.int32)
    fusion._exact_verify_class(type("Verified", (Qwen3_5BatchInvariantForward,), {"verify": look}), "qwen3_5")().verify(lm, inputs)
    fusion._exact_verify_class(type("Entered", (Qwen4ExpBatchInvariantForward,), {"__call__": look}), "qwen4_exp")()(lm, inputs)
    drafter = type("Drafter", (), {"model": property(lambda self: seen.append(state.verify_checks) or {}[0])})()
    pytest.raises(KeyError, fusion._SparseDrafter.tree, drafter, 0, None, None, 2, 2)
    # Each forward (verify, entered, draft tree) checks into its own dict and hands the outer one back as it exits.
    assert len(seen) == 3 and all(checks == {} and checks is not outer for checks in seen) and state.verify_checks is outer


@pytest.mark.parametrize("bits", [2, 4, 5])
def test_short_moe_fixed_dimensions_match_scalar_readers(monkeypatch, bits):
    block = _expert_block(vlm_qwen, (bits, "affine", 64), mx.bfloat16, (1536, 1024), 48)
    mlp = block.switch_mlp
    gate, up, down = map(fusion._projection_tensors, (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
    for factory in ("_gate_up_plan", "_down_plan"):
        monkeypatch.setattr(fusion, factory, getattr(fusion, factory).__wrapped__)
    kernel, fixed = fusion._kernel, []

    def trace(name, affine, dims = False):
        def run(**kwargs):
            fixed.append((dims, dict(kwargs["template"])["out"]))
            return kernel(name, affine, dims)(**kwargs)
        return run

    monkeypatch.setattr(fusion, "_kernel", trace)
    quant = (64, bits, "affine")
    for rows, top_k in [*((n, 6) for n in range(4, 10)), (9, 8), (16, 4), (16, 8), (32, 8), (33, 8)]:
        x = mx.random.normal((rows, 1, 1536)).astype(mx.bfloat16)
        inds = mx.random.randint(0, 48, (rows, 1, top_k)).astype(mx.uint32)
        scores, shared = (mx.random.uniform(shape = shape).astype(x.dtype) for shape in (inds.shape, (rows, 1, 1)))
        results = []
        for specialize in (False, True):
            fixed.clear()
            monkeypatch.setattr(fusion.nax, "_nax_gpu", lambda: bits == 2 or not specialize)
            if bits == 2:
                monkeypatch.setattr(fusion, "_prefer_grouped_experts", lambda *_: not specialize)
            y = fusion._routed_gate_up(x, inds, gate, up, *quant)
            z = fusion._routed_down(y, inds, scores, shared, x, down, *quant)
            results.append((y, z))
            short, wide = specialize and 5 <= rows <= 8, specialize and 9 <= rows <= 32 and rows * top_k > 64
            assert fixed == [(short or wide and bits == 4, 4 if wide and bits == 4 else 2),
                             (short or wide and bits == 5, 8 if wide and bits == 5 else 4)]
        for old, new in zip(*results):
            _equal(old, new)
    monkeypatch.setattr(fusion, "_MOE_ROUTED_VERDICTS", {})   # below top-8 the first use also checks the fixed-dimension kernels
    fixed.clear()
    assert fusion._moe_routed_experts(block)._verified(mx.bfloat16, 6) and (True, 2) in fixed


@pytest.mark.parametrize("native", [vlm_qwen, lm_qwen])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
# Widths where MLX runs qmv for a K its bit width's qmv_fast step does not divide (512 at 4 bits, 256 at 8); here down, gate/up, both or neither at 8 bits.
@pytest.mark.parametrize("quantization, widths", [((8, "affine", 64), (512, 512)), ((4, "affine", 32), (512, 512)), ((4, "mxfp4", 32), (512, 512)),
                                                  ((4, "nvfp4", 16), (512, 512)), ((4, "affine", 32), (512, 640)), ((4, "affine", 32), (640, 512)),
                                                  ((8, "affine", 32), (640, 640)), ((6, "affine", 32), (640, 640)), ((2, "affine", 32), (640, 640)),
                                                  ((8, "affine", 64), (768, 768))])
def test_routed_experts_run_on_the_decode_kernels_bitwise(native, dtype, quantization, widths, monkeypatch):
    block = _expert_block(native, quantization, dtype, widths)
    # decode rows, the last row alone, 64 routes admitted unsorted (E=32), and 72 routes staying native
    xs = [mx.random.normal((rows, 1, widths[0])).astype(dtype) for rows in (1, 7, 8, 9)]
    xs.insert(2, xs[1][6:])
    expected = [block(x) for x in xs]
    gathers = _counting_gather_qmm(monkeypatch)
    router, routed = fusion.fused_moe_router, fusion.fused_moe_routed_experts
    pack = fusion.fused_moe_gate_up  # the pack leaves strided expert views
    for scopes in ((router,), (router, routed), (routed, router), (pack, router, routed), (router, routed, routed, pack)):
        with contextlib.ExitStack() as stack:
            for scope in scopes:
                stack.enter_context(scope(block))
            mx.eval(block(xs[0]))  # the first call verifies the kernels against the native experts
            for x, out in zip(xs, expected):
                gathers.clear()
                _identical(block(x), out)
                assert bool(gathers) is (routed not in scopes or x.shape[0] > 8)
            assert not (scopes == (router, routed) and quantization == (4, "affine", 32) and dtype == mx.bfloat16) or xs[3].shape[0] == 8 and all((monkeypatch.setattr(block, "top_k", tk), monkeypatch.setattr(block, "num_experts", ne), mx.eval(block(bx)), gathers.clear(), mx.eval(block(bx)), (not gathers) is ok)[-1] for bx, tk, ne, ok in ((xs[1], 9, 32, True), (xs[3], 8, 16, False), (xs[1][:5], 13, 32, False))) and (monkeypatch.setattr(block, "top_k", 8) is None) and (monkeypatch.setattr(block, "num_experts", 32) is None)
        assert "_unsloth_moe_routed" not in block.__dict__


# 64 experts take the tile map across two simdgroups.
@pytest.mark.parametrize("quantization, widths, experts", [((8, "affine", 64), (512, 512), 32), ((8, "affine", 64), (512, 512), 64),
                                                           ((2, "affine", 64), (512, 512), 32), ((5, "affine", 64), (512, 512), 32),
                                                           ((3, "affine", 64), (512, 512), 32),
                                                           ((4, "affine", 32), (640, 512), 32), ((4, "affine", 32), (512, 640), 32),
                                                           ((6, "affine", 32), (640, 640), 32)])
def test_grouped_routed_experts_serve_bitwise(quantization, widths, experts, monkeypatch):
    monkeypatch.setattr(fusion.nax, "_nax_gpu", lambda: True)
    narrow_codes = quantization[0] == 2
    if narrow_codes or quantization[0] == 5:
        monkeypatch.setattr(fusion.nax, "nax_available", lambda: True)
        monkeypatch.setattr(fusion._VERIFY_STATE, "lane", True, raising = False)
    block = _expert_block(vlm_qwen, quantization, mx.bfloat16, widths, experts)
    xs = [mx.random.normal((rows, 1, widths[0])).astype(mx.bfloat16) for rows in (1, 2, 5, 7, 4)]
    expected = [block(x) for x in xs]
    kernels, formats = fusion._grouped_kernels, []
    monkeypatch.setattr(fusion, "_grouped_kernels", lambda half_codes=False: formats.append(half_codes) or kernels(half_codes))
    grouped, served = fusion._grouped_routed, []
    monkeypatch.setattr(fusion, "_grouped_routed", lambda *a: served.append(out := grouped(*a)) or out)
    monkeypatch.setattr(fusion, "_MOE_ROUTED_VERDICTS", {})
    monkeypatch.setattr(fusion, "_MOE_GROUPED_CHOICES", {})
    assert not fusion._grouped_routed_matches(lambda: xs[0], lambda: xs[0].at[0, 0, 1].add(1))
    monkeypatch.setattr(fusion, "_grouped_routed_matches", lambda routed, grouped: True)
    with _routed(block):   # a plain call keeps its route
        _identical(block(xs[1]), expected[1])
        assert not served
    with _routed_speculative(block):
        mx.eval(block(xs[0]))  # the first call verifies the kernels against the native experts
        for x, out in zip(xs, expected):
            served.clear()
            formats.clear()
            _identical(block(x), out)
            grouped_width = x.shape[0] >= 5 if narrow_codes else x.shape[0] * quantization[0] >= fusion._GROUPED_ROW_BITS_WITH_NAX
            if quantization[0] == 5 and grouped_width:
                assert formats == [x.shape[0] > 4]
            assert [out is not None for out in served] == [True] * grouped_width
    # It serves only what the routed kernels do: routing weights in another dtype are refused.
    mlp = block.switch_mlp
    tensors = tuple(map(fusion._projection_tensors, (mlp.gate_proj, mlp.up_proj, mlp.down_proj)))
    x, inds = xs[2], mx.zeros((5, 1, 8), mx.uint32)
    scores, shared, s = mx.full((5, 1, 8), 0.125, mx.bfloat16), mx.ones((5, 1, 1), mx.bfloat16), mx.zeros((5, 1, widths[0]), mx.bfloat16)
    args = (mlp.gate_proj.group_size, mlp.gate_proj.bits)
    routed = fusion._routed_gate_up(x, inds, *tensors[:2], *args, "affine")
    _identical(grouped(x, inds, scores, shared, s, tensors, *args),
               fusion._routed_down(routed, inds, scores, shared, s, tensors[2], *args, "affine"))
    assert grouped(x, inds, scores.astype(mx.float32), shared, s, tensors, *args) is None

    if quantization[0] not in (6, 8):
        return
    monkeypatch.setattr(fusion.nax, "nax_available", lambda: True)
    monkeypatch.setattr(fusion._VERIFY_STATE, "lane", True, raising = False)
    served = _counting_grouped_down(monkeypatch)
    def stock_combine(inputs, **_):
        y, scores, scale, shared = inputs
        return [(y.reshape(*scores.shape, -1) * scores[..., None]).sum(axis = -2) + scale * shared]
    for x, top_k in ((xs[2], 1), (xs[3], 9)):
        rows = x.shape[0]
        inds = mx.random.randint(0, 16, (rows, 1, top_k)).astype(mx.uint32)
        scores = mx.random.uniform(low = 0.125, high = 0.875, shape = inds.shape).astype(x.dtype)
        inputs = (x, inds, scores, mx.sigmoid(x[:, :, :1]), x * 0.5, tensors, *args)
        with patch.object(fusion, "_grouped_kernels", lambda *options: (*kernels(*options)[:-1], stock_combine)):
            expected = grouped(*inputs)
        _identical(grouped(*inputs, None, *fusion._grouped_selection(rows, ((*args, "affine"),) * 3, True)), expected)
        assert bool(served) is (quantization[0] == 6)
        served.clear()
    if quantization == (8, "affine", 64) and experts == 32:
        for bits in (2, 4, 6):
            mixed = _expert_block(vlm_qwen, (bits, "affine", 32 if bits == 2 else 64), mx.bfloat16, down = (4, 64))
            expected_mixed = [mixed(x) for x in xs[2:]]
            with _routed_speculative(mixed):
                for x, out in zip(xs[2:], expected_mixed):
                    _identical(mixed(x), out)


def _counting_grouped_down(monkeypatch):
    factory, calls = fusion._grouped_down_kernel, []
    def counted(*args):
        kernel = factory(*args)
        return None if kernel is None else lambda **kw: calls.append(None) or kernel(**kw)
    monkeypatch.setattr(fusion, "_grouped_down_kernel", counted)
    return calls


# The spike flags one chunk on each of two later routes, at different chunks.
@pytest.mark.parametrize("gate_exp, down_exp, x_exp, spike", [(-5, 110, -9, None), (85, 0, -120, None),
                                                             (-108, -4, 103, None), (-60, 0, -9, 103)])
def test_grouped_codes_preserve_finite_exponents(gate_exp, down_exp, x_exp, spike):
    dtype = mx.bfloat16
    packed = mx.full((32, 512, 80), 0xFFFFFFFF, mx.uint32)
    def bank(exponent):
        scales = mx.full((32, 512, 8), 2.0**exponent, dtype)
        return packed, scales, mx.zeros_like(scales)
    x = mx.full((5, 1, 512), 2.0**x_exp, dtype)
    if spike is not None:
        x[3, 0, 0] = x[4, 0, 300] = 2.0**spike
    ids = mx.zeros((5, 1, 1), mx.uint32)
    args = (x, ids, mx.ones(ids.shape, dtype), mx.zeros(ids.shape, dtype), mx.zeros_like(x),
            (bank(gate_exp), bank(gate_exp), bank(down_exp)), 64, 5, None)
    expected = fusion._grouped_routed(*args, False)
    assert mx.all(mx.isfinite(expected) & (expected != 0)).item()
    _identical(fusion._grouped_routed(*args, True), expected)


@pytest.mark.parametrize("bits, down", [(2, None), (3, None), (4, None), (5, None), (3, (5, 64)), (4, (5, 64))])
def test_grouped_fast_verify_blocks_through_32_rows_match_routed_kernels(bits, down, monkeypatch):
    monkeypatch.setattr(fusion.nax, "_nax_gpu", lambda: True)
    monkeypatch.setattr(fusion.nax, "nax_available", lambda: True)
    monkeypatch.setattr(fusion._VERIFY_STATE, "lane", True, raising = False)
    block = _expert_block(vlm_qwen, (bits, "affine", 64), mx.bfloat16, down = down)
    grouped, served = fusion._grouped_routed, []
    monkeypatch.setattr(fusion, "_grouped_routed", lambda *a: served.append((a[-3:], out := grouped(*a))) or out)
    monkeypatch.setattr(fusion, "_MOE_ROUTED_VERDICTS", {})
    monkeypatch.setattr(fusion, "_MOE_GROUPED_CHOICES", {})
    mlp = block.switch_mlp
    tensors = tuple(map(fusion._projection_tensors, (mlp.gate_proj, mlp.up_proj, mlp.down_proj)))
    gate_quant, _, down_quant = fusion._projection_quants((mlp.gate_proj, mlp.up_proj, mlp.down_proj))
    with _routed_speculative(block):
        experts = block._unsloth_moe_routed
        for rows in (17, 32):
            x = mx.random.normal((rows, 1, 512)).astype(mx.bfloat16)
            inds = mx.argsort(mx.random.uniform(shape = (rows, 1, 32)), axis = -1)[..., :8].astype(mx.uint32)
            scores = mx.softmax(mx.random.normal(inds.shape), axis = -1).astype(mx.bfloat16)
            shared, s = mx.sigmoid(x[..., :1]), x * 0.5
            activations = fusion._routed_gate_up(x, inds, *tensors[:2], *gate_quant)
            routed = fusion._routed_down(activations, inds, scores, shared, s, tensors[2], *down_quant)
            served.clear()
            _identical(experts(block, x, inds, scores, shared, s), routed)
            assert served and all(out is not None and any(options) for options, out in served)
    assert fusion._MOE_GROUPED_CHOICES and all(fusion._MOE_GROUPED_CHOICES.values())


@pytest.mark.parametrize("bits, down", [(4, (5, 64)), (8, None)])
def test_wide_grouped_gate_up_serves_fast_verify_blocks_with_each_routes_bits(bits, down, monkeypatch):
    monkeypatch.setattr(fusion, "_verify_nax_available", lambda: True)
    options = fusion._grouped_verify_options
    down_bits = down[0] if down else bits
    assert [options(rows, bits, down_bits, True)[2] for rows in (6, 7, 8, 16, 17, 32, 33)] == [
        False, True, True, True, bits != 8, bits != 8, False]
    assert options(16, 6, 6, True)[0]
    for rows in (17, 32):
        assert options(rows, 6, 6, True) == (False, False, False)
    assert not options(8, bits, bits, False)[2] and not options(8, 3, 5, True)[2]
    assert options(17, 4, 5, False) == (False, False, False)
    with monkeypatch.context() as no_tensor_units:
        no_tensor_units.setattr(fusion, "_verify_nax_available", lambda: False)
        assert options(17, 4, 5, True) == (False, False, False)
    assert options(32, 3, 5, True)[0] and not options(33, 3, 5, True)[0]
    mlp = _expert_block(vlm_qwen, (bits, "affine", 64), mx.bfloat16, down = down).switch_mlp
    tensors = tuple(map(fusion._projection_tensors, (mlp.gate_proj, mlp.up_proj, mlp.down_proj)))
    gate_up, launches = fusion._grouped_gate_up, []
    monkeypatch.setattr(fusion, "_grouped_gate_up", lambda *opts: lambda **kw: launches.append(opts) or gate_up(*opts)(**kw))
    for rows in (5, 8, 12, 17, 32) if down else (5, 8, 12):
        x = mx.random.normal((rows, 1, 512)).astype(mx.bfloat16)
        inds = mx.argsort(mx.random.uniform(shape = (rows, 1, 12)), axis = -1)[..., :8].astype(mx.uint32)
        scores = mx.softmax(mx.random.normal(inds.shape), axis = -1).astype(mx.bfloat16)
        args = (x, inds, scores, mx.sigmoid(x[..., :1]), x * 0.5, tensors, 64, bits, down and down[::-1], bool(down), bool(down))
        expected = fusion._grouped_routed(*args[:-2])
        if rows <= 16:
            _identical(fusion._grouped_routed(*args, True), expected)
            _identical(fusion._grouped_routed(*args, False), expected)
        else:
            policy = options(rows, bits, down_bits, True)
            _identical(fusion._grouped_routed(*args[:-2], *policy), expected)
            _identical(fusion._grouped_routed(*(v[::-1] for v in args[:5]), *args[5:-2], *policy), expected[::-1])
    if down:
        assert launches == [(True, True, True), (True, False, True)] * 3 + [(True, True, True)] * 4
    else:
        assert launches == [(False, True, False)] * 3


def test_verify_blocks_run_their_routed_experts_on_the_decode_kernels_bitwise(monkeypatch):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward as native
    block = _expert_block(vlm_qwen, (8, "affine", 64), mx.bfloat16)
    xs = [mx.random.normal(shape).astype(mx.bfloat16) for shape in ((2, 5, 512), (1, 9, 512))]
    expected = [native()._feed_forward(block, x) for x in xs]
    verifier = fusion._exact_verify_class(native, "qwen3_5", *(vars(native).get(name) for name in fusion._VERIFY_METHODS))()
    monkeypatch.setattr(fusion, "_VERIFY_VERDICTS", {})
    gathers, partitions = _counting_gather_qmm(monkeypatch), _counting_argpartition(monkeypatch)
    with fusion.fused_moe_routed_experts(block):
        for serving in (False, True):
            monkeypatch.setattr(fusion._VERIFY_STATE, "serving", serving, raising = False)
            for x, out in zip(xs, expected):
                mx.eval(verifier._feed_forward(block, x))
                work = fusion.first_use_work()
                gathers.clear()
                partitions.clear()
                _identical(verifier._feed_forward(block, x), out)
                assert len(gathers) == (0 if serving else 4)  # mlx-vlm gathers per expert and for the shared gate
                assert bool(partitions) is not serving  # served blocks route in the fused router's launch
                assert fusion.first_use_work() == work
                if serving:
                    assert any(key[0] == x.shape[:2] for key in fusion._VERIFY_VERDICTS)
        assert len(fusion._VERIFY_VERDICTS) >= 2 and all(fusion._VERIFY_VERDICTS.values())
        block.switch_mlp.down_proj.unfreeze()
        gathers.clear()
        _identical(verifier._feed_forward(block, xs[0]), expected[0])
        assert len(gathers) == 3
        # A projection swapped for one the kernels were not built for takes the native call as well.
        block.switch_mlp.down_proj = vlm.SwitchLinear(512, 512, 32, bias = False)
        block.switch_mlp.down_proj.set_dtype(mx.bfloat16)
        block.eval().freeze()
        _identical(verifier._feed_forward(block, xs[0]), native()._feed_forward(block, xs[0]))


def test_verify_blocks_leave_unnormalized_top_k_routing_to_mlx_vlm(monkeypatch):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward as native
    x = mx.random.normal((1, 5, 512)).astype(mx.bfloat16)
    verifier = fusion._exact_verify_class(native, "qwen3_5", *(vars(native).get(name) for name in fusion._VERIFY_METHODS))()
    monkeypatch.setattr(fusion, "_VERIFY_VERDICTS", {})
    monkeypatch.setattr(fusion._VERIFY_STATE, "serving", True, raising = False)
    # A normalized block of the same geometry admits the routed path first; its verdict must not carry over.
    for normalize in (True, False):
        block = _expert_block(vlm_qwen, (8, "affine", 64), mx.bfloat16)
        block.norm_topk_prob = normalize
        with fusion.fused_moe_routed_experts(block):
            for _ in range(2):
                _identical(verifier._feed_forward(block, x), native()._feed_forward(block, x))
    assert fusion._VERIFY_VERDICTS and all(fusion._VERIFY_VERDICTS.values())


def _fold_block(native, bits, group_size, dtype = mx.bfloat16):
    block = _expert_block(native, (bits, "affine", group_size), dtype)
    # the shared expert quantized as the routes are
    for name in ("gate_proj", "up_proj", "down_proj"):
        projection = nn.Linear(512, 512, bias = False)
        projection.set_dtype(dtype)
        setattr(block.shared_expert, name, nn.QuantizedLinear.from_linear(projection, group_size, bits))
    block.eval()
    mx.eval(block.parameters())
    return block


def _counting_folds(monkeypatch):
    monkeypatch.setattr(fusion.nax, "_nax_gpu", lambda: False)
    folds, fold = [], fusion._RoutedExperts._fold
    monkeypatch.setattr(fusion._RoutedExperts, "_fold", lambda self, *a: folds.append(a[2].shape) or fold(self, *a))
    return folds


@pytest.mark.skipif(fusion.nax._nax_gpu(), reason = "requires the non-NAX fold")
@pytest.mark.parametrize("clear_all", [False, True])
def test_scoped_moe_ffn_cold_fold_compiles_without_probing(monkeypatch, clear_all):
    verifier, _ = _scoped_verifier(monkeypatch, "scoped_test")
    caches = {name: {} for name, value in vars(fusion).items() if isinstance(value, dict)
              and name.endswith(("_VERDICTS", "_VERIFIED", "_LAYOUTS", "_CHOICES"))}
    for name, cache in caches.items():
        monkeypatch.setattr(fusion, name, cache)
    layer = _moe_layer(widths = (512, 512), block = _fold_block(vlm_qwen, 4, 32))
    hidden, residual = [mx.random.normal((1, 5, 512)).astype(mx.bfloat16) for _ in range(2)]
    with _routed_speculative(layer.mlp), fused_moe_gate_up(layer.mlp):
        plan = fusion._scoped_moe_ffn(verifier, layer, hidden)
        mx.eval(first := plan(hidden, residual))
        assert list(fusion._MOE_FOLD_VERDICTS.values()) == [True] and not fusion._MOE_ROUTED_VERDICTS
        fusion._moe_router_shared_verified.cache_clear()
        if clear_all:
            for cache in caches.values():
                cache.clear()
            for probe in (fusion._moe_router_verified, fusion._moe_combine_verified):
                probe.cache_clear()
        before = {name: cache.copy() for name, cache in caches.items()}
        forbid = Mock(side_effect = AssertionError)
        with patch.object(plan, "finish", forbid), patch.multiple(mx, eval = forbid, array_equal = forbid,
                                                                  async_eval = forbid, synchronize = forbid):
            traced = plan(hidden, residual)
        _equal(traced, first)
        assert not fusion._moe_router_shared_verified.cache_info().currsize and before == caches
        if not clear_all:
            assert layer.mlp._unsloth_moe_routed._verified(hidden.dtype, layer.mlp.top_k)
            key = plan._graph_key(hidden)
            fusion._MOE_FOLD_VERDICTS.clear()
            assert key is not None and plan._graph_key(hidden) == key


@pytest.mark.parametrize("native", [vlm_qwen, lm_qwen])
@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("wrapped", [False, True])
def test_shared_expert_folds_into_the_routed_launches_bitwise(native, group_size, wrapped, monkeypatch):
    block = _fold_block(native, 4, group_size)
    if wrapped:  # generation wraps projections in call-preserving subclasses
        block.shared_expert.gate_proj.__class__ = type("Wrapped", (nn.QuantizedLinear,), {})
    xs = [mx.random.normal((rows, 1, 512)).astype(mx.bfloat16) for rows in (1, 2, 5)]
    xs.append(xs[2][3:5])
    expected = [mx.concatenate([block(x[i : i + 1]) for i in range(x.shape[0])]) for x in xs]
    monkeypatch.setattr(fusion, "_MOE_FOLD_VERDICTS", {})
    folds = _counting_folds(monkeypatch)
    with _routed(block):   # a plain call keeps the shared expert's own launches
        _identical(block(xs[1]), expected[1])
        assert not folds
    with _routed_speculative(block):
        mx.eval(block(xs[0]))
        for x, out in zip(xs, expected):
            folds.clear()
            _identical(block(x), out)
            assert folds == [x.shape]


def test_verify_blocks_fold_their_shared_expert_bitwise(monkeypatch):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward as native
    block = _fold_block(vlm_qwen, 4, 32)
    xs = [mx.random.normal(shape).astype(mx.bfloat16) for shape in ((1, 3, 512), (1, 5, 512), (1, 6, 512))]
    # one-token decoding's bits, which mlx-vlm's own batch forward does not keep at 4 bits
    expected = [mx.concatenate([block(x[:, i : i + 1]) for i in range(x.shape[1])], axis = 1) for x in xs]
    verifier = fusion._exact_verify_class(native, "qwen3_5", *(vars(native).get(name) for name in fusion._VERIFY_METHODS))()
    monkeypatch.setattr(fusion, "_VERIFY_VERDICTS", {})
    monkeypatch.setattr(fusion._VERIFY_STATE, "serving", True, raising = False)
    folds = _counting_folds(monkeypatch)
    with fusion.fused_moe_routed_experts(block), fusion.speculative_call(block):
        for x, out, folded in zip(xs, expected, (True, True, False)):
            mx.eval(verifier._feed_forward(block, x))
            folds.clear()
            _identical(verifier._feed_forward(block, x), out)
            assert bool(folds) is folded


@pytest.mark.parametrize("change", ["override", "projection", "unverified", "bits", "group", "strided", "swapped", "tensor_units", "eight_bits"])
def test_shared_expert_stays_on_its_own_launches_when_changed(change, monkeypatch):
    block = _fold_block(vlm_qwen, 8 if change == "eight_bits" else 4, 64 if change == "eight_bits" else 32)
    x = mx.random.normal((2, 1, 512)).astype(mx.bfloat16)
    monkeypatch.setattr(fusion, "_MOE_FOLD_VERDICTS", {})
    monkeypatch.setattr(fusion.nax, "_nax_gpu", lambda: change == "tensor_units")
    calls = []
    if change in ("override", "projection", "strided"):  # after verification: only their own checks see these
        with _routed_speculative(block):
            mx.eval(block(x))
    if change == "override":
        stock = type(block.shared_expert)
        block.shared_expert.__class__ = type("Doubled", (stock,), {"__call__": lambda self, x: stock.__call__(self, x) * 2})
    elif change == "projection":
        stock = nn.QuantizedLinear
        block.shared_expert.down_proj.__class__ = type("Scaled", (stock,), {"__call__": lambda self, x: stock.__call__(self, x) * 2})
    elif change == "group":  # compared on the routes' width, which the shared expert's scales cannot give
        block.shared_expert.down_proj = nn.QuantizedLinear.from_linear(nn.Linear(512, 512, bias = False), 64, 4)
    elif change == "unverified":
        launch = fusion._fold_plan
        monkeypatch.setattr(fusion, "_fold_plan", lambda *a: (lambda plan: (plan[0], lambda *b: plan[1](*b) + 1))(launch(*a)))
    elif change == "bits":
        block.shared_expert.down_proj = nn.QuantizedLinear.from_linear(nn.Linear(512, 512, bias = False), 32, 8)
    elif change == "strided":
        w = block.shared_expert.down_proj.weight
        block.shared_expert.down_proj.weight = mx.broadcast_to(w[:1], w.shape)
    elif change == "swapped":
        block.shared_expert.down_proj.__class__ = fusion._lane_module_class(nn.QuantizedLinear)
        block.shared_expert.down_proj._unsloth_lane_qmm = False
    mx.eval(block.parameters())
    expected = block(x)
    run = fusion._RoutedExperts._run
    monkeypatch.setattr(fusion._RoutedExperts, "_run", lambda self, *a, **k: calls.append(a) or run(self, *a, **k))
    with _routed_speculative(block):
        mx.eval(block(x))
        calls.clear()
        _identical(block(x), expected)
        assert calls  # the routes still run, with the shared expert's result as an input


def test_routed_experts_kill_switch_keeps_native(monkeypatch):
    block = _expert_block(vlm_qwen, (8, "affine", 64), mx.bfloat16)
    x = mx.random.normal((2, 1, 512)).astype(mx.bfloat16)
    expected = block(x)
    gathers = _counting_gather_qmm(monkeypatch)
    monkeypatch.setenv("UNSLOTH_MLX_ROUTED_EXPERTS", "0")
    with _routed(block):
        assert "_unsloth_moe_routed" not in block.__dict__
        gathers.clear()
        _identical(block(x), expected)
        assert gathers


@pytest.mark.parametrize("int8_prefill_first", [False, True])
def test_routed_experts_run_under_the_int8_prefill_scope(int8_prefill_first, monkeypatch):
    from unsloth_zoo.mlx import nax
    block = _expert_block(vlm_qwen, (8, "affine", 64), mx.bfloat16)
    x = mx.random.normal((2, 1, 512)).astype(mx.bfloat16)
    expected = block(x)
    monkeypatch.setattr(nax, "nax_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    monkeypatch.setattr(nax, "_INT8_PREFILL_EXPERT_ROWS", {8: (8, 8)})
    gathers = _counting_gather_qmm(monkeypatch)
    scopes = [functools.partial(fusion.nax_quantized_linear, int8_prefill = True), _routed]
    with contextlib.ExitStack() as stack:
        for scope in scopes if int8_prefill_first else scopes[::-1]:
            stack.enter_context(scope(block))
        assert type(block.switch_mlp.down_proj).__name__.startswith("_NaxGather")
        mx.eval(block(x))
        gathers.clear()
        _identical(block(x), expected)
        assert not gathers


class _Doubled(vlm.SwitchGLU):
    def __call__(self, x, indices):
        return super().__call__(x, indices) * 2


@pytest.mark.parametrize("change", ["unverified", "rebound", "rebound_between_scopes", "override", "strided", "activation",
                                    "combine_before", "combine", "combine_instance"])
def test_routed_experts_keep_native_when_unverified_or_changed(change, monkeypatch):
    block = _expert_block(vlm_qwen, (8, "affine", 64), mx.bfloat16)
    x = mx.random.normal((2, 1, 512)).astype(mx.bfloat16)
    gathers = _counting_gather_qmm(monkeypatch)
    monkeypatch.setattr(fusion, "_MOE_ROUTED_VERDICTS", {})
    # compiled like the pinned one and equal on every probe input, so only its pinned body refuses it
    clamped = functools.partial(mx.compile, shapeless = True)(lambda gate, x: nn.silu(mx.minimum(gate, 30)) * x)
    rebind = lambda: monkeypatch.setattr(vlm, "swiglu", clamped)
    combine = vlm.SwitchGLU.__dict__["_combine"].__func__
    clamped_combine = staticmethod(lambda *a: mx.minimum(combine(*a), 1e4))  # equal on every probe input too
    if change == "combine_before":  # a wrapper, whose source inspect reads as the original's
        monkeypatch.setattr(vlm.SwitchGLU, "_combine", staticmethod(functools.wraps(combine)(clamped_combine.__func__)))
    elif change == "unverified":
        down = fusion._routed_down
        monkeypatch.setattr(fusion, "_routed_down", lambda *a: down(*a) + 1)
    elif change == "override":
        block.switch_mlp.__class__ = _Doubled
    elif change == "rebound_between_scopes":
        with _routed(block):
            mx.eval(block(x))  # verified with the pinned activation
        rebind()
    with _routed(block):
        mx.eval(block(x))
        if change == "rebound":
            rebind()
        elif change == "combine":
            monkeypatch.setattr(vlm.SwitchGLU, "_combine", clamped_combine)
        elif change == "combine_instance":
            block.switch_mlp._combine = clamped_combine.__func__
        elif change == "activation":
            block.switch_mlp.activation = GeGLU()
        elif change == "strided":  # after verification: only the layout check sees it
            w = block.switch_mlp.down_proj.weight
            block.switch_mlp.down_proj.weight = mx.broadcast_to(w[:, :1], w.shape)
        gathers.clear()
        fused = block(x)
        assert gathers
    _identical(fused, block(x))


class _ScaledShared(vlm_qwen.Qwen3_5MoeSparseMoeBlock):
    def _shared_expert_scale(self, x):
        return 2 * super()._shared_expert_scale(x)


@pytest.mark.parametrize("case", ["lm", "vlm", "vlm_override", "sigmoid_disagrees"])
def test_shared_expert_gate_sigmoid_rides_on_the_routing_launch(case, monkeypatch):
    block = _expert_block(lm_qwen if case == "lm" else vlm_qwen, (8, "affine", 64), mx.bfloat16)
    if case == "vlm_override":
        block.__class__ = _ScaledShared
    # decode rows, 64 routes admitted unsorted (E=32), and 72 routes staying native
    xs = [mx.random.normal((rows, 1, 512)).astype(mx.bfloat16) for rows in (1, 7, 8, 9)]
    expected = [block(x) for x in xs]
    launches, run, skewed = [], fusion._run_moe_router, [case == "sigmoid_disagrees"]

    def recording(*args):
        out = run(*args)
        launches.append(len(args) > 6)
        return out[:2] + (out[2] + 1,) if skewed[0] and len(args) > 6 else out

    monkeypatch.setattr(fusion, "_run_moe_router", recording)
    fusion._moe_router_shared_verified.cache_clear()
    try:
        with _routed(block):
            mx.eval(block(xs[0]))
            for x, out in zip(xs, expected):
                launches.clear()
                _identical(block(x), out)
                assert launches == [case in ("lm", "vlm") and x.shape[0] <= 8]
            skewed[0] = True  # past the probe, the folded scale is what scales the shared expert
            assert mx.array_equal(block(xs[0]), expected[0]).item() is (case not in ("lm", "vlm"))
    finally:
        fusion._moe_router_shared_verified.cache_clear()


@pytest.mark.parametrize("native", [vlm_gemma, lm_gemma])
def test_router_packing_that_fails_partway_leaves_every_module_native(native, monkeypatch):
    """Router shares the gate/up pack's cleanup contract; it builds a per-Gemma-module norm scale after the class swap, so it can fail with modules already patched."""
    first, second = _router(native), _router(native)
    root = nn.Sequential(first, second)
    root.eval()
    before = [set(module.__dict__) for module in (first, second)]
    samples = [_routing_samples(module) for module in (first, second)]

    native_init, built = fusion._RouterNormScale.__init__, []

    def refuse_the_second(self, module):
        built.append(module)
        if len(built) > 1:
            raise RuntimeError("injected: no headroom")
        native_init(self, module)

    monkeypatch.setattr(fusion._RouterNormScale, "__init__", refuse_the_second)
    with pytest.raises(RuntimeError, match = "injected"):
        with fusion.fused_moe_router(root):
            pass  # pragma: no cover
    assert len(built) == 2
    for module, keys, pairs in zip((first, second), before, samples):
        assert type(module) is native.Router
        assert set(module.__dict__) == keys
        _check(module, pairs)


@pytest.mark.parametrize("native, scale_dtype", [(vlm_gemma, mx.bfloat16), (lm_gemma, mx.float32)])
def test_gemma_router_is_fused_and_falls_back_on_the_raw_input(native, scale_dtype, monkeypatch):
    router = _router(native, scale_dtype = scale_dtype)
    samples = _routing_samples(router)
    assert samples[0][1][1].dtype == scale_dtype  # a float32 per_expert_scale promotes the weights
    partitions = _counting_argpartition(monkeypatch)
    with fusion.fused_moe_router(router):
        assert type(router) is not native.Router
        mx.eval(router(samples[0][0]))
        partitions.clear()
        _check(router, samples)
        assert not partitions
        monkeypatch.setattr(fusion, "_fused_moe_router", lambda *a: None)
        _check(router, samples)
        assert partitions
    assert type(router) is native.Router


def test_gemma_holds_the_norm_weight_for_the_scope_and_refuses_a_stale_one(monkeypatch):
    router = _router(vlm_gemma)
    samples = _routing_samples(router)
    partitions = _counting_argpartition(monkeypatch)
    weights, rms_norm = [], mx.fast.rms_norm
    monkeypatch.setattr(mx.fast, "rms_norm", lambda x, w, eps: weights.append(w) or rms_norm(x, w, eps))
    with fusion.fused_moe_router(router):
        held = router._unsloth_router_norm
        mx.eval(router(samples[0][0]))
        partitions.clear()
        weights.clear()
        _check(router, samples)
        assert not partitions and router._unsloth_router_norm is held
        assert weights and all(w is held.weight for w in weights)  # the held product, not a fresh one
        router.scale = router.scale * 1.5
        edited = _routing_samples(router)  # a replaced weight is not the held one, so these take the native chain
        assert partitions
    assert "_unsloth_router_norm" not in router.__dict__
    with fusion.fused_moe_router(router):
        assert router._unsloth_router_norm.weight is not held.weight
        mx.eval(router(edited[0][0]))
        partitions.clear()
        _check(router, edited)
        assert not partitions


def _unpinned_call(self, x):
    return x


@pytest.mark.parametrize("reason", ["training", "top_k", "experts", "few_experts", "unpinned", "sharded", "no_kernel", "distributed"])
def test_ineligible_modules_keep_native(reason, monkeypatch):
    module = (_router(vlm_gemma, experts = 4, top_k = 2) if reason == "few_experts"
              else _block(lm_qwen, experts = 1056 if reason == "experts" else 256, top_k = 17 if reason == "top_k" else 8))
    base = type(module)
    if reason == "training":
        module.train()
    elif reason == "unpinned":
        monkeypatch.setattr(base, "__call__", _unpinned_call)
        monkeypatch.setattr(fusion, "_moe_router_class", functools.cache(fusion._moe_router_class.__wrapped__))
    elif reason == "sharded":
        module.sharding_group = type("Group", (), {"size": lambda self: 1})()  # hashable for the cached native helper
    elif reason == "no_kernel":
        monkeypatch.setattr(fusion, "_moe_router_kernel", lambda: None)
    elif reason == "distributed":
        module._unsloth_mlx_distributed_parallel_mode = "pipeline"
    with fusion.fused_moe_router(module):
        if reason == "sharded":
            assert type(module) is not base
            assert fusion._moe_router_verified(mx.bfloat16, mx.float32, 256, 8, QWEN, True)
            monkeypatch.setattr(mx, "argpartition", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
            with pytest.raises(AssertionError):
                module(mx.random.normal((1, 1, 64)).astype(mx.bfloat16))
        else:
            assert type(module) is base
    assert type(module) is base


def test_train_mode_or_target_verify_inside_an_open_scope_uses_the_native_chain(monkeypatch):
    partitions = _counting_argpartition(monkeypatch)
    for module in (_block(vlm_qwen), _router(lm_gemma)):
        x = mx.random.normal((1, 2, 64)).astype(mx.bfloat16)
        with fusion.fused_moe_router(module):
            mx.eval(module(x))
            partitions.clear()
            if type(module)._unsloth_router_native.__call__.__defaults__:  # only mlx-vlm_qwen 0.6.0-0.6.15 takes target_verify
                mx.eval(module(x, target_verify = True))
                assert partitions
                partitions.clear()
            module.train()
            mx.eval(module(x))
            assert partitions
            partitions.clear()
            module.eval()
            mx.eval(module(x))
            assert not partitions


@pytest.mark.parametrize("native, body, build", [(vlm_qwen, "Qwen3_5MoeSparseMoeBlock", _block),
                                                 (vlm_gemma, "Router", _router)])
def test_body_rebound_or_globals_drifting_inside_an_open_scope_is_called_instead(monkeypatch, native, body, build):
    owner = getattr(native, body)
    pinned = owner.__call__
    twin = FunctionType(pinned.__code__, dict(pinned.__globals__), pinned.__name__, pinned.__defaults__)
    monkeypatch.setattr(owner, "__call__", twin)
    monkeypatch.setattr(fusion, "_moe_router_class", functools.cache(fusion._moe_router_class.__wrapped__))  # scoped cache
    block = build(native)
    x = mx.random.normal((1, 2, 64)).astype(mx.bfloat16)
    partitions = []
    with fusion.fused_moe_router(block):
        assert type(block) is not owner
        mx.eval(block(x))
        monkeypatch.setattr(owner, "__call__", _unpinned_call)
        assert block(x) is x
        monkeypatch.setattr(owner, "__call__", twin)
        twin.__globals__["mx"] = SimpleNamespace(**{**vars(mx), "argpartition": lambda *a, **k: partitions.append(None) or mx.argpartition(*a, **k)})
        mx.eval(block(x))
        assert partitions


def test_unverifiable_rounding_keeps_native_per_call(monkeypatch):
    block = _block(vlm_qwen)
    x = mx.random.normal((1, 2, 64)).astype(mx.bfloat16)
    expected = block(x)
    native = fusion._native_moe_router
    monkeypatch.setattr(fusion, "_moe_router_verified", functools.cache(fusion._moe_router_verified.__wrapped__))
    monkeypatch.setattr(fusion, "_native_moe_router", lambda *a: (mx.zeros((1, 8), dtype = mx.uint32), mx.zeros((1, 8))))
    with fusion.fused_moe_router(block):
        _identical(block(x), expected)
        assert not fusion._moe_router_verified(mx.bfloat16, mx.float32, 256, 8, QWEN, True)
    fusion._moe_router_verified.cache_clear()
    monkeypatch.setattr(fusion, "_native_moe_router", lambda *a: tuple(v.astype(mx.float32) for v in native(*a)))
    assert not fusion._moe_router_verified(mx.bfloat16, mx.float32, 256, 8, QWEN, True)  # equal values, wrong dtype
    fusion._moe_router_verified.cache_clear()
    monkeypatch.setattr(fusion, "_native_moe_router", native)
    lower_index_wins = lambda a, kth, axis: mx.argsort(a.astype(mx.float32) - mx.arange(a.shape[-1]) * 1e-8, axis = axis)
    monkeypatch.setattr(mx, "argpartition", lower_index_wins)
    assert not fusion._moe_router_verified(mx.float16, mx.float32, 64, 8, QWEN, True)  # only the integer probe ties


def test_nested_scopes_and_generation_mode_restore():
    modules = [_block(vlm_qwen), _block(lm_qwen), _router(lm_gemma)]
    root = nn.Sequential(*modules)
    root.eval()
    with pytest.raises(RuntimeError, match = "cancel"):
        with fusion.fused_moe_router(root):
            classes = [type(m) for m in modules]
            with fusion.fused_moe_router(root):
                assert [type(m) for m in modules] == classes
            assert [type(m) for m in modules] == classes
            raise RuntimeError("cancel")
    natives = [vlm_qwen.Qwen3_5MoeSparseMoeBlock, lm_qwen.Qwen3NextSparseMoeBlock, lm_gemma.Router]
    assert [type(m) for m in modules] == natives
    assert all("_unsloth_router_scopes" not in m.__dict__ for m in modules)
    with generation_mode(root):
        assert not any(type(m) is native for m, native in zip(modules, natives))
    assert [type(m) for m in modules] == natives


def test_contended_scopes_leave_no_module_patched():
    # generate() wrappers enter this scope without the generation_mode lock, so two requests can race; without
    # _MOE_ROUTER_LOCK the patched class is stranded; a tiny switch interval exposes it promptly.
    block = _block(lm_qwen)
    base = type(block)
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    failures = []

    def worker():
        try:
            for _ in range(40):
                with fusion.fused_moe_router(block):
                    pass
        except BaseException as error:          # noqa: BLE001 -- reported, not swallowed
            failures.append(error)

    try:
        for _ in range(25):
            threads = [threading.Thread(target = worker) for _ in range(6)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout = 60)
            assert not failures, failures[0]
            assert type(block) is base, "a patched class outlived every scope that asked for it"
            assert "_unsloth_router_scopes" not in block.__dict__
    finally:
        sys.setswitchinterval(previous)


@pytest.mark.parametrize("native", [lm, vlm])
def test_pack_is_reused_until_a_projection_is_reassigned(native):
    model = _model(native)
    x, indices = _sample()
    with fused_moe_gate_up(model):
        previous = fusion._moe_gate_up_pack(model)
        mx.eval(expected := model(x, indices))
    for projection in (model.up_proj, model.gate_proj):
        with patch.object(previous, "project", wraps=previous.project) as project, fused_moe_gate_up(model):
            assert fusion._moe_gate_up_pack(model) is previous
            _equal(model(x, indices), expected)
        project.assert_called_once()
        old_scales = projection.scales
        projection.scales = old_scales * 2
        mx.eval(expected := model(x, indices))
        with fused_moe_gate_up(model):
            pack = fusion._moe_gate_up_pack(model)
            assert pack is not previous
            previous = pack
            _equal(model(x, indices), expected)
    key = id(model)
    del model
    assert key not in fusion._MOE_GATE_UP_PACKS


@pytest.mark.parametrize("native", [lm, vlm])
@pytest.mark.parametrize("fields", [("weight",), fusion._MOE_PROJECTION_FIELDS])
@pytest.mark.parametrize("scoped", [False, True])
def test_reloading_projection_arrays_releases_the_old_packed_buffers(native, fields, scoped):
    model = _model(native)
    with fused_moe_gate_up(model):
        pack = fusion._moe_gate_up_pack(model)
    with fused_moe_gate_up(model) if scoped else contextlib.nullcontext():
        weights = [(f"{proj}.{name}", getattr(getattr(model, proj), name) + 1)
                   for proj in ("gate_proj", "up_proj") for name in fields]
        mx.eval([arr for _, arr in weights])
        mx.synchronize()
        before_reload = mx.get_active_memory()
        model.load_weights(weights, strict=False)
    assert not pack.arrays
    assert before_reload - mx.get_active_memory() >= sum(arr.nbytes for _, arr in weights)


@pytest.mark.parametrize("native", [lm, vlm])
@pytest.mark.parametrize("copy_first", [False, True])
def test_a_copy_of_a_fused_switch_has_independent_scopes(native, copy_first):
    model = _model(native)
    x, indices = _sample()
    mx.eval(expected := model(x, indices))
    with fused_moe_gate_up(model):
        clone = copy(model)
        assert vars(clone) == vars(model) and fusion._moe_gate_up_pack(clone, active=False) is None
        _equal(clone(x, indices), expected)
    outer, inner = (clone, model) if copy_first else (model, clone)
    with fused_moe_gate_up(outer):
        pack = fusion._moe_gate_up_pack(outer)
        with fused_moe_gate_up(inner):
            inner_pack = fusion._moe_gate_up_pack(inner)
            assert inner_pack is not None and inner_pack is not pack
            _equal(inner(x, indices), expected)
        assert type(inner) is native.SwitchGLU and fusion._moe_gate_up_pack(inner) is None
        assert fusion._moe_gate_up_pack(outer) is pack
        _equal(outer(x, indices), expected)
    for switch in (model, clone):
        assert type(switch) is native.SwitchGLU and fusion._moe_gate_up_pack(switch) is None


def test_fused_moe_scope_skips_slotted_stand_ins():
    class StandIn:
        __slots__ = ()

        def __getattr__(self, name):
            raise AssertionError(name)

    stand_in, switch = StandIn(), _model(lm, dims=(64, 64))
    model = SimpleNamespace(named_modules=lambda: [("stand_in", stand_in), ("switch", switch)])
    with fused_moe_gate_up(model):
        assert type(stand_in) is StandIn and fusion._moe_gate_up_pack(stand_in, active=False) is None
        assert fusion._moe_gate_up_pack(switch) is not None


@_requires_tensor
@pytest.mark.parametrize("bits", [3, 4])
def test_scoped_moe_ffn_rejects_a_restored_packed_projection(monkeypatch, bits):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward as native
    from unsloth_zoo.mlx import repack
    block = (layer := _moe_layer(32)).mlp
    block.shared_expert.gate_proj = owner = stock = nn.QuantizedLinear(1536, 512, bits=bits, bias=False)
    stock.set_dtype(mx.bfloat16)
    layer.eval().freeze()
    weight = fusion.matmul.lane_pack(*(stock[f] for f in repack.STOCK_FIELDS), 64, bits=bits)
    if bits == 3:
        record = repack.RepackedRecordLinear(weight, mx.bfloat16, bits=bits)
        vars(record)["_repack_profile"] = repack.RepackProfile(*[repack._ROW_QMV] * 4)
        record._adopt_target(owner)
    else:
        block.shared_expert.gate_proj = owner = repack.RepackedLinear(weight, mx.bfloat16)
        owner._unsloth_lane_qmm, owner._unsloth_lane_verify_scopes = True, 1   # as Fast Verify's lane scope leaves it
    verifier = fusion._lane_verify_class(fusion._exact_verify_class(native, "qwen3_5", "scoped_layout"))()
    verifier._unsloth_lane_bindings = fusion._resolved_bindings(fusion._NAX_QMM_CONTRACT)
    x = mx.random.normal((1, 8, 1536)).astype(mx.bfloat16)
    monkeypatch.setattr(fusion, "_VERIFY_STATE", SimpleNamespace(lane = True, serving = True))
    monkeypatch.setattr(fusion, "_SCOPED_MOE_FFN_GRAPHS", {})
    with _routed_speculative(block), fused_moe_gate_up(block):
        select = lambda: fusion._scoped_moe_ffn(verifier, layer, x, tensor_norm=True)
        plan = select()
        for _ in range(2):
            _equal(plan(x, x), plan.finish(x, x))
        plan.graphs.clear()   # verdicts settled: the next call takes the module's graph
        _equal(plan(x, x), plan.finish(x, x))
        assert list(plan.graphs.values()) == [fusion._SCOPED_MOE_FFN_GRAPHS[plan._graph_key(x)]]
        owner._to_stock()
        assert not plan.matches(verifier, layer)
        # A changed norm layout builds afresh at once; an unchanged one declines the stale plan first.
        restored = select()
        assert restored is not plan
        restored = restored or select()
        _equal(restored(x, x), restored.finish(x, x))
        assert next(iter(restored.graphs.values())) is not next(iter(plan.graphs.values()))


@pytest.mark.parametrize("bits", [4, 5])
@pytest.mark.parametrize("rows", [2, 3, 8])
def test_short_rows_read_the_gate_up_pack_without_copying_bitwise_as_contiguous(bits, rows, monkeypatch):
    from mlx_vlm.models import fast_ops
    _skip_unless_gate_up_resolves(vlm_qwen)
    switch = _model(vlm, dims = (512, 64), quantization = (bits, "affine", 64), bias = False)
    x = (mx.random.normal((1, rows, 512)) * 0.5).astype(mx.bfloat16)
    indices = mx.array([[[(r * 3 + k * 5) % 8 for k in range(4)] for r in range(rows)]], mx.int32)
    upstream = getattr(fast_ops.exact_affine_switch_gate_up, "unsloth_upstream", fast_ops.exact_affine_switch_gate_up)
    launches, build = [], fusion._strided_gate_up_kernel

    def counted(*key):
        kernel = build(*key)
        return lambda **launch: launches.append(key) or kernel(**launch)

    monkeypatch.setattr(fusion, "_strided_gate_up_kernel", counted)

    def short_path(strided):
        want = upstream(switch, x, indices)   # unwrapped: mlx-vlm's contiguous kernel
        mx.eval(want)
        launches.clear()
        mx.synchronize()
        mx.reset_peak_memory()
        before = mx.get_active_memory()
        got = fast_ops.exact_affine_switch_gate_up(switch, x, indices)
        mx.eval(got)
        assert bool(launches) == strided, "the short path read the wrong weights"
        if strided:
            assert mx.get_peak_memory() - before < switch.up_proj.weight.nbytes, "the strided kernel copied the experts"
        for g, w in zip(got, want):
            _identical(g, w)

    with fused_moe_gate_up(switch):
        short_path(True)
    short_path(True)  # the projections keep the pack's views after the scope
    switch.up_proj.biases[:] = 0   # new storage, here broadcast, under the same view object
    short_path(False)
    with fused_moe_gate_up(switch):
        switch.up_proj.scales[:] = 0.01
        short_path(False)
    with fused_moe_gate_up(switch):
        scales = switch.gate_proj.scales
        scales[:] = mx.broadcast_to(scales[:, :1], scales.shape)   # contiguous within a row, not across rows
        short_path(False)
    with fused_moe_gate_up(switch):
        switch.up_proj.weight = mx.contiguous(switch.up_proj.weight)
        short_path(False)
    with fused_moe_gate_up(switch):
        switch.gate_proj = copy(switch.gate_proj)
        short_path(True)   # the arrays are still the pack's views
    with fused_moe_gate_up(switch):
        pass
    pack = fusion._MOE_GATE_UP_PACKS[id(switch)]
    kept, pack.gate = pack.gate, None   # midway through a close on another thread, views not yet cleared
    short_path(False)
    pack.gate = kept
    short_path(True)
    del switch.up_proj
    assert fast_ops.exact_affine_switch_gate_up(switch, x, indices) is None


def test_clearing_the_gate_up_kernel_cache_clears_the_strided_variants():
    from mlx_vlm.models import fast_ops
    _skip_unless_gate_up_resolves(vlm_qwen)
    switch = _model(vlm, dims = (512, 64), quantization = (4, "affine", 64), bias = False)
    with fused_moe_gate_up(switch):
        pass
    builder = fast_ops._affine_switch_gate_up_kernel
    key = (4, mx.bfloat16, 2, 512, 64, 4, 64)
    fusion._strided_gate_up_kernel(*key)
    builder.unsloth_upstream(*key)
    assert builder.__module__ == fast_ops.__name__   # the loader clears the caches it finds in fast_ops by module
    builder.cache_clear()
    assert fusion._strided_gate_up_kernel.cache_info().currsize == 0
    assert builder.unsloth_upstream.cache_info().currsize == 0


def _inkling_moe(monkeypatch):
    mx.random.seed(23)
    config = SimpleNamespace(num_experts_per_tok = 8, route_scale = 8.0, n_routed_experts = 128, hidden_size = 256,
                             intermediate_size = 32, mlp_gate_softcap = 10.0, mlp_up_softcap = 10.0)
    moe = vlm_inkling.SparseMoE(config)
    moe.gate_weight = mx.random.normal((128, 256)) * 0.05
    moe.e_score_correction_bias = mx.random.normal((128,)) * 0.01
    moe.eval()
    mx.eval(moe.parameters())
    monkeypatch.setattr(fusion, "_moe_router_class", functools.cache(fusion._moe_router_class.__wrapped__))
    launches, _ = _counting_route_topk(monkeypatch)
    return moe, launches


# A signature's first call compiles the launch and a kernel key's first compiled call checks it; both return stock.
_ROUTE_TOPK_WARM_CALLS = 2


def _warm_route_topk(*args):
    for _ in range(_ROUTE_TOPK_WARM_CALLS):
        fusion._route_topk(vlm_inkling._route, *args)


def _counting_route_topk(monkeypatch):
    """The shapes `_route_topk` served from its launch, and the keys first uses checked, which return stock."""
    launches, checked = [], []
    route_topk, first_use = fusion._route_topk, fusion._route_topk_first_use

    def checking(*args):
        checked.append(args[-1])
        return first_use(*args)

    def counting(route, x, *args):
        before = len(checked)
        routed = route_topk(route, x, *args)
        if routed is not None and len(checked) == before:
            launches.append(x.shape)
        return routed

    monkeypatch.setattr(fusion, "_route_topk_first_use", checking)
    monkeypatch.setattr(fusion, "_route_topk", counting)
    return launches, checked


def _route_case(case, rows, experts = 128, hidden = 2304):
    key = mx.random.key(rows)
    x = mx.random.normal((1, rows, hidden), key = key).astype(mx.bfloat16)
    w = mx.random.normal((experts, hidden), key = mx.random.key(1)) * 0.02
    b = mx.random.normal((experts,), key = mx.random.key(2)) * 0.01
    ids = mx.arange(experts)
    if case not in ("random", "ties", "zero_scores"):  # integer logits and quarter-step biases tie many keys
        x = mx.random.randint(-2, 3, x.shape, key = key).astype(mx.bfloat16)
        w = mx.random.randint(-1, 2, w.shape, key = mx.random.key(3)).astype(mx.float32) * 2 ** -8
        b = mx.random.randint(0, 3, b.shape, key = mx.random.key(4)).astype(mx.float32) * 0.25
    if case == "ties":  # equal gate rows in groups of 4 per 32 experts: each tie includes experts sharing a lane
        w = (ids % 32 // 4 - 3.5)[:, None] * w[:1]
        b = mx.zeros((experts,))
    elif case == "zero_scores":  # every sigmoid is 0, so each weight is 0 / (0 + 1e-20)
        x = mx.ones(x.shape, mx.bfloat16)
        w = -mx.ones(w.shape)
    elif case == "nan_bias":  # NaN keys sort last, so none is routed
        b = mx.where(ids % 7 == 0, float("nan"), b)
    elif case == "nan_routes":  # fewer finite keys than routes, so NaN keys are routed too
        b = mx.where(ids > 4, float("nan"), b)
    elif case == "nan_logits":
        x = mx.where(mx.arange(hidden) == 3, float("nan"), x).astype(mx.bfloat16)
    return x, w, b


@_requires_inkling
@pytest.mark.parametrize("case", ["random", "ties", "zero_scores", "nan_bias", "nan_routes", "nan_logits"])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 512, 2048])
def test_inkling_routing_reproduces_route_bitwise(case, rows, monkeypatch):
    launches, _ = _counting_route_topk(monkeypatch)
    shapes = [(128, 8, 8.0), (128, 3, 2.5)]
    if case in ("ties", "nan_bias", "nan_routes"):
        shapes += [(32, 1, 1.0), (256, 5, 3)]
    for experts, top_k, scale in shapes:
        x, w, b = _route_case(case, rows, experts)
        first = x[:, ::-1] if rows > 1 else -x
        for batch in (x, mx.concatenate([first, x])):  # x again on a second batch row
            expected = vlm_inkling._route(batch, w, b, top_k, scale)
            _warm_route_topk(batch, w, b, top_k, scale)
            launches.clear()
            routed = fusion._route_topk(vlm_inkling._route, batch, w, b, top_k, scale)
            assert launches == [batch.shape]
            for got, want in zip(routed, expected):
                _identical(got, want)


def _route_args(rows = 1):
    x, w, b = _route_case("random", rows, hidden = 64)
    return [x, w, b, 8, 8.0]


@_requires_inkling
def test_inkling_routing_checks_each_kernel_key_once(monkeypatch):
    launches, checked = _counting_route_topk(monkeypatch)
    route = vlm_inkling._route
    x, w, b, top_k, scale = _route_args(rows = 4)
    assert [fusion._route_topk(route, x, w, b, top_k, scale) is None for _ in range(3)] == [True, False, False]
    assert launches == [x.shape]
    assert fusion._ROUTE_TOPK_VERDICTS == {checked[0]: True}
    for changed, checks in (((x, w, b.astype(mx.bfloat16), top_k, scale), 1),
                            ((x, w, b, 7, scale), 1),
                            ((x, w[:64], b[:64], top_k, scale), 1),
                            ((x, w, b, top_k, float(2 ** 24)), 1),
                            ((x, w, b, top_k, 8), 0),  # the same FP32 scale bits as 8.0
                            ((x.astype(mx.float16), w, b, top_k, scale), 0)):  # the kernel never reads x
        checked.clear()
        _warm_route_topk(*changed)
        [_identical(got, want) for got, want in zip(fusion._route_topk(route, *changed), route(*changed), strict = True)]
        assert len(checked) == checks
    assert list(fusion._ROUTE_TOPK_VERDICTS.values()) == [True] * 5


@_requires_inkling
@pytest.mark.parametrize("failure", ["mismatch", "build", "other"])
def test_inkling_routing_failed_first_use_stays_stock(failure, monkeypatch):
    args = _route_args()
    expected = vlm_inkling._route(*args)
    graph, evaluate, _Unbuildable = fusion._route_topk_graph, mx.eval, type("_Unbuildable", (tuple,), {})

    def broken_graph(top_k, template):
        launch = graph(top_k, template)

        def broken(x, weight, bias):
            inds, weights = launch(x, weight, bias)
            return (inds, weights + 1) if failure == "mismatch" else _Unbuildable((inds, weights))

        return broken

    def failing_eval(*arrays):
        if arrays and isinstance(arrays[0], _Unbuildable):
            raise RuntimeError(fusion._FAILED_BUILD if failure == "build" else "[METAL] Command buffer execution failed")
        evaluate(*arrays)

    monkeypatch.setattr(fusion, "_route_topk_graph", broken_graph)
    monkeypatch.setattr(mx, "eval", failing_eval)
    assert fusion._route_topk(vlm_inkling._route, *args) is None  # the signature compiles
    if failure == "other":
        with pytest.raises(RuntimeError, match = "METAL"):
            fusion._route_topk(vlm_inkling._route, *args)
        return
    for got, want in zip(fusion._route_topk(vlm_inkling._route, *args), expected):
        _identical(got, want)
    assert list(fusion._ROUTE_TOPK_VERDICTS.values()) == [False]
    assert fusion._route_topk(vlm_inkling._route, *args) is None


# Admitted route scales lie in (0, 2**24] and are exact in FP32.
_REFUSED_SCALES = {"scale_bool": True, "scale_int_zero": 0, "scale_zero": 0.0, "scale_negative_zero": -0.0,
                   "scale_negative": -8.0, "scale_inexact": 0.1, "scale_nan": float("nan"), "scale_inf": float("inf"),
                   "scale_next_fp32_past_bound": float(2 ** 24 + 2), "scale_fp64_bits_of_8": 0x4020000000000000,
                   "scale_inexact_int": 2 ** 60 + 2 ** 36 + 1}


@_requires_inkling
@pytest.mark.parametrize("change", ["one_dim", "empty", "cpu", "experts", "no_experts", "top_k", "bias_shape",
                                    "int_input", "scoped_trace", "kill_switch", *_REFUSED_SCALES])
def test_inkling_routing_outside_its_domain_is_stock(change, monkeypatch):
    x, w, b, top_k, scale = args = _route_args()
    _warm_route_topk(*args)
    assert fusion._route_topk(vlm_inkling._route, *args) is not None
    _, checked = _counting_route_topk(monkeypatch)
    if change in _REFUSED_SCALES:
        scale = _REFUSED_SCALES[change]
    elif change == "one_dim":
        x = x[0, 0]
    elif change == "empty":
        x = x[:, :0]
    elif change == "experts":
        w, b = w[:48], b[:48]
    elif change == "no_experts":
        w, b = w[:0], b[:0]
    elif change == "top_k":
        top_k = 9
    elif change == "bias_shape":
        b = b[None]
    elif change == "int_input":
        x = x.astype(mx.int32)
    elif change == "cpu":
        monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    elif change == "scoped_trace":
        monkeypatch.setattr(fusion, "_SCOPED_MOE_TRACE", SimpleNamespace(get = lambda: True))
    elif change == "kill_switch":
        monkeypatch.setenv("UNSLOTH_MLX_FUSED_ROUTE_TOPK", "0")
    else:
        pytest.fail(f"unknown change {change!r}")
    for _ in range(_ROUTE_TOPK_WARM_CALLS + 1):
        assert fusion._route_topk(vlm_inkling._route, x, w, b, top_k, scale) is None
    assert not checked


@_requires_inkling
@pytest.mark.parametrize("transform", ["grad", "jvp", "vmap", "compile", "export"])
@pytest.mark.parametrize("verified", [True, False])
def test_inkling_routing_is_stock_under_transforms(transform, verified, tmp_path, monkeypatch):
    x, w, b, top_k, scale = _route_args(rows = 2)
    x = x.astype(mx.float32)
    route = vlm_inkling._route
    if verified:
        _warm_route_topk(x, w, b, top_k, scale)
        assert fusion._route_topk(route, x, w, b, top_k, scale) is not None
    else:  # the signature is compiled, so only the transform can retrace it
        mx.eval(fusion._route_topk_launch((w.shape[0], top_k, fusion._route_topk_scale(scale), b.dtype))(x, w, b))
    _, checked = _counting_route_topk(monkeypatch)
    taken = []

    def f(x):
        taken.append(fusion._route_topk(route, x, w, b, top_k, scale) is None)
        return route(x, w, b, top_k, scale)[1].sum() * x.sum()

    if transform == "grad":
        mx.eval(mx.grad(f)(x))
    elif transform == "jvp":
        mx.eval(mx.jvp(f, [x], [x]))
    elif transform == "vmap":
        mx.eval(mx.vmap(f)(x[None]))
    elif transform == "compile":
        mx.eval(mx.compile(f)(x))
    else:
        mx.export_function(str(tmp_path / "route.mlxfn"), f, x)
    assert taken == [True]
    assert not checked


@_requires_inkling
def test_inkling_moe_routes_in_one_launch_and_restores(monkeypatch):
    moe, launches = _inkling_moe(monkeypatch)
    xs = [mx.random.normal(shape).astype(mx.bfloat16) for shape in ((1, 1, 256), (2, 3, 256), (1, 70, 256))]
    expected = [moe(x) for x in xs]
    with fusion.fused_moe_router(moe):
        saved = moe.__call__
        with fusion.fused_moe_router(moe):
            assert type(moe)._unsloth_router_native is vlm_inkling.SparseMoE
            mx.eval([moe(x) for x in xs for _ in range(_ROUTE_TOPK_WARM_CALLS)])
            launches.clear()
            for x, out in zip(xs, expected):
                _identical(moe(x), out)
            assert launches == [x.shape for x in xs]
        assert type(moe) is not vlm_inkling.SparseMoE
    assert type(moe) is vlm_inkling.SparseMoE and "_unsloth_router_scopes" not in moe.__dict__
    launches.clear()
    _identical(saved(xs[0]), expected[0])  # a bound method saved in the scope runs stock after it
    assert not launches
    with fusion.fused_moe_router(moe):  # and the next scope patches the module again
        assert type(moe) is not vlm_inkling.SparseMoE
        installed = type("Installed", (type(moe),), {})
        moe.__class__ = installed
    assert type(moe) is installed  # a class the caller installed in the scope survives its exit
    assert id(moe) not in fusion._MOE_ROUTER_OWNERS


def _recording_call(self, *args, **kwargs):
    return tuple(id(a) for a in args), kwargs


def _top_one_code():
    # SparseMoE.__call__ routing one expert, compiled at its own file and lines, so its source reads unchanged
    native = vlm_inkling.SparseMoE.__call__
    source = textwrap.dedent(inspect.getsource(native)).replace("self.top_k,", "1,")
    module = compile("\n" * (native.__code__.co_firstlineno - 1) + source, native.__code__.co_filename, "exec")
    return next(code for code in module.co_consts if inspect.iscode(code))


@_requires_inkling
@pytest.mark.parametrize("change", ["kill_switch", "contract", "code_before_build"])
def test_inkling_moe_takes_the_stock_call_when_changed_before_the_scope(change, monkeypatch):
    moe, launches = _inkling_moe(monkeypatch)
    x = mx.random.normal((1, 2, 256)).astype(mx.bfloat16)
    if change == "kill_switch":
        monkeypatch.setenv("UNSLOTH_MLX_FUSED_ROUTE_TOPK", "0")
    elif change == "contract":
        monkeypatch.setitem(fusion._ROUTE_TOPK_CONTRACT, "mlx_vlm.models.inkling2.language", {"_route": "0" * 16})
    elif change == "code_before_build":
        monkeypatch.setattr(vlm_inkling.SparseMoE.__call__, "__code__", _top_one_code())
    else:
        pytest.fail(f"unknown change {change!r}")
    native = vlm_inkling.SparseMoE.__call__
    with fusion.fused_moe_router(moe):
        assert type(moe) is vlm_inkling.SparseMoE
        mx.eval([moe(x) for _ in range(_ROUTE_TOPK_WARM_CALLS)])
        with fusion.fused_moe_router(moe):
            launches.clear()
            _identical(moe(x), native(moe, x))
            assert not launches


@_requires_inkling
@pytest.mark.parametrize("change", ["training", "route_rebound", "static_rebound", "static_native", "code_replaced",
                                    "defaults", "copy", "restored"])
def test_inkling_moe_takes_the_stock_call_when_changed_in_the_scope(change, monkeypatch):
    moe, launches = _inkling_moe(monkeypatch)
    x = mx.random.normal((1, 2, 256)).astype(mx.bfloat16)
    native = vlm_inkling.SparseMoE.__call__
    with fusion.fused_moe_router(moe):
        assert type(moe) is not vlm_inkling.SparseMoE
        mx.eval([moe(x) for _ in range(_ROUTE_TOPK_WARM_CALLS)])
        launches.clear()
        _identical(moe(x), native(moe, x))  # unchanged, the call is fused
        assert launches == [x.shape]
        launches.clear()
        if change == "training":
            moe.train()
            with fusion.fused_moe_router(moe):
                _identical(moe(x), native(moe, x))
        elif change == "route_rebound":
            rebound = []
            recorded = functools.partial(lambda route, *args: rebound.append(args) or route(*args), vlm_inkling._route)
            monkeypatch.setattr(vlm_inkling, "_route", recorded)
            with fusion.fused_moe_router(moe):
                routed = moe(x)
                assert len(rebound) == 1  # the call ran the rebound `_route`, not the one the scope captured
                _identical(routed, native(moe, x))
        elif change == "static_rebound":  # stock passes no instance, so `self` is a caller's argument
            monkeypatch.setattr(vlm_inkling.SparseMoE, "__call__", staticmethod(_recording_call))
            with fusion.fused_moe_router(moe):
                assert moe(x) == ((), {})
                assert moe(self = x) == ((), {})
        elif change == "static_native":
            monkeypatch.setattr(vlm_inkling.SparseMoE, "__call__", staticmethod(native))
            with fusion.fused_moe_router(moe):
                with pytest.raises(TypeError):
                    moe(x)
        elif change == "code_replaced":
            monkeypatch.setattr(native, "__code__", _recording_call.__code__)
            with fusion.fused_moe_router(moe):
                assert moe(x) == ((id(x),), {})
                assert moe(x, speculative_verify = True) == ((id(x),), {"speculative_verify": True})
        elif change == "defaults":
            monkeypatch.setattr(native, "__defaults__", (True,))
            with fusion.fused_moe_router(moe):
                _identical(moe(x), native(moe, x))
        elif change == "copy":  # keeps the patched class and scope count, but no open scope patched it
            copied = copy(moe)
            with fusion.fused_moe_router(moe):
                _identical(copied(x), native(moe, x))
        elif change == "restored":  # the saved method, after its module is put back on its class in the scope
            saved = moe.__call__
            moe.__class__ = vlm_inkling.SparseMoE
            with fusion.fused_moe_router(moe):
                _identical(saved(x), native(moe, x))
        else:
            pytest.fail(f"unknown change {change!r}")
        assert not launches


@_requires_inkling
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("top_k", [1, 4, 8, 9, 16])
def test_inkling_combine_routes_reproduces_stock_bitwise(dtype, top_k):
    for rows, width in ((1, 63), (3, 256)):
        y = (mx.random.normal((1, rows, top_k, width), key = mx.random.key(top_k + rows)) * 3).astype(dtype)
        if top_k == 1:
            y = mx.where(mx.arange(width) == 1, mx.array(-0.0, dtype = dtype), y)
        w = mx.softmax(mx.random.normal((1, rows, top_k), key = mx.random.key(top_k + rows + 7)), axis = -1)
        expected = vlm_inkling._combine_routes(y, w)
        for _ in range(_ROUTE_TOPK_WARM_CALLS):
            fusion._combine_routes_fused(vlm_inkling._combine_routes, y, w)
        got = fusion._combine_routes_fused(vlm_inkling._combine_routes, y, w)
        assert got is not None
        _identical(got, expected)


@_requires_inkling
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("weight_dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("top_k", [1, 8, 9])
def test_inkling_combine_routes_low_precision_weights_bitwise(dtype, weight_dtype, top_k):
    y = (mx.random.normal((1, 3, top_k, 128), key = mx.random.key(top_k + 41)) * 3).astype(dtype)
    if top_k == 1:
        y = mx.where(mx.arange(128) == 1, mx.array(-0.0, dtype = dtype), y)
    w = mx.softmax(mx.random.normal((1, 3, top_k), key = mx.random.key(top_k + 53)), axis = -1).astype(weight_dtype)
    expected = vlm_inkling._combine_routes(y, w)
    for _ in range(_ROUTE_TOPK_WARM_CALLS):
        fusion._combine_routes_fused(vlm_inkling._combine_routes, y, w)
    got = fusion._combine_routes_fused(vlm_inkling._combine_routes, y, w)
    assert got is not None
    _identical(got, expected)


@_requires_inkling
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("top_k", [1, 8, 9])
def test_inkling_combine_routes_nonfinite_bitwise(dtype, top_k):
    y_ok = mx.ones((1, 4, top_k, 16), dtype = dtype)
    w_ok = mx.ones((1, 4, top_k), dtype = mx.float32) / top_k
    for _ in range(_ROUTE_TOPK_WARM_CALLS):
        fusion._combine_routes_fused(vlm_inkling._combine_routes, y_ok, w_ok)
    y_vals = [[[1.0] * 16 for _ in range(top_k)] for _ in range(4)]
    w_vals = [[0.5] * top_k for _ in range(4)]
    y_vals[0][0][0], y_vals[0][0][1], y_vals[0][0][2] = float("inf"), float("-inf"), float("nan")
    if top_k > 1:
        y_vals[0][0][3], y_vals[0][1][3] = float("inf"), float("-inf")
    w_vals[1][0] = float("inf")
    y_vals[1][0][0], y_vals[1][0][1], y_vals[1][0][2] = 2.0, -2.0, 0.0
    w_vals[2][0] = float("-inf")
    y_vals[2][0][0], y_vals[2][0][1], y_vals[2][0][2] = 2.0, -2.0, 0.0
    w_vals[3][0] = float("nan")
    if top_k > 1:
        w_vals[3][1] = 0.0
        y_vals[3][1][4], y_vals[3][1][5] = float("inf"), float("-inf")
    y = mx.array([y_vals], dtype = dtype)
    w = mx.array([w_vals], dtype = mx.float32)
    expected = vlm_inkling._combine_routes(y, w)
    got = fusion._combine_routes_fused(vlm_inkling._combine_routes, y, w)
    assert got is not None
    _identical(got, expected)


@_requires_inkling
def test_inkling_combine_routes_refuses_width_one_row_reduction():
    y_ok, w1 = mx.ones((1, 9, 1), dtype = mx.float32), mx.ones((1, 9), dtype = mx.float32)
    y1 = mx.array([[[2 ** 24], [-(2 ** 24)], [0], [0], [0], [0], [0], [0], [1]]], dtype = mx.float32)
    for _ in range(_ROUTE_TOPK_WARM_CALLS):
        fusion._combine_routes_fused(vlm_inkling._combine_routes, y_ok, w1)
    assert fusion._combine_routes_fused(vlm_inkling._combine_routes, y1, w1) is None
    _identical(vlm_inkling._combine_routes(y1, w1), mx.array([[1.0]], dtype = mx.float32))


@_requires_inkling
def test_inkling_combine_routes_rejects_int_dtype_cpu_and_kill_switch(monkeypatch):
    y = mx.random.normal((1, 2, 8, 64), key = mx.random.key(1)).astype(mx.float32)
    w = mx.softmax(mx.random.normal((1, 2, 8), key = mx.random.key(2)), axis = -1)
    for _ in range(_ROUTE_TOPK_WARM_CALLS):
        fusion._combine_routes_fused(vlm_inkling._combine_routes, y, w)
    assert fusion._combine_routes_fused(vlm_inkling._combine_routes, y, w) is not None
    y_int = y.astype(mx.int32)
    for _ in range(_ROUTE_TOPK_WARM_CALLS + 1):
        assert fusion._combine_routes_fused(vlm_inkling._combine_routes, y_int, w) is None
    with monkeypatch.context() as cpu_ctx:
        cpu_ctx.setattr(mx, "default_device", lambda: mx.cpu)
        assert fusion._combine_routes_fused(vlm_inkling._combine_routes, y, w) is None
    monkeypatch.setenv("UNSLOTH_MLX_FUSED_COMBINE_ROUTES", "0")
    assert fusion._combine_routes_fused(vlm_inkling._combine_routes, y, w) is None


@_requires_inkling
def test_inkling_combine_routes_caches_mismatch_verdict(monkeypatch):
    y_bad = mx.random.normal((1, 2, 8, 66), key = mx.random.key(3)).astype(mx.float32)
    w = mx.softmax(mx.random.normal((1, 2, 8), key = mx.random.key(2)), axis = -1)
    expected_bad = vlm_inkling._combine_routes(y_bad, w)
    bad_key = (mx.float32, w.dtype, 8, 66)
    with monkeypatch.context() as bad_ctx:
        bad_ctx.setattr(fusion, "_COMBINE_ROUTES_VERDICTS", {})
        bad_ctx.setattr(fusion, "_combine_routes_launch", lambda k: (lambda a, b: expected_bad + 1.0))
        _identical(fusion._combine_routes_fused(vlm_inkling._combine_routes, y_bad, w), expected_bad)
        assert fusion._COMBINE_ROUTES_VERDICTS.get(bad_key) is False
        assert fusion._combine_routes_fused(vlm_inkling._combine_routes, y_bad, w) is None


@_requires_inkling
@pytest.mark.parametrize("transform", ["grad", "jvp", "vmap", "compile", "export"])
def test_inkling_combine_routes_transforms(transform, tmp_path):
    y = mx.random.normal((1, 2, 8, 64), key = mx.random.key(1)).astype(mx.float32)
    w = mx.softmax(mx.random.normal((1, 2, 8), key = mx.random.key(2)), axis = -1)
    for _ in range(_ROUTE_TOPK_WARM_CALLS):
        fusion._combine_routes_fused(vlm_inkling._combine_routes, y, w)
    assert fusion._combine_routes_fused(vlm_inkling._combine_routes, y, w) is not None
    taken = []

    def fn(inp):
        taken.append(fusion._combine_routes_fused(vlm_inkling._combine_routes, inp, w) is None)
        return vlm_inkling._combine_routes(inp, w).sum()

    if transform == "grad":
        mx.eval(mx.grad(fn)(y))
    elif transform == "jvp":
        mx.eval(mx.jvp(fn, [y], [y]))
    elif transform == "vmap":
        mx.eval(mx.vmap(fn)(y[None]))
    elif transform == "compile":
        mx.eval(mx.compile(fn)(y))
    else:
        mx.export_function(str(tmp_path / "combine.mlxfn"), fn, y)
    assert taken == [True]


@_requires_inkling
def test_inkling_combine_routes_in_moe_scope(monkeypatch):
    moe, _ = _inkling_moe(monkeypatch)
    x = mx.random.normal((1, 2, 256), key = mx.random.key(9)).astype(mx.bfloat16)
    expected = moe(x)
    called, orig_fused, orig_combine = [], fusion._combine_routes_fused, vlm_inkling._combine_routes
    def track(*a):
        out = orig_fused(*a)
        if out is not None: called.append(a[1].shape)
        return out
    monkeypatch.setattr(fusion, "_combine_routes_fused", track)
    with fusion.fused_moe_router(moe):
        for _ in range(_ROUTE_TOPK_WARM_CALLS + 1):
            _identical(moe(x), expected)
        assert called
        rebound = []
        with monkeypatch.context() as rebind_ctx:
            rebind_ctx.setattr(vlm_inkling, "_combine_routes", lambda out, w: rebound.append(out.shape) or orig_combine(out, w))
            called.clear()
            _identical(moe(x), expected)
            assert len(rebound) == 1 and not called
    with monkeypatch.context() as bad_contract:
        bad_contract.setitem(fusion._COMBINE_ROUTES_CONTRACT, "mlx_vlm.models.inkling2.language", {"_combine_routes": "0000000000000000"})
        fusion._moe_router_class.cache_clear()
        called.clear()
        try:
            with fusion.fused_moe_router(moe):
                _identical(moe(x), expected)
                assert not called
        finally:
            fusion._moe_router_class.cache_clear()


@_requires_inkling
def test_inkling_combine_routes_in_speculative_verify(monkeypatch):
    ge = pytest.importorskip("mlx_vlm.models.inkling2.grouped_experts")
    moe, _ = _inkling_moe(monkeypatch)
    moe.switch_mlp.set_dtype(mx.bfloat16)
    nn.quantize(moe.switch_mlp, bits = 4, group_size = 16, mode = "nvfp4")
    moe.eval()
    moe.freeze()
    mx.eval(moe.parameters())
    x = mx.random.normal((1, 4, 256), key = mx.random.key(19)).astype(mx.bfloat16)
    expected = moe(x, speculative_verify = True)
    grouped_hits, called, orig_grouped, orig_fused = [], [], ge.grouped_expert_projections, fusion._combine_routes_fused

    def track_grouped(mlp, inp, inds):
        out = orig_grouped(mlp, inp, inds)
        grouped_hits.append(out is not None)
        return out

    def track_fused(*a):
        out = orig_fused(*a)
        if out is not None:
            called.append(a[1].shape)
        return out

    monkeypatch.setattr(ge, "grouped_expert_projections", track_grouped)
    monkeypatch.setattr(fusion, "_combine_routes_fused", track_fused)
    with fusion.fused_moe_router(moe):
        for _ in range(_ROUTE_TOPK_WARM_CALLS + 1):
            _identical(moe(x, speculative_verify = True), expected)
        assert grouped_hits and all(grouped_hits) and called


@_requires_inkling
def test_inkling_combine_routes_shapeless_compile_on_moe_declines(monkeypatch):
    moe, _ = _inkling_moe(monkeypatch)
    x2 = mx.random.normal((1, 2, 256), key = mx.random.key(29)).astype(mx.bfloat16)
    x3 = mx.random.normal((1, 3, 256), key = mx.random.key(31)).astype(mx.bfloat16)
    results, orig_fused = [], fusion._combine_routes_fused

    def track(*a):
        out = orig_fused(*a)
        results.append(out is not None)
        return out

    monkeypatch.setattr(fusion, "_combine_routes_fused", track)
    with fusion.fused_moe_router(moe):
        for _ in range(_ROUTE_TOPK_WARM_CALLS + 1):
            mx.eval(moe(x2))
        assert results[-1] is True
        # Stock `_route` and `SwitchGLU` use shape-dependent slices, so swap in shapeless stubs to reach `fused_combine`.
        w_proj = mx.random.normal((256, moe.top_k), key = mx.random.key(37)).astype(mx.float32) * 0.05
        ones = mx.ones((1, 1, moe.top_k, 1), mx.bfloat16)
        mx.eval(w_proj, ones)
        monkeypatch.setattr(vlm_inkling, "_route", lambda inp, *a: (None, mx.softmax(inp.astype(mx.float32) @ w_proj, axis = -1)))
        monkeypatch.setattr(moe, "switch_mlp", lambda inp, inds: inp[..., None, :] * ones)
        exp2, exp3 = vlm_inkling.SparseMoE.__call__(moe, x2), vlm_inkling.SparseMoE.__call__(moe, x3)
        results.clear()
        compiled = mx.compile(lambda inp: moe(inp), shapeless = True)
        _identical(compiled(x2), exp2)
        _identical(compiled(x3), exp3)
        assert results == [False]


@_requires_inkling
@pytest.mark.parametrize("scale_name", [None, "weight_global_scale"])
def test_inkling_verify_takes_the_expert_order_from_the_routing_launch(scale_name, monkeypatch):
    from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear
    moe, _ = _inkling_moe(monkeypatch)
    for name in ("gate_proj", "up_proj", "down_proj"):  # NVFP4 experts, which stock groups in 2-8-row verifies
        proj = getattr(moe.switch_mlp, name).to_quantized(16, 4, "nvfp4")
        scale = mx.random.uniform(0.5, 2.0, (128,), key = mx.random.key(5))
        setattr(moe.switch_mlp, name, ScaledQuantizedSwitchLinear(proj, scale, scale_name) if scale_name else proj)
    mx.eval(moe.parameters())
    sorts, argsort, grouped, project = [], mx.argsort, [], fusion._grouped_projections
    monkeypatch.setattr(mx, "argsort", lambda *a, **k: sorts.append(a[0].shape) or argsort(*a, **k))
    monkeypatch.setattr(fusion, "_grouped_projections", lambda *a: grouped.append(project(*a) is not None) or project(*a))
    base = mx.random.normal((1, 4, 256), key = mx.random.key(6))
    # Repeated rows share their experts, so ties in the expert order span tokens.
    xs = [base[:, mx.arange(rows) // 2].astype(mx.bfloat16) for rows in range(2, 10)]
    # Never grouped: a batch of two (first, so its routing cannot reuse a 4-row verdict), 9 rows, FP32.
    xs = [mx.concatenate([xs[2], xs[2][:, ::-1]])] + xs + [base]
    expected, stock_sorts = [], []
    for x in xs:
        sorts.clear()
        expected.append(moe(x, speculative_verify = True))
        stock_sorts.append(len(sorts))
    with fusion.fused_moe_router(moe):
        for x, want, stock in zip(xs, expected, stock_sorts):
            for _ in range(_ROUTE_TOPK_WARM_CALLS):
                moe(x, speculative_verify = True)
            sorts.clear(), grouped.clear()
            _identical(moe(x, speculative_verify = True), want)
            assert grouped == ([True] if x.dtype == mx.bfloat16 and x.shape[0] == 1 and x.shape[1] <= 8 else [])
            assert len(sorts) == stock - (grouped == [True])  # only the grouping's argsort is gone
        assert all(fusion._ROUTE_TOPK_VERDICTS.values()) and len(fusion._ROUTE_TOPK_VERDICTS) == 8
        # Routing the grouped call never reads keeps the plain launch: no verify, or experts stock does not group.
        monkeypatch.setattr(fusion, "_ROUTE_TOPK_VERDICTS", {})
        plain, _ = _inkling_moe(monkeypatch)
        with fusion.fused_moe_router(plain):
            for _ in range(_ROUTE_TOPK_WARM_CALLS + 1):
                mx.eval(moe(xs[4]), plain(xs[4], speculative_verify = True))
        assert list(fusion._ROUTE_TOPK_VERDICTS) == [(128, 8, fusion._route_topk_scale(8.0), mx.float32)]
        graph = fusion._route_topk_graph  # a grouping that differs from stock's fails its first use

        def shifted_rows(*key):
            launch = graph(*key)
            return lambda *a: (lambda r: (*r[:3], r[3] + 1, *r[4:]) if len(r) > 2 else r)(launch(*a))

        monkeypatch.setattr(fusion, "_ROUTE_TOPK_VERDICTS", {})
        monkeypatch.setattr(fusion, "_ROUTE_TOPK_LAUNCHES", {})
        monkeypatch.setattr(fusion, "_route_topk_graph", shifted_rows)
        for _ in range(_ROUTE_TOPK_WARM_CALLS + 1):
            _identical(moe(xs[2], speculative_verify = True), expected[2])
        assert list(fusion._ROUTE_TOPK_VERDICTS.values()) == [False]
        monkeypatch.setattr(fusion, "_ROUTE_TOPK_VERDICTS", {})  # as does one returning only a matching prefix
        monkeypatch.setattr(fusion, "_ROUTE_TOPK_LAUNCHES", {})
        monkeypatch.setattr(fusion, "_route_topk_graph", lambda *key: (lambda launch: lambda *a: launch(*a)[:5])(graph(*key)))
        for _ in range(_ROUTE_TOPK_WARM_CALLS + 1):
            _identical(moe(xs[2], speculative_verify = True), expected[2])
        assert list(fusion._ROUTE_TOPK_VERDICTS.values()) == [False]


def _inkling_nvfp4_moe(monkeypatch):
    moe, _ = _inkling_moe(monkeypatch)
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(moe.switch_mlp, name, getattr(moe.switch_mlp, name).to_quantized(16, 4, "nvfp4"))
    mx.eval(moe.parameters())
    return moe


@_requires_inkling
@pytest.mark.parametrize("top_k", [1, 3, 8])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
def test_inkling_grouped_routing_reproduces_stock_grouping(top_k, dtype):
    for rows in (2, 5, 8):
        x, w, b = _route_case("random", rows)
        w, b = w.astype(dtype), b.astype(dtype)
        hot = mx.arange(2304) == mx.arange(rows)[:, None]
        cases = [x, x[:, mx.arange(rows) // 2],  # ties across tokens; then every route distinct: row r takes r*K..r*K+K-1
                 (hot * 4)[None].astype(mx.bfloat16)]
        distinct_w = ((mx.arange(128) // top_k)[:, None] == mx.arange(2304)).astype(dtype)
        for i, case in enumerate(cases):  # the verdict is checked on the first case only
            weight = distinct_w if i == 2 else w
            for _ in range(_ROUTE_TOPK_WARM_CALLS if i == 0 else 0):
                fusion._route_topk(vlm_inkling._route, case, weight, b, top_k, 8.0, True)
            stock = vlm_inkling._route(case, weight, b, top_k, 8.0)
            flat = stock[0].reshape(-1)
            order = mx.argsort(flat)
            want = (*stock, flat[order], order // top_k, mx.arange(flat.size, dtype = order.dtype), order)
            got = fusion._route_topk(vlm_inkling._route, case, weight, b, top_k, 8.0, True)
            assert got is not None and len(got) == 6
            [_identical(g, e) for g, e in zip(got, want)]
            if i == 2:
                assert len(set(flat.tolist())) == flat.size


@_requires_inkling
def test_inkling_verify_grouping_requires_the_pinned_grouped_experts_body(monkeypatch):
    moe = _inkling_nvfp4_moe(monkeypatch)
    x = mx.random.normal((1, 4, 256), key = mx.random.key(8)).astype(mx.bfloat16)
    expected = moe(x, speculative_verify = True)
    # A changed upstream body compiles to code objects from its own file, so only the fingerprint can refuse it.
    monkeypatch.setitem(fusion._GROUPED_EXPERTS_CONTRACT, "mlx_vlm.models.inkling2.grouped_experts",
                        {"grouped_expert_projections": "0" * 16})
    grouped, project = [], fusion._grouped_projections
    monkeypatch.setattr(fusion, "_grouped_projections", lambda *a: grouped.append(a) or project(*a))
    with fusion.fused_moe_router(moe):
        for _ in range(_ROUTE_TOPK_WARM_CALLS + 1):
            _identical(moe(x, speculative_verify = True), expected)
    assert not grouped and fusion._ROUTE_TOPK_VERDICTS and all(len(k) == 4 for k in fusion._ROUTE_TOPK_VERDICTS)


@pytest.fixture(autouse = True)
def _fresh_verify_experts_state(monkeypatch):
    monkeypatch.setattr(fusion, "_VERIFY_EXPERTS_VERDICTS", {})
    monkeypatch.setattr(fusion, "_VERIFY_EXPERTS_SCALES", {})


def _inkling_quant_moe(monkeypatch, fmt, dims = (256, 128), experts = 32, scalar_scale = False, top_k = 8,
                       scale_dtype = mx.bfloat16, mirror_k = 0):
    mode, bits, gs, scale_name = fmt
    from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear
    hidden, inter = dims
    moe = vlm_inkling.SparseMoE(SimpleNamespace(
        hidden_size = hidden, intermediate_size = inter, n_routed_experts = experts,
        num_experts_per_tok = top_k, route_scale = 8.0, mlp_gate_softcap = 4.0, mlp_up_softcap = 25.0))
    moe.gate_weight = mx.random.normal((experts, hidden), key = mx.random.key(7)) * 0.02
    moe.e_score_correction_bias = mx.concatenate([
        mx.array([6.0, 4.5, 3.0, 2.0, 1.2, 0.8][:min(6, experts)], mx.float32),
        mx.random.normal((max(0, experts - 6),), key = mx.random.key(8)) * 0.4])
    moe.switch_mlp.set_dtype(scale_dtype)
    for i, name in enumerate(("gate_proj", "up_proj", "down_proj")):
        proj = getattr(moe.switch_mlp, name).to_quantized(gs, bits, mode)
        if mirror_k and proj.input_dims >= 2 * mirror_k:
            reps, wt, st = proj.input_dims // mirror_k, mirror_k * bits // 32, mirror_k // gs
            proj.weight, proj.scales = mx.tile(proj.weight[..., :wt], (1, 1, reps)), mx.tile(proj.scales[..., :st], (1, 1, reps))
            if "biases" in proj:
                proj.biases = mx.tile(proj.biases[..., :st], (1, 1, reps))
        if scale_name is not None:
            scale = mx.random.uniform(0.5, 2.0, (1,) if scalar_scale else (experts,), key = mx.random.key(11 + i))
            proj = ScaledQuantizedSwitchLinear(proj, scale, scale_name)
        setattr(moe.switch_mlp, name, proj)
    moe.eval(), moe.freeze(), mx.eval(moe.parameters())
    return moe


@_requires_inkling
@pytest.mark.parametrize("top_k", [1, 8])
def test_inkling_route_runs_pack_longest_first_and_zero_tail(top_k, monkeypatch):
    for rows in (2, 5, 8):
        x, w, b = _route_case("random", rows)
        x_dup = x[:, mx.arange(rows) // 2]
        for _ in range(_ROUTE_TOPK_WARM_CALLS):
            fusion._route_topk(vlm_inkling._route, x_dup, w, b, top_k, 8.0, fusion._ROUTE_GROUP_RUNS)
        got = fusion._route_topk(vlm_inkling._route, x_dup, w, b, top_k, 8.0, fusion._ROUTE_GROUP_RUNS)
        assert got is not None and len(got) == 7
        routes = rows * top_k
        _identical(got[6], fusion._pack_route_runs(got[2], routes))
        packed = got[6].tolist()
        u = packed[routes]
        assert 1 <= u <= routes and all(v == 0 for v in packed[u:routes])
        counts, starts = [(v >> 24) & 0xFF for v in packed[:u]], [(v >> 16) & 0xFF for v in packed[:u]]
        assert counts == sorted(counts, reverse = True) and sum(counts) == routes
        assert all(counts[i] > counts[i + 1] or starts[i] < starts[i + 1] for i in range(u - 1))
    graph = fusion._route_topk_graph
    monkeypatch.setattr(fusion, "_ROUTE_TOPK_VERDICTS", {})
    monkeypatch.setattr(fusion, "_ROUTE_TOPK_LAUNCHES", {})
    monkeypatch.setattr(fusion, "_route_topk_graph", lambda *k: (
        lambda fn: lambda *a: (r := fn(*a), (*r[:6], r[6].at[int(r[6][-1].item()) - 1].add(mx.array(1, mx.uint32))))[1])(graph(*k)))
    x, w, b = _route_case("random", 4)
    for _ in range(_ROUTE_TOPK_WARM_CALLS + 1):
        fusion._route_topk(vlm_inkling._route, x, w, b, top_k, 8.0, fusion._ROUTE_GROUP_RUNS)
    assert list(fusion._ROUTE_TOPK_VERDICTS.values()) == [False]


@_requires_inkling
@pytest.mark.parametrize("fmt,dims,packed,top_k", [
    (("nvfp4", 4, 16, None), (512, 256), True, 8),
    (("nvfp4", 4, 16, "weight_global_scale"), (768, 384), False, 8),
    (("nvfp4", 4, 16, "global_scale"), (512, 256), False, 8),
    (("nvfp4", 4, 16, "weight_global_scale"), (1024, 512), False, 8),
    (("affine", 4, 64, None), (768, 384), False, 8),
    (("affine", 4, 64, None), (512, 256), True, 8),
    (("affine", 8, 64, None), (768, 384), False, 8),
    (("affine", 8, 64, None), (384, 256), True, 8),
    (("affine", 4, 64, None), (256, 128), False, 1),
])
def test_inkling_verify_experts_bitwise_formats(fmt, dims, packed, top_k, monkeypatch):
    import numpy as np
    moe, hidden = _inkling_quant_moe(monkeypatch, fmt, dims, top_k = top_k), dims[0]
    pos = mx.arange(8 * hidden + 1, dtype = mx.float32)
    flat = (mx.sin(pos * 1.13) * mx.where((pos.astype(mx.int32) % 5) == 0, 24.0, 0.5)).astype(mx.bfloat16)
    unaligned, aligned = flat[1:].reshape(1, 8, hidden), mx.contiguous(flat[:-1].reshape(1, 8, hidden))
    mx.eval(flat, aligned)
    assert np.asarray(unaligned.view(mx.uint16)).ctypes.data % 16 != 0 and np.asarray(aligned.view(mx.uint16)).ctypes.data % 16 == 0
    xs = [unaligned[:, :4], aligned[:, :5], unaligned[:, :6], aligned[:, :7], unaligned]
    if top_k == 8:
        inds8 = vlm_inkling._route(unaligned, moe.gate_weight, moe.e_score_correction_bias, top_k, moe.route_scale)[0]
        exps8 = mx.sort(inds8.reshape(-1))
        mx.eval(inds8, exps8)
        r8 = fusion._pack_route_runs(exps8, inds8.size).tolist()
        counts8 = [(v >> 24) & 0xFF for v in r8[:r8[-1]]]
        assert max(counts8) >= 6 and len(set(counts8)) >= 3
    with (fusion.fused_moe_gate_up(moe) if packed else contextlib.nullcontext(moe)):
        if packed:
            assert type(moe.switch_mlp).__name__ != "SwitchGLU"
        expected = [moe(x, speculative_verify = True) for x in xs]
        mx.eval(expected)
        hits, orig_run = [], fusion._run_verify_experts
        def track_run(*a):
            out = orig_run(*a)
            assert out is not None
            hits.append((a[2].shape[1], int(a[4][1].size), int(a[4][4].size)))
            return out
        monkeypatch.setattr(fusion, "_run_verify_experts", track_run)
        with fusion.fused_moe_router(moe):
            for x, want in zip(xs, expected):
                spec_shape = (x.shape[1], x.shape[1] * top_k, x.shape[1] * top_k + 1)
                hits.clear()
                for _ in range(_ROUTE_TOPK_WARM_CALLS):
                    mx.eval(moe(x, speculative_verify = True))
                assert all(h == spec_shape for h in hits)
                hits.clear()
                _identical(moe(x, speculative_verify = True), want)
                assert hits == [spec_shape]
    want_keys = 4 if top_k == 1 else 2
    assert len(fusion._VERIFY_EXPERTS_VERDICTS) == want_keys and all(fusion._VERIFY_EXPERTS_VERDICTS.values())
    if packed and fmt[0] == "nvfp4":
        want_unpacked = moe(xs[0], speculative_verify = True)
        mx.eval(want_unpacked)
        hits.clear()
        with fusion.fused_moe_router(moe):
            for _ in range(_ROUTE_TOPK_WARM_CALLS + 1):
                _identical(moe(xs[0], speculative_verify = True), want_unpacked)
        assert hits and len(fusion._VERIFY_EXPERTS_VERDICTS) == want_keys + 1 and all(fusion._VERIFY_EXPERTS_VERDICTS.values())


@_requires_inkling
@pytest.mark.parametrize("fmt", [("nvfp4", 4, 16, "weight_global_scale"), ("affine", 4, 64, None)])
def test_inkling_verify_experts_summation_order_exact(fmt, monkeypatch):
    moe = _inkling_quant_moe(monkeypatch, fmt, (2048, 512), experts = 32, mirror_k = 512)
    if fmt[0] == "nvfp4":
        for name in ("gate_proj", "up_proj", "down_proj"):
            p = getattr(moe.switch_mlp, name)
            st = mx.random.randint(57, 72, (*p.scales.shape[:2], min(32, p.scales.shape[2])), key = mx.random.key(99)).astype(mx.uint8)
            p.scales = mx.tile(st, (1, 1, p.scales.shape[2] // st.shape[2]))
    pos = mx.arange(2048, dtype = mx.int32)
    sign, sub = mx.where(((pos // 512) % 2) == 0, 1.0, -1.0), pos % 16
    big = mx.where(sub == 0, 16384.0 * sign, mx.where(sub == 4, -16384.0 * sign, mx.sin(pos.astype(mx.float32) * 1.73) * 0.04))
    x = mx.stack([big, big * 0.75 + 0.01, big * -0.5 + 0.02, big * 1.25 - 0.01])[None].astype(mx.bfloat16)
    want = moe(x, speculative_verify = True)
    mx.eval(x, want)
    hits, orig_run = [], fusion._run_verify_experts
    monkeypatch.setattr(fusion, "_run_verify_experts", lambda *a: (r := orig_run(*a)) is not None and hits.append(True) or r)
    with fusion.fused_moe_router(moe):
        for _ in range(_ROUTE_TOPK_WARM_CALLS):
            mx.eval(moe(x, speculative_verify = True))
        hits.clear()
        _identical(moe(x, speculative_verify = True), want)
    assert hits and list(fusion._VERIFY_EXPERTS_VERDICTS.values()) == [True]


@_requires_inkling
def test_inkling_verify_experts_scale_cache_tracks_updates(monkeypatch):
    ge = pytest.importorskip("mlx_vlm.models.inkling2.grouped_experts")
    moe = _inkling_quant_moe(monkeypatch, ("nvfp4", 4, 16, "weight_global_scale"), (256, 128), experts = 64, scalar_scale = True)
    x = mx.random.normal((1, 4, 256), key = mx.random.key(41)).astype(mx.bfloat16)
    hits, orig_run = [], fusion._run_verify_experts
    monkeypatch.setattr(fusion, "_run_verify_experts", lambda *a: (r := orig_run(*a)) is not None and hits.append(True) or r)
    with fusion.fused_moe_router(moe):
        for _ in range(_ROUTE_TOPK_WARM_CALLS + 1):
            mx.eval(moe(x, speculative_verify = True))
        _, cached = fusion._verify_experts_scale(ge, moe.switch_mlp.up_proj)
        assert fusion._verify_experts_scale(ge, moe.switch_mlp.up_proj)[1] is cached
        moe.switch_mlp.up_proj.weight_global_scale[0] = 3.25
        mx.eval(moe.switch_mlp.up_proj.weight_global_scale)
        hits.clear()
        got_inplace = moe(x, speculative_verify = True)
        assert hits == [True] and fusion._verify_experts_scale(ge, moe.switch_mlp.up_proj)[1] is not cached
        _identical(got_inplace, vlm_inkling.SparseMoE.__call__(moe, x, speculative_verify = True))
        moe.switch_mlp.down_proj.weight_global_scale = mx.full((64,), 1.75, mx.float32)
        mx.eval(moe.switch_mlp.down_proj.weight_global_scale)
        hits.clear()
        got_rebound = moe(x, speculative_verify = True)
        assert hits == [True]
    _identical(got_rebound, moe(x, speculative_verify = True))


@_requires_inkling
@pytest.mark.parametrize("reason", [
    "mxfp4", "affine_gs32", "affine_2bit", "affine_f16_scales", "affine_f32_scales", "fp32_x", "rows_below_min",
    "bias", "non_packed", "kill_switch", "training", "bad_act", "builtin_act", "rebound_act", "traced_inputs",
])
def test_inkling_verify_experts_fallbacks(reason, monkeypatch):
    fmts = {"mxfp4": ("mxfp4", 4, 32, None), "affine_gs32": ("affine", 4, 32, None), "affine_2bit": ("affine", 2, 64, None),
            "kill_switch": ("nvfp4", 4, 16, "weight_global_scale"), "rows_below_min": ("nvfp4", 4, 16, "weight_global_scale")}
    sdtypes = {"affine_f16_scales": mx.float16, "affine_f32_scales": mx.float32}
    moe = _inkling_quant_moe(monkeypatch, fmts.get(reason, ("affine", 4, 64, None)), (256, 128), scale_dtype = sdtypes.get(reason, mx.bfloat16))
    if reason == "kill_switch":
        monkeypatch.setenv("UNSLOTH_MLX_FUSED_VERIFY_EXPERTS", "0")
    elif reason == "bias":
        moe.switch_mlp.up_proj.bias = mx.zeros((32, 128), mx.bfloat16)
    elif reason == "non_packed":
        w = moe.switch_mlp.up_proj.weight
        moe.switch_mlp.up_proj.weight = mx.concatenate([w, w], axis = 1)[:, ::2, :]
    elif reason == "bad_act":
        orig_act = moe.switch_mlp.activation
        fn = lambda u, g: orig_act(u, g) - mx.mean(u, axis = -2, keepdims = True)
        fn.limit = mx.zeros((4,))
        moe.switch_mlp.activation = fn
    elif reason == "builtin_act":
        moe.switch_mlp.activation = mx.multiply
    elif reason == "rebound_act":
        orig_sw = vlm_inkling._softcapped_swiglu
        monkeypatch.setattr(vlm_inkling, "_softcapped_swiglu", lambda u, g, gc, uc: orig_sw(u, g, gc, uc) - mx.mean(u, axis = -2, keepdims = True))
    x = mx.random.normal((1, 3 if reason == "rows_below_min" else 4, 256), key = mx.random.key(51)).astype(mx.float32 if reason == "fp32_x" else mx.bfloat16)
    if reason == "traced_inputs":
        ge = pytest.importorskip("mlx_vlm.models.inkling2.grouped_experts")
        x_s = (x * mx.array(0.05, mx.bfloat16)).astype(mx.bfloat16)
        inds = vlm_inkling._route(x_s, moe.gate_weight, moe.e_score_correction_bias, moe.top_k, moe.route_scale)[0]
        flat = inds.reshape(-1)
        order = mx.argsort(flat)
        exps = flat[order]
        mx.eval(x_s, inds, exps, order)
        grp = (exps, order // moe.top_k, mx.arange(flat.size, dtype = order.dtype), order, fusion._pack_route_runs(exps, flat.size))
        mx.eval(grp)
        for _ in range(2):
            assert (w := fusion._verify_experts_fused(ge, moe.switch_mlp, x_s, inds, grp)) is not None
            mx.eval(w)
        assert list(fusion._VERIFY_EXPERTS_VERDICTS.values()) == [True]
        seen, orig_scales = [], moe.switch_mlp.up_proj.scales
        def direct_loss(inp):
            out = fusion._verify_experts_fused(ge, moe.switch_mlp, inp, inds, grp)
            seen.append(out is None)
            return (moe.switch_mlp(inp, inds) if out is None else out).astype(mx.float32).sum()
        wv, wg = mx.vjp(lambda inp: moe.switch_mlp(inp, inds).astype(mx.float32).sum(), [x_s], [mx.array(1.0, mx.float32)])
        gv, gg = mx.vjp(direct_loss, [x_s], [mx.array(1.0, mx.float32)])
        mx.eval(wv, wg, gv, gg)
        assert seen == [True] and mx.allclose(gg[0], wg[0], atol = 1e-3, rtol = 1e-3).item()
        _identical(gv[0].reshape(1), wv[0].reshape(1))
        seen.clear()
        def scales_loss(sc):
            moe.switch_mlp.up_proj.scales = sc
            out = fusion._verify_experts_fused(ge, moe.switch_mlp, x_s, inds, grp)
            seen.append(out is None)
            return (moe.switch_mlp(x_s, inds) if out is None else out).astype(mx.float32).sum()
        def stock_sc(sc):
            moe.switch_mlp.up_proj.scales = sc
            return moe.switch_mlp(x_s, inds).astype(mx.float32).sum()
        ws_v, ws_g = mx.vjp(stock_sc, [orig_scales], [mx.array(1.0, mx.float32)])
        gs_v, gs_g = mx.vjp(scales_loss, [orig_scales], [mx.array(1.0, mx.float32)])
        moe.switch_mlp.up_proj.scales = orig_scales
        mx.eval(ws_v, ws_g, gs_v, gs_g)
        assert seen == [True] and mx.abs(gs_g[0]).sum().item() > 0 and mx.allclose(gs_g[0], ws_g[0], atol = 0.25, rtol = 0.02).item()
        _identical(gs_v[0].reshape(1), ws_v[0].reshape(1))
        seen.clear()
        out_c = mx.compile(scales_loss)(orig_scales)
        moe.switch_mlp.up_proj.scales = orig_scales
        mx.eval(out_c)
        assert seen == [True]
        _identical(out_c.reshape(1), ws_v[0].reshape(1))
        return
    if reason == "training":
        moe.switch_mlp.train()
    want = moe(x, speculative_verify = True)
    mx.eval(want)
    hits, orig_run = [], fusion._run_verify_experts
    monkeypatch.setattr(fusion, "_run_verify_experts", lambda *a: (r := orig_run(*a)) is not None and hits.append(True) or r)
    with fusion.fused_moe_router(moe):
        for _ in range(_ROUTE_TOPK_WARM_CALLS + 1):
            _identical(moe(x, speculative_verify = True), want)
    assert not any(hits)
    if reason in ("kill_switch", "rows_below_min"):
        assert fusion._ROUTE_TOPK_VERDICTS and all(k[-1] == fusion._ROUTE_GROUP_STOCK for k in fusion._ROUTE_TOPK_VERDICTS)


@_requires_inkling
@pytest.mark.parametrize("fmt", [("nvfp4", 4, 16, "weight_global_scale"), ("affine", 4, 64, None)])
@pytest.mark.parametrize("mode", ["probe_only", "real_only", "device_error"])
def test_inkling_verify_experts_caches_mismatch_and_falls_back(fmt, mode, monkeypatch):
    moe = _inkling_quant_moe(monkeypatch, fmt, (256, 128))
    x_nz = mx.random.normal((1, 6, 256), key = mx.random.key(61)).astype(mx.bfloat16)
    want = moe(x_nz, speculative_verify = True)
    mx.eval(want)
    calls, orig_run = [], fusion._run_verify_experts

    def broken(mod, mlp, inp, inds, grp):
        calls.append((inp.shape[1], int(grp[1].size), int(grp[4].size)))
        if mode == "device_error":
            raise RuntimeError("[metal::Device] injected build failure")
        out = orig_run(mod, mlp, inp, inds, grp)
        bad = (len(calls) == 2) if mode == "probe_only" else (len(calls) == 1)
        return out.at[0, -1, -1, -1].add(mx.array(1.0, dtype = mx.bfloat16)) if bad else out

    monkeypatch.setattr(fusion, "_run_verify_experts", broken)
    with fusion.fused_moe_router(moe):
        for _ in range(_ROUTE_TOPK_WARM_CALLS + 2):
            _identical(moe(x_nz, speculative_verify = True), want)
    assert list(fusion._VERIFY_EXPERTS_VERDICTS.values()) == [False]
    assert calls == ([(6, 48, 49)] if mode == "device_error" else [(6, 48, 49), (6, 48, 49)])


@_requires_inkling
@pytest.mark.parametrize("rows,rejected,expected", [
    (4, (), "runs"), (4, ("runs",), "grouped"), (4, ("runs", "grouped"), "plain"),
    (4, ("runs", "grouped", "plain"), "native"), (3, ("grouped",), "plain"), (1, ("plain",), "native"),
])
def test_inkling_verify_experts_route_preference_order(rows, rejected, expected, monkeypatch):
    moe = _inkling_quant_moe(monkeypatch, ("nvfp4", 4, 16, "weight_global_scale"), (256, 128))
    x = mx.random.normal((1, rows, 256), key = mx.random.key(71)).astype(mx.bfloat16)
    want = moe(x, speculative_verify = True)
    mx.eval(x, want)
    orig_graph, orig_stock, orig_run, orig_sort = (
        fusion._route_topk_graph, fusion._stock_grouped_projections, fusion._run_verify_experts, mx.argsort)
    launched, stock_hits, fused_hits, sort_hits = [], [], [], []
    def tracked_graph(top_k, template, routes = 0, mode = None):
        launch, tag = orig_graph(top_k, template, routes, mode), mode or "plain"
        def run(inp, w, b):
            launched.append(tag)
            out = launch(inp, w, b)
            return out[:-1] + (out[-1] + 1,) if tag in rejected else out
        return run
    monkeypatch.setattr(fusion, "_route_topk_graph", tracked_graph)
    monkeypatch.setattr(fusion, "_stock_grouped_projections", lambda *a: stock_hits.append(True) or orig_stock(*a))
    monkeypatch.setattr(fusion, "_run_verify_experts", lambda *a: (r := orig_run(*a)) is not None and fused_hits.append(True) or r)
    monkeypatch.setattr(mx, "argsort", lambda *a, **kw: sort_hits.append(True) or orig_sort(*a, **kw))
    with fusion.fused_moe_router(moe):
        for _ in range((len(rejected) + 1) * _ROUTE_TOPK_WARM_CALLS):
            _identical(moe(x, speculative_verify = True), want)
        launched.clear(); stock_hits.clear(); fused_hits.clear(); sort_hits.clear()
        _identical(moe(x, speculative_verify = True), want)
    verdicts = {("plain" if len(k) == 4 else k[-1]): v for k, v in fusion._ROUTE_TOPK_VERDICTS.items()}
    assert verdicts == ({m: False for m in rejected} | ({} if expected == "native" else {expected: True}))
    assert launched == ([] if expected == "native" else [expected]) and fused_hits == ([True] if expected == "runs" else [])
    assert stock_hits == ([True] if expected == "grouped" else []) and bool(sort_hits) == (rows > 1 and expected in ("plain", "native"))


def _reset_nvfp4(mp):
    mp.setattr(fusion, "_NVFP4_T1_VERDICTS", {})
    mp.setattr(fusion, "_NVFP4_T1_LAUNCHES", {})


def _count_qmm(mp, fn, want, warm = 0):
    for _ in range(warm):
        fn()
    with mp.context() as ctx:
        calls = _counting_gather_qmm(ctx)
        _identical(fn(), want)
        return len(calls)


def _assert_down_order(mp, model, x, idx, want):
    orig = model.activation
    with mp.context() as ctx:
        def swap(u, g):
            ctx.setattr(model, "down_proj", Mock(side_effect = AssertionError))
            return orig(u, g)
        ctx.setattr(model, "activation", swap)
        _identical(model(x, idx), want)


def _nvfp4_switch(scale_name = "weight_scale_2", *, dims = (384, 128), dtype = mx.bfloat16,
                  switch_mod = vlm, specs = None, experts = 8):
    sc_cls = pytest.importorskip("mlx_vlm.quantization.nvfp4").ScaledQuantizedSwitchLinear if scale_name else None
    mx.random.seed(31)
    model = switch_mod.SwitchGLU(dims[0], dims[1], experts, bias = False)
    model.set_dtype(dtype)
    for seed, name in ((11, "gate_proj"), (14, "up_proj"), (12, "down_proj")):
        q = getattr(model, name).to_quantized(16, 4, "nvfp4")
        if sc_cls is not None:
            spec = (specs or {}).get(name[0], (scale_name, mx.float32, False))
            sc = mx.random.uniform(0.5, 2.0, (1,) if spec[2] else (experts,), key = mx.random.key(seed))
            q = sc_cls(q, sc.astype(spec[1]), spec[0])
        setattr(model, name, q)
    return model.eval().freeze()


@pytest.mark.parametrize("scale_name,dims,variant,dtype,specs", [
    (None, (400, 128), "plain", mx.bfloat16, None),
    ("weight_scale_2", (2304, 1152), "deep", mx.bfloat16, None),
    ("weight_global_scale", (2048, 512), "fma", mx.float16, {"d": ("weight_global_scale", mx.bfloat16, True)}),
    ("weight_global_scale", (384, 128), "mixed", mx.float16,
     {"g": ("weight_global_scale", mx.bfloat16, True), "u": ("weight_scale_2", mx.float16, False)}),
    ("weight_scale_2", (512, 128), "strided", mx.bfloat16, {"u": ("weight_scale_2", mx.float32, True)}),
])
def test_nvfp4_t1_bitwise_depth_scales_and_strides(scale_name, dims, variant, dtype, specs, monkeypatch):
    _reset_nvfp4(monkeypatch)
    model = _nvfp4_switch(scale_name, dims = dims, dtype = dtype, specs = specs)
    if variant == "strided":
        for pad, proj in zip((8, 16, 24), (model.gate_proj, model.up_proj, model.down_proj)):
            for f in ("weight", "scales"):
                arr = getattr(proj, f)
                buf = mx.zeros((8, arr.shape[1] * 2 + pad, arr.shape[2] * 2), arr.dtype)
                buf[:, :arr.shape[1] * 2:2, ::2] = arr
                setattr(proj, f, buf[:, :arr.shape[1] * 2:2, ::2])
    k = dims[0]
    # Opposite-sign +-48 ends with tiny interior expose block order, and row 0 at K=2048 witnesses FMA contraction.
    mag = mx.where(mx.arange(k) < 256, 48.0, mx.where(mx.arange(k) >= k - 256, -48.0, 0.015625))
    x1 = (mx.random.normal((1, 1, k), key = mx.random.key(1)) * mag).astype(dtype)
    if variant == "fma":
        model.gate_proj.weight[:, 0, :] = 0
        model.gate_proj.scales[:, 0, :] = 0x3f
        model.gate_proj.weight[:, 0, 0] = 0x2
        model.gate_proj.weight[:, 0, 64] = 0x22
        x1[0, 0, 0] = 2048.0
        x1[0, 0, 512] = -2048.0
        x1[0, 0, 513] = -0.0009765625
    i1 = mx.array([[list(range(8)) if k >= 2048 else [1, 3]]], dtype = mx.uint32)
    want1 = model(x1, i1)
    with fused_moe_gate_up(model):
        assert _count_qmm(monkeypatch, lambda: model(x1, i1), want1, warm = 3) == 0
        assert len(fusion._NVFP4_T1_VERDICTS) == 2 and all(fusion._NVFP4_T1_VERDICTS.values())
        if variant == "plain":
            x_ua = mx.concatenate([mx.zeros((1, 1, 1), dtype), x1], axis = -1)[:, :, 1:]
            assert _count_qmm(monkeypatch, lambda: model(x_ua, i1), vlm.SwitchGLU.__call__(model, x_ua, i1)) == 0
        if variant == "mixed":
            x32 = mx.random.normal((1, 32, k), key = mx.random.key(2)).astype(dtype)
            i32 = mx.random.randint(0, 8, (1, 32, 2), key = mx.random.key(3)).astype(mx.uint32)
            assert model.sorted_experts(x32, i32) is None
            _identical(model(x32, i32), vlm.SwitchGLU.__call__(model, x32, i32))
        if variant == "strided":
            # Verify zero-stride broadcast, negative-stride reversed rows, and live in-place weight/scale updates.
            for f in ("weight", "scales"):
                g = getattr(model.gate_proj, f)
                setattr(model.gate_proj, f, mx.broadcast_to(g[:, :1, :], g.shape))
                setattr(model.up_proj, f, getattr(model.up_proj, f)[:, ::-1, :])
            model.down_proj.weight[...] = model.down_proj.weight[:, :1, :]
            model.gate_proj.weight_scale_2[3] = model.gate_proj.weight_scale_2[3] * 1.5
            assert _count_qmm(monkeypatch, lambda: model(x1, i1), vlm.SwitchGLU.__call__(model, x1, i1)) == 0
        if variant in ("mixed", "strided"):
            # 4-expert scales bind as constant (<8): mixed splits dual u_const + down, strided splits g_const + down.
            m4 = _nvfp4_switch(scale_name, dims = dims, dtype = dtype, specs = specs, experts = 4)
            with fused_moe_gate_up(m4):
                assert _count_qmm(monkeypatch, lambda: m4(x1, i1), vlm.SwitchGLU.__call__(m4, x1, i1), warm = 3) == 0
            assert len(fusion._NVFP4_T1_VERDICTS) == 4
    if variant == "plain":
        for reuse in (True, False):  # another thread closes the last scope right after the check
            _reset_nvfp4(monkeypatch)
            with fused_moe_gate_up(model):
                pack = fusion._moe_gate_up_pack(model)
                orig_m = pack.matches
                monkeypatch.setattr(pack, "matches", lambda mod: orig_m(mod) and (pack.close(reuse) or True))
                assert _count_qmm(monkeypatch, lambda: model(x1, i1), want1) == 3
                assert isinstance(pack.gate, fusion.ref) if reuse else pack.gate is None


def test_nvfp4_t1_guards_and_compile_disabled(monkeypatch):
    _reset_nvfp4(monkeypatch)
    x1 = mx.random.normal((1, 1, 384), key = mx.random.key(4)).astype(mx.bfloat16)
    i1 = mx.array([[[0, 7]]], dtype = mx.uint32)
    m_lm = _nvfp4_switch("weight_scale_2", switch_mod = lm)
    with fused_moe_gate_up(m_lm):
        assert type(m_lm) is lm.SwitchGLU
    u512 = _nvfp4_switch(None, dims = (512, 128))
    x512 = mx.random.normal((1, 1, 512), key = mx.random.key(8)).astype(mx.bfloat16)
    with fused_moe_gate_up(u512):
        assert _count_qmm(monkeypatch, lambda: u512(x512, i1), vlm.SwitchGLU.__call__(u512, x512, i1), warm = 3) == 2
    dm = _nvfp4_switch("weight_scale_2")
    dm.down_proj.pre_quant_scale = mx.ones((128,), mx.float32)
    dm.freeze()
    with fused_moe_gate_up(dm):
        assert _count_qmm(monkeypatch, lambda: dm(x1, i1), vlm.SwitchGLU.__call__(dm, x1, i1), warm = 3) == 1
    model = _nvfp4_switch("weight_global_scale")
    want = model(x1, i1)
    orig_sc = type(model.gate_proj).__call__
    with fused_moe_gate_up(model):
        assert _count_qmm(monkeypatch, lambda: model(x1, i1), want, warm = 3) == 0
        for setup, idx in (
            (lambda c: c.setenv("UNSLOTH_MLX_FUSED_NVFP4_GATE_UP", "0"), i1),
            (lambda c: c.setattr(mx, "default_device", lambda: mx.cpu), i1),
            (lambda c: None, mx.zeros((1, 1, 64), dtype = mx.uint32)),
            (lambda c: None, i1.astype(mx.int64)),
            (lambda c: c.setattr(fusion, "_SCOPED_MOE_TRACE", SimpleNamespace(get = lambda: True)), i1),
            (lambda c: model.unfreeze(), i1),
            (lambda c: model.gate_proj.train(), i1),
            (lambda c: c.setattr(type(model.gate_proj), "__call__", lambda *a, **k: orig_sc(*a, **k)), i1),
        ):
            with monkeypatch.context() as ctx:
                setup(ctx)
                assert _count_qmm(ctx, lambda: model(x1, idx), vlm.SwitchGLU.__call__(model, x1, idx), warm = 3) == 3
            model.freeze().eval()
        assert _count_qmm(monkeypatch, lambda: mx.compile(lambda a, idx: model(a, idx))(x1, i1), want) >= 2
        # 5D axis-(-2) contract: mean(axis=-2) cancels u only for the 5D shape, not if flattened to 2D.
        with monkeypatch.context() as ctx:
            ctx.setattr(model, "activation", lambda u, g: (u - u.mean(axis = -2, keepdims = True)) * g)
            _identical(model(x1, i1), vlm.SwitchGLU.__call__(model, x1, i1))
        _assert_down_order(monkeypatch, model, x1, i1, want)
        with monkeypatch.context() as ctx:
            ctx.setitem(model.down_proj, "weight", mx.contiguous(model.down_proj.weight[:, :, :-1]))
            for _ in range(2):
                with pytest.raises(ValueError):
                    model(x1, i1)
    _reset_nvfp4(monkeypatch)
    mx.disable_compile()
    try:
        with fused_moe_gate_up(model):  # a reopened scope fuses again
            assert _count_qmm(monkeypatch, lambda: model(x1, i1), want, warm = 3) == 0
            g_want = mx.grad(lambda a: vlm.SwitchGLU.__call__(model, a, i1).sum())(x1)
            assert _count_qmm(monkeypatch, lambda: mx.grad(lambda a: model(a, i1).sum())(x1), g_want) == 3
            assert _count_qmm(monkeypatch, lambda: model(x1, i1), want) == 0
            monkeypatch.setattr(mx, "async_eval", Mock(side_effect = RuntimeError(f"{fusion._FAILED_BUILD}: sim")))
            assert _count_qmm(monkeypatch, lambda: model(x1, i1), want) == 3
            assert any(v is False for v in fusion._NVFP4_T1_VERDICTS.values())
    finally:
        mx.enable_compile()


def test_nvfp4_t1_first_use_comparator_and_compile_error(monkeypatch):
    model = _nvfp4_switch("weight_scale_2")
    model.gate_proj.weight[:, 0, :] = 0
    x1 = mx.random.normal((1, 1, 384), key = mx.random.key(9)).astype(mx.bfloat16)
    i1 = mx.array([[[0, 7]]], dtype = mx.uint32)
    x4 = mx.expand_dims(x1, (-2, -3))
    sg = model.gate_proj(x4, i1, sorted_indices = False)
    su = model.up_proj(x4, i1, sorted_indices = False)
    sd = model(x1, i1)
    assert int(sg.view(mx.uint16)[0, 0, 0, 0, 0].item()) == 0
    neg_g = sg.view(mx.uint16) * 1
    ulp_u = su.view(mx.uint16) * 1
    neg_g[0, 0, 0, 0, 0] = 0x8000
    ulp_u[0, 0, 0, 0, 1] = ulp_u[0, 0, 0, 0, 1] ^ 1
    def fake_launch(out):
        return lambda spec: Mock(return_value = out if isinstance(spec, fusion._NVFP4DualSpec) else sd)
    with fused_moe_gate_up(model), monkeypatch.context() as ctx:
        for bad in ((sg, su + 1), (sg, ulp_u.view(mx.bfloat16)), (neg_g.view(mx.bfloat16), su), (sg,)):
            _reset_nvfp4(monkeypatch)
            ctx.setattr(fusion, "_nvfp4_t1_launch", fake_launch(bad))
            _identical(model(x1, i1), sd)
            assert list(fusion._NVFP4_T1_VERDICTS.values()) == [False, True]
            before = fusion.first_use_work()
            _identical(model(x1, i1), sd)
            assert fusion.first_use_work() == before  # a rejected kernel is not tried again
        _reset_nvfp4(monkeypatch)
        before = fusion.first_use_work()
        ctx.setattr(fusion, "_nvfp4_t1_launch", fake_launch((sg, su)))
        ctx.setattr(mx, "eval", Mock(side_effect = [None, RuntimeError("[metal::Device] pipeline"), None, None]))
        ctx.setattr(mx, "array_equal", Mock(side_effect = ValueError("cmp fail")))
        got = model(x1, i1)
        assert mx.eval.call_count == 4 and fusion.first_use_work() == before + 2
        assert list(fusion._NVFP4_T1_VERDICTS.values()) == [False, False]
        _reset_nvfp4(monkeypatch)
        ctx.setattr(mx, "eval", Mock(side_effect = [None, RuntimeError(f"{fusion._FAILED_BUFFER}: sim")]))
        with pytest.raises(RuntimeError):
            model(x1, i1)
    _identical(got, sd)
    # Unbuilt N=144 library under MLX_METAL_RUNTIME_COMPILE=0 must fall back to stock and record False.
    m144 = _nvfp4_switch("weight_scale_2", dims = (384, 144))
    with mx.config.scoped_update(MLX_METAL_RUNTIME_COMPILE = 0), fused_moe_gate_up(m144):
        assert _count_qmm(monkeypatch, lambda: m144(x1, i1), vlm.SwitchGLU.__call__(m144, x1, i1), warm = 3) == 3
        assert any(spec.n_size == 144 and v is False for spec, v in fusion._NVFP4_T1_VERDICTS.items())


def test_packed_moe_caches_unsorted_lhs_indices_only(monkeypatch):
    model = _model(vlm, mx.bfloat16, (512, 128), (4, "affine", 64))
    x1 = mx.random.normal((1, 1, 512), key = mx.random.key(5)).astype(mx.bfloat16)
    i1 = mx.array([[[1, 5]]], mx.uint32)
    want1 = model(x1, i1)
    monkeypatch.setattr(mx, "gather_qmm", Mock(wraps = mx.gather_qmm))
    with fused_moe_gate_up(model):
        _identical(model(x1, i1), want1)
        _identical(model(x1, i1), want1)
        seen = [c.kwargs.get("lhs_indices") for c in mx.gather_qmm.call_args_list]
        assert len(seen) == 4 and all(lhs is not None for lhs in seen) and seen[0] is seen[2] and seen[1] is seen[3]
        model(mx.zeros((1, 32, 512), mx.bfloat16), mx.zeros((1, 32, 2), mx.uint32))
        assert [c.kwargs.get("lhs_indices") for c in mx.gather_qmm.call_args_list[4:]] == [None, None]
        _assert_down_order(monkeypatch, model, x1, i1, want1)
        orig_down = model.down_proj
        model.down_proj = lambda a, idx, **k: orig_down(a, idx, **k)
        _identical(model(x1, i1), want1)


@_requires_inkling
def test_inkling_scaled_nvfp4_verify_keeps_grouped_routing(monkeypatch):
    from mlx_vlm.models.inkling2 import grouped_experts
    from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear
    moe = _inkling_nvfp4_moe(monkeypatch)
    mlp = moe.switch_mlp
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(mlp, name, ScaledQuantizedSwitchLinear(getattr(mlp, name), mx.ones((128,)) * 1.25, "weight_scale_2"))
    moe.eval().freeze()
    x = mx.random.normal((1, 4, 256), key = mx.random.key(17)).astype(mx.bfloat16)
    want = moe(x, speculative_verify = True)
    orig_gep = grouped_experts.grouped_expert_projections
    monkeypatch.setattr(fusion, "_grouped_projections", Mock(wraps = fusion._grouped_projections))
    monkeypatch.setattr(mx, "argsort", Mock(wraps = mx.argsort))
    # The fused verify kernel checks itself against stock's grouped path whether or not the switch is the fused gate+up's.
    keys, stock = [], Mock(wraps = fusion._stock_grouped_projections)
    monkeypatch.setattr(fusion, "_stock_grouped_projections", stock)
    for scope in (contextlib.nullcontext, lambda: fused_moe_gate_up(moe)):
        monkeypatch.setattr(fusion, "_VERIFY_EXPERTS_VERDICTS", {})
        stock.reset_mock()
        with scope(), fusion.fused_moe_router(moe):
            for _ in range(_ROUTE_TOPK_WARM_CALLS + 1):
                _identical(moe(x, speculative_verify = True), want)
        keys.append((stock.call_count, fusion._VERIFY_EXPERTS_VERDICTS))
    assert keys[0] == keys[1] == (2, dict.fromkeys(keys[0][1], True)) and keys[0][1]
    fusion._grouped_projections.reset_mock()
    with fused_moe_gate_up(moe), fusion.fused_moe_router(moe):
        for _ in range(_ROUTE_TOPK_WARM_CALLS):
            _identical(moe(x, speculative_verify = True), want)
        for env_val, want_sorts in (("1", 0), ("0", 1)):
            monkeypatch.setenv("UNSLOTH_MLX_FUSED_ROUTE_TOPK", env_val)
            fusion._grouped_projections.reset_mock()
            mx.argsort.reset_mock()
            _identical(moe(x, speculative_verify = True), want)
            assert fusion._grouped_projections.call_count == 1 and mx.argsort.call_count == want_sorts
    for wrap in (lambda *a: orig_gep(*a),
                 functools.wraps(grouped_experts.grouped_expert_projections)(lambda *a: orig_gep(*a))):
        with monkeypatch.context() as ctx:
            ctx.setattr(grouped_experts, "grouped_expert_projections", wrap)
            with fused_moe_gate_up(moe):
                assert type(mlp) is vlm.SwitchGLU
