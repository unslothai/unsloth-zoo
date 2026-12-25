# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy
import weakref

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from test_cpu_dense_decode import PackedLinear, _generate, _model  # noqa: E402

from unsloth_zoo.cpu import dense_decode as dd  # noqa: E402
from unsloth_zoo.cpu import fp16_decode, onednn_decode, runtime  # noqa: E402


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for name in ("UNSLOTH_CPU_DENSE_DECODE", "UNSLOTH_CPU_KEEP_4BIT_ROLLOUT_PACKS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(runtime, "available_ram", lambda: 64 << 30)
    monkeypatch.setattr(runtime, "kept_beside_steps", runtime._KeptBesideSteps())
    monkeypatch.setattr(dd, "_KEPT", weakref.WeakKeyDictionary())

@pytest.fixture
def float32_cpu(monkeypatch):
    if not fp16_decode.fp16_decode_available():
        pytest.skip(reason = "this torch build has no FBGEMM fp16 kernel for this CPU")
    monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: False)


def _layers(model):
    return [m for m in model.modules() if dd._kind(m) is not None]


def _tokens(model, keep, monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_KEEP_4BIT_ROLLOUT_PACKS", str(int(keep)))
    return _generate(model)


@pytest.mark.parametrize("kind", ["gguf", "bnb"])
def test_fp16_packs_serve_every_rollout_after_one_decode(monkeypatch, float32_cpu, kind):
    model = _model(kind).train()
    tokens, logits = _tokens(model, False, monkeypatch)
    assert not any(m in dd._KEPT for m in model.modules())
    for m in _layers(model):
        m.decodes = 0
    before = dd.ENGAGED[0]
    first, second = _tokens(model, True, monkeypatch), _tokens(model, True, monkeypatch)
    layers = _layers(model)
    assert dd.ENGAGED[0] - before == 2 * 8 * len(layers) and all(dd._KEPT[m][1] == "fbgemm" for m in layers)
    if kind == "gguf":
        assert {m.decodes for m in layers} == {1}
    assert torch.equal(first[0], tokens) and torch.equal(first[1], second[1])
    assert torch.allclose(first[1], logits, atol = 2e-3) and not any("forward" in m.__dict__ for m in model.modules())


@pytest.mark.parametrize("bad", ["too large", "too small"])
def test_a_layer_fp16_cannot_hold_stays_in_float32(monkeypatch, float32_cpu, bad):
    model = _model("gguf").train()
    layer = model.model.layers[0].mlp.up_proj
    down = model.model.layers[0].mlp.down_proj
    factor = 1e6 if bad == "too large" else 1e-7
    layer.scale, layer.low, down.scale, down.low = layer.scale * factor, layer.low * factor, down.scale / factor, down.low / factor
    layer.decodes = 0
    before = dd.ENGAGED[0]
    tokens, logits = _tokens(model, True, monkeypatch)
    assert dd._KEPT[layer][2] is None and dd._KEPT[down][2] is None
    assert all(dd._KEPT[m][2] is not None for m in _layers(model) if m not in (layer, down))
    assert dd.ENGAGED[0] - before == 8 * len(_layers(model))
    want, exact = _tokens(model, False, monkeypatch)
    assert torch.equal(tokens, want) and torch.allclose(logits, exact, atol = 2e-3)
    x = torch.randn(2, 1, layer.in_features)
    with torch.no_grad(), dd.dense_decode(model, 8, 2):
        assert torch.equal(layer(x), torch.nn.functional.linear(x, layer.dequantize_weight(torch.float32)))


def test_fp16_check():
    weight = torch.randn(8, 16)
    assert dd._fits_fp16(weight)
    assert not dd._fits_fp16(weight * 1e5) and not dd._fits_fp16(weight * 1e-6)
    row = weight.clone()
    row[3] *= 1e-6
    assert not dd._fits_fp16(row)
    row = weight.clone()
    row[3, 2], row[4] = 1e-9, 0
    assert dd._fits_fp16(row)


def test_bf16_packs_give_the_same_logits(monkeypatch):
    if not onednn_decode._available(torch.bfloat16) or not runtime.cpu_bf16_supported():
        pytest.skip(reason = "no native bf16, or AMX, where the packs are off")
    model = _model("gguf").train()
    with torch.autocast("cpu", dtype = torch.bfloat16):
        tokens, logits = _tokens(model, False, monkeypatch)
        kept, packed = _tokens(model, True, monkeypatch)
    assert all(dd._KEPT[m][1] == "onednn" for m in _layers(model))
    assert torch.equal(tokens, kept) and torch.equal(logits, packed)


@pytest.mark.parametrize("why", ["switch", "eval", "RAM", "rows"])
def test_no_packs(monkeypatch, float32_cpu, why):
    model = _model("gguf").train(why != "eval")
    if why == "switch":
        monkeypatch.setenv("UNSLOTH_CPU_KEEP_4BIT_ROLLOUT_PACKS", "0")
    if why == "RAM":
        monkeypatch.setattr(runtime, "copy_ram_reserve", lambda: 64 << 30)
    with dd.dense_decode(model, 8, 65 if why == "rows" else 2) as ctx:
        assert ctx.active == 14
    assert not any(m in dd._KEPT for m in model.modules())


def test_changed_weights_are_packed_again_and_the_packs_serve_answers(monkeypatch, float32_cpu):
    from unsloth_zoo.cpu import loader
    from unsloth_zoo.cpu.loader import FastCPUModel
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: False)
    model = _model("gguf").train()
    _generate(model)
    layer = model.model.layers[1].self_attn.q_proj
    old = dd._KEPT[layer]
    with torch.no_grad():
        layer.weight_packed.copy_(255 - layer.weight_packed)
    kept = _tokens(model, True, monkeypatch)
    assert dd._KEPT[layer] is not old
    want = _tokens(model, False, monkeypatch)
    assert torch.equal(kept[0], want[0]) and torch.allclose(kept[1], want[1], atol = 2e-3)
    assert not any(m in dd._KEPT for m in copy.deepcopy(model).modules())
    layers = _layers(model)
    for m in layers:
        m.decodes = 0
    FastCPUModel.for_inference(model)
    answer = _tokens(model, True, monkeypatch)
    assert {m.decodes for m in layers} == {0} and not dd._ANSWERS  # the packs serve answers too
    assert torch.equal(answer[0], want[0]) and torch.allclose(answer[1], want[1], atol = 2e-3)
    dd.release_kept_packs(model)
    assert not any(m in dd._KEPT for m in layers)


def test_a_new_weight_at_a_freed_address_is_packed_again(monkeypatch, float32_cpu):
    model = _model("gguf").train()
    monkeypatch.setattr(dd, "_key", lambda module, kind: "reused address")
    _generate(model)
    layers = _layers(model)
    packs = {m: dd._KEPT[m] for m in layers}
    layer = model.model.layers[1].self_attn.q_proj
    layer.weight_packed = torch.nn.Parameter(255 - layer.weight_packed, requires_grad = False)
    before = dd.ENGAGED[0]
    kept = _tokens(model, True, monkeypatch)
    assert dd.ENGAGED[0] - before == 8 * len(layers)
    assert [m for m in layers if dd._KEPT[m] is not packs[m]] == [layer]
    want = _tokens(model, False, monkeypatch)
    assert torch.equal(kept[0], want[0]) and torch.allclose(kept[1], want[1], atol = 2e-3)


def test_training_forward_reads_the_4bit_weights(monkeypatch, float32_cpu):
    model = _model("gguf").train()
    _generate(model)
    layer = model.model.layers[0].self_attn.q_proj
    layer.decodes, before = 0, dd.ENGAGED[0]
    x = torch.randn(2, 5, layer.in_features, requires_grad = True)
    layer(x).sum().backward()
    assert layer.decodes == 1 and dd.ENGAGED[0] == before
    assert isinstance(layer, PackedLinear)


def test_a_long_prompt_leaves_no_unpacked_copy(monkeypatch, float32_cpu):
    model = _model("gguf").train()
    layer = model.model.layers[0].self_attn.q_proj
    _generate(model)
    want = torch.randn(2, 200, layer.in_features)
    with torch.no_grad(), dd.dense_decode(model, 8, 2):
        layer.decodes, before = 0, dd.ENGAGED[0]
        first, second = layer(want), layer(want)
        assert layer.decodes == 2 and dd.ENGAGED[0] == before
        layer(want[:, :1])
        assert layer.decodes == 2 and dd.ENGAGED[0] == before + 1
    assert torch.equal(first, second)


def test_autocast_around_the_forward_decides_the_dtype(monkeypatch):
    seen = []
    monkeypatch.setattr(dd, "_pack_library", lambda dtype, model, rows: seen.append(dtype))
    model = _model("gguf").train()
    inner = model.model.forward

    def forward(*args, **kwargs):
        with torch.autocast("cpu", dtype = torch.bfloat16):
            return inner(*args, **kwargs)
    model.model.forward = forward
    _generate(model)
    assert seen == [torch.bfloat16]


def test_weights_are_checked_and_packed_once(monkeypatch, float32_cpu):
    model = _model("gguf").train()
    layer = model.model.layers[0].mlp.up_proj
    layer.scale, layer.low = layer.scale * 1e-7, layer.low * 1e-7
    checks, original = [], dd._fits_fp16
    monkeypatch.setattr(dd, "_fits_fp16", lambda weight: checks.append(1) or original(weight))
    for _ in range(3):
        _generate(model)
    assert len(checks) == len(_layers(model)) and dd._KEPT[layer][2] is None


@pytest.mark.parametrize("share", [0.3, 0.9])
def test_as_many_packs_as_fit_and_the_rest_unpacked_in_what_is_left(monkeypatch, float32_cpu, share):
    model = _model("gguf").train()
    want = _tokens(model, False, monkeypatch)
    layers = _layers(model)
    size = 2 * sum(m.in_features * m.out_features for m in layers)
    held = lambda: sum(2 * m.in_features * m.out_features for m in layers if m in dd._KEPT)
    monkeypatch.setattr(runtime, "copy_ram_reserve", lambda: 0)
    free = int(share * size / dd._KEPT_RAM_SHARE)
    monkeypatch.setattr(runtime, "available_ram", lambda: free - held())
    rooms, original = [], runtime.room_for_copies
    monkeypatch.setattr(runtime, "room_for_copies", lambda *a, **k: rooms.append(original(*a, **k)) or rooms[-1])
    for _ in range(3):
        got = _tokens(model, True, monkeypatch)
        assert 0 < held() <= share * size
        assert rooms[-1] <= dd._RAM_SHARE * (free - held())
        assert torch.equal(got[0], want[0]) and torch.allclose(got[1], want[1], atol = 2e-3)


def test_the_output_layer_is_packed_last(monkeypatch):
    model = _model("gguf").train()
    built = []
    monkeypatch.setattr(dd, "_build_onednn", lambda fitting, rows: built.extend(fitting))
    found = [(m, "gguf") for m in _layers(model)] + [(model.lm_head, "head")]
    size = 2 * sum(m.in_features * m.out_features for m, _ in found)
    monkeypatch.setattr(dd, "_kept_room", lambda temporary = False: size - 1)
    assert dd._kept_packs(found, "onednn", 2) == {}
    assert built == found[:-1]


def test_which_weights_fp16_holds():
    w = torch.randn(200, 64) * 0.02
    assert dd._fits_fp16(w) and dd._fits_fp16(torch.zeros(3, 8)) and dd._fits_fp16(torch.full((3, 8), 65504.0))
    for row, value in ((0, 1e6), (130, float("inf")), (199, float("nan"))):
        bad = w.clone()
        bad[row, 3] = value
        assert not dd._fits_fp16(bad)
    small = w.clone()
    small[150] *= 1e-6
    assert not dd._fits_fp16(small)


def test_packs_of_changed_weights_take_the_room_of_the_old_ones(float32_cpu):
    model, kept = _model("gguf").train(), runtime.kept_beside_steps
    found = [(m, "gguf") for m in _layers(model)]
    kept.reset(training = True)
    kept.note(runtime._step_leaves() + 2 * dd._numel(found))
    for _ in range(3):
        assert len(dd._kept_packs(found, "fbgemm", 2)) == len(found)
        assert kept.low == runtime._step_leaves() and not kept.as_before
        for module, entry in dd._KEPT.items():
            dd._KEPT[module] = (None, *entry[1:])


def test_layers_fp16_cannot_hold_take_no_room(float32_cpu, monkeypatch):
    model, kept = _model("gguf").train(), runtime.kept_beside_steps
    found = [(m, "gguf") for m in _layers(model)]
    answers = iter([False, True] * len(found))
    monkeypatch.setattr(dd, "_fits_fp16", lambda weight: next(answers))
    kept.reset(training = True)
    kept.note(runtime._step_leaves() + 2 * dd._numel(found))
    dd._kept_packs(found, "fbgemm", 2)
    without = [entry for entry in found if dd._KEPT[entry[0]][2] is None]
    assert 0 < len(without) < len(found) and kept.low == runtime._step_leaves() + 2 * dd._numel(without)
