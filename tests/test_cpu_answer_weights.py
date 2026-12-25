# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Answers of a packed GGUF / 4-bit model on a CPU: the first one is computed as before. In bf16 its unpacked weights stay for
the next ones; in float32 a part of them is packed for the fp16 kernel, which adds up in float32, after each answer from the
third one on. If asked for, all are packed in the pause after an answer."""

import gc
import os
import subprocess
import sys
import threading
import weakref

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from test_cpu_dense_decode import PackedLinear, _generate, _model  # noqa: E402

from unsloth_zoo.cpu import dense_decode as dd  # noqa: E402
from unsloth_zoo.cpu import fp16_decode, kept_weights, loader, runtime  # noqa: E402


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for name in ("UNSLOTH_CPU_DENSE_DECODE", "UNSLOTH_CPU_KEEP_4BIT_ROLLOUT_PACKS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(runtime, "available_ram", lambda: 64 << 30)
    monkeypatch.setattr(dd, "_PACKING_SHARE", 1e9)  # all layers after the third answer
    monkeypatch.setattr(dd, "_PAUSE_S", 1e5)  # no pause is that long
    monkeypatch.setattr(dd, "_BACKGROUND", [None, None])
    monkeypatch.setattr(dd, "_ANSWERING", [0])
    monkeypatch.setenv("UNSLOTH_CPU_PACK_IN_PAUSES", "1")  # off by default
    for name in ("_KEPT", "_ANSWERS"):
        monkeypatch.setattr(dd, name, weakref.WeakKeyDictionary())
    monkeypatch.setattr(dd, "_ANSWERED", weakref.WeakKeyDictionary())
    yield
    dd.stop_packing()


def _layers(model):
    return [m for m in model.modules() if dd._kind(m) is not None]


def _reset(model):
    for m in _layers(model):
        m.decodes = 0
    return _layers(model)


def _exact(model, monkeypatch, autocast = False):
    monkeypatch.setenv("UNSLOTH_CPU_KEEP_4BIT_ROLLOUT_PACKS", "0")
    with torch.autocast("cpu", torch.bfloat16, enabled = autocast):
        out = _generate(model)
    monkeypatch.delenv("UNSLOTH_CPU_KEEP_4BIT_ROLLOUT_PACKS")
    assert not dd._ANSWERS
    return out


@pytest.fixture
def float32_cpu(monkeypatch):
    if not fp16_decode.fp16_decode_available():
        pytest.skip(reason = "this torch build has no FBGEMM fp16 kernel for this CPU")
    monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: False)


def test_bf16_answers_share_one_unpacking_and_keep_their_bits(monkeypatch):
    monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: True)
    model = _model("gguf").eval()
    want = _exact(model, monkeypatch, True)
    layers = _reset(model)
    with torch.autocast("cpu", torch.bfloat16):
        answers = [_generate(model) for _ in range(3)]
    assert {m.decodes for m in layers} == {1} and not dd._KEPT
    assert {dd._ANSWERS[m][2].dtype for m in layers} == {torch.bfloat16}
    assert all(torch.equal(tokens, want[0]) and torch.equal(logits, want[1]) for tokens, logits in answers)
    assert not any("forward" in m.__dict__ for m in model.modules())


@pytest.mark.parametrize("kind", ["gguf", "bnb"])
def test_float32_first_answer_exact_then_packs(monkeypatch, float32_cpu, kind):
    model = _model(kind).eval()
    layers = _layers(model)
    if not layers:
        pytest.skip(reason = "bitsandbytes answers with its own CPU kernel here")
    want = _exact(model, monkeypatch)
    _reset(model)
    first = _generate(model)
    assert torch.equal(first[0], want[0]) and torch.equal(first[1], want[1])
    assert not dd._KEPT and not dd._ANSWERS
    later = [_generate(model) for _ in range(4)]
    assert all(dd._KEPT[m][1] == "fbgemm" for m in layers) and not dd._ANSWERS
    if kind == "gguf":
        assert {m.decodes for m in layers} == {3}
    for tokens, logits in later:
        assert torch.equal(tokens, want[0]) and torch.allclose(logits, want[1], atol = 2e-3)


def test_a_few_layers_are_packed_after_each_answer(monkeypatch, float32_cpu):
    """Packing takes a share of the time of the answer, so that no answer is much slower than the one before."""
    now, packs, fits = [0.0], [], dd._fits_fp16

    class Clock:
        perf_counter = staticmethod(lambda: now[0])
    monkeypatch.setattr(dd, "time", Clock)
    monkeypatch.setattr(dd, "_PACKING_SHARE", 0.1)
    monkeypatch.setattr(dd, "_fits_fp16", lambda weight: now.__setitem__(0, now[0] + 1) or fits(weight))  # 1 s per layer
    model = _model("gguf").eval()
    want, layers = _exact(model, monkeypatch), _layers(model)
    head = type(model.model).forward

    def forward(self, *args, **kwargs):
        now[0] += 45 / 8  # 8 tokens
        return head(self, *args, **kwargs)
    monkeypatch.setattr(type(model.model), "forward", forward)
    _reset(model)
    for _ in range(6):
        got = _generate(model)
        packs.append(len(dd._KEPT))
        assert torch.equal(got[0], want[0]) and torch.allclose(got[1], want[1], atol = 2e-3)
    assert packs == [0, 0, 5, 10, 14, 14]
    assert sum(m.decodes for m in layers) == 14 + 14 + 14 + 9 + 4  # packed from the weights that the answer unpacked


@pytest.mark.parametrize("missing, packed", [(0.0, False), (0.2, False), (0.3, True), (1.0, True)])
def test_the_first_answer_packs_when_its_weights_do_not_fit(monkeypatch, float32_cpu, missing, packed):
    """8 tokens: packing pays when at least a quarter of the weights would be unpacked for each of them."""
    model = _model("gguf").eval()
    size = 4 * sum(m.in_features * m.out_features for m in _layers(model))
    original = dd.dense_decode._eligible
    monkeypatch.setattr(dd.dense_decode, "_eligible", lambda self: (original(self)[0], size * (1 - missing)))
    want = _exact(model, monkeypatch)
    got = _generate(model)
    assert (len(dd._KEPT) == 14) == packed
    assert torch.equal(got[0], want[0]) and torch.allclose(got[1], want[1], atol = 2e-3)


def test_a_layer_fp16_cannot_hold_stays_in_float32(monkeypatch, float32_cpu):
    model = _model("gguf").eval()
    up, down = model.model.layers[0].mlp.up_proj, model.model.layers[0].mlp.down_proj
    up.scale, up.low, down.scale, down.low = up.scale * 1e6, up.low * 1e6, down.scale / 1e6, down.low / 1e6
    want = _exact(model, monkeypatch)
    _generate(model), _generate(model), _generate(model)
    got = _generate(model)
    assert dd._KEPT[up][2] is None and dd._KEPT[down][2] is None
    assert torch.equal(got[0], want[0]) and torch.allclose(got[1], want[1], atol = 2e-3)


@pytest.mark.parametrize("stay", [0.5, 0])
def test_what_does_not_fit_goes_after_the_answer(monkeypatch, stay):
    monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: True)
    model = _model("gguf").eval()
    want = _exact(model, monkeypatch, True)
    layers = _reset(model)
    size = 2 * sum(m.in_features * m.out_features for m in layers)
    monkeypatch.setattr(dd, "_kept_room", lambda temporary = False: stay * size)
    with torch.autocast("cpu", torch.bfloat16):
        got = _generate(model)
    assert {m.decodes for m in layers} == {1}  # still once per answer
    held = sum(2 * m.in_features * m.out_features for m in layers if m in dd._ANSWERS)
    assert held <= stay * size and (held > 0) == (stay > 0)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


def test_without_room_the_weights_are_unpacked_for_each_token(monkeypatch):
    model = _model("gguf").eval()
    want = _exact(model, monkeypatch)
    monkeypatch.setattr(runtime, "available_ram", lambda: 1 << 30)
    layers = _reset(model)
    got = _generate(model)
    assert {m.decodes for m in layers} == {8} and not dd._ANSWERS
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("why", ["for_training", "train", "another model", "merged save", "RAM is short"])
def test_when_the_ram_is_given_back(monkeypatch, float32_cpu, why, bf16):
    monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: bf16)
    model, kept = _model("gguf").eval(), dd._ANSWERS if bf16 else dd._KEPT

    def answers(count = 3):
        with torch.autocast("cpu", torch.bfloat16, enabled = bf16):
            for _ in range(count):
                _generate(model)
    answers()
    assert len(kept) == 14
    if why == "for_training":
        loader.FastCPUModel.for_training(model)
        assert len(kept) == (0 if bf16 else 14)  # rollouts use the packs
        return
    elif why == "train":
        with kept_weights.kept_training_weights(None):
            assert not kept
            answers()  # in a callback of the trainer
            assert not kept
        answers()
        assert len(kept) == 14
        return
    elif why == "another model":
        with pytest.raises(Exception):
            loader.FastCPUModel.from_pretrained("no/such/folder/here")
    elif why == "merged save":
        loader._release_rollout_packs(model)
    else:
        monkeypatch.setattr(runtime, "available_ram", lambda: 1 << 20)
        answers(1)
    assert not kept


@pytest.mark.parametrize("bf16", [False, True])
def test_a_changed_weight_is_unpacked_again(monkeypatch, float32_cpu, bf16):
    monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: bf16)
    model = _model("gguf").eval()

    def answer():
        with torch.autocast("cpu", torch.bfloat16, enabled = bf16):
            return _generate(model)
    answer(), answer(), answer()
    layer = _layers(model)[3]
    with torch.no_grad():
        layer.weight_packed.copy_(255 - layer.weight_packed)
    kept = runtime.kept_beside_steps
    monkeypatch.setattr(kept, "low", 1 << 30)
    got = answer()
    if not bf16:  # the old pack gave its room back, and the layer is packed again after this answer
        assert kept.low == (1 << 30) + runtime._local_world_size() * 2 * layer.in_features * layer.out_features
        assert dd._is_current(dd._KEPT[layer], layer, "gguf") and dd._KEPT[layer][2] is not None
    dd.release_kept_packs(model)
    want = _exact(model, monkeypatch, bf16)
    assert torch.equal(got[0], want[0]) and torch.allclose(got[1], want[1], atol = 2e-3)


@pytest.mark.parametrize("bf16", [False, True])
def test_kept_in_inference_mode_and_the_model_still_trains(monkeypatch, float32_cpu, bf16):
    monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: bf16)
    model = _model("gguf").eval()
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16, enabled = bf16):
        _generate(model), _generate(model), _generate(model)
    assert len(dd._ANSWERS if bf16 else dd._KEPT) == 14 and not any(e[2].is_inference() for e in dd._ANSWERS.values())
    assert _generate(model)[0].shape == (2, 14)
    layer = _layers(model)[0]
    x = torch.randn(2, 5, layer.in_features, requires_grad = True)
    layer(x).sum().backward()
    assert x.grad is not None and isinstance(layer, PackedLinear)


def test_the_pause_after_an_answer_packs_all_layers(monkeypatch, float32_cpu):
    monkeypatch.setattr(dd, "_PAUSE_S", 0)
    monkeypatch.setattr(dd, "_PACKING_SHARE", 0)
    model = _model("gguf").eval()
    want = _exact(model, monkeypatch)
    layers = _reset(model)
    first = _generate(model)
    assert torch.equal(first[0], want[0]) and torch.equal(first[1], want[1])
    dd._BACKGROUND[0].join()
    assert len(dd._KEPT) == 14 and {m.decodes for m in layers} == {2}
    got = _generate(model)
    assert {m.decodes for m in layers} == {2} and dd._BACKGROUND == [None, None]
    assert torch.equal(got[0], want[0]) and torch.allclose(got[1], want[1], atol = 2e-3)


@pytest.mark.parametrize("why", ["next answer", "train", "for_training", "another model", "fork", "no room"])
def test_packing_in_the_pause_ends_when_something_else_starts(monkeypatch, float32_cpu, why):
    """It has packed one group of layers and waits in the second one."""
    reached, build, model = threading.Event(), dd._build_fbgemm, _model("gguf").eval()

    def slow(found, rows, *args, **kwargs):
        build(found, rows, *args, **kwargs)
        if len(dd._KEPT) > len(found):
            reached.set()
            dd._BACKGROUND[1].wait(30)
    if why == "no room":
        size = 2 * sum(m.in_features * m.out_features for m in _layers(model))
        monkeypatch.setattr(dd, "_kept_room", lambda temporary = False: size // 2 - 2 * dd._numel([(m, 0) for m in dd._KEPT]))
    else:
        monkeypatch.setattr(dd, "_build_fbgemm", slow)
    monkeypatch.setattr(dd, "_PAUSE_S", 0)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)  # two layers at a time
    _generate(model)
    thread = dd._BACKGROUND[0]
    if why == "no room":
        thread.join(30)
        assert 0 < len(dd._KEPT) <= 7 and not thread.is_alive()
        return
    assert reached.wait(30)
    monkeypatch.setattr(dd, "_PAUSE_S", 1e5)
    if why == "next answer":
        _generate(model)
        assert len(dd._KEPT) == 4
    elif why == "train":
        with kept_weights.kept_training_weights(None):
            assert not dd._KEPT
    elif why == "for_training":
        loader.FastCPUModel.for_training(model)
    elif why == "another model":
        with pytest.raises(Exception):
            loader.FastCPUModel.from_pretrained("no/such/folder/here")
    elif not hasattr(os, "fork"):
        pytest.skip(reason = "no fork on this system")
    else:
        child = os.fork()
        if child == 0:
            os._exit(0)
        os.waitpid(child, 0)
    assert not thread.is_alive()


class _Paused:
    """Packing in the pause, held inside of the layer ``at``: after it was unpacked, before its pack is kept."""

    def __init__(self, monkeypatch, at = 3):
        self.reached, self.go_on, fits, count = threading.Event(), threading.Event(), dd._fits_fp16, [0]

        def held(weight):
            count[0] += 1
            if count[0] == at:
                self.reached.set()
                assert self.go_on.wait(60)
            return fits(weight)
        monkeypatch.setattr(dd, "_fits_fp16", held)
        monkeypatch.setattr(dd, "_PAUSE_S", 0)
        monkeypatch.setattr(torch, "get_num_threads", lambda: 2)  # two layers at a time

    def __enter__(self):
        self.thread = dd._BACKGROUND[0]
        assert self.reached.wait(60)
        return self

    def __exit__(self, *exc):
        self.go_on.set()
        self.thread.join(60)
        assert not self.thread.is_alive()


@pytest.mark.parametrize("how", ["new weight", "in place", "to"])
def test_a_weight_that_changes_while_it_is_packed(monkeypatch, float32_cpu, how):
    paused, model = _Paused(monkeypatch), _model("gguf").eval()
    layers = _layers(model)
    _generate(model)
    with paused:
        for layer in layers[:4]:  # packed, being packed and not packed yet
            if how == "in place":
                with torch.no_grad():
                    layer.weight_packed.copy_(255 - layer.weight_packed)
            else:
                layer.weight_packed = torch.nn.Parameter(255 - layer.weight_packed, requires_grad = False)
        if how == "to":
            model.to(torch.device("cpu"))
    got = _generate(model)
    dd.release_kept_packs(model)
    want = _exact(model, monkeypatch)
    assert torch.equal(got[0], want[0]) and torch.allclose(got[1], want[1], atol = 2e-3)


@pytest.mark.parametrize("change", ["merge_and_unload", "merge", "unload", "set_adapter", "load_adapter", "delete_adapter"])
def test_peft_changes_while_the_layers_are_packed(monkeypatch, float32_cpu, tmp_path, change):
    peft = pytest.importorskip("peft")
    bnb = pytest.importorskip("bitsandbytes")
    base = _model("bnb").eval()
    for module in base.modules():
        if isinstance(module, bnb.nn.Linear4bit):
            module.support_avx512bf16_for_cpu = False  # else bitsandbytes packs the weight for its own kernel
    if not _layers(base):
        pytest.skip(reason = "bitsandbytes answers with its own CPU kernel here")
    base.is_loaded_in_4bit = True  # as from_pretrained marks it: PEFT merges into nf4
    config = lambda: peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj", "up_proj"], init_lora_weights = False)
    torch.manual_seed(0)
    model = peft.get_peft_model(base, config(), adapter_name = "one")
    model.add_adapter("two", config())
    model.save_pretrained(str(tmp_path), selected_adapters = ["two"])
    model.eval()
    paused = _Paused(monkeypatch)
    _generate(model)
    with paused:
        if change == "load_adapter":
            model.load_adapter(str(tmp_path / "two"), "three")
            model.set_adapter("three")
        elif change == "delete_adapter":
            model.delete_adapter("one")
            model.set_adapter("two")
        elif change == "set_adapter":
            model.set_adapter("two")
        elif change == "merge":
            model.merge_adapter()
        else:
            model = getattr(model, change)()
    model.eval()
    got = _generate(model)
    dd.release_kept_packs(model)
    want = _exact(model, monkeypatch)
    assert torch.equal(got[0], want[0]) and torch.allclose(got[1], want[1], atol = 2e-3)


def test_a_deleted_model_is_gone_while_its_layers_are_packed(monkeypatch, float32_cpu):
    paused, model = _Paused(monkeypatch), _model("gguf").eval()
    _generate(model)
    refs = [weakref.ref(m) for m in _layers(model)]
    with paused:
        del model
        gc.collect()
        assert sum(ref() is not None for ref in refs) <= 3  # the ones that it unpacks at this moment
    gc.collect()
    assert not any(ref() is not None for ref in refs) and not dd._KEPT


def test_an_error_while_packing_stays_silent(monkeypatch, float32_cpu, capfd):
    monkeypatch.setattr(dd, "_PAUSE_S", 0)
    model = _model("gguf").eval()
    want = _exact(model, monkeypatch)
    raised = []
    monkeypatch.setattr(threading, "excepthook", lambda args: raised.append(args))
    monkeypatch.setattr(dd, "_fits_fp16", lambda weight: 1 / 0)
    _generate(model)
    dd._BACKGROUND[0].join(60)
    got = _generate(model)
    dd._BACKGROUND[0].join(60)
    out = capfd.readouterr()
    assert not raised and "Traceback" not in out.err + out.out and not dd._KEPT
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


def test_two_threads_ask_at_once(monkeypatch, float32_cpu):
    """Two models, and both threads the first one: the same answers, and never more than one packing thread."""
    monkeypatch.setattr(dd, "_PAUSE_S", 0)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)  # two layers at a time
    models = [_model("gguf").eval(), _model("gguf").eval()]
    want, failed, most = _exact(models[0], monkeypatch), [], [0]

    def ask(which):
        try:
            for i in range(8):
                tokens, logits = _generate(models[which if i % 2 else 0])
                assert torch.equal(tokens, want[0]) and torch.allclose(logits, want[1], atol = 2e-3)
                most[0] = max(most[0], sum(t.name == "unsloth-pack-weights" for t in threading.enumerate()))
        except BaseException as error:
            failed.append(error)
    threads = [threading.Thread(target = ask, args = (i,)) for i in range(2)]
    [t.start() for t in threads]
    [t.join(120) for t in threads]
    assert not failed and most[0] <= 1 and dd._ANSWERING == [0]
    assert not any("forward" in m.__dict__ for model in models for m in model.modules())
    _generate(models[0])
    if dd._BACKGROUND[0] is not None:
        dd._BACKGROUND[0].join(60)
    got = _generate(models[0])
    assert len([m for m in _layers(models[0]) if m in dd._KEPT]) == 14
    assert torch.equal(got[0], want[0]) and torch.allclose(got[1], want[1], atol = 2e-3)


def test_nothing_is_packed_while_another_answer_runs(monkeypatch, float32_cpu):
    monkeypatch.setattr(dd, "_PAUSE_S", 0)
    first, second = _model("gguf").eval(), _model("gguf").eval()
    with dd.dense_decode(second, 8, 2):
        _generate(first)
        assert dd._BACKGROUND == [None, None]


def test_packing_in_pauses_is_off_unless_asked_for(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CPU_PACK_IN_PAUSES")
    assert not dd._packs_in_pauses()
    for setting, packs in (("1", True), ("on", True), ("0", False), ("off", False)):
        monkeypatch.setenv("UNSLOTH_CPU_PACK_IN_PAUSES", setting)
        assert dd._packs_in_pauses() == packs


@pytest.mark.parametrize("why", ["switch", "all packs off", "GPU"])
def test_no_packing_thread(monkeypatch, float32_cpu, why):
    monkeypatch.setattr(dd, "_PAUSE_S", 0)
    model = _model("gguf").eval()
    if why == "switch":
        monkeypatch.setenv("UNSLOTH_CPU_PACK_IN_PAUSES", "0")
        _generate(model)
    elif why == "all packs off":
        monkeypatch.setenv("UNSLOTH_CPU_KEEP_4BIT_ROLLOUT_PACKS", "0")
        _generate(model)
    else:
        with dd.dense_decode(model.to("meta"), 8, 2) as decode:
            assert decode.active == 0  # no layer on another device is touched
    assert dd._BACKGROUND == [None, None] and not dd._KEPT


def test_the_import_starts_no_thread():
    code = "import threading; from unsloth_zoo.cpu import dense_decode as dd; print([t.name for t in threading.enumerate()], dd._BACKGROUND)"
    run = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, timeout = 300)
    assert "unsloth-pack-weights" not in run.stdout and "[None, None]" in run.stdout, run.stderr[-2000:]


def test_python_exits_while_layers_are_packed():
    code = """
import sys, torch
sys.path.insert(0, sys.argv[1])
from test_cpu_dense_decode import _generate, _model
from unsloth_zoo.cpu import dense_decode as dd, runtime
runtime.cpu_bf16_supported = lambda: False
runtime.available_ram = lambda: 64 << 30
dd._PAUSE_S, dd._packs_in_pauses = 0, lambda: True
build = dd._build_fbgemm
def many(found, rows, *args, **kwargs):
    for _ in range(2000):
        build(found, rows, *args, **kwargs)
        if dd._BACKGROUND[1].is_set():
            break
dd._build_fbgemm = many
_generate(_model("gguf").eval())
assert dd._BACKGROUND[0].is_alive()
print("END", flush = True)
"""
    if not fp16_decode.fp16_decode_available():
        pytest.skip(reason = "this torch build has no FBGEMM fp16 kernel for this CPU")
    run = subprocess.run([sys.executable, "-c", code, os.path.dirname(__file__)], capture_output = True, text = True, timeout = 300)
    assert run.returncode == 0 and "END" in run.stdout, run.stdout[-500:] + run.stderr[-2000:]
