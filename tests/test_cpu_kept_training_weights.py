# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import gc
import weakref

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from test_cpu_dense_decode import PackedLinear, _generate, _model  # noqa: E402
from unsloth_zoo.cpu import dense_decode as dd  # noqa: E402
from unsloth_zoo.cpu import kept_weights as kw  # noqa: E402
from unsloth_zoo.cpu import runtime  # noqa: E402


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for name in ("UNSLOTH_CPU_KEEP_4BIT_TRAINING_WEIGHTS", "UNSLOTH_CPU_DENSE_DECODE", "UNSLOTH_CPU_KEEP_4BIT_ROLLOUT_PACKS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(runtime, "available_ram", lambda: 64 << 30)
    monkeypatch.setattr(runtime, "kept_beside_steps", runtime._KeptBesideSteps())
    monkeypatch.setattr(dd, "_KEPT", weakref.WeakKeyDictionary())  # packs of an earlier test's model take room too


def _lora(kind):
    model = _model(kind).train()
    torch.manual_seed(1)
    adapters = []
    for module in [m for m in model.modules() if dd._kind(m) is not None]:
        a = torch.randn(module.in_features, 4)
        b = torch.nn.Parameter(torch.randn(4, module.out_features) * 1e-2)
        adapters.append(b)
        module.register_forward_hook(lambda m, args, y, a = a, b = b: y + (args[0].to(a.dtype) @ a @ b).to(y.dtype))
    return model, adapters


def _steps(model, adapters, autocast = False, count = 5):
    ids, out = torch.arange(1, 25).view(2, 12), []
    for _ in range(count):
        with torch.autocast("cpu", torch.bfloat16, enabled = autocast):
            loss = model(input_ids = ids, labels = ids).loss
        loss.backward()
        out += [loss.detach()] + [b.grad.clone() for b in adapters]
        with torch.no_grad():
            for b in adapters:
                b -= 0.1 * b.grad
                b.grad = None
    return out


def _warm(model):
    ids = torch.arange(1, 25).view(2, 12)
    for _ in range(3):
        model(input_ids = ids, labels = ids).loss.backward()


def _packed(model):
    return [m for m in model.modules() if dd._kind(m) is not None]


@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("kind", ["gguf", "bnb"])
def test_same_losses_and_gradients(monkeypatch, kind, autocast):
    monkeypatch.setenv("UNSLOTH_CPU_KEEP_4BIT_TRAINING_WEIGHTS", "1")
    want = _steps(*_lora(kind), autocast = autocast)
    model, adapters = _lora(kind)
    if kind == "bnb" and autocast:
        for m in _packed(model):  # as the loader sets it on a CPU with bf16
            m.compute_dtype = torch.bfloat16
        reference, reference_adapters = _lora(kind)
        for m in _packed(reference):
            m.compute_dtype = torch.bfloat16
        want = _steps(reference, reference_adapters, autocast = True)
    before = kw.ENGAGED[0]
    with kw.kept_training_weights(model):
        got = _steps(model, adapters, autocast = autocast)
    assert kw.ENGAGED[0] - before == 3 * 14
    assert len(got) == len(want) and all(torch.equal(a, b) for a, b in zip(got, want))
    if kind == "gguf":
        assert {m.decodes for m in _packed(model)} == {2 + 1}  # two watched steps
    assert not any("forward" in m.__dict__ for m in model.modules())


@pytest.mark.parametrize("platform, setting, kept", [
    ("linux", None, {"gguf"}), ("darwin", None, {"gguf"}), ("win32", None, {"gguf", "bnb"}),
    ("linux", "1", {"gguf", "bnb"}), ("win32", "0", set()), ("linux", "0", set()),
])
def test_nf4_is_kept_by_default_only_on_windows(monkeypatch, platform, setting, kept):
    from types import SimpleNamespace
    monkeypatch.setattr(kw, "sys", SimpleNamespace(platform = platform))
    if setting is not None:
        monkeypatch.setenv("UNSLOTH_CPU_KEEP_4BIT_TRAINING_WEIGHTS", setting)
    for kind in ("gguf", "bnb"):
        model, adapters = _lora(kind)
        before = kw.ENGAGED[0]
        with kw.kept_training_weights(model):
            _steps(model, adapters)
        assert (kw.ENGAGED[0] > before) == (kind in kept), kind


@pytest.mark.parametrize("why", ["switch", "RAM"])
def test_nothing_is_kept(monkeypatch, why):
    model, adapters = _lora("gguf")
    if why == "switch":
        monkeypatch.setenv("UNSLOTH_CPU_KEEP_4BIT_TRAINING_WEIGHTS", "0")
    else:
        monkeypatch.setattr(runtime, "available_ram", lambda: 4 * 1000)
    before = kw.ENGAGED[0]
    with kw.kept_training_weights(model):
        _steps(model, adapters)
    assert kw.ENGAGED[0] == before and min(m.decodes for m in _packed(model)) == 5


@pytest.mark.parametrize("limit", ["share", "peak"])
def test_as_many_layers_as_fit(monkeypatch, limit):
    model, adapters = _lora("gguf")
    sizes = [4 * m.in_features * m.out_features for m in _packed(model)]
    if limit == "share":
        monkeypatch.setattr(runtime, "copy_ram_reserve", lambda: 0)
        monkeypatch.setattr(runtime, "training_ram_reserve", lambda: 0)
        monkeypatch.setattr(runtime, "available_ram", lambda: int(sum(sizes) / 2 / dd._KEPT_RAM_SHARE))
    else:
        low = iter([runtime.training_ram_reserve() + sum(sizes) // 2])
        monkeypatch.setattr(runtime, "available_ram", lambda: next(low, 64 << 30))
    want = _steps(*_lora("gguf"))
    with kw.kept_training_weights(model):
        got = _steps(model, adapters)
        kept = [m.forward._unsloth_kept_weight[2] for m in _packed(model)]
        assert 0 < sum(w.numel() * 4 for w in kept if w is not None) <= sum(sizes) // 2
    assert all(torch.equal(a, b) for a, b in zip(got, want))


def test_rollouts_inside_training(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_KEEP_4BIT_ROLLOUT_PACKS", "0")
    model, adapters = _lora("gguf")
    tokens, logits = _generate(model)
    with kw.kept_training_weights(model):
        ids = torch.arange(1, 25).view(2, 12)
        _warm(model)
        for m in _packed(model):
            m.decodes = 0
        inside = _generate(model)
        assert {m.decodes for m in _packed(model)} == {0}
        assert all(hasattr(m.forward, "_unsloth_kept_weight") for m in _packed(model))
        model(input_ids = ids, labels = ids).loss.backward()
        assert {m.decodes for m in _packed(model)} == {0}
    assert torch.equal(inside[0], tokens) and torch.equal(inside[1], logits)


def test_packs_and_training_weights_share_the_room(monkeypatch):
    model, adapters = _lora("gguf")
    layers = _packed(model)
    total = sum(m.in_features * m.out_features for m in layers)
    held, built = {"packs": 0}, []
    monkeypatch.setattr(runtime, "copy_ram_reserve", lambda: 0)
    monkeypatch.setattr(runtime, "training_ram_reserve", lambda: 0)
    free = int(5 * total / dd._KEPT_RAM_SHARE)  # room for the float32 weights (4 bytes) and half the packs (2 bytes)
    monkeypatch.setattr(runtime, "available_ram", lambda: free - dd._TRAINING_BYTES[0] - held["packs"])
    with kw.kept_training_weights(model):
        _steps(model, adapters)
        assert dd._TRAINING_BYTES[0] == 4 * total and abs(dd._kept_room() - total) <= 2
        monkeypatch.setattr(dd, "_build_fbgemm", lambda fitting, rows: built.extend(m for m, _ in fitting))
        dd._kept_packs([(m, "gguf") for m in layers], "fbgemm", 2)
        assert 0 < sum(2 * m.in_features * m.out_features for m in built) <= total + 2
    assert dd._TRAINING_BYTES[0] == 0
    held["packs"] = 2 * total
    with kw.kept_training_weights(model):  # packs from before the training are gone now
        for m in layers:
            monkeypatch.setitem(dd._KEPT, m, (None, "fbgemm", object()))
        _steps(model, adapters)
        assert 0 < dd._TRAINING_BYTES[0] <= 3 * total
    assert dd._TRAINING_BYTES[0] == 0


def test_a_changed_weight_is_unpacked_again_and_leaving_frees_them():
    model, adapters = _lora("gguf")
    ids = torch.arange(1, 25).view(2, 12)
    layer = _packed(model)[0]
    with kw.kept_training_weights(model):
        _warm(model)
        first = model(input_ids = ids).logits.detach()
        weight = weakref.ref(layer.forward._unsloth_kept_weight[2])
        with torch.no_grad():
            layer.weight_packed.copy_(layer.weight_packed.flip(0))
        second = model(input_ids = ids).logits.detach()
        want = _lora("gguf")[0]
        with torch.no_grad():
            _packed(want)[0].weight_packed.copy_(layer.weight_packed)
        assert not torch.equal(first, second) and torch.equal(second, want(input_ids = ids).logits.detach())
        weight = weakref.ref(layer.forward._unsloth_kept_weight[2])
    gc.collect()
    assert weight() is None


@pytest.mark.parametrize("kind", ["gguf", "bnb"])
def test_checkpointed_layers_change_over_between_steps(monkeypatch, kind):
    """The third use can be a recompute: it must save what the forward saved, or torch raises."""
    from torch.utils.checkpoint import checkpoint
    monkeypatch.setenv("UNSLOTH_CPU_KEEP_4BIT_TRAINING_WEIGHTS", "1")

    class Function(torch.autograd.Function):  # as unsloth's packed Linear: saves the blocks, not the weight
        @staticmethod
        def forward(ctx, x, packed, layer):
            ctx.layer = layer
            ctx.save_for_backward(packed)
            return torch.nn.functional.linear(x, layer.dequantize_weight(x.dtype))

        @staticmethod
        def backward(ctx, grad):
            ctx.saved_tensors
            return grad @ ctx.layer.dequantize_weight(grad.dtype), None, None
    monkeypatch.setattr(PackedLinear, "forward", lambda self, x: Function.apply(x, self.weight_packed, self))

    class Trainer:
        def __init__(self, model):
            self.layers = [m for m in _packed(model) if m.in_features == m.out_features]

        def block(self, x):
            for layer in self.layers:
                x = torch.tanh(layer(x))
            return x

        def training_step(self, forwards):
            x = torch.linspace(-1, 1, 384).view(2, 3, 64).requires_grad_()
            if not forwards:
                self.block(x).sum().backward()
                return x.grad
            sum(checkpoint(self.block, x * (i + 1), use_reentrant = False).sum() for i in range(forwards)).backward()
            return x.grad

    def run(keep):
        model = _lora(kind)[0]
        trainer = Trainer(model)
        with kw.kept_training_weights(model if keep else None, trainer):
            return [trainer.training_step(forwards) for forwards in (0, 3, 2, 1)], trainer
    want, before = run(False)[0], kw.ENGAGED[0]
    got, trainer = run(True)
    assert kw.ENGAGED[0] - before == len(trainer.layers) * 2 * (2 + 1)  # the last two steps, forward and recompute
    assert all(torch.equal(a, b) for a, b in zip(got, want)) and "training_step" not in vars(trainer)


def test_a_new_weight_at_the_old_address_is_unpacked_again():
    """PEFT's merge and unmerge put a new weight on the layer, often where the old one was."""
    model, _ = _lora("gguf")
    layer = _packed(model)[0]
    with kw.kept_training_weights(model):
        _warm(model)
        old = layer.weight_packed
        layer.weight_packed = torch.nn.Parameter(old.data, requires_grad = False)
        with torch.no_grad():
            old.data.copy_(old.data.flip(0))
        assert dd._key(layer, "gguf") == layer.forward._unsloth_kept_weight[0]
        x = torch.randn(2, 5, layer.in_features)
        assert torch.equal(layer.forward(x), torch.nn.functional.linear(x, layer.weight))


def test_a_compiled_layer_reads_the_kept_weight():
    model, _ = _lora("gguf")
    layer = _packed(model)[0]
    x = torch.randn(2, 5, layer.in_features, requires_grad = True)
    with kw.kept_training_weights(model):
        for _ in range(3):
            want = layer(x)
        layer.decodes = 0
        got = torch.compile(lambda x: layer(x), backend = "eager")(x)
        assert layer.decodes == 0 and torch.equal(got, want)


def test_trainer_train_keeps_them(monkeypatch, tmp_path):
    from unsloth_zoo.cpu import trainer as cpu_trainer
    seen = []

    class Trainer:
        def train(self):
            seen.append([hasattr(m.__dict__.get("forward"), "_unsloth_kept_weight") for m in _packed(self.model)])
    cpu_trainer._patch_cpu_heap_reuse(Trainer)
    trainer = Trainer()
    trainer.model = _lora("gguf")[0]
    trainer.train()
    assert seen == [[True] * 14] and not any("forward" in m.__dict__ for m in trainer.model.modules())


def test_model_init_keeps_the_weights_of_the_model_that_trains(monkeypatch):
    from unsloth_zoo.cpu import trainer as cpu_trainer

    class Trainer:
        def __init__(self, model_init):
            self.model_init, self.model, self.alive = model_init, model_init(), []

        def training_step(self, model):
            model.train()
            out = _steps(model, model.adapters, count = 1)
            self.kept = [getattr(m.forward, "_unsloth_kept_weight", [None] * 3)[2] is not None for m in _packed(model)]
            return out

        def train(self):
            first = weakref.ref(self.model)
            self.model = self.model_init()
            gc.collect()
            self.alive.append(first() is not None)
            return sum((self.training_step(self.model) for _ in range(5)), [])

    def model_init():
        model, adapters = _lora("gguf")
        model.adapters = adapters
        return model.eval()

    want = _steps(*_lora("gguf"))
    cpu_trainer._patch_cpu_heap_reuse(Trainer)
    trainer = Trainer(model_init)
    for _ in range(2):
        got = trainer.train()
        assert all(torch.equal(a, b) for a, b in zip(got, want)) and len(got) == len(want)
        assert all(trainer.kept) and len(trainer.kept) == 14
        assert not any("forward" in m.__dict__ for m in trainer.model.modules())
    assert trainer.alive == [False, False] and "training_step" not in vars(trainer)
    assert dd._TRAINING_BYTES[0] == 0


def _grpo_like_run(model, adapters, rounds = 5):
    out, held, layers = [], [], _packed(model)

    class Trainer:
        def training_step(self):
            return _steps(model, adapters, count = 1)
    trainer = Trainer()
    with kw.kept_training_weights(model, trainer):
        for _ in range(rounds):
            tokens, logits = _generate(model)
            held.append(sum(dd._KEPT[m][2] is not None for m in layers if m in dd._KEPT))
            out += [tokens, logits] + trainer.training_step()
            held.append(dd._TRAINING_BYTES[0])
    return out, held


@pytest.mark.parametrize("usable, rollouts, training", [
    (2, 1, 1), (4, 1, 1), (8, 1.6, 1.6), (12, 2, 2.4), (16, 2, 3), (128, 2, 3), (None, 2, 3),
])
def test_the_ram_left_free(monkeypatch, usable, rollouts, training):
    monkeypatch.setattr(runtime, "_usable_ram", lambda: usable * 2 ** 30)
    assert runtime.copy_ram_reserve() == int(rollouts * 2 ** 30)
    assert runtime.training_ram_reserve() == int(training * 2 ** 30)
    line = int(min(1.5, 0.9 * rollouts) * 2 ** 30)
    assert line < runtime.copy_ram_reserve() <= runtime.training_ram_reserve()
    monkeypatch.setattr(runtime, "available_ram", lambda: line + 10)
    assert not runtime.ram_is_short()
    monkeypatch.setattr(runtime, "available_ram", lambda: line - 10)
    assert runtime.ram_is_short()
    monkeypatch.setattr(runtime, "available_ram", lambda: runtime.copy_ram_reserve() + 100)
    assert runtime.room_for_copies(0.5) == 100
    assert runtime.room_for_copies(1, temporary = True) == int(rollouts * 2 ** 30) - (1 << 30) + 100


@pytest.mark.parametrize("usable, free, kept", [
    (16, 3, 196), (16, 2.5, 120), (16, 2, 0), (8, 3, 196), (8, 2.5, 196), (8, 2.2, 145), (8, 1.6, 0), (4, 2.5, 196), (4, 1.5, 120), (4, 1, 0),
])
def test_how_many_layers_of_a_600m_model_are_kept(monkeypatch, usable, free, kept):
    """Qwen3-0.6B, 2 bytes per weight: 0.82 GB for its 196 layers."""
    class Layer:
        def __init__(self, in_features, out_features):
            self.in_features, self.out_features = in_features, out_features
    shapes = 28 * [(1024, 2048), (1024, 1024), (1024, 1024), (2048, 1024), (1024, 3072), (1024, 3072), (3072, 1024)]
    found = [(Layer(*shape), "gguf") for shape in shapes]
    monkeypatch.setattr(dd, "_KEPT", {})
    monkeypatch.setattr(runtime, "_usable_ram", lambda: usable << 30)
    monkeypatch.setattr(runtime, "available_ram", lambda: int(free * 2 ** 30))
    built = []
    monkeypatch.setattr(dd, "_build_fbgemm", lambda fitting, rows: built.extend(fitting))
    dd._kept_packs(found, "fbgemm", 4)
    assert len(built) == kept


def test_the_limit_of_a_container_is_the_usable_ram(monkeypatch):
    from unsloth_zoo import memory_budget
    monkeypatch.setattr(memory_budget, "_cgroup_memory_bounds", lambda: (5 << 30, 4 << 30))
    assert runtime.copy_ram_reserve() == 1 << 30


def test_temporary_copies_leave_1_gb(monkeypatch):
    monkeypatch.setattr(runtime, "_FEW_COPIES", 0)  # as before, all layers of this tiny model would be kept
    monkeypatch.setattr(runtime, "_usable_ram", lambda: 8 << 30)
    monkeypatch.setattr(runtime, "available_ram", lambda: runtime.copy_ram_reserve())
    model, adapters = _lora("gguf")
    for m in _packed(model):
        m.decodes = 0
    _generate(model)
    assert {m.decodes for m in _packed(model)} == {1} and not dd._KEPT


@pytest.mark.parametrize("limit", ["16 GB", "8 GB", "container"])
def test_without_room_nothing_is_kept(monkeypatch, limit):
    names = ("UNSLOTH_CPU_KEEP_4BIT_TRAINING_WEIGHTS", "UNSLOTH_CPU_DENSE_DECODE", "UNSLOTH_CPU_KEEP_4BIT_ROLLOUT_PACKS")
    for name in names:
        monkeypatch.setenv(name, "0")
    plain, adapters = _lora("gguf")
    want, _ = _grpo_like_run(plain, adapters)
    for name in names:
        monkeypatch.delenv(name)
    if limit == "container":
        monkeypatch.undo()
        for name in names:
            monkeypatch.delenv(name, raising = False)
        monkeypatch.setattr(runtime, "_cgroup_memory_headroom", lambda: 1 << 30)
        monkeypatch.setattr(runtime, "_usable_ram", lambda: 5 << 30)
        monkeypatch.setattr(dd, "_KEPT", weakref.WeakKeyDictionary())
        assert runtime.available_ram() <= 1 << 30
    else:
        monkeypatch.setattr(runtime, "_usable_ram", lambda: int(limit.split()[0]) << 30)
        monkeypatch.setattr(runtime, "available_ram", lambda: 1 << 30)
    model, adapters = _lora("gguf")
    got, held = _grpo_like_run(model, adapters)
    assert set(held) == {0}
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    assert [m.decodes for m in _packed(model)] == [m.decodes for m in _packed(plain)]


def test_copies_are_given_back_when_ram_gets_short(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_KEEP_4BIT_TRAINING_WEIGHTS", "1")
    free = [64 << 30]
    monkeypatch.setattr(runtime, "available_ram", lambda: free[0])
    monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: False)
    want, _ = _grpo_like_run(*_lora("gguf"))
    model, adapters = _lora("gguf")
    step = kw.kept_training_weights._count_steps

    def shrinking(self):
        step(self)
        inner = self.trainer.training_step

        def training_step(*args):
            if self._room.step == 3:
                assert dd._TRAINING_BYTES[0] > 0
                free[0] = (1 << 29)
            result = inner(*args)
            if free[0] < 1 << 30:
                assert not any(m in dd._KEPT for m in _packed(model)) and not dd._TRAINING_BYTES[0]
            return result
        self.trainer.training_step = training_step
    monkeypatch.setattr(kw.kept_training_weights, "_count_steps", shrinking)
    got, held = _grpo_like_run(model, adapters)
    assert held[-4:] == [held[-4], 0, 0, 0] and held[5] > 0
    losses = [i for i, value in enumerate(want) if value.dim() == 0]
    assert all(torch.equal(got[i], want[i]) for i in losses)


def test_the_ram_watcher_ends_when_copies_are_given_back(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_KEEP_4BIT_TRAINING_WEIGHTS", "1")
    model, adapters = _lora("gguf")

    class Trainer:
        def training_step(self):
            return _steps(model, adapters, count = 1)
    trainer = Trainer()
    with kw.kept_training_weights(model, trainer) as kept:
        monkeypatch.setattr(runtime, "available_ram", lambda: 64 << 30)
        trainer.training_step()
        assert kept._room.thread.is_alive()
        monkeypatch.setattr(runtime, "available_ram", lambda: 1 << 29)
        trainer.training_step()
        assert not kept._room.thread.is_alive() and not dd._TRAINING_BYTES[0]


@pytest.mark.parametrize("few, least, most", [(0, 3 * 2, 3 * 3), (runtime._FEW_COPIES, 1, 2)])
def test_the_heap_is_trimmed_once_per_rollout_and_per_training_step(monkeypatch, few, least, most):
    calls = []
    monkeypatch.setattr(runtime, "_FEW_COPIES", few)
    if few and runtime.cpu_bf16_supported():
        pytest.skip(reason = "a float32 model wants no copies on a CPU with bf16")
    libc = type("Libc", (), {"malloc_trim": lambda self, pad: calls.append(1) or 1})()
    monkeypatch.setattr(runtime, "_heap_reuse_eligible", lambda: (libc, "test"))
    monkeypatch.setattr(runtime, "_HEAP_REUSE_DEPTH", 1)
    monkeypatch.setattr(runtime, "available_ram", lambda: 1 << 20)  # short all the time
    _, held = _grpo_like_run(*_lora("gguf"), rounds = 3)
    assert set(held) == {0} and least <= len(calls) <= most
    monkeypatch.setattr(runtime, "available_ram", lambda: 64 << 30)
    calls.clear()
    _grpo_like_run(*_lora("gguf"), rounds = 4)
    assert len(calls) <= 1  # before the free RAM of the first steps is watched


def test_ram_is_short_reads_again_after_the_heap_was_trimmed(monkeypatch):
    readings = iter([1 << 20, 64 << 30])
    monkeypatch.setattr(runtime, "available_ram", lambda: next(readings))
    monkeypatch.setattr(runtime, "_trim_reused_heap", lambda: True)
    assert not runtime.ram_is_short()
    monkeypatch.setattr(runtime, "available_ram", lambda: 1 << 20)
    assert runtime.ram_is_short()
    monkeypatch.setattr(runtime, "available_ram", lambda: None)
    assert not runtime.ram_is_short()


def test_what_a_training_step_left_free_limits_new_copies(monkeypatch):
    monkeypatch.setattr(runtime, "_local_world_size", lambda: 1)
    monkeypatch.setattr(runtime, "_usable_ram", lambda: 16 << 30)
    kept, gb = runtime._KeptBesideSteps(), 1 << 30
    rollout = lambda: (kept.start_rollout(), kept.end_rollout())
    assert kept.room(5 * gb) == 5 * gb
    kept.note(3 * gb)
    kept.note(2 * gb)  # the second half of the same step
    kept.note(4 * gb)
    assert kept.room(5 * gb) == gb and kept.room(gb // 2) == gb // 2
    kept.changed(gb // 2)
    assert kept.room(5 * gb) == gb // 2  # also for a second rollout before the next step
    rollout()
    kept.note(3 * gb)
    assert kept.room(5 * gb) == 2 * gb
    copies = {name: gb // 4 for name in "abcd"}
    kept.shrink(list("abcd"), lambda name: copies.pop(name, 0))
    assert len(copies) == 4
    rollout()
    kept.note(gb // 2)
    assert kept.room(5 * gb) == 0
    kept.shrink(list("xabcdy"), lambda name: copies.pop(name, 0))
    assert set(copies) == {"a", "b"} and kept.room(5 * gb) == 0
    rollout()
    kept.note(5 * gb // 8)  # half a GB was dropped, an eighth arrived: something else takes the RAM
    kept.shrink(list("abcd"), lambda name: copies.pop(name, 0))
    assert kept.futile and set(copies) == {"a", "b"}
    rollout()
    monkeypatch.setattr(runtime, "available_ram", lambda: 64 * gb)
    kept.start_step()
    assert kept.watcher is None and kept.room(5 * gb) == 5 * gb
    kept.end_step()
    assert kept.room(5 * gb) == 5 * gb


@pytest.mark.parametrize("world", [1, 2, 4])
def test_the_copies_of_all_local_processes_share_what_a_step_left_free(monkeypatch, world):
    monkeypatch.setattr(runtime, "_local_world_size", lambda: world)
    monkeypatch.setattr(runtime, "_usable_ram", lambda: 16 << 30)
    monkeypatch.setattr(runtime, "available_ram", lambda: 64 << 30)
    kept, gb, copies = runtime._KeptBesideSteps(), 1 << 30, {}
    kept.reset(training = True)
    kept.note(3 * gb)  # 1 GB stays free
    for _ in range(4):  # rollouts without a training step in between, such as an evaluation
        missing = [(layer, gb // 16) for layer in range(64) if layer not in copies]
        copies.update(dict.fromkeys(kept.fitting(missing, sum(copies.values()), lambda temporary: 64 * gb), gb // 16))
        assert world * sum(copies.values()) == 2 * gb
    kept.start_rollout(), kept.end_rollout()
    kept.note(gb // 2)
    kept.shrink(sorted(copies), copies.pop)
    assert world * sum(copies.values()) == 3 * gb // 2 and kept.low == gb


def test_the_rollout_inside_a_training_step_is_not_measured(monkeypatch):
    monkeypatch.setattr(runtime, "_usable_ram", lambda: 16 << 30)
    kept, gb, free, trims = runtime._KeptBesideSteps(), 1 << 30, [3 << 30], []
    monkeypatch.setattr(runtime, "available_ram", lambda: free[0])
    monkeypatch.setattr(runtime, "_trim_reused_heap", lambda: trims.append(1))
    kept.start_step()
    assert kept.temporary_room(5 * gb) == 5 * gb
    free[0] = gb // 4  # while the rollout holds 1 GB of unpacked weights
    kept.start_rollout()
    kept.start_rollout(), kept.end_rollout()  # PEFT's generate calls the model's
    kept.unpacked = gb
    kept._stop, stop = lambda: free.__setitem__(0, 2 * gb) or stop(), kept._stop
    kept.end_rollout()
    del kept._stop
    assert kept.watcher is not None and kept.rollout_low == gb // 4
    kept.end_step()
    assert kept.low == 2 * gb and kept.watcher is None and len(trims) == 3
    monkeypatch.setattr(runtime, "_local_world_size", lambda: 1)
    assert kept.temporary_room(5 * gb) == gb // 4  # 0.75 GB less, so that 1 GB stays free
    assert kept.temporary_room(gb // 8) == gb // 8
    kept.changed(-gb // 2)
    assert kept.temporary_room(5 * gb) == 3 * gb // 4
    kept.start_rollout()
    kept.end_rollout()  # outside a step, e.g. evaluation
    assert kept.watcher is None and kept.temporary_room(5 * gb) == 5 * gb


def test_as_before_without_room_the_layers_stay_unwrapped(monkeypatch):
    model, _ = _lora("gguf")
    layers = _packed(model)
    monkeypatch.setattr(runtime, "available_ram", lambda: 1 << 30)
    for as_before in (False, True):
        runtime.kept_beside_steps.as_before = as_before
        with dd.dense_decode(model, 8, 2) as decode:
            assert (decode.active == 0) == as_before
            assert any("forward" in m.__dict__ for m in layers) != as_before


def test_when_hardly_any_copy_fits_it_is_as_before(monkeypatch):
    gb, free, trims = 1 << 30, [int(1.42 * 2 ** 30)], []
    monkeypatch.setattr(runtime, "_usable_ram", lambda: 8 << 30)
    monkeypatch.setattr(runtime, "_local_world_size", lambda: 1)
    monkeypatch.setattr(runtime, "available_ram", lambda: free[0])
    monkeypatch.setattr(runtime, "_trim_reused_heap", lambda: trims.append(1) and False)
    kept = runtime._KeptBesideSteps()
    kept.reset(training = True)
    monkeypatch.setattr(runtime, "kept_beside_steps", kept)
    head, layers = [("head", int(0.29 * gb))], [(i, gb // 200) for i in range(196)]
    room = lambda share: lambda temporary: runtime.room_for_copies(share, temporary = temporary)
    kept.start_step()
    kept.start_rollout()
    assert kept.fitting(head, 0, room(0.25)) == {"head"} and kept.as_before
    assert kept.fitting(layers, 0, room(0.35)) == set()
    kept.end_rollout()
    kept.end_step()
    count = len(trims)
    free[0] = gb // 3
    runtime.allow_heap_trim()
    assert not runtime._TRIM_ALLOWED[0] and not runtime.ram_is_short()
    kept.start_step()
    kept.start_rollout()
    assert kept.watcher is None
    kept.shrink(["head"], lambda layer: pytest.fail("dropped"))
    kept.end_rollout()
    kept.end_step()
    assert len(trims) == count and kept.low is None
    kept.reset()
    assert not kept.as_before
    free[0] = int(1.25 * gb)  # 3.5 GB container: the output layer never fits, some of the others do
    monkeypatch.setattr(runtime, "_usable_ram", lambda: 7 << 29)
    assert kept.fitting(head, 0, room(0.25)) == set() and not kept.as_before
    assert 40 < len(kept.fitting(layers, 0, room(0.35))) < 60 and not kept.as_before
    free[0] = int(1.05 * gb)
    kept.reset()
    assert kept.fitting(layers, 0, room(0.35)) == set() and kept.as_before
    kept.reset()
    assert len(kept.fitting(layers, 0, room(0.35), partly_before = True)) == 10
    free[0] = 2 * gb  # room for more, but this training has decided
    assert kept.fitting(layers, 0, room(0.35)) == set()
    kept.start_rollout(), kept.end_rollout()  # outside of a training, each rollout decides
    assert len(kept.fitting(layers, 0, room(0.35))) > 40 and not kept.as_before
    kept.note(gb // 4)
    kept.changed(-gb // 4)
    assert kept.fitting(head, 0, room(0.25)) == set() and not kept.as_before  # dropped because a step had too little
    monkeypatch.undo()
    runtime.allow_heap_trim()


@pytest.mark.parametrize("usable, leaves", [(4, 0.5), (8, 0.8), (10, 1), (64, 1)])
def test_what_a_training_step_leaves(monkeypatch, usable, leaves):
    monkeypatch.setattr(runtime, "_usable_ram", lambda: usable << 30)
    assert abs(runtime._step_leaves() - leaves * 2 ** 30) < 2


@pytest.mark.parametrize("left_by_the_step, then", [(1 << 30, "same"), (3 << 30, "more"), ((1 << 30) - 20000, "fewer"), (1 << 20, "none")])
def test_the_training_step_decides_how_many_layers_stay(monkeypatch, left_by_the_step, then):
    """The room before each rollout would take 3 more layers each time."""
    if not runtime.cpu_bf16_supported():
        monkeypatch.setattr(dd, "_pack_library", lambda dtype, model, rows: "fbgemm")
    else:
        monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: False)
    from unsloth_zoo.cpu import fp16_decode
    if not fp16_decode.fp16_decode_available():
        pytest.skip(reason = "this torch build has no FBGEMM fp16 kernel for this CPU")
    model, adapters = _lora("gguf")
    layers, in_step, counts = _packed(model), [False], []
    monkeypatch.setenv("UNSLOTH_CPU_KEEP_4BIT_TRAINING_WEIGHTS", "0")
    monkeypatch.setattr(runtime, "available_ram", lambda: left_by_the_step if in_step[0] else 64 << 30)
    monkeypatch.setattr(runtime, "_usable_ram", lambda: 64 << 30)  # a small container leaves a step less room
    monkeypatch.setattr(dd, "_kept_room", lambda temporary = False: 3 * 2 * max(m.in_features * m.out_features for m in layers))
    watch = kw._Room.watch
    monkeypatch.setattr(kw._Room, "watch", lambda self: in_step.__setitem__(0, True) or watch(self))

    class Trainer:
        def training_step(self):
            out = _steps(model, adapters, count = 1)
            in_step[0] = False
            return out
    trainer = Trainer()
    with kw.kept_training_weights(model, trainer):
        for _ in range(3):
            _generate(model)
            counts.append(sum(m in dd._KEPT for m in layers))
            trainer.training_step()
    assert 0 < counts[0] < len(layers)
    if then == "more":
        assert counts[0] < counts[1] < counts[2]
    elif then == "same":
        assert counts[0] == counts[1] == counts[2]
    elif then == "fewer":  # 20,000 bytes more each time, as the reading is faked
        assert counts[0] > counts[1] > 0
    else:
        assert counts[1:] == [0, 0]
    assert runtime.kept_beside_steps.low is None and "training_step" not in vars(trainer)
