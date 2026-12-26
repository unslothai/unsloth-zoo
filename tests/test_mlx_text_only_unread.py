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

"""A vision-language model leaves its vision and audio weights unread until something needs them, without losing them."""

import gc
import os
import threading

import pytest

mx = pytest.importorskip("mlx.core")
from mlx_simulation import mlx_is_simulated

if mlx_is_simulated():
    pytest.skip("Requires native MLX", allow_module_level = True)
nn = pytest.importorskip("mlx.nn")
loader = pytest.importorskip("unsloth_zoo.mlx.loader")
utils = pytest.importorskip("unsloth_zoo.mlx.utils")


class _Tower(nn.Linear):
    pass


class _Model(nn.Module):
    def __init__(self, path, tied = False):
        super().__init__()
        weights = mx.load(str(path))
        for name in ("language_model", "vision_tower", "audio_tower"):
            self[name] = _Tower(512, 512, bias = False)
            self[name].weight = weights[name]
        if tied:
            self.projector = self.language_model


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.safetensors"
    mx.save_safetensors(str(path), {name: mx.random.normal((512, 512), key = mx.random.key(i))
                                    for i, name in enumerate(("language_model", "vision_tower", "audio_tower"))})
    return path


def _active_memory():
    gc.collect()  # else a model of an earlier test can go while this one is measured
    return mx.get_active_memory()


def _held(model):
    before = _active_memory()
    loader._eval_in_chunks(loader._resident_parameters(model))
    return mx.get_active_memory() - before


def test_only_the_language_model_is_read(checkpoint):
    model, size = _Model(checkpoint), 512 * 512 * 4
    loader._leave_media_weights_unread(model)
    assert set(model._unsloth_unread_modules) == {"vision_tower", "audio_tower"}
    assert size <= _held(model) < 1.5 * size
    assert _held(_Model(checkpoint)) >= 3 * size  # without the mark everything is read


def test_modules_the_language_model_shares_are_read(checkpoint):
    model = _Model(checkpoint, tied = True)
    loader._leave_media_weights_unread(model)
    assert "projector" not in model._unsloth_unread_modules


def test_a_whole_model_save_reads_them_first(checkpoint):
    model, expected = _Model(checkpoint), {k: mx.array(v) for k, v in mx.load(str(checkpoint)).items()}
    mx.eval(expected)
    loader._leave_media_weights_unread(model)
    _held(model)
    utils.refuse_released_vision(model, "saving", whole_model = False)
    assert model._unsloth_unread_modules  # an adapter save needs none of them
    utils.refuse_released_vision(model, "saving")
    assert not model._unsloth_unread_modules
    checkpoint.write_bytes(b"")  # as a save into the folder the model came from
    assert all(mx.array_equal(model[name].weight, expected[name]).item() for name in expected)


def test_a_model_without_a_language_model_is_read_whole():
    model = nn.Linear(4, 4)
    loader._leave_media_weights_unread(model)
    assert not getattr(model, "_unsloth_unread_modules", ())


def test_a_compiled_training_step_does_not_read_them(checkpoint):
    model = _Model(checkpoint)
    loader._leave_media_weights_unread(model)
    model.vision_tower.freeze()
    model.audio_tower.freeze()
    _held(model)
    state, x = [utils.live_state(model)], mx.ones((1, 512))
    assert set(state[0]) == {"language_model"}

    def step(x):
        grads = nn.value_and_grad(model, lambda x: model.language_model(x).square().mean())(x)[1]
        model.language_model.weight = model.language_model.weight - grads["language_model"]["weight"]

    before, held = mx.array(model.language_model.weight), _active_memory()
    compiled = mx.compile(step, inputs = state, outputs = state)
    for _ in range(2):
        compiled(x)
        mx.eval(utils.live_state(model))
    mx.clear_cache()
    assert not mx.array_equal(model.language_model.weight, before).item()  # the step still updates the model
    assert mx.get_active_memory() - held < 1.5 * 512 * 512 * 4  # `before` is one array, the unread weights are two
    mx.eval(model.state)  # what the trainer did before
    assert mx.get_active_memory() - held >= 3 * 512 * 512 * 4


def test_a_module_that_trains_is_read(checkpoint):
    model = _Model(checkpoint)
    loader._leave_media_weights_unread(model)
    model.freeze()
    loader.read_trained_weights(model)
    assert set(utils.live_state(model)) == {"language_model"}
    model.audio_tower.unfreeze()
    loader.read_trained_weights(model)
    assert {"language_model", "vision_tower", "audio_tower"} <= set(utils.live_state(model))


@pytest.mark.parametrize("compiled", [False, True])
def test_the_first_image_reads_only_what_it_uses(checkpoint, compiled):
    model, stored, x = _Model(checkpoint), mx.load(str(checkpoint)), mx.ones((1, 512))
    expected, native, size = x @ stored["vision_tower"].T, type(model.vision_tower), 512 * 512 * 4
    mx.eval(expected)
    loader._leave_media_weights_unread(model)
    model.freeze()
    _held(model)
    assert isinstance(model.vision_tower, native) and type(model.vision_tower) is not native
    held, step = _active_memory(), lambda x: model.vision_tower(x)
    step = mx.compile(step, inputs = [utils.live_state(model)]) if compiled else step
    for _ in range(2):
        assert mx.array_equal(step(x), expected).item()
        assert type(model.vision_tower) is native
        mx.clear_cache()
        assert size <= mx.get_active_memory() - held < 1.5 * size  # the audio tower stays unread


@pytest.mark.parametrize("ahead", [False, True])
def test_a_class_put_on_a_tower_after_the_load_stays(checkpoint, ahead):
    model, x = _Model(checkpoint), mx.ones((1, 512))
    loader._leave_media_weights_unread(model, checkpoint.parent)

    class Doubled(type(model.vision_tower)):
        def __call__(self, x):
            return 2 * super().__call__(x)

    model.vision_tower.__class__ = Doubled
    expected = 2 * (x @ mx.load(str(checkpoint))["vision_tower"].T)
    mx.eval(expected)
    if ahead:
        loader.read_unread_weights(model)
        with open(checkpoint, "r+b") as file:  # what was read is not checked again
            file.write(b"\1" * 64)
        os.utime(checkpoint, ns = (checkpoint.stat().st_mtime_ns + 10**9,) * 2)
    for _ in range(2):
        assert mx.array_equal(model.vision_tower(x), expected).item()
        assert type(model.vision_tower) is Doubled


@pytest.mark.parametrize("dora", [False, True])
@pytest.mark.parametrize("text_only", [False, True])
def test_a_plain_linear_projector_still_takes_lora_and_exports(checkpoint, text_only, dora):
    model = _Model(checkpoint)
    model.projector = nn.Linear(512, 512)
    loader._leave_media_weights_unread(model, text_only = text_only)
    assert ("projector" in model._unsloth_unread_modules) is text_only
    model.projector = loader._mlx_lora_from_base(
        model.projector, {"rank": 4, "scale": 1.0, "dropout": 0.0, "use_dora": dora},
        specs = loader._mlx_lora_type_specs(), path = "projector")
    assert utils._lora_module_types(model)[1] == {}


@pytest.mark.parametrize("key, read", [("pixel_values", True), ("input_features", True), ("input_ids", False)])
def test_training_on_images_or_clips_reads_them_before_the_first_step(checkpoint, key, read):
    model = _Model(checkpoint)
    loader._leave_media_weights_unread(model)
    model.freeze()
    loader.read_trained_weights(model, {key: mx.ones((1, 4)), "pixel_values_videos": None})
    assert ("vision_tower" in utils.live_state(model)) is read
    assert (type(model.vision_tower) is _Tower) is read


def test_every_step_the_trainer_compiles_or_evaluates_uses_the_live_state():
    import inspect
    import re
    from unsloth_zoo.mlx import grpo, preference, trainer
    for module in (trainer, grpo, preference):
        assert not re.search(r"\bmodel\.state\b(?!_)", inspect.getsource(module)), module.__name__


def _on_another_thread(run):
    result = []

    def target():
        try:
            result.append(run())
        except Exception as error:
            result.append(error)
    thread = threading.Thread(target = target)
    thread.start()
    thread.join()
    return result[0]


@pytest.mark.parametrize("change", ["delete", "move", "replace"])
def test_a_checkpoint_that_goes_away_still_gives_its_weights(checkpoint, change):
    model, expected = _Model(checkpoint), {k: mx.array(v) for k, v in mx.load(str(checkpoint)).items()}
    mx.eval(expected)
    loader._leave_media_weights_unread(model, checkpoint.parent)
    if change == "delete":
        checkpoint.unlink()
    elif change == "move":
        checkpoint.rename(checkpoint.with_name("moved.safetensors"))
    else:
        other = checkpoint.with_name("other.safetensors")
        mx.save_safetensors(str(other), {name: value + 1 for name, value in expected.items()})
        other.replace(checkpoint)
    utils.refuse_released_vision(model, "saving")
    assert all(mx.array_equal(model[name].weight, expected[name]).item() for name in expected)


@pytest.mark.parametrize("change", ["overwrite", "truncate"])
def test_a_checkpoint_written_in_place_fails_a_whole_model_save(checkpoint, change):
    model = _Model(checkpoint)
    loader._leave_media_weights_unread(model, checkpoint.parent)
    _held(model)
    size, modified = checkpoint.stat().st_size, checkpoint.stat().st_mtime_ns
    with open(checkpoint, "r+b") as file:
        file.truncate(0)
        file.write(b"\1" * (size if change == "overwrite" else 8))
    os.utime(checkpoint, ns = (modified + 10**9,) * 2)  # as any later write
    utils.refuse_released_vision(model, "saving", whole_model = False)
    for _ in range(2):  # a retry is refused as well
        with pytest.raises(RuntimeError, match = "was written to"):
            utils.refuse_released_vision(model, "saving")


def test_another_thread_can_read_them(checkpoint):
    streams = loader._any_thread_streams()
    if not streams:
        pytest.skip("this MLX shares its streams between threads")
    before = mx.default_stream(mx.default_device())
    with loader._default_streams(streams):
        model = _Model(checkpoint)
        model.vision_tower.weight = model.vision_tower.weight.astype(mx.float16) + 1  # a load may cast or quantize too
    assert mx.default_stream(mx.default_device()) == before
    loader._leave_media_weights_unread(model)
    assert _on_another_thread(lambda: utils.refuse_released_vision(model, "saving")) is None
    expected = mx.load(str(checkpoint))["vision_tower"].astype(mx.float16) + 1
    assert mx.array_equal(model.vision_tower.weight, expected).item()


def test_a_compiled_step_updates_an_array_the_model_itself_holds(checkpoint):
    model = _Model(checkpoint)
    model.scale = mx.array(1.0)
    loader._leave_media_weights_unread(model)
    _held(model)
    state = [utils.live_state(model)]

    def step(x):
        model.scale = model.scale + 1
        return x * model.scale

    compiled = mx.compile(step, inputs = state, outputs = state)
    assert [compiled(mx.array(1.0)).item() for _ in range(3)] == [2, 3, 4]
    assert model.scale.item() == 4


@pytest.mark.parametrize("name", ["language_model", "audio_tower"])
def test_a_compiled_step_updates_the_module_that_trains(checkpoint, name):
    model = _Model(checkpoint)
    loader._leave_media_weights_unread(model)
    model.freeze()
    model[name].unfreeze()
    loader.read_trained_weights(model)
    _held(model)
    before, state = mx.array(model[name].weight), [utils.live_state(model)]

    def step():
        model.update({name: {"weight": model[name].weight + 1}})
        return model[name].weight.sum()

    compiled = mx.compile(step, inputs = state, outputs = state)
    sums = [compiled().item() for _ in range(3)]
    assert sums[0] < sums[1] < sums[2]
    assert mx.allclose(model[name].weight, before + 3, atol = 1e-5).item()


def test_the_first_image_reads_them_on_another_thread_and_refuses_a_checkpoint_written_in_place(checkpoint):
    streams, x = loader._any_thread_streams(), mx.ones((1, 512))
    with loader._default_streams(streams):
        model = _Model(checkpoint)
    loader._leave_media_weights_unread(model, checkpoint.parent)
    expected = x @ mx.load(str(checkpoint))["vision_tower"].T
    mx.eval(expected)

    def first_image():
        out = model.vision_tower(x)
        mx.eval(out)
        return out

    if streams:
        found = _on_another_thread(first_image)
        assert not isinstance(found, Exception), found
        assert mx.array_equal(found, expected).item()
    modified = checkpoint.stat().st_mtime_ns
    with open(checkpoint, "r+b") as file:
        file.write(b"\1" * 64)
    os.utime(checkpoint, ns = (modified + 10**9,) * 2)
    for _ in range(2):
        with pytest.raises(RuntimeError, match = "was written to"):
            model.audio_tower(x)


@pytest.mark.parametrize("use, unread", [  # TOWER: this file is part of the source that the loader reads
    ("return TOWER(x)", True),
    ("return TOWER(x.astype(TOWER.weight.dtype))", True),
    ("return None if TOWER is None else TOWER(x)", True),
    ("return x @ TOWER.weight.T", False),
    ("return TOWER.encode(x)", False),
    ("return encode(TOWER, x)", False),
    ("tower = TOWER\n        return tower.encode(x)", False),
])
def test_a_tower_the_model_uses_in_parts_is_read_at_load(checkpoint, monkeypatch, use, unread):
    import sys
    import types

    source = f"class Model(Base):\n    def encode_image(self, x):\n        {use}\n".replace("TOWER", "self." + "vision_tower")
    module = types.ModuleType("mlxs_family")
    module.Base = _Model
    exec(source, vars(module))
    module.Model.__module__ = "mlxs_family"
    monkeypatch.setitem(sys.modules, "mlxs_family", module)
    real = loader.inspect.getsource
    monkeypatch.setattr(loader.inspect, "getsource", lambda found: source if found is module else real(found))
    model = module.Model(checkpoint)
    loader._leave_media_weights_unread(model, text_only = False)
    assert ("vision_tower" in model._unsloth_unread_modules) is unread and "audio_tower" in model._unsloth_unread_modules
    loader._leave_media_weights_unread(model)  # text alone never runs it
    assert "vision_tower" in model._unsloth_unread_modules
