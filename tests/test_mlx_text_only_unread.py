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

"""A text-only load of a vision-language model leaves the vision and audio weights unread, without losing them."""

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
loader = pytest.importorskip("unsloth_zoo.mlx.loader")
utils = pytest.importorskip("unsloth_zoo.mlx.utils")


class _Model(nn.Module):
    def __init__(self, path, tied = False):
        super().__init__()
        weights = mx.load(str(path))
        for name in ("language_model", "vision_tower", "audio_tower"):
            self[name] = nn.Linear(512, 512, bias = False)
            self[name].weight = weights[name]
        if tied:
            self.projector = self.language_model


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.safetensors"
    mx.save_safetensors(str(path), {name: mx.random.normal((512, 512), key = mx.random.key(i))
                                    for i, name in enumerate(("language_model", "vision_tower", "audio_tower"))})
    return path


def _held(model):
    before = mx.get_active_memory()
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
