# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import sys

import pytest


@pytest.fixture(autouse=True, scope="module")
def _install_mlx_shim():
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()


@pytest.fixture
def mutils():
    import unsloth_zoo.mlx.utils as mutils
    return mutils


@pytest.fixture
def remapping(monkeypatch):
    def _install(mapping):
        module = sys.modules["mlx_vlm.utils"]
        monkeypatch.setattr(module, "MODEL_REMAPPING", mapping, raising = False)
    return _install


def _prepare(mutils, model_type, **grids):
    batch = {key: value for key, value in grids.items()}
    return mutils._prepare_vlm_batch_for_compile(batch, {"model_type": model_type})


def _is_array(value):
    return not isinstance(value, (tuple, list)) and hasattr(value, "shape")


@pytest.mark.parametrize("model_type", ["glm4v", "glm_ocr", "muse_glimmer"])
def test_array_grid_families_get_an_indexable_grid(mutils, model_type):
    out = _prepare(mutils, model_type, image_grid_thw = [[1, 2, 2]])
    assert _is_array(out["image_grid_thw"])


@pytest.mark.parametrize("model_type", ["qwen2_vl", "qwen2_5_vl", "paddle_ocr"])
def test_compile_patched_families_keep_the_traceable_tuple(mutils, model_type):
    # Keep the tuple: under mx.compile an mx.array is a tracer and .tolist() raises.
    out = _prepare(mutils, model_type, image_grid_thw = [[1, 2, 2]])
    assert isinstance(out["image_grid_thw"], tuple)


def test_an_aliased_config_still_reaches_the_array_form(mutils, remapping):
    remapping({"muse-glimmer": "muse_glimmer"})
    out = _prepare(mutils, "muse-glimmer", image_grid_thw = [[1, 2, 2]])
    assert _is_array(out["image_grid_thw"])


def test_an_alias_of_a_tuple_family_stays_a_tuple(mutils, remapping):
    remapping({"qwen2-vl": "qwen2_vl"})
    out = _prepare(mutils, "qwen2-vl", image_grid_thw = [[1, 2, 2]])
    assert isinstance(out["image_grid_thw"], tuple)


def test_the_video_grid_follows_the_image_grid(mutils, remapping):
    remapping({"muse-glimmer": "muse_glimmer"})
    out = _prepare(
        mutils, "muse-glimmer",
        image_grid_thw = [[1, 2, 2]], video_grid_thw = [[2, 2, 2]],
    )
    assert _is_array(out["image_grid_thw"])
    assert _is_array(out["video_grid_thw"])


def test_an_unlisted_architecture_is_untouched(mutils, remapping):
    remapping({"something-else": "something_else"})
    out = _prepare(mutils, "something-else", image_grid_thw = [[1, 2, 2]])
    assert isinstance(out["image_grid_thw"], tuple)


@pytest.mark.parametrize(
    "hostile",
    [
        pytest.param(None, id = "not a mapping"),
        pytest.param(object(), id = "no get"),
    ],
)
def test_a_broken_remapping_falls_back_to_the_raw_name(mutils, remapping, hostile):
    remapping(hostile)
    out = _prepare(mutils, "muse_glimmer", image_grid_thw = [[1, 2, 2]])
    assert _is_array(out["image_grid_thw"])


def test_an_empty_model_type_resolves_to_nothing(mutils):
    assert mutils._mlx_vlm_canonical_model_type("") == ""
    assert mutils._mlx_vlm_canonical_model_type(None) == ""


def test_a_capitalised_model_type_resolves_like_mlx_vlm_resolves_it(mutils):
    assert mutils._mlx_vlm_canonical_model_type("Muse_Glimmer") == "muse_glimmer"


def test_logits_come_back_from_a_wrapper_and_from_a_raw_array(mutils):
    import types
    array = object()
    assert mutils._model_logits(array) is array
    wrapped = types.SimpleNamespace(logits=array)
    assert mutils._model_logits(wrapped) is array


def test_a_wrapper_with_no_logits_says_so(mutils):
    import types
    with pytest.raises(ValueError, match="`logits` is None"):
        mutils._model_logits(types.SimpleNamespace(logits=None))


def test_generate_keeps_a_falsy_processor(monkeypatch):
    import types
    import unsloth_zoo.mlx.loader as loader
    import unsloth_zoo.mlx.utils as mutils

    picked = []

    def _side(tag):
        criteria = types.SimpleNamespace(reset = lambda eos: picked.append(tag))
        return types.SimpleNamespace(stopping_criteria = criteria)

    class _EmptyProcessor:
        def __init__(self):
            self.tokenizer = _side("processor")
        def __len__(self):
            return 0

    processor = _EmptyProcessor()
    model = types.SimpleNamespace(_processor = processor, _tokenizer = _side("tokenizer"))

    def _fake_to_mx_vlm_batch(inputs):
        raise _Stop

    # Pass the module object: a dotted string fails on real MLX before the submodule is bound.
    monkeypatch.setattr(mutils, "_to_mx_vlm_batch", _fake_to_mx_vlm_batch)
    with pytest.raises(_Stop):
        loader._mlx_generate_vlm(model, "hello")
    assert picked == ["processor"]


class _Stop(Exception):
    pass
