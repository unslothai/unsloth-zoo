# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import copy
import inspect
import sys
import types

import pytest
import torch

from unsloth_zoo import patching_utils
from unsloth_zoo.patching_utils import _protect_muse_glimmer_vision

GRID = torch.tensor([[1, 4, 10], [2, 6, 2], [1, 8, 8]])


def _model(ij):
    modeling = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")
    from transformers import MuseGlimmerConfig
    config = MuseGlimmerConfig(
        text_config = dict(vocab_size = 128, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                           num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8, pad_token_id = 0),
        vision_config = dict(hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
                             pos_emb_height = 32, pos_emb_width = 32, **({"use_ij_pos_encoding": ij} if ij is not None else {})),
        image_token_id = 120, video_token_id = 121,
    )
    torch.manual_seed(0)
    return modeling.MuseGlimmerForConditionalGeneration(config).eval()


def _positions(embedder, grid = GRID, **kwargs):
    patches = torch.zeros(int(grid.prod(-1).sum()), embedder.patch_embedding.in_features)
    return embedder(patches, grid, **kwargs) if not kwargs.get("named") else embedder(patches, grid_thw = grid)


def _sampled(embedder, swap):
    side = embedder.num_grid_per_side
    table = embedder.position_embedding_table.weight.view(1, side, side, -1).permute(0, 3, 1, 2)
    out = []
    for t, h, w in GRID.tolist():
        if swap: h, w = w, h
        y, x = torch.meshgrid((torch.arange(h) + 0.5) / h * 2 - 1, (torch.arange(w) + 0.5) / w * 2 - 1, indexing = "ij")
        points = torch.stack((x, y), -1)[None]
        got = torch.nn.functional.grid_sample(table, points, align_corners = False, padding_mode = "zeros")
        out += [got[0].flatten(1).T] * t
    return torch.cat(out)


@pytest.mark.parametrize("bare", [True, False])
@pytest.mark.parametrize("ij", [True, False, None])
def test_each_model_gets_its_own_positions(ij, bare, monkeypatch):
    model = _model(ij)
    if bare: model = model.model
    embedder = (model if bare else model.model).vision_tower.patch_embedder
    before = _positions(embedder)
    own = _sampled(embedder, swap = not ij)
    right = torch.allclose(before, own, atol = 1e-5, rtol = 0)
    monkeypatch.setenv("UNSLOTH_MUSE_IJ_POSITIONS", "0")
    _protect_muse_glimmer_vision(model)
    assert not embedder._forward_pre_hooks
    monkeypatch.delenv("UNSLOTH_MUSE_IJ_POSITIONS")
    for _ in range(2):
        _protect_muse_glimmer_vision(model)
    assert len(embedder._forward_pre_hooks) == (not right)
    grid = GRID.clone()
    after = _positions(embedder, grid)
    assert torch.equal(grid, GRID)
    torch.testing.assert_close(after, own, atol = 1e-5, rtol = 0)
    assert torch.equal(after, _positions(embedder, named = True))
    assert torch.equal(after, _positions(copy.deepcopy(embedder)))
    assert torch.equal(after[-64:], before[-64:])


@pytest.mark.parametrize("ij", [True, False])
@pytest.mark.parametrize("source", [None, "def forward(self): ..."])
def test_fp16_protection_does_not_depend_on_the_position_order(ij, source, monkeypatch):
    model = _model(ij).half()
    tower = model.model.vision_tower
    if source is None:
        monkeypatch.setenv("UNSLOTH_MUSE_IJ_POSITIONS", "0")
    else:
        monkeypatch.setattr(inspect, "getsource", lambda f: source)
    _protect_muse_glimmer_vision(model)
    assert not tower.patch_embedder._forward_pre_hooks
    expected = torch.float32 if ij else torch.float16
    assert tower.layers[-1].mlp.fc2.weight.dtype == tower.ln_post.weight.dtype == expected


class Released:
    source = "x = _indices_and_weights(\n            grid_thw,\n)"
    right = False


class Swapped(Released):
    source = "x = _indices_and_weights(\n            grid_thw[:, [0, 2, 1]],\n)"
    right = True


class Native(Released):
    source = "x = _indices_and_weights(\n            pos_grid_thw,\n)"
    right = None


@pytest.mark.parametrize("ij", [True, False])
@pytest.mark.parametrize("version", [Released, Swapped, Native])
def test_the_installed_transformers_is_told_by_its_source(ij, version, monkeypatch):
    embedder = torch.nn.Identity()
    monkeypatch.setattr(inspect, "getsource", lambda f: version.source)
    patching_utils._use_muse_position_order(embedder, ij)
    assert len(embedder._forward_pre_hooks) == (version.right is ij)


class PlainEncoder(torch.nn.Module):
    def __init__(self, config, prefix = ""):
        super().__init__()

    def _get_pos_emb(self, grid_height, grid_width, device):
        return [(h / grid_height, w / grid_width) for h in range(grid_height) for w in range(grid_width)]


class SwappingEncoder(PlainEncoder):
    def _get_pos_emb(self, grid_height, grid_width, device):
        grid_height, grid_width = grid_width, grid_height
        return [(h / grid_height, w / grid_width) for h in range(grid_height) for w in range(grid_width)]


class NativeEncoder(PlainEncoder):
    use_ij_pos_encoding = True


@pytest.mark.parametrize("ij", [True, False, None])
@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("encoder", [PlainEncoder, SwappingEncoder, NativeEncoder])
def test_vllm_generates_with_the_order_the_model_trains_with(encoder, whole, ij, monkeypatch):
    vllm_utils = pytest.importorskip("unsloth_zoo.vllm_utils")
    name = "vllm.model_executor.models.muse_glimmer"
    for i in range(1, 5):
        parent = ".".join(name.split(".")[:i])
        monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
    # A fresh class: the patch changes it in place.
    fresh = type(encoder)(encoder.__name__, (encoder,), {"__init__": encoder.__init__, "_get_pos_emb": encoder._get_pos_emb})
    monkeypatch.setattr(inspect, "getsource", lambda cls, original = inspect.getsource: original(encoder))
    sys.modules[name].MuseGlimmerVisionEncoder = fresh
    vision = types.SimpleNamespace(**({} if ij is None else {"use_ij_pos_encoding": ij}))
    other = types.SimpleNamespace(use_ij_pos_encoding = not ij)
    earlier = fresh(vision)
    config = types.SimpleNamespace(model_type = "muse_glimmer", vision_config = vision)

    assert not vllm_utils.patch_vllm_muse_glimmer_positions(types.SimpleNamespace(model_type = "llama"))
    monkeypatch.setenv("UNSLOTH_MUSE_IJ_POSITIONS", "0")
    assert not vllm_utils.patch_vllm_muse_glimmer_positions(config)
    assert fresh._get_pos_emb is encoder._get_pos_emb
    monkeypatch.delenv("UNSLOTH_MUSE_IJ_POSITIONS")
    for _ in range(2):
        assert vllm_utils.patch_vllm_muse_glimmer_positions(config) == (encoder is not NativeEncoder)
    if encoder is NativeEncoder:
        assert fresh._get_pos_emb is encoder._get_pos_emb
        return
    stock = encoder._get_pos_emb(None, 2, 6, "cpu")
    both = fresh(config if whole else vision, prefix = "x"), fresh(other)
    for model, own in zip(both, (ij, not ij)):
        height, width = (2, 6) if own else (6, 2)
        assert model._get_pos_emb(2, 6, "cpu") == [(h / height, w / width) for h in range(height) for w in range(width)]
    assert earlier._get_pos_emb(2, 6, "cpu") == stock
    monkeypatch.setenv("UNSLOTH_MUSE_IJ_POSITIONS", "0")
    assert fresh(vision)._get_pos_emb(2, 6, "cpu") == fresh(other)._get_pos_emb(2, 6, "cpu") == stock
