# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Muse Glimmer 1.5 looks its image positions up as (height, width), 1.0 as (width, height)."""

import copy
import inspect

import pytest
import torch

modeling = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")
from transformers import MuseGlimmerConfig  # noqa: E402

from unsloth_zoo.patching_utils import _protect_muse_glimmer_vision  # noqa: E402

GRID = torch.tensor([[1, 4, 10], [2, 6, 2], [1, 8, 8]])
NATIVE = hasattr(MuseGlimmerConfig().vision_config, "use_ij_pos_encoding")


def _model(ij):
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
    """The positions from torch's own grid_sample, as in the checkpoint's reference code."""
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


@pytest.mark.parametrize("ij", [True, False, None])
def test_each_version_gets_its_own_positions(ij, monkeypatch):
    model = _model(ij)
    embedder = model.model.vision_tower.patch_embedder
    before = _positions(embedder)
    monkeypatch.setenv("UNSLOTH_MUSE_IJ_POSITIONS", "0")
    _protect_muse_glimmer_vision(model)
    assert not embedder._forward_pre_hooks
    monkeypatch.delenv("UNSLOTH_MUSE_IJ_POSITIONS")
    for _ in range(2):
        _protect_muse_glimmer_vision(model)
    assert len(embedder._forward_pre_hooks) == (bool(ij) and not NATIVE)
    grid = GRID.clone()
    after = _positions(embedder, grid)
    assert torch.equal(grid, GRID)
    torch.testing.assert_close(after, _sampled(embedder, swap = not ij), atol = 1e-5, rtol = 0)
    assert torch.equal(after, _positions(embedder, named = True))
    assert torch.equal(after, _positions(copy.deepcopy(embedder)))
    if not ij:
        assert torch.equal(after, before)
    # A square image has the same positions either way.
    assert torch.equal(after[-64:], before[-64:]) or ij


def test_an_embedder_that_changed_is_left_alone(monkeypatch):
    model = _model(True)
    embedder = model.model.vision_tower.patch_embedder
    monkeypatch.setattr(inspect, "getsource", lambda f: "def forward(self): ...")
    _protect_muse_glimmer_vision(model)
    assert not embedder._forward_pre_hooks
