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

"""The gradient of the raw pixels is not computed: adapters of a vision tower get the same gradients without it."""

import importlib
import re

import pytest
import torch
import transformers
from torch import nn

from unsloth_zoo import peft_utils as P

peft = pytest.importorskip("peft")
transformers.logging.set_verbosity_error()

GRID = torch.tensor([[1, 4, 6], [1, 8, 4]])  # two images of different sizes, in patches


def _grid_input(cfg):
    size = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size ** 2
    return dict(hidden_states=_noise(4 * 6 + 8 * 4, size), grid_thw=GRID)


def _noise(*shape):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(1))


QWEN3 = dict(depth=3, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32, num_position_embeddings=16)
SIGLIP = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2, image_size=32, patch_size=8)
TOWERS = {
    "qwen2_vl": ("Qwen2VisionTransformerPretrainedModel", "Qwen2VLVisionConfig",
                 dict(depth=3, embed_dim=32, hidden_size=32, num_heads=2, mlp_ratio=2), _grid_input),
    "qwen2_5_vl": ("Qwen2_5_VisionTransformerPretrainedModel", "Qwen2_5_VLVisionConfig",
                   dict(depth=3, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32, fullatt_block_indexes=[1]), _grid_input),
    "qwen3_vl": ("Qwen3VLVisionModel", "Qwen3VLVisionConfig", dict(QWEN3, deepstack_visual_indexes=[0, 1]), _grid_input),
    "qwen3_vl_moe": ("Qwen3VLMoeVisionModel", "Qwen3VLMoeVisionConfig", dict(QWEN3, deepstack_visual_indexes=[0, 1]), _grid_input),
    "qwen3_5": ("Qwen3_5VisionModel", "Qwen3_5VisionConfig", QWEN3, _grid_input),
    "glm4v": ("Glm4vVisionModel", "Glm4vVisionConfig",
              dict(depth=3, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32), _grid_input),
    # Gemma 3, Pixtral / Mistral 3 and Llama 3.2 Vision name their embedding: the older hook on its output serves them.
    "siglip": ("SiglipVisionModel", "SiglipVisionConfig", SIGLIP, lambda cfg: dict(pixel_values=_noise(2, 3, 32, 32))),
    "pixtral": ("PixtralVisionModel", "PixtralVisionConfig", dict(SIGLIP, head_dim=16),
                lambda cfg: dict(pixel_values=_noise(2, 3, 32, 32), image_sizes=torch.tensor([[32, 32], [16, 24]]))),
    "mllama": ("MllamaVisionModel", "MllamaVisionConfig",
               dict(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_global_layers=1, attention_heads=2, image_size=32,
                    patch_size=8, max_num_tiles=2, vision_output_dim=64, intermediate_layers_indices=[0],
                    supported_aspect_ratios=[[1, 1], [1, 2], [2, 1]]),
               lambda cfg: dict(pixel_values=_noise(2, 1, 2, 3, 32, 32), aspect_ratio_ids=torch.tensor([[1], [2]]),
                                aspect_ratio_mask=torch.tensor([[[1, 0]], [[1, 1]]]))),
    "gemma4": ("Gemma4VisionModel", "Gemma4VisionConfig",
               dict(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2, head_dim=16,
                    patch_size=4, position_embedding_size=32),
               lambda cfg: dict(pixel_values=_noise(1, 36, 48),
                                pixel_position_ids=torch.stack(torch.meshgrid(torch.arange(6), torch.arange(6), indexing="ij"), -1).view(1, 36, 2))),
}


class _Model(nn.Module):
    """A vision tower beside a text layer, as in a vision language model."""

    def __init__(self, visual):
        super().__init__()
        self.model = nn.Module()
        self.model.visual = visual
        self.model.text = nn.Linear(4, 4)


def _tower(name):
    cls, config, values, inputs = TOWERS[name]
    try:
        module = importlib.import_module(f"transformers.models.{name}.modeling_{name}")
        cfg = getattr(importlib.import_module(f"transformers.models.{name}.configuration_{name}"), config)(**values)
    except ImportError:
        pytest.skip(f"no {name} in transformers {transformers.__version__}")
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return getattr(module, cls)(cfg).float(), inputs(cfg)


def _lora(tower, target=r".*visual.*(blocks|layers)\..*", **config):
    names = [n for n, m in _Model(tower).named_modules() if isinstance(m, nn.Linear)]
    names = [n for n in names if re.fullmatch(target, n)]
    assert names
    model = peft.get_peft_model(_Model(tower), peft.LoraConfig(r=2, target_modules=names, init_lora_weights=False, **config))
    P.requires_grad_for_gradient_checkpointing(model)
    return model.train()


def _first(out):
    if isinstance(out, torch.Tensor):
        return out
    return next(x for x in (getattr(out, "pooler_output", None), out[0]) if isinstance(x, torch.Tensor))


def _run(model, inputs, reentrant):
    tower = model.base_model.model.model.visual
    for m in tower.modules():
        if hasattr(m, "gradient_checkpointing"):
            m.gradient_checkpointing = False
    if reentrant is not None:
        tower.gradient_checkpointing_enable({"use_reentrant": reentrant})
    inputs = {k: v.clone() for k, v in inputs.items()}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        out = _first(tower(**inputs))
        if out.requires_grad:
            out.float().square().sum().backward()
    backwards = sum(e.count for e in profile.key_averages() if e.key == "ConvolutionBackward0")
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return out.detach(), grads, backwards


def _before_after(monkeypatch, model, inputs, reentrant):
    monkeypatch.setattr(P, "_VISION_PIXEL_GRAD", [True], raising=False)
    before = _run(model, inputs, reentrant)
    monkeypatch.setattr(P, "_VISION_PIXEL_GRAD", [False], raising=False)
    after = _run(model, inputs, reentrant)
    assert torch.equal(before[0], after[0])
    assert before[1].keys() == after[1].keys()
    assert all(torch.equal(before[1][k], after[1][k]) for k in before[1])
    return before, after


MODES = pytest.mark.parametrize("reentrant", [None, True, False], ids=["plain", "reentrant", "non_reentrant"])


@MODES
@pytest.mark.parametrize("name", list(TOWERS))
def test_adapters_get_the_same_gradients(monkeypatch, name, reentrant):
    tower, inputs = _tower(name)
    model = _lora(tower)
    flagged = any(h.__name__ == "requires_grad_pre_hook" for h in tower._forward_pre_hooks.values())
    before, after = _before_after(monkeypatch, model, inputs, reentrant)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert after[1].keys() == trainable or name in ("siglip", "pixtral", "mllama", "gemma4")  # unused last layers
    assert len(after[1]) >= 8
    downsample = int(name == "glm4v")  # its second convolution, behind the layers, does need a gradient
    assert after[2] == downsample
    if name in ("qwen3_vl", "qwen3_vl_moe", "qwen3_5", "glm4v"):
        assert flagged and before[2] == 1 + downsample  # the patch embedding ran backward


@MODES
@pytest.mark.parametrize("name", ["qwen3_vl", "glm4v"])
def test_fully_trained_layers(monkeypatch, name, reentrant):
    tower, inputs = _tower(name)
    model = _lora(tower)
    for n, p in tower.named_parameters():
        p.requires_grad_("blocks." in n)
    P.requires_grad_for_gradient_checkpointing(model)
    before, after = _before_after(monkeypatch, model, inputs, reentrant)
    assert before[2] == after[2] + 1 and any("mlp" in n for n in after[1])


@MODES
@pytest.mark.parametrize("name", ["qwen3_vl", "qwen2_vl", "glm4v"])
def test_everything_trained_keeps_the_embedding_gradient(monkeypatch, name, reentrant):
    tower, inputs = _tower(name)
    model = _lora(tower)
    tower.requires_grad_(True)
    P.requires_grad_for_gradient_checkpointing(model)
    before, after = _before_after(monkeypatch, model, inputs, reentrant)
    assert any("patch_embed" in n for n in after[1]) and after[2] == before[2] >= 1


@MODES
def test_modules_to_save_on_the_embedding(monkeypatch, reentrant):
    tower, inputs = _tower("qwen3_vl")
    model = _lora(tower, modules_to_save=["patch_embed"])
    _, after = _before_after(monkeypatch, model, inputs, reentrant)
    assert any("patch_embed.modules_to_save" in n for n in after[1])


def test_text_only_adapters_leave_the_tower_alone(monkeypatch):
    tower, inputs = _tower("qwen3_vl")
    model = _lora(tower, target=r".*text.*")
    before, after = _before_after(monkeypatch, model, inputs, True)
    assert not before[1] and not after[1] and before[2] == after[2] == 0


class _InPlace(nn.Module):
    """Adds position embeddings in place, returns no tensor subclass."""

    def __init__(self, trainable=False):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 8, 4, stride=4).requires_grad_(trainable)
        self.blocks = nn.ModuleList([nn.Linear(8, 8) for _ in range(2)])

    def forward(self, pixel_values):
        h = self.patch_embed(pixel_values).flatten(2).transpose(1, 2)
        h += 1.0
        for block in self.blocks:
            h = torch.utils.checkpoint.checkpoint(block, h, use_reentrant=True)
        return h


def test_in_place_after_the_embedding_and_no_second_hook():
    tower = _InPlace()
    model = _Model(tower)
    for _ in range(2):
        P.requires_grad_for_gradient_checkpointing(model)
    assert len(tower.patch_embed._forward_hooks) == 1
    x = torch.randn(2, 3, 8, 8)
    tower(x).sum().backward()
    assert x.grad is None and tower.blocks[0].weight.grad is not None


def test_trainable_embedding_keeps_its_graph():
    tower = _InPlace(trainable=True)
    P.requires_grad_for_gradient_checkpointing(_Model(tower))
    tower(torch.randn(2, 3, 8, 8)).sum().backward()
    assert tower.patch_embed.weight.grad is not None


def test_embedding_unfrozen_after_the_hooks_keeps_its_graph():
    tower = _InPlace()
    P.requires_grad_for_gradient_checkpointing(_Model(tower))
    tower.patch_embed.requires_grad_(True)
    tower(torch.randn(2, 3, 8, 8)).sum().backward()
    assert tower.patch_embed.weight.grad is not None


def test_input_from_trainable_layers_keeps_its_graph():
    tower = _InPlace()
    P.requires_grad_for_gradient_checkpointing(_Model(tower))
    before = nn.Conv2d(3, 3, 1)
    tower(before(torch.randn(2, 3, 8, 8))).sum().backward()
    assert before.weight.grad is not None


def test_pixels_flagged_by_the_caller_keep_their_gradient():
    tower = _InPlace()
    P.requires_grad_for_gradient_checkpointing(_Model(tower))
    x = torch.randn(2, 3, 8, 8, requires_grad=True)
    tower(x).sum().backward()
    assert x.grad is not None


def test_same_pixels_twice():
    tower = _InPlace()
    P.requires_grad_for_gradient_checkpointing(_Model(tower))
    x = torch.randn(2, 3, 8, 8)
    for _ in range(2):
        tower(x).sum().backward()
        assert x.grad is None


class _Neck(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(8, 8, 1).requires_grad_(False)

    def forward(self, features):
        return self.conv(features["x"] if isinstance(features, dict) else features[0])


class _WithNeck(_InPlace):
    def __init__(self, wrap):
        super().__init__()
        self.neck, self.wrap = _Neck(), wrap

    def forward(self, pixel_values):
        h = self.patch_embed(pixel_values).permute(0, 2, 3, 1)
        for block in self.blocks:
            h = block(h)
        return self.neck(self.wrap(h.permute(0, 3, 1, 2)))


@pytest.mark.parametrize("wrap", [lambda h: [h], lambda h: {"x": h}], ids=["list", "dict"])
def test_frozen_convolution_behind_the_layers_keeps_their_gradient(wrap):
    tower = _WithNeck(wrap)
    P.requires_grad_for_gradient_checkpointing(_Model(tower))
    x = torch.randn(2, 3, 8, 8)
    tower(x).sum().backward()
    assert x.grad is None and all(block.weight.grad is not None for block in tower.blocks)
