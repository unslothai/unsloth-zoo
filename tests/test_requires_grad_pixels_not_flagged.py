"""The gradient of the raw pixels is not computed: adapters of a vision tower get the same gradients without it."""

import copy

import pytest
import torch
import transformers
from torch import nn

from unsloth_zoo import peft_utils as P

transformers.logging.set_verbosity_error()


def _tower(name):
    if name == "qwen3_vl":
        from transformers.models.qwen3_vl import modeling_qwen3_vl as m
        cfg = m.Qwen3VLVisionConfig(depth=3, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32,
                                    num_position_embeddings=16, deepstack_visual_indexes=[0, 1])
        cls = m.Qwen3VLVisionModel
    elif name == "qwen2_5_vl":
        from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as m
        cfg = m.Qwen2_5_VLVisionConfig(depth=3, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32,
                                       fullatt_block_indexes=[1])
        cls = m.Qwen2_5_VisionTransformerPretrainedModel
    else:
        from transformers.models.qwen2_vl import modeling_qwen2_vl as m
        cfg = m.Qwen2VLVisionConfig(depth=3, embed_dim=32, hidden_size=32, num_heads=2, mlp_ratio=2)
        cls = m.Qwen2VisionTransformerPretrainedModel
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    tower = cls(cfg).requires_grad_(False)
    for block in tower.blocks:
        for sub in block.modules():
            if isinstance(sub, nn.Linear):
                sub.weight.requires_grad_(True)  # stands in for the adapters
    return tower.train(), cfg


class _Model(nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.model = nn.Module()
        self.model.visual = visual


def _features(out):
    return out if isinstance(out, torch.Tensor) else getattr(out, "pooler_output", out[0])


def _run(tower, cfg, checkpointing):
    if checkpointing:
        tower.gradient_checkpointing_enable({"use_reentrant": True})
    seen = []
    conv = tower.patch_embed.proj
    size = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size ** 2
    pixels = torch.randn(4 * 6 + 8 * 4, size, generator=torch.Generator().manual_seed(1))
    handle = conv.register_full_backward_hook(lambda *a: seen.append(1))
    # What the pre-hook on the tower does in training
    out = _features(tower(pixels, grid_thw=torch.tensor([[1, 4, 6], [1, 8, 4]])))
    out.square().sum().backward()
    handle.remove()
    grads = {n: p.grad.clone() for n, p in tower.named_parameters() if p.grad is not None}
    tower.zero_grad(set_to_none=True)
    return out.detach(), grads, pixels.grad, len(seen)


@pytest.mark.parametrize("checkpointing", [False, True], ids=["plain", "checkpoint"])
@pytest.mark.parametrize("name", ["qwen2_vl", "qwen2_5_vl", "qwen3_vl"])
def test_same_gradients_without_the_convolution_backward(monkeypatch, name, checkpointing):
    tower, cfg = _tower(name)
    P.requires_grad_for_gradient_checkpointing(_Model(tower))
    # Newer transformers name the embedding of some towers: the older hook on its output already does the same there.
    flagged = any(h.__name__ == "requires_grad_pre_hook" for h in tower._forward_pre_hooks.values())
    assert flagged or name != "qwen3_vl"
    monkeypatch.setattr(P, "_VISION_PIXEL_GRAD", [True])
    before = _run(tower, cfg, checkpointing)
    monkeypatch.setattr(P, "_VISION_PIXEL_GRAD", [False])
    after = _run(tower, cfg, checkpointing)
    assert (before[2] is not None, before[3]) == (flagged, int(flagged))  # before: the convolution runs backward
    assert after[2] is None and after[3] == 0
    assert torch.equal(before[0], after[0])
    assert before[1].keys() == after[1].keys() and len(after[1]) >= 12
    assert all(torch.equal(before[1][k], after[1][k]) for k in before[1])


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
