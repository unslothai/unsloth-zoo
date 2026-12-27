# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
modeling_csm = pytest.importorskip("transformers.models.csm.modeling_csm")


def _tiny_csm():
    from transformers import CsmConfig

    depth = dict(
        hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16,
        num_codebooks = 4, vocab_size = 64, backbone_hidden_size = 32,
        max_position_embeddings = 8,
    )
    config = CsmConfig(
        hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16,
        num_codebooks = 4, vocab_size = 64, text_vocab_size = 128,
        depth_decoder_config = depth,
    )
    torch.manual_seed(0)
    return modeling_csm.CsmForConditionalGeneration._from_config(config, dtype = torch.float32).train()


def _patched():
    from unsloth_zoo.temporary_patches.misc import patch_CsmForConditionalGeneration_forward

    patch_CsmForConditionalGeneration_forward()
    assert "unsloth_zoo" in modeling_csm.CsmForConditionalGeneration.forward.__module__


def test_no_depth_decoder_frames_trains_backbone_only():
    _patched()
    model = _tiny_csm()
    input_ids = torch.randint(0, 60, (2, 5, 4))
    labels = input_ids.clone()
    labels[:, :, 1:] = -100

    out = model(input_ids = input_ids, labels = labels)

    assert torch.isfinite(out.loss)
    assert out.depth_decoder_loss.item() == 0.0
    torch.testing.assert_close(out.loss, out.backbone_loss)
    out.loss.backward()
    # DDP without find_unused_parameters needs every trainable decoder param in the graph.
    assert all(p.grad is not None for p in model.depth_decoder.parameters() if p.requires_grad)


def test_depth_decoder_frames_still_train():
    _patched()
    model = _tiny_csm()
    input_ids = torch.randint(0, 60, (2, 5, 4))
    labels = input_ids.clone()
    labels[0, :, 1:] = -100

    out = model(input_ids = input_ids, labels = labels)

    assert out.depth_decoder_loss.item() > 0
    torch.testing.assert_close(out.loss, out.backbone_loss + out.depth_decoder_loss)
