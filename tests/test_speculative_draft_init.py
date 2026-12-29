# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

torch = pytest.importorskip("torch")

from unsloth_zoo.speculative.dspark import Qwen3DSparkDrafter  # noqa: E402
from unsloth_zoo.speculative.eagle3 import build_eagle3_drafter, build_eagle3_vocab_map  # noqa: E402


@pytest.mark.parametrize("kind", ["eagle_full", "eagle_subset", "dspark"])
@pytest.mark.parametrize("dtype", [None, torch.bfloat16])
def test_draft_weights_do_not_round_trip_through_cpu(kind, dtype):
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers import Qwen3Config, Qwen3ForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Qwen3Config(vocab_size = 97, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 4,
                      num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, tie_word_embeddings = True)
    target = Qwen3ForCausalLM(cfg).to(device = device, dtype = torch.bfloat16).eval()
    assert target.lm_head.weight is target.model.embed_tokens.weight
    vocab = 40 if kind == "eagle_subset" else 97
    d2t, t2d = build_eagle3_vocab_map([list(range(0, 97, 2))], 97, vocab)
    expected = target.lm_head.weight.detach()[t2d.to(device)].to(dtype or torch.float32)

    class CheckStaging(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            if func == torch.ops.aten._to_copy.default and args[0].is_cuda and args[0].shape == expected.shape:
                dst = (kwargs or {}).get("device")
                assert dst is None or dst.type != "cpu"
            if func == torch.ops.aten.copy_.default and args[1].is_cuda and args[1].shape == expected.shape:
                assert args[0].device.type != "cpu"
            return func(*args, **(kwargs or {}))

    with CheckStaging():
        if kind == "dspark":
            draft = Qwen3DSparkDrafter.from_target(target, [0, 2], 96, num_draft_layers = 1, dtype = dtype)
        else:
            draft = build_eagle3_drafter(target, d2t, t2d, aux_layer_ids = [1, 2, 3], dtype = dtype)

    weight = draft.lm_head.weight
    assert isinstance(weight, torch.nn.Parameter) and weight.is_contiguous()
    assert weight.device == expected.device and weight.dtype == expected.dtype and torch.equal(weight, expected)
    if kind == "dspark":
        embed = draft.embed_tokens.weight
        assert weight.requires_grad and embed.requires_grad and torch.equal(embed, expected)
        assert embed.data_ptr() != target.model.embed_tokens.weight.data_ptr()
        draft.freeze_shared()
        assert not embed.requires_grad
    else:
        assert draft._embed_weight is target.model.embed_tokens.weight
    assert not weight.requires_grad
    x = torch.randn(3, 64, device = device, dtype = expected.dtype, requires_grad = True)
    draft.lm_head(x).sum().backward()
    assert torch.isfinite(x.grad).all() and weight.grad is None
    with torch.no_grad():
        weight.zero_()
    assert torch.equal(target.lm_head.weight.detach()[t2d.to(device)].to(expected.dtype), expected)
    if kind == "dspark":
        assert torch.equal(embed, expected)
