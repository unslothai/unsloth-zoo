# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An embedding or lm_head that accelerate keeps in RAM still runs after patch_model_and_tokenizer."""

import pytest
import torch

pytest.importorskip("bitsandbytes")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
hooks = pytest.importorskip("accelerate.hooks")

from accelerate.utils import OffloadedWeightsLoader, offload_state_dict
from unsloth_zoo import patching_utils
from unsloth_zoo.patching_utils import patch_model_and_tokenizer

IDS = torch.arange(3, 12)[None]


class _LongTokenizer:
    chat_template, pad_token_id = None, 0

    def __len__(self):
        return 70


ENDS = [("lm_head",), ("model.embed_tokens",), ("model.embed_tokens", "lm_head")]


def _dispatched(offloaded, tied, folder = None):
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, tie_word_embeddings = tied,
    )).eval()
    with torch.no_grad(): expected = model(IDS).logits
    for name in offloaded:
        module = model.get_submodule(name)
        weights = {key: value.clone() for key, value in module.state_dict().items()}
        if folder is not None:
            offload_state_dict(folder / name, weights)
            weights = OffloadedWeightsLoader(save_folder = folder / name)
        hooks.attach_align_device_hook(module, execution_device = "cpu", offload = True, weights_map = weights)
    return model, expected


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("names", ENDS)
def test_offloaded_ends_keep_their_weights(names, tied):
    model, expected = _dispatched(names, tied)
    model, _ = patch_model_and_tokenizer(model, None, do_forced_float32 = False)
    with torch.no_grad(): assert torch.equal(model(IDS).logits, expected)


@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("names", ENDS)
def test_offloaded_ends_grow_with_the_tokenizer(names, tied, disk, tmp_path):
    model, expected = _dispatched(names, tied, tmp_path if disk else None)
    model, _ = patch_model_and_tokenizer(model, _LongTokenizer(), do_forced_float32 = False)
    for name in names: assert model.get_submodule(name).weight.device.type == "meta"
    with torch.no_grad():
        for _ in range(2): assert torch.equal(model(IDS).logits[..., :64], expected)
        if not tied:  # the new rows start at the mean of the old ones; a tied table leaves them unset
            logits = model(torch.tensor([[1, 2, 68]])).logits
            assert torch.allclose(logits[..., 64:], logits[..., :64].mean(-1, keepdim = True), atol = 1e-5)


def test_a_tied_head_that_is_not_offloaded_returns_to_its_device(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():  # devices only: no card needed
        head = torch.nn.Linear(16, 70, bias = False).requires_grad_(False)
        patching_utils._move_weight(head, torch.device("cuda:0"))
    assert head.weight.device == torch.device("cuda:0") and not head.weight.requires_grad
    moved = []
    monkeypatch.setattr(patching_utils, "_move_weight", lambda module, device: moved.append((module, device)))
    model, _ = _dispatched(("model.embed_tokens",), tied = True)
    model, _ = patch_model_and_tokenizer(model, _LongTokenizer(), do_forced_float32 = False)
    assert len(moved) == 1 and moved[0][0] is model.lm_head and moved[0][1] == torch.device("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a card")
def test_a_tied_head_on_the_card_runs_there_after_the_offloaded_embedding_grows():
    model, _ = _dispatched((), tied = True)
    weights = {"weight": model.model.embed_tokens.weight.detach().clone()}
    model.cuda()
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    with torch.no_grad(): expected = model(IDS.cuda()).logits
    hooks.attach_align_device_hook(
        model.model.embed_tokens, execution_device = "cuda:0", offload = True, weights_map = weights)
    model, _ = patch_model_and_tokenizer(model, _LongTokenizer(), do_forced_float32 = False)
    with torch.no_grad(): assert torch.equal(model(IDS.cuda()).logits[..., :64], expected)
