# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import copy
import functools

import pytest
import torch
from huggingface_hub import split_state_dict_into_shards_factory

from unsloth_zoo.saving_utils import get_torch_storage_id_new, get_torch_storage_size_new, prepare_saving


def _arena_views(n = 8, numel = 1024, pad = 0):
    arena = torch.zeros(n * numel * 4 + pad, dtype = torch.uint8)
    return arena, {f"layers.{i}.weight": arena[i * numel * 4:(i + 1) * numel * 4].view(torch.float32) for i in range(n)}


def test_sharder_sizes_a_shared_storage_by_what_torch_save_writes():
    arena, sd = _arena_views()
    split = split_state_dict_into_shards_factory(
        sd,
        max_shard_size = 3 * 4096,
        filename_pattern = "model{suffix}.bin",
        get_storage_size = functools.partial(get_torch_storage_size_new, element_size = 2),
        get_storage_id = get_torch_storage_id_new,
    )
    assert split.metadata["total_size"] == arena.nbytes
    assert len(set(split.tensor_to_filename.values())) == 1


def _block_swapped_lora_llama(tie, pad, evict):
    peft = pytest.importorskip("peft")
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 4,
                      num_attention_heads = 4, num_key_value_heads = 2, tie_word_embeddings = tie)
    model = peft.get_peft_model(LlamaForCausalLM(cfg), peft.LoraConfig(r = 4, target_modules = ["q_proj"]))
    layers = model.base_model.model.model.layers
    # BlockSwap packs LoRA base weights too, which state_dict does not expose.
    params = [p for l in layers for n, p in l.named_parameters() if "lora_" not in n]
    lora_base = sum(p.nbytes for l in layers for n, p in l.named_parameters() if "base_layer" in n)
    arena = torch.empty(sum(p.nbytes for p in params) + pad, dtype = torch.uint8)
    host, used = {}, 0
    for p in params:
        host[id(p)] = arena[used:used + p.nbytes].view(p.dtype).view(p.shape).copy_(p.data)
        used += p.nbytes

    def hook(module, sd, prefix, meta):
        for n, p in module.named_parameters(remove_duplicate = False):
            if id(p) in host and prefix + n in sd and "base_layer" not in n:
                sd[prefix + n] = host[id(p)]

    for l in layers:
        l._register_state_dict_hook(hook)
    expected = sum(p.nbytes for p in copy.deepcopy(model).merge_and_unload().parameters())
    if evict:
        for l in layers:
            l.self_attn.q_proj.base_layer.weight.data = torch.empty(0)
    return model, expected, pad + lora_base


@pytest.mark.parametrize("safe", [True, False])
@pytest.mark.parametrize("evict", [False, True])
@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("pad", [0, 4096])
def test_prepare_saving_counts_what_the_writer_writes(tmp_path, tie, pad, evict, safe):
    # torch.save writes a view's whole storage, safetensors writes each view once.
    model, expected, arena_extra = _block_swapped_lora_llama(tie, pad, evict)
    out = prepare_saving(model, save_directory = str(tmp_path), output_dtype = torch.float32, safe_serialization = safe)
    assert out[8] == expected + (0 if safe else arena_extra)
