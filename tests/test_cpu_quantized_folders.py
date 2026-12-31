# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import os

import pytest
import torch
from test_cpu_4bit_expert_stacks import (  # noqa: F401
    _PLAIN, IDS, _cpu_4bit, _load, _logits, _plain, _write, checkpoint, layout, plain_cpu_process, transformers)

from unsloth_zoo.cpu import FastCPUModel, loader


@pytest.mark.skipif(_PLAIN, reason = "is that process")
def test_in_a_plain_cpu_process():
    plain_cpu_process(__file__)


def _train(model, steps = 3):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-2)
    for _ in range(steps):
        loss = model(input_ids = IDS, labels = IDS).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()


@_plain
@pytest.mark.parametrize("folder", ["renamed", "tiny-bnb-4bit"])
def test_full_finetuning_unpacks_a_4bit_folder_of_any_name(checkpoint, layout, tmp_path, folder):
    packed, dense = checkpoint
    path = str(tmp_path / folder)
    os.rename(packed, path)
    model = _load(path, load_in_4bit = False, full_finetuning = True)
    torch.testing.assert_close(_logits(model), _logits(_load(dense, load_in_4bit = False)), atol = 1e-5, rtol = 0)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    assert all(p.requires_grad and p.dtype == torch.float32 for p in model.parameters())
    assert not getattr(model, "is_loaded_in_4bit", False)
    _train(model)
    after = dict(model.named_parameters())
    assert not [n for n in before if ".experts." not in n and torch.equal(before[n], after[n])]
    assert any(".experts." in n and not torch.equal(before[n], after[n]) for n in before)
    want = _logits(model)
    model.save_pretrained(str(tmp_path / "trained"))
    torch.testing.assert_close(_logits(_load(str(tmp_path / "trained"), load_in_4bit = False)), want,
                               atol = 1e-5, rtol = 0)


@_plain
def test_lora_on_a_4bit_folder_loaded_without_load_in_4bit(checkpoint, layout, tmp_path):
    packed, dense = checkpoint
    path = str(tmp_path / "tiny-unsloth-bnb-4bit")
    os.rename(packed, path)
    torch.testing.assert_close(_logits(_load(path, load_in_4bit = False)), _logits(_load(dense, load_in_4bit = False)),
                               atol = 1e-5, rtol = 0)


@pytest.fixture
def mxfp4(tmp_path):
    from safetensors.torch import load_file, save_file

    folder = str(tmp_path / "my-model")
    config = transformers.GptOssConfig(
        vocab_size = 128, hidden_size = 64, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 32, num_local_experts = 4, num_experts_per_tok = 2, sliding_window = 16,
        max_position_embeddings = 64, tie_word_embeddings = False, pad_token_id = 0,
        layer_types = ["sliding_attention", "full_attention"])
    torch.manual_seed(0)
    transformers.AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(folder)
    tensors = load_file(folder + "/model.safetensors")
    for name in [n for n in tensors if n.endswith((".experts.gate_up_proj", ".experts.down_proj"))]:
        experts, wide, inner = tensors.pop(name).shape
        tensors[name + "_blocks"] = torch.randint(0, 256, (experts, inner, wide // 32, 16), dtype = torch.uint8)
        tensors[name + "_scales"] = torch.full((experts, inner, wide // 32), 121, dtype = torch.uint8)
    save_file(tensors, folder + "/model.safetensors", metadata = {"format": "pt"})
    with open(folder + "/config.json") as f:
        fields = json.load(f)
    fields["quantization_config"] = dict(quant_method = "mxfp4", modules_to_not_convert = ["lm_head"])
    with open(folder + "/config.json", "w") as f:
        json.dump(fields, f)
    return folder


@_plain
@pytest.mark.parametrize("full", [True, False])
def test_mxfp4_experts_are_unpacked_so_that_training_goes_through_them(mxfp4, full):
    from transformers import AutoModelForCausalLM, Mxfp4Config
    model = _load(mxfp4, load_in_4bit = False, full_finetuning = full)
    assert not [m for m in model.modules() if type(m).__name__ == "Mxfp4GptOssExperts"]
    want = AutoModelForCausalLM.from_pretrained(
        mxfp4, quantization_config = Mxfp4Config(dequantize = True), dtype = torch.float32).float()
    model.train()
    want.train()
    for m in (model, want):
        m.get_input_embeddings().weight.requires_grad_(True)
        m(input_ids = IDS, labels = IDS).loss.backward()
    torch.testing.assert_close(model.get_input_embeddings().weight.grad, want.get_input_embeddings().weight.grad)
    if full:
        experts = [p for n, p in model.named_parameters() if n.endswith((".experts.gate_up_proj", ".experts.down_proj"))]
        assert len(experts) == 4 and all(p.requires_grad and p.grad.any() for p in experts)


@_plain
def test_experts_kept_packed_by_the_caller_cannot_be_trained(monkeypatch):
    class Mxfp4GptOssExperts(torch.nn.Module):
        pass

    monkeypatch.setenv("UNSLOTH_MXFP4_KEEP_PACKED", "1")
    assert loader._trainable_mxfp4_config() is None
    model = torch.nn.Sequential(Mxfp4GptOssExperts())
    with pytest.raises(RuntimeError, match = "wrong gradients"):
        FastCPUModel.get_peft_model(model)


@_plain
@pytest.mark.parametrize("name", ["weight", "qweight"])
def test_full_finetuning_refuses_weights_that_stay_packed(name):
    model, packed = torch.nn.Linear(4, 4), torch.zeros(4, 4, dtype = torch.int32)
    if name == "weight":
        model.weight = torch.nn.Parameter(packed, requires_grad = False)
    else:
        model.register_buffer(name, packed)
    with pytest.raises(RuntimeError, match = f"org/x stores {name} packed"):
        loader._unpack_for_full_finetuning(model, torch.float32, "org/x")


@_plain
def test_mxfp4_linears_stay_in_bf16_when_asked(mxfp4, monkeypatch):
    want = _logits(_load(mxfp4, load_in_4bit = False))
    monkeypatch.setenv("UNSLOTH_CPU_FROZEN_BF16", "1")
    model = _load(mxfp4, load_in_4bit = False)
    assert model.model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16
    torch.testing.assert_close(_logits(model), want)


@_plain
@pytest.mark.parametrize("layout", ["gpt_oss"])
def test_unpacked_experts_replace_the_old_ones_one_layer_at_a_time(checkpoint, layout, monkeypatch):
    import weakref
    alive, unpack = [], loader.unpack_4bit_experts

    def watched(model, dtype):
        old = [weakref.ref(p) for n, p in model.named_parameters() if ".experts." in n and p.dim() == 2]
        replace = type(model).set_submodule

        def set_submodule(self, *args, **kwargs):
            replace(self, *args, **kwargs)
            alive.append(sum(ref() is not None for ref in old) / len(old))

        monkeypatch.setattr(type(model), "set_submodule", set_submodule)
        unpack(model, dtype)

    monkeypatch.setattr(loader, "unpack_4bit_experts", watched)
    _load(checkpoint[0], load_in_4bit = False, full_finetuning = True)
    assert alive == [0.5, 0]


@_plain
@pytest.mark.parametrize("layout", ["per_expert"])
def test_a_plain_load_reads_the_quantization_once(checkpoint, layout, monkeypatch):
    calls, read = [], loader._checkpoint_quant_config
    monkeypatch.setattr(loader, "_checkpoint_quant_config", lambda *a, **k: calls.append(a) or read(*a, **k))
    _load(checkpoint[1], load_in_4bit = False)
    assert len(calls) == 1
