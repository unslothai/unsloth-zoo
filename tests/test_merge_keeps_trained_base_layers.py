# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import copy
import shutil

import pytest
import torch

import _merge_e2e_helpers as H
from test_merge_single_pass_shards import _cold_hub, _counted_push, _digests


def _model(tmp_path, bias = "none", classifier = False, shard_size = "5GB"):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, LlamaConfig

    H.set_offline_cpu_env()
    config = LlamaConfig(
        vocab_size=96, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, tie_word_embeddings=False, mlp_bias=True, num_labels=3, pad_token_id=0,
    )
    base = str(tmp_path / "base")
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config).float().save_pretrained(base, max_shard_size=shard_size)
    auto = AutoModelForSequenceClassification if classifier else AutoModelForCausalLM
    model = auto.from_pretrained(base, dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(r=2, target_modules=["q_proj", "up_proj"], bias=bias))
    H.seed_lora(model)
    return model, base


def _train(model, name):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith(name): p.requires_grad_(True).add_(torch.randn_like(p))


@pytest.mark.parametrize("bias", ["none", "lora_only"])
@pytest.mark.parametrize("trained", [
    "norm.weight", "down_proj.weight", "down_proj.bias", "up_proj.base_layer.bias", "lm_head.weight", "embed_tokens.weight"])
def test_layers_trained_beside_the_lora_are_written(tmp_path, trained, bias):
    model, base = _model(tmp_path, bias)
    _train(model, trained)
    want = {k: v.clone() for k, v in copy.deepcopy(model).merge_and_unload().state_dict().items()}
    H.run_merge(model, base, str(tmp_path / "out"), save_dtype=torch.float32)
    got = H.read_safetensors_dir(str(tmp_path / "out"))
    assert got.keys() == want.keys()
    for name, weight in want.items():
        torch.testing.assert_close(got[name], weight, rtol=1e-5, atol=1e-5, msg=name)


def test_a_new_head_trained_without_a_copy_is_written(tmp_path):
    model, base = _model(tmp_path, classifier=True)
    head = next(p for n, p in model.named_parameters() if n.endswith("score.weight"))
    _train(model, "score.weight")
    H.run_merge(model, base, str(tmp_path / "out"), save_dtype=torch.float32)
    assert torch.equal(H.read_safetensors_dir(str(tmp_path / "out"))["score.weight"], head)


def test_a_trained_weight_the_merge_reads_from_the_checkpoint_stops_it(tmp_path):
    model, base = _model(tmp_path)
    _train(model, "q_proj.base_layer.weight")
    with pytest.raises(RuntimeError, match="2 weights of the base model were trained beside the LoRA"):
        H.run_merge(model, base, str(tmp_path / "out"), save_dtype=torch.float32)
    assert not (tmp_path / "out").exists()


def test_an_offloaded_layer_is_not_taken_for_a_trained_one(tmp_path):
    from unsloth_zoo.saving_utils import trained_base_weights

    model, _ = _model(tmp_path)
    _train(model, "down_proj.weight")
    names = sorted(trained_base_weights(model)[0])
    assert [name.rpartition(".")[2] for name in names] == ["down_proj"] * 2
    layer = model.get_base_model().get_submodule(names[0])
    layer.weight = torch.nn.Parameter(layer.weight.to("meta"))
    assert sorted(trained_base_weights(model)[0]) == names[1:]


def _plain_save(model, base, out, dtype=torch.bfloat16):
    from unsloth_zoo import saving_utils as S

    S.merge_and_overwrite_lora(
        lambda *a, **k: base, model=model, save_directory=str(out), save_method="merged_16bit", output_dtype=dtype,
        without_adapter=True)
    return H.read_safetensors_dir(str(out))


@pytest.mark.parametrize("lora", [True, False])
def test_what_nobody_changed_keeps_the_bytes_of_the_checkpoint(tmp_path, lora):
    from transformers import AutoModelForCausalLM

    model, base = _model(tmp_path)
    model = model.to(torch.bfloat16) if lora else AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    for train in (False, True):
        for name, param in model.named_parameters():
            if ".lora_" not in name and not name.endswith(".base_layer.weight"): param.requires_grad_(train)
        out = tmp_path / str(train)
        if lora: H.run_merge(model, base, str(out), save_dtype=torch.bfloat16)
        else: _plain_save(model, base, out)
    assert _digests(tmp_path / "True") == _digests(tmp_path / "False")
    got, want = H.read_safetensors_dir(str(tmp_path / "True")), H.read_safetensors_dir(base)
    assert got.keys() == want.keys()
    assert all(torch.equal(got[name], want[name]) for name in want if not (lora and name.endswith(("q_proj.weight", "up_proj.weight"))))


@pytest.mark.parametrize("family", ["qwen2_5_vl", "mixtral", "nomic_bert"])
@pytest.mark.parametrize("trained", [False, True])
def test_a_model_without_a_lora_writes_only_names_of_its_checkpoint(tmp_path, family, trained):
    import transformers as T

    H.set_offline_cpu_env()
    small = dict(vocab_size=96, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4)
    if family == "qwen2_5_vl":
        cls, config = T.Qwen2_5_VLForConditionalGeneration, T.Qwen2_5_VLConfig(
            text_config=dict(small, num_key_value_heads=2, rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]}),
            vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32))
    elif family == "mixtral":
        cls, config = T.MixtralForCausalLM, T.MixtralConfig(**small, num_key_value_heads=2, num_local_experts=2)
    else:
        if not hasattr(T, "NomicBertModel"): pytest.skip(reason="this Transformers has no NomicBert")
        cls, config = T.NomicBertModel, T.NomicBertConfig(**small)
    base = str(tmp_path / "base")
    torch.manual_seed(0)
    cls(config).to(torch.bfloat16).save_pretrained(base)
    model = cls.from_pretrained(base, dtype=torch.bfloat16)
    norms = [p for n, p in model.named_parameters() if "norm" in n and n.endswith(".weight")]
    if trained:
        with torch.no_grad(): [p.add_(1) for p in norms]
    model.save_pretrained(tmp_path / "want")
    got, want = _plain_save(model, base, tmp_path / "out"), H.read_safetensors_dir(str(tmp_path / "want"))
    if family != "mixtral": assert got.keys() == want.keys()  # the merge stacks its experts
    both = got.keys() & want.keys()
    assert sum("norm" in name for name in both) >= len(norms)
    assert all(torch.equal(got[name], want[name]) for name in both)


def test_a_trained_part_of_a_fused_tensor_stops_the_merge(tmp_path):
    import transformers as T
    from peft import LoraConfig, get_peft_model

    if not hasattr(T, "NomicBertModel"): pytest.skip(reason="this Transformers has no NomicBert")
    H.set_offline_cpu_env()
    base = str(tmp_path / "base")
    T.NomicBertModel(T.NomicBertConfig(
        vocab_size=96, hidden_size=32, intermediate_size=48, num_hidden_layers=1, num_attention_heads=4)).save_pretrained(base)
    model = get_peft_model(T.NomicBertModel.from_pretrained(base), LoraConfig(r=2, target_modules=["down_proj"]))
    _train(model, "k_proj.weight")
    with pytest.raises(RuntimeError, match="1 weights of the base model .*k_proj.weight.* Nothing was written"):
        H.run_merge(model, base, str(tmp_path / "out"), save_dtype=torch.float32)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("source", ["local", "cold"])
def test_a_push_shard_by_shard_takes_the_trained_layers(tmp_path, monkeypatch, source):
    monkeypatch.chdir(tmp_path)
    model, base = _model(tmp_path, shard_size="10KB")
    _train(model, "norm.weight")
    H.run_merge(model, base, str(tmp_path / "expected"), save_dtype=torch.bfloat16)
    expected = {f: d for f, d in _digests(tmp_path / "expected").items() if f.endswith(".safetensors")}
    shutil.rmtree(tmp_path / "expected")
    name = base if source == "local" else _cold_hub(monkeypatch, tmp_path, base)[0]
    assert _counted_push(monkeypatch, tmp_path, model, name, 10**12)[0] == expected
