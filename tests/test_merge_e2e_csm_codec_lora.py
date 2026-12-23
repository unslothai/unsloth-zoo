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

"""Sesame CSM: the usual LoRA target names also match its audio codec, which never trains, and newer Transformers names
the codec's modules unlike the checkpoint. That must not refuse the merge; trained LoRA without a target still must."""

import collections

import pytest
import torch

import _merge_e2e_helpers as H
import unsloth_zoo.saving_utils as SU


def _csm_with_lora(base_dir):
    transformers = pytest.importorskip("transformers", minversion = "4.52")
    from peft import LoraConfig, get_peft_model

    small = dict(num_hidden_layers = 1, num_attention_heads = 2, num_key_value_heads = 2, head_dim = 16,
                 hidden_size = 32, intermediate_size = 48)
    config = transformers.CsmConfig(
        vocab_size = 40, text_vocab_size = 64, num_codebooks = 4,
        depth_decoder_config = dict(num_codebooks = 4, backbone_hidden_size = 32, vocab_size = 40, **small),
        codec_config = dict(model_type = "mimi", num_filters = 4, codebook_size = 32, codebook_dim = 16,
                            vector_quantization_hidden_dimension = 16, num_quantizers = 4, upsample_groups = 2, **small),
        **small,
    )
    torch.manual_seed(H.SEED)
    model = transformers.CsmForConditionalGeneration(config).eval()
    model.save_pretrained(base_dir)
    model.config._name_or_path = base_dir
    return get_peft_model(model, LoraConfig(r = 2, lora_alpha = 4, target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))


def _train(peft_model, trained):
    H.seed_lora(peft_model)
    for name, module in peft_model.named_modules():
        if hasattr(module, "lora_B") and not trained(name): torch.nn.init.zeros_(module.lora_B["default"].weight)
    return H.extract_adapted(peft_model)


def _names_differ(adapted, base):
    return any(key.startswith("codec_model.") and key not in base for key in adapted)


def test_csm_merges_although_the_codec_lora_has_no_target(tmp_path, monkeypatch):
    H.set_offline_cpu_env()
    monkeypatch.delenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", raising = False)
    base_dir, out_dir = str(tmp_path / "base"), str(tmp_path / "out")
    peft_model = _csm_with_lora(base_dir)
    adapted = _train(peft_model, lambda name: "codec_model" not in name)
    base = H.read_safetensors_dir(base_dir)
    H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)
    merged = H.read_safetensors_dir(out_dir)
    assert set(merged) == set(base)
    trained = {key : a for key, a in adapted.items() if not key.startswith("codec_model.")}
    assert any(k.startswith("backbone_model.") for k in trained) and any(k.startswith("depth_decoder.") for k in trained)
    for key, a in trained.items():
        assert not torch.equal(merged[key], base[key]), f"{key} kept the base weight"
        torch.testing.assert_close(merged[key], H._ref_dense(base[key], a).to(torch.float32), atol = 1e-5, rtol = 1e-5)
    assert all(torch.equal(merged[k], base[k]) for k in set(base) - set(trained))


def test_trained_codec_lora_without_a_target_is_still_refused(tmp_path, monkeypatch):
    H.set_offline_cpu_env()
    monkeypatch.delenv("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE", raising = False)
    base_dir, out_dir = str(tmp_path / "base"), str(tmp_path / "out")
    peft_model = _csm_with_lora(base_dir)
    adapted = _train(peft_model, lambda name: True)
    if not _names_differ(adapted, H.read_safetensors_dir(base_dir)):
        pytest.skip("this Transformers names the codec's modules like the checkpoint")
    with pytest.raises(SU.PartialLoraMergeError, match = "codec_model"):
        H.run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)


def _stats(lora_B, **kwargs):
    return SU.LoraStats(torch.nn.Linear(16, 16, bias = False), torch.ones(2, 16), lora_B, 1.0, **kwargs)


@pytest.mark.parametrize("stats, reported", [
    (lambda: _stats(torch.zeros(16, 2)), False),
    (lambda: _stats(torch.ones(16, 2)), True),
    (lambda: _stats(torch.zeros(16, 2), magnitude = torch.ones(16)), True),        # DoRA can still scale the base
    (lambda: _stats(torch.zeros(16, 2), lora_B_bias = torch.ones(16)), True),
    (lambda: _stats(torch.zeros(16, 2, device = "meta")), True),                    # unknown values are not zero
])
def test_only_an_untrained_adapter_is_left_out(monkeypatch, stats, reported):
    monkeypatch.setattr(SU, "_get_checkpoint_conversion_mapping", lambda name: {})
    weights = collections.defaultdict(lambda: SU.LoraStats(None, None, None, 0))
    weights["model.language_model.layers.0.self_attn.q_proj"] = stats()
    disk = {"model.layers.0.self_attn.q_proj" : (16, 16)}
    found = SU._unresolved_lora_targets(weights, {f"{k}.weight" for k in disk}, disk, "LlamaForCausalLM")
    assert bool(found) == reported
