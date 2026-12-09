# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Qwen4-35B-A3B (qwen4_moe, transformers 5.26+) takes the Qwen4Exp patches, and transformers 5.26's top-k QSA
indexer keeps its own forward (the mask-returning fast path raised on every forward)."""

import importlib

import pytest
import torch

transformers = pytest.importorskip("transformers")


def _modeling(family):
    try:
        return importlib.import_module(f"transformers.models.{family}.modeling_{family}")
    except Exception:
        pytest.skip(reason=f"transformers {transformers.__version__} predates {family}")


def _tiny_config(family):
    from transformers import AutoConfig

    text = dict(
        model_type=f"{family}_text", vocab_size=512, hidden_size=64, num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=32, shared_expert_intermediate_size=32, hc_count=4, hc_lowrank=8, ple_layer_ids=[2],
        ple_embed_dim=64, ngram_vocab_size_base=100, make_ngram_vocab_size_divisible_by=16, split_ngram_parts=2,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4,
        eos_token_id=1, output_gate_type="sigmoid", max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    )
    return AutoConfig.for_model(family, text_config=text, vision_config={"depth": 1, "hidden_size": 32,
                                "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 64}).text_config


@pytest.mark.parametrize("family", ["qwen4_moe", "qwen4_exp"])
def test_patched_forward_matches_transformers(family):
    modeling = _modeling(family)
    from transformers import AutoModelForCausalLM

    config = _tiny_config(family)
    torch.manual_seed(0)
    reference = AutoModelForCausalLM.from_config(config).eval()
    ids = torch.randint(2, 512, (2, 40))
    try:
        with torch.no_grad():
            expected = reference(input_ids=ids, labels=ids)
    except RuntimeError as e:  # transformers' own forward needs a newer torch than this one
        pytest.skip(reason=f"stock forward needs a newer torch (transformers {transformers.__version__}, "
                           f"torch {torch.__version__}): {e}")

    from unsloth_zoo.temporary_patches import qwen4_exp

    qwen4_exp.patch_qwen4_exp()
    prefix = "Qwen4Moe" if family == "qwen4_moe" else "Qwen4Exp"
    # The family's MoE and PLE layers are Unsloth's.
    assert getattr(modeling, f"{prefix}TextExperts").forward.__module__ != modeling.__name__
    assert getattr(modeling, f"{prefix}TextPLELayer").forward is qwen4_exp.qwen4_exp_ple_layer_forward
    ple_reference = qwen4_exp._reference_qwen4_moe_ple_forward if family == "qwen4_moe" else qwen4_exp._reference_ple_forward
    assert ple_reference.__module__ == modeling.__name__
    assert getattr(getattr(modeling, f"{prefix}TextNGramEmbedding").__init__, "_unsloth_frozen_table", False)
    topk_qsa = hasattr(modeling, "select_compression_indices")
    indexer_forward = getattr(modeling, f"{prefix}TextQSAIndexer").forward
    patched_indexer = indexer_forward in (qwen4_exp.qwen4_exp_qsa_indexer_forward,
                                          qwen4_exp.qwen4_exp_qsa_indexer_forward_guarded)
    assert patched_indexer is not topk_qsa

    model = AutoModelForCausalLM.from_config(config).eval()
    model.load_state_dict(reference.state_dict())
    with torch.no_grad():
        got = model(input_ids=ids, labels=ids)
    torch.testing.assert_close(got.logits, expected.logits)
    torch.testing.assert_close(got.loss, expected.loss)


def test_qwen4_moe_takes_qwen4_exp_lora_rules():
    from unsloth_zoo.peft_utils import QWEN4_EXP_MODEL_TYPES
    from unsloth_zoo.temporary_patches.fla_vendor import _REPAIR_MODELING
    from unsloth_zoo.temporary_patches.gdn_causal_conv1d import _GDN_MODELING

    assert {"qwen4_moe", "qwen4_moe_text"} <= QWEN4_EXP_MODEL_TYPES
    assert "qwen4_moe" in _REPAIR_MODELING and "qwen4_moe" in _GDN_MODELING


def test_qwen4_moe_disk_table_load_matches_normal_load(tmp_path, monkeypatch):
    _modeling("qwen4_moe")
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.frozen_table_store import UnslothFrozenTableEmbedding
    from unsloth_zoo.temporary_patches import qwen4_exp

    qwen4_exp.patch_qwen4_exp()
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(_tiny_config("qwen4_moe"))  # from_config: a real table
    with torch.no_grad():
        model.model.layers[1].ple.ple_embedding.ngram_embedding.weight.normal_(0, 1)
    model.save_pretrained(str(tmp_path), max_shard_size="40KB")
    ids = torch.randint(2, 512, (2, 24))

    def load(mode):
        monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", mode)
        loaded = AutoModelForCausalLM.from_pretrained(str(tmp_path)).eval()
        with torch.no_grad():
            return loaded, loaded(input_ids=ids).logits

    ref, ref_logits = load("gpu")
    assert type(ref.model.layers[1].ple.ple_embedding.ngram_embedding) is torch.nn.Embedding
    disk, disk_logits = load("disk")
    emb = disk.model.layers[1].ple.ple_embedding.ngram_embedding
    assert isinstance(emb, UnslothFrozenTableEmbedding) and emb.is_bound and emb.table_name.startswith("qwen4_moe")
    torch.testing.assert_close(disk_logits, ref_logits, rtol=0, atol=0)


def test_qwen4_moe_ple_forward_without_kernel_funcs_matches(monkeypatch):
    modeling = _modeling("qwen4_moe")
    from unsloth_zoo.temporary_patches import qwen4_exp

    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "gpu")
    qwen4_exp.patch_qwen4_exp()
    assert modeling.Qwen4MoeTextPLELayer.forward is qwen4_exp.qwen4_exp_ple_layer_forward
    config = _tiny_config("qwen4_moe")
    torch.manual_seed(0)
    layer = modeling.Qwen4MoeTextPLELayer(config, layer_idx=1, ple_layer_index=0).eval()
    if "_kernel_funcs" not in layer.__dict__:
        pytest.skip(reason="this transformers / kernels does not wrap the PLE layer in use_kernelized_func")
    hidden_states = torch.randn(2, 12, config.hc_count * config.hidden_size)
    input_ids = torch.randint(2, 512, (2, 12))
    with torch.no_grad():
        want = layer(hidden_states, input_ids, None)
        # As Unsloth's compiled copy of the class builds it: no use_kernelized_func __init__, so no _kernel_funcs.
        del layer.__dict__["_kernel_funcs"]
        got = layer(hidden_states, input_ids, None)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
