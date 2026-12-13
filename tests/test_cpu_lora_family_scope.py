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


import pytest

ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTENTION = {"q_proj", "k_proj", "v_proj", "o_proj"}
MLP = {"gate_proj", "up_proj", "down_proj"}


def _qwen3(layers = 2):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    config = Qwen3Config(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = layers,
                         num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8,
                         max_position_embeddings = 32, pad_token_id = 0)
    return Qwen3ForCausalLM(config)


def _lora_modules(peft_model):
    return {name.split(".lora_A")[0].removeprefix("base_model.model.")
            for name, _ in peft_model.named_parameters() if ".lora_A" in name}


def _trainable_leaves(peft_model):
    return {name.split(".lora_")[0].rsplit(".", 1)[-1]
            for name, p in peft_model.named_parameters() if p.requires_grad}


@pytest.mark.parametrize("targets", [None, ALL])
@pytest.mark.parametrize("flag, expected", [("finetune_mlp_modules", ATTENTION), ("finetune_attention_modules", MLP)])
def test_disabled_family_gets_no_adapter(targets, flag, expected):
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = targets, use_gradient_checkpointing = False,
                                             **{flag: False})
    assert _trainable_leaves(peft_model) == expected
    assert len(_lora_modules(peft_model)) == 2 * len(expected)
    assert isinstance(peft_model.peft_config["default"].target_modules, set)  # still leaf names


def test_family_scope_keeps_layers_to_transform():
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = ALL, layers_to_transform = [1],
                                             finetune_mlp_modules = False, use_gradient_checkpointing = False)
    assert _lora_modules(peft_model) == {f"model.layers.1.self_attn.{m}" for m in ATTENTION}


def test_family_scope_covers_replicated_layers():
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = ["q_proj", "down_proj"],
                                             finetune_mlp_modules = False, layer_replication = [(0, 2), (0, 1)],
                                             use_gradient_checkpointing = False)
    assert _lora_modules(peft_model) == {f"model.layers.{i}.self_attn.q_proj" for i in range(3)}


def test_family_scope_merges_caller_exclude_modules():
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = ALL, finetune_mlp_modules = False,
                                             exclude_modules = ["k_proj"], use_gradient_checkpointing = False)
    assert _trainable_leaves(peft_model) == ATTENTION - {"k_proj"}


def test_fused_projections_follow_the_family_scope():
    from transformers import Phi3Config, Phi3ForCausalLM
    from unsloth_zoo.cpu.loader import FastCPUModel
    config = Phi3Config(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                        num_attention_heads = 4, num_key_value_heads = 4, max_position_embeddings = 32,
                        pad_token_id = 0)
    peft_model = FastCPUModel.get_peft_model(Phi3ForCausalLM(config), r = 4, finetune_attention_modules = False,
                                             use_gradient_checkpointing = False)
    assert _trainable_leaves(peft_model) == {"gate_up_proj", "down_proj"}


def _gpt2():
    from transformers import GPT2Config, GPT2LMHeadModel
    return GPT2LMHeadModel(GPT2Config(vocab_size = 64, n_embd = 32, n_layer = 2, n_head = 4, n_positions = 32))


def _opt():
    from transformers import OPTConfig, OPTForCausalLM
    return OPTForCausalLM(OPTConfig(vocab_size = 64, hidden_size = 32, ffn_dim = 64, num_hidden_layers = 2,
                                    num_attention_heads = 4, max_position_embeddings = 32, word_embed_proj_dim = 32))


def _mixtral():
    from transformers import MixtralConfig, MixtralForCausalLM
    return MixtralForCausalLM(MixtralConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 32,
                                            num_hidden_layers = 1, num_attention_heads = 4, num_key_value_heads = 2,
                                            num_local_experts = 2, num_experts_per_tok = 1,
                                            max_position_embeddings = 32))


@pytest.mark.parametrize("build, targets, flag, expected", [
    (_gpt2, ["c_attn", "c_proj", "c_fc"], "finetune_mlp_modules", {"attn.c_attn", "attn.c_proj"}),
    (_gpt2, ["c_attn", "c_proj", "c_fc"], "finetune_attention_modules", {"mlp.c_fc", "mlp.c_proj"}),
    (_gpt2, ["c_attn"], "finetune_mlp_modules", {"attn.c_attn"}),
    (_opt, ["q_proj", "v_proj", "fc1", "fc2"], "finetune_attention_modules", {"fc1", "fc2"}),
    (_opt, ["q_proj", "v_proj", "fc1", "fc2"], "finetune_mlp_modules", {"self_attn.q_proj", "self_attn.v_proj"}),
])
def test_layouts_without_mlp_tags(build, targets, flag, expected):
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(build(), r = 4, target_modules = targets, use_gradient_checkpointing = False,
                                             **{flag: False})
    lora = _lora_modules(peft_model)
    assert {m.split(".layers.")[-1].split(".h.")[-1].split(".", 1)[-1] for m in lora} == expected


def test_routed_experts_follow_the_mlp_family():
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = _mixtral()
    experts = {name for name, _ in model.named_modules() if ".experts." in name and name.endswith(("w1", "w2", "w3"))}
    if not experts:
        pytest.skip("this transformers stores Mixtral experts as fused parameters")
    peft_model = FastCPUModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "o_proj", "w1", "w2", "w3"],
                                             finetune_attention_modules = False, use_gradient_checkpointing = False)
    assert _lora_modules(peft_model) == experts


def test_peft_default_targets_follow_the_family_scope():
    from unsloth_zoo.cpu.loader import FastCPUModel
    # PEFT's GPT-2 default is c_attn alone, so attention off leaves nothing to train.
    with pytest.raises(RuntimeError, match = "finetune_attention_modules = False"):
        FastCPUModel.get_peft_model(_gpt2(), r = 4, finetune_attention_modules = False, use_gradient_checkpointing = False)
    peft_model = FastCPUModel.get_peft_model(_gpt2(), r = 4, finetune_mlp_modules = False, use_gradient_checkpointing = False)
    assert _trainable_leaves(peft_model) == {"c_attn"}


def test_all_linear_trains_every_family():
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = "all-linear", finetune_mlp_modules = False,
                                             use_gradient_checkpointing = False)
    assert ATTENTION | MLP <= _trainable_leaves(peft_model)


def test_both_families_enabled_is_unchanged():
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, use_gradient_checkpointing = False)
    assert _trainable_leaves(peft_model) == ATTENTION | MLP
    assert isinstance(peft_model.peft_config["default"].target_modules, set)
    assert not peft_model.peft_config["default"].exclude_modules


@pytest.mark.parametrize("targets", [None, ALL, ["c_attn"]])
def test_both_families_disabled_is_an_error(targets):
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = _qwen3()
    with pytest.raises(RuntimeError, match = "No modules to finetune"):
        FastCPUModel.get_peft_model(model, r = 4, target_modules = targets, finetune_attention_modules = False,
                                    finetune_mlp_modules = False, use_gradient_checkpointing = False)


@pytest.mark.parametrize("pattern", ["(?i).*K_PROJ", "(?i)(?s).*K_PROJ", "(?x).*k_proj  # keys", ".*q_proj_x|.*k_proj"])
def test_family_scope_keeps_caller_regex_meaning(pattern):
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = ALL, finetune_mlp_modules = False,
                                             exclude_modules = pattern, use_gradient_checkpointing = False)
    assert _trainable_leaves(peft_model) == ATTENTION - {"k_proj"}


@pytest.mark.parametrize("flag, expected", [
    ("finetune_attention_modules", {"0.feed_forward.w1", "0.feed_forward.w2", "1.feed_forward.w1", "1.feed_forward.w2"}),
    ("finetune_mlp_modules", {"0.conv.in_proj", "0.conv.out_proj", "1.self_attn.q_proj", "1.self_attn.out_proj"}),
])
def test_lfm2_shortconv_follows_the_attention_flag(flag, expected):
    from transformers import Lfm2Config, Lfm2ForCausalLM
    from unsloth_zoo.cpu.loader import FastCPUModel
    config = Lfm2Config(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
                        num_attention_heads = 4, num_key_value_heads = 2, layer_types = ["conv", "full_attention"],
                        max_position_embeddings = 32)
    peft_model = FastCPUModel.get_peft_model(Lfm2ForCausalLM(config), r = 4,
                                             target_modules = ["in_proj", "out_proj", "q_proj", "w1", "w2"],
                                             use_gradient_checkpointing = False, **{flag: False})
    assert {m.split(".layers.")[-1] for m in _lora_modules(peft_model)} == expected


def _recurrent_gemma():
    from transformers import RecurrentGemmaConfig, RecurrentGemmaForCausalLM
    config = RecurrentGemmaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 3,
                                  num_attention_heads = 4, num_key_value_heads = 2, lru_width = 32,
                                  attention_window_size = 16, pad_token_id = 0)
    return RecurrentGemmaForCausalLM(config)


@pytest.mark.parametrize("flag, attention_adapters, mlp_adapters", [
    ("finetune_mlp_modules", 4, 0), ("finetune_attention_modules", 0, 9),
])
def test_attention_classes_without_attention_in_the_path(flag, attention_adapters, mlp_adapters):
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_recurrent_gemma(), r = 4, use_gradient_checkpointing = False,
                                             **{flag: False})
    lora = _lora_modules(peft_model)
    assert sum(".temporal_block." in m for m in lora) == attention_adapters
    assert sum(".mlp_block." in m for m in lora) == mlp_adapters


def test_nemotron_h_mixer_blocks_follow_their_class():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "NemotronHConfig"):
        pytest.skip("this transformers has no Nemotron-H")
    from unsloth_zoo.cpu.loader import FastCPUModel
    config = transformers.NemotronHConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_attention_heads = 4, num_key_value_heads = 2,
        head_dim = 8, layers_block_type = ["mamba", "attention", "mlp"], mamba_num_heads = 4, mamba_head_dim = 8,
        ssm_state_size = 8, n_groups = 1, chunk_size = 16, use_mamba_kernels = False, max_position_embeddings = 32)
    targets = ["q_proj", "o_proj", "up_proj", "down_proj", "in_proj"]  # newer PEFT refuses Mamba's out_proj
    peft_model = FastCPUModel.get_peft_model(transformers.NemotronHForCausalLM(config), r = 4, target_modules = targets,
                                             finetune_mlp_modules = False, use_gradient_checkpointing = False)
    lora = {m.split(".layers.")[-1] for m in _lora_modules(peft_model)}
    assert lora == {"0.mixer.in_proj", "1.mixer.q_proj", "1.mixer.o_proj"}


def test_dotted_targets_do_not_exempt_bare_leaves():
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(1), r = 4,
                                             target_modules = ["q_proj", "up_proj", "model.layers.0.mlp.down_proj"],
                                             finetune_mlp_modules = False, use_gradient_checkpointing = False)
    assert _lora_modules(peft_model) == {"model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj"}


def test_verbose_caller_regex_with_spaced_flags():
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = ALL, finetune_mlp_modules = False,
                                             exclude_modules = "(?x)  (?i).*K_PROJ", use_gradient_checkpointing = False)
    assert _trainable_leaves(peft_model) == ATTENTION - {"k_proj"}


@pytest.mark.parametrize("targets, flag, expected", [
    (["q_proj", "up_proj"], "finetune_mlp_modules", {"model.layers.0.self_attn.q_proj"}),
    (["q_proj"], "finetune_attention_modules", {"model.layers.0.mlp.down_proj"}),
])
def test_target_parameters_follow_the_family_scope(targets, flag, expected):
    import inspect
    from peft import LoraConfig
    from unsloth_zoo.cpu.loader import FastCPUModel
    if "target_parameters" not in inspect.signature(LoraConfig).parameters:
        pytest.skip("this PEFT has no target_parameters")
    peft_model = FastCPUModel.get_peft_model(_qwen3(1), r = 4, target_modules = targets,
                                             target_parameters = ["down_proj.weight"],
                                             use_gradient_checkpointing = False, **{flag: False})
    trainable = {name.split(".lora_")[0].removeprefix("base_model.model.")
                 for name, p in peft_model.named_parameters() if p.requires_grad}
    assert {t.replace(".base_layer", "") for t in trainable} == expected
