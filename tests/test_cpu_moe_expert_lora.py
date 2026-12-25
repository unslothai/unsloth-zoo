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

import copy

import pytest
import torch

ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _config(arch):
    import transformers
    common = dict(vocab_size = 128, hidden_size = 32, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8,
                  num_hidden_layers = 2, max_position_embeddings = 64, tie_word_embeddings = False)
    if arch == "mixtral":
        return transformers.MixtralConfig(**common, intermediate_size = 16, num_local_experts = 4,
                                          num_experts_per_tok = 2)
    if arch == "gpt_oss":
        if not hasattr(transformers, "GptOssConfig"):
            pytest.skip(reason = "this transformers has no GPT-OSS model")
        return transformers.GptOssConfig(**common, intermediate_size = 16, num_local_experts = 4,
                                         num_experts_per_tok = 2, sliding_window = 16,
                                         layer_types = ["sliding_attention", "full_attention"])
    if arch == "granitemoe":
        return transformers.GraniteMoeConfig(**common, intermediate_size = 16, num_local_experts = 4,
                                             num_experts_per_tok = 2)
    if arch == "qwen3_moe":
        return transformers.Qwen3MoeConfig(**common, intermediate_size = 64, moe_intermediate_size = 16,
                                           num_experts = 4, num_experts_per_tok = 2)
    if arch == "qwen3_next":
        if not hasattr(transformers, "Qwen3NextConfig"):
            pytest.skip(reason = "this transformers has no Qwen3-Next model")
        return transformers.Qwen3NextConfig(**common, intermediate_size = 64, moe_intermediate_size = 16,
                                            shared_expert_intermediate_size = 16, num_experts = 4,
                                            num_experts_per_tok = 2, linear_conv_kernel_dim = 4,
                                            linear_key_head_dim = 8, linear_value_head_dim = 8,
                                            linear_num_key_heads = 2, linear_num_value_heads = 4,
                                            layer_types = ["linear_attention", "full_attention"])
    return transformers.LlamaConfig(**common, intermediate_size = 64)


def _model(arch):
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(_config(arch), dtype = torch.float32)
    if arch != "llama" and not any(p.dim() == 3 for n, p in model.named_parameters() if "experts" in n):
        pytest.skip(reason = "transformers keeps per-expert Linears here, which PEFT reaches by module name")
    return model


def _expert_wrappers(model):
    from peft.tuners.lora.layer import ParamWrapper
    out = {}
    for name, module in model.named_modules():
        if isinstance(module, ParamWrapper):
            base = name.replace("base_model.model.", "", 1).replace(".base_layer", "")
            out[f"{base}.{module.parameter_name}"] = module
    return out


def _peft(model, **kwargs):
    from unsloth_zoo.cpu.loader import FastCPUModel
    kwargs.setdefault("target_modules", ALL)
    return FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 8, use_gradient_checkpointing = False, **kwargs)


@pytest.mark.parametrize("arch", ["mixtral", "gpt_oss"])
def test_expert_stacks_get_lora(arch):
    model = _peft(_model(arch))
    wrapped = sorted(_expert_wrappers(model))
    assert wrapped == [f"model.layers.{i}.mlp.experts.{leaf}" for i in (0, 1) for leaf in ("down_proj", "gate_up_proj")]


@pytest.mark.parametrize("arch", ["mixtral", "gpt_oss"])
def test_expert_lora_gradients_match_per_expert_loop_oracle(arch):
    from torch.func import functional_call
    base = _model(arch)
    oracle = copy.deepcopy(base).double()
    if hasattr(oracle, "set_experts_implementation"):
        oracle.set_experts_implementation("eager")
    else:
        oracle.config._experts_implementation = "eager"
    model = _peft(base)
    generator = torch.Generator().manual_seed(1)
    wrappers = _expert_wrappers(model)
    assert len(wrappers) == 4
    if not all(hasattr(m, "_did_swap_in_out_features") for m in wrappers.values()):
        pytest.skip(reason = "PEFT before 0.19 has no ParamWrapper layout flag to build the reference delta from")
    for module in wrappers.values():
        weight = module.lora_B["default"].weight
        with torch.no_grad():
            weight.copy_(torch.randn(weight.shape, generator = generator) * 0.05)
    ids = torch.randint(0, 128, (2, 12), generator = generator)
    model.train()
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()

    reference = dict(oracle.named_parameters())
    factors, params = {}, {}
    for name, module in wrappers.items():
        a = module.lora_A["default"].weight.detach().double().requires_grad_(True)
        b = module.lora_B["default"].weight.detach().double().requires_grad_(True)
        factors[name] = (a, b)
        experts = module.num_experts
        equation = "o r e, e r i -> e o i" if module._did_swap_in_out_features else "o r e, e r i -> e i o"
        delta = torch.einsum(equation, b.reshape(b.shape[0], -1, experts), a.reshape(experts, -1, a.shape[-1]))
        params[name] = reference[name].detach() + module.scaling["default"] * delta
    for name, module in model.named_modules():
        if name.endswith(("q_proj", "k_proj", "v_proj", "o_proj")) and hasattr(module, "lora_A"):
            key = name.replace("base_model.model.", "", 1) + ".weight"
            update = module.lora_B["default"].weight @ module.lora_A["default"].weight
            params[key] = reference[key].detach() + module.scaling["default"] * update.detach().double()
    expected = functional_call(oracle, params, args = (), kwargs = dict(input_ids = ids, labels = ids), strict = False)
    expected.loss.backward()
    assert abs(loss.item() - expected.loss.item()) < 1e-5
    for name, module in wrappers.items():
        for mine, theirs in ((module.lora_A["default"].weight.grad, factors[name][0].grad),
                               (module.lora_B["default"].weight.grad, factors[name][1].grad)):
            assert theirs.norm() > 0
            assert ((mine.double() - theirs).norm() / theirs.norm()).item() < 1e-4, name


def test_packed_expert_targets_use_the_logical_shape():
    bnb = pytest.importorskip("bitsandbytes", minversion = "0.48.0")
    from unsloth_zoo.cpu.loader import _moe_expert_target_parameters as targets

    model = _model("mixtral")
    for layer in model.model.layers:
        experts = layer.mlp.experts
        for leaf in ("gate_up_proj", "down_proj"):
            weight = getattr(experts, leaf)
            packed = bnb.nn.Params4bit(weight.detach(), requires_grad = False, quant_type = "nf4").to("cpu")
            assert packed.ndim == 2 and packed.quant_state is not None
            packed._original_shape = weight.shape  # Set by the MoE Bnb4bitQuantize conversion.
            setattr(experts, leaf, packed)

    assert targets(model, ALL) == ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    assert targets(model, ["down_proj"], layers = [1]) == ["model.layers.1.mlp.experts.down_proj"]
    assert targets(model, ["q_proj", "v_proj"]) is None
    for layer in model.model.layers:
        del layer.mlp.experts.down_proj._original_shape
    assert targets(model, ALL) == ["mlp.experts.gate_up_proj"]


def test_down_proj_only_targets_only_the_down_stack():
    model = _peft(_model("mixtral"), target_modules = ["q_proj", "down_proj"])
    assert sorted(_expert_wrappers(model)) == [f"model.layers.{i}.mlp.experts.down_proj" for i in (0, 1)]


def test_layers_to_transform_scopes_the_expert_stacks():
    model = _peft(_model("mixtral"), layers_to_transform = [1])
    assert sorted(_expert_wrappers(model)) == ["model.layers.1.mlp.experts.down_proj",
                                               "model.layers.1.mlp.experts.gate_up_proj"]


def test_finetune_last_n_layers_scopes_attention_and_expert_stacks():
    model = _peft(_model("mixtral"), target_modules = ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
                  finetune_last_n_layers = 1)
    assert sorted(_expert_wrappers(model)) == ["model.layers.1.mlp.experts.down_proj",
                                               "model.layers.1.mlp.experts.gate_up_proj"]
    assert {n.split(".lora_A")[0].replace("base_model.model.", "") for n, _ in model.named_parameters()
            if ".lora_A" in n and "experts" not in n} == {"model.layers.1.self_attn.q_proj",
                                                          "model.layers.1.self_attn.v_proj"}


@pytest.mark.parametrize("arch", ["mixtral", "qwen3_moe"])
@pytest.mark.parametrize("targets, layers, stacks", [
    ("all-linear", [1], ["model.layers.1.mlp.experts.down_proj", "model.layers.1.mlp.experts.gate_up_proj"]),
    (r".*\.(q_proj|v_proj|down_proj)", 0, ["model.layers.0.mlp.experts.down_proj"]),
    (r".*\.mlp\.experts\.down_proj", [1], ["model.layers.1.mlp.experts.down_proj"]),
    (r".*\.mlp\.experts\.(gate_proj|up_proj)", [0], ["model.layers.0.mlp.experts.gate_up_proj"]),
    (r".*\.self_attn\.(q_proj|v_proj)", [1], []),
])
def test_layer_filtered_string_targets_reach_the_expert_stacks(arch, targets, layers, stacks):
    model = _peft(_model(arch), target_modules = targets, layers_to_transform = layers, layers_pattern = "layers")
    assert sorted(_expert_wrappers(model)) == stacks
    assert all(model.get_parameter(n.replace(".lora_A.", ".lora_B.")).requires_grad
               for n, _ in model.named_parameters() if ".lora_A." in n)


def test_attention_only_and_mlp_off_leave_experts_alone():
    assert not _expert_wrappers(_peft(_model("mixtral"), target_modules = ["q_proj", "v_proj"]))
    assert not _expert_wrappers(_peft(_model("mixtral"), finetune_mlp_modules = False))


def test_explicit_target_parameters_are_kept():
    model = _peft(_model("mixtral"), target_parameters = ["model.layers.0.mlp.experts.down_proj"])
    assert sorted(_expert_wrappers(model)) == ["model.layers.0.mlp.experts.down_proj"]


@pytest.mark.parametrize("arch, layers, pattern, kept", [
    ("mixtral", [1], None, 1),
    ("qwen3_moe", 0, "layers", 0),
])
def test_layers_to_transform_scopes_explicit_target_parameters(arch, layers, pattern, kept):
    # PEFT applies the layer filter to target_modules only; the suffix would match every layer.
    model = _peft(_model(arch), target_modules = ["q_proj", "v_proj"], layers_to_transform = layers,
                  layers_pattern = pattern,
                  target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
    assert sorted(_expert_wrappers(model)) == [f"model.layers.{kept}.mlp.experts.down_proj",
                                               f"model.layers.{kept}.mlp.experts.gate_up_proj"]
    adapted = {n.split(".self_attn")[0].rsplit(".", 1)[-1] for n, _ in model.named_parameters()
               if "lora_A" in n and "self_attn" in n}
    assert adapted == {str(kept)}


@pytest.mark.parametrize("kwargs, kept", [
    (dict(target_modules = ["q_proj", "down_proj"], layers_to_transform = [1]), {"down_proj"}),
    (dict(layers_to_transform = 0), {"down_proj", "gate_up_proj"}),
    (dict(target_modules = ["q_proj", "gate_proj"], layers_to_transform = [1],
          target_parameters = ["mlp.experts.down_proj"]), {"down_proj"}),
])
def test_layers_to_transform_scopes_stacks_peft_converts_from_bare_names(kwargs, kept):
    # PEFT's MoE conversion maps bare Qwen3-MoE MLP names onto the stacks of every layer.
    from unsloth_zoo.cpu.loader import _peft_maps_expert_targets
    layer = 0 if kwargs["layers_to_transform"] == 0 else 1
    model = _model("qwen3_moe")
    if "gate_proj" in kwargs.get("target_modules", ()) and _peft_maps_expert_targets(model):
        kept = kept | {"gate_up_proj"}
    model = _peft(model, **kwargs)
    assert sorted(_expert_wrappers(model)) == sorted(f"model.layers.{layer}.mlp.experts.{p}" for p in kept)


@pytest.mark.parametrize("arch", ["mixtral", "qwen3_moe"])
def test_empty_layer_list_keeps_explicit_target_parameters_on_every_layer(arch):
    model = _peft(_model(arch), target_modules = ["q_proj", "down_proj"], layers_to_transform = [],
                  target_parameters = ["mlp.experts.down_proj"])
    assert sorted(_expert_wrappers(model)) == [f"model.layers.{i}.mlp.experts.down_proj" for i in (0, 1)]


def test_layers_to_transform_keeps_dense_mlp_of_a_mixed_moe_model():
    import transformers
    from peft import LoraConfig, get_peft_model
    config = _config("qwen3_moe")
    config.mlp_only_layers = [0]
    _model("qwen3_moe")  # skips where experts are per-expert Linears
    probe = get_peft_model(transformers.AutoModelForCausalLM.from_config(config),
                           LoraConfig(r = 4, target_modules = ["model.layers.0.mlp.down_proj"]))
    if _expert_wrappers(probe):
        pytest.skip(reason = "this PEFT maps a dense down_proj target onto the expert stacks too")
    model = transformers.AutoModelForCausalLM.from_config(config, dtype = torch.float32)
    model = _peft(model, target_modules = ["q_proj", "down_proj"], layers_to_transform = [0])
    assert not _expert_wrappers(model)
    assert {n.split(".lora_A")[0].replace("base_model.model.", "") for n, _ in model.named_parameters()
            if ".lora_A" in n} == {"model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj"}


def test_lora_dropout_says_experts_are_not_trained(capsys):
    model = _peft(_model("mixtral"), lora_dropout = 0.1)
    assert not _expert_wrappers(model)
    assert "will NOT be trained" in capsys.readouterr().out


def test_dora_keeps_experts_frozen_instead_of_raising(capsys):
    model = _peft(_model("mixtral"), use_dora = True)
    assert not _expert_wrappers(model)
    assert "will NOT be trained" in capsys.readouterr().out
    assert any(getattr(m, "use_dora", {}).get("default") for m in model.modules())


@pytest.mark.parametrize("loftq_config", [{}, {"loftq_bits": 4, "loftq_iter": 1}])
def test_loftq_config_without_loftq_init_still_trains_experts(loftq_config, capsys):
    # {} is the GPU default, and PEFT drops any loftq_config unless init_lora_weights = "loftq".
    model = _peft(_model("mixtral"), loftq_config = loftq_config)
    assert sorted(_expert_wrappers(model))
    assert "will NOT be trained" not in capsys.readouterr().out


def test_loftq_init_says_experts_are_not_trained(capsys, monkeypatch):
    pytest.importorskip("scipy")  # LoraConfig refuses init_lora_weights = "loftq" without it
    from peft.tuners.lora.layer import LoraLayer
    # Older PEFT runs the dense LoftQ init on CUDA; only the expert blocker is under test.
    monkeypatch.setattr(LoraLayer, "loftq_init", lambda self, *args, **kwargs: None)
    model = _peft(_model("mixtral"), init_lora_weights = "loftq", loftq_config = {"loftq_bits": 4, "loftq_iter": 1})
    assert not _expert_wrappers(model)
    assert "will NOT be trained" in capsys.readouterr().out


def test_exclude_modules_drops_that_expert_stack():
    model = _peft(_model("mixtral"), exclude_modules = ["model.layers.0.mlp.experts"])
    assert sorted(_expert_wrappers(model)) == ["model.layers.1.mlp.experts.down_proj",
                                               "model.layers.1.mlp.experts.gate_up_proj"]


@pytest.mark.parametrize("arch,saved", [("mixtral", ["model.layers.0.mlp.experts"]),
                                        ("qwen3_moe", ["model.layers.0.mlp.experts"]),
                                        ("mixtral", "model.layers.0.mlp.experts")])
def test_modules_to_save_expert_stack_trains_in_full_without_lora(arch, saved):
    # The automatic expert LoRA must not wrap a stack the caller asked to train in full (PEFT raises otherwise).
    model = _peft(_model(arch), modules_to_save = saved)
    assert sorted(_expert_wrappers(model)) == ["model.layers.1.mlp.experts.down_proj",
                                               "model.layers.1.mlp.experts.gate_up_proj"]
    full = [n for n, p in model.named_parameters() if p.requires_grad and "layers.0.mlp.experts" in n]
    assert full and all(".modules_to_save." in n for n in full)


@pytest.mark.parametrize("arch", ["mixtral", "qwen3_moe"])
@pytest.mark.parametrize("targets", [ALL, "all-linear"])
@pytest.mark.parametrize("blocker", [{"lora_dropout": 0.1}, {"use_dora": True}])
def test_every_expert_stack_saved_with_param_wrapper_blocker(arch, targets, blocker):
    model = _peft(_model(arch), target_modules = targets, modules_to_save = ["experts"], **blocker)
    assert not _expert_wrappers(model)
    full = {n.split(".modules_to_save.")[0] for n, p in model.named_parameters()
            if p.requires_grad and ".modules_to_save." in n}
    assert full == {f"base_model.model.model.layers.{i}.mlp.experts" for i in (0, 1)}


@pytest.mark.parametrize("init", ["pissa", "olora", "orthogonal"])
def test_svd_style_inits_keep_experts_frozen_instead_of_raising(init, capsys):
    model = _peft(_model("mixtral"), init_lora_weights = init)
    assert not _expert_wrappers(model)
    assert "will NOT be trained" in capsys.readouterr().out


def test_mlp_only_trains_the_expert_stacks():
    model = _peft(_model("mixtral"), finetune_attention_modules = False)
    assert len(_expert_wrappers(model)) == 4
    assert not any(n.endswith(("q_proj", "k_proj", "v_proj", "o_proj")) and hasattr(m, "lora_A")
                   for n, m in model.named_modules())


def test_layers_pattern_with_a_group_and_empty_layer_list():
    model = _peft(_model("mixtral"), layers_to_transform = [1], layers_pattern = "(layers)")
    assert sorted(_expert_wrappers(model)) == ["model.layers.1.mlp.experts.down_proj",
                                               "model.layers.1.mlp.experts.gate_up_proj"]
    assert len(_expert_wrappers(_peft(_model("mixtral"), layers_to_transform = []))) == 4


def test_layers_pattern_groups_become_non_capturing_for_peft():
    # PEFT 0.18 - 0.20 read the layer index as group(1), so a capturing group in layers_pattern crashed them.
    from unsloth_zoo.cpu.loader import _non_capturing_layers_pattern as rewrite
    assert rewrite("(layers)") == "(?:layers)"
    assert rewrite(["(layers|h)", "blocks"]) == ["(?:layers|h)", "blocks"]
    assert rewrite(r"a\(b\)[(]") == r"a\(b\)[(]"     # escaped and bracketed parens are literals
    assert rewrite("[]()]x") == "[]()]x" and rewrite("[^]()]x") == "[^]()]x"
    assert rewrite(r"(a)\1") == r"(a)\1"               # a backreference keeps its group
    assert rewrite("(?P<n>a)") == "(?P<n>a)" and rewrite(None) is None


def test_layer_replication_with_a_layer_filter_says_experts_are_not_trained(capsys):
    model = _peft(_model("mixtral"), layer_replication = [(0, 2), (1, 2)], layers_to_transform = [2])
    assert not _expert_wrappers(model)
    assert "will NOT be trained" in capsys.readouterr().out


def test_regex_targets_say_experts_are_not_trained(capsys):
    model = _peft(_model("mixtral"), target_modules = r".*\.(q_proj|v_proj|down_proj)")
    assert not _expert_wrappers(model)
    assert "will NOT be trained" in capsys.readouterr().out


def test_all_linear_with_one_explicit_stack_says_the_other_is_frozen(capsys):
    model = _peft(_model("gpt_oss"), target_modules = "all-linear", target_parameters = ["mlp.experts.down_proj"])
    assert sorted(_expert_wrappers(model)) == [f"model.layers.{i}.mlp.experts.down_proj" for i in (0, 1)]
    out = capsys.readouterr().out
    assert "does not reach the stacked MoE expert weights ['gate_up_proj']" in out


@pytest.mark.parametrize("arch, parent", [("gpt_oss", "mlp"), ("granitemoe", "block_sparse_moe")])
def test_all_linear_reaches_expert_stacks_outside_peft_conversion_map(arch, parent):
    # The GPU route resolves them through target_parameters, so the CPU route trains them as well.
    model = _peft(_model(arch), target_modules = "all-linear")
    assert sorted(_expert_wrappers(model)) == [
        f"model.layers.{i}.{parent}.experts.{leaf}" for i in (0, 1) for leaf in ("down_proj", "gate_up_proj")]
    excluded = _peft(_model(arch), target_modules = "all-linear", exclude_modules = ["gate_up_proj"])
    assert sorted(_expert_wrappers(excluded)) == [f"model.layers.{i}.{parent}.experts.down_proj" for i in (0, 1)]


def test_gemma4_moe_adapter_reloads(tmp_path):
    from peft import PeftModel
    from transformers import AutoConfig
    import transformers
    if not hasattr(transformers, "Gemma4ForConditionalGeneration"):
        pytest.skip(reason = "this transformers has no Gemma 4")
    try:
        config = AutoConfig.from_pretrained("trl-internal-testing/tiny-Gemma4ForConditionalGeneration")
    except Exception as error:
        pytest.skip(reason = f"tiny Gemma 4 config unavailable offline: {error}")
    text = config.text_config
    text.enable_moe_block, text.num_experts, text.top_k_experts, text.moe_intermediate_size = True, 4, 2, 16

    def build():
        torch.manual_seed(0)
        return transformers.Gemma4ForConditionalGeneration(config).float()
    model = _peft(build(), finetune_vision_layers = True)
    wrappers = _expert_wrappers(model)
    assert len(wrappers) == 2 * text.num_hidden_layers
    for module in wrappers.values():
        torch.nn.init.normal_(module.lora_B["default"].weight, std = 0.05)
    model.eval()
    ids = torch.randint(0, 100, (1, 8), generator = torch.Generator().manual_seed(3))
    with torch.no_grad():
        expected = model(input_ids = ids).logits
    model.save_pretrained(tmp_path)
    reloaded = PeftModel.from_pretrained(build(), tmp_path).eval()
    with torch.no_grad():
        torch.testing.assert_close(reloaded(input_ids = ids).logits, expected, rtol = 0, atol = 1e-5)


def test_dense_model_is_unchanged():
    model = _peft(_model("llama"))
    assert not _expert_wrappers(model)
    assert not model.peft_config["default"].target_parameters


def test_expert_adapter_save_reload_logits(tmp_path):
    from peft import PeftModel
    model = _peft(_model("mixtral"))
    for module in _expert_wrappers(model).values():
        torch.nn.init.normal_(module.lora_B["default"].weight, std = 0.05)
    model.eval()
    ids = torch.randint(0, 128, (2, 12), generator = torch.Generator().manual_seed(2))
    with torch.no_grad():
        expected = model(input_ids = ids).logits
    model.save_pretrained(tmp_path)
    reloaded = PeftModel.from_pretrained(_model("mixtral"), tmp_path).eval()
    assert len(_expert_wrappers(reloaded)) == 4
    with torch.no_grad():
        torch.testing.assert_close(reloaded(input_ids = ids).logits, expected, rtol = 0, atol = 1e-6)


def _lora_linears(model):
    return sorted(n.replace("base_model.model.", "", 1) for n, m in model.named_modules()
                  if hasattr(m, "base_layer") and len(getattr(m, "lora_A", {})) and ".experts" not in n)


# Qwen3-MoE / Qwen3-Next: PEFT's v5 MoE conversion maps the bare gate_proj / up_proj / down_proj names onto the
# fused expert stacks. When lora_dropout / DoRA keep the stacks frozen, those names must not bring them back
# as a ParamWrapper that raises; attention and shared-expert projections keep their LoRA.
@pytest.mark.parametrize("arch", ["qwen3_moe", "qwen3_next"])
@pytest.mark.parametrize("kwargs", [dict(lora_dropout = 0.05), dict(use_dora = True)],
                         ids = ["lora_dropout", "use_dora"])
def test_blocked_expert_stacks_stay_frozen_instead_of_raising(arch, kwargs, capsys):
    reference = _lora_linears(_peft(_model(arch)))
    model = _peft(_model(arch), **kwargs)
    assert not _expert_wrappers(model)
    assert "will NOT be trained" in capsys.readouterr().out
    assert _lora_linears(model) == reference
    if "lora_dropout" in kwargs:
        assert {m.lora_dropout["default"].p for m in model.modules() if hasattr(m, "lora_dropout")
                and "default" in m.lora_dropout} == {0.05}
    else:
        assert any(getattr(m, "use_dora", {}).get("default") for m in model.modules())
    if arch == "qwen3_next":
        assert sum(".shared_expert." in n for n in reference) == 2 * 3



@pytest.mark.parametrize("arch", ["qwen3_moe", "qwen3_next"])
@pytest.mark.parametrize("target", ["all-linear", r".*\.(q_proj|v_proj|down_proj)"], ids = ["all_linear", "regex"])
def test_string_targets_keep_blocked_expert_stacks_frozen(arch, target, capsys):
    model = _peft(_model(arch), target_modules = target, lora_dropout = 0.05)
    assert not _expert_wrappers(model)
    assert "will NOT be trained" in capsys.readouterr().out
    names = _lora_linears(model)
    assert any(n.endswith("q_proj") for n in names)
    assert all(".experts" not in n for n in names)
    assert any(".shared_expert." in n for n in names) == (arch == "qwen3_next")


def test_blocked_mlp_only_targets_raise_a_clear_error():
    with pytest.raises(ValueError, match = "names nothing else to train"):
        _peft(_model("qwen3_moe"), target_modules = ["gate_proj", "up_proj", "down_proj"], lora_dropout = 0.05)


def test_all_linear_with_blocked_stacks_reaches_replicated_layers():
    model = _peft(_model("mixtral"), target_modules = "all-linear", lora_dropout = 0.05,
                  layer_replication = [(0, 2), (1, 2)])
    assert not _expert_wrappers(model)
    assert {n.split(".")[2] for n in _lora_linears(model) if n.endswith("q_proj")} == {"0", "1", "2"}


_EXPERT_REGEX = r".*\.(self_attn\.(q_proj|v_proj)|experts\.(gate_up_proj|down_proj))$"


@pytest.mark.parametrize("arch, parent", [("mixtral", "mlp"), ("gpt_oss", "mlp"),
                                          ("granitemoe", "block_sparse_moe"), ("qwen3_moe", "mlp")])
@pytest.mark.parametrize("target, leaves", [
    (_EXPERT_REGEX, ("down_proj", "gate_up_proj")),
    (r".*\.experts\.down_proj$", ("down_proj",)),
], ids = ["attention_and_experts", "down_only"])
def test_regex_naming_expert_paths_trains_those_stacks(arch, parent, target, leaves):
    # The GPU route resolves these expert paths into target_parameters, so the CPU route trains the same stacks.
    model = _peft(_model(arch), target_modules = target)
    assert sorted(_expert_wrappers(model)) == [
        f"model.layers.{i}.{parent}.experts.{leaf}" for i in (0, 1) for leaf in leaves]
    attention = {n.split(".lora_A")[0].replace("base_model.model.", "") for n, _ in model.named_parameters()
                 if ".lora_A" in n and "experts" not in n}
    assert attention == ({f"model.layers.{i}.self_attn.{p}" for i in (0, 1) for p in ("q_proj", "v_proj")}
                         if target == _EXPERT_REGEX else set())


def _lora_shapes(model):
    return {name: (tuple(m.lora_A["default"].weight.shape), tuple(m.lora_B["default"].weight.shape))
            for name, m in _expert_wrappers(model).items()}


@pytest.mark.parametrize("packed_leaves", [("gate_up_proj", "down_proj"), ("gate_up_proj",)])
def test_packed_expert_stacks_take_the_float_stack_rank(packed_leaves):
    import transformers
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.packed_experts import quantize_experts_mxfp8

    config = transformers.Qwen3MoeConfig(vocab_size = 128, hidden_size = 32, num_attention_heads = 4,
                                         num_key_value_heads = 2, head_dim = 8, num_hidden_layers = 2,
                                         max_position_embeddings = 64, tie_word_embeddings = False,
                                         intermediate_size = 64, moe_intermediate_size = 32, num_experts = 4,
                                         num_experts_per_tok = 2)

    def model():
        torch.manual_seed(0)
        out = AutoModelForCausalLM.from_config(config, dtype = torch.float32)
        if not any(p.dim() == 3 for n, p in out.named_parameters() if "experts" in n):
            pytest.skip(reason = "transformers keeps per-expert Linears here, which PEFT reaches by module name")
        return out

    want = _lora_shapes(_peft(model()))
    assert sorted(want) == [f"model.layers.{i}.mlp.experts.{leaf}" for i in (0, 1) for leaf in ("down_proj", "gate_up_proj")]
    packed = model()
    for layer in packed.model.layers:
        for leaf in packed_leaves:
            stack = quantize_experts_mxfp8(getattr(layer.mlp.experts, leaf).detach(), torch.float32)
            assert stack.packed_format == "mxfp8"
            setattr(layer.mlp.experts, leaf, stack)
    packed = _peft(packed)
    assert _lora_shapes(packed) == want
    config = packed.peft_config["default"]
    assert not config.rank_pattern and not config.alpha_pattern


@pytest.mark.parametrize("line", ["LoRA cost of these experts", None])
def test_expert_lora_cost_line_comes_before_the_adapters(line, capsys, monkeypatch):
    model, seen = _model("llama"), []

    def note(self, config):
        seen.append((config.r, any("lora_" in n for n, _ in self.named_parameters())))
        return line

    monkeypatch.setattr(type(model), "unsloth_expert_lora_cost_note", note, raising = False)
    out = _peft(model)
    assert seen == [(4, False)] and any("lora_" in n for n, _ in out.named_parameters())
    printed = capsys.readouterr().out.splitlines()
    assert printed.count(str(line)) == (1 if line else 0)
