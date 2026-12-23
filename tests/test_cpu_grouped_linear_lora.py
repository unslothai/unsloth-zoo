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

"""CPU loader: LoRA on DeepSeek V4's block-diagonal o_a_proj. PEFT's own forward gave every group the rows of all groups,
so the first training step stopped with "The size of tensor a must match the size of tensor b"."""
import pytest
import torch
from torch import nn

IDS = torch.arange(5, 29).view(2, 12)


@pytest.fixture(autouse = True)
def plain_peft(monkeypatch):
    """Each test starts from PEFT as shipped: the patch under test is process wide."""
    from peft.tuners.lora.model import LoraModel
    create = LoraModel.__dict__["_create_new_module"].__func__
    while hasattr(create, "__wrapped__"):
        create = create.__wrapped__
    monkeypatch.setattr(LoraModel, "_create_new_module", staticmethod(create))


class GroupedLinear(nn.Linear):
    def __init__(self, in_per_group, out_features, n_groups):
        super().__init__(in_per_group, out_features, bias = False)
        self.n_groups = n_groups

    def forward(self, x):
        return torch.einsum("...gi,goi->...go", x, self.weight.view(self.n_groups, -1, self.in_features))


class GroupedOutput(nn.Module):
    """Attention output projection in two steps, as DeepSeek V4 has it."""

    def __init__(self, hidden):
        super().__init__()
        self.o_a_proj = GroupedLinear(hidden // 2, 16, 2)
        self.o_b_proj = nn.Linear(16, hidden, bias = False)

    def forward(self, x):
        return self.o_b_proj(self.o_a_proj(x.unflatten(-1, (2, -1))).flatten(-2))


def _llama():
    # Runs on every supported transformers.
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 32, num_hidden_layers = 2,
                                         num_attention_heads = 4, max_position_embeddings = 64))
    for layer in model.model.layers:
        layer.self_attn.o_proj = GroupedOutput(32)
    return model


def _deepseek_v4():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "DeepseekV4ForCausalLM"):
        pytest.skip(reason = "this transformers has no DeepSeek V4")
    config = transformers.DeepseekV4Config(
        vocab_size = 256, hidden_size = 32, num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 1,
        head_dim = 16, moe_intermediate_size = 32, n_routed_experts = 4, n_shared_experts = 1, num_experts_per_tok = 2,
        q_lora_rank = 16, o_lora_rank = 16, o_groups = 2, index_head_dim = 8, index_n_heads = 2, index_topk = 4,
        num_nextn_predict_layers = 0, max_position_embeddings = 256, qk_rope_head_dim = 8,
        layer_types = ["compressed_sparse_attention"] * 2, mlp_layer_types = ["moe"] * 2,
        bos_token_id = 0, eos_token_id = 1, tie_word_embeddings = False)
    torch.manual_seed(0)
    return transformers.DeepseekV4ForCausalLM._from_config(config, dtype = torch.float32)


MODELS = {"own": _llama, "deepseek_v4": _deepseek_v4}


def _lora(model, targets, **kwargs):
    from unsloth_zoo.cpu.loader import FastCPUModel
    return FastCPUModel.get_peft_model(model, r = 4, target_modules = targets, use_gradient_checkpointing = False, **kwargs)


def _logits(model):
    with torch.no_grad():
        return model(input_ids = IDS, use_cache = False).logits


def _fill_lora_b(model):
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_B." in name:
                p.copy_(torch.randn(p.shape, generator = generator) * 0.05)


@pytest.mark.parametrize("name, targets", [
    ("own", "all-linear"), ("own", ["q_proj", "o_a_proj"]),
    ("deepseek_v4", None), ("deepseek_v4", "all-linear"), ("deepseek_v4", ["o_a_proj"]),
], ids = str)
def test_a_training_step_reaches_every_group(name, targets):
    model = _lora(MODELS[name](), targets)
    model(input_ids = IDS, labels = IDS).loss.backward()
    grads = [p.grad for n, p in model.named_parameters() if ".o_a_proj." in n and ".lora_B." in n]
    assert len(grads) == 2
    assert all(group.abs().sum() > 0 for grad in grads for group in grad.chunk(2))


@pytest.mark.parametrize("name", MODELS)
def test_the_adapter_trains_what_the_merge_writes(name):
    model = _lora(MODELS[name](), ["o_a_proj", "o_b_proj"])
    base = _logits(model.eval())
    _fill_lora_b(model)
    adapted = _logits(model)
    assert (adapted - base).abs().max() > 1e-3
    with model.disable_adapter():
        torch.testing.assert_close(_logits(model), base)
    torch.testing.assert_close(_logits(model.merge_and_unload()), adapted, rtol = 1e-4, atol = 1e-4)


def _save_tokenizer(path):
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast
    vocab = tokenizers.models.WordLevel({f"t{i}": i for i in range(256)}, unk_token = "t0")
    PreTrainedTokenizerFast(tokenizer_object = tokenizers.Tokenizer(vocab), unk_token = "t0", pad_token = "t2",
                            eos_token = "t1").save_pretrained(path)


def test_a_saved_adapter_reloads(tmp_path, monkeypatch):
    from peft.tuners.lora.model import LoraModel
    from unsloth_zoo.cpu.loader import FastCPUModel
    shipped = LoraModel.__dict__["_create_new_module"]
    base = _deepseek_v4()
    base.save_pretrained(tmp_path / "base")
    base.config._name_or_path = str(tmp_path / "base")
    base.name_or_path = str(tmp_path / "base")
    model = _lora(base, ["o_a_proj"]).eval()
    _fill_lora_b(model)
    model.save_pretrained(tmp_path / "adapter")
    for path in ("base", "adapter"):
        _save_tokenizer(tmp_path / path)
    # A new session: from_pretrained has to bring its own patch.
    monkeypatch.setattr(LoraModel, "_create_new_module", shipped)
    reloaded, _ = FastCPUModel.from_pretrained(str(tmp_path / "adapter"), dtype = torch.float32, load_in_4bit = False,
                                               max_seq_length = 64)
    torch.testing.assert_close(_logits(reloaded.eval()), _logits(model), rtol = 1e-4, atol = 1e-4)


def test_dora_is_refused_with_the_reason():
    with pytest.raises(NotImplementedError, match = "use_dora"):
        _lora(_llama(), ["o_a_proj"], use_dora = True)
    _lora(_llama(), ["q_proj"], use_dora = True)  # DoRA elsewhere in the same model still works


def test_a_dora_adapter_added_later_is_not_trained_as_plain_lora():
    from peft import LoraConfig
    model = _lora(_llama(), ["o_a_proj"])
    model.add_adapter("dora", LoraConfig(r = 4, target_modules = ["o_a_proj"], use_dora = True))
    model.set_adapter("dora")
    with pytest.raises(NotImplementedError, match = "use_dora"):
        _logits(model)


def test_a_registered_custom_module_wins():
    """unsloth's GPU get_peft_model registers its own grouped LoRA this way."""
    from peft import LoraConfig, get_peft_model
    from peft.tuners.lora.layer import Linear as LoraLinear
    from unsloth_zoo.grouped_linear_lora import install_grouped_linear_lora

    class Registered(LoraLinear):
        pass

    install_grouped_linear_lora([GroupedLinear])
    config = LoraConfig(r = 4, target_modules = ["o_a_proj"])
    config._register_custom_module({GroupedLinear: Registered})
    model = get_peft_model(_llama(), config)
    assert all(type(layer.self_attn.o_proj.o_a_proj) is Registered for layer in model.get_base_model().model.layers)
