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

"""CPU 4-bit loads keep the modules below a skipped name in 16-bit, as GPU loads do: transformers 5 matches a skip name
only at the start or end of the path, so `router` missed Gemma 4's `layers.0.router.proj`."""

import importlib.util

import pytest
import torch

pytest.importorskip("bitsandbytes")
import transformers

from unsloth_zoo.cpu import FastCPUModel

_COMMON = dict(vocab_size = 128, hidden_size = 64, intermediate_size = 64, num_hidden_layers = 2, num_key_value_heads = 2,
               max_position_embeddings = 64)


class _Tokenizer:
    pad_token = eos_token = "</s>"
    pad_token_id = eos_token_id = 2
    padding_side = "right"

    def __init__(self):
        self.init_kwargs = {}

    def __len__(self):
        return 128


def _gemma4():
    if not hasattr(transformers, "Gemma4TextConfig"):
        pytest.skip("this transformers has no gemma4")
    return transformers.Gemma4TextConfig(
        **_COMMON, num_attention_heads = 4, head_dim = 16, global_head_dim = 32, num_global_key_value_heads = 1,
        attention_k_eq_v = True, layer_types = ["sliding_attention", "full_attention"], enable_moe_block = True,
        num_experts = 4, top_k_experts = 2, moe_intermediate_size = 32, hidden_size_per_layer_input = 0,
        num_kv_shared_layers = 0, sliding_window = 16,
    )


def _jetmoe():
    return transformers.JetMoeConfig(**_COMMON, num_local_experts = 4, num_experts_per_tok = 2,
                                     kv_channels = 16, activation_function = "silu")


@pytest.fixture
def plain_transformers(monkeypatch):
    """The matching of transformers itself, as in a process that never imports the GPU patches."""
    utils = pytest.importorskip("transformers.quantizers.quantizers_utils")
    if not hasattr(utils, "should_convert_module"):
        return  # transformers 4.x
    spec = importlib.util.spec_from_file_location("transformers.quantizers._plain_quantizers_utils", utils.__file__)
    plain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plain)
    import transformers.integrations.bitsandbytes as integration

    for holder in (utils, integration):
        monkeypatch.setattr(holder, "should_convert_module", plain.should_convert_module)


@pytest.mark.parametrize("config, router", [(_gemma4, ".router.proj"), (_jetmoe, ".router.layer")])
def test_router_stays_in_16_bit(tmp_path, monkeypatch, plain_transformers, config, router):
    from unsloth_zoo.cpu import loader

    monkeypatch.setattr(loader, "cpu_bnb_4bit_supported", lambda: True)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    torch.manual_seed(0)
    transformers.AutoModelForCausalLM.from_config(config()).to(torch.bfloat16).save_pretrained(tmp_path)
    model = FastCPUModel.from_pretrained(str(tmp_path), load_in_4bit = True, max_seq_length = 32)
    model = model[0] if isinstance(model, tuple) else model
    linears = {name: type(module).__name__ for name, module in model.named_modules()
               if isinstance(module, torch.nn.Linear) and "lm_head" not in name}
    routers = {name: kind for name, kind in linears.items() if name.endswith(router)}
    assert routers and set(routers.values()) == {"Linear"}, routers
    assert "Linear4bit" in {kind for name, kind in linears.items() if name not in routers}


@pytest.mark.parametrize("name, kept", [
    ("model.language_model.layers.0.router.proj", True),
    ("model.vision_tower.encoder.layers.0.self_attn.q_proj.linear", True),
    ("model.layers.3.mamba.in_proj", True),
    ("model.layers.0.mlp.gate", True),
    ("model.layers.0.mlp.gate_proj", False),
    ("model.layers.0.self_attn.q_proj", False),
])
def test_names_match_whole_parts_of_the_path(plain_transformers, name, kept):
    from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES
    from unsloth_zoo.quantization_skip_names import patch_should_convert_module

    utils = pytest.importorskip("transformers.quantizers.quantizers_utils")
    if not hasattr(utils, "should_convert_module"):
        pytest.skip("transformers 4.x matches these names itself")
    patch_should_convert_module()
    patched = utils.should_convert_module
    patch_should_convert_module()
    assert utils.should_convert_module is patched
    assert patched(name, SKIP_QUANTIZATION_MODULES) is not kept
