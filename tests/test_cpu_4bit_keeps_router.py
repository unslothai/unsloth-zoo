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
    import transformers.integrations.bitsandbytes as integration
    import transformers.quantizers.quantizer_bnb_4bit as quantizer

    def fresh(module):
        name = module.__name__.replace("quantizers.", "quantizers._plain_")
        spec = importlib.util.spec_from_file_location(name, module.__file__)
        plain = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plain)
        return plain

    plain = fresh(utils)
    for holder in (utils, integration):
        monkeypatch.setattr(holder, "should_convert_module", plain.should_convert_module)
    # The GPU patches also put the expert stacks in 4-bit, which no CPU load does.
    plain = fresh(quantizer).Bnb4BitHfQuantizer
    for name in [name for name in vars(quantizer.Bnb4BitHfQuantizer) if not name.startswith("__")]:
        if name in vars(plain):
            monkeypatch.setattr(quantizer.Bnb4BitHfQuantizer, name, vars(plain)[name])
        elif callable(vars(quantizer.Bnb4BitHfQuantizer)[name]):
            monkeypatch.delattr(quantizer.Bnb4BitHfQuantizer, name)


def _routers(model):
    return {name: type(module).__name__ for name, module in model.named_modules() if name.endswith(".router.proj")}


@pytest.mark.parametrize("variant", [{}, {"variant": "nf4"}])
@pytest.mark.parametrize("sharded", [False, True])
def test_checkpoint_saved_with_a_4_bit_router_still_loads(tmp_path, monkeypatch, plain_transformers, sharded, variant):
    from unsloth_zoo.cpu import loader

    monkeypatch.setattr(loader, "cpu_bnb_4bit_supported", lambda: True)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())
    torch.manual_seed(0)
    source, saved, again = (str(tmp_path / name) for name in ("source", "saved", "again"))
    transformers.AutoModelForCausalLM.from_config(_gemma4()).to(torch.bfloat16).save_pretrained(source)

    def load(path, **kwargs):
        model = FastCPUModel.from_pretrained(path, load_in_4bit = True, max_seq_length = 32, **kwargs)
        return model[0] if isinstance(model, tuple) else model

    ids = torch.arange(12)[None]
    with monkeypatch.context() as before:
        before.setattr(loader, "patch_should_convert_module", lambda: None)
        old = load(source)
    if set(_routers(old).values()) != {"Linear4bit"}:
        pytest.skip("transformers 4.x never quantized the router")
    old.save_pretrained(saved, **({"max_shard_size": "20KB"} if sharded else {}), **variant)
    model = load(saved, **variant)
    assert set(_routers(model).values()) == {"Linear4bit"}
    with torch.no_grad():
        assert torch.equal(model(input_ids = ids).logits, old(input_ids = ids).logits)

    fresh = load(source)
    assert set(_routers(fresh).values()) == {"Linear"}
    fresh.save_pretrained(again)
    assert set(_routers(load(again)).values()) == {"Linear"}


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


def test_patch_keeps_the_wrapper_of_unsloth(plain_transformers, monkeypatch):
    from unsloth_zoo.quantization_skip_names import patch_should_convert_module

    utils = pytest.importorskip("transformers.quantizers.quantizers_utils")
    if not hasattr(utils, "should_convert_module"):
        pytest.skip("transformers 4.x has no should_convert_module")
    plain = utils.should_convert_module

    def patched_should_convert_module(name, patterns = None):
        return name != "model.aliased" and plain(name, patterns)

    patched_should_convert_module._original_should_convert_module = plain
    monkeypatch.setattr(utils, "should_convert_module", patched_should_convert_module)
    patch_should_convert_module()
    assert not utils.should_convert_module("model.aliased", ["router"])
    assert not utils.should_convert_module("model.layers.0.router.proj", ["router"])
    assert utils.should_convert_module("model.layers.0.q_proj", ["router"])
