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
import torch


class _StubTokenizer:
    pad_token, pad_token_id, eos_token, padding_side = "<pad>", 0, "</s>", "right"

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def save_pretrained(self, *a, **k):
        pass


def _tiny_llama(vocab = 64):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = vocab, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                         num_attention_heads = 4, num_key_value_heads = 4, max_position_embeddings = 32,
                         tie_word_embeddings = False)
    return LlamaForCausalLM(config)


def test_reloaded_lora_keeps_a_base_table_smaller_than_its_tokenizer(monkeypatch, tmp_path):
    """No tokens were added, so don't grow the table to the tokenizer's size: that appends random lm_head rows."""
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model
    from unsloth_zoo.cpu.loader import FastCPUModel
    base_dir, adapter_dir = tmp_path / "base", tmp_path / "lora"
    _tiny_llama().save_pretrained(base_dir)
    trained = get_peft_model(transformers.AutoModelForCausalLM.from_pretrained(base_dir),
                             LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"], task_type = "CAUSAL_LM"))
    with torch.no_grad():
        for name, p in trained.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.05)
    trained.save_pretrained(adapter_dir)
    ids = torch.tensor([[1, 5, 9, 13, 17, 21]])
    with torch.no_grad():
        expected = trained(input_ids = ids, labels = ids).loss.item()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(100))
    model, _ = FastCPUModel.from_pretrained(str(adapter_dir), load_in_4bit = False, dtype = torch.float32)
    assert isinstance(model, PeftModel)
    assert model.get_input_embeddings().num_embeddings == 64
    model.eval()
    with torch.no_grad():
        assert abs(model(input_ids = ids, labels = ids).loss.item() - expected) < 1e-5


def test_adapter_vocab_rows_reads_the_saved_tables(tmp_path):
    from safetensors.torch import save_file
    from unsloth_zoo.cpu.loader import _adapter_vocab_rows
    plain, grown, lora_embed = tmp_path / "plain", tmp_path / "grown", tmp_path / "embed"
    for d in (plain, grown, lora_embed):
        d.mkdir()
    save_file({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(4, 32)},
              str(plain / "adapter_model.safetensors"))
    save_file({"base_model.model.model.embed_tokens.weight": torch.zeros(70, 32),
               "base_model.model.lm_head.weight": torch.zeros(70, 32)}, str(grown / "adapter_model.safetensors"))
    save_file({"base_model.model.model.embed_tokens.lora_embedding_A": torch.zeros(4, 72)},
              str(lora_embed / "adapter_model.safetensors"))
    assert _adapter_vocab_rows(str(plain)) == 0
    assert _adapter_vocab_rows(str(grown)) == 70
    assert _adapter_vocab_rows(str(lora_embed)) == 72
    positions = tmp_path / "positions"
    positions.mkdir()
    save_file({"base_model.model.transformer.wpe.lora_embedding_A": torch.zeros(4, 128),
               "base_model.model.transformer.wte.lora_embedding_A": torch.zeros(4, 64)},
              str(positions / "adapter_model.safetensors"))
    assert _adapter_vocab_rows(str(positions)) == 64  # a position table's LoRA is not the vocabulary
    assert _adapter_vocab_rows(str(tmp_path / "missing")) is None
    # The model's own table names (Mamba's backbone.embeddings) count too.
    mamba = tmp_path / "mamba"
    mamba.mkdir()
    save_file({"base_model.model.backbone.embeddings.weight": torch.zeros(80, 32)},
              str(mamba / "adapter_model.safetensors"))
    assert _adapter_vocab_rows(str(mamba)) == 0
    assert _adapter_vocab_rows(str(mamba), table_suffixes = ("embeddings.weight",)) == 80


def test_cpu_models_carry_trl_warnings_issued(monkeypatch, tmp_path):
    import transformers
    from unsloth_zoo.cpu.loader import FastCPUModel
    _tiny_llama().save_pretrained(tmp_path / "base")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(64))
    model, _ = FastCPUModel.from_pretrained(str(tmp_path / "base"), load_in_4bit = False, dtype = torch.float32)
    assert isinstance(model.warnings_issued, dict)
    model = FastCPUModel.get_peft_model(model, r = 4, target_modules = ["q_proj"])
    model.warnings_issued["estimate_tokens"] = True
    assert isinstance(model.warnings_issued, dict)


_GEMMA4_PROBE = r"""
import json
from types import SimpleNamespace
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.gemma4.modeling_gemma4 import Gemma4ClippableLinear
from unsloth_zoo.cpu.loader import FastCPUModel
torch.manual_seed(0)
model = LlamaForCausalLM(LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64,
                                     num_hidden_layers = 1, num_attention_heads = 4, num_key_value_heads = 4))
attn = model.model.layers[0].self_attn
attn.q_proj = Gemma4ClippableLinear(SimpleNamespace(use_clipped_linears = True), 32, 32)
# PEFT < 0.22 saves rank_pattern with sorted keys and takes the first key that matches, so a catch-all ".*"
# beside "q_proj" reloads q_proj at the catch-all rank in plain PEFT whatever Zoo writes. Keep it only where
# PEFT preserves the order.
import peft.config as peft_config
rank_pattern = {"q_proj": 8}
if "rank_pattern" in getattr(peft_config, "CONFIG_KEYS_WITH_PRESERVED_ORDER", ()):
    rank_pattern[".*"] = 4
try:
    peft_model = FastCPUModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"],
                                             rank_pattern = rank_pattern, layers_to_transform = [0],
                                             exclude_modules = ["o_proj"])
    ids = torch.tensor([[1, 2, 3, 4]])
    peft_model(input_ids = ids, labels = ids).loss.backward()
    out = {"ok": True, "lora": [n for n, _ in peft_model.named_parameters() if "lora_A" in n]}
    # Plain PEFT (the redirect undone) reloads the saved adapter onto the inner .linear.
    import tempfile
    from peft import PeftModel
    from peft.tuners.lora.model import LoraModel
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.05)
        expected = peft_model(input_ids = ids).logits
    save_dir = tempfile.mkdtemp()
    peft_model.save_pretrained(save_dir)
    LoraModel._create_and_replace = LoraModel._create_and_replace._unsloth_original_create_and_replace
    base = peft_model.unload()
    reloaded = PeftModel.from_pretrained(base, save_dir)
    with torch.no_grad():
        out["plain_peft_max_diff"] = (reloaded(input_ids = ids).logits - expected).abs().max().item()
    out["plain_peft_lora"] = [n for n, _ in reloaded.named_parameters() if "lora_A" in n]
    out["q_rank"] = [p.shape[0] for n, p in reloaded.named_parameters() if "q_proj.linear.lora_A" in n]
except Exception as error:
    out = {"ok": False, "error": f"{type(error).__name__}: {error}"[:400]}
print("PROBE " + json.dumps(out))
"""


def test_gemma4_clippable_linear_takes_lora_on_its_inner_linear():
    """Fresh interpreter: conftest's unsloth import installs the GPU redirect, which would hide the CPU gap."""
    import json
    import os
    import subprocess
    import sys
    pytest.importorskip("transformers.models.gemma4.modeling_gemma4")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.pathsep.join([root] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    proc = subprocess.run([sys.executable, "-c", _GEMMA4_PROBE], env = env, capture_output = True, text = True,
                          timeout = 600)
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE ")]
    assert line, proc.stderr[-3000:]
    out = json.loads(line[-1][6:])
    assert out["ok"], out
    assert any("q_proj.linear.lora_A" in n for n in out["lora"]), out
    assert any("v_proj.lora_A" in n for n in out["lora"]), out
    assert sorted(out["plain_peft_lora"]) == sorted(out["lora"]), out
    assert out["plain_peft_max_diff"] < 1e-5, out
    assert out["q_rank"] == [8], out  # rank_pattern follows the redirect into the saved config


def _tiny_inkling2_loop(path):
    configuration = pytest.importorskip("transformers.models.inkling2_loop.configuration_inkling2_loop")
    from transformers import AutoModelForImageTextToText
    # The loop covers layers 6-18; with two layers it stays off.
    text = dict(hidden_size = 64, num_hidden_layers = 2, layer_types = ["hybrid_sliding", "hybrid"],
                num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, swa_head_dim = 16,
                swa_num_attention_heads = 4, swa_num_key_value_heads = 2, moe_intermediate_size = 32,
                n_routed_experts = 4, n_shared_experts = 0, num_experts_per_tok = 2, vocab_size = 256,
                unpadded_vocab_size = 256, d_rel = 16, eos_token_id = 2)
    vision = dict(hidden_size = 32, intermediate_size = 64, num_attention_heads = 2, num_hidden_layers = 1,
                  text_hidden_size = 64)
    config = configuration.Inkling2LoopConfig(text_config = text, vision_config = vision, eos_token_id = 2)
    torch.manual_seed(0)
    AutoModelForImageTextToText.from_config(config).save_pretrained(path)
    return config


def test_composite_config_without_a_causal_lm_class_loads_its_text_model(monkeypatch, tmp_path):
    import transformers
    from unsloth_zoo.cpu.loader import FastCPUModel
    try:
        _tiny_inkling2_loop(tmp_path / "ink")
    except Exception as error:
        pytest.skip(f"tiny Inkling 2 not buildable here (a transformers without these config fields): {error}")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(256))
    model, _ = FastCPUModel.from_pretrained(str(tmp_path / "ink"), load_in_4bit = False, dtype = torch.float32)
    assert type(model).__name__ == "Inkling2LoopForCausalLM"
    # Missed keys only warn (random weights): the logits must match the full model.
    full = transformers.AutoModelForImageTextToText.from_pretrained(tmp_path / "ink", dtype = torch.float32)
    ids = torch.tensor([[1, 5, 9, 13]])
    with torch.no_grad():
        assert torch.equal(model(input_ids = ids).logits, full(input_ids = ids).logits)


def test_reloaded_trainable_token_deltas_keep_the_added_rows(monkeypatch, tmp_path):
    """Added tokens trained as trainable_token_indices deltas, saved without the full table: the reload grows the
    table to the highest trained index, as the tokenizer-size resize did before."""
    import transformers
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.cpu.loader import FastCPUModel, _adapter_vocab_rows
    base_dir, adapter_dir = tmp_path / "base", tmp_path / "lora"
    _tiny_llama().save_pretrained(base_dir)
    model = transformers.AutoModelForCausalLM.from_pretrained(base_dir)
    model.resize_token_embeddings(70)
    trained = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj"], task_type = "CAUSAL_LM",
                                               trainable_token_indices = {"embed_tokens": [66, 69]}))
    with torch.no_grad():
        for name, p in trained.named_parameters():
            if "lora_B" in name or "trainable_tokens_delta" in name:
                p.normal_(0, 0.05)
    trained.save_pretrained(adapter_dir, save_embedding_layers = False)  # a base config PEFT could not compare
    assert _adapter_vocab_rows(str(adapter_dir)) == 70
    ids = torch.tensor([[1, 5, 66, 13, 69, 21]])
    trained.eval()
    with torch.no_grad():
        expected = trained(input_ids = ids).logits[..., :64]
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(70))
    model, _ = FastCPUModel.from_pretrained(str(adapter_dir), load_in_4bit = False, dtype = torch.float32)
    assert model.get_output_embeddings().out_features == 70
    model.eval()
    with torch.no_grad():
        # The added lm_head rows were never saved (random on both sides); the base rows must match exactly.
        assert torch.allclose(model(input_ids = ids).logits[..., :64], expected, atol = 1e-5)


def _tiny_aya_vision(path, layout, tied):
    from safetensors.torch import load_file, save_file
    from transformers import AyaVisionConfig, AyaVisionForConditionalGeneration
    text = dict(model_type = "cohere2", vocab_size = 128, hidden_size = 64, intermediate_size = 128,
                num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16,
                logit_scale = 1.0, tie_word_embeddings = tied, layer_types = ["sliding_attention", "full_attention"], sliding_window = 8)
    vision = dict(model_type = "siglip_vision_model", hidden_size = 32, intermediate_size = 64,
                  num_hidden_layers = 1, num_attention_heads = 2, image_size = 32, patch_size = 8)
    torch.manual_seed(0)
    model = AyaVisionForConditionalGeneration(AyaVisionConfig(text_config = text, vision_config = vision,
                                                               tie_word_embeddings = tied))
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.2)
    assert (model.get_output_embeddings().weight is model.get_input_embeddings().weight) == tied
    model.save_pretrained(path)
    state = load_file(path / "model.safetensors")
    legacy = {"language_model.model.": "language_model.", "language_model.lm_head.": "lm_head.",
              "vision_tower.": "vision_tower.", "multi_modal_projector.": "multi_modal_projector."}
    renamed = {}
    for key, value in state.items():
        key = key.removeprefix("model.")
        if key.startswith(("lm_head.", "language_model.lm_head.")):
            key = "language_model.lm_head." + key.split("lm_head.", 1)[1]
        elif key.startswith("language_model.") and not key.startswith("language_model.model."):
            key = "language_model.model." + key.removeprefix("language_model.")
        if layout == "v5":
            for old, new in legacy.items():
                if key.startswith(old):
                    key = ("lm_head." if new == "lm_head." else "model." + new) + key[len(old):]
                    break
        renamed[key] = value.contiguous()
    save_file(renamed, path / "model.safetensors", metadata = {"format": "pt"})
    return model


@pytest.mark.parametrize("name", ["SmolVLM", "Idefics3", "Idefics2"])
def test_text_model_checkpoint_loads_its_text_weights(monkeypatch, tmp_path, name):
    import transformers
    from unsloth_zoo.cpu.loader import FastCPUModel
    text = dict(
        model_type = "mistral" if name == "Idefics2" else "llama", vocab_size = 128, hidden_size = 32,
        intermediate_size = 48, num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, pad_token_id = 0,
    )
    vision = dict(
        hidden_size = 32, intermediate_size = 48, num_hidden_layers = 1, num_attention_heads = 2, image_size = 28,
        patch_size = 14,
    )
    config = getattr(transformers, name + "Config")(
        text_config = text, vision_config = vision, image_token_id = 100, tie_word_embeddings = False
    )
    torch.manual_seed(0)
    full = getattr(transformers, name + "ForConditionalGeneration")(config).float().eval()
    full.save_pretrained(tmp_path / "full")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(128))
    model, _ = FastCPUModel.from_pretrained(str(tmp_path / "full"), load_in_4bit = False, dtype = torch.float32)
    assert type(model).__name__ == ("MistralForCausalLM" if name == "Idefics2" else "LlamaForCausalLM")
    ids = torch.tensor([[1, 5, 9, 13, 17, 21]])
    with torch.no_grad():
        torch.testing.assert_close(model.eval()(input_ids = ids).logits, full(input_ids = ids).logits, rtol = 0, atol = 1e-4)
    model.save_pretrained(tmp_path / "text")
    reloaded = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "text", dtype = torch.float32)
    for key, value in reloaded.state_dict().items():
        assert torch.equal(value, model.state_dict()[key]), key


@pytest.mark.parametrize("tied", [True, False], ids = ["tied", "untied"])
@pytest.mark.parametrize("layout", ["legacy", "v5"])
def test_llava_style_checkpoint_loads_its_text_weights(monkeypatch, tmp_path, layout, tied):
    import transformers
    from unsloth_zoo.cpu.loader import FastCPUModel
    pytest.importorskip("transformers.models.aya_vision")
    full = _tiny_aya_vision(tmp_path / "aya", layout, tied)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(128))
    model, _ = FastCPUModel.from_pretrained(str(tmp_path / "aya"), load_in_4bit = False, dtype = torch.float32)
    assert type(model).__name__ == "Cohere2ForCausalLM"
    text = full.get_decoder() if hasattr(full, "get_decoder") else full.model.language_model
    expected = {"model." + k: v for k, v in text.state_dict().items()}
    got = model.state_dict()
    assert set(expected) <= set(got)
    for name, value in expected.items():
        assert torch.equal(got[name], value), name
    assert torch.equal(model.get_output_embeddings().weight, full.get_output_embeddings().weight)
    assert (model.get_output_embeddings().weight is model.get_input_embeddings().weight) == tied
    ids = torch.tensor([[1, 5, 9, 13, 17, 21]])
    with torch.no_grad():
        ours = model(input_ids = ids).logits
        reference = full.eval()(input_ids = ids).logits
    torch.testing.assert_close(ours, reference, rtol = 0, atol = 1e-4, msg = lambda m: f"text logits: {m}")
    model.save_pretrained(tmp_path / "text")
    reloaded = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "text", dtype = torch.float32)
    for name, value in reloaded.state_dict().items():
        assert torch.equal(value, got[name]), name


def _small_llama(path, tied = False):
    from safetensors.torch import load_file
    from transformers import LlamaConfig, LlamaForCausalLM
    config = LlamaConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 48, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, tie_word_embeddings = tied,
    )
    LlamaForCausalLM(config).save_pretrained(path)
    return load_file(path / "model.safetensors")


@pytest.mark.parametrize("case", ["renamed", "one_tensor"])
def test_missing_base_weights_stop_the_load(monkeypatch, tmp_path, case):
    import transformers
    from unsloth_zoo.cpu.loader import FastCPUModel
    from safetensors.torch import save_file
    state = _small_llama(tmp_path)
    if case == "renamed":
        state = {key.replace("model.", "model.other_name.", 1): value for key, value in state.items()}
    else:
        del state["model.layers.1.mlp.up_proj.weight"]
    save_file(state, tmp_path / "model.safetensors", metadata = {"format": "pt"})
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(64))
    with pytest.raises(ValueError, match = "was not loaded"):
        FastCPUModel.from_pretrained(str(tmp_path), load_in_4bit = False, dtype = torch.float32)


@pytest.mark.parametrize("case", ["tied", "no_head", "reward_head"])
def test_a_tied_or_new_head_still_loads(monkeypatch, tmp_path, case):
    import transformers
    from unsloth_zoo.cpu.loader import FastCPUModel
    from safetensors.torch import save_file
    state = _small_llama(tmp_path, tied = case == "tied")
    state.pop("lm_head.weight", None)
    save_file(state, tmp_path / "model.safetensors", metadata = {"format": "pt"})
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(64))
    kwargs = dict(num_labels = 1) if case == "reward_head" else {}
    model, _ = FastCPUModel.from_pretrained(str(tmp_path), load_in_4bit = False, dtype = torch.float32, **kwargs)
    assert torch.equal(model.model.layers[1].mlp.up_proj.weight, state["model.layers.1.mlp.up_proj.weight"])


def test_a_classifier_on_a_masked_lm_checkpoint_gets_a_new_pooler(monkeypatch, tmp_path):
    import transformers
    from unsloth_zoo.cpu.loader import FastCPUModel
    config = transformers.BertConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 48, num_hidden_layers = 1, num_attention_heads = 4,
    )
    saved = transformers.BertForMaskedLM(config)
    saved.save_pretrained(tmp_path)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(64))
    model, _ = FastCPUModel.from_pretrained(str(tmp_path), load_in_4bit = False, dtype = torch.float32, num_labels = 2)
    assert model.bert.pooler is not None
    assert torch.equal(model.bert.embeddings.word_embeddings.weight, saved.bert.embeddings.word_embeddings.weight)


def test_remote_code_with_its_own_from_pretrained_still_loads(monkeypatch, tmp_path):
    import json
    import transformers
    from unsloth_zoo.cpu.loader import FastCPUModel
    monkeypatch.setattr("transformers.dynamic_module_utils.HF_MODULES_CACHE", str(tmp_path / "modules"))
    path = tmp_path / "wrapped_llama"
    _small_llama(path)
    (path / "modeling_wrapped.py").write_text(
        "from transformers import LlamaConfig, LlamaForCausalLM\n"
        "class WrappedConfig(LlamaConfig):\n"
        "    model_type = 'wrapped_llama'\n"
        "class WrappedForCausalLM(LlamaForCausalLM):\n"
        "    config_class = WrappedConfig\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, name, *args, **kwargs):\n"
        "        model = super().from_pretrained(name, *args, **kwargs)\n"
        "        model.wrapped = True\n"
        "        return model\n"
    )
    config = json.loads((path / "config.json").read_text())
    config.update(
        model_type = "wrapped_llama", architectures = ["WrappedForCausalLM"],
        auto_map = {"AutoConfig": "modeling_wrapped.WrappedConfig",
                    "AutoModelForCausalLM": "modeling_wrapped.WrappedForCausalLM"},
    )
    (path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(64))
    model, _ = FastCPUModel.from_pretrained(
        str(path), load_in_4bit = False, dtype = torch.float32, trust_remote_code = True
    )
    assert model.wrapped
