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

"""CPU backend loads across architectures: an adapter reload keeps the base vocabulary, TRL's warnings_issued
exists, Gemma 4's clippable linears take LoRA, and a composite config with no causal LM class (Inkling 2) loads its
text model."""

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
    """No tokens were added (the adapter saved no embedding), so the reload must not grow the table to the
    tokenizer's size: that appended random lm_head rows and changed every loss."""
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
    assert _adapter_vocab_rows(str(tmp_path / "missing")) is None


def test_cpu_models_carry_trl_warnings_issued(monkeypatch, tmp_path):
    """transformers >= 5.1 dropped PreTrainedModel.warnings_issued; TRL's DPO / KTO / ORPO / CPO / GRPO __init__
    still writes model.warnings_issued["estimate_tokens"]."""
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
try:
    peft_model = FastCPUModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"])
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
except Exception as error:
    out = {"ok": False, "error": f"{type(error).__name__}: {error}"[:400]}
print("PROBE " + json.dumps(out))
"""


def test_gemma4_clippable_linear_takes_lora_on_its_inner_linear():
    """Run in a fresh interpreter: the CPU backend never imports the GPU temporary patches, but this suite's conftest
    imports unsloth, whose GPU init installs the same redirect and would hide the CPU gap."""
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


def _tiny_inkling2_loop(path):
    configuration = pytest.importorskip("transformers.models.inkling2_loop.configuration_inkling2_loop")
    from transformers import AutoModelForImageTextToText
    # Two layers sit before the default loop (layers 6-18), so the loop stays off.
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
    # The text model took the checkpoint's weights (a missed key would load random and only warn).
    full = transformers.AutoModelForImageTextToText.from_pretrained(tmp_path / "ink", dtype = torch.float32)
    ids = torch.tensor([[1, 5, 9, 13]])
    with torch.no_grad():
        assert torch.equal(model(input_ids = ids).logits, full(input_ids = ids).logits)
