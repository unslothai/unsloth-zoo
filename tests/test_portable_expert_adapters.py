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
"""An expert LoRA saved by Unsloth beside LoRA on shared experts / dense layers must load in plain transformers + PEFT."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
twc = pytest.importorskip("peft.utils.transformers_weight_conversion")
from packaging.version import Version

if Version(transformers.__version__).major < 5 or Version(peft.__version__) < Version("0.20"):
    pytest.skip("older PEFT loads no fused expert LoRA at all", allow_module_level = True)

import torch
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
from peft.config import PeftConfigMixin
from unsloth_zoo import portable_expert_adapters as P

IDS = torch.arange(5, 25)[None]
STACKS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
NAMES = ["q_proj", "gate_proj", "up_proj", "down_proj"]
LOAD = textwrap.dedent("""
    import sys, warnings, torch, transformers
    from peft import AutoPeftModel, AutoPeftModelForCausalLM, PeftConfig, PeftModel
    base, adapter = sys.argv[1:]
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        model = transformers.AutoModelForCausalLM.from_pretrained(base, dtype = torch.float32)
        model = PeftModel.from_pretrained(model, adapter).eval()
        (AutoPeftModelForCausalLM if PeftConfig.from_pretrained(adapter).task_type else AutoPeftModel).from_pretrained(adapter)
    assert not [w for w in caught if "were set but no" in str(w.message) or "adapter keys" in str(w.message)]
    assert "unsloth_zoo" not in sys.modules
    with torch.no_grad():
        torch.save(model(input_ids = torch.arange(5, 25)[None]).logits, adapter + "/plain.pt")
""")


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(PeftModel, "save_pretrained", PeftModel.save_pretrained)
    monkeypatch.setattr(PeftConfigMixin, "from_pretrained", PeftConfigMixin.__dict__["from_pretrained"])
    P.patch_portable_expert_adapters()


def tiny(name):
    shape = dict(
        vocab_size = 99, hidden_size = 32, intermediate_size = 48, moe_intermediate_size = 24, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 128,
    )
    if name == "glm4_moe":  # first layer dense, second MoE with a shared expert
        config = transformers.Glm4MoeConfig(
            **shape, head_dim = 8, n_routed_experts = 4, num_experts_per_tok = 2, n_shared_experts = 1,
            first_k_dense_replace = 1,
        )
    elif name == "qwen2_moe":
        config = transformers.Qwen2MoeConfig(
            **shape, shared_expert_intermediate_size = 40, num_experts = 4, num_experts_per_tok = 2
        )
    else:  # no ordinary Linear shares the expert names
        config = transformers.Qwen3MoeConfig(**shape, head_dim = 8, num_experts = 4, num_experts_per_tok = 2)
    return transformers.AutoModelForCausalLM.from_config(config).float()


def logits(model):
    with torch.no_grad():
        return model.eval()(input_ids = IDS).logits


def train(tmp_path, monkeypatch, name, targets = NAMES, task_type = "CAUSAL_LM", **kwargs):
    base, path = str(tmp_path / "base"), str(tmp_path / "adapter")
    torch.manual_seed(0)
    model = tiny(name)
    model.save_pretrained(base)
    model.name_or_path = base
    with monkeypatch.context() as m:  # as Unsloth trains: the stacks and the Linears, both at the plain rank
        m.setattr(twc, "convert_peft_config_for_transformers", lambda *args, **kw: None)
        config = LoraConfig(
            r = 4, lora_alpha = 8, target_modules = targets, target_parameters = STACKS, init_lora_weights = False,
            task_type = task_type, **kwargs
        )
        model = get_peft_model(model, config)
    want = logits(model)
    model.save_pretrained(path)
    return model, base, path, want


def saved(path):
    with open(os.path.join(path, "adapter_config.json"), encoding = "utf-8") as f:
        return json.load(f)


@pytest.mark.parametrize("name", ["glm4_moe", "qwen2_moe", "qwen3_moe"])
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        dict(task_type = None),
        dict(targets = r".*(self_attn\.q_proj|mlp\.shared_experts?\.(gate|up)_proj)"),
        dict(rank_pattern = {"gate_proj": 2, "layers.1.self_attn.q_proj": 3}, alpha_pattern = {"up_proj": 16}),
        dict(rank_pattern = {"down_proj": 2}, alpha_pattern = {"down_proj": 32}),  # Linears and the expert stack
    ],
    ids = ["names", "no_task_type", "regex", "patterns", "down_proj_patterns"],
)
def test_plain_peft_gives_the_trained_logits(patched, monkeypatch, tmp_path, name, kwargs):
    if name == "qwen3_moe" and "targets" in kwargs:
        kwargs = dict(targets = r".*self_attn\.q_proj")
    elif name == "qwen3_moe" and "gate_proj" in kwargs.get("rank_pattern", ()):
        kwargs = dict(rank_pattern = {"layers.1.self_attn.q_proj": 3})
    _, base, path, want = train(tmp_path, monkeypatch, name, **kwargs)
    env = dict(os.environ, PYTHONPATH = os.path.dirname(os.path.dirname(peft.__file__)))  # this PEFT, no Unsloth
    run = subprocess.run([sys.executable, "-c", LOAD, base, path], capture_output = True, text = True, env = env)
    assert run.returncode == 0, run.stderr[-1500:]
    torch.testing.assert_close(torch.load(path + "/plain.pt"), want, atol = 1e-5, rtol = 0)


def test_unsloth_reads_the_trained_targets_back(patched, monkeypatch, tmp_path):
    model, _, path, _ = train(tmp_path, monkeypatch, "glm4_moe", rank_pattern = {"up_proj": 2})
    live = model.peft_config["default"]
    assert live.target_modules == set(NAMES) and list(live.target_parameters) == STACKS  # training is untouched
    assert any(name.endswith("shared_experts.gate_proj.weight") for name in saved(path)["target_parameters"])
    # Short names stay where they mean the same modules; some servers look for the last part of the trained names.
    assert saved(path)["target_modules"] == ["experts.down_proj", "gate_up_proj", "q_proj"]
    config = PeftConfig.from_pretrained(path)
    assert config.target_modules == set(NAMES) and list(config.target_parameters) == STACKS
    assert config.rank_pattern == {"up_proj": 2} and not config.auto_mapping
    model.save_pretrained(path)  # saved again over itself
    assert PeftConfig.from_pretrained(path).target_modules == set(NAMES)


@pytest.mark.parametrize("case", ["no_shared_experts", "attention_only"])
def test_other_adapters_are_written_as_before(patched, monkeypatch, tmp_path, case):
    if case == "no_shared_experts":
        _, _, path, _ = train(tmp_path, monkeypatch, "qwen3_moe", ["q_proj"])
        assert sorted(saved(path)["target_parameters"]) == sorted(STACKS)
    else:
        path = str(tmp_path / "adapter")
        get_peft_model(tiny("glm4_moe"), LoraConfig(r = 4, target_modules = ["q_proj"])).save_pretrained(path)
        assert saved(path)["target_modules"] == ["q_proj"] and not saved(path)["target_parameters"]
    assert P._TRAINED not in (saved(path)["auto_mapping"] or {})


def test_a_save_leaves_the_config_of_unselected_adapters_alone(patched, monkeypatch, tmp_path):
    model, _, path, _ = train(tmp_path, monkeypatch, "glm4_moe")
    config = saved(path)
    config["auto_mapping"] = None
    with open(os.path.join(path, "adapter_config.json"), "w", encoding = "utf-8") as f:
        json.dump(config, f)
    model.add_adapter("other", LoraConfig(r = 4, target_modules = ["q_proj"], task_type = "CAUSAL_LM"))
    model.save_pretrained(path, selected_adapters = ["other"])
    assert saved(path) == config
