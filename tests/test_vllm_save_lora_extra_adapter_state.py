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

"""save_lora keeps modules_to_save / DoRA / trainable_token_indices state; load_lora refuses what vLLM rejects
and warns once for trainable_token_indices, which vLLM ignores."""
import pytest
import torch

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from unsloth_zoo import vllm_utils as vu  # noqa: E402

_CONFIG = dict(
    vocab_size = 64, hidden_size = 32, intermediate_size = 64,
    num_hidden_layers = 1, num_attention_heads = 4, num_key_value_heads = 4,
)


def _base():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(**_CONFIG)).float()


def _trained(**lora_kwargs):
    model = get_peft_model(_base(), LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"], **lora_kwargs))
    torch.manual_seed(1)
    with torch.no_grad():
        for _, p in model.named_parameters():
            # Move every trainable tensor away from its init so a dropped one changes the outputs.
            if p.requires_grad: p.add_(torch.randn_like(p) * 0.5)
    return model.eval()


@pytest.mark.parametrize("lora_kwargs", [
    dict(modules_to_save = ["lm_head"]),
    dict(trainable_token_indices = {"embed_tokens": [62, 63]}),
    dict(use_dora = True),
    dict(),
], ids = ["modules_to_save", "trainable_token_indices", "dora", "plain"])
def test_save_lora_round_trips_every_trained_tensor(tmp_path, lora_kwargs):
    model = _trained(**lora_kwargs)
    x = torch.arange(64)[None]
    with torch.no_grad(): want = model(x).logits
    vu.save_lora(model, str(tmp_path))
    reloaded = PeftModel.from_pretrained(_base(), str(tmp_path)).eval()
    with torch.no_grad(): got = reloaded(x).logits
    name = str(lora_kwargs)
    torch.testing.assert_close(got, want, rtol = 0, atol = 1e-4, msg = lambda m: f"{name}: {m}")


def test_save_lora_state_dict_skips_base_layers():
    model = _trained(modules_to_save = ["lm_head"], use_dora = True)
    keys = list(vu._save_lora_state_dict(model))
    assert any(".modules_to_save." in k for k in keys)
    assert any(".lora_magnitude_vector." in k for k in keys)
    assert not any(k.endswith("base_layer.weight") or k.endswith("original_module.weight") for k in keys)
    # The vLLM sync path still sends only lora_A / lora_B.
    assert all(vu._LORA_KEY_RE.search(k) for k in vu._lora_state_dict(model))


_KEYS = ["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]


@pytest.fixture
def check(monkeypatch):
    monkeypatch.delenv("UNSLOTH_DISABLE_LORA_NAME_CHECK", raising = False)
    monkeypatch.setattr(vu, "_get_vllm_lora_model", lambda *a: None)
    monkeypatch.setattr(vu, "_vllm_disabled_embedding_modules", lambda *a: set())
    monkeypatch.setattr(vu, "_unmatched_lora_keys", lambda model, keys: [])
    return lambda cfg: vu._check_lora_is_servable(object(), _KEYS, "the training model", cfg)


@pytest.mark.parametrize("cfg, match", [
    ({"r": 8, "modules_to_save": ["embed_tokens", "lm_head"]}, "modules_to_save"),
    ({"r": 8, "use_dora": True}, "DoRA"),
    ({"r": 8, "lora_bias": True}, "lora_bias"),
    ({"r": 8, "bias": "all"}, "bias='all'"),
    ({"r": 8, "bias": "lora_only"}, "bias='lora_only'"),
])
def test_unservable_adapter_refused_before_vllm(check, monkeypatch, cfg, match):
    with pytest.raises(NotImplementedError, match = match):
        check(cfg)
    monkeypatch.setenv("UNSLOTH_DISABLE_LORA_NAME_CHECK", "1")
    check(cfg)


def test_trainable_token_indices_warns_once_and_loads(check, monkeypatch):
    monkeypatch.setattr(vu, "_WARNED_TRAINABLE_TOKENS", False)
    messages = []
    monkeypatch.setattr(vu.logger, "warning", lambda msg, *a, **k: messages.append(msg))
    cfg = {"r": 8, "trainable_token_indices": {"embed_tokens": [1, 2]}}
    check(cfg)
    check(cfg)
    assert len(messages) == 1 and "original embeddings" in messages[0]


@pytest.mark.parametrize("cfg", [
    {"r": 8},
    {"r": 8, "modules_to_save": None, "use_dora": False, "lora_bias": False, "bias": "none", "trainable_token_indices": None},
    {"r": 8, "modules_to_save": ["score"]},
    {"r": 8, "modules_to_save": ["classifier"]},
    None,
])
def test_servable_adapter_still_loads(check, cfg):
    check(cfg)
