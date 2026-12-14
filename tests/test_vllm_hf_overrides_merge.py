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

"""load_vllm merges hf_overrides: the torchao online FP8 fallback keeps model overrides such as Inkling 2's."""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import copy
import json

import pytest

from unsloth_zoo import vllm_utils

INKLING2_LOOP_OVERRIDES = {"text_config": {"loop_num_passes": None, "loop_share_cache": False}}


def _config(inkling2):
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen2Config(
        hidden_size = 256, intermediate_size = 512, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 32768,
    )
    if inkling2:
        # Fixed-loop Inkling 2 (inkling2_loop): a text_config carrying loop_config.
        text = copy.deepcopy(config)
        text.model_type = "inkling2_loop_text"
        text.loop_config = {"core_start": 1, "core_end": 2, "num_passes": 2, "gate_rank": 2, "is_varloop": False}
        config.model_type = "inkling2_loop"
        config.text_config = text
    return config


def _engine_args(monkeypatch, config, capability, **kwargs):
    import torch
    if "vllm_version" not in vars(vllm_utils):
        pytest.skip("load_vllm needs vLLM installed")
    pytest.importorskip("torchao")
    from packaging.version import Version
    if Version(vllm_utils.vllm_version) < Version("0.12.0"):
        pytest.skip("online FP8 needs vLLM >= 0.12")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    monkeypatch.setattr(vllm_utils, "get_mem_info", lambda: (179 * 1024**3, 180 * 1024**3))
    # CPU runners have no CUDA device for the online FP8 router to read; give it the mocked card.
    route = vllm_utils._get_vllm_online_fp8_quantization
    monkeypatch.setattr(
        vllm_utils, "_get_vllm_online_fp8_quantization",
        lambda mode, methods = None, device_capability = capability: route(mode, methods, device_capability),
    )
    # The installed vLLM may predate 0.35's native Inkling 2; only the engine args are under test.
    monkeypatch.setattr(vllm_utils, "inkling2_vllm_refusal", lambda *a, **k: None)
    return vllm_utils.load_vllm(
        model_name = "unsloth/Qwen2.5-0.5B-Instruct", config = config, max_seq_length = 2048,
        gpu_memory_utilization = 0.5, use_bitsandbytes = False, return_args = True,
        dtype = torch.bfloat16, **kwargs,
    )


def _torchao_args(monkeypatch, inkling2, env):
    if env is None:
        monkeypatch.delenv("UNSLOTH_VLLM_ONLINE_FP8", raising = False)
        capability = (10, 0)  # Blackwell keeps per-block FP8 on torchao
    else:
        monkeypatch.setenv("UNSLOTH_VLLM_ONLINE_FP8", env)
        capability = (9, 0)
    args = _engine_args(monkeypatch, _config(inkling2), capability, fp8_mode = "block")
    if args.get("quantization") != "torchao":
        pytest.skip("this vLLM routes block FP8 natively, not through torchao")
    return args


@pytest.mark.parametrize("env", [None, "torchao"])
def test_torchao_fp8_keeps_inkling2_loop_overrides(monkeypatch, env):
    args = _torchao_args(monkeypatch, inkling2 = True, env = env)
    overrides = args["hf_overrides"]
    assert overrides["text_config"] == INKLING2_LOOP_OVERRIDES["text_config"]
    assert json.loads(overrides["quantization_config_dict_json"])


@pytest.mark.parametrize("env", [None, "torchao"])
def test_torchao_fp8_overrides_unchanged_without_model_overrides(monkeypatch, env):
    args = _torchao_args(monkeypatch, inkling2 = False, env = env)
    assert set(args["hf_overrides"]) == {"quantization_config_dict_json"}


def test_inkling2_without_fp8_keeps_loop_overrides(monkeypatch):
    monkeypatch.delenv("UNSLOTH_VLLM_ONLINE_FP8", raising = False)
    args = _engine_args(monkeypatch, _config(True), (9, 0))
    assert args["hf_overrides"]["text_config"] == INKLING2_LOOP_OVERRIDES["text_config"]
    assert "quantization" not in args or args["quantization"] != "torchao"
