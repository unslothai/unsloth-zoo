# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Runs load_vllm against a stub vLLM, so that every kind of engine is checked without a GPU."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config

from unsloth_zoo import vllm_utils

ROUTES = {
    "llm": {},
    "llm_engine": dict(use_engine = True),
    "async": dict(use_async = True),
    "serve": dict(return_args = True, enable_lora = False),
    "vision": dict(is_vision_model = True),
    "standby": dict(unsloth_vllm_standby = True),
    "torchrun": {},
    "expert_parallel": dict(expert_parallel = True),
    "tensor_parallel": dict(tensor_parallel_size = 2),
}


class EngineArgs:
    # The fields that vLLM 0.11.2 and later share.
    def __init__(
        self, model = None, tokenizer = None, dtype = "auto", seed = 0, max_model_len = None, max_num_seqs = None,
        max_num_batched_tokens = None, gpu_memory_utilization = 0.9, quantization = None, load_format = "auto",
        enable_lora = False, max_loras = 1, max_lora_rank = 16, max_logprobs = 20, logprobs_mode = None,
        disable_log_stats = False, enable_prefix_caching = None, enable_chunked_prefill = None,
        compilation_config = None, enforce_eager = False, enable_sleep_mode = False, limit_mm_per_prompt = None,
        hf_overrides = None, lora_target_modules = None, kv_cache_dtype = "auto", data_parallel_size = 1,
        tensor_parallel_size = 1, enable_expert_parallel = False, expert_placement_strategy = "linear",
        all2all_backend = None, distributed_executor_backend = None,
    ):
        self.given = {k: v for k, v in locals().items() if k != "self"}


@pytest.fixture
def engine_tokenizers(monkeypatch):
    """The tokenizer argument of each engine that is built; "model" where vLLM falls back to the model's."""
    seen, failures = [], []

    def build(**given):
        seen.append(given["tokenizer"] if "tokenizer" in given else "model")
        if failures:
            raise ValueError(failures.pop())
        return SimpleNamespace()

    class Engine:
        @staticmethod
        def from_engine_args(args):
            given = args.given
            return build(**({} if given["tokenizer"] is None else dict(tokenizer = given["tokenizer"])))

    stub = ModuleType("vllm")
    stub.LLM = build
    stub.LLMEngine = stub.AsyncLLMEngine = Engine
    stub.EngineArgs = stub.AsyncEngineArgs = EngineArgs
    config = ModuleType("vllm.config")
    config.CompilationConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    engine = ModuleType("vllm.engine")
    engine.arg_utils = ModuleType("vllm.engine.arg_utils")
    engine.arg_utils.EngineArgs = EngineArgs
    for name in [name for name in sys.modules if name.split(".")[0] == "vllm"]:
        monkeypatch.delitem(sys.modules, name)
    for module in (stub, config, engine, engine.arg_utils):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    for name, value in dict(
        vllm_version = "0.11.2",
        DEVICE_TYPE = "cuda",
        get_mem_info = lambda: (79 * 1024**3, 80 * 1024**3),
        get_target_device = lambda *args: torch.device("cuda", 0),
        _install_vllm_decompose_size_nodes_fix = lambda: True,
        patch_vllm_compute_dtype = lambda dtype: None,
        unpatch_vllm_compute_dtype = lambda old: None,
        _init_torchrun_process_group = lambda info: None,
        _count_external_launcher_memory_reduces = lambda: False,
        _vllm_tp_engine_min = lambda info, size, values, **kwargs: values,
        _keep_loras_in_ep_dummy_batches = lambda llm: None,
        _install_tp_group_generate = lambda llm: None,
        install_merged_rollout_engine_wrapper = lambda llm: None,
        _device_empty_cache = lambda: None,
    ).items():
        monkeypatch.setattr(vllm_utils, name, value, raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (9, 0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *args, **kwargs: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *args: 1)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *args: 2)
    for key in (*vllm_utils._TORCHRUN_ENV_KEYS, "TORCHELASTIC_RUN_ID", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising = False)
    return SimpleNamespace(seen = seen, failures = failures)


def _load(monkeypatch, route, **kwargs):
    if route in ("torchrun", "expert_parallel", "tensor_parallel"):
        launch = dict(RANK = "1", LOCAL_RANK = "1", WORLD_SIZE = "2", MASTER_ADDR = "127.0.0.1", MASTER_PORT = "29500")
        for key, value in launch.items():
            monkeypatch.setenv(key, value)
    config = Qwen2Config(
        hidden_size = 256, intermediate_size = 512, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, vocab_size = 1000,
    )
    return vllm_utils.load_vllm(
        model_name = "unsloth/base", config = config, max_seq_length = 512, gpu_memory_utilization = 0.5,
        use_bitsandbytes = False, dtype = torch.bfloat16, **ROUTES[route], **kwargs,
    )


@pytest.mark.parametrize("route", ROUTES)
def test_every_engine_reads_the_given_tokenizer(monkeypatch, engine_tokenizers, route):
    result = _load(monkeypatch, route, tokenizer_path = "/lora")
    assert engine_tokenizers.seen == ([] if route == "serve" else ["/lora"])
    if route == "serve":
        assert (result["model"], result["tokenizer"]) == ("unsloth/base", "/lora")


@pytest.mark.parametrize("kwargs", [{}, dict(tokenizer_path = None)])
@pytest.mark.parametrize("route", ROUTES)
def test_without_it_the_engine_is_not_given_one(monkeypatch, engine_tokenizers, route, kwargs):
    result = _load(monkeypatch, route, **kwargs)
    assert engine_tokenizers.seen == ([] if route == "serve" else ["model"])
    if route == "serve":
        assert "tokenizer" not in result


def test_a_retry_with_less_memory_keeps_the_tokenizer(monkeypatch, engine_tokenizers):
    engine_tokenizers.failures.append("No available memory for the cache blocks.")
    _load(monkeypatch, "llm", tokenizer_path = "/lora")
    assert engine_tokenizers.seen == ["/lora", "/lora"]


def test_the_installed_vllm_takes_a_tokenizer():
    pytest.importorskip("vllm")
    import inspect
    from vllm import LLM, AsyncEngineArgs, EngineArgs

    for engine in (LLM, EngineArgs, AsyncEngineArgs):
        assert "tokenizer" in inspect.signature(engine).parameters
