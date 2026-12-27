# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Marlin repacks and DeepGEMM rewrites the FP8 weights or scales that training shares."""

import sys, os, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch


@pytest.fixture
def vu():
    from unsloth_zoo import vllm_utils
    return vllm_utils


class _Kernel:
    supported = True
    @classmethod
    def is_supported(cls, compute_capability = None):
        return cls.supported, None


def _kernel(name, supported):
    return type(name, (_Kernel,), {"supported": supported})


def _install_fake_vllm(monkeypatch, kernels, disabled = (), per_quant = True):
    cuda = object()
    linear = types.ModuleType("vllm.model_executor.kernels.linear")
    linear._POSSIBLE_FP8_BLOCK_KERNELS = {cuda: kernels}
    platforms = types.ModuleType("vllm.platforms")
    platforms.current_platform = types.SimpleNamespace(_enum = cuda, get_device_capability = lambda: (8, 9))
    envs = types.ModuleType("vllm.envs")
    envs.VLLM_DISABLED_KERNELS = list(disabled)
    config = types.ModuleType("vllm.config")
    fields = {"linear_backend": None}
    if per_quant:
        fields["linear_backend_per_quant"] = None
    config.KernelConfig = type("KernelConfig", (), {"__dataclass_fields__": fields})
    vllm = types.ModuleType("vllm")
    vllm.envs, vllm.config, vllm.platforms = envs, config, platforms
    for name, module in {
        "vllm": vllm, "vllm.envs": envs, "vllm.config": config, "vllm.platforms": platforms,
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.kernels": types.ModuleType("vllm.model_executor.kernels"),
        "vllm.model_executor.kernels.linear": linear,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def _vllm_034_cuda_list(sm, deep_gemm = False):
    # Mirrors vLLM 0.34 CUDA block FP8 kernels in priority order; CUTLASS needs sm90+.
    return [
        _kernel("FlashInferFp8DeepGEMMDynamicBlockScaledKernel", deep_gemm and sm == 100),
        _kernel("DeepGemmFp8BlockScaledMMKernel", deep_gemm and sm >= 90),
        _kernel("CutlassFp8BlockScaledMMKernel", sm >= 90),
        _kernel("B12xFp8BlockScaledMMKernel", False),
        _kernel("MarlinFP8ScaledMMLinearKernel", True),
        _kernel("HummingFP8ScaledMMLinearKernel", False),
        _kernel("TritonFp8BlockScaledMMKernel", True),
    ]


def _vllm_036_cuda_list(sm, deep_gemm = False):
    # The same list in vLLM 0.36, where every class has a new name.
    return [
        _kernel("FlashInferFp8DeepGemmDynamicBlockLinearKernel", deep_gemm and sm == 100),
        _kernel("DeepGemmFp8BlockLinearKernel", deep_gemm and sm >= 90),
        _kernel("FlashInferTrtllmFp8BlockLinearKernel", False),
        _kernel("CutlassFp8BlockLinearKernel", sm >= 90),
        _kernel("B12xFp8BlockLinearKernel", False),
        _kernel("MarlinFp8LinearKernel", True),
        _kernel("HummingFp8LinearKernel", False),
        _kernel("TritonFp8BlockLinearKernel", True),
        _kernel("BlockWiseTorchFp8LinearKernel", True),
    ]


@pytest.mark.parametrize("sm,deep_gemm,picked,backend", [
    (89, False, "MarlinFp8LinearKernel", "triton"),
    (90, True, "DeepGemmFp8BlockLinearKernel", "cutlass"),
    (100, True, "FlashInferFp8DeepGemmDynamicBlockLinearKernel", "cutlass"),
    (120, False, "CutlassFp8BlockLinearKernel", None),
])
def test_the_names_of_vllm_036(vu, monkeypatch, sm, deep_gemm, picked, backend):
    _install_fake_vllm(monkeypatch, _vllm_036_cuda_list(sm, deep_gemm))
    assert vu._vllm_fp8_block_auto_kernel(sm) == picked
    args, message = vu._vllm_fp8_block_share_backend_args({}, {"kernel_config"}, sm)
    if backend is None:
        assert (args, message) == ({}, None)
    else:
        assert args == {"kernel_config": {"linear_backend_per_quant": {"fp8_block_w8a8": backend}}}
        assert picked in message


def test_sm89_picks_marlin_and_pins_triton_for_block_fp8_only(vu, monkeypatch):
    _install_fake_vllm(monkeypatch, _vllm_034_cuda_list(89))
    assert vu._vllm_fp8_block_auto_kernel(89) == "MarlinFP8ScaledMMLinearKernel"
    args, message = vu._vllm_fp8_block_share_backend_args({}, {"kernel_config", "linear_backend"}, 89)
    assert args == {"kernel_config": {"linear_backend_per_quant": {"fp8_block_w8a8": "triton"}}}
    assert "MarlinFP8ScaledMMLinearKernel" in message and "triton" in message


@pytest.mark.parametrize("sm", [90, 120])
def test_deep_gemm_picks_are_pinned_to_cutlass(vu, monkeypatch, sm):
    # DeepGEMM rewrites the block scales.
    _install_fake_vllm(monkeypatch, _vllm_034_cuda_list(sm, deep_gemm = True))
    assert vu._vllm_fp8_block_auto_kernel(sm) == "DeepGemmFp8BlockScaledMMKernel"
    args, message = vu._vllm_fp8_block_share_backend_args({}, {"kernel_config"}, sm)
    assert args == {"kernel_config": {"linear_backend_per_quant": {"fp8_block_w8a8": "cutlass"}}}
    assert "DeepGemmFp8BlockScaledMMKernel" in message


@pytest.mark.parametrize("sm", [90, 100, 120])
def test_cutlass_picks_keep_automatic_selection(vu, monkeypatch, sm):
    _install_fake_vllm(monkeypatch, _vllm_034_cuda_list(sm))
    assert vu._vllm_fp8_block_auto_kernel(sm) == "CutlassFp8BlockScaledMMKernel"
    assert vu._vllm_fp8_block_share_backend_args({}, {"kernel_config"}, sm) == ({}, None)


def test_disabled_kernels_are_skipped_like_vllm(vu, monkeypatch):
    kernels = _vllm_034_cuda_list(100, deep_gemm = True)
    _install_fake_vllm(monkeypatch, kernels, disabled = [k.__name__ for k in kernels[:4]])
    assert vu._vllm_fp8_block_auto_kernel(100) == "MarlinFP8ScaledMMLinearKernel"
    args, _ = vu._vllm_fp8_block_share_backend_args({}, {"kernel_config"}, 100)
    assert args == {"kernel_config": {"linear_backend_per_quant": {"fp8_block_w8a8": "triton"}}}


def test_user_kernel_config_is_merged_and_an_explicit_choice_wins(vu, monkeypatch):
    _install_fake_vllm(monkeypatch, _vllm_034_cuda_list(89))
    user = {"enable_flashinfer_autotune": False, "linear_backend_per_quant": {"nvfp4_w4a16": "humming"}}
    args, _ = vu._vllm_fp8_block_share_backend_args({"kernel_config": user}, {"kernel_config"}, 89)
    assert args["kernel_config"] == {
        "enable_flashinfer_autotune": False,
        "linear_backend_per_quant": {"nvfp4_w4a16": "humming", "fp8_block_w8a8": "triton"},
    }
    assert user["linear_backend_per_quant"] == {"nvfp4_w4a16": "humming"}
    for engine_args in (
        {"linear_backend": "marlin"},
        {"kernel_config": {"linear_backend": "cutlass"}},
        {"kernel_config": {"linear_backend_per_quant": {"fp8_block_w8a8": "marlin"}}},
    ):
        assert vu._vllm_fp8_block_share_backend_args(engine_args, {"kernel_config", "linear_backend"}, 89) == ({}, None)


def test_vllm_029_without_per_quant_override_uses_linear_backend(vu, monkeypatch):
    _install_fake_vllm(monkeypatch, _vllm_034_cuda_list(89), per_quant = False)
    args, _ = vu._vllm_fp8_block_share_backend_args({}, {"kernel_config", "linear_backend"}, 89)
    assert args == {"linear_backend": "triton"}


def test_vllm_without_the_kernel_list_is_a_no_op(vu, monkeypatch):
    # vLLM <= 0.28 picks Marlin only below sm89, and the oldest lack kernels.linear.
    monkeypatch.setitem(sys.modules, "vllm.model_executor.kernels.linear", None)
    assert vu._vllm_fp8_block_auto_kernel(89) is None
    assert vu._vllm_fp8_block_share_backend_args({}, {"kernel_config"}, 89) == ({}, None)


def test_load_vllm_applies_the_pin_only_when_training_shares_the_weights(vu):
    import inspect
    source = inspect.getsource(vu.load_vllm)
    i = source.index("_vllm_fp8_block_share_backend_args(")
    window = source[source.rindex("\n        if ", 0, i): i]
    assert "is_fp8 or native_fp8 is not None" in window and "not (return_args or use_async)" in window
    # Must follow the FlashInfer autotune default, which skips if kernel_config is set, and precede the filter.
    assert source.index('engine_args["enable_flashinfer_autotune"] = False') < i
    assert i < source.index("good_keys = inspect.signature(AsyncEngineArgs if use_async else EngineArgs)")


def _linear(weight, output_sizes = None, quant_method = None, block = None, scale = None):
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(weight, requires_grad = False)
    module.bias = None
    if output_sizes is not None:
        module.output_sizes = output_sizes
        module.logical_widths = output_sizes
    if quant_method is not None:
        module.quant_method = quant_method
        module.weight_block_size = block
        module.weight_scale_inv = torch.nn.Parameter(scale, requires_grad = False)
        module.logical_widths = output_sizes or [weight.shape[0]]
    return module


def _fp8_method(kernel):
    method = type("Fp8LinearMethod", (), {})()
    method.fp8_linear = type(kernel, (), {})()
    method.use_marlin = kernel == "MarlinFP8ScaledMMLinearKernel"
    return method


def _fake_llm(marlin, kernel = None):
    hidden, heads, kv_heads, head_dim, inter, vocab, block = 128, 2, 1, 64, 256, 64, [128, 128]
    q, kv = heads * head_dim, kv_heads * head_dim
    kernel = kernel or ("MarlinFP8ScaledMMLinearKernel" if marlin else "TritonFp8BlockScaledMMKernel")

    def fp8(n, k, sizes = None):
        weight = torch.randn(n, k).to(torch.float8_e4m3fn)
        scale = torch.ones(-(-n // 128), -(-k // 128))
        if marlin:
            # gptq_marlin_repack: [N, K] float8 -> [K / 16, N * 16 / 4] int32, same bytes.
            weight = weight.view(torch.int32).reshape(k // 16, n * 4)
        return _linear(weight, sizes, _fp8_method(kernel), block, scale)

    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    layer.self_attn.qkv_proj = fp8(q + 2 * kv, hidden, [q, kv, kv])
    layer.self_attn.o_proj = fp8(hidden, q)
    layer.self_attn.q_norm = _linear(torch.ones(head_dim))
    layer.self_attn.k_norm = _linear(torch.ones(head_dim))
    layer.mlp = torch.nn.Module()
    layer.mlp.gate_up_proj = fp8(2 * inter, hidden, [inter, inter])
    layer.mlp.down_proj = fp8(hidden, inter)
    layer.input_layernorm = _linear(torch.ones(hidden))
    layer.post_attention_layernorm = _linear(torch.ones(hidden))
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.embed_tokens = _linear(torch.randn(vocab, hidden).to(torch.bfloat16))
    model.model.layers = torch.nn.ModuleList([layer])
    model.model.norm = _linear(torch.ones(hidden))
    model.lm_head = _linear(torch.randn(vocab, hidden).to(torch.bfloat16))
    runner = types.SimpleNamespace(model = model)
    engine = types.SimpleNamespace(model_executor = types.SimpleNamespace(driver_worker = types.SimpleNamespace(model_runner = runner)))
    config = types.SimpleNamespace(
        model_type = "qwen3", vocab_size = vocab, num_hidden_layers = 1, hidden_size = hidden,
        num_attention_heads = heads, num_key_value_heads = kv_heads, head_dim = head_dim, intermediate_size = inter,
        tie_word_embeddings = False, quantization_config = {"quant_method": "fp8", "weight_block_size": block},
    )
    return types.SimpleNamespace(llm_engine = engine), config


def test_state_dict_shares_the_float8_weights_triton_keeps(vu):
    llm, config = _fake_llm(marlin = False)
    _, quant_state_dict = vu.get_vllm_state_dict(llm, config = config, load_in_fp8 = True)
    qkv = llm.llm_engine.model_executor.driver_worker.model_runner.model.model.layers[0].self_attn.qkv_proj.weight
    q = quant_state_dict["model.layers.0.self_attn.q_proj.weight"]
    assert q.dtype == torch.float8_e4m3fn and q.shape == (128, 128)
    assert q.untyped_storage().data_ptr() == qkv.untyped_storage().data_ptr()


def test_state_dict_refuses_a_marlin_repacked_weight(vu):
    llm, config = _fake_llm(marlin = True)
    with pytest.raises(RuntimeError, match = r"rewrote the FP8 weight of model\.layers\.0\.self_attn\.q_proj.*MarlinFP8ScaledMMLinearKernel.*torch\.int32"):
        vu.get_vllm_state_dict(llm, config = config, load_in_fp8 = True)


@pytest.mark.parametrize("kernel", ["DeepGemmFp8BlockScaledMMKernel", "DeepGemmFp8BlockLinearKernel"])
def test_state_dict_refuses_deep_gemm_scales(vu, kernel):
    llm, config = _fake_llm(marlin = False, kernel = kernel)
    with pytest.raises(RuntimeError, match = r"rewrote the FP8 weight of model\.layers\.0\.self_attn\.q_proj.*" + kernel):
        vu.get_vllm_state_dict(llm, config = config, load_in_fp8 = True)
