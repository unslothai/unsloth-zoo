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

"""CPU backend (unsloth_zoo.cpu): selection rules and the chunked cross entropy."""

import importlib
import os
import math

import pytest
import torch
import torch.nn.functional as F


def _device_type_module():
    return importlib.import_module("unsloth_zoo.device_type")


@pytest.mark.parametrize(
    "env, rocm, nvidia, expected",
    [
        ({}, False, False, True),                                     # plain CPU host
        ({"UNSLOTH_DISABLE_CPU_FALLBACK": "1"}, False, False, False),  # opt-out keeps the error
        ({}, True, False, False),                                     # ROCm host, wrong torch: keep AMD hint
        ({}, False, True, False),                                     # NVIDIA driver, CPU wheel: keep hint
        ({"CUDA_VISIBLE_DEVICES": ""}, False, True, True),            # GPUs hidden on purpose
        ({"CUDA_VISIBLE_DEVICES": "-1"}, True, False, True),
        ({}, False, "ascend", False),                                 # Ascend driver, no torch_npu: keep error
        ({"ROCR_VISIBLE_DEVICES": "-1"}, False, True, False),         # another vendor's mask: NVIDIA still seen
        ({"HIP_VISIBLE_DEVICES": ""}, True, False, True),             # the ROCm mask hides AMD
        ({"GPU_DEVICE_ORDINAL": ""}, True, False, True),
        ({"CUDA_VISIBLE_DEVICES": "-1"}, False, "ascend", False),     # the CUDA mask does not hide Ascend
        ({"ASCEND_RT_VISIBLE_DEVICES": ""}, False, "ascend", True),
    ],
)
def test_cpu_backend_allowed(monkeypatch, env, rocm, nvidia, expected):
    dt = _device_type_module()
    for key in ("UNSLOTH_DISABLE_CPU_FALLBACK", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                "ASCEND_RT_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        monkeypatch.delenv(key, raising = False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    ascend = nvidia == "ascend"
    nvidia = nvidia is True
    monkeypatch.setattr(dt, "_detect_amd_rocm_runtime", lambda: rocm)
    monkeypatch.setattr(dt, "_intel_gpu_present", lambda: False)
    # An NVIDIA driver on a Windows on Arm runner is allowed the CPU backend (no CUDA PyTorch there): not this table.
    monkeypatch.setattr(dt, "_windows_on_arm", lambda: False)
    real_exists = dt.os.path.exists
    monkeypatch.setattr(dt.os.path, "exists", lambda p: nvidia if p == "/proc/driver/nvidia/version"
                        else ascend if p == "/dev/davinci0" else real_exists(p))
    monkeypatch.setattr(dt.shutil, "which", lambda name: "/usr/bin/nvidia-smi" if nvidia and name == "nvidia-smi" else None)
    assert dt.cpu_backend_allowed() is expected


@pytest.fixture
def driver(monkeypatch):
    """A CUDA build of torch: what reaches the driver."""
    asked = []
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    for module in (torch.cuda, torch.cuda.graphs):
        monkeypatch.setattr(module, "is_current_stream_capturing", lambda: asked.append(1) or True)
    monkeypatch.setattr(torch._C, "_cuda_init", lambda: asked.append("start"), raising = False)
    return asked


def test_no_capture_question_reaches_a_missing_driver(monkeypatch, driver):
    dt = _device_type_module()
    assert dt._keep_torch_from_a_missing_driver("cpu")
    assert not dt._keep_torch_from_a_missing_driver("cpu")  # once
    for module in (torch.cuda, torch.cuda.graphs):
        assert module.is_current_stream_capturing() is False
    from transformers.utils import import_utils
    if hasattr(import_utils, "is_cuda_stream_capturing"):
        assert import_utils.is_cuda_stream_capturing() is False
    assert not driver
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)  # a GPU made visible later
    assert torch.cuda.is_current_stream_capturing() is True and driver


def test_cuda_does_not_start_without_a_gpu(monkeypatch, driver):
    """torch.compile starts CUDA for its cache key and takes a RuntimeError for "no GPU"; a missing driver ends Python."""
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    dt = _device_type_module()
    assert dt._keep_torch_from_a_missing_driver("cpu")
    with pytest.raises(RuntimeError, match = "No CUDA GPUs"):
        torch._C._cuda_init()
    assert not driver
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)  # a GPU made visible later
    torch._C._cuda_init()
    assert driver == ["start"]


@pytest.mark.parametrize("device, build", [("cuda", "13.0"), ("hip", "13.0"), ("mlx", "13.0"), ("cpu", None)])
def test_the_cuda_functions_of_torch_stay(monkeypatch, driver, device, build):
    dt = _device_type_module()
    monkeypatch.setattr(torch.version, "cuda", build)
    monkeypatch.setattr(torch.version, "hip", None)
    own, start = torch.cuda.is_current_stream_capturing, torch._C._cuda_init
    assert not dt._keep_torch_from_a_missing_driver(device)
    assert torch.cuda.is_current_stream_capturing is own and torch._C._cuda_init is start
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", None)  # an old torch
    dt._keep_torch_from_a_missing_driver("cpu")
    assert torch.cuda.is_current_stream_capturing is None


@pytest.mark.parametrize("build, expected", [("win-arm64", True), ("win-amd64", False)])
def test_windows_on_arm_nvidia_gpu_trains_on_cpu(monkeypatch, build, expected):
    """No CUDA PyTorch for Windows on Arm (RTX Spark N1X): CPU backend with a warning. x64 Python, native or emulated
    (platform.machine() reads the physical ARM64 CPU there), keeps the reinstall error."""
    import platform
    import sysconfig
    dt = _device_type_module()
    for key in ("UNSLOTH_DISABLE_CPU_FALLBACK", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                "ASCEND_RT_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(dt.sys, "platform", "win32")
    monkeypatch.setattr(platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(sysconfig, "get_platform", lambda: build)
    monkeypatch.setattr(dt, "_detect_amd_rocm_runtime", lambda: False)
    monkeypatch.setattr(dt, "_intel_gpu_present", lambda: False)
    real_exists = dt.os.path.exists
    monkeypatch.setattr(dt.os.path, "exists", lambda p: False if p.startswith(("/proc/driver/nvidia", "/usr/lib/wsl", "/dev/davinci")) else real_exists(p))
    monkeypatch.setattr(dt.shutil, "which", lambda name: r"C:\Windows\System32\nvidia-smi.exe" if name == "nvidia-smi" else None)
    if expected:
        with pytest.warns(UserWarning, match = "no CUDA build for Windows on Arm"):
            assert dt.cpu_backend_allowed() is True
        monkeypatch.setenv("UNSLOTH_DISABLE_CPU_FALLBACK", "1")
    assert dt.cpu_backend_allowed() is False


def test_intel_gpu_without_xpu_torch_trains_on_cpu_with_a_hint(monkeypatch):
    dt = _device_type_module()
    for key in ("UNSLOTH_DISABLE_CPU_FALLBACK", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(dt, "_detect_amd_rocm_runtime", lambda: False)
    monkeypatch.setattr(dt, "_intel_gpu_present", lambda: True)
    real_exists = dt.os.path.exists
    monkeypatch.setattr(dt.os.path, "exists", lambda p: False if p.startswith(("/proc/driver/nvidia", "/usr/lib/wsl", "/dev/davinci")) else real_exists(p))
    monkeypatch.setattr(dt.shutil, "which", lambda name: None)
    with pytest.warns(UserWarning, match = "whl/xpu"):
        assert dt.cpu_backend_allowed() is True


def test_allow_cpu_spoof_still_wins(monkeypatch):
    dt = _device_type_module()
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    assert dt._cpu_fallback() == "cuda"


def _reference(hidden, weight, labels, num_items_in_batch = None):
    logits = (hidden @ weight.t()).float()
    labels = F.pad(labels, (0, 1), value = -100)[..., 1:]
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index = -100, reduction = reduction)
    return loss / num_items_in_batch if num_items_in_batch is not None else loss


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("num_items", [None, 37])
@pytest.mark.parametrize("weight_grad", [False, True])
def test_chunked_linear_cross_entropy_matches_reference(dtype, num_items, weight_grad):
    from unsloth_zoo.cpu.ops import chunked_linear_cross_entropy
    torch.manual_seed(0)
    hidden = torch.randn(3, 11, 16, dtype = dtype)
    weight = torch.randn(97, 16, dtype = dtype) * 0.2
    labels = torch.randint(0, 97, (3, 11))
    labels[0, :4] = -100
    labels[2, -2:] = -100
    h1 = hidden.clone().requires_grad_(); w1 = weight.clone().requires_grad_(weight_grad)
    h2 = hidden.clone().requires_grad_(); w2 = weight.clone().requires_grad_(weight_grad)
    out = chunked_linear_cross_entropy(h1, w1, labels, num_items_in_batch = num_items, chunk_rows = 5)
    ref = _reference(h2, w2, labels, num_items)
    (out * 1.5).backward(); (ref * 1.5).backward()
    tol = dict(atol = 1e-5, rtol = 1e-5) if dtype == torch.float32 else dict(atol = 2e-2, rtol = 2e-2)
    torch.testing.assert_close(out.float(), ref.float(), **tol)
    torch.testing.assert_close(h1.grad.float(), h2.grad.float(), **tol)
    if weight_grad:
        torch.testing.assert_close(w1.grad.float(), w2.grad.float(), **tol)


def test_chunked_ce_all_ignored_matches_mean_nan():
    from unsloth_zoo.cpu.ops import chunked_linear_cross_entropy
    hidden = torch.randn(1, 4, 8, requires_grad = True)
    weight = torch.randn(10, 8)
    labels = torch.full((1, 4), -100)
    loss = chunked_linear_cross_entropy(hidden, weight, labels)
    assert torch.isnan(loss)
    loss.backward()
    assert torch.equal(hidden.grad, torch.zeros_like(hidden.grad))
    assert chunked_linear_cross_entropy(hidden, weight, labels, num_items_in_batch = 1).item() == 0.0


@pytest.mark.parametrize("amp", [None, torch.bfloat16])
def test_chunked_ce_casts_an_fp32_head_once_under_autocast(amp):
    """The detached head misses autocast's cast cache: it is cast once per call, not twice per chunk."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from unsloth_zoo.cpu.ops import chunked_linear_cross_entropy

    class HeadCasts(TorchDispatchMode):
        count = 0
        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            # Low-precision casts only: CPUs without native bf16 upcast head blocks to fp32 for the hidden gradient.
            if func is torch.ops.aten._to_copy.default and tuple(args[0].shape) in ((97, 16), (16, 97)) \
                    and (kwargs or {}).get("dtype") in (torch.bfloat16, torch.float16):
                HeadCasts.count += 1
            return func(*args, **(kwargs or {}))

    torch.manual_seed(0)
    hidden = torch.randn(3, 11, 16, requires_grad = True)
    weight = (torch.randn(97, 16) * 0.2).requires_grad_()
    labels = torch.randint(0, 97, (3, 11))
    labels[0, :4] = -100
    with HeadCasts(), torch.autocast("cpu", dtype = amp or torch.bfloat16, enabled = amp is not None):
        loss = chunked_linear_cross_entropy(hidden, weight, labels, chunk_rows = 5)
    assert HeadCasts.count == (0 if amp is None else 1)
    loss.backward()
    h = hidden.detach().clone().requires_grad_(); w = weight.detach().clone().requires_grad_()
    with torch.autocast("cpu", dtype = amp or torch.bfloat16, enabled = amp is not None):
        ref = _reference(h, w, labels, None)
    ref.backward()
    tol = dict(atol = 1e-5, rtol = 1e-5) if amp is None else dict(atol = 2e-2, rtol = 2e-2)
    torch.testing.assert_close(loss.float(), ref.float(), **tol)
    torch.testing.assert_close(hidden.grad, h.grad, **tol)
    torch.testing.assert_close(weight.grad, w.grad, **tol)


def test_bf16_policy_override(monkeypatch):
    from unsloth_zoo.cpu import runtime
    runtime.cpu_bf16_supported.cache_clear()
    monkeypatch.setenv("UNSLOTH_CPU_BF16", "0")
    assert runtime.cpu_bf16_supported() is False
    runtime.cpu_bf16_supported.cache_clear()
    monkeypatch.setenv("UNSLOTH_CPU_BF16", "1")
    assert runtime.cpu_bf16_supported() is True
    runtime.cpu_bf16_supported.cache_clear()


def test_bf16_policy_times_bf16_when_cpu_flags_are_unreadable(monkeypatch):
    """Windows has no /proc/cpuinfo: the answer comes from timing bf16 autocast against fp32."""
    from unsloth_zoo.cpu import runtime
    monkeypatch.delenv("UNSLOTH_CPU_BF16", raising = False)
    monkeypatch.setattr(runtime, "cpu_flags", lambda: frozenset())
    for fast in (True, False):
        monkeypatch.setattr(runtime, "_bf16_autocast_is_fast", lambda fast = fast: fast)
        runtime.cpu_bf16_supported.cache_clear()
        assert runtime.cpu_bf16_supported() is fast
    runtime.cpu_bf16_supported.cache_clear()


def test_bnb_cpu_4bit_grads_survive_eval_forward():
    """bitsandbytes repacks Linear4bit weights for its AVX512-BF16 kernel on an eval no-grad forward,
    after which backward is wrong. The CPU loader turns that repacking off; check grads after an eval."""
    from unsloth_zoo.cpu.runtime import cpu_bnb_4bit_supported
    if not cpu_bnb_4bit_supported():
        pytest.skip("no working bitsandbytes CPU 4-bit backend on this host")
    import bitsandbytes as bnb
    from unsloth_zoo.cpu.loader import _disable_bnb_cpu_weight_packing
    torch.manual_seed(0)
    layer = bnb.nn.Linear4bit(256, 128, bias = False, compute_dtype = torch.bfloat16, quant_type = "nf4")
    layer.weight = layer.weight._quantize("cpu")
    model = torch.nn.Sequential(layer)
    assert _disable_bnb_cpu_weight_packing(model) == 1
    dense = bnb.functional.dequantize_4bit(layer.weight.data, layer.weight.quant_state).to(torch.bfloat16)
    model.eval()
    with torch.no_grad():
        model(torch.randn(3, 256, dtype = torch.bfloat16))
    model.train()
    x = torch.randn(8, 256, dtype = torch.bfloat16, requires_grad = True)
    grad = torch.randn(8, 128, dtype = torch.bfloat16)
    (model(x) * grad).sum().backward()
    x_ref = x.detach().clone().requires_grad_()
    ((x_ref @ dense.t()) * grad).sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad, x_ref.grad)


@pytest.fixture
def dtype_policy(monkeypatch):
    """Pin the CPU bf16 / fp16 answers via their env overrides; the cached answers are dropped after."""
    from unsloth_zoo.cpu import runtime

    def pin(bf16, fp16):
        monkeypatch.setenv("UNSLOTH_CPU_BF16", bf16)
        monkeypatch.setenv("UNSLOTH_CPU_FP16", fp16)
        runtime.cpu_bf16_supported.cache_clear()
        runtime.cpu_fp16_supported.cache_clear()
    yield pin
    runtime.cpu_bf16_supported.cache_clear()
    runtime.cpu_fp16_supported.cache_clear()


@pytest.mark.parametrize("bf16, fp16, expected", [
    ("1", "1", (False, True)),   # native bf16 wins: no loss scaling needed
    ("0", "1", (True, False)),   # native fp16 only: fp16 autocast + CPU GradScaler
    ("0", "0", (False, False)),  # neither: fp32
])
def test_fp16_request_picks_the_native_half_precision(dtype_policy, bf16, fp16, expected):
    from types import SimpleNamespace
    from unsloth_zoo.cpu import runtime
    from unsloth_zoo.cpu.trainer import normalize_cpu_training_arguments
    dtype_policy(bf16, fp16)
    args = normalize_cpu_training_arguments(SimpleNamespace(use_cpu = False, fp16 = True, bf16 = False, optim = "adamw_torch"))
    assert (args.fp16, args.bf16) == expected
    assert runtime.cpu_autocast_dtype() == {"1": torch.bfloat16}.get(bf16, torch.float16 if fp16 == "1" else None)


def test_fp16_trainer_gets_cpu_autocast_and_grad_scaler(monkeypatch, tmp_path, dtype_policy):
    """accelerate leaves fp16 on CPU as a silent fp32 run; the CPU backend enables autocast + GradScaler."""
    from unsloth_zoo.cpu.trainer import _patch_cpu_fp16_accelerator, _patch_post_init
    from transformers import Trainer, TrainingArguments
    dtype_policy("0", "1")
    monkeypatch.setattr(Trainer, "create_accelerator_and_postprocess", Trainer.create_accelerator_and_postprocess)
    monkeypatch.setattr(TrainingArguments, "__post_init__", TrainingArguments.__post_init__)
    _patch_cpu_fp16_accelerator(Trainer)
    _patch_post_init(TrainingArguments)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8))
    seen = []
    model[0].register_forward_hook(lambda m, i, o: seen.append(o.dtype))
    args = TrainingArguments(output_dir = str(tmp_path), fp16 = True, report_to = [], max_steps = 1)
    trainer = Trainer(model = model, args = args)
    assert args.fp16 and trainer.accelerator.native_amp
    assert isinstance(trainer.accelerator.scaler, torch.amp.GradScaler)
    prepared = trainer.accelerator.prepare(model)
    prepared(torch.randn(2, 8))
    assert seen == [torch.float16]


@pytest.mark.parametrize("half", ["bf16", "fp16"])
def test_cpu_autocast_does_not_hand_a_no_grad_cast_to_the_grad_pass(monkeypatch, tmp_path, dtype_policy, half):
    """A no_grad forward before the grad forward in one loss (KTO's KL pass) must not leave the grad pass a detached
    low-precision copy of a fp32 weight (a LoRA adapter): torch.autocast caches it for the whole region otherwise."""
    from unsloth_zoo.cpu.trainer import _patch_cpu_autocast_cache, _patch_cpu_fp16_accelerator, _patch_post_init
    from transformers import Trainer, TrainingArguments
    dtype_policy(*(("1", "0") if half == "bf16" else ("0", "1")))
    monkeypatch.setattr(Trainer, "create_accelerator_and_postprocess", Trainer.create_accelerator_and_postprocess)
    monkeypatch.setattr(Trainer, "autocast_smart_context_manager", Trainer.autocast_smart_context_manager)
    monkeypatch.setattr(TrainingArguments, "__post_init__", TrainingArguments.__post_init__)
    _patch_cpu_fp16_accelerator(Trainer)
    _patch_cpu_autocast_cache(Trainer)
    _patch_post_init(TrainingArguments)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8))
    seen = []
    model[0].register_forward_hook(lambda m, i, o: seen.append(o.dtype))
    args = TrainingArguments(output_dir = str(tmp_path), report_to = [], max_steps = 1, **{half: True})
    trainer = Trainer(model = model, args = args)
    assert trainer.accelerator.native_amp
    prepared = trainer.accelerator.prepare(model)
    x = torch.randn(2, 8)
    # The trainer's loss context (transformers 4.x) and accelerate's own autocast (5.x, and every custom loop).
    for context in (trainer.compute_loss_context_manager, trainer.accelerator.autocast):
        model.zero_grad(set_to_none = True)
        seen.clear()
        with context():
            with torch.no_grad():
                prepared(x)
            out = prepared(x)
        assert seen == [{"bf16": torch.bfloat16, "fp16": torch.float16}[half]] * 2  # autocast really ran
        out.float().sum().backward()
        assert model[0].weight.grad is not None, context.__name__


@pytest.mark.parametrize("packing_supported", [False, True])
def test_cpu_training_arguments_turn_off_packing_and_gpu_optimizers(dtype_policy, monkeypatch, packing_supported):
    """Packing / padding_free stay on only where transformers keeps packed examples apart (masking_utils + torch 2.6);
    the trainer then still checks the model itself (test_cpu_train_speed)."""
    from types import SimpleNamespace
    from unsloth_zoo.cpu import trainer
    dtype_policy("0", "0")
    monkeypatch.setattr(trainer, "cpu_packing_supported", lambda: packing_supported)
    args = SimpleNamespace(use_cpu = False, fp16 = True, bf16 = False, optim = "paged_adamw_8bit",
                           packing = True, eval_packing = True, padding_free = True, dataloader_pin_memory = True)
    trainer.normalize_cpu_training_arguments(args)
    assert args.use_cpu and not args.fp16 and args.optim == "adamw_torch_fused" and not args.dataloader_pin_memory
    assert (args.packing, args.eval_packing, args.padding_free) == (packing_supported,) * 3


@pytest.mark.parametrize("set_after_config", [False, True])
def test_activation_offloading_request_still_trains_on_cpu(monkeypatch, tmp_path, set_after_config):
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer
    from trl import SFTConfig, SFTTrainer
    from unsloth_zoo.cpu.trainer import _patch_cpu_fp16_accelerator, _patch_post_init
    from _tiny_qwen3 import tiny_snapshot
    if torch.cuda.is_available():
        pytest.skip(reason = "the offloader only fails without an accelerator")
    path = tiny_snapshot()
    model = AutoModelForCausalLM.from_pretrained(path, dtype = torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(path)
    monkeypatch.setattr(SFTConfig, "__post_init__", SFTConfig.__post_init__)
    monkeypatch.setattr(Trainer, "create_accelerator_and_postprocess", Trainer.create_accelerator_and_postprocess)
    _patch_post_init(SFTConfig)
    _patch_cpu_fp16_accelerator(Trainer)
    args = SFTConfig(output_dir = str(tmp_path), activation_offloading = not set_after_config,
                     per_device_train_batch_size = 2, max_steps = 1, report_to = "none", save_strategy = "no",
                     optim = "sgd", learning_rate = 0.1)
    assert args.activation_offloading is False and args.use_cpu
    if set_after_config:
        args.activation_offloading = True
    dataset = Dataset.from_dict({"text": [f"hello world number {i}" for i in range(4)]})
    trainer = SFTTrainer(model = model, args = args, train_dataset = dataset, processing_class = tokenizer)
    assert trainer.args.activation_offloading is False
    trainer.train()
    assert trainer.state.global_step == 1


@pytest.mark.parametrize("torch_version, expected", [("2.13.0+cpu", "adamw_torch_fused"), ("2.3.1", "adamw_torch")])
@pytest.mark.parametrize("optim", ["adamw_torch", "adamw_torch_fused", "adamw_8bit", "paged_adamw_32bit"])
def test_cpu_training_uses_the_fused_adamw_where_torch_has_it(monkeypatch, optim, torch_version, expected):
    """transformers defaults to adamw_torch_fused from torch 2.8; torch has fused AdamW on CPU from 2.4."""
    from types import SimpleNamespace
    from unsloth_zoo.cpu import trainer
    monkeypatch.setattr(trainer.torch, "__version__", torch_version)
    trainer._cpu_adamw.cache_clear()
    try:
        args = trainer.normalize_cpu_training_arguments(SimpleNamespace(use_cpu = True, fp16 = False, bf16 = False, optim = optim))
        assert args.optim == expected
        args = trainer.normalize_cpu_training_arguments(SimpleNamespace(use_cpu = True, fp16 = False, bf16 = False, optim = "sgd"))
        assert args.optim == "sgd"
    finally:
        trainer._cpu_adamw.cache_clear()


@pytest.mark.parametrize("optim", ["adamw_8bit", "adamw_bnb_8bit"])
def test_cpu_training_keeps_bnb_8bit_adamw_when_asked(monkeypatch, optim):
    from types import SimpleNamespace
    from unsloth_zoo.cpu import trainer

    def make(name):
        return SimpleNamespace(use_cpu = True, fp16 = False, bf16 = False, optim = name)

    monkeypatch.setattr(trainer, "_cpu_8bit_adamw_works", lambda: True)
    monkeypatch.delenv("UNSLOTH_CPU_8BIT_OPTIMIZER", raising = False)
    assert trainer.normalize_cpu_training_arguments(make(optim)).optim == trainer._cpu_adamw()
    monkeypatch.setenv("UNSLOTH_CPU_8BIT_OPTIMIZER", "1")
    assert trainer.normalize_cpu_training_arguments(make(optim)).optim == optim
    assert trainer.normalize_cpu_training_arguments(make("paged_adamw_8bit")).optim == trainer._cpu_adamw()
    monkeypatch.setattr(trainer, "_cpu_8bit_adamw_works", lambda: False)
    assert trainer.normalize_cpu_training_arguments(make(optim)).optim == trainer._cpu_adamw()


def test_cpu_training_keeps_torchao_8bit_adamw_when_asked(monkeypatch):
    from types import SimpleNamespace
    from unsloth_zoo.cpu import trainer

    def make(name):
        return SimpleNamespace(use_cpu = True, fp16 = False, bf16 = False, optim = name)

    monkeypatch.setattr(trainer, "_cpu_torchao_8bit_adamw_works", lambda: True, raising = False)
    monkeypatch.setattr(trainer, "_cpu_8bit_adamw_works", lambda: False)
    monkeypatch.delenv("UNSLOTH_CPU_8BIT_OPTIMIZER", raising = False)
    assert trainer.normalize_cpu_training_arguments(make("adamw_torch_8bit")).optim == trainer._cpu_adamw()
    monkeypatch.setenv("UNSLOTH_CPU_8BIT_OPTIMIZER", "1")
    assert trainer.normalize_cpu_training_arguments(make("adamw_torch_8bit")).optim == "adamw_torch_8bit"
    # The torchao probe does not unlock the bitsandbytes or paged names.
    for name in ("adamw_8bit", "adamw_bnb_8bit", "paged_adamw_8bit"):
        assert trainer.normalize_cpu_training_arguments(make(name)).optim == trainer._cpu_adamw()
    monkeypatch.setattr(trainer, "_cpu_torchao_8bit_adamw_works", lambda: False)
    assert trainer.normalize_cpu_training_arguments(make("adamw_torch_8bit")).optim == trainer._cpu_adamw()


def test_cpu_torchao_8bit_adamw_probe(monkeypatch):
    import sys
    from unsloth_zoo.cpu import trainer
    trainer._cpu_torchao_8bit_adamw_works.cache_clear()
    try:
        try:
            import torchao.optim  # noqa: F401
            expected = True
        except Exception:
            expected = False
        if expected:
            assert trainer._cpu_torchao_8bit_adamw_works() is True
        trainer._cpu_torchao_8bit_adamw_works.cache_clear()
        monkeypatch.setitem(sys.modules, "torchao", None)
        monkeypatch.setitem(sys.modules, "torchao.optim", None)
        monkeypatch.setitem(sys.modules, "torchao.prototype.low_bit_optim", None)
        assert trainer._cpu_torchao_8bit_adamw_works() is False
    finally:
        trainer._cpu_torchao_8bit_adamw_works.cache_clear()


def test_cpu_8bit_adamw_probe(monkeypatch):
    import sys
    from packaging.version import Version
    from unsloth_zoo.cpu import trainer
    trainer._cpu_8bit_adamw_works.cache_clear()
    try:
        try:
            import bitsandbytes
            expected = Version(bitsandbytes.__version__) >= Version("0.50.0")
        except Exception:
            expected = False
        if expected:
            assert trainer._cpu_8bit_adamw_works() is True
        trainer._cpu_8bit_adamw_works.cache_clear()
        monkeypatch.setitem(sys.modules, "bitsandbytes", None)
        assert trainer._cpu_8bit_adamw_works() is False
    finally:
        trainer._cpu_8bit_adamw_works.cache_clear()


def test_moe_models_keep_their_own_loss():
    from types import SimpleNamespace
    from unsloth_zoo.cpu.ops import _plain_lm_head

    class Model(torch.nn.Module):
        base_model_prefix = "model"

        def __init__(self, config):
            super().__init__()
            self.config = config
            self.model = torch.nn.Linear(4, 4)
            self.lm_head = torch.nn.Linear(4, 10, bias = False)

        def get_output_embeddings(self):
            return self.lm_head

    assert _plain_lm_head(Model(SimpleNamespace(model_type = "llama")))
    assert not _plain_lm_head(Model(SimpleNamespace(model_type = "llama", num_experts = 8)))
    assert not _plain_lm_head(Model(SimpleNamespace(model_type = "xlstm")))


def test_cpu_backend_installs_the_datasets_path_guard():
    folder = pytest.importorskip("datasets.packaged_modules.folder_based_builder.folder_based_builder")
    from unsloth_zoo.cpu.runtime import apply_cpu_security_patches
    applied = apply_cpu_security_patches()
    # The datasets guard runs first; other device-independent guards (deepseek_v41) follow it.
    assert applied[0] == "patch_datasets_folder_metadata_file_name", applied
    assert len(applied) == len(set(applied)), applied
    assert getattr(folder.FolderBasedBuilder._read_metadata, "_unsloth_file_name_guard", False)
    assert apply_cpu_security_patches() == applied  # idempotent


def test_generate_accepts_a_batch_encoding_as_input_ids():
    """Notebook inference cells pass apply_chat_template(..., return_tensors = "pt") as input_ids."""
    from transformers import BatchEncoding
    from unsloth_zoo.cpu.loader import _unpack_encoding_generate
    seen = {}
    wrapped = _unpack_encoding_generate(lambda self, **kwargs: seen.update(kwargs, owner = self) or "out")
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.ones_like(ids)
    assert wrapped("model", input_ids = BatchEncoding({"input_ids": ids, "attention_mask": mask}), max_new_tokens = 4) == "out"
    assert seen["input_ids"] is ids and seen["attention_mask"] is mask and seen["max_new_tokens"] == 4
    assert seen["owner"] == "model"
    wrapped("model", input_ids = ids)
    assert seen["input_ids"] is ids


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                         num_attention_heads = 4, num_key_value_heads = 4, max_position_embeddings = 32,
                         tie_word_embeddings = False)
    return LlamaForCausalLM(config)


def test_deepcopied_models_run_their_own_weights():
    """TRL reference models and merged copies are deepcopies; the patched forward and generate must
    run the copy, not the model they were copied from."""
    import copy
    from unsloth_zoo.cpu.loader import FastCPUModel
    from unsloth_zoo.cpu.ops import patch_chunked_causal_lm_loss
    model = _tiny_llama()
    assert patch_chunked_causal_lm_loss(model)
    FastCPUModel._attach(model)
    clone = copy.deepcopy(model)
    with torch.no_grad():
        clone.lm_head.weight.zero_()
    ids = torch.tensor([[1, 2, 3, 4]])
    uniform = math.log(64)  # zero head -> uniform logits over the vocab
    with torch.no_grad():
        assert abs(clone(input_ids = ids, labels = ids).loss.item() - uniform) < 1e-5
        assert abs(model(input_ids = ids, labels = ids).loss.item() - uniform) > 1e-3
    assert clone.generate.__self__ is clone and model.generate.__self__ is model


def test_for_training_turns_the_kv_cache_back_off():
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = _tiny_llama()
    FastCPUModel.for_inference(model)
    assert model.config.use_cache is True and not model.training
    FastCPUModel.for_training(model)
    assert model.config.use_cache is False and model.training


def test_push_to_hub_merged_forwards_branch_and_pr_options():
    from types import SimpleNamespace
    from unsloth_zoo.cpu.loader import push_to_hub_merged
    calls = []
    model = SimpleNamespace(push_to_hub = lambda repo, **kw: calls.append(("model", repo, kw)))
    tokenizer = SimpleNamespace(push_to_hub = lambda repo, **kw: calls.append(("tokenizer", repo, kw)))
    push_to_hub_merged(model, "user/repo", tokenizer, save_method = "lora", token = "t",
                       revision = "dev", create_pr = True, commit_message = "m", max_shard_size = "1GB")
    for _, repo, kw in calls:
        assert repo == "user/repo"
        assert kw == {"token": "t", "private": None, "revision": "dev", "create_pr": True, "commit_message": "m"}
    assert [c[0] for c in calls] == ["model", "tokenizer"]


def test_lora_targets_include_fused_projections():
    """Phi-3 fuses Q/K/V and gate/up; a Llama-style target list must not leave them frozen."""
    from transformers import Phi3Config, Phi3ForCausalLM
    from unsloth_zoo.cpu.loader import FastCPUModel
    config = Phi3Config(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                        num_attention_heads = 4, num_key_value_heads = 4, max_position_embeddings = 32,
                        pad_token_id = 0)
    for targets in (None, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]):
        peft_model = FastCPUModel.get_peft_model(Phi3ForCausalLM(config), r = 4, target_modules = targets,
                                                 use_gradient_checkpointing = False)
        lora = {name.split(".lora_A")[0].rsplit(".", 1)[-1] for name, _ in peft_model.named_parameters() if ".lora_A" in name}
        assert lora == {"qkv_proj", "o_proj", "gate_up_proj", "down_proj"}


def test_inference_mode_left_pads_and_training_right_pads():
    from types import SimpleNamespace
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = _tiny_llama()
    model._saved_temp_tokenizer = SimpleNamespace(padding_side = "right")
    FastCPUModel.for_inference(model)
    assert model._saved_temp_tokenizer.padding_side == "left"
    FastCPUModel.for_training(model)
    assert model._saved_temp_tokenizer.padding_side == "right"


def test_chunked_sft_step_keeps_token_count():
    from types import SimpleNamespace
    from unsloth_zoo.cpu.trainer import _count_sft_tokens
    trainer = SimpleNamespace(_metrics = {"train": {}, "eval": {}}, _total_train_tokens = 5,
                              accelerator = SimpleNamespace(gather_for_metrics = lambda t: t))
    model = torch.nn.Linear(2, 2).train()
    _count_sft_tokens(trainer, model, {"attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1]])})
    assert trainer._total_train_tokens == 10 and trainer._metrics["train"]["num_tokens"] == [10]


def test_packed_sft_step_counts_every_ranks_tokens():
    """Padding-free rows carry position_ids, no attention_mask: the count is gathered over ranks as TRL does it."""
    from types import SimpleNamespace
    from unsloth_zoo.cpu.trainer import _count_sft_tokens
    gathered = []

    def gather(tensor):  # two ranks with the same packed row length
        gathered.append(tensor)
        return torch.stack([tensor, tensor])

    trainer = SimpleNamespace(_metrics = {"train": {}, "eval": {}}, _total_train_tokens = 0,
                              accelerator = SimpleNamespace(gather_for_metrics = gather))
    model = torch.nn.Linear(2, 2).train()
    _count_sft_tokens(trainer, model, {"position_ids": torch.tensor([[0, 1, 2, 0, 1, 0, 1, 2, 3]])})
    assert len(gathered) == 1
    assert trainer._total_train_tokens == 18 and trainer._metrics["train"]["num_tokens"] == [18]
    _count_sft_tokens(trainer, model, {"position_ids": torch.arange(9).expand(3, 1, 9)})  # mrope ids
    assert trainer._total_train_tokens == 36
    positions = torch.tensor([[0, 1, 0, 1, 2], [0, 1, 2, 0, 1]])
    _count_sft_tokens(trainer, model, {"position_ids": positions})
    assert gathered[-1].item() == 10
    assert trainer._total_train_tokens == 56 and trainer._metrics["train"]["num_tokens"] == [56]
    _count_sft_tokens(trainer, model, {"position_ids": positions.expand(3, 2, 5)})
    assert gathered[-1].item() == 10
    assert trainer._total_train_tokens == 76


def _sft_trainer_stub(model, loss_type = "nll", accepts = False, **extra):
    from types import SimpleNamespace
    trainer = SimpleNamespace(model = model, args = SimpleNamespace(loss_type = loss_type),
                              model_accepts_loss_kwargs = accepts, compute_loss_func = None, label_smoother = None)
    for key, value in extra.items():
        setattr(trainer, key, value)
    return trainer


def test_sft_loss_counts_items_for_a_mean_loss_model():
    """Gemma 4 / Qwen-VL declare accepts_loss_kwargs = False (their forward loss is a micro-batch mean), but the CPU
    SFT loss (chunked CE forward, or TRL's fused head in compute_loss) divides by num_items_in_batch itself: without
    the count, gradient accumulation and data parallel averaged per micro-batch means (rows weighted unevenly)."""
    import trl.trainer.utils as trl_utils
    from unsloth_zoo.cpu.trainer import _count_items_for_sft_loss

    fused_head = hasattr(trl_utils, "add_fused_lm_head")
    plain = torch.nn.Linear(2, 2)
    trainer = _sft_trainer_stub(plain)
    assert _count_items_for_sft_loss(trainer) is fused_head
    assert trainer.model_accepts_loss_kwargs is fused_head

    chunked = torch.nn.Linear(2, 2)
    chunked._unsloth_cpu_chunked_ce = True
    trainer = _sft_trainer_stub(chunked)
    assert _count_items_for_sft_loss(trainer) is True and trainer.model_accepts_loss_kwargs is True


@pytest.mark.parametrize("extra", [
    {"accepts": True},
    {"loss_type": "dft", "compute_loss_func": lambda *a, **k: None},
    {"label_smoother": object()},
    {"loss_type": "chunked_nll"},
])
def test_sft_loss_leaves_other_losses_alone(extra):
    """A custom compute_loss_func, label smoothing (full logits, the model's own mean) or a loss TRL does not divide
    by the count keep the model's flag; a model that already takes the count is untouched."""
    from unsloth_zoo.cpu.trainer import _count_items_for_sft_loss
    extra = dict(extra)
    accepts = extra.pop("accepts", False)
    loss_type = extra.pop("loss_type", "nll")
    trainer = _sft_trainer_stub(torch.nn.Linear(2, 2), loss_type = loss_type, accepts = accepts, **extra)
    assert _count_items_for_sft_loss(trainer) is False
    assert trainer.model_accepts_loss_kwargs is accepts


def test_chunked_loss_honours_a_custom_ignore_index():
    from unsloth_zoo.cpu.ops import patch_chunked_causal_lm_loss
    model = _tiny_llama()
    assert patch_chunked_causal_lm_loss(model)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    labels = torch.tensor([[1, 2, -1, -1, 5]])
    with torch.no_grad():
        logits = model.lm_head(model.model(input_ids = ids).last_hidden_state)
    expected = F.cross_entropy(logits[0, :-1], labels[0, 1:], ignore_index = -1)
    model._unsloth_cpu_chunked_ce_active = True
    loss = model(input_ids = ids, labels = labels, ignore_index = -1).loss
    torch.testing.assert_close(loss, expected, rtol = 1e-5, atol = 1e-5)


def test_tokenizer_name_loads_the_tokenizer_not_the_model(monkeypatch):
    import transformers
    from types import SimpleNamespace
    from unsloth_zoo.cpu.loader import FastCPUModel
    seen = {}

    def fake_model(name, **kwargs):
        seen["model"] = (name, kwargs)
        return _tiny_llama()

    def fake_tokenizer(name, **kwargs):
        seen["tokenizer"] = name
        return SimpleNamespace(pad_token = "<pad>", pad_token_id = 0, eos_token = "</s>", padding_side = "right")

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_model)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_tokenizer)
    FastCPUModel.from_pretrained("some/model", tokenizer_name = "some/tokenizer", load_in_4bit = False)
    assert seen["tokenizer"] == "some/tokenizer"
    assert seen["model"][0] == "some/model" and "tokenizer_name" not in seen["model"][1]


def test_kv_cache_is_off_for_training_without_checkpointing():
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = _tiny_llama()
    model.config.use_cache = True
    FastCPUModel._prepare(model, use_gradient_checkpointing = False)
    assert model.config.use_cache is False


@pytest.mark.parametrize("targets, expected, saved", [
    (None, ["self_attn.wq_a", "self_attn.wo_a", "mlp.up"], None),
    (["q_proj", "o_proj", "lm_head"], ["self_attn.wq_a", "self_attn.wo_a"], ["lm_head"]),
    ("all-linear", ["self_attn.wq_a", "self_attn.wo_a", "mlp.up"], None),
])
def test_lora_targets_go_through_the_models_own_remap(targets, expected, saved):
    """A model naming its projections differently (Unsloth's native DeepSeek-V4.1) exposes unsloth_lora_target_modules;
    the CPU get_peft_model must use it as the GPU path does, else q/k/v/o and None miss its real Linears."""
    import torch.nn as nn
    from unsloth_zoo.cpu.loader import FastCPUModel
    import peft
    captured = {}
    real = peft.LoraConfig.__init__

    def spy(self, *args, **kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop")

    calls = []

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq_a, self.wo_a, self.up = nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 8)

        @staticmethod
        def unsloth_lora_target_modules(target_modules, attention = True, mlp = True):
            calls.append((target_modules, attention, mlp))
            table = {"q_proj": ["self_attn.wq_a"], "o_proj": ["self_attn.wo_a"], "up_proj": ["mlp.up"]}
            wanted = ["q_proj", "o_proj", "up_proj"] if target_modules in (None, "all-linear") else target_modules
            return [t for name in wanted for t in table.get(name, [name])]

    peft.LoraConfig.__init__ = spy
    try:
        with pytest.raises(RuntimeError, match = "stop"):
            FastCPUModel.get_peft_model(Model(), r = 4, target_modules = targets, use_gradient_checkpointing = False)
    finally:
        peft.LoraConfig.__init__ = real
    assert captured["target_modules"] == expected
    assert captured["modules_to_save"] == saved
    assert calls and "lm_head" not in (calls[0][0] or [])


def _capture_cpu_lora_config(model, **kwargs):
    from unsloth_zoo.cpu.loader import FastCPUModel
    import peft
    captured = {}
    real = peft.LoraConfig.__init__

    def spy(self, *args, **config):
        captured.update(config)
        raise RuntimeError("stop")

    peft.LoraConfig.__init__ = spy
    try:
        with pytest.raises(RuntimeError, match = "stop"):
            FastCPUModel.get_peft_model(model, r = 4, use_gradient_checkpointing = False, **kwargs)
    finally:
        peft.LoraConfig.__init__ = real
    return captured


def test_lora_remap_that_returns_its_input_keeps_the_embeddings_to_save():
    import torch.nn as nn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8)

        @staticmethod
        def unsloth_lora_target_modules(target_modules, attention = True, mlp = True):
            return target_modules

    captured = _capture_cpu_lora_config(Model(), target_modules = ["q_proj", "embed_tokens", "lm_head"])
    assert captured["target_modules"] == ["q_proj"]
    assert captured["modules_to_save"] == ["embed_tokens", "lm_head"]


def test_lora_remap_is_skipped_when_the_language_layers_are_not_finetuned():
    import torch.nn as nn
    calls = []

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8)

        @staticmethod
        def unsloth_lora_target_modules(target_modules, attention = True, mlp = True):
            calls.append(target_modules)
            return ["remapped"]

    captured = _capture_cpu_lora_config(Model(), target_modules = ["q_proj"], finetune_language_layers = False)
    assert calls == [] and captured["target_modules"] == ["q_proj"]


def test_partial_llama_style_match_falls_back_to_the_peft_default():
    """MPT-like: Wqkv + out_proj + up_proj/down_proj. up/down alone must not become the target set."""
    import torch.nn as nn
    from unsloth_zoo.cpu.loader import FastCPUModel
    import peft
    captured = {}
    real = peft.LoraConfig.__init__

    def spy(self, *args, **kwargs):
        captured["target_modules"] = kwargs.get("target_modules")
        raise RuntimeError("stop")

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.Wqkv, self.out_proj = nn.Linear(8, 24), nn.Linear(8, 8)
            self.up_proj, self.down_proj = nn.Linear(8, 16), nn.Linear(16, 8)

    model = nn.Sequential(Block())
    peft.LoraConfig.__init__ = spy
    try:
        with pytest.raises(RuntimeError, match = "stop"):
            FastCPUModel.get_peft_model(model, r = 4, use_gradient_checkpointing = False)
    finally:
        peft.LoraConfig.__init__ = real
    assert captured["target_modules"] is None


def test_sft_evaluation_keeps_the_stock_loss_and_metrics():
    """Under no_grad the chunked path is off, so TRL's own compute_loss (entropy / accuracy) must run."""
    from types import SimpleNamespace
    from unsloth_zoo.cpu.trainer import _patch_sft_compute_loss

    class FakeSFT:
        def compute_loss(self, model, inputs, return_outputs = False, num_items_in_batch = None, **kwargs):
            return "trl"

    _patch_sft_compute_loss(FakeSFT)
    model = _tiny_llama()
    model._unsloth_cpu_chunked_ce = True
    trainer = FakeSFT()
    trainer.accelerator = SimpleNamespace(unwrap_model = lambda m: m)
    trainer.args = SimpleNamespace(loss_type = "nll")
    with torch.no_grad():
        assert trainer.compute_loss(model, {"input_ids": torch.tensor([[1, 2]])}) == "trl"


def test_gguf_export_drops_the_unrequested_bf16_intermediate(monkeypatch, tmp_path):
    import unsloth_zoo.llama_cpp as llama_cpp
    from unsloth_zoo.cpu import loader
    made = []

    def convert(prefix, merged, model_dtype, quantization_type, converter_location):
        path = f"{prefix}.{quantization_type.upper()}.gguf"
        open(path, "w").close()
        made.append(path)
        return [path], None

    def quantize(src, dst, method, quantizer_location, print_output):
        open(dst, "w").close()

    from types import SimpleNamespace
    monkeypatch.setattr(loader, "_merged_copy", lambda *a: (SimpleNamespace(save_pretrained = lambda d: None), False))
    monkeypatch.setattr(llama_cpp, "install_llama_cpp", lambda print_output = False: ("q", "c"))
    monkeypatch.setattr(llama_cpp, "convert_to_gguf", convert)
    monkeypatch.setattr(llama_cpp, "quantize_gguf", quantize)
    out = loader.save_pretrained_gguf(None, str(tmp_path / "m"), quantization_method = "q4_k_m")
    assert [os.path.basename(p) for p in out] == ["m.Q4_K_M.gguf"]
    assert not os.path.exists(made[0]) and os.path.exists(out[0])
    out = loader.save_pretrained_gguf(None, str(tmp_path / "k"), quantization_method = ["bf16", "q4_k_m"])
    assert sorted(os.path.basename(p) for p in out) == ["k.BF16.gguf", "k.Q4_K_M.gguf"]
    assert all(os.path.exists(p) for p in out)


def test_for_training_switches_gradient_checkpointing_only_when_asked():
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = _tiny_llama()
    FastCPUModel.for_training(model)
    assert not model.is_gradient_checkpointing
    FastCPUModel.for_training(model, use_gradient_checkpointing = True)
    assert model.is_gradient_checkpointing
    FastCPUModel.for_training(model)
    assert model.is_gradient_checkpointing
    FastCPUModel.for_training(model, use_gradient_checkpointing = False)
    assert not model.is_gradient_checkpointing


def test_for_training_and_get_peft_model_keep_every_n_layers():
    import inspect
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedModel
    from unsloth_zoo.cpu.loader import FastCPUModel
    if "every_n_layers" not in inspect.signature(PreTrainedModel.gradient_checkpointing_enable).parameters:
        pytest.skip("every_n_layers is a gradient_checkpointing_enable argument from transformers 5.17")
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64,
                                         num_hidden_layers = 4, num_attention_heads = 4, num_key_value_heads = 4,
                                         max_position_embeddings = 32))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False}, every_n_layers = 2)
    flags = lambda: [layer.gradient_checkpointing for layer in model.model.layers]  # noqa: E731
    assert flags() == [True, False, True, False]
    FastCPUModel.for_training(model, use_gradient_checkpointing = True)
    assert flags() == [True, False, True, False]
    FastCPUModel._prepare(model, "unsloth")
    assert flags() == [True, False, True, False]
    FastCPUModel.for_training(model, use_gradient_checkpointing = False)
    assert not model.is_gradient_checkpointing
    FastCPUModel.for_training(model, use_gradient_checkpointing = True)
    assert flags() == [True, True, True, True]


def test_for_training_and_get_peft_model_switch_reentrant_checkpointing():
    # transformers < 5 defaults to reentrant, which fails backward when LoRA inputs do not require grad.
    from transformers import LlamaConfig, LlamaForCausalLM
    from unsloth_zoo.cpu.loader import FastCPUModel
    def reentrant():
        return [
            m._gradient_checkpointing_func.keywords.get("use_reentrant")
            for m in model.modules() if "_gradient_checkpointing_func" in m.__dict__
        ]
    for step in ("for_training", "prepare"):
        torch.manual_seed(0)
        model = LlamaForCausalLM(LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64,
                                             num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 4,
                                             max_position_embeddings = 32))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
        assert set(reentrant()) == {True}
        if step == "for_training":
            FastCPUModel.for_training(model, use_gradient_checkpointing = True)
        else:
            FastCPUModel._prepare(model, "unsloth")
        assert set(reentrant()) == {False}, step


def test_zero_item_batch_gives_zero_gradients_not_nan():
    from unsloth_zoo.cpu.ops import chunked_linear_cross_entropy
    hidden = torch.randn(2, 4, 8, requires_grad = True)
    weight = torch.randn(16, 8)
    labels = torch.full((2, 4), -100)
    loss = chunked_linear_cross_entropy(hidden, weight, labels, num_items_in_batch = torch.tensor(0))
    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(hidden.grad, torch.zeros_like(hidden.grad))


@pytest.mark.parametrize("accelerator, expected", [("mps", "cpu"), ("hpu", None)])
def test_unsupported_active_accelerator_keeps_its_error(monkeypatch, accelerator, expected):
    dt = _device_type_module()
    for key in ("UNSLOTH_DISABLE_CPU_FALLBACK", "UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_CPU", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(dt, "_IS_MLX", False)
    # On Apple Silicon with MLX the module never imported torch; give the non-MLX path its global.
    monkeypatch.setattr(dt, "torch", torch, raising = False)
    monkeypatch.setattr(dt, "_GPU_INIT_SKIPPED", False)
    monkeypatch.setattr(dt.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(dt.torch.xpu, "is_available", lambda: False)
    monkeypatch.setattr(dt, "npu_is_available", lambda: False)
    monkeypatch.setattr(dt.torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(dt.torch.accelerator, "current_accelerator", lambda: accelerator)
    monkeypatch.setattr(dt, "cpu_backend_allowed", lambda: True)
    monkeypatch.setattr(dt, "_amd_installation_hint", lambda: None)
    if expected is None:
        with pytest.raises(NotImplementedError):
            dt.get_device_type.__wrapped__()
    else:
        assert dt.get_device_type.__wrapped__() == expected


def test_gguf_push_to_hub_is_refused_before_the_merge(monkeypatch, tmp_path):
    from unsloth_zoo.cpu import loader
    merged = []
    monkeypatch.setattr(loader, "_save_merged", lambda *a, **k: merged.append(1))
    with pytest.raises(NotImplementedError, match = "push_to_hub"):
        loader.save_pretrained_gguf(None, str(tmp_path / "user" / "m"), push_to_hub = True, token = "tok")
    assert merged == [] and not (tmp_path / "user").exists()


def test_merged_push_to_hub_uploads_instead_of_saving_locally(monkeypatch, tmp_path):
    from unsloth_zoo.cpu import loader
    pushed = []
    monkeypatch.setattr(loader, "push_to_hub_merged", lambda *a, **k: pushed.append((a, k)) or a[1])
    monkeypatch.setattr(loader, "_save_merged", lambda *a, **k: pytest.fail("saved locally"))
    repo = str(tmp_path / "user" / "m")
    assert loader.save_pretrained_merged("model", repo, "tok", push_to_hub = True, token = "t", private = True) == repo
    assert pushed == [(("model", repo, "tok", "merged_16bit"), {"token": "t", "private": True})]
    assert not (tmp_path / "user").exists()


@pytest.mark.parametrize("dtype, expected", [(None, "merged_16bit"), (torch.float32, "merged_float32"), ("float32", "merged_float32")])
def test_merged_push_to_hub_honours_dtype(monkeypatch, tmp_path, dtype, expected):
    from types import SimpleNamespace
    from unsloth_zoo.cpu import loader
    calls = []
    monkeypatch.setattr(loader, "_refuse_public_repo_for_private_push", lambda *a: None)
    pushed = SimpleNamespace(push_to_hub = lambda repo, **kw: calls.append(("push", repo, kw["token"])))
    monkeypatch.setattr(loader, "_merged_copy", lambda model, method: (calls.append(("merge", method)), (pushed, False))[1])
    monkeypatch.setattr(loader, "_save_merged", lambda *a, **k: pytest.fail("saved locally"))
    repo = str(tmp_path / "user" / "m")
    loader.save_pretrained_merged("model", repo, None, push_to_hub = True, token = "t", dtype = dtype, maximum_memory_usage = 0.5)
    assert calls == [("merge", expected), ("push", repo, "t")]


def test_create_pr_puts_the_tokenizer_in_the_model_pr():
    from types import SimpleNamespace
    from unsloth_zoo.cpu.loader import push_to_hub_merged
    calls = []
    model = SimpleNamespace(push_to_hub = lambda repo, **kw: calls.append(("model", kw)) or SimpleNamespace(pr_revision = "refs/pr/7"))
    tokenizer = SimpleNamespace(push_to_hub = lambda repo, **kw: calls.append(("tokenizer", kw)))
    push_to_hub_merged(model, "user/repo", tokenizer, save_method = "lora", create_pr = True)
    assert calls[0][1]["create_pr"] is True
    assert calls[1][1]["create_pr"] is False and calls[1][1]["revision"] == "refs/pr/7"


@pytest.mark.parametrize("save_method", ["lora", "merged_16bit"])
def test_saved_and_pushed_tokenizers_pad_left_and_training_keeps_right(monkeypatch, tmp_path, save_method):
    from types import SimpleNamespace
    from unsloth_zoo.cpu import loader
    seen = []
    tokenizer = SimpleNamespace(padding_side = "right")
    tokenizer.save_pretrained = lambda directory: seen.append(tokenizer.padding_side)
    tokenizer.push_to_hub = lambda repo, **kw: seen.append(tokenizer.padding_side)
    model = SimpleNamespace(save_pretrained = lambda *a, **k: None, push_to_hub = lambda repo, **kw: None)
    monkeypatch.setattr(loader, "_save_merged", lambda *a, **k: None)
    loader.save_pretrained_merged(model, str(tmp_path), tokenizer, save_method = save_method)
    loader.push_to_hub_merged(model, "user/repo", tokenizer, save_method = "lora")
    assert seen == ["left", "left"]
    assert tokenizer.padding_side == "right"
    for other in (dict(can_generate = lambda: False), dict(config = SimpleNamespace(is_encoder_decoder = True))):
        seen.clear()
        vars(model).pop("can_generate", None)
        vars(model).update(other)
        loader.save_pretrained_merged(model, str(tmp_path), tokenizer, save_method = save_method)
        loader.push_to_hub_merged(model, "user/repo", tokenizer, save_method = "lora")
        assert seen == ["right", "right"], other


def test_repo_code_model_with_its_own_generate_saves_left_padded(tmp_path):
    import torch
    from types import SimpleNamespace
    from peft import LoraConfig, get_peft_model
    from transformers import PretrainedConfig, PreTrainedModel
    from unsloth_zoo.cpu import loader

    class NoGenerate(PreTrainedModel):
        config_class = PretrainedConfig

        def __init__(self, config):
            super().__init__(config)
            self.proj = torch.nn.Linear(4, 4)

    class OwnGenerate(NoGenerate):
        def generate(self, *args, **kwargs):
            pass

    for cls, side in ((OwnGenerate, "left"), (NoGenerate, "right")):
        for lora in (False, True):
            seen = []
            tokenizer = SimpleNamespace(padding_side = "right")
            tokenizer.save_pretrained = lambda directory: seen.append(tokenizer.padding_side)
            model = cls(PretrainedConfig())
            assert not model.can_generate()
            if lora:
                model = get_peft_model(model, LoraConfig(target_modules = ["proj"]))
            with loader._left_padding_side(tokenizer, model):
                tokenizer.save_pretrained(str(tmp_path))
            assert seen == [side], (cls.__name__, lora)
            assert tokenizer.padding_side == "right"


def test_gguf_imatrix_quants_fail_before_the_merge(monkeypatch, tmp_path):
    from unsloth_zoo.cpu import loader
    merged = []
    monkeypatch.setattr(loader, "save_pretrained_merged", lambda *a, **k: merged.append(1))
    with pytest.raises(NotImplementedError, match = "importance matrix"):
        loader.save_pretrained_gguf(None, str(tmp_path / "m"), quantization_method = "iq2_xxs")
    assert merged == []


def _stub_gguf_export(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unsloth_zoo import llama_cpp
    from unsloth_zoo.cpu import loader
    calls = []
    monkeypatch.setattr(loader, "_save_merged", lambda *a, **k: calls.append("merge"))
    monkeypatch.setattr(llama_cpp, "install_llama_cpp", lambda **k: ("quantize", "convert"))
    monkeypatch.setattr(llama_cpp, "convert_to_gguf", lambda *a, **k: ([str(tmp_path / "m.BF16.gguf")], None))

    def quantize(src, dst, method, imatrix = None, **k):
        # The imatrix is a temporary copy, gone after the export: read it while llama-quantize would.
        calls.append(("quantize", method, imatrix and (os.path.basename(imatrix), open(imatrix, "rb").read())))
    monkeypatch.setattr(llama_cpp, "quantize_gguf", quantize)
    model = SimpleNamespace(_unsloth_trust_remote_code = True, config = SimpleNamespace(_name_or_path = "org/Qwen3-0.6B-bnb-4bit"))
    return loader, model, calls


@pytest.mark.parametrize("method", ["gguf", "merged_16bit", "lora"])
def test_cpu_sentencepiece_save_and_reload(monkeypatch, tmp_path, method):
    import json
    from pathlib import Path
    from transformers import PreTrainedTokenizerFast
    from unsloth_zoo import llama_cpp

    loader, model, _ = _stub_gguf_export(monkeypatch, tmp_path)
    model.save_pretrained = lambda path: None
    cached = tmp_path / "tokenizer.model"
    cached.write_bytes(b"sentencepiece")

    def download(repo_id, filename, **kwargs):
        assert (repo_id, filename) == ("org/tokenizer", "tokenizer.model")
        return str(cached)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    tokenizer = _cpu_sft_tokenizer()
    tokenizer.name_or_path = "org/tokenizer"
    tokenizer.add_tokens(["<start_of_turn>"], special_tokens = True)
    index = str(tokenizer.convert_tokens_to_ids("<start_of_turn>"))

    def check(path):
        assert (path / "tokenizer.model").read_bytes() == b"sentencepiece"
        token = json.loads((path / "tokenizer_config.json").read_text())["added_tokens_decoder"][index]
        assert token["content"] == "<start_of_turn>" and token["special"] is True

    if method != "gguf":
        local = tmp_path / "local"
        loader.save_pretrained_merged(model, local, tokenizer, save_method = method)
        check(local)
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(local))
        monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **kw: pytest.fail("local reload went online"))

    def convert(output, merged, **kwargs):
        check(Path(merged))
        return [output + ".Q8_0.gguf"], None

    monkeypatch.setattr(llama_cpp, "convert_to_gguf", convert)
    loader.save_pretrained_gguf(model, str(tmp_path / "out"), tokenizer)


def _byte_fallback_tokenizer(name_or_path, byte_fallback = True):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.BPE(vocab = {"<unk>": 0, "a": 1}, merges = [], unk_token = "<unk>", byte_fallback = byte_fallback))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend, unk_token = "<unk>")
    tokenizer.name_or_path = str(name_or_path)
    return tokenizer


@pytest.mark.parametrize("name", ["adapter", ""])
@pytest.mark.parametrize("byte_fallback", [True, False])
def test_cpu_sentencepiece_falls_back_to_the_base_model(monkeypatch, tmp_path, name, byte_fallback):
    loader, model, _ = _stub_gguf_export(monkeypatch, tmp_path)
    base, adapter, out = tmp_path / "base" / "sub", tmp_path / "adapter", tmp_path / "out"
    base.mkdir(parents = True)
    adapter.mkdir()
    (base / "tokenizer.model").write_bytes(b"base")
    model._unsloth_tokenizer_base_source = (str(base.parent), {"subfolder": "sub"})
    loader.save_pretrained_merged(model, out, _byte_fallback_tokenizer(adapter if name else "", byte_fallback))
    assert (out / "tokenizer.model").is_file() is byte_fallback


def _sentencepiece_pair(folder, words):
    """A real tokenizer.model in `folder` and the fast tokenizer holding the same vocabulary."""
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import import_protobuf

    proto = import_protobuf().ModelProto()
    vocab = {word: i for i, word in enumerate(["<unk>", *words])}
    for word in vocab:
        proto.pieces.add(piece = word, score = 0.0)
    folder.mkdir()
    (folder / "tokenizer.model").write_bytes(proto.SerializeToString())
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.BPE(vocab = vocab, merges = [], unk_token = "<unk>", byte_fallback = True)))
    tokenizer.name_or_path = str(folder)
    return proto.SerializeToString(), tokenizer


def test_cpu_sentencepiece_reused_folder_and_foreign_base(monkeypatch, tmp_path):
    from huggingface_hub.errors import LocalEntryNotFoundError

    loader, model, _ = _stub_gguf_export(monkeypatch, tmp_path)
    first, first_tokenizer = _sentencepiece_pair(tmp_path / "first", ["a", "b", "c"])
    second, second_tokenizer = _sentencepiece_pair(tmp_path / "second", ["b", "a", "c"])
    out = tmp_path / "out"
    saved = lambda: (out / "tokenizer.model").read_bytes() if (out / "tokenizer.model").is_file() else None

    loader.save_pretrained_merged(model, out, first_tokenizer)
    assert saved() == first
    loader.save_pretrained_merged(model, out, second_tokenizer)
    assert saved() == second
    second_tokenizer.name_or_path = ""
    loader.save_pretrained_merged(model, out, second_tokenizer)
    assert saved() == second
    model._unsloth_tokenizer_base_source = (str(tmp_path / "second"), {})
    first_tokenizer.name_or_path = ""
    loader.save_pretrained_merged(model, out, first_tokenizer)
    assert saved() is None
    first_tokenizer.name_or_path = str(tmp_path / "second")
    loader.save_pretrained_merged(model, out, first_tokenizer)
    assert saved() is None

    def offline(*args, **kwargs):
        raise LocalEntryNotFoundError("offline")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", offline)
    (out / "tokenizer.model").write_bytes(second)
    first_tokenizer.name_or_path = "org/first"
    loader.save_pretrained_merged(model, out, first_tokenizer)
    assert saved() is None
    model._unsloth_tokenizer_base_source = (str(tmp_path / "first"), {})
    loader.save_pretrained_merged(model, out, first_tokenizer)
    assert saved() == first


def test_cpu_sentencepiece_base_must_cover_an_extended_vocabulary(monkeypatch, tmp_path):
    loader, model, _ = _stub_gguf_export(monkeypatch, tmp_path)
    base, tokenizer = _sentencepiece_pair(tmp_path / "base", ["a", "b"])
    _, extended = _sentencepiece_pair(tmp_path / "extended", ["a", "b", "c"])
    model._unsloth_tokenizer_base_source = (str(tmp_path / "base"), {})
    tokenizer.name_or_path = extended.name_or_path = ""
    tokenizer.add_tokens(["<added>"], special_tokens = True)
    loader.save_pretrained_merged(model, tmp_path / "one", tokenizer)
    assert (tmp_path / "one" / "tokenizer.model").read_bytes() == base
    loader.save_pretrained_merged(model, tmp_path / "two", extended)
    assert not (tmp_path / "two" / "tokenizer.model").exists()


def test_cpu_sentencepiece_link_out_of_the_source_is_not_copied(monkeypatch, tmp_path):
    loader, model, _ = _stub_gguf_export(monkeypatch, tmp_path)
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    (tmp_path / "secret").write_bytes(b"secret")
    try:
        (source / "tokenizer.model").symlink_to(tmp_path / "secret")
    except OSError:
        pytest.skip("symlinks need a privilege here")
    loader.save_pretrained_merged(model, out, _byte_fallback_tokenizer(source))
    assert not (out / "tokenizer.model").exists()


@pytest.mark.parametrize("byte_fallback", [True, False])
def test_cpu_sentencepiece_warns_when_the_lookup_is_offline(monkeypatch, tmp_path, caplog, byte_fallback):
    from huggingface_hub.errors import LocalEntryNotFoundError
    from unsloth_zoo import llama_cpp

    def offline(*args, **kwargs):
        raise LocalEntryNotFoundError("offline")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", offline)
    with caplog.at_level("WARNING", logger = llama_cpp.logger.name):
        llama_cpp.preserve_sentencepiece_tokenizer_assets(_byte_fallback_tokenizer("org/model", byte_fallback), tmp_path)
    assert ("Could not restore SentencePiece" in caplog.text) is byte_fallback


@pytest.mark.parametrize("case", ["missing", "no_model", "correct", "stale", "write_error"])
def test_cpu_sentencepiece_restore_is_selective(monkeypatch, tmp_path, case):
    import json
    from types import SimpleNamespace
    from tokenizers import AddedToken
    from unsloth_zoo import llama_cpp

    loader, model, _ = _stub_gguf_export(monkeypatch, tmp_path)
    src, out = tmp_path / "src", tmp_path / "out"
    out.mkdir()
    if case != "missing":
        src.mkdir()
    token = AddedToken("<end_of_turn>", special = True)
    decoder = {"106": token.__getstate__()}
    config = {"chat_template": "edited"}
    if case in ("correct", "stale", "write_error"):
        (out / "tokenizer.model").write_bytes(b"saved")
        config["added_tokens_decoder"] = decoder if case == "correct" else {}
    original = json.dumps(config)
    path = out / "tokenizer_config.json"
    tokenizer = SimpleNamespace(name_or_path = str(src), added_tokens_decoder = {106: token},
                                save_pretrained = lambda directory: path.write_text(original))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **kw: pytest.fail("local source went online"))
    if case == "write_error":
        def fail(*args):
            raise OSError("disk full")
        monkeypatch.setattr(llama_cpp, "_atomic_write_bytes", fail)
    loader.save_pretrained_merged(model, out, tokenizer)
    if case == "stale":
        assert json.loads(path.read_text())["added_tokens_decoder"] == decoder
    else:
        assert path.read_text() == original


@pytest.mark.parametrize("method", ["q4_k_m", "iq2_xxs"])
def test_gguf_imatrix_file_reaches_llama_quantize(monkeypatch, tmp_path, method):
    loader, model, calls = _stub_gguf_export(monkeypatch, tmp_path)
    imatrix = tmp_path / "imatrix.gguf_file"
    imatrix.write_bytes(b"x")
    loader.save_pretrained_gguf(model, str(tmp_path / "out"), quantization_method = method, imatrix_file = str(imatrix))
    assert ("quantize", method, ("imatrix.gguf", b"x")) in calls
    assert imatrix.read_bytes() == b"x"


def test_gguf_imatrix_true_fetches_the_upstream_imatrix(monkeypatch, tmp_path):
    import huggingface_hub
    loader, model, calls = _stub_gguf_export(monkeypatch, tmp_path)
    upstream = tmp_path / "hub" / "imatrix_unsloth.dat"
    upstream.parent.mkdir()
    upstream.write_bytes(b"up")
    searched = []

    class Api:
        def __init__(self, token = None): pass
        def list_repo_files(self, repo):
            searched.append(repo)
            return ["imatrix_unsloth.dat"] if repo == "unsloth/Qwen3-0.6B-GGUF" else []
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **k: str(upstream))
    loader.save_pretrained_gguf(model, str(tmp_path / "out"), quantization_method = "iq2_xxs", imatrix_file = True)
    assert searched[0] == "unsloth/Qwen3-0.6B-bnb-4bit-GGUF" and searched[-1] == "unsloth/Qwen3-0.6B-GGUF"
    assert ("quantize", "iq2_xxs", ("imatrix_unsloth.dat", b"up")) in calls


def test_gguf_imatrix_file_is_checked_before_the_merge(monkeypatch, tmp_path):
    loader, model, calls = _stub_gguf_export(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError, match = "imatrix"):
        loader.save_pretrained_gguf(model, str(tmp_path / "out"), quantization_method = "q4_k_m",
                                    imatrix_file = str(tmp_path / "missing.dat"))
    with pytest.raises(TypeError, match = "imatrix_file"):
        loader.save_pretrained_gguf(model, str(tmp_path / "out"), quantization_method = "q4_k_m", imatrix_file = 3)
    assert calls == []


class _StubTokenizer:
    pad_token, pad_token_id, eos_token, padding_side = "<pad>", 0, "</s>", "right"

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def save_pretrained(self, *a, **k):
        pass


def test_reloaded_lora_checkpoint_is_trainable_and_keeps_its_weights(monkeypatch, tmp_path):
    """FastLanguageModel.from_pretrained("lora_model") must give back a trainable PeftModel with the
    saved adapter weights; get_peft_model on it keeps them; merged_16bit then writes a full model."""
    import transformers
    from types import SimpleNamespace
    from peft import LoraConfig, PeftModel, get_peft_model
    from unsloth_zoo.cpu.loader import FastCPUModel
    base_dir, adapter_dir, merged_dir = tmp_path / "base", tmp_path / "lora", tmp_path / "merged"
    _tiny_llama().save_pretrained(base_dir)
    trained = get_peft_model(transformers.AutoModelForCausalLM.from_pretrained(base_dir),
                             LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"], task_type = "CAUSAL_LM"))
    with torch.no_grad():
        for name, p in trained.named_parameters():
            if "lora_B" in name:
                p.fill_(0.123)
    trained.save_pretrained(adapter_dir)

    tok = _StubTokenizer(64)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    model, _ = FastCPUModel.from_pretrained(str(adapter_dir), load_in_4bit = False, dtype = torch.float32)
    assert isinstance(model, PeftModel)
    lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
    assert lora_b and all(p.requires_grad for p in lora_b)
    assert all(torch.allclose(p, torch.full_like(p, 0.123)) for p in lora_b)
    assert FastCPUModel.get_peft_model(model, r = 4) is model
    model.save_pretrained_merged(str(merged_dir), tok, save_method = "merged_16bit")
    assert (merged_dir / "config.json").is_file()


def test_reloaded_lora_with_added_tokens_resizes_the_base_first(monkeypatch, tmp_path):
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model
    from unsloth_zoo.cpu.loader import FastCPUModel
    base_dir, adapter_dir = tmp_path / "base", tmp_path / "lora"
    _tiny_llama().save_pretrained(base_dir)
    grown = transformers.AutoModelForCausalLM.from_pretrained(base_dir)
    grown.resize_token_embeddings(70)
    trained = get_peft_model(grown, LoraConfig(r = 4, target_modules = ["q_proj"], task_type = "CAUSAL_LM",
                                               modules_to_save = ["embed_tokens", "lm_head"]))
    trained.save_pretrained(adapter_dir)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(70))
    model, _ = FastCPUModel.from_pretrained(str(adapter_dir), load_in_4bit = False, dtype = torch.float32)
    assert isinstance(model, PeftModel)
    assert model.get_input_embeddings().num_embeddings == 70


def test_adapter_and_base_revisions_stay_separate(monkeypatch):
    import peft
    import transformers
    from unsloth_zoo.cpu import loader
    seen = {}
    monkeypatch.setattr(loader, "_adapter_base_model", lambda name, token, revision, **k: ("org/base", "base-rev"))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        lambda name, **k: seen.update(base = (name, k.get("revision"))) or _tiny_llama())
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda name, **k: seen.update(tok = (name, k.get("revision"))) or _StubTokenizer(64))

    def fake_peft(model, name, **k):
        seen["adapter"] = (name, k.get("revision"))
        return model
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", fake_peft)
    loader.FastCPUModel.from_pretrained("org/lora", revision = "adapter-rev", load_in_4bit = False)
    assert seen["base"] == ("org/base", "base-rev")
    assert seen["adapter"] == ("org/lora", "adapter-rev")
    assert seen["tok"] == ("org/lora", "adapter-rev")


def test_adapter_in_a_subfolder_is_found_and_loaded_from_it(monkeypatch, tmp_path):
    import peft
    import transformers
    from unsloth_zoo.cpu import loader
    base_dir, repo = tmp_path / "base", tmp_path / "repo"
    _tiny_llama().save_pretrained(base_dir)
    trained = peft.get_peft_model(transformers.AutoModelForCausalLM.from_pretrained(base_dir),
                                  peft.LoraConfig(r = 4, target_modules = ["q_proj"], task_type = "CAUSAL_LM"))
    trained.save_pretrained(repo / "checkpoint")
    seen = {}
    real_load = transformers.AutoModelForCausalLM.from_pretrained
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        lambda name, **k: seen.update(base = (name, k.get("subfolder"))) or real_load(name, **k))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(64))
    model, _ = loader.FastCPUModel.from_pretrained(str(repo), subfolder = "checkpoint", load_in_4bit = False,
                                                   dtype = torch.float32)
    assert isinstance(model, peft.PeftModel)
    assert seen["base"] == (str(base_dir), None)


def test_torch_dtype_alias_is_used_and_not_passed_twice(monkeypatch):
    import transformers
    from unsloth_zoo.cpu import loader
    seen = {}
    monkeypatch.setattr(loader, "_adapter_base_model", lambda *a, **k: None)

    def fake_load(name, **k):
        seen.update(k)
        return _tiny_llama()
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_load)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(64))
    loader.FastCPUModel.from_pretrained("org/model", torch_dtype = torch.float32, load_in_4bit = False)
    assert "torch_dtype" not in seen or "dtype" not in seen
    assert torch.float32 in (seen.get("dtype"), seen.get("torch_dtype"))


def test_cpu_4bit_keeps_the_gpu_skip_modules_in_16bit(monkeypatch):
    """lm_head, MoE routers, Mamba and vision towers stay out of NF4, as SKIP_QUANTIZATION_MODULES does on GPU."""
    import transformers
    from unsloth_zoo.cpu import loader
    from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES
    seen = {}

    class Stop(Exception):
        pass

    def fake_load(name, **k):
        seen.update(k)
        raise Stop
    monkeypatch.setattr(loader, "_adapter_base_model", lambda *a, **k: None)
    monkeypatch.setattr(loader, "cpu_bnb_4bit_supported", lambda: True)
    monkeypatch.setattr(loader, "available_ram", lambda: 0)  # 16-bit never fits: the 4-bit config is under test
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_load)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(64))
    with pytest.raises(Stop):
        loader.FastCPUModel.from_pretrained("org/model", load_in_4bit = True)
    qc = seen["quantization_config"]
    assert qc.load_in_4bit and list(qc.llm_int8_skip_modules) == list(SKIP_QUANTIZATION_MODULES)


def test_fp16_autocast_chunked_loss_keeps_small_gradients_for_the_scaler():
    """Under fp16 autocast the cached hidden gradient must survive until GradScaler's multiplier is applied."""
    from unsloth_zoo.cpu.ops import chunked_linear_cross_entropy
    torch.manual_seed(0)
    hidden = torch.randn(2, 8, 16, requires_grad = True)
    weight = torch.randn(512, 16) * 1e-9
    labels = torch.randint(0, 512, (2, 8))
    reference = hidden.detach().clone().requires_grad_(True)
    (F.cross_entropy((reference[:, :-1] @ weight.t()).reshape(-1, 512), labels[:, 1:].reshape(-1)) * 65536).backward()
    with torch.autocast("cpu", dtype = torch.float16):
        loss = chunked_linear_cross_entropy(hidden, weight, labels)
    (loss * 65536).backward()
    assert reference.grad.abs().max() > 0
    torch.testing.assert_close(hidden.grad, reference.grad, rtol = 1e-3, atol = 1e-9)


def test_json_gradient_checkpointing_kwargs_are_decoded(dtype_policy):
    from types import SimpleNamespace
    from unsloth_zoo.cpu.trainer import normalize_cpu_training_arguments
    dtype_policy("0", "0")
    args = SimpleNamespace(use_cpu = True, fp16 = False, bf16 = False, optim = "adamw_torch", gradient_checkpointing = True,
                           gradient_checkpointing_kwargs = '{"use_reentrant": true}')
    normalize_cpu_training_arguments(args)
    assert args.gradient_checkpointing_kwargs == {"use_reentrant": True}


def test_resize_model_vocab_is_applied(monkeypatch, tmp_path):
    import transformers
    from unsloth_zoo.cpu.loader import FastCPUModel
    _tiny_llama().save_pretrained(tmp_path / "base")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(70))
    model, _ = FastCPUModel.from_pretrained(str(tmp_path / "base"), load_in_4bit = False, dtype = torch.float32,
                                            resize_model_vocab = 70)
    assert model.get_input_embeddings().num_embeddings == 70
    assert model.get_output_embeddings().weight.shape[0] == 70


def test_f32_gguf_is_staged_from_fp32_weights(monkeypatch, tmp_path):
    import json
    import unsloth_zoo.llama_cpp as llama_cpp
    from unsloth_zoo.cpu import loader
    staged = {}

    def convert(prefix, merged, model_dtype, quantization_type, converter_location):
        staged["dtype"] = json.load(open(os.path.join(merged, "config.json"))).get("torch_dtype") or \
            json.load(open(os.path.join(merged, "config.json"))).get("dtype")
        path = f"{prefix}.{quantization_type.upper()}.gguf"
        open(path, "w").close()
        return [path], None

    monkeypatch.setattr(llama_cpp, "install_llama_cpp", lambda print_output = False: ("q", "c"))
    monkeypatch.setattr(llama_cpp, "convert_to_gguf", convert)
    out = loader.save_pretrained_gguf(_tiny_llama().float(), str(tmp_path / "m"), quantization_method = "f32")
    assert [os.path.basename(p) for p in out] == ["m.F32.gguf"]
    assert staged["dtype"] == "float32"


def test_learned_position_tables_cap_max_seq_length(monkeypatch, tmp_path):
    import transformers
    from transformers import GPT2Config, GPT2LMHeadModel
    from unsloth_zoo.cpu.loader import FastCPUModel
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(64))
    GPT2LMHeadModel(GPT2Config(vocab_size = 64, n_positions = 32, n_embd = 32, n_layer = 1, n_head = 4)).save_pretrained(
        tmp_path / "gpt2")
    model, _ = FastCPUModel.from_pretrained(str(tmp_path / "gpt2"), max_seq_length = 128, load_in_4bit = False)
    assert model.max_seq_length == 32
    # RoPE models keep the requested length.
    _tiny_llama().save_pretrained(tmp_path / "llama")
    model, _ = FastCPUModel.from_pretrained(str(tmp_path / "llama"), max_seq_length = 128, load_in_4bit = False)
    assert model.max_seq_length == 128


def test_fp16_autocast_probe_works_with_the_device_less_api(monkeypatch):
    from unsloth_zoo.cpu import ops

    def device_less(*args):
        if args:
            raise TypeError("is_autocast_enabled() takes 0 positional arguments")
        return False
    with monkeypatch.context() as m:
        m.setattr(torch, "is_autocast_enabled", device_less)
        assert ops._cpu_fp16_autocast() is False
    with torch.autocast("cpu", dtype = torch.float16):
        with monkeypatch.context() as m:
            # torch.autocast itself calls the real API on entry and exit, so stub only inside.
            m.setattr(torch, "is_autocast_enabled", device_less)
            assert ops._cpu_fp16_autocast() is True


def test_f32_in_a_multi_format_gguf_export_is_converted_not_quantized(monkeypatch, tmp_path):
    import unsloth_zoo.llama_cpp as llama_cpp
    from unsloth_zoo.cpu import loader
    converted, quantized = [], []

    def convert(prefix, merged, model_dtype, quantization_type, converter_location):
        converted.append(quantization_type)
        path = f"{prefix}.{quantization_type.upper()}.gguf"
        open(path, "w").close()
        return [path], None

    def quantize(src, dst, method, quantizer_location, print_output):
        quantized.append(method)
        open(dst, "w").close()

    monkeypatch.setattr(llama_cpp, "install_llama_cpp", lambda print_output = False: ("q", "c"))
    monkeypatch.setattr(llama_cpp, "convert_to_gguf", convert)
    monkeypatch.setattr(llama_cpp, "quantize_gguf", quantize)
    out = loader.save_pretrained_gguf(_tiny_llama().float(), str(tmp_path / "m"), quantization_method = ["f32", "q4_k_m"])
    assert sorted(os.path.basename(p) for p in out) == ["m.F32.gguf", "m.Q4_K_M.gguf"]
    assert "f32" in converted and quantized == ["q4_k_m"]


@pytest.mark.parametrize("saved, expected", [(torch.float32, torch.float32), (torch.float16, torch.bfloat16)])
def test_auto_dtype_keeps_the_checkpoint_dtype(monkeypatch, tmp_path, dtype_policy, saved, expected):
    import transformers
    from unsloth_zoo.cpu.loader import FastCPUModel
    dtype_policy("1", "0")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(64))
    _tiny_llama().to(saved).save_pretrained(tmp_path / "m")
    for key in ("dtype", "torch_dtype"):
        model, _ = FastCPUModel.from_pretrained(str(tmp_path / "m"), load_in_4bit = False, **{key: "auto"})
        assert model.dtype == expected


def test_a_separate_tokenizer_keeps_the_callers_revision(monkeypatch):
    import peft
    import transformers
    from unsloth_zoo.cpu import loader
    seen = {}
    monkeypatch.setattr(loader, "_adapter_base_model", lambda name, token, revision, **k: ("org/base", "base-rev"))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda name, **k: _tiny_llama())
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda name, **k: seen.update(tok = (name, k.get("revision"))) or _StubTokenizer(64))
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", lambda model, name, **k: model)
    loader.FastCPUModel.from_pretrained("org/lora", tokenizer_name = "org/tok", revision = "v2", load_in_4bit = False)
    assert seen["tok"] == ("org/tok", "v2")


@pytest.mark.parametrize("methods", ["f16", ["f16", "q4_k_m"]])
def test_f16_gguf_is_staged_unrounded_and_converted_directly(monkeypatch, tmp_path, dtype_policy, methods):
    import json
    import unsloth_zoo.llama_cpp as llama_cpp
    from unsloth_zoo.cpu import loader
    dtype_policy("1", "0")
    staged, converted, quantized = {}, [], []

    def convert(prefix, merged, model_dtype, quantization_type, converter_location):
        config = json.load(open(os.path.join(merged, "config.json")))
        staged["dtype"] = config.get("torch_dtype") or config.get("dtype")
        converted.append(quantization_type)
        path = f"{prefix}.{quantization_type.upper()}.gguf"
        open(path, "w").close()
        return [path], None

    def quantize(src, dst, method, quantizer_location, print_output):
        quantized.append(method)
        open(dst, "w").close()

    monkeypatch.setattr(llama_cpp, "install_llama_cpp", lambda print_output = False: ("q", "c"))
    monkeypatch.setattr(llama_cpp, "convert_to_gguf", convert)
    monkeypatch.setattr(llama_cpp, "quantize_gguf", quantize)
    loader.save_pretrained_gguf(_tiny_llama().float(), str(tmp_path / "m"), quantization_method = methods)
    assert staged["dtype"] == "float32"
    assert "f16" in converted and "f16" not in quantized


@pytest.mark.parametrize("methods", ["bf16", "q4_k_m"])
def test_gguf_on_a_cpu_without_native_bf16_is_not_rounded_through_fp16(monkeypatch, tmp_path, dtype_policy, methods):
    import json
    import unsloth_zoo.llama_cpp as llama_cpp
    from unsloth_zoo.cpu import loader
    dtype_policy("0", "0")
    staged = {}

    def convert(prefix, merged, model_dtype, quantization_type, converter_location):
        config = json.load(open(os.path.join(merged, "config.json")))
        staged["dtype"] = config.get("torch_dtype") or config.get("dtype")
        path = f"{prefix}.{quantization_type.upper()}.gguf"
        open(path, "w").close()
        return [path], None

    monkeypatch.setattr(llama_cpp, "install_llama_cpp", lambda print_output = False: ("q", "c"))
    monkeypatch.setattr(llama_cpp, "convert_to_gguf", convert)
    monkeypatch.setattr(llama_cpp, "quantize_gguf", lambda src, dst, *a, **k: open(dst, "w").close())
    loader.save_pretrained_gguf(_tiny_llama().float(), str(tmp_path / "m"), quantization_method = methods)
    assert staged["dtype"] == "float32"


@pytest.mark.parametrize("save_method", ["lora", "LoRA"])
def test_gguf_lora_save_method_is_refused_before_the_merge(monkeypatch, tmp_path, save_method):
    from unsloth_zoo.cpu import loader
    merged = []
    monkeypatch.setattr(loader, "_save_merged", lambda *a, **k: merged.append(1))
    with pytest.raises(NotImplementedError, match = "save_method"):
        loader.save_pretrained_gguf(None, str(tmp_path / "m"), save_method = save_method)
    assert merged == [] and not (tmp_path / "m").exists()


@pytest.mark.parametrize("softcap, temperature, scale, bias", [(None, 1.0, 1.0, False), (30.0, 0.7, 0.5, True)])
def test_cpu_fused_lm_head_matches_an_fp64_reference(softcap, temperature, scale, bias):
    """The torch twin of TRL's fused LM head kernel: log-probs, extras and gradients."""
    from unsloth_zoo.cpu.ops import cpu_chunked_log_probs
    torch.manual_seed(0)
    hidden, weight = torch.randn(37, 16) * 2, torch.randn(101, 16) * 0.3
    b = torch.randn(101) if bias else None
    targets = torch.randint(0, 101, (37,))

    def reference(h, w):
        z = h.double() @ w.double().t() + (b.double() if b is not None else 0)
        z = z * scale
        if softcap is not None:
            z = softcap * torch.tanh(z / softcap)
        z = z / temperature
        logp = torch.log_softmax(z, -1)
        return (logp.gather(-1, targets[:, None]).squeeze(-1), -(logp.exp() * logp).sum(-1),
                torch.logsumexp(2 * logp, -1), z.mean(-1), z.argmax(-1) == targets)

    h1, w1 = hidden.clone().requires_grad_(True), weight.clone().requires_grad_(True)
    ours = cpu_chunked_log_probs(h1, w1, b, targets, temperature, 64, softcap, scale)
    (ours[0].sum() + 0.1 * ours[1].sum()).backward()
    h2, w2 = hidden.double().requires_grad_(True), weight.double().requires_grad_(True)
    ref = reference(h2, w2)
    (ref[0].sum() + 0.1 * ref[1].sum()).backward()
    for got, want in zip(ours[:4], ref[:4]):
        torch.testing.assert_close(got.double(), want, rtol = 1e-5, atol = 1e-5)
    assert torch.equal(ours[4], ref[4])
    torch.testing.assert_close(h1.grad.double(), h2.grad, rtol = 1e-5, atol = 1e-6)
    torch.testing.assert_close(w1.grad.double(), w2.grad, rtol = 1e-5, atol = 1e-6)


@pytest.mark.parametrize("softcap, temperature, scale, bias", [(None, 1.0, 1.0, False), (30.0, 0.7, 0.5, True)])
@pytest.mark.parametrize("entropy_weight", [0.0, 0.1])
def test_cpu_fused_lm_head_frozen_head_single_pass_matches_fp64(softcap, temperature, scale, bias, entropy_weight):
    """Frozen-head single pass: outputs, extras and d/dhidden (with / without an entropy gradient) vs fp64."""
    from unsloth_zoo.cpu.ops import cpu_chunked_log_probs
    torch.manual_seed(0)
    hidden, weight = torch.randn(37, 16) * 2, torch.randn(101, 16) * 0.3
    b = torch.randn(101) if bias else None
    targets = torch.randint(0, 101, (37,))
    h1 = hidden.clone().requires_grad_(True)
    ours = cpu_chunked_log_probs(h1, weight, b, targets, temperature, 64, softcap, scale)
    upstream = torch.randn(37)
    (-(ours[0] * upstream).sum() + entropy_weight * ours[1].sum()).backward()
    h2 = hidden.double().requires_grad_(True)
    z = h2 @ weight.double().t() + (b.double() if b is not None else 0)
    z = z * scale
    if softcap is not None:
        z = softcap * torch.tanh(z / softcap)
    z = z / temperature
    logp = torch.log_softmax(z, -1)
    ref = (logp.gather(-1, targets[:, None]).squeeze(-1), -(logp.exp() * logp).sum(-1),
           torch.logsumexp(2 * logp, -1), z.mean(-1), z.argmax(-1) == targets)
    (-(ref[0] * upstream.double()).sum() + entropy_weight * ref[1].sum()).backward()
    for got, want in zip(ours[:4], ref[:4]):
        torch.testing.assert_close(got.double(), want, rtol = 1e-5, atol = 1e-5)
    assert torch.equal(ours[4], ref[4])
    torch.testing.assert_close(h1.grad.double(), h2.grad, rtol = 1e-5, atol = 1e-6)


def test_cpu_fused_lm_head_single_pass_under_bf16_autocast_and_no_grad():
    """bf16 autocast: gradients close to fp32; under no_grad only the requested outputs come back."""
    from unsloth_zoo.cpu.ops import cpu_chunked_log_probs
    torch.manual_seed(0)
    hidden, weight = torch.randn(64, 32), torch.randn(500, 32) * 0.2
    targets = torch.randint(0, 500, (64,))
    h32 = hidden.clone().requires_grad_(True)
    cpu_chunked_log_probs(h32, weight, None, targets, 1.0, 64)[0].sum().backward()
    h16 = hidden.clone().requires_grad_(True)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        lp = cpu_chunked_log_probs(h16, weight, None, targets, 1.0, 64, outputs = ("log_probs",))
    assert lp[1:] == (None, None, None, None)
    lp[0].sum().backward()
    assert (h16.grad - h32.grad).norm() / h32.grad.norm() < 2e-2
    with torch.no_grad():
        out = cpu_chunked_log_probs(hidden, weight, None, targets, 1.0, 64, outputs = ("log_probs", "is_top1"))
    assert out[0].grad_fn is None and out[4].dtype == torch.bool and out[1] is None


def test_trl_fused_lm_head_routes_cpu_tensors_to_torch(monkeypatch):
    """TRL 1.x calls `_ChunkedLogProbFunction.apply` from SFTTrainer.compute_loss; CPU tensors (and a
    missing kernel) take the torch path, accelerator tensors keep the kernel."""
    from types import SimpleNamespace
    from trl.trainer import utils as trl_utils
    from unsloth_zoo.cpu import ops
    calls = []

    class Kernel:
        @staticmethod
        def apply(hidden, *a, **k):
            calls.append(hidden.device.type)
            return "kernel"

    monkeypatch.setattr(trl_utils, "_ChunkedLogProbFunction", Kernel, raising = False)
    monkeypatch.setattr(ops, "cpu_chunked_log_probs", lambda *a, **k: "torch")
    assert ops.patch_trl_fused_lm_head() is True
    assert ops.patch_trl_fused_lm_head() is True  # idempotent: not wrapped twice
    dispatch = trl_utils._ChunkedLogProbFunction
    assert dispatch._kernel is Kernel
    assert dispatch.apply(torch.zeros(1, 2), None) == "torch" and calls == []
    assert dispatch.apply(SimpleNamespace(device = SimpleNamespace(type = "cuda")), None) == "kernel" and calls == ["cuda"]
    # Triton missing (macOS, Windows without triton-windows): TRL leaves None, the torch path still answers.
    monkeypatch.setattr(trl_utils, "_ChunkedLogProbFunction", None)
    assert ops.patch_trl_fused_lm_head() is True
    assert trl_utils._ChunkedLogProbFunction.apply(torch.zeros(1, 2), None) == "torch"
    # TRL before the fused head: nothing to route.
    monkeypatch.delattr(trl_utils, "_ChunkedLogProbFunction")
    assert ops.patch_trl_fused_lm_head() is False


def test_trl_fused_lm_head_dispatch_takes_the_kept_set_contract(monkeypatch):
    from trl.trainer import utils as trl_utils
    from unsloth_zoo.cpu import ops
    calls = []

    class Kernel117:
        @staticmethod
        def forward(ctx, hidden, weight, bias, targets, temperature, chunk_size, final_logit_softcapping = None,
                    logit_scale = 1.0, outputs = (), support_ids = None, score_ids = None):
            raise AssertionError

        @staticmethod
        def apply(hidden, *a, **k):
            calls.append((a, k))
            return ("kernel",) * 6

    monkeypatch.setattr(trl_utils, "_ChunkedLogProbFunction", Kernel117, raising = False)
    assert ops.patch_trl_fused_lm_head() is True
    dispatch = trl_utils._ChunkedLogProbFunction
    torch.manual_seed(0)
    hidden, weight, targets = torch.randn(9, 8), torch.randn(23, 8), torch.randint(0, 23, (9,))
    got = dispatch.apply(hidden, weight, None, targets, 0.7, 64, None, 1.0, ("entropy",), None, None)
    assert len(got) == 6 and got[5] is None and got[2] is None and calls == []
    logp = torch.log_softmax((hidden.double() @ weight.double().t()) / 0.7, -1)
    torch.testing.assert_close(got[0].double(), logp.gather(-1, targets[:, None]).squeeze(-1), rtol = 1e-5, atol = 1e-5)
    ids = torch.zeros(9, 2, dtype = torch.long)
    assert dispatch.apply(hidden, weight, None, targets, 0.7, 64, None, 1.0, ("entropy",), ids, None)[0] == "kernel"
    assert dispatch.apply(hidden, weight, None, targets, 0.7, 64, None, 1.0, (), score_ids = ids)[0] == "kernel"
    assert len(calls) == 2 and calls[1][1]["score_ids"] is ids


def test_trl_fused_forward_on_cpu_matches_trl_kernel(monkeypatch):
    from trl.trainer import utils as trl_utils
    from unsloth_zoo.cpu import ops
    kernel = getattr(trl_utils, "_ChunkedLogProbFunction", None)
    kernel = getattr(kernel, "_kernel", kernel)
    if kernel is None or not hasattr(trl_utils, "add_fused_lm_head"):
        pytest.skip("this TRL has no fused lm_head kernel")
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size = 37, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 32,
    )).float()
    input_ids = torch.randint(0, 37, (2, 9))
    labels = input_ids.clone()
    labels[0, :3] = -100
    trl_utils.add_fused_lm_head(model, temperature = 0.7, outputs = ("log_probs", "entropy"))
    monkeypatch.setattr(trl_utils, "_ChunkedLogProbFunction", kernel)
    assert ops.patch_trl_fused_lm_head() is True
    ours = model(input_ids = input_ids, labels = labels, fused_lm_head = True)
    ours.loss.backward()
    ours_grad = model.model.norm.weight.grad.clone()
    monkeypatch.setattr(trl_utils, "_ChunkedLogProbFunction", kernel)
    model.zero_grad()
    try:
        ref = model(input_ids = input_ids, labels = labels, fused_lm_head = True)
        ref.loss.backward()
    except Exception as exc:  # TRL < 1.17's kernel is Triton only.
        pytest.skip(f"TRL's kernel does not run on CPU here ({type(exc).__name__})")
    torch.testing.assert_close(ours.log_probs, ref.log_probs, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(ours.entropy, ref.entropy, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(ours_grad, model.model.norm.weight.grad, rtol = 1e-4, atol = 1e-5)


def test_cpu_fused_lm_head_with_every_label_masked():
    """TRL passes hidden_states[mask] / labels[mask], which are empty for a fully masked batch."""
    from unsloth_zoo.cpu.ops import cpu_chunked_log_probs
    hidden = torch.randn(0, 16, requires_grad = True)
    weight = torch.randn(101, 16, requires_grad = True)
    lp, ent, sq, mean, top1 = cpu_chunked_log_probs(hidden, weight, None, torch.zeros(0, dtype = torch.long), 1.0, 64)
    assert lp.shape == ent.shape == sq.shape == mean.shape == top1.shape == (0,)
    assert top1.dtype == torch.bool
    (lp.sum() + ent.sum()).backward()
    assert torch.count_nonzero(weight.grad) == 0


def test_bf16_stored_frozen_linear_matches_fp32():
    """Bf16StoredLinear equals fp32 on the same values, returns dX only; a trainable weight keeps its gradient."""
    from unsloth_zoo.cpu.ops import Bf16StoredLinear
    torch.manual_seed(0)
    ref = torch.nn.Linear(16, 8)
    ref.weight.data = ref.weight.data.bfloat16().float()
    ref.weight.requires_grad_(False)
    ref.bias.requires_grad_(False)
    stored = torch.nn.Linear(16, 8)
    stored.weight.data = ref.weight.data.bfloat16()
    stored.bias.data = ref.bias.data.clone()
    stored.__class__ = Bf16StoredLinear
    stored.weight.requires_grad_(False)
    stored.bias.requires_grad_(False)
    x1, x2 = torch.randn(3, 5, 16, requires_grad = True), None
    x2 = x1.detach().clone().requires_grad_(True)
    up = torch.randn(3, 5, 8)
    (ref(x1) * up).sum().backward()
    out = stored(x2)
    (out * up).sum().backward()
    assert out.dtype == torch.float32 and stored.weight.dtype == torch.bfloat16
    torch.testing.assert_close(out, ref(x1.detach()))
    torch.testing.assert_close(x2.grad, x1.grad)
    assert stored.weight.grad is None
    stored.weight.requires_grad_(True)
    stored(torch.randn(2, 16)).sum().backward()
    assert stored.weight.grad is not None
    stored.weight.requires_grad_(False)
    stored.weight.grad = None
    stored.bias.requires_grad_(True)
    stored(torch.randn(2, 16)).sum().backward()
    assert stored.bias.grad is not None and stored.weight.grad is None


def test_bf16_storage_leaves_directly_read_projections_alone():
    """Mamba reads dt_proj.weight directly (no module call); only always-called projections convert."""
    from unsloth_zoo.cpu.ops import Bf16StoredLinear, store_frozen_linears_in_bf16

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.dt_proj, self.out_proj = (torch.nn.Linear(8, 8) for _ in range(3))

    model = torch.nn.Sequential(Block()).bfloat16()
    assert store_frozen_linears_in_bf16(model) == 1
    block = model[0]
    assert type(block.q_proj) is Bf16StoredLinear and block.q_proj.weight.dtype == torch.bfloat16
    assert type(block.dt_proj) is torch.nn.Linear and block.dt_proj.weight.dtype == torch.float32
    assert block.out_proj.weight.dtype == torch.float32


def test_store_frozen_linears_in_bf16_keeps_head_and_norms_fp32_and_merges_unrounded():
    import copy
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.cpu import loader
    from unsloth_zoo.cpu.ops import Bf16StoredLinear, store_frozen_linears_in_bf16
    ref = _tiny_llama().bfloat16().float()
    model = copy.deepcopy(ref).bfloat16()
    count = store_frozen_linears_in_bf16(model)
    assert count == 7  # q, k, v, o, gate, up, down; lm_head stays a plain fp32 Linear
    assert type(model.lm_head) is torch.nn.Linear and model.lm_head.weight.dtype == torch.float32
    assert model.model.norm.weight.dtype == torch.float32 and model.model.embed_tokens.weight.dtype == torch.float32
    ids = torch.randint(0, 64, (2, 9))
    with torch.no_grad():
        torch.testing.assert_close(model(ids).logits, ref(ids).logits)
    lora = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"], init_lora_weights = False))
    loss = lora(input_ids = ids, labels = ids).loss
    loss.backward()
    assert all(p.grad is not None for n, p in lora.named_parameters() if p.requires_grad)
    merged, _ = loader._merged_copy(lora, "merged_float32")
    assert all(p.dtype == torch.float32 for p in merged.parameters())
    assert not any(type(m) is Bf16StoredLinear and m.weight.dtype == torch.bfloat16 for m in merged.modules())
    assert lora.base_model.model.model.layers[0].mlp.up_proj.weight.dtype == torch.bfloat16


@pytest.mark.parametrize("env, ckpt_dtype, expected", [("1", torch.bfloat16, torch.bfloat16), ("1", torch.float32, torch.float32),
                                                       ("0", torch.bfloat16, torch.float32),
                                                       # Unset on a CPU without native bf16 (fp32 training): on.
                                                       ("", torch.bfloat16, torch.bfloat16),
                                                       ("", torch.float32, torch.float32)])
def test_frozen_bf16_storage_defaults_on_without_native_bf16_only_for_bf16_checkpoints(monkeypatch, env, ckpt_dtype, expected):
    import transformers
    from unsloth_zoo.cpu import loader
    seen = {}

    def fake_load(name, **k):
        seen.update(k)
        return _tiny_llama().to(k.get("dtype", k.get("torch_dtype")))
    monkeypatch.setenv("UNSLOTH_CPU_FROZEN_BF16", env)
    monkeypatch.setattr(loader, "_adapter_base_model", lambda *a, **k: None)
    monkeypatch.setattr(loader, "_checkpoint_dtype", lambda *a, **k: ckpt_dtype)
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: False)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_load)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(64))
    model, _ = loader.FastCPUModel.from_pretrained("org/model", load_in_4bit = False)
    assert seen.get("dtype", seen.get("torch_dtype")) == expected
    assert model.lm_head.weight.dtype == torch.float32 and model.model.norm.weight.dtype == torch.float32


def test_cpu_compile_without_a_toolchain_trains_eagerly(monkeypatch, capsys):
    from unsloth_zoo.cpu import loader
    loader._cpu_compile_unavailable.cache_clear()
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE", "1")

    def no_compiler(*a, **k):
        raise RuntimeError("InvalidCxxCompiler: Compiler: cl is not found.")
    monkeypatch.setattr(torch, "compile", no_compiler)
    model = _tiny_llama()
    try:
        loader.FastCPUModel._prepare(model, False)
    finally:
        loader._cpu_compile_unavailable.cache_clear()
    assert "training eagerly" in capsys.readouterr().out
    assert not getattr(model, "_unsloth_cpu_compiled", False)
    assert not hasattr(model.model.layers[0], "_compiled_call_impl") or model.model.layers[0]._compiled_call_impl is None


def test_generate_runs_compiled_layers_eagerly(monkeypatch):
    """Compiled training layers would recompile per layer against a KV cache; generate() forces eager."""
    from unsloth_zoo.cpu import loader
    stances = []

    class Stance:
        def __init__(self, name):
            stances.append(name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(torch.compiler, "set_stance", Stance, raising = False)
    model = _tiny_llama()
    loader.FastCPUModel._attach(model)
    ids = torch.randint(0, 64, (1, 4))
    model.generate(input_ids = ids, max_new_tokens = 2, do_sample = False)
    assert stances == []
    model.model.layers[0]._compiled_call_impl = model.model.layers[0]._call_impl
    model.generate(input_ids = ids, max_new_tokens = 2, do_sample = False)
    assert stances == ["force_eager"]


def test_cpu_causal_conv1d_matches_the_grouped_conv_reference():
    """Values and gradients equal F.conv1d(groups = channels, padding = K - 1)[..., :L], with and without bias."""
    from unsloth_zoo.cpu.ops import cpu_causal_conv1d
    torch.manual_seed(0)
    for bias in (True, False):
        x = torch.randn(2, 16, 37, dtype = torch.float64, requires_grad = True)
        w = torch.randn(16, 4, dtype = torch.float64, requires_grad = True)
        b = torch.randn(16, dtype = torch.float64, requires_grad = True) if bias else None
        ref = F.silu(F.conv1d(x, w.unsqueeze(1), b, padding = 3, groups = 16)[..., :37])
        up = torch.randn_like(ref)
        grads_ref = torch.autograd.grad((ref * up).sum(), [t for t in (x, w, b) if t is not None])
        out = cpu_causal_conv1d(x, w, b, activation = "silu")
        grads = torch.autograd.grad((out * up).sum(), [t for t in (x, w, b) if t is not None])
        torch.testing.assert_close(out, ref)
        for g, r in zip(grads, grads_ref):
            torch.testing.assert_close(g, r)


def test_causal_conv1d_fallback_is_patched_only_where_it_agrees(monkeypatch):
    import sys
    import types
    from unsloth_zoo.cpu import ops
    monkeypatch.setattr(torch.backends.mkldnn, "is_available", lambda: False)

    def reference(hidden_states, weight, bias = None, activation = None, **kwargs):
        out = F.conv1d(hidden_states, weight.unsqueeze(1), bias, padding = weight.shape[-1] - 1,
                       groups = hidden_states.shape[1])[..., :hidden_states.shape[-1]]
        return F.silu(out) if activation == "silu" else out

    def other_signature(x, weight, bias = None, activation = None):
        return x

    good, bad = types.ModuleType("fake_good_modeling"), types.ModuleType("fake_bad_modeling")
    good.causal_conv1d_fn, bad.causal_conv1d_fn = reference, other_signature
    good_cls = type("GoodBlock", (torch.nn.Module,), {"__module__": "fake_good_modeling"})
    bad_cls = type("BadBlock", (torch.nn.Module,), {"__module__": "fake_bad_modeling"})
    sys.modules["fake_good_modeling"], sys.modules["fake_bad_modeling"] = good, bad
    try:
        model = torch.nn.Sequential(good_cls(), bad_cls())
        assert ops.patch_causal_conv1d_fallback(model) == 1
        assert good.causal_conv1d_fn is ops.cpu_causal_conv1d and bad.causal_conv1d_fn is other_signature
        good.causal_conv1d_fn = reference
        monkeypatch.setattr(torch.backends.mkldnn, "is_available", lambda: True)
        assert ops.patch_causal_conv1d_fallback(model) == 0 and good.causal_conv1d_fn is reference
    finally:
        del sys.modules["fake_good_modeling"], sys.modules["fake_bad_modeling"]


def test_cpu_compile_probe_leaves_the_rng_alone(monkeypatch):
    from unsloth_zoo.cpu import loader
    loader._cpu_compile_unavailable.cache_clear()
    monkeypatch.setattr(torch, "compile", lambda fn, **k: fn)
    try:
        torch.manual_seed(123)
        expected = torch.rand(3)
        torch.manual_seed(123)
        assert loader._cpu_compile_unavailable() is None
        torch.testing.assert_close(torch.rand(3), expected)
    finally:
        loader._cpu_compile_unavailable.cache_clear()


def test_windows_compile_loads_the_msvc_environment(monkeypatch, tmp_path):
    """Build Tools installed but no Developer Prompt: vswhere -> vcvars64.bat -> PATH / INCLUDE / LIB."""
    import shutil
    import subprocess
    from types import SimpleNamespace
    from unsloth_zoo.cpu import loader
    root = tmp_path / "x86"
    (root / "Microsoft Visual Studio" / "Installer").mkdir(parents = True)
    (root / "Microsoft Visual Studio" / "Installer" / "vswhere.exe").write_text("")
    install = tmp_path / "BuildTools"
    (install / "VC" / "Auxiliary" / "Build").mkdir(parents = True)
    (install / "VC" / "Auxiliary" / "Build" / "vcvars64.bat").write_text("")
    monkeypatch.setenv("ProgramFiles(x86)", str(root))
    monkeypatch.delenv("INCLUDE", raising = False)
    for key in ("PATH", "LIB", "LIBPATH"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    cl_dir = str(tmp_path / "msvc_bin")
    state = {"cl": None}

    def fake_run(cmd, **kwargs):
        if isinstance(cmd, list):
            return SimpleNamespace(returncode = 0, stdout = str(install) + "\n")
        state["cl"] = cl_dir
        listing = f"Path={cl_dir};C:\\Windows\r\nINCLUDE=C:\\VC\\include\r\nLIB=C:\\VC\\lib\r\nOTHER=x\r\n"
        return SimpleNamespace(returncode = 0, stdout = listing.encode("utf-16-le"))

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name, path = None: state["cl"] and name == "cl" and state["cl"] + "\\cl.exe")
    from unsloth_zoo.cpu import runtime
    monkeypatch.setattr(runtime, "cpu_machine", lambda: "amd64")
    assert loader._load_msvc_environment() is True
    assert os.environ["INCLUDE"] == "C:\\VC\\include" and os.environ["PATH"].startswith(cl_dir)
    assert os.environ.get("OTHER") != "x"


def test_windows_compile_without_build_tools_says_how_to_install(monkeypatch):
    import sys
    from unsloth_zoo.cpu import loader
    loader._cpu_compile_unavailable.cache_clear()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(loader, "_load_msvc_environment", lambda: False)
    try:
        assert "Build Tools" in loader._cpu_compile_unavailable()
    finally:
        loader._cpu_compile_unavailable.cache_clear()


def _confident_rows(margins, vocab = 1003, hidden_size = 64):
    """fp64 hidden states whose target logit leads every other class by the given margins."""
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(vocab, hidden_size, generator = generator, dtype = torch.float64) * 0.1
    hidden = torch.randn(len(margins), hidden_size, generator = generator, dtype = torch.float64)
    targets = torch.randint(0, vocab, (len(margins),), generator = generator)
    for i, margin in enumerate(margins):
        logits = hidden[i] @ weight.t()
        others = logits.clone()
        others[targets[i]] = -math.inf
        direction = weight[targets[i]] / weight[targets[i]].norm() ** 2
        hidden[i] += direction * (others.max() - logits[targets[i]] + margin)
    return hidden, weight, targets


@pytest.mark.parametrize("path", ["frozen_head", "trainable_head", "chunked_ce"])
def test_confident_rows_keep_their_gradient(path):
    """Softmax collapse (p_t rounds to 1 past a ~16.6 lead). Oracle: fp64 -softplus(lse(others) - z_t); fp64 log_softmax collapses too."""
    from unsloth_zoo.cpu.ops import chunked_linear_cross_entropy, cpu_chunked_log_probs
    margins = [0, 5, 17, 20, 30, 50]
    hidden, weight, targets = _confident_rows(margins)
    reference_hidden = hidden.clone().requires_grad_(True)
    logits = reference_hidden @ weight.t()
    target_logit = logits.gather(-1, targets[:, None]).squeeze(-1)
    others = torch.logsumexp(logits.scatter(-1, targets[:, None], -math.inf), dim = -1)
    reference = -F.softplus(others - target_logit)
    reference.sum().backward()

    h32 = hidden.float().requires_grad_(True)
    if path == "chunked_ce":
        labels = torch.cat([targets.new_full((1,), -100), targets])[None]  # position i predicts labels[i + 1]
        h = h32[None]
        chunked_linear_cross_entropy(h, weight.float(), labels, num_items_in_batch = 1).backward()
        grad, log_probs = -h32.grad, None
    else:
        w32 = weight.float().requires_grad_(path == "trainable_head")
        log_probs = cpu_chunked_log_probs(h32, w32, None, targets, 1.0, 64)[0]
        log_probs.sum().backward()
        grad = h32.grad
    rel = (grad.double() - reference_hidden.grad).norm(dim = -1) / reference_hidden.grad.norm(dim = -1)
    assert float(rel.max()) < 1e-4, rel
    if log_probs is not None:
        assert bool((log_probs < 0).all())
        assert torch.allclose(log_probs.double(), reference.detach(), rtol = 1e-4, atol = 0)


@pytest.mark.parametrize("name, resolved", [("org/model", "org/model"), ("org/model-bnb-4bit", "org/model")])
def test_on_model_resolved_is_reported_and_not_passed_to_the_model(monkeypatch, name, resolved):
    """Studio passes on_model_resolved (progress + stall watchdog) as on GPU; the model __init__ rejects it."""
    import transformers
    from unsloth_zoo.cpu import loader
    seen, reported = {}, []
    monkeypatch.delenv("HF_TOKEN", raising = False)  # `seen` holds the token; keep a real one out of failure output
    monkeypatch.setattr(loader, "_adapter_base_model", lambda *a, **k: None)

    def fake_load(model_name, **k):
        seen.update(k, name = model_name)
        return _tiny_llama()
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_load)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(64))
    loader.FastCPUModel.from_pretrained(name, load_in_4bit = False, on_model_resolved = reported.append)
    assert "on_model_resolved" not in seen
    assert reported == [resolved] == [seen["name"]]


def test_on_model_resolved_reports_an_adapter_then_its_base(monkeypatch):
    """As the GPU loader: the requested adapter repo first, then the base actually fetched."""
    import transformers
    from unsloth_zoo.cpu import loader
    reported = []
    monkeypatch.delenv("HF_TOKEN", raising = False)
    monkeypatch.setattr(loader, "_adapter_base_model", lambda *a, **k: ("org/base", None))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: _tiny_llama())
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer(64))
    import peft
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", lambda model, *a, **k: model)
    loader.FastCPUModel.from_pretrained("org/adapter", load_in_4bit = False, on_model_resolved = reported.append)
    assert reported == ["org/adapter", "org/base"]


def test_sft_config_takes_max_seq_length_as_max_length(monkeypatch, tmp_path):
    """TRL 0.20 dropped SFTConfig(max_seq_length); Unsloth's GPU SFTConfig, notebooks and Studio still pass it."""
    import dataclasses
    from trl import SFTConfig
    from unsloth_zoo.cpu.trainer import _patch_max_seq_length_alias
    monkeypatch.setattr(SFTConfig, "__init__", SFTConfig.__init__)
    _patch_max_seq_length_alias(SFTConfig)
    fields = SFTConfig.__dataclass_fields__
    if "max_seq_length" in fields:
        # TRL < 0.20 still has the field (and maps it itself): left alone.
        assert not getattr(SFTConfig.__init__, "_unsloth_cpu", False)
        return
    default = fields["max_length"].default
    common = dict(output_dir = str(tmp_path), report_to = [], use_cpu = True, bf16 = False)
    assert SFTConfig(max_seq_length = 77, **common).max_length == 77
    assert SFTConfig(max_seq_length = None, **common).max_length == default
    assert SFTConfig(max_length = 33, **common).max_length == 33
    # As TRL's own alias did (< 0.20): max_seq_length wins over max_length.
    assert SFTConfig(max_seq_length = 77, max_length = 33, **common).max_length == 77

    class Subclass(SFTConfig):  # the CPU UnslothTrainingArguments shape
        def __init__(self, extra = None, *args, **kwargs):
            self.extra = extra
            super().__init__(*args, **kwargs)
    assert Subclass(extra = 1, max_seq_length = 55, **common).max_length == 55
    _patch_max_seq_length_alias(SFTConfig)  # idempotent
    assert SFTConfig.__init__.__wrapped__.__qualname__.startswith("SFTConfig.")

    @dataclasses.dataclass
    class HasField:  # a config that still declares max_seq_length is never touched
        max_seq_length: int = None
        max_length: int = None
    init = HasField.__init__
    _patch_max_seq_length_alias(HasField)
    assert HasField.__init__ is init


def test_cpu_sft_trainer_pickles_by_reference(monkeypatch):
    """TRL 0.24 - 1.7's tokenize map closes over the trainer; with dataset_num_proc > 1 the class must pickle by name."""
    import pickle
    import dill
    from trl.trainer import sft_trainer
    from unsloth_zoo.cpu.trainer import _make_cpu_sft_trainer
    base = sft_trainer.SFTTrainer
    base = base.__mro__[1] if getattr(base, "_unsloth_cpu", False) else base
    from unsloth_zoo.cpu import trainer as cpu_trainer
    cls = _make_cpu_sft_trainer(base)
    monkeypatch.setattr(sft_trainer, "SFTTrainer", cls)
    monkeypatch.setattr(cpu_trainer, "_CPUSFTTrainer", cls, raising = False)
    assert pickle.loads(pickle.dumps(cls)) is cls
    assert dill.loads(dill.dumps(cls)) is cls
    assert len(dill.dumps(cls)) < 200  # a reference, not the class and its globals by value


def test_cpu_sft_trainer_unpickles_as_the_cpu_class_in_a_fresh_process(monkeypatch, tmp_path):
    """A process that never installed the CPU defaults (spawn worker) must not get stock TRL's SFTTrainer."""
    import pickle
    import subprocess
    import sys
    from trl.trainer import sft_trainer
    from unsloth_zoo.cpu import trainer as cpu_trainer
    from unsloth_zoo.cpu.trainer import _make_cpu_sft_trainer
    base = sft_trainer.SFTTrainer
    base = base.__mro__[1] if getattr(base, "_unsloth_cpu", False) else base
    cls = _make_cpu_sft_trainer(base)
    monkeypatch.setattr(sft_trainer, "SFTTrainer", cls)
    monkeypatch.setattr(cpu_trainer, "_CPUSFTTrainer", cls, raising = False)
    blob = tmp_path / "cls.pkl"
    blob.write_bytes(pickle.dumps(cls))
    script = "import pickle, sys; c = pickle.load(open(sys.argv[1], 'rb')); print('CPU', getattr(c, '_unsloth_cpu', False))"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "")
    env.pop("HF_TOKEN", None)
    env.pop("UNSLOTH_ALLOW_CPU", None)  # a real driverless host: not conftest's CUDA-shaped spoof (and ~10 s faster)
    done = subprocess.run([sys.executable, "-c", script, str(blob)], capture_output = True, text = True,
                          timeout = 300, env = env, cwd = str(tmp_path))
    assert "CPU True" in done.stdout, (done.stdout[-2000:], done.stderr[-3000:])


_CPU_SFT_SCRIPT = r'''
import math, os, sys
import torch
from datasets import Dataset
from unsloth_zoo.cpu import FastCPUModel, install_cpu_training_defaults
install_cpu_training_defaults()
from trl import SFTConfig, SFTTrainer
model_dir, out_dir = sys.argv[1], sys.argv[2]
resolved = []
model, tokenizer = FastCPUModel.from_pretrained(model_dir, max_seq_length = 32, load_in_4bit = False,
                                                dtype = torch.float32, on_model_resolved = resolved.append)
model = FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 4)
words = ["add", "one", "two", "three", "is", "the", "sum"]
rows = [" ".join(words[(i + j) % len(words)] for j in range(8)) for i in range(16)]
trainer = SFTTrainer(
    model = model, tokenizer = tokenizer, train_dataset = Dataset.from_dict({"text": rows}),
    args = SFTConfig(output_dir = out_dir, max_seq_length = 16, dataset_num_proc = 2, max_steps = 3,
                     per_device_train_batch_size = 4, learning_rate = 5e-3, logging_steps = 1,
                     report_to = [], save_strategy = "no", optim = "adamw_8bit"),
)
assert trainer.args.max_length == 16
trainer.train()
losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
model.save_pretrained(out_dir)
assert resolved == [model_dir], resolved
assert len(losses) == 3 and all(math.isfinite(x) for x in losses), losses
assert os.path.isfile(os.path.join(out_dir, "adapter_model.safetensors"))
# An unset max_length is the load's max_seq_length (32), as on GPU, not TRL's 1024; a set one wins.
long_rows = Dataset.from_dict({"text": [" ".join(words * 8)] * 4})
for kwargs, length in (({}, 32), ({"max_length": 8}, 8), ({"max_seq_length": 16}, 16)):
    built = SFTTrainer(model = model, tokenizer = tokenizer, train_dataset = long_rows,
                       args = SFTConfig(output_dir = out_dir, report_to = [], **kwargs))
    widths = {len(ids) for ids in built.train_dataset["input_ids"]}
    assert built.args.max_length == length and widths == {length}, (kwargs, built.args.max_length, widths)
for chosen in (8, 1024):
    chosen_later = SFTConfig(output_dir = out_dir, report_to = [])
    chosen_later.max_length = chosen
    built = SFTTrainer(model = model, tokenizer = tokenizer, train_dataset = long_rows, args = chosen_later)
    assert built.args.max_length == chosen, (chosen, built.args.max_length)
print("CPU_SFT_OK", losses)
'''


@pytest.mark.parametrize("serial_spawn", [False, True])
def test_cpu_lora_sft_end_to_end(tmp_path, serial_spawn):
    """SFTTrainer on FastCPUModel; with serial_spawn, dataset_num_proc = 1 (spawn re-imports __main__)."""
    import subprocess
    import sys
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    words = ["add", "one", "two", "three", "is", "the", "sum"]
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, **{w: i + 3 for i, w in enumerate(words)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    model_dir = tmp_path / "model"
    PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", eos_token = "</s>",
                            unk_token = "<unk>").save_pretrained(model_dir)
    _tiny_llama().save_pretrained(model_dir)
    tree = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "2", HF_HUB_OFFLINE = "1",
               PYTHONPATH = os.pathsep.join(filter(None, [tree, os.environ.get("PYTHONPATH")])))
    script = ["-c", _CPU_SFT_SCRIPT]
    if serial_spawn:
        script = tmp_path / "train.py"
        script.write_text('import multiprocess\nmultiprocess.set_start_method("spawn", force = True)\n'
                          + _CPU_SFT_SCRIPT.replace("dataset_num_proc = 2", "dataset_num_proc = 1"))
        script = [str(script)]
    done = subprocess.run([sys.executable, *script, str(model_dir), str(tmp_path / "out")],
                          capture_output = True, text = True, timeout = 600, env = env, cwd = str(tmp_path))
    assert done.returncode == 0 and "CPU_SFT_OK" in done.stdout, (done.stdout[-3000:], done.stderr[-5000:])


@pytest.mark.parametrize("single", ["<s> $A", "<s> $A </s>"])
def test_cpu_sft_text_rows_keep_one_bos_and_one_eos(tmp_path, single):
    """Chat-templated text keeps its own BOS and end token, plain text gets both once; stock TRL doubles them. A
    tokenizer appending EOS itself (`<s> $A </s>`) skips it on BOS-led rows, which are tokenized without specials."""
    from datasets import Dataset
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    from trl import SFTConfig
    from trl.trainer import sft_trainer
    from unsloth_zoo.cpu.trainer import _make_cpu_sft_trainer
    words = ["hi", "there", "<s>", "</s>", "<|im_end|>"]
    vocab = {"<pad>": 0, "<unk>": 1, **{w: i + 2 for i, w in enumerate(words)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    specials = [("<s>", vocab["<s>"]), ("</s>", vocab["</s>"])]
    backend.post_processor = processors.TemplateProcessing(single = single, special_tokens = specials)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", unk_token = "<unk>",
                                        bos_token = "<s>", eos_token = "</s>", additional_special_tokens = ["<|im_end|>"])
    base = sft_trainer.SFTTrainer
    base = base.__mro__[1] if getattr(base, "_unsloth_cpu", False) else base
    rows = ["<s> hi there", "hi there", "<s> hi <|im_end|>\n"]
    trainer = _make_cpu_sft_trainer(base)(
        model = _tiny_llama(), processing_class = tokenizer, train_dataset = Dataset.from_dict({"text": rows}),
        args = SFTConfig(output_dir = str(tmp_path), max_length = 16, report_to = [], use_cpu = True),
    )
    ids = [tokenizer.convert_ids_to_tokens(row["input_ids"]) for row in trainer.train_dataset]
    assert ids == [
        ["<s>", "hi", "there", "</s>"],
        ["<s>", "hi", "there", "</s>"],
        ["<s>", "hi", "<|im_end|>"],
    ], ids


def _cpu_sft_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    words = ["hi", "there", "<s>", "</s>", "<|im_end|>", "extra"]
    vocab = {"<pad>": 0, "<unk>": 1, **{w: i + 2 for i, w in enumerate(words)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(single = "<s> $A", special_tokens = [("<s>", vocab["<s>"])])
    return PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", unk_token = "<unk>",
                                   bos_token = "<s>", eos_token = "</s>", additional_special_tokens = ["<|im_end|>"])


def _cpu_sft_rows(tmp_path, dataset, **config):
    from trl import SFTConfig
    from trl.trainer import sft_trainer
    from unsloth_zoo.cpu.trainer import _make_cpu_sft_trainer
    tokenizer = _cpu_sft_tokenizer()
    base = sft_trainer.SFTTrainer
    base = base.__mro__[1] if getattr(base, "_unsloth_cpu", False) else base
    args = SFTConfig(output_dir = str(tmp_path), report_to = [], use_cpu = True, per_device_train_batch_size = 2,
                     max_steps = 1, **{"max_length": 16, **config})
    trainer = _make_cpu_sft_trainer(base)(
        model = _tiny_llama(), processing_class = tokenizer, train_dataset = dataset, args = args,
    )
    batch = next(iter(trainer.get_train_dataloader()))
    keep = batch["attention_mask"][0].bool()
    ids = tokenizer.convert_ids_to_tokens(batch["input_ids"][0][keep].tolist())
    labels = [i if i == -100 else tokenizer.convert_ids_to_tokens(i) for i in batch["labels"][0][keep].tolist()]
    return ids, labels, args


@pytest.mark.parametrize("text, expected", [
    ("<s> hi <|im_end|>\n", ["<s>", "hi", "<|im_end|>"]),
    ("hi there", ["<s>", "hi", "there", "</s>"]),
])
@pytest.mark.parametrize("stream", ["generator", "mapped", "in_memory"])
def test_cpu_sft_text_stream_without_columns_keeps_one_bos_and_one_eos(tmp_path, text, expected, stream):
    from datasets import Dataset, IterableDataset

    def rows():
        yield from [{"raw": text}] * 4
    field = "text"
    if stream == "generator":
        dataset = IterableDataset.from_generator(rows)
        dataset = dataset.map(lambda row: {"text": row["raw"]}, remove_columns = ["raw"])
    elif stream == "mapped":
        dataset = IterableDataset.from_generator(rows).map(lambda row: {"body": row["raw"]})
        field = "body"
    else:
        dataset = Dataset.from_list([{"text": text}] * 4)
    if stream != "in_memory":
        assert dataset.column_names is None
    ids, labels, _ = _cpu_sft_rows(tmp_path, dataset, dataset_text_field = field)
    assert ids == labels == expected, (ids, labels)


@pytest.mark.parametrize("case", ["clean", "mapped", "null", "field_prompt", "stream", "ended"])
def test_cpu_sft_prompt_completion_keeps_completion_eos_beside_text_column(tmp_path, case):
    from datasets import Dataset, IterableDataset
    rows = [{"prompt": "hi ", "completion": "there"}] * 4
    config = {}
    if case == "mapped":
        dataset = Dataset.from_dict({"text": ["hi there"] * 4}).map(
            lambda row: {"prompt": row["text"][:3], "completion": row["text"][3:]})
    elif case == "null":
        dataset = Dataset.from_list([{**row, "text": None} for row in rows])
    elif case == "field_prompt":
        dataset, config = Dataset.from_list(rows), {"dataset_text_field": "prompt"}
    elif case == "stream":
        def generate():
            yield from [{**row, "text": "extra extra"} for row in rows]
        dataset = IterableDataset.from_generator(generate)
    elif case == "ended":
        dataset = Dataset.from_list([{"prompt": "hi ", "completion": "there</s>", "text": "extra"}] * 4)
    else:
        dataset = Dataset.from_list(rows)
    ids, labels, args = _cpu_sft_rows(tmp_path, dataset, **config)
    assert ids == ["<s>", "hi", "there", "</s>"], ids
    assert labels == [-100, -100, "there", "</s>"], labels
    assert args.dataset_text_field == config.get("dataset_text_field", "text")


def _gpu_route_rows(tmp_path, dataset, **config):
    from types import SimpleNamespace
    from trl import SFTConfig
    from unsloth_zoo.dataset_utils import sft_prepare_dataset
    tokenizer = _cpu_sft_tokenizer()
    args = SFTConfig(output_dir = str(tmp_path), report_to = [], use_cpu = True, **{"max_length": 16, **config})
    row = next(iter(sft_prepare_dataset(SimpleNamespace(model = None, data_collator = None), dataset, tokenizer,
                                        args, False, None, "train")))
    labels = row.get("labels", row["input_ids"])
    if "completion_mask" in row:
        labels = [i if m else -100 for i, m in zip(row["input_ids"], row["completion_mask"])]
    return (tokenizer.convert_ids_to_tokens(row["input_ids"]),
            [i if i == -100 else tokenizer.convert_ids_to_tokens(i) for i in labels])


@pytest.mark.parametrize("case", ["mapped", "field_prompt", "stream"])
def test_cpu_sft_text_rows_may_keep_a_prompt_column(tmp_path, case):
    from datasets import Dataset, IterableDataset
    config = {}
    if case == "mapped":
        make = lambda: Dataset.from_list([{"prompt": "hi", "answer": "there"}] * 4).map(
            lambda row: {"text": row["prompt"] + " " + row["answer"]})
    elif case == "field_prompt":
        make, config = lambda: Dataset.from_list([{"prompt": "hi there"}] * 4), {"dataset_text_field": "prompt"}
    else:
        make = lambda: IterableDataset.from_generator(lambda: iter([{"prompt": "hi", "text": "hi there"}] * 4))
    ids, labels, _ = _cpu_sft_rows(tmp_path, make(), **config)
    assert ids == labels == ["<s>", "hi", "there", "</s>"], (ids, labels)
    assert (ids, labels) == _gpu_route_rows(tmp_path, make(), **config)


@pytest.mark.parametrize("case", ["messages", "string_prompt", "text", "stream"])
def test_cpu_sft_rollouts_may_keep_their_chat_prompt(tmp_path, monkeypatch, case):
    import sys
    from datasets import Dataset, IterableDataset
    plain = _cpu_sft_tokenizer

    def chat_tokenizer():
        tokenizer = plain()
        tokenizer.chat_template = "{{ bos_token }}{% for m in messages %}{{ ' ' + m['content'] }}{% endfor %}"
        return tokenizer
    monkeypatch.setattr(sys.modules[__name__], "_cpu_sft_tokenizer", chat_tokenizer)
    prompt = [{"role": "user", "content": "hi"}]
    messages = prompt + [{"role": "assistant", "content": "there"}]
    row = {"prompt": prompt, "messages": messages}
    if case == "string_prompt":
        row = {"prompt": "hi", "messages": messages}
    elif case == "text":
        row = {"prompt": prompt, "text": "hi there"}
    make = (lambda: IterableDataset.from_generator(lambda: iter([row] * 4))) if case == "stream" \
        else (lambda: Dataset.from_list([row] * 4))
    ids, labels, _ = _cpu_sft_rows(tmp_path, make())
    assert ids[:3] == ["<s>", "hi", "there"], ids
    assert (ids, labels) == _gpu_route_rows(tmp_path, make())


@pytest.mark.parametrize("case, max_length", [("short", 16), ("at_limit", 5), ("stream", 16), ("plain", 16)])
def test_cpu_sft_rendered_prompt_keeps_one_bos(tmp_path, case, max_length):
    from datasets import Dataset, IterableDataset
    prompt = "hi" if case == "plain" else "<s> hi"
    if case == "at_limit":
        prompt += " hi"
    rows = [{"prompt": prompt, "completion": " there"}] * 4
    make = (lambda: IterableDataset.from_generator(lambda: iter(rows))) if case == "stream" \
        else (lambda: Dataset.from_list(rows))
    ids, labels, _ = _cpu_sft_rows(tmp_path, make(), max_length = max_length)
    n_prompt = 3 if case == "at_limit" else 2
    assert ids == ["<s>"] + ["hi"] * (n_prompt - 1) + ["there", "</s>"], ids
    assert labels == [-100] * n_prompt + ["there", "</s>"], labels
    assert (ids, labels) == _gpu_route_rows(tmp_path, make(), max_length = max_length)


@pytest.mark.parametrize("extra", [
    {"prompt": ["hi"], "completion": ["there"]},
    {"messages": [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "there"}]]},
])
def test_cpu_sft_text_shortcut_defers_structured_rows_to_trl(extra):
    """TRL tokenizes prompt / completion and conversational columns over `text` (completion and assistant masks)."""
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import SFTConfig
    from unsloth_zoo.cpu.trainer import _tokenize_text_rows
    tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3ForCausalLM")
    dataset = Dataset.from_dict({"text": ["hi there"], **extra})
    args = SFTConfig(output_dir = "unused", report_to = [], use_cpu = True)
    assert _tokenize_text_rows(dataset, tokenizer, args, None) is dataset


@pytest.mark.parametrize("requested, seen", [(1, None), (0, None), (None, None), (4, 4), (True, True), (-1, -1)])
def test_serial_dataset_num_proc_maps_in_process(requested, seen):
    """Stock TRL sees None for a serial 0 / 1 during __init__; the caller's config keeps its value."""
    from types import SimpleNamespace
    from unsloth_zoo.cpu.trainer import _make_cpu_sft_trainer

    class FakeSFT:
        def __init__(self, model = None, args = None, **kwargs):
            self.seen = args.dataset_num_proc

    args = SimpleNamespace(dataset_num_proc = requested)
    trainer = _make_cpu_sft_trainer(FakeSFT)(model = None, args = args)
    assert type(trainer.seen) is type(seen) and trainer.seen == seen
    assert args.dataset_num_proc is requested

    class Failing(FakeSFT):
        def __init__(self, *a, **k):
            raise RuntimeError("boom")

    args = SimpleNamespace(dataset_num_proc = 1)
    with pytest.raises(RuntimeError):
        _make_cpu_sft_trainer(Failing)(None, args)
    assert args.dataset_num_proc == 1


def test_cpu_patches_rerun_after_the_model_load_and_before_lora(monkeypatch, tmp_path):
    import torch.nn as nn
    import transformers
    from unsloth_zoo.cpu import loader, runtime

    events = []
    monkeypatch.setattr(runtime, "apply_cpu_security_patches", lambda: events.append("patches") or [])

    class Stop(Exception):
        pass

    def load(*args, **kwargs):
        events.append("load")
        return nn.Linear(2, 2)

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.setattr(loader, "_clamp_to_learned_positions", lambda model, n: (_ for _ in ()).throw(Stop()))
    with pytest.raises(Stop):
        transformers.LlamaConfig(
            vocab_size = 32, hidden_size = 8, intermediate_size = 16, num_hidden_layers = 1,
            num_attention_heads = 2, num_key_value_heads = 1,
        ).save_pretrained(tmp_path)
        loader.FastCPUModel.from_pretrained(str(tmp_path), load_in_4bit = False)
    assert events[:2] == ["load", "patches"]

    events.clear()
    captured = _capture_cpu_lora_config(nn.Sequential(nn.Linear(4, 4)), target_modules = ["0"])
    assert events == ["patches"] and captured["target_modules"] == ["0"]


@pytest.mark.parametrize("max_length", [5, 16])
def test_cpu_sft_bos_and_eos_tokenizer_matches_gpu_route(tmp_path, max_length, monkeypatch):
    """BOS + EOS post-processor ("<s> $A </s>"): one BOS on a rendered prompt and supervised answer labels, as on GPU."""
    import sys
    from datasets import Dataset
    from tokenizers import processors
    module = sys.modules[__name__]
    plain = module._cpu_sft_tokenizer

    def bos_and_eos():
        tokenizer = plain()
        vocab = tokenizer.get_vocab()
        tokenizer.backend_tokenizer.post_processor = processors.TemplateProcessing(
            single = "<s> $A </s>", special_tokens = [("<s>", vocab["<s>"]), ("</s>", vocab["</s>"])])
        return tokenizer

    monkeypatch.setattr(module, "_cpu_sft_tokenizer", bos_and_eos)
    rows = lambda: Dataset.from_list([{"prompt": "<s> hi hi", "completion": " there"}] * 4)
    cpu = _cpu_sft_rows(tmp_path / "cpu", rows(), max_length = max_length)[:2]
    gpu = _gpu_route_rows(tmp_path / "gpu", rows(), max_length = max_length)
    assert tuple(cpu) == tuple(gpu), f"max_length = {max_length}: CPU ids / labels {cpu}, GPU route {gpu}"
    assert any(label != -100 for label in cpu[1]), f"max_length = {max_length}: every label masked {cpu[1]}"


def test_cpu_exports_skip_a_non_main_rank(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unsloth_zoo import llama_cpp
    from unsloth_zoo.cpu import loader
    wrote = []
    model = SimpleNamespace(save_pretrained = lambda *a, **k: wrote.append("adapter"))
    tokenizer = SimpleNamespace(save_pretrained = lambda *a, **k: wrote.append("tokenizer"))
    monkeypatch.setattr(loader, "_save_merged", lambda *a, **k: wrote.append("merged"))
    monkeypatch.setattr(llama_cpp, "install_llama_cpp", lambda **k: wrote.append("llama.cpp"))
    for method in ("lora", "merged_16bit"):
        out = loader.save_pretrained_merged(
            model, str(tmp_path / method), tokenizer, save_method = method, is_main_process = False,
        )
        assert out is None
    assert loader.save_pretrained_gguf(model, str(tmp_path / "gguf"), tokenizer, is_main_process = False) is None
    monkeypatch.setattr(loader, "push_to_hub_merged", lambda *a, **k: wrote.append("hub"))
    assert loader.save_pretrained_merged(model, "user/repo", tokenizer, push_to_hub = True, is_main_process = False) is None
    assert wrote == [] and list(tmp_path.iterdir()) == []
    monkeypatch.undo()
    monkeypatch.setattr(loader, "_refuse_public_repo_for_private_push", lambda *a, **k: wrote.append("hub"))
    monkeypatch.setattr(loader, "_merged_copy", lambda *a, **k: wrote.append("hub"))
    assert loader.push_to_hub_merged(model, "user/repo", tokenizer, is_main_process = False) is None
    assert wrote == []
    loader.save_pretrained_merged(model, str(tmp_path / "main"), tokenizer, save_method = "lora")
    assert wrote == ["adapter", "tokenizer"]
