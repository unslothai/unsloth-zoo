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

__all__ = ["FastCPUModel"]

import contextlib
import gc
import functools
import inspect
import itertools
import json
import os
import re
import shutil
import sys
import tempfile
import types
import warnings
import weakref

import torch
from unsloth_zoo.utils import is_activation_checkpointing as _is_activation_checkpointing
from unsloth_zoo.utils import _is_out_of_memory
from unsloth_zoo.lora_init_seed import seed_default_lora_init

from unsloth_zoo.private_staging import keep_mode, precreate_private_temp
from .runtime import (
    allow_heap_trim, available_ram, cpu_bf16_crashes, cpu_bf16_supported, cpu_bnb_4bit_supported, cpu_fp16_supported,
    kept_beside_steps, patch_bnb_cpu_dequant_4bit, room_for, room_for_copies,
)
from .dense_decode import dense_decode, release_answer_weights, release_kept_packs
from .fp16_decode import fp16_decode, fp16_decode_wanted, release_fp16_decode
from .onednn_decode import onednn_decode, release_onednn_decode
from .bnb_experts import (
    FusedExpertsSource, decode_expert, fuse_per_expert_entries, load_4bit_experts, per_expert_targets,
)
from .modelopt import decode_modelopt_weights, drop_modelopt_quantization_config, modelopt_format
from unsloth_zoo.quantization_skip_names import (
    patch_should_convert_module, stored_with_transformers_matching, transformers_skip_matching,
)
from .ops import (
    Bf16StoredLinear, _inner_model_name, patch_causal_conv1d_fallback, patch_chunked_causal_lm_loss, set_bf16_stored_dtype,
    patch_cpu_router_aux_ga, patch_weight_converter_kwargs,
    bf16_tables_wanted, keep_tables_in_bf16, map_tables_from_cache, release_mapped_tables, store_frozen_linears_in_bf16,
    widen_trainable_tables,
)

_DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# unsloth/Qwen3-0.6B-unsloth-bnb-4bit -> unsloth/Qwen3-0.6B
_PREQUANTIZED_SUFFIX = re.compile(r"(-unsloth)?-bnb-4bit$", re.IGNORECASE)


def _gguf_dequantize_config():
    """`GgufConfig(dequantize = True)` where transformers has a GGUF quantizer (5.17+), else None.

    Left at its default that quantizer keeps Qwen3.5 / LFM2 weights packed where the ggml kernel resolves, and for
    every other architecture stays attached with `is_trainable = False`, so Trainer refuses LoRA and full
    finetuning. Dequantizing drops it: the dense model a GGUF load gave before 5.17."""
    try:
        from transformers import GgufConfig
    except ImportError:
        return None
    if "dequantize" not in inspect.signature(GgufConfig.__init__).parameters:
        return None
    return GgufConfig(dequantize = True)


def _torchao_int_data(weight):
    """Stored codes of a TorchAO weight: Int8Tensor.qdata (torchao >= 0.15), else AffineQuantizedTensor's int_data."""
    data = getattr(weight, "qdata", None)
    return data if data is not None else getattr(getattr(weight, "tensor_impl", None), "int_data", None)


def _cpu_load_mode(model):
    """"4bit" (bitsandbytes), an attached quantizer's method while its weights stay packed (fp8, gguf), else "16bit"."""
    if getattr(model, "is_loaded_in_4bit", False):
        return "4bit"
    method = getattr(getattr(getattr(model, "hf_quantizer", None), "quantization_config", None), "quant_method", None)
    if method is None:
        return "16bit"
    # TorchAO wrappers report the compute dtype: a recipe that skipped every layer stays "16bit".
    if getattr(method, "value", method) == "torchao" and any(
        getattr(_torchao_int_data(p), "dtype", None) == torch.int8 for p in model.parameters()
    ):
        return "torchao"
    # A dequantizing quantizer can stay attached (transformers 4.57) over dense weights.
    packed = any(t.dtype != torch.bool and t.element_size() == 1
                 for t in itertools.chain(model.parameters(), model.buffers()))
    return str(getattr(method, "value", method)) if packed else "16bit"


# Files a tokenizer builds its vocabulary from (tokenizer_config.json alone gives transformers 5 an empty one).
_TOKENIZER_VOCAB_FILES = (
    "tokenizer.json", "tokenizer.model", "vocab.json", "vocab.txt", "spiece.model", "sentencepiece.bpe.model",
    "tekken.json",
)


def _has_tokenizer_files(model_name, revision = None, token = None, cache_dir = None, subfolder = None,
                         local_files_only = False):
    """Whether a folder or Hub repo ships a tokenizer vocabulary. GGUF repos often ship only config.json next to
    the .gguf files, whose metadata holds the tokenizer."""
    names = [os.path.join(subfolder, f) if subfolder else f for f in _TOKENIZER_VOCAB_FILES]
    if os.path.isdir(model_name):
        return any(os.path.isfile(os.path.join(model_name, n)) for n in names)
    if not local_files_only and os.environ.get("HF_HUB_OFFLINE", "0") in ("0", "", "false", "False"):
        try:
            from huggingface_hub import HfApi
            files = set(HfApi().list_repo_files(model_name, revision = revision, token = token))
            return any(n.replace(os.sep, "/") in files for n in names)
        except Exception:
            pass
    # Offline or the Hub is unreachable: what the cache holds.
    from huggingface_hub import try_to_load_from_cache
    for name in names:
        try:
            if isinstance(try_to_load_from_cache(model_name, name, cache_dir = cache_dir, revision = revision), str):
                return True
        except Exception:
            continue
    return False


# GPU-only kwargs never reach AutoModelForCausalLM.from_pretrained, whose __init__ rejects them.
_GPU_LOADER_KWARGS_IGNORED = (
    "load_in_4bit", "load_in_8bit", "quantization_config", "use_exact_model_name",
    "max_lora_rank", "gpu_memory_utilization", "float8_kv_cache", "random_state",
    "fix_tokenizer", "unsloth_tiled_mlp", "offload_embedding",
    "device_map_planner_kwargs", "float32_mixed_precision", "disable_log_stats",
    "fullgraph", "unsloth_force_compile", "text_only", "whisper_language", "whisper_task",
)
# Features the CPU cannot run: dropped when off, refused when set, never silently skipped.
_GPU_LOADER_KWARGS_REFUSED = {
    # The GPU route refuses CPU too: float8 GEMMs need fp8 tensor cores (compute capability 8.9+).
    "float8_training": "float8_training needs an NVIDIA GPU with compute capability 8.9+ (fp8 tensor cores)",
    "fp8_lora": "fp8 LoRA needs an NVIDIA GPU with compute capability 8.9+ (fp8 tensor cores)",
    "load_in_fp8": "load_in_fp8 needs an NVIDIA GPU",
    "qat_scheme": "qat_scheme (quantization aware training) is not supported on the CPU backend",
    "auto_model": "auto_model is not supported on the CPU backend, which loads AutoModelForCausalLM",
    "user_config": "user_config is not supported on the CPU backend",
    "target_parameters": "target_parameters is a get_peft_model option, not a from_pretrained one",
}


def _pop_gpu_loader_kwargs(kwargs):
    for key, reason in _GPU_LOADER_KWARGS_REFUSED.items():
        value = kwargs.pop(key, None)
        if value not in (None, False):
            raise NotImplementedError(f"Unsloth (CPU): {reason}; got {key} = {value!r}. Unset it to train on CPU.")
    for key in _GPU_LOADER_KWARGS_IGNORED:
        kwargs.pop(key, None)
    # GPU loaders take rope_scaling = None as "unchanged"; transformers would apply it to the config.
    if "rope_scaling" in kwargs and kwargs["rope_scaling"] is None:
        kwargs.pop("rope_scaling")


# fp32 weights + fp32 grads + AdamW's two fp32 states, per parameter.
_FP32_MASTER_BYTES_PER_PARAM = 16


def _multi_process():
    """True under a launcher with several training processes (torchrun, accelerate, Intel MPI, Open MPI, MVAPICH) or
    an initialized process group of several ranks."""
    from .runtime import _local_world_size
    if _local_world_size() > 1:
        return True
    for name in ("WORLD_SIZE", "PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "MV2_COMM_WORLD_SIZE"):
        try:
            if int(os.environ.get(name, "")) > 1:
                return True
        except ValueError:
            pass
    try:
        import torch.distributed as dist
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    except Exception:
        return False


def _loaded_parameter_count(model_name, token, revision, trust_remote_code, resize_vocab = None, /, **kwargs):
    try:
        from transformers import AutoConfig, PretrainedConfig
        config = kwargs.pop("config", None)
        if not isinstance(config, PretrainedConfig):
            config, _ = AutoConfig.from_pretrained(model_name, token = token, revision = revision,
                                                   trust_remote_code = trust_remote_code, return_unused_kwargs = True,
                                                   **kwargs)
    except Exception:
        return None
    vocab_size = resize_vocab
    if resize_vocab is not None:
        loaded = getattr(getattr(config, "get_text_config", lambda: config)(), "vocab_size", None)
        if isinstance(loaded, int) and not isinstance(loaded, bool):
            vocab_size = max(loaded, resize_vocab)
    return _dense_parameter_count(config, vocab_size = vocab_size)


def _fp32_master_fit(model_name, token, revision, trust_remote_code, resize_vocab = None, /, **kwargs):
    """(bytes, free RAM, fits) for float32 full finetuning: weights, grads and AdamW states within half the free RAM.
    None when the parameter count or the free RAM is unknown."""
    count = _loaded_parameter_count(model_name, token, revision, trust_remote_code, resize_vocab, **kwargs)
    available = available_ram()
    if count is None or available is None:
        return None
    needed = count * _FP32_MASTER_BYTES_PER_PARAM
    return needed, available, needed * 2 <= available


def _print_full_finetuning_precision(dtype, choice, fit = None):
    """One line on full finetuning precision. bfloat16 weights take AdamW's bfloat16 update directly, so updates below
    a weight's bfloat16 spacing round away (SmolLM2-135M, lr 2e-5, 4 steps: 3.9% of the weights changed, against
    99.99% with float32 master weights)."""
    gb = lambda value: f"{value / 1024 ** 3:.1f} GB"  # noqa: E731
    if choice == "fits":
        _print(f"full finetuning keeps float32 master weights and computes in bfloat16 autocast: float32 weights, grads "
               f"and AdamW states ({gb(fit[0])}) fit in RAM ({gb(fit[1])} free), and bfloat16 weights round away "
               "small updates. float32_mixed_precision = False (or dtype = torch.bfloat16) keeps bfloat16 weights.")
    elif choice == "forced":
        if dtype == torch.float32 and cpu_bf16_supported():
            _print("float32_mixed_precision = True: full finetuning keeps float32 weights and optimizer states, "
                   "computing in bfloat16 autocast.")
    elif dtype == torch.bfloat16:
        if choice in ("too_big", "distributed"):
            if choice == "distributed":
                reason = "several training processes each read their own free RAM and could pick different dtypes"
            elif fit is not None:
                reason = f"float32 weights, grads and AdamW states ({gb(fit[0])}) do not fit in RAM ({gb(fit[1])} free)"
            else:
                reason = "the float32 training state could not be sized"
            _print(f"bfloat16 full finetuning: {reason}, so weights stay bfloat16 and updates below a weight's "
                   "bfloat16 spacing can be rounded away at small learning rates. float32_mixed_precision = True "
                   "forces float32 master weights.")
        else:
            _print("bfloat16 full finetuning (your dtype / float32_mixed_precision): halves memory, but updates below "
                   "a weight's bfloat16 spacing can be rounded away at small learning rates. float32_mixed_precision "
                   "= True keeps float32 master weights.")


def _dtype_kwarg():
    # from_pretrained took `torch_dtype` before transformers 4.56; older ones drop `dtype` silently.
    from transformers import __version__
    from unsloth_zoo.utils import Version
    return "dtype" if Version(__version__) >= Version("4.56.0") else "torch_dtype"


_DTYPE_KWARG = _dtype_kwarg()


def _print(message):
    print(f"Unsloth (CPU): {message}")


def _bnb_dict(config):
    method = config.get("quant_method", "bitsandbytes")
    return str(getattr(method, "value", method)).lower() == "bitsandbytes"


def _bnb_4bit_config(config):
    """A caller's bitsandbytes 4-bit quantization config (object or dict), else None."""
    if isinstance(config, dict):
        if not _bnb_dict(config) or not config.get("load_in_4bit"):
            return None
        from transformers import BitsAndBytesConfig
        return BitsAndBytesConfig.from_dict(dict(config), return_unused_kwargs = False)
    if type(config).__name__ == "BitsAndBytesConfig" and getattr(config, "load_in_4bit", False):
        return config
    return None


def _bnb_8bit_config(config):
    if isinstance(config, dict):
        return _bnb_dict(config) and bool(config.get("load_in_8bit"))
    return type(config).__name__ == "BitsAndBytesConfig" and bool(getattr(config, "load_in_8bit", False))


def _dense_parameter_count(config, vocab_size = None):
    """Parameters of a dense decoder from its config (embeddings, attention, gated MLP), None when unknown, MoE, or a
    per-layer layout (list widths, per-layer embeddings) the formula does not cover. ``vocab_size`` overrides the
    config's (a pending resize)."""
    try:
        text = getattr(config, "get_text_config", lambda: config)()
        get = lambda name: getattr(text, name, None)  # noqa: E731
        if any(get(name) for name in ("num_experts", "num_local_experts", "n_routed_experts", "moe_intermediate_size",
                                      "vocab_size_per_layer_input", "hidden_size_per_layer_input")):
            return None
        hidden, layers = get("hidden_size"), get("num_hidden_layers")
        vocab = vocab_size if vocab_size is not None else get("vocab_size")
        heads = get("num_attention_heads") or 1
        head_dim = get("head_dim") or (hidden // heads if isinstance(hidden, int) and isinstance(heads, int) else None)
        kv_heads = get("num_key_value_heads") or heads
        intermediate = get("intermediate_size") or (4 * hidden if isinstance(hidden, int) else None)
        if not all(isinstance(value, int) and not isinstance(value, bool)
                   for value in (hidden, layers, vocab, heads, head_dim, kv_heads, intermediate)):
            return None
        kv = kv_heads * head_dim
        per_layer = hidden * heads * head_dim * 2 + 2 * hidden * kv + 3 * hidden * intermediate
        embeddings = vocab * hidden * (1 if getattr(config, "tie_word_embeddings", True) else 2)
        return embeddings + layers * per_layer
    except Exception:
        return None


def _16bit_weight_bytes(model_name, dtype, token, revision, trust_remote_code, **kwargs):
    available = available_ram()
    try:
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_name, token = token, revision = revision,
                                            trust_remote_code = trust_remote_code, **kwargs)
    except Exception:
        return None, available
    count = _dense_parameter_count(config)
    return (None if count is None else count * torch.empty((), dtype = dtype).element_size()), available


def _prefer_16bit_weights(model_name, dtype, token, revision, trust_remote_code, **kwargs):
    """4-bit dequantizes every weight (~12% slower on SmolLM2-135M); prefer 16-bit when it fits in 1/4 of free RAM."""
    if os.environ.get("UNSLOTH_CPU_LOAD_IN_4BIT", "").strip().lower() in ("1", "true", "yes", "on"):
        return None
    size, available = _16bit_weight_bytes(model_name, dtype, token, revision, trust_remote_code, **kwargs)
    if size is None or available is None:
        return None
    return size if size * 4 <= available else None


def _frozen_bf16_wanted(frozen_env):
    return frozen_env in ("1", "true", "yes", "on", "training") or (
        frozen_env not in ("0", "false", "no", "off") and not cpu_bf16_supported()
    )


def _unquantized_load_dtype(model_name, dtype, auto_dtype, frozen_env, config = None, **kwargs):
    if auto_dtype:
        stored = _config_dtype(config) if config is not None else _checkpoint_dtype(model_name, **kwargs)
        # Unknown: transformers reads it off the weights, so None (size unknown, no refusal).
        return (None if stored is None else dtype if stored == torch.float16 else stored), False
    if dtype == torch.float32 and _frozen_bf16_wanted(frozen_env) \
            and _checkpoint_dtype(model_name, **kwargs) == torch.bfloat16:
        return torch.bfloat16, True
    return dtype, False


def _fallback_weight_bytes(model_name, dtype, frozen_mixed, token, revision, trust_remote_code, /, **kwargs):
    """Count the built model's weights: the dense formula overestimates non-gated MLPs (OPT, Bloom)."""
    available = available_ram()
    try:
        from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig
        config = kwargs.pop("config", None)
        if not isinstance(config, PretrainedConfig):
            config, _ = AutoConfig.from_pretrained(model_name, token = token, revision = revision,
                                                   trust_remote_code = trust_remote_code, return_unused_kwargs = True,
                                                   **kwargs)
        with warnings.catch_warnings(), torch.device("meta"):
            warnings.simplefilter("ignore")
            model = AutoModelForCausalLM.from_config(config, trust_remote_code = trust_remote_code)
    except Exception:
        return None, available
    half = set()
    if frozen_mixed:  # as store_frozen_linears_in_bf16
        from .ops import _BF16_STORED_PROJECTIONS
        head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        half = {id(module.weight) for name, module in model.named_modules()
                if type(module) is torch.nn.Linear and module is not head
                and name.rsplit(".", 1)[-1] in _BF16_STORED_PROJECTIONS}
    width = 4 if frozen_mixed else torch.empty((), dtype = dtype).element_size()
    return sum(p.numel() * (2 if id(p) in half else width) for p in model.parameters()), available


def _no_cpu_4bit_message(model_name, dtype, frozen_mixed, token, revision, trust_remote_code, refuse = True, /,
                         **kwargs):
    import importlib.util
    if os.environ.get("UNSLOTH_CPU_LOAD_IN_4BIT", "").strip().lower() in ("0", "false", "no", "off"):
        why = "UNSLOTH_CPU_LOAD_IN_4BIT=0 turns 4-bit off"
    else:
        try:
            installed = importlib.util.find_spec("bitsandbytes") is not None
        except (ImportError, ValueError):
            installed = False
        why = ("bitsandbytes is not installed (pip install bitsandbytes for 4-bit on CPU)" if not installed
               else "bitsandbytes 4-bit does not work on this CPU")
    size, available = (None, None) if not refuse or dtype is None else \
        _fallback_weight_bytes(model_name, dtype, frozen_mixed, token, revision, trust_remote_code, **kwargs)
    if size is not None and available is not None and size > available:
        label = "bfloat16 / float32" if frozen_mixed else str(dtype).replace("torch.", "")
        raise RuntimeError(
            f"Unsloth: load_in_4bit = True, but {why}, and the {label} weights of {model_name} "
            f"({size / 1024 ** 3:.1f} GB) do not fit in the free RAM ({available / 1024 ** 3:.1f} GB). Make 4-bit work, "
            "pick a smaller model, or pass load_in_4bit = False to load 16-bit weights anyway."
        )
    return f"load_in_4bit = True, but {why}; loading 16-bit weights instead."


# float32 frozen weights may take at most this share of the free RAM (the rest: activations, LoRA, optimizer).
_FP32_FROZEN_RAM_SHARE = 0.25


def _fp32_frozen_storage_pays():
    """Apple Silicon, and x86 without native bf16 on Windows and on Linux CPUs with AVX-512. On x86 a bf16-stored weight's upcast on every
    forward, backward and decoded token was 30-34% of a 2-thread Qwen3-0.6B GRPO step (aten::copy_, Xeon 8370C /
    8573C), and float32 storage made GRPO 9-21% faster on Windows. On a Linux AVX-512 Xeon, decoding through float32
    weights was also faster than the per-call upcast (59 vs 101 ms per Qwen3-0.6B token pass). On AVX2-only Linux x86
    (EPYC 7763) decoding through float32 reads twice the bytes and GRPO was 1-6% slower, so bf16 storage stays there.
    An emulated x64 Python on Windows on ARM counts as x86 Windows: the upcast was 15.7% of its GRPO step and float32
    storage 11% faster. Apple Silicon: float32 storage made Qwen3-0.6B LoRA steps faster on an M5 Max (6 threads, A/A
    spread 0.3-1.1%): SFT 0.300 -> 0.288 s (-4.2%), DPO 0.722 -> 0.660 s (-8.7%), GRPO 2 x 16 1.527 -> 1.411 s (-7.6%;
    the rollouts no longer make their fp32 copy and store bf16 back). A native arm64 Python on Windows on ARM has no fast
    bf16 GEMM either (Cobalt 100: bf16 1.4 vs fp32 50 GFLOPS), so every call upcast: float32 storage made Qwen3-0.6B
    LoRA steps faster at 2 threads (A/A spread under 1%): SFT 3.68 -> 3.31 s (-10%), DPO 9.42 -> 8.65 s (-8%),
    GRPO 2 x 16 12.76 -> 8.83 s (-31%)."""
    from .runtime import cpu_machine
    machine = cpu_machine()
    if sys.platform == "darwin" and machine in ("arm64", "aarch64"):
        return True
    if sys.platform == "win32" and machine in ("arm64", "aarch64"):
        return True
    if machine not in ("amd64", "x86_64"):
        return False
    if sys.platform == "win32":
        return True
    if sys.platform.startswith("linux"):
        from .runtime import cpu_flags
        return "avx512f" in cpu_flags()
    return False


def _fp32_model_fits(model_name, token, revision, trust_remote_code, resize_vocab = None, /, **kwargs):
    if _multi_process():
        return False
    count = _loaded_parameter_count(model_name, token, revision, trust_remote_code, resize_vocab, **kwargs)
    available = available_ram()
    return count is not None and available is not None and 4 * count <= _FP32_FROZEN_RAM_SHARE * available


def _merged_16bit_dtype(model):
    """Prefer the checkpoint's own 16-bit dtype: float16 would turn bfloat16 values past 65504 into inf."""
    if getattr(model, "_unsloth_cpu_requested_dtype", None) == torch.bfloat16:
        return torch.bfloat16
    checkpoint = getattr(model, "_unsloth_cpu_checkpoint_dtype", None)
    if checkpoint in (torch.bfloat16, torch.float16):
        return checkpoint
    return torch.bfloat16 if cpu_bf16_supported() else torch.float16


def _kept_fp32(model):
    """Predicate for params a 16-bit save keeps in fp32, as on GPU (_cast_state_dict_16bit): 16-bit rounding can change MoE expert picks."""
    names = {name for module in model.modules() for name in getattr(module, "_keep_in_fp32_modules_strict", None) or ()}
    pattern = "|".join(rf"(^|\.){re.escape(name)}($|\.)" for name in sorted(names))
    return re.compile(pattern).search if names else (lambda name: None)


def _cast_16bit(model, target):
    kept = _kept_fp32(model)
    tensors = lambda: itertools.chain(model.named_parameters(), model.named_buffers())
    fp32 = {name: t.data for name, t in tensors() if t.dtype == torch.float32 and kept(name)}
    model = model.to(target)
    for name, t in tensors():
        if name in fp32:
            t.data = fp32[name]
    return model


def _fp32_weights_fit(model_name, token, revision, trust_remote_code, **kwargs):
    """(bytes, free RAM) when float32 frozen storage pays on this host (``_fp32_frozen_storage_pays``) and the whole
    model in float32 takes at most a quarter of the free RAM, else None (also when either is unknown). Then the frozen
    projections are kept in float32 instead of bfloat16, at 2 more bytes per frozen weight. None under several training
    processes: each would read the same free RAM for its own copy."""
    if not _fp32_frozen_storage_pays() or _multi_process():
        return None
    try:
        from transformers import AutoConfig
        config = kwargs.get("config")
        if config is None:
            config = AutoConfig.from_pretrained(model_name, token = token, revision = revision,
                                                trust_remote_code = trust_remote_code,
                                                **{k: v for k, v in kwargs.items() if k != "config"})
    except Exception:
        return None
    count = _dense_parameter_count(config)
    available = available_ram()
    if count is None or available is None:
        return None
    size = 4 * count
    return (size, available) if size <= _FP32_FROZEN_RAM_SHARE * available else None


def _checkpoint_dtype(model_name, **kwargs):
    """The dtype the checkpoint's weights are stored in, from its config (None when unknown)."""
    try:
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_name, **kwargs)
    except Exception:
        return None
    return _config_dtype(config)


def _stored_checkpoint_dtype(model_name, **kwargs):
    """_checkpoint_dtype from the raw config.json: AutoConfig with trust_remote_code would run the config's code
    again, without the caller's code_revision pin."""
    try:
        from transformers import PretrainedConfig
        config, _ = PretrainedConfig.get_config_dict(model_name, **kwargs)
    except Exception:
        return None
    for cfg in (config, config.get("text_config") or {}):
        value = cfg.get("dtype") or cfg.get("torch_dtype")
        if isinstance(value, str):
            value = getattr(torch, value.replace("torch.", ""), None)
        if isinstance(value, torch.dtype):
            return value
    return None


def _config_dtype(config):
    for cfg in (config, getattr(config, "get_text_config", lambda: config)()):
        value = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None)
        if isinstance(value, str):
            value = getattr(torch, value.replace("torch.", ""), None)
        if isinstance(value, torch.dtype):
            return value
    return None


# Where composite configs keep the language model's config (and so its quantization_config).
_SUB_CONFIG_KEYS = ("text_config", "language_config", "llm_config", "decoder", "generator")


def _quant_config_of(config):
    """The quantization_config in ``config`` (a dict or a PretrainedConfig) as a dict, from its root or a language-model
    sub-config, else None."""
    def field(holder, name):
        return holder.get(name) if isinstance(holder, dict) else getattr(holder, name, None)

    if config is None:
        return None
    for holder in (config, *(field(config, key) for key in _SUB_CONFIG_KEYS)):
        if holder is None:
            continue
        quant = field(holder, "quantization_config")
        if quant is not None and not isinstance(quant, dict):
            quant = quant.to_dict() if hasattr(quant, "to_dict") else {"quant_method": getattr(quant, "quant_method", None)}
        method = quant.get("quant_method") if isinstance(quant, dict) else None
        if method:
            return quant
    return None


def _quant_method_of(config):
    method = (_quant_config_of(config) or {}).get("quant_method")
    return str(getattr(method, "value", method)).lower() if method else None


def _checkpoint_quant_method(model_name, config = None, **kwargs):
    return _quant_method_of({"quantization_config": _checkpoint_quant_config(model_name, config, **kwargs)})


def _checkpoint_quant_config(model_name, config = None, **kwargs):
    """The quantization_config the checkpoint ships as a dict, else None. An explicit ``config`` is what the
    model load uses, so it decides; ``kwargs`` carry the hub arguments (``subfolder`` included)."""
    if config is not None and not isinstance(config, (str, os.PathLike)):
        return _quant_config_of(config)
    try:
        from transformers import PretrainedConfig

        config_dict, _ = PretrainedConfig.get_config_dict(config or model_name, **kwargs)
    except Exception:
        return None
    return _quant_config_of(config_dict) if isinstance(config_dict, dict) else None


def _checkpoint_keys(model_name, token = None, revision = None, subfolder = None, variant = None, **hub_kwargs):
    from safetensors import safe_open
    from transformers.utils import cached_file

    def resolve(filename):
        return cached_file(model_name, filename, subfolder = subfolder or "", token = token, revision = revision,
                           _raise_exceptions_for_missing_entries = False, **hub_kwargs)

    suffix = f".{variant}" if variant else ""
    try:
        index = resolve(f"model.safetensors.index{suffix}.json")
        if index:
            with open(index) as f:
                return list(json.load(f)["weight_map"])
        with safe_open(resolve(f"model{suffix}.safetensors"), framework = "pt") as f:
            return list(f.keys())
    except Exception:
        return []


_BNB_STATE_KEY = re.compile(r"(.+)\.(?:weight\.quant_state\.bitsandbytes__\w+|SCB)$")


def _keeps_transformers_matching(model_name, config, token, revision, probe_kwargs, variant = None):
    """A quantized checkpoint is rebuilt with the matching it was saved with. CPU saves made before
    patch_should_convert_module hold routers and vision towers in 4-bit."""
    quant = _checkpoint_quant_config(model_name, config = config, token = token, revision = revision, **probe_kwargs)
    if quant is None:
        return False
    if _quant_method_of({"quantization_config": quant}) != "bitsandbytes":
        return True
    skips = quant.get("llm_int8_skip_modules")
    if not skips:
        return False
    keys = _checkpoint_keys(model_name, token = token, revision = revision, variant = variant, **probe_kwargs)
    return stored_with_transformers_matching([m[1] for m in map(_BNB_STATE_KEY.match, keys) if m], skips)


def _prequantized_head_skips(model_name, kwargs, token, revision, trust_remote_code, probe_kwargs):
    """transformers keeps a pre-quantized checkpoint's own bitsandbytes config, so a stored skip list without the new
    score / classifier head builds it as a packed uint8 Linear4bit ("normal_kernel_cpu" not implemented for 'Byte').
    Adds both names on a config copy in kwargs["config"]; the caller's config object is never mutated. Returns True
    when that config was built here (no config object from the caller)."""
    import copy
    from transformers import AutoConfig
    config = kwargs.get("config")
    loaded = config is None or isinstance(config, (str, os.PathLike))
    if loaded:
        code_revision = {"code_revision": kwargs["code_revision"]} if kwargs.get("code_revision") else {}
        config = AutoConfig.from_pretrained(config or model_name, token = token, revision = revision,
                                            trust_remote_code = trust_remote_code, **probe_kwargs, **code_revision)
    quant = getattr(config, "quantization_config", None)
    skips = quant.get("llm_int8_skip_modules") if isinstance(quant, dict) else getattr(
        quant, "llm_int8_skip_modules", None)
    if skips is None or {"score", "classifier"}.issubset(skips):
        return False
    config = copy.deepcopy(config)
    quant = config.quantization_config
    merged = list(dict.fromkeys([*skips, "score", "classifier"]))
    if isinstance(quant, dict):
        quant["llm_int8_skip_modules"] = merged
    else:
        quant.llm_int8_skip_modules = merged
    if loaded:
        # Config fields in kwargs (use_cache, attention_dropout) move onto it: beside config= transformers hands them
        # to the model constructor. Label fields stay for _causal_lm_from_pretrained (num_labels rebuilds id2label),
        # rope_scaling for the RoPE resolver (from_pretrained moves it here if the resolver leaves it).
        keep = {"dtype", "torch_dtype", "quantization_config", "attn_implementation", "_attn_implementation",
                "rope_scaling", "num_labels", "id2label", "label2id", "problem_type"}
        fields = config.to_dict()
        for key in [k for k in kwargs if k in fields and k not in keep]:
            setattr(config, key, kwargs.pop(key))
    kwargs["config"] = config
    return loaded


def _checkpoint_model_types(model_name, config = None, **kwargs):
    """All model_types in the checkpoint (sub-configs included), read without remote code; an explicit config wins."""
    try:
        if config is not None and not isinstance(config, (str, os.PathLike)):
            config_dict = config if isinstance(config, dict) else config.to_dict()
        else:
            from transformers import PretrainedConfig
            config_dict, _ = PretrainedConfig.get_config_dict(config or model_name, **kwargs)
    except Exception:
        return []
    found, stack = [], [config_dict]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            value = item.get("model_type")
            if isinstance(value, str) and value not in found:
                found.append(value)
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return found


def _with_extra_skip_modules(quantization_config, extra):
    """Returns the config with ``extra`` added to llm_int8_skip_modules; the caller's object is never mutated."""
    if not extra:
        return quantization_config
    current = getattr(quantization_config, "llm_int8_skip_modules", None)
    if current is None:
        from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES
        merged = list(SKIP_QUANTIZATION_MODULES)
    else:
        merged = list(current)
    missing = [m for m in extra if m not in merged]
    if current is not None and not missing:
        return quantization_config
    import copy
    config = copy.deepcopy(quantization_config)
    config.llm_int8_skip_modules = merged + missing
    return config


_QUANTIZED_COMPANIONS = (".weight_scale_inv", ".activation_scale", ".weight_scale", ".weight_zero_point",
                         ".weight_global_scale", ".weight_shape")


def _is_fp8_dequantize(op):
    # By type name, without importing transformers' finegrained_fp8 / compressed_tensors. The latter also decodes NVFP4.
    return type(op).__name__ in ("Fp8Dequantize", "CompressedTensorsDequantize", "DecompressExperts")


def _has_fp8_dequantize_conversion(model):
    """True when a load conversion of ``model`` dequantizes FP8 (transformers' Fp8Dequantize operation)."""
    try:
        return any(
            _is_fp8_dequantize(op)
            for conversion in getattr(model, "_weight_conversions", None) or ()
            for op in getattr(conversion, "operations", None) or ()
        )
    except Exception:
        return False


def _drop_fp8_dequantize_conversions(model):
    """Mirror of unsloth.models.loader_utils._drop_fp8_dequantize_conversions (unimportable without Triton)."""
    conversions = getattr(model, "_weight_conversions", None)
    if not conversions:
        return 0

    def _strip(pattern):
        return pattern[:-1] if pattern.endswith("$") else pattern

    def _targets(conversion):
        return tuple(_strip(p) for p in getattr(conversion, "_original_target_patterns", None) or [])

    def _sources(patterns):
        patterns = {re.sub(r"\.weight_packed$", ".weight", _strip(p)) for p in patterns or []}
        return tuple(sorted(p for p in patterns if not p.endswith(_QUANTIZED_COMPANIONS)))

    def _source_forms(conversion):
        return {
            _sources(getattr(conversion, "_original_source_patterns", None)),
            _sources(getattr(conversion, "source_patterns", None)),
        }

    def _ops(conversion):
        operations = getattr(conversion, "operations", None) or []
        return tuple(type(op).__name__ for op in operations if not _is_fp8_dequantize(op))

    def _signature(conversion):
        return (
            type(conversion),
            getattr(conversion, "scope_prefix", None),
            min(_source_forms(conversion)),
            _targets(conversion),
            _ops(conversion),
        )

    def _has_dequant(conversion):
        return any(_is_fp8_dequantize(op) for op in getattr(conversion, "operations", None) or [])

    plain = None
    kept, changed = [], 0
    retained = {_signature(c) for c in conversions if not _has_dequant(c)}
    for conversion in conversions:
        operations = getattr(conversion, "operations", None) or []
        if not _has_dequant(conversion):
            kept.append(conversion)
            continue
        if getattr(getattr(model, "config", None), "quantization_config", None) is None:
            model._unsloth_fp8_dequantized = True
        if all(_is_fp8_dequantize(op) for op in operations):
            changed += 1
            continue
        if plain is None:
            try:
                from transformers.conversion_mapping import get_model_conversion_mapping

                plain = get_model_conversion_mapping(model, None, None)
            except Exception:
                plain = []
        # Dequantization can lose scope_prefix; restore every matching scoped counterpart.
        scope = getattr(conversion, "scope_prefix", None)
        sources = _source_forms(conversion)
        matches = [
            c
            for c in plain
            if type(c) is type(conversion)
            and _targets(c) == _targets(conversion)
            and _source_forms(c) & sources
            and _ops(c) == _ops(conversion)
            and (scope is None or getattr(c, "scope_prefix", None) == scope)
        ]
        if not matches:
            _print(
                "an fp8 load conversion has no 16bit counterpart; a merged save may write fp8 weights for "
                f"{list(_targets(conversion))}."
            )
            kept.append(conversion)
            continue
        for match in matches:
            signature = _signature(match)
            if signature not in retained:
                retained.add(signature)
                kept.append(match)
        changed += 1
    if changed:
        model._weight_conversions = kept
    return changed


def _drop_reverse_fp8_conversions(model):
    """Drop kept Fp8Dequantize conversions, which a merged save reverses into FP8 bytes without FP8 metadata."""
    if _is_compressed_tensors(model) or not _has_fp8_dequantize_conversion(model):
        return 0  # an INT4 / INT8 model stays quantized
    try:
        return _drop_fp8_dequantize_conversions(model)
    except Exception as error:
        _print(f"could not drop the reverse fp8 conversions ({error}); a merged save may write fp8 weights.")
        return 0


def _parse_dtype(dtype):
    if isinstance(dtype, str):
        resolved = getattr(torch, dtype.strip().lower().removeprefix("torch."), None)
        if isinstance(resolved, torch.dtype):
            return resolved
    elif dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    raise ValueError(f"Unsloth: unknown dtype {dtype!r}. Use a torch dtype such as 'bfloat16' or 'float32', or 'auto'.")


def _resolve_dtype(dtype):
    dtype = _parse_dtype(dtype)
    if dtype is None:
        return torch.bfloat16 if cpu_bf16_supported() else torch.float32
    if dtype == torch.float16:
        # fp16 GEMMs are emulated on almost every CPU and fp16 training needs a grad scaler.
        replacement = torch.bfloat16 if cpu_bf16_supported() else torch.float32
        _print(f"float16 is slow and unstable on CPU, using {replacement} instead.")
        return replacement
    return dtype


def _compile_layers(model):
    """torch.compile (Inductor C++) per decoder layer: one graph reused by every layer."""
    # transformers 4.x Gemma 3 text declares base_model_prefix "language_model" but keeps its decoder in `model`.
    name = _inner_model_name(model)
    layers = getattr(getattr(model, name, None), "layers", None) if name is not None else None
    if layers is None:
        return 0
    dynamic = os.environ.get("UNSLOTH_CPU_COMPILE_DYNAMIC", "1") == "1"
    for layer in layers:
        layer.compile(dynamic = dynamic)
    _fall_back_to_eager_on_compile_error(layers)
    from .ops import drop_right_pad_mask_before_compiled_layers
    drop_right_pad_mask_before_compiled_layers(getattr(model, name))
    return len(layers)


def _is_control_flow(error):
    """Deliberate torch exception: _StopRecomputationError ends non-reentrant recompute early."""
    import torch.utils.checkpoint as checkpoint
    stop = getattr(checkpoint, "_StopRecomputationError", None)
    return stop is not None and isinstance(error, stop)


def _first_error_line(error, limit):
    """Dynamo's BackendCompilerFailed reads "backend='inductor' raised:" on its first line; the cause is the next one."""
    lines = [line.strip() for line in str(error).strip().splitlines() if line.strip()]
    if len(lines) > 1 and lines[0].endswith(":"):
        return f"{lines[0]} {lines[1]}"[:limit]
    return lines[0][:limit] if lines else ""


@contextlib.contextmanager
def _backward_lowered_in_forward():
    """AOTAutograd lowers the backward graph lazily, at the first backward, when the forward saves no symbolic sizes,
    and re-defers it after a failed eager attempt otherwise; a backward that cannot build would then raise from
    loss.backward(), out of reach of the fallback. Forcing the lowering into the forward call puts it inside it.
    Entered only with grad enabled (no backward graph otherwise), so generate() and eval skip it."""
    config = getattr(getattr(torch, "_functorch", None), "config", None)
    if config is None or not hasattr(config, "force_non_lazy_backward_lowering"):
        yield  # older torch: a backward lowering error still surfaces in backward
        return
    previous = config.force_non_lazy_backward_lowering
    config.force_non_lazy_backward_lowering = True
    try:
        yield
    finally:
        config.force_non_lazy_backward_lowering = previous


def _in_backward():
    """True inside autograd's backward pass, where checkpointing recomputes a layer's forward."""
    current = getattr(torch._C, "_current_graph_task_id", None)
    try:
        return current is not None and current() != -1
    except Exception:
        return False


_CACHE_KWARGS = ("past_key_values", "past_key_value", "layer_past", "cache_params", "past_key_values_cache")


def _carries_cache(args, kwargs):
    """A decoder layer call that would write into a KV / state cache."""
    if any(kwargs.get(name) is not None for name in _CACHE_KWARGS):
        return True
    try:
        from transformers.cache_utils import Cache
    except Exception:
        return False
    return any(isinstance(value, Cache) for value in (*args, *kwargs.values()))


def _checkpoints_inside_forward(layer):
    """transformers' GradientCheckpointingLayer opens its checkpoint in __call__ up to 5.22 and wraps ``forward`` from
    5.23 on (module hooks stay outside the checkpoint), so a compiled layer call then carries its own checkpoint."""
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:
        return False
    # __init_subclass__, not a missing __call__: temporary_patches.misc installs its own __call__ on every version.
    return isinstance(layer, GradientCheckpointingLayer) and "__init_subclass__" in GradientCheckpointingLayer.__dict__


class _RestartEagerly(Exception):
    """Raised out of a layer's failed compiled call so its __call__ reruns the whole call, checkpoint included."""


_RESTARTABLE_CLASSES = {}


def _restartable(layer):
    """Gives ``layer`` a __call__ that reruns itself once on _RestartEagerly. transformers' GradientCheckpointingLayer
    opens the checkpoint in __call__, so the rerun gets a fresh checkpoint instead of one still holding what a
    partly compiled forward (a graph break, then a segment that fails to compile) saved before the failure."""
    cls = type(layer)
    if getattr(cls, "_unsloth_restartable", False):
        return
    sub = _RESTARTABLE_CLASSES.get(cls)
    if sub is None:
        def __call__(self, *args, **kwargs):
            self.__dict__["_unsloth_restart_depth"] = self.__dict__.get("_unsloth_restart_depth", 0) + 1
            try:
                try:
                    return cls.__call__(self, *args, **kwargs)
                except _RestartEagerly as error:
                    # The aborted checkpoint's generator still holds its saved-tensor hooks (non-reentrant
                    # checkpoint never closes it when the function raises) and the traceback keeps it alive: drop
                    # both before the retry, or its tensors land in the aborted frame and backward raises.
                    error.__traceback__ = None
                    del error
                gc.collect()
                return cls.__call__(self, *args, **kwargs)
            finally:
                self.__dict__["_unsloth_restart_depth"] -= 1
        sub = type(cls.__name__, (cls,), {
            "__call__": __call__, "_unsloth_restartable": True,
            "__module__": cls.__module__, "__qualname__": cls.__qualname__,
        })
        _RESTARTABLE_CLASSES[cls] = sub
    layer.__class__ = sub


class _GraphToken:
    """Pinned on an autograd node's metadata: its weak reference dies with that graph."""


def _fall_back_to_eager_on_compile_error(layers):
    """The toolchain probe compiles one small kernel; a decoder layer can still fail to trace or build (an op or a
    patched module Dynamo / Inductor cannot handle; Dynamo can raise plain AssertionErrors). The first failure of a
    compiled call drops every layer back to eager and restarts that layer call eagerly (its checkpoint included, so
    nothing a compiled segment saved before the failure stays behind), so a genuine model error still raises, now
    from eager code. A layer whose compiled forward is still waiting for its checkpoint recomputation
    (an earlier layer of the same step) replays it compiled once more: an eager recompute saves different tensors
    and checkpointing raises CheckpointError. It goes eager after that."""
    layers = list(layers)
    state = {"eager": False}
    # id(layer) -> one entry per compiled checkpointed forward whose backward has not recomputed it yet, keyed by
    # its first tensor input: two checkpoints of one layer can be outstanding, and only the compiled one replays
    # compiled (an eagerly retried one must recompute eagerly).
    pending = {}
    # id(layer) -> weak references to tokens pinned on the autograd graph (grad_fn.metadata) of forwards rerun eagerly
    # after an out-of-memory compiled call: a token lives exactly as long as that forward's graph, so as long as its
    # checkpoint can still recompute (retain_graph included). While any lives the layer runs eagerly, as after a
    # compile failure, and a recomputation that matches no queued compiled forward replays eagerly too, so checkpoints
    # never mix modes; once every such graph is freed the layer compiles again.
    eager_window = {}

    def tensor_leaves(value):
        # Tensors inside lists / tuples / dicts (and model outputs pytree knows), in order.
        try:
            from torch.utils._pytree import tree_leaves
            values = tree_leaves(value)
        except Exception:
            values = value if isinstance(value, (list, tuple)) else [value]
        return [v for v in values if isinstance(v, torch.Tensor)]

    def first_tensor(args, kwargs = None):
        # Positional first, then keyword inputs (checkpoint(layer, hidden_states = x)).
        values = tensor_leaves((args, kwargs or {}))
        return values[0] if values else None

    def remember(key, args, kwargs = None):
        x = first_tensor(args, kwargs)
        entry = (None, None, None) if x is None else (weakref.ref(x), x.data_ptr(), tuple(x.shape))
        entries = pending.setdefault(key, [])
        entries.append(entry)
        del entries[:-64]  # forwards never backpropagated (grad-enabled eval) must not pile up

    def window_open(key):
        entries = eager_window.get(key)
        if entries:
            entries[:] = [ref for ref in entries if ref() is not None]
        return bool(entries)

    def take(key, args, kwargs = None):
        entries = pending.get(key)
        if not entries:
            return False
        x = first_tensor(args, kwargs)
        for index in range(len(entries) - 1, -1, -1):
            ref, ptr, shape = entries[index]
            alive = None if ref is None else ref()
            if (
                ref is None
                or x is None
                or alive is x
                # reentrant checkpointing recomputes on detached copies: same storage and shape
                or (alive is None and ptr == x.data_ptr() and shape == tuple(x.shape))
            ):
                del entries[index]
                return True
        return False

    def drop(layer):
        if not pending.get(id(layer)):
            layer._compiled_call_impl = None

    def disable(error):
        if not state["eager"]:
            state["eager"] = True
            _print(f"torch.compile failed on a decoder layer ({type(error).__name__}: "
                   f"{_first_error_line(error, 160)}), training eagerly.")
        for layer in layers:
            drop(layer)

    def eager_once(key, layer, args, kwargs):
        out = layer._call_impl(*args, **kwargs)
        if not _in_backward() and checkpointed(layer):
            # One token on every output's graph: it lives while any output can still be backpropagated.
            token, pinned = _GraphToken(), False
            for value in tensor_leaves(out):
                metadata = getattr(getattr(value, "grad_fn", None), "metadata", None)
                if isinstance(metadata, dict):
                    metadata.setdefault("_unsloth_eager_retry", []).append(token)
                    pinned = True
            if pinned:
                window_open(key)  # prune freed graphs
                eager_window.setdefault(key, []).append(weakref.ref(token))
        return out

    def checkpointed(layer):
        # Only a checkpoint opened around the layer call recomputes through it. transformers >= 5.23 checkpoints
        # inside forward instead, so the recomputation never comes back here and there is nothing to replay.
        if _checkpoints_inside_forward(layer):
            return False
        return torch.is_grad_enabled() and layer.training and getattr(layer, "gradient_checkpointing", True)

    for layer in layers:
        compiled = layer._compiled_call_impl
        if compiled is None:
            continue

        def guarded(*args, _compiled = compiled, _layer = layer, **kwargs):
            key = id(_layer)
            backward = _in_backward()
            if backward and take(key, args, kwargs = kwargs):
                # Checkpoint recomputation of a compiled forward: replay it compiled, as the forward saved it.
                if state["eager"]:
                    drop(_layer)
                return _compiled(*args, **kwargs)
            if backward and window_open(key):
                # Not a queued compiled forward while eager retries are outstanding: every forward since ran eagerly,
                # so this recomputation does too.
                return _layer._call_impl(*args, **kwargs)
            if _layer.__dict__.pop("_unsloth_eager_once", False) or (not backward and window_open(key)):
                return eager_once(key, _layer, args, kwargs)  # the restart after an out-of-memory compiled call
            if state["eager"] or _carries_cache(args, kwargs):
                # A KV cache is mutated in place (update() appends): a compiled segment that ran before a later one
                # failed could not be undone by a retry, so cached forwards (inference) always run eagerly.
                return _layer._call_impl(*args, **kwargs)
            try:
                if not torch.is_grad_enabled():
                    out = _compiled(*args, **kwargs)
                else:
                    with _backward_lowered_in_forward():
                        out = _compiled(*args, **kwargs)
            except Exception as error:
                if _is_control_flow(error) or isinstance(error, _RestartEagerly):
                    raise
                if _is_out_of_memory(error):
                    # Not a compile failure: this call reruns eagerly (restarted like below), the next one compiles.
                    if not backward and _layer.__dict__.get("_unsloth_restart_depth", 0) > 0:
                        _layer.__dict__["_unsloth_eager_once"] = True
                        raise _RestartEagerly() from error
                    return eager_once(key, _layer, args, kwargs)
                disable(error)
                if not backward and _layer.__dict__.get("_unsloth_restart_depth", 0) > 0:
                    # A compiled segment before a graph break may already have saved tensors into this call's
                    # checkpoint: start the call over (eager now) rather than rerun inside it.
                    raise _RestartEagerly() from error
                return _layer._call_impl(*args, **kwargs)
            if not backward and checkpointed(_layer):
                remember(key, args, kwargs = kwargs)
            return out

        layer._compiled_call_impl = guarded
        try:
            _restartable(layer)
        except TypeError:
            pass  # a class that cannot be subclassed / reassigned keeps the in-place eager rerun


def _python_is_arm64():
    # cpu_machine, not platform.machine: an emulated x64 Python on Windows on Arm needs the x64 compiler.
    from .runtime import cpu_machine
    return cpu_machine() in ("arm64", "aarch64")


def _msvc_targets_this_machine(cl):
    """cl.exe sits in bin\\Host<host>\\<target>: an x64-targeting cl builds kernels an ARM64 Python cannot load."""
    return not _python_is_arm64() or os.path.basename(os.path.dirname(cl)).lower() == "arm64"


def _load_msvc_environment():
    """Windows: Inductor needs `cl` on PATH (a Developer Prompt); load the Visual Studio environment for this
    machine (vcvars64.bat on x64; vcvarsall arm64, else the x64-hosted arm64 cross compiler, on Windows on Arm,
    where the x64 compiler's objects fail to link: LNK4272 / LNK1120). True if a cl for this machine is reachable."""
    import shutil
    import subprocess
    cl = shutil.which("cl")
    if cl and _msvc_targets_this_machine(cl):
        return True
    arm = _python_is_arm64()
    root = os.environ.get("ProgramFiles(x86)") or r"C:\Program Files (x86)"
    vswhere = os.path.join(root, "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if not os.path.isfile(vswhere):
        return False
    hidden = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    component = "Microsoft.VisualStudio.Component.VC.Tools." + ("ARM64" if arm else "x86.x64")
    try:
        done = subprocess.run(
            [vswhere, "-latest", "-products", "*", "-requires", component, "-property", "installationPath", "-utf8"],
            capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 60, **hidden,
        )
        install = (done.stdout or "").strip().splitlines()
        if done.returncode != 0 or not install:
            return False
        build = os.path.join(install[0].strip(), "VC", "Auxiliary", "Build")
        if arm:
            calls = [f'"{os.path.join(build, "vcvarsall.bat")}" {target}' for target in ("arm64", "x64_arm64")]
        else:
            calls = [f'"{os.path.join(build, "vcvars64.bat")}"']
    except Exception:
        return False
    for call in calls:
        if not os.path.isfile(call.split('"')[1]):
            continue
        try:
            # /u: UTF-16 `set` output, so non-ASCII PATH entries survive. VSCMD_SKIP_SENDTELEMETRY: else vctip.exe
            # outlives cmd holding our inherited pipes, hanging piped launchers.
            done = subprocess.run(f'cmd /d /u /s /c "{call} >nul 2>&1 && set"', capture_output = True,
                                  timeout = 120, env = {**os.environ, "VSCMD_SKIP_SENDTELEMETRY": "1"}, **hidden)
        except Exception:
            continue
        if done.returncode != 0:
            continue
        env = {}
        for line in (done.stdout or b"").decode("utf-16-le", errors = "replace").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.upper() in ("PATH", "INCLUDE", "LIB", "LIBPATH"):
                env[key.upper()] = value
        if "PATH" not in env or "INCLUDE" not in env:
            continue
        found = shutil.which("cl", path = env["PATH"])
        if found and _msvc_targets_this_machine(found):
            os.environ.update(env)
            return True
    return False


@functools.cache
def _cpu_compile_unavailable():
    """None when Inductor can build and run a CPU kernel here (it needs a C++ compiler at run time), else why not."""
    import sys
    if sys.platform == "win32" and not _load_msvc_environment():
        return ("no MSVC: install Visual Studio Build Tools with the C++ workload "
                "(winget install Microsoft.VisualStudio.2022.BuildTools --override \"--add "
                "Microsoft.VisualStudio.Workload.VCTools --includeRecommended\")")
    if os.environ.get("TORCHDYNAMO_DISABLE", "").strip().lower() in ("1", "true"):
        # Studio's Windows Triton gate sets it; torch.compile then runs eagerly and the probe below would still pass.
        return "TORCHDYNAMO_DISABLE=1"
    try:
        import torch._dynamo
        if getattr(torch._dynamo.config, "disable", False):
            return "torch._dynamo.config.disable is set"
        x = torch.linspace(-4, 4, 64)  # not randn: the probe must not move the RNG that seeds LoRA init
        out = torch.compile(lambda t: torch.nn.functional.silu(t) * 2, dynamic = False)(x)
        if not torch.allclose(out, torch.nn.functional.silu(x) * 2):
            return "probe kernel gave wrong results"
        return None
    except Exception as error:
        return f"{type(error).__name__}: {_first_error_line(error, 200)}"
    finally:
        try:
            torch._dynamo.reset()
        except Exception:
            pass


# Compiled == eager in fp32 and >= ~7% faster per LoRA step. Gemma 2, Granite, GLM etc. match but save less;
# OLMo, Helium, Apertus and Seed-OSS do not match eager.
_CPU_COMPILE_MODEL_TYPES = frozenset(("llama", "mistral", "qwen2", "qwen3", "phi3", "gemma", "olmo2", "gemma3_text"))


def _parallel_kernel_builds():
    """Windows: build a compile's C++ kernels in parallel. torch sets compile_threads = 1 on win32 for its Triton
    worker pool, so MSVC builds ran one at a time (cold Qwen3 layer: 45 s first step on 4 vCPU, 21 s parallel). CPU
    kernels build on Inductor's in-process thread pool; the Triton pool stays off (TORCH_WARM_POOL=0). A user's
    TORCHINDUCTOR_COMPILE_THREADS, a raised compile_threads or UNSLOTH_FORCE_SINGLE_COMPILE_WORKER=1 is kept."""
    if sys.platform != "win32" or "TORCHINDUCTOR_COMPILE_THREADS" in os.environ:
        return None
    if os.environ.get("UNSLOTH_FORCE_SINGLE_COMPILE_WORKER", "0") == "1":
        return None
    try:
        import torch._inductor.config as inductor_config
    except Exception:
        return None
    if getattr(inductor_config, "compile_threads", 1) not in (None, 1):
        return None
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    threads = min(32, count)
    if threads <= 1:
        return None
    os.environ.setdefault("TORCH_WARM_POOL", "0")
    inductor_config.compile_threads = threads
    return threads


def compile_cpu_layers(model, explicit = False):
    """Compiles the decoder layers when Inductor can build CPU kernels here. Returns the layer count (0 = eager)."""
    if getattr(model, "_unsloth_cpu_compiled", False):
        return 0
    reason = _cpu_compile_unavailable()
    if reason is not None:
        if explicit:
            _print(f"UNSLOTH_CPU_COMPILE=1 ignored, training eagerly: torch.compile cannot build CPU kernels here ({reason}).")
        else:
            _print(f"torch.compile cannot build CPU kernels here ({reason}), training eagerly.")
        return 0
    _parallel_kernel_builds()
    # CPU Inductor has the torch < 2.16 cat in-place bug too, and this path never imports temporary_patches.
    from unsloth_zoo.inductor_nonowning_inplace import patch_inductor_nonowning_inplace
    patch_inductor_nonowning_inplace()
    count = _compile_layers(model)
    model._unsloth_cpu_compiled = True
    _print(f"torch.compile (Inductor C++) on {count} decoder layers." + ("" if explicit else " UNSLOTH_CPU_COMPILE=0 trains eagerly."))
    return count


def _cpu_compile_wanted(model):
    """"explicit" for UNSLOTH_CPU_COMPILE=1, "auto" for the checked dense architectures, None otherwise, on Windows x64,
    for quantized models or UNSLOTH_CPU_COMPILE=0."""
    value = os.environ.get("UNSLOTH_CPU_COMPILE", "").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return "explicit"
    if value in ("0", "false", "no", "off"):
        return None
    config = getattr(model, "config", None)
    if getattr(config, "quantization_config", None) is not None or getattr(model, "is_loaded_in_4bit", False) \
            or getattr(model, "is_loaded_in_8bit", False):
        return None
    if _windows_host():
        return None
    text = getattr(config, "get_text_config", lambda: config)()
    if getattr(text, "model_type", None) not in _CPU_COMPILE_MODEL_TYPES:
        return None
    try:
        return "auto" if _dense_decoder(model, text) else None
    except Exception:
        return None


def _windows_host():
    """Compiled LoRA steps measured slower on Windows x64 but faster on Windows on Arm, which takes the gate like Linux.
    cpu_machine() reads the interpreter build: an emulated x64 Python on Arm keeps the x64 rule."""
    from .runtime import cpu_machine
    return sys.platform == "win32" and cpu_machine() != "arm64"


def _dense_decoder(model, text):
    """Decoder layers at <inner>.layers, no MoE router, no dropout (compiled and eager draw different masks)."""
    if getattr(text, "output_router_logits", False) or any(getattr(text, name, None) for name in (
            "num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")):
        return False
    for name in ("attention_dropout", "hidden_dropout", "residual_dropout", "embedding_dropout", "resid_pdrop",
                 "attn_pdrop", "embd_pdrop", "dropout"):
        try:
            if float(getattr(text, name, 0.0) or 0.0) > 0:
                return False
        except (TypeError, ValueError):
            pass
    name = _inner_model_name(model)
    return name is not None and getattr(getattr(model, name), "layers", None) is not None


def _non_reentrant_checkpointing_on(model):
    # Re-enabling would drop an every_n_layers selection; reentrant or unknown funcs still get switched.
    if not _is_activation_checkpointing(model):
        return False
    funcs = [m.__dict__["_gradient_checkpointing_func"] for m in model.modules() if "_gradient_checkpointing_func" in m.__dict__]
    return bool(funcs) and all(isinstance(getattr(f, "keywords", None), dict) and f.keywords.get("use_reentrant", True) is False for f in funcs)


def _emulated_dtype(dtype):
    """16-bit dtypes to move to float32. None on a native bf16 CPU, whose loads keep the checkpoint's dtypes."""
    if cpu_bf16_supported():
        return False
    return dtype == torch.bfloat16 or (dtype == torch.float16 and not cpu_fp16_supported())


def _has_per_layer_table(model_name, config = None, **kwargs):
    from transformers import __version__
    from unsloth_zoo.utils import Version
    if Version(__version__) < Version("5.0.0"):
        return False  # its _init_weights cannot recompute the buffers a bf16 load rounds (_refine_rounded_buffers)
    try:
        if config is None:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(model_name, **kwargs)
        text = getattr(config, "get_text_config", lambda: config)()
        return bool(getattr(text, "vocab_size_per_layer_input", None) and getattr(text, "hidden_size_per_layer_input", None))
    except Exception:
        return False


def _map_cached_tables(model, model_name, revision, cache_dir = None, **_):
    from huggingface_hub import try_to_load_from_cache
    folder = os.fspath(model_name) if os.path.isdir(model_name) else None

    def resolve(filename):
        if folder is not None:
            path = os.path.join(folder, filename)
            return path if os.path.isfile(path) else None
        path = try_to_load_from_cache(model_name, filename, cache_dir = cache_dir, revision = revision)
        return path if isinstance(path, str) else None
    try:
        if folder is not None:
            _release_tables_before_saves()  # first: a table is never mapped without it
        return map_tables_from_cache(model, resolve)
    except Exception:
        return 0


def _release_tables_before_saves():
    """Patches the class, not one model, so every save_pretrained first releases tables mapped from its target folder."""
    from transformers import PreTrainedModel
    original = PreTrainedModel.save_pretrained
    if getattr(original, "_unsloth_releases_tables", False):
        return

    @functools.wraps(original)
    def save_pretrained(self, save_directory, *args, **kwargs):
        release_mapped_tables(save_directory)
        return original(self, save_directory, *args, **kwargs)
    save_pretrained._unsloth_releases_tables = True
    PreTrainedModel.save_pretrained = save_pretrained


def _refine_rounded_buffers(model):
    """Recomputes in fp32 the init-time buffers a bf16 load rounded; one that would not round to the loaded value is left alone."""
    saved = set(model.state_dict().keys())
    refined, owners = 0, {}
    for prefix, module in model.named_modules():
        # The nearest model computes them, as in transformers: Gemma 3n's text model reads its own hidden_size.
        owner = owners[prefix] = module if hasattr(module, "_init_weights") else owners.get(prefix.rpartition(".")[0], model)
        loaded = {name: value for name, value in module._buffers.items()
                  if value is not None and value.dtype == torch.bfloat16 and f"{prefix}.{name}" not in saved}
        if not loaded:
            continue
        wide = {}
        if isinstance(module, torch.nn.Embedding):
            scale = getattr(module, "scalar_embed_scale", None) or module.embedding_dim ** 0.5
            wide = {name: torch.tensor(scale) for name, value in loaded.items() if value.dim() == 0}
        elif not module._parameters and hasattr(owner, "_init_weights"):
            try:
                for name, value in loaded.items():
                    module._buffers[name] = value.float()
                with torch.no_grad():
                    owner._init_weights(module)
                wide = {name: module._buffers[name] for name in loaded}
            except Exception:
                wide = {}
            module._buffers.update(loaded)
        for name, value in wide.items():
            if value.dtype == torch.float32 and value.shape == loaded[name].shape \
                    and torch.equal(value.bfloat16(), loaded[name]):
                module._buffers[name] = value
                refined += 1
    return refined


def _compute_4bit_model_in(model, dtype):
    """Run a bitsandbytes 4-bit model in `dtype` where the CPU emulates its own: a -bnb-4bit checkpoint brings a bfloat16
    compute dtype, and transformers 5 keeps its unquantized weights in the stored dtype whatever dtype was asked for."""
    if _emulated_dtype(dtype):
        return 0
    count = 0
    for module in model.modules():
        if type(module).__name__ != "Linear4bit":
            continue
        # The backward decodes the weight in quant_state.dtype, which can be 16-bit under a float32 compute dtype.
        state = getattr(module.weight, "quant_state", None)
        for owner, name in ((module, "compute_dtype"), (state, "dtype")):
            if _emulated_dtype(getattr(owner, name, None)):
                setattr(owner, name, dtype)
                count += 1
    tables = keep_tables_in_bf16(model) if dtype == torch.float32 else ()
    for tensor in itertools.chain(model.parameters(), model.buffers()):
        if id(tensor) in tables:
            continue
        # Not the packed weights: bnb_4bit_quant_storage = bfloat16 keeps their bytes in a 16-bit float tensor.
        if tensor.dtype != dtype and _emulated_dtype(tensor.dtype) and type(tensor).__name__ != "Params4bit":
            tensor.data = tensor.data.to(dtype)  # same Parameter object, so a tied lm_head stays tied
            count += 1
    return count


def _disable_bnb_cpu_weight_packing(model):
    """bitsandbytes (0.50) repacks a Linear4bit weight in place for its AVX512-BF16 kernel on the first
    eval forward without grad, and never unpacks it: backward through the packed weight is then wrong,
    so a single evaluation or generate() before / during training silently stalls QLoRA learning.
    Keep every layer on the trainable layout."""
    count = 0
    for module in model.modules():
        if hasattr(module, "support_avx512bf16_for_cpu"):
            module.support_avx512bf16_for_cpu = False
            count += 1
    return count


def _cpu_lora_dtype(lora_dtype):
    """None / float32 -> None (float32 adapters). bfloat16 relies on the CPU AdamW's stochastic rounding: refused
    when it is turned off, since round to nearest drops small updates."""
    if lora_dtype is None:
        return None
    value = lora_dtype
    if isinstance(value, str):
        names = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float32": torch.float32, "fp32": torch.float32}
        value = names.get(value.strip().lower().removeprefix("torch."), value)
    if value == torch.float32:
        return None
    if value == torch.bfloat16:
        from .stochastic_rounding import cpu_bf16_stochastic_rounding_enabled
        if not cpu_bf16_stochastic_rounding_enabled():
            raise ValueError(
                "Unsloth: lora_dtype = torch.bfloat16 on CPU needs stochastically rounded AdamW updates, which "
                "UNSLOTH_BF16_STOCHASTIC_ROUNDING=0 turns off; round to nearest would drop small updates. Unset it "
                "or leave lora_dtype unset (float32 adapters)."
            )
        return torch.bfloat16
    raise ValueError(f"Unsloth: lora_dtype must be None, torch.float32 or torch.bfloat16, not {lora_dtype!r}.")


def _cast_lora_adapters(model, dtype):
    """In place (same Parameter objects, so an optimizer holding them stays valid)."""
    count = 0
    for name, param in model.named_parameters():
        if param.requires_grad and param.is_floating_point() and param.dtype != dtype and \
                any(key in name for key in (".lora_A.", ".lora_B.", ".lora_embedding_A.", ".lora_embedding_B.",
                                            ".lora_magnitude_vector.")):
            param.data = param.data.to(dtype)
            count += 1
    return count


def _apply_cpu_lora_dtype(peft_model, lora_dtype):
    """Use the same precision policy for fresh adapters and adapters PEFT upcast on load."""
    if lora_dtype is None:
        return
    model_dtype = _model_dtype(peft_model.get_base_model())
    if model_dtype != lora_dtype:
        _print(f"lora_dtype = {lora_dtype} needs a model loaded in that dtype (it is "
               f"{model_dtype}), keeping float32 adapters.")
        return
    _cast_lora_adapters(peft_model, lora_dtype)
    # The trainer upcasts them again if its optimizer cannot round stochastically.
    peft_model._unsloth_cpu_lora_dtype = lora_dtype


class FastCPUModel:
    """FastLanguageModel for hosts with no accelerator: stock transformers + PEFT on CPU."""

    @staticmethod
    def from_pretrained(
        model_name = "unsloth/Llama-3.2-1B-Instruct",
        max_seq_length = 2048,
        dtype = None,
        load_in_4bit = True,
        load_in_8bit = False,
        load_in_16bit = False,
        full_finetuning = False,
        token = None,
        device_map = None,
        trust_remote_code = False,
        revision = None,
        fast_inference = False,
        use_gradient_checkpointing = "unsloth",
        attn_implementation = None,
        # model_types -> module names kept 16-bit, the list the GPU loaders add to SKIP_QUANTIZATION_MODULES.
        architecture_skip_modules = None,
        rope_scaling_resolver = None,
        **kwargs,
    ):
        from transformers import AutoTokenizer, BitsAndBytesConfig

        if fast_inference:
            raise NotImplementedError("Unsloth (CPU): fast_inference (vLLM) needs a GPU.")
        release_answer_weights()  # of every model: the next answer of one makes them again
        # Read before any compiled MoE block traces, so compiled and eager moe_compute_dtype agree.
        from unsloth_zoo.packed_experts import CPU_BF16_NATIVE
        CPU_BF16_NATIVE[0] = bool(cpu_bf16_supported())
        # A quantization config the caller built is a choice of quantization: never swapped for 16-bit weights.
        user_quantization = kwargs.get("quantization_config", None) is not None
        # Read before _pop_gpu_loader_kwargs: a gguf_file GgufConfig is not GPU-only.
        caller_gguf_config = kwargs.get("quantization_config") if kwargs.get("gguf_file") and \
            type(kwargs.get("quantization_config")).__name__ == "GgufConfig" else None
        # As on GPU, a caller's bitsandbytes config overrides load_in_4bit / load_in_8bit: its 4-bit one (FP4, own
        # double quant / skip list) is the load, never the default NF4; 8-bit loads 16-bit on CPU.
        caller_quantization = kwargs.get("quantization_config")
        # An explicit TorchAO int8 recipe wins over the default NF4 request and the frozen-bf16 conversion.
        ao_int8 = (
            type(caller_quantization).__name__ == "TorchAoConfig"
            and type(getattr(caller_quantization, "quant_type", None)).__name__ == "Int8WeightOnlyConfig"
            and not kwargs.get("gguf_file") and not full_finetuning
        )
        if ao_int8:
            load_in_4bit = load_in_8bit = False
        caller_bnb_4bit = _bnb_4bit_config(caller_quantization)
        if caller_bnb_4bit is not None:
            load_in_4bit, load_in_8bit = True, False
        elif _bnb_8bit_config(caller_quantization):
            load_in_4bit, load_in_8bit = False, True
        # Full finetuning on a native-bf16 CPU: True keeps float32 master weights, False bfloat16 weights; unset (and no
        # dtype) picks float32 when its training state fits in RAM.
        float32_mixed_precision = kwargs.get("float32_mixed_precision", None)
        # Before anything downloads: a refused GPU-only feature fails fast.
        _pop_gpu_loader_kwargs(kwargs)
        # Chunked CE returns logits = None in training steps; return_logits keeps the full-logit loss.
        return_logits = kwargs.pop("return_logits", False)
        # A separate tokenizer repo, as FastLanguageModel accepts on GPU; never a model kwarg.
        tokenizer_name = kwargs.pop("tokenizer_name", None) or model_name
        # From the caller's names: the pre-quantized redirect below rewrites model_name, not the tokenizer's home.
        separate_tokenizer = tokenizer_name != model_name
        if load_in_8bit:
            _print("8-bit loading is not supported on CPU, loading 16-bit weights instead.")
        if token is None:
            token = os.environ.get("HF_TOKEN")
        # The transformers spelling: honoured, and never passed twice next to the resolved dtype.
        torch_dtype = kwargs.pop("torch_dtype", None)
        if dtype is None and torch_dtype is not None:
            dtype = torch_dtype
        user_dtype = dtype is not None
        master_fp32 = bool(full_finetuning) and float32_mixed_precision is True
        master_choice = "forced" if master_fp32 else "user"
        # "auto" keeps the checkpoint's own dtype (fp16 checkpoints still move off fp16 after loading).
        asked_auto = isinstance(dtype, str) and dtype.strip().lower() == "auto"
        auto_dtype = asked_auto and not master_fp32
        if auto_dtype and cpu_bf16_crashes():
            auto_dtype, dtype = False, None
        # Unsloth's own float32 marker compares the name case-sensitively, so a "Float32" request is marked here.
        user_float32 = not asked_auto and _parse_dtype(dtype) is torch.float32
        # Forced float32 master weights load as float32 straight from the checkpoint, whatever dtype was asked for.
        dtype = torch.float32 if master_fp32 else _resolve_dtype(None if auto_dtype else dtype)

        # 4-bit only where bitsandbytes' CPU backend really runs; full finetuning never quantizes.
        use_4bit = bool(load_in_4bit) and not load_in_8bit and not load_in_16bit and not full_finetuning
        requested_4bit = use_4bit
        # Why a requested 4-bit load did not load bitsandbytes 4-bit, recorded on the model.
        skipped_4bit = None
        if use_4bit and kwargs.get("gguf_file"):
            # transformers refuses a BitsAndBytesConfig beside a GGUF, whose weights are unpacked at load anyway.
            _print("`gguf_file` weights are dequantized at load, so load_in_4bit is ignored.")
            use_4bit, skipped_4bit = False, "gguf_file"
        # A saved LoRA checkpoint (notebooks reload "lora_model"): load its base, then the adapter on top,
        # trainable, so training resumes and merged exports see a PeftModel.
        adapter_name = adapter_revision = None
        hub_kwargs = {k: kwargs[k] for k in ("cache_dir", "local_files_only") if k in kwargs}
        adapter_kwargs = dict(hub_kwargs, **({"subfolder": kwargs["subfolder"]} if kwargs.get("subfolder") else {}))
        # A pin holds only for its own repo, so each repo is pinned from the revision asked of it.
        pins, asked_revision, not_on_hub = {}, revision, set()

        def pinned(repo, asked):
            if (repo, asked) not in pins:
                try:
                    pins[repo, asked] = _pin_revision(repo, asked, token, **hub_kwargs)
                except LookupError:
                    pins[repo, asked] = asked
                    not_on_hub.add(repo)
            return pins[repo, asked]

        revision = pinned(model_name, asked_revision)
        base = _adapter_base_model(model_name, token, revision, **(
            {**adapter_kwargs, "local_files_only": True} if model_name in not_on_hub else adapter_kwargs))
        if base is not None:
            # The caller's revision names the adapter repo's branch; the base keeps the one the adapter recorded.
            adapter_name, adapter_revision, adapter_asked = model_name, revision, asked_revision
            model_name, asked_revision = base
            revision = pinned(model_name, asked_revision)
            # A subfolder locates the adapter inside its repo, not the base model.
            kwargs.pop("subfolder", None)
            _print(f"{adapter_name} is a LoRA adapter; loading its base {model_name} first.")
        # The config the model load reads: an explicit config= decides, else the checkpoint's (in its subfolder).
        probe_kwargs = dict(hub_kwargs, **({"subfolder": kwargs["subfolder"]} if kwargs.get("subfolder") else {}))
        requested_dtype = None
        modelopt = None if kwargs.get("gguf_file") else modelopt_format(
            model_name, config = kwargs.get("config"), token = token, revision = revision, **probe_kwargs)
        if modelopt is not None:
            _print(f"{model_name} is an NVIDIA ModelOpt {modelopt} checkpoint: its weights are decoded to 16-bit or "
                   "float32 while they load.")
            if use_4bit:
                use_4bit, skipped_4bit = False, "prequantized_modelopt"
        if use_4bit:
            # A checkpoint quantized with another method (fp8, compressed-tensors, mxfp4) keeps its own config, as
            # on GPU: transformers refuses a BitsAndBytesConfig on top of it.
            quant_method = _checkpoint_quant_method(
                model_name, config = kwargs.get("config"), token = token, revision = revision, **probe_kwargs,
            )
            if quant_method not in (None, "bitsandbytes"):
                _print(f"{model_name} is already quantized with {quant_method}; loading it with that "
                       f"quantization config instead of bitsandbytes 4-bit.")
                use_4bit, skipped_4bit = False, f"prequantized_{quant_method}"
        if dtype == torch.bfloat16 and not cpu_bf16_supported():
            # Emulated bf16 matmuls ran a LoRA step ~40x slower than float32 (SmolLM2-135M, AVX2 EPYC 7B12). Full
            # finetuning stays bf16: float32 would double its weights and AdamW states. 4-bit weights stay packed either
            # way (only the embeddings, norms and head widen), so they need no fit check.
            if cpu_bf16_crashes():
                dtype, requested_dtype = torch.float32, torch.bfloat16
                _print("bfloat16 matmuls crash Python on this computer (illegal instruction), so the model loads in "
                       "float32; merged saves stay bfloat16.")
            elif use_4bit and cpu_bnb_4bit_supported() or not full_finetuning and _fp32_model_fits(
                    model_name, token, revision, trust_remote_code, kwargs.get("resize_model_vocab"),
                    **{k: v for k, v in kwargs.items() if k not in ("resize_model_vocab", "on_model_resolved")}):
                dtype, requested_dtype = torch.float32, torch.bfloat16
                _print("this CPU has no native bfloat16 (AMX / AVX512-BF16 / Arm BF16), so training computes in "
                       "float32 (emulated bfloat16 is many times slower); merged saves stay bfloat16. "
                       "UNSLOTH_CPU_BF16=1 keeps bfloat16.")
            else:
                _print("this CPU has no native bfloat16 (AMX / AVX512-BF16 / Arm BF16); bfloat16 will be emulated and "
                       "many times slower than float32 (dtype = None picks float32 here).")
        if user_quantization and not use_4bit:
            # A caller's BitsAndBytesConfig skips the probe below; still fix the CPU dequant it will use.
            patch_bnb_cpu_dequant_4bit()
        if use_4bit and not cpu_bnb_4bit_supported():
            load_dtype, frozen_mixed = _unquantized_load_dtype(
                model_name, dtype, auto_dtype, os.environ.get("UNSLOTH_CPU_FROZEN_BF16", "").strip().lower(),
                config = kwargs.get("config"), token = token, revision = revision,
                trust_remote_code = trust_remote_code, **probe_kwargs,
            )
            # Sized by the load's kwargs; a caller's quantization_config still quantizes, so never refuse on size.
            _print(_no_cpu_4bit_message(model_name, load_dtype, frozen_mixed, token, revision, trust_remote_code,
                                        not user_quantization, **kwargs))
            use_4bit, skipped_4bit = False, "bnb_cpu_unavailable"
        if use_4bit and not user_quantization and kwargs.get("config") is None \
                and not _PREQUANTIZED_SUFFIX.search(model_name) and quant_method is None:
            # A pre-quantized repo was picked to download less; its 16-bit base would be a new download.
            # One process only: ranks reading their own free RAM could load different weights (DDP then fails).
            size = None
            if _multi_process():
                if os.environ.get("UNSLOTH_CPU_LOAD_IN_4BIT", "").strip().lower() not in ("1", "true", "yes", "on"):
                    _print("load_in_4bit = True keeps 4-bit (NF4) weights with several training processes: each "
                           "reads its own free RAM and could pick different weights. load_in_4bit = False loads "
                           "16-bit weights, which train faster on CPU.")
            else:
                size = _prefer_16bit_weights(model_name, dtype, token, revision, trust_remote_code, **probe_kwargs)
            if size is not None:
                _print(f"load_in_4bit = True, but loading 16-bit weights instead: they fit in RAM "
                       f"({size / 1024 ** 3:.2f} GB of {available_ram() / 1024 ** 3:.0f} GB free) and train faster than "
                       "4-bit on CPU. Set UNSLOTH_CPU_LOAD_IN_4BIT=1 to keep 4-bit (NF4) weights.")
                use_4bit, skipped_4bit = False, "fits_in_ram"
        if not use_4bit and _PREQUANTIZED_SUFFIX.search(model_name):
            base = _PREQUANTIZED_SUFFIX.sub("", model_name)
            _print(f"{model_name} is pre-quantized; loading {base} for 16-bit training.")
            model_name = base
            revision = pinned(model_name, asked_revision)
        # Studio's progress / stall-watchdog callback, never a model kwarg; adapter before base, as on GPU.
        on_model_resolved = kwargs.pop("on_model_resolved", None)
        if on_model_resolved is not None:
            if adapter_name is not None and adapter_name != model_name:
                on_model_resolved(adapter_name)
            on_model_resolved(model_name)
        resize_model_vocab = kwargs.pop("resize_model_vocab", None)
        master_fit = None
        if full_finetuning and float32_mixed_precision is None and not user_dtype and dtype == torch.bfloat16:
            # No dtype and no float32_mixed_precision from the caller: float32 master weights when they fit, sized on
            # the checkpoint that loads (after the redirect above), its overrides and a pending vocabulary resize.
            # One process only: ranks reading different free RAM would pick different dtypes.
            if _multi_process():
                master_choice = "distributed"
            else:
                master_fit = _fp32_master_fit(model_name, token, revision, trust_remote_code, resize_model_vocab,
                                              **kwargs)
                master_choice = "too_big"
                if master_fit is not None and master_fit[2]:
                    master_fp32, master_choice, dtype = True, "fits", torch.float32

        # dtype = "auto" loads the checkpoint's dtype (float16 moves to bfloat16 / float32 after loading, as below).
        loaded_dtype = dtype
        if auto_dtype and full_finetuning:
            loaded_dtype = _checkpoint_dtype(model_name, token = token, revision = revision,
                                             trust_remote_code = trust_remote_code, **probe_kwargs)
            if loaded_dtype == torch.float16:
                loaded_dtype = torch.bfloat16 if cpu_bf16_supported() else torch.float32
        if full_finetuning and loaded_dtype == torch.float32 and not (master_fit is not None and master_fit[2]) \
                and not _multi_process():
            # float32 weights, grads and AdamW states (every CPU without native bf16: Apple Silicon, AVX2 x86) that do not
            # fit in RAM swap: Qwen3-0.6B on a 7 GB Apple M1 took 266 s per step instead of about 3 s.
            fp32_fit = master_fit or _fp32_master_fit(model_name, token, revision, trust_remote_code,
                                                      resize_model_vocab, **kwargs)
            if fp32_fit is not None and fp32_fit[0] > fp32_fit[1]:
                _print(f"float32 full finetuning needs about {fp32_fit[0] / 1024 ** 3:.1f} GB for weights, grads and "
                       f"AdamW states, but only {fp32_fit[1] / 1024 ** 3:.1f} GB of RAM is free: training will swap "
                       "and can be 100x slower. Reload with full_finetuning = False for LoRA (get_peft_model), "
                       "or use a smaller model.")

        # As on GPU: a name in the skip list ("router") also keeps what is below that module in 16-bit.
        patch_should_convert_module()
        patch_weight_converter_kwargs()
        quantization_config = caller_quantization if ao_int8 else None
        extra_skip = []
        head_config_built = False
        if use_4bit and callable(architecture_skip_modules) and not _PREQUANTIZED_SUFFIX.search(model_name):
            model_types = _checkpoint_model_types(
                model_name, config = kwargs.get("config"), token = token, revision = revision, **probe_kwargs,
            )
            extra_skip = list(dict.fromkeys(architecture_skip_modules(model_types) or ()))
        if kwargs.get("num_labels") is not None:
            # num_labels loads a sequence classifier (as on GPU); its new score head stays dense and trainable.
            extra_skip += ["score", "classifier"]
            if use_4bit and quant_method == "bitsandbytes":
                head_config_built = _prequantized_head_skips(model_name, kwargs, token, revision, trust_remote_code,
                                                             probe_kwargs)
        if use_4bit and caller_bnb_4bit is not None and not _PREQUANTIZED_SUFFIX.search(model_name):
            quantization_config = _with_extra_skip_modules(caller_bnb_4bit, extra_skip)
        elif use_4bit and not _PREQUANTIZED_SUFFIX.search(model_name):
            from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES
            skip_modules = list(SKIP_QUANTIZATION_MODULES)
            skip_modules += [m for m in extra_skip if m not in skip_modules]
            quantization_config = BitsAndBytesConfig(
                load_in_4bit = True,
                bnb_4bit_quant_type = "nf4",
                bnb_4bit_use_double_quant = True,
                bnb_4bit_compute_dtype = dtype,
                llm_int8_skip_modules = skip_modules,
            )

        if quantization_config is None and kwargs.get("gguf_file"):
            # Keep a caller's GgufConfig: gguf_packed = True needs packed blocks, not dense weights.
            quantization_config = caller_gguf_config or _gguf_dequantize_config()
        if quantization_config is not None:
            # Only when set: an explicit None also discards a pre-quantized checkpoint's own config.
            kwargs["quantization_config"] = quantization_config
        # Left to transformers when unset: SDPA where the class supports it, eager otherwise (Bloom, MPT, ...).
        if attn_implementation is not None:
            kwargs["attn_implementation"] = attn_implementation
        # fp32 training of a bf16 checkpoint can keep the frozen projections in bf16 (lossless, half their RAM), at the
        # cost of an upcast per call. Default where fp32 is the default (no native bf16), except on Windows (x86 and
        # ARM), AVX-512 Linux x86 and Apple Silicon when the fp32 weights fit in a quarter of the free RAM; UNSLOTH_CPU_FROZEN_BF16=1 / 0 forces
        # it on / off, =training keeps it whatever the RAM and OS (bf16 for training, fp32 for generation where that pays).
        frozen_env = os.environ.get("UNSLOTH_CPU_FROZEN_BF16", "").strip().lower()
        frozen_wanted = _frozen_bf16_wanted(frozen_env)
        frozen_bf16 = (
            frozen_wanted and dtype == torch.float32 and not auto_dtype and not ao_int8
            and not use_4bit and not full_finetuning
            and _checkpoint_dtype(model_name, token = token, revision = revision,
                                  trust_remote_code = trust_remote_code, **probe_kwargs) == torch.bfloat16
        )
        frozen_fp32 = False
        if frozen_bf16 and frozen_env not in ("1", "true", "yes", "on", "training"):
            fp32_fit = _fp32_weights_fit(model_name, token, revision, trust_remote_code,
                                         **probe_kwargs, **({"config": kwargs["config"]} if "config" in kwargs else {}))
            if fp32_fit is not None:
                # Still loaded in bf16, then upcast one tensor at a time: a float32 load of a bf16 checkpoint peaked at
                # 4.7 GB RSS on Qwen3-0.6B, against 1.9 GB for the bf16 load.
                frozen_bf16, frozen_fp32 = False, True
                _print(f"frozen weights kept in float32: they fit in RAM ({fp32_fit[0] / 1024 ** 3:.2f} GB of "
                       f"{fp32_fit[1] / 1024 ** 3:.0f} GB free), and bfloat16 storage would upcast them on every "
                       "call on this CPU. UNSLOTH_CPU_FROZEN_BF16=training keeps bfloat16 storage.")
        if callable(rope_scaling_resolver):
            _apply_rope_overrides(rope_scaling_resolver, model_name, max_seq_length, kwargs, token, revision,
                                  trust_remote_code, probe_kwargs)
        if head_config_built and "rope_scaling" in kwargs:
            # Without the head config transformers would have put it on the config; beside config= it reaches the model.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                setattr(kwargs["config"], "rope_scaling", kwargs.pop("rope_scaling"))
        # bf16 load: fp32 doubles Gemma 4 E2B's 4.7 GB table (21 GB at peak for 4-bit); compute is widened later.
        upcast_4bit = (
            use_4bit and dtype == torch.float32 and not cpu_bf16_supported() and not auto_dtype and not full_finetuning
            and bf16_tables_wanted()
            and _checkpoint_dtype(model_name, token = token, revision = revision,
                                  trust_remote_code = trust_remote_code, **probe_kwargs) == torch.bfloat16
            and _has_per_layer_table(model_name, config = kwargs.get("config"), token = token, revision = revision,
                                     trust_remote_code = trust_remote_code, **probe_kwargs)
        )
        load_kwargs = dict(
            **{_DTYPE_KWARG: "auto" if auto_dtype
               else (torch.bfloat16 if frozen_bf16 or frozen_fp32 or upcast_4bit else dtype)},
            device_map = "cpu",
            token = token,
            revision = revision,
            trust_remote_code = trust_remote_code,
        )
        decoded_weights = decode_modelopt_weights() if modelopt is not None else contextlib.nullcontext()
        packed_experts = None
        if use_4bit and quant_method == "bitsandbytes":
            packed_experts = load_4bit_experts(_checkpoint_keys(
                model_name, token = token, revision = revision, variant = kwargs.get("variant"), **probe_kwargs))
        own_matching = transformers_skip_matching(_keeps_transformers_matching(
            model_name, kwargs.get("config"), token, revision, probe_kwargs, kwargs.get("variant")))
        with warnings.catch_warnings(), decoded_weights, own_matching, packed_experts or contextlib.nullcontext():
            warnings.simplefilter("ignore")
            model = None
            if packed_experts is not None and packed_experts.key_mapping:
                load_kwargs["key_mapping"] = {**packed_experts.key_mapping, **(kwargs.pop("key_mapping", None) or {})}
            try:
                model = _causal_lm_from_pretrained(model_name, load_kwargs, kwargs)
            except RuntimeError as error:
                # bitsandbytes' CPU packing rejects very narrow layers (hidden size < 64).
                if quantization_config is None or not use_4bit:
                    raise
                _print(f"bitsandbytes 4-bit failed on CPU ({error}), loading 16-bit weights instead.")
            if model is None:
                # Outside the handler: its traceback keeps the failed load's half-built model alive.
                import gc
                gc.collect()
                kwargs.pop("quantization_config", None)
                use_4bit, skipped_4bit = False, "bnb_load_failed"
                if upcast_4bit:
                    load_kwargs[_DTYPE_KWARG] = dtype
                model = _causal_lm_from_pretrained(model_name, load_kwargs, kwargs)
        if packed_experts is not None and use_4bit:
            packed_experts.finish(model, None if auto_dtype else dtype)
        if modelopt is not None:
            drop_modelopt_quantization_config(model)
        unpacked = _dequantize_compressed_linears(model)
        unpacked = bool(_drop_reverse_fp8_conversions(model)) or unpacked
        model._unsloth_cpu_checkpoint_dtype = _stored_checkpoint_dtype(model_name, token = token, revision = revision,
                                                                       **probe_kwargs)
        # The load may import a modeling module for the first time (Unsloth's native DeepSeek-V4.1 is imported
        # lazily): its device-independent patches (checkpoint replay, config aliases) apply only once it exists.
        from . import runtime as _runtime
        _runtime.apply_cpu_security_patches()
        if auto_dtype:
            dtype = _model_dtype(model)
            if dtype == torch.float16 and not use_4bit:
                dtype = _resolve_dtype(torch.float16)
                model = model.to(dtype)
            elif use_4bit and _emulated_dtype(dtype):
                dtype = _resolve_dtype(None)
        if use_4bit:
            if upcast_4bit:
                _refine_rounded_buffers(model)
            _compute_4bit_model_in(model, dtype)
        if full_finetuning:
            _print_full_finetuning_precision(dtype, master_choice, master_fit)
        max_seq_length = _clamp_to_learned_positions(model, max_seq_length)
        tokenizer_kwargs = dict(
            token = token, revision = revision, trust_remote_code = trust_remote_code,
            model_max_length = max_seq_length, padding_side = "right",
            **{k: kwargs[k] for k in ("cache_dir", "local_files_only", "subfolder") if k in kwargs},
        )
        if kwargs.get("gguf_file") and tokenizer_name == model_name \
                and not _has_tokenizer_files(model_name, revision, token, **probe_kwargs):
            # Without gguf_file transformers 5 builds an empty tokenizer (vocab 1) and 4.57 raises.
            _print(f"{model_name} has no tokenizer files, so the tokenizer is read from {kwargs['gguf_file']}.")
            tokenizer_kwargs["gguf_file"] = kwargs["gguf_file"]
        # subfolder names a folder of the model's weights; a separate tokenizer_name is read from its root, as on GPU.
        own_kwargs = {k: v for k, v in tokenizer_kwargs.items() if k != "subfolder"} if separate_tokenizer \
            else tokenizer_kwargs
        try:
            if adapter_name is not None and tokenizer_name == adapter_name:
                own_kwargs = {**own_kwargs, **adapter_kwargs, "revision": adapter_revision}
            elif tokenizer_name != model_name:
                # A separate tokenizer repo: the caller's revision, not the one the adapter recorded for its base.
                own_kwargs = {**own_kwargs, "revision": pinned(
                    tokenizer_name, asked_revision if adapter_name is None else adapter_asked)}
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, **own_kwargs)
        except (OSError, ValueError):
            if adapter_name is None or tokenizer_name != adapter_name:
                raise
            # An adapter saved without its tokenizer: the base model's, read from its GGUF when it has no tokenizer files.
            own_kwargs = tokenizer_kwargs
            if kwargs.get("gguf_file") and "gguf_file" not in tokenizer_kwargs \
                    and not _has_tokenizer_files(model_name, revision, token, **probe_kwargs):
                _print(f"{model_name} has no tokenizer files, so the tokenizer is read from {kwargs['gguf_file']}.")
                own_kwargs = dict(tokenizer_kwargs, gguf_file = kwargs["gguf_file"])
            tokenizer = AutoTokenizer.from_pretrained(model_name, **own_kwargs)
        # Transformers drops these, and the export looks tokenizer.model up again.
        source_keys = ("revision", "cache_dir", "subfolder", "local_files_only")
        # Both keep the revision as it was asked for, not this load's pin.
        asked = {id(pin): name for (_, name), pin in pins.items()}
        tokenizer._unsloth_tokenizer_source_kwargs, base_source = (
            {k: asked.get(id(source[k]), source[k]) if k == "revision" else source[k] for k in source_keys if k in source}
            for source in (own_kwargs, tokenizer_kwargs))
        model._unsloth_tokenizer_base_source = (model_name, base_source)
        # A saved pad past the base vocab gets its row from the resize below, so repair after it.
        if adapter_name is None and resize_model_vocab is None:
            _fix_cpu_pad_token(model, tokenizer)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        # for_inference / for_training flip its padding side, as the GPU path does.
        model._saved_temp_tokenizer = tokenizer
        # Spare-row tokens skip the resize, so sparse adapters lack their init; GGUF keeps its older key.
        model._unsloth_added_rows = []
        model._unsloth_added_rows_key = "unsloth_gguf_added_rows" if kwargs.get("gguf_file") else "unsloth_added_rows"
        if adapter_name is None and isinstance(getattr(tokenizer, "init_kwargs", None), dict):
            tokenizer.init_kwargs.pop(model._unsloth_added_rows_key, None)
        if getattr(model.config, "pad_token_id", None) is None:
            model.config.pad_token_id = tokenizer.pad_token_id

        if frozen_fp32:
            tables = keep_tables_in_bf16(model)
            for tensor in itertools.chain(model.parameters(), model.buffers()):
                if tensor.dtype == torch.bfloat16 and id(tensor) not in tables:
                    tensor.data = tensor.data.float()
        # Quantizing (or upcasting) read the whole checkpoint through its mmap; the pages no tensor uses stay in RSS.
        from .runtime import _trim_if_idle, release_checkpoint_pages
        release_checkpoint_pages(model)
        _trim_if_idle()
        if frozen_bf16:
            _print(f"{store_frozen_linears_in_bf16(model)} frozen Linear weights kept in bfloat16, computing in float32.")
            # Generation upcasts them back to fp32 unless UNSLOTH_CPU_FROZEN_BF16=1 forced the storage: the per-call
            # upcast costs decode speed (about 3x per projection at one token), training pays nothing for it.
            model._unsloth_cpu_frozen_bf16 = "forced" if frozen_env in ("1", "true", "yes", "on") else "training"
        if sys.platform == "win32":
            _map_cached_tables(model, model_name, revision, **hub_kwargs)
        patch_causal_conv1d_fallback(model)
        # Also for a checkpoint that ships its own 4-bit quantization_config.
        _disable_bnb_cpu_weight_packing(model)
        model.max_seq_length = max_seq_length
        model._unsloth_cpu_gradient_checkpointing = use_gradient_checkpointing
        if user_float32:
            # Read by presence: generated trainers keep float32 instead of autocasting.
            model._unsloth_user_float32 = True
        # load_in_4bit = True can end up 16-bit on CPU (see skipped_4bit).
        model._unsloth_cpu_load_mode = _cpu_load_mode(model)
        model._unsloth_cpu_load_in_4bit_requested = requested_4bit
        if requested_dtype is not None:
            model._unsloth_cpu_requested_dtype = requested_dtype
        model._unsloth_cpu_4bit_skipped = skipped_4bit if requested_4bit and not use_4bit else None
        # A reloaded adapter trains only LoRA, so its flag is always False.
        model._unsloth_full_finetuning = bool(full_finetuning) and adapter_name is None
        if full_finetuning:
            for param in model.parameters():
                param.requires_grad_(True)
            from .ops import sum_embedding_gradients_in_float32
            sum_embedding_gradients_in_float32()
            if getattr(model, "_unsloth_cpu_image_text", False):
                _freeze_outside_text_model(model)
            FastCPUModel._prepare(model, use_gradient_checkpointing)
        # Chunked CE is off with return_logits, so the GA-aware router loss carries the aux loss.
        patch_cpu_router_aux_ga(model)
        chunked = False if return_logits else patch_chunked_causal_lm_loss(model)
        if unpacked:
            size = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 ** 3
            _print(f"{model_name} is stored in FP8 or FP4. CPUs cannot compute in these formats, so its weights were "
                   f"unpacked and now take {size:.2f} GB of RAM.")
        _print(
            f"{type(model).__name__} on {torch.get_num_threads()} CPU threads. "
            f"dtype = {dtype}, 4-bit = {use_4bit}"
            + (f" (load_in_4bit = True asked; {model._unsloth_cpu_load_mode} because: {model._unsloth_cpu_4bit_skipped})"
               if model._unsloth_cpu_4bit_skipped else "")
            + f", chunked CE = {chunked}."
        )
        if resize_model_vocab is not None:
            model.resize_token_embeddings(resize_model_vocab)
            if adapter_name is None:
                _fix_cpu_pad_token(model, tokenizer)
        FastCPUModel._attach(model)
        if adapter_name is not None:
            from peft import PeftModel
            from unsloth_zoo.portable_expert_adapters import patch_portable_expert_adapters
            patch_portable_expert_adapters()
            FastCPUModel._prepare(model, use_gradient_checkpointing)
            if use_gradient_checkpointing in (True, "unsloth") and hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            embeddings = model.get_input_embeddings()
            if embeddings is not None:
                # Size from the adapter, as on GPU, not the tokenizer: a base table smaller than its tokenizer is kept.
                output = model.get_output_embeddings()
                paths = [name for name, module in model.named_modules() if name and module in (embeddings, output)]
                tables = tuple(name.rsplit(".", 1)[-1] + ".weight" for name in paths)
                saved = {}
                rows = _adapter_vocab_rows(adapter_name, token = token, revision = adapter_revision,
                                           table_suffixes = tables, saved_tables = saved, **adapter_kwargs)
                if rows is None:
                    rows = len(tokenizer)
                elif tokenizer_name == adapter_name and resize_model_vocab is None:
                    _restore_added_rows(model, tokenizer, rows, saved)
                    embeddings = model.get_input_embeddings()
                if rows > embeddings.num_embeddings or (
                    resize_model_vocab is None and _saved_trimmed_vocab(model, paths, saved, rows, len(tokenizer))
                ):
                    model.resize_token_embeddings(rows)
            _fix_cpu_pad_token(model, tokenizer)
            _install_wrapped_linear_lora(model)
            from unsloth_zoo.grouped_linear_lora import grouped_linear_classes, install_grouped_linear_lora
            install_grouped_linear_lora(grouped_linear_classes(model))
            from unsloth_zoo.peft_utils import adapter_layout_kwargs, report_unplaced_adapter_tensors
            hub = dict(adapter_kwargs, token = token, revision = adapter_revision)
            with report_unplaced_adapter_tensors():
                model = PeftModel.from_pretrained(
                    model, adapter_name, is_trainable = True, **hub, **adapter_layout_kwargs(model, adapter_name, **hub),
                )
            _portable_wrapped_linear_targets(model)
            widen_trainable_tables(model)
            model.max_seq_length = max_seq_length
            FastCPUModel._attach(model)
        return model, tokenizer

    @staticmethod
    def _prepare(model, use_gradient_checkpointing):
        if use_gradient_checkpointing in (True, "unsloth") and not _non_reentrant_checkpointing_on(model):
            # unsloth" offloads activations to RAM on GPU; on CPU it is plain recomputation.
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
        # Training forwards never reuse a KV cache; generate() turns it back on via for_inference.
        model.config.use_cache = False
        wanted = _cpu_compile_wanted(model)
        if wanted == "auto":
            # Decided by the trainer once it has timed eager steps: a short run never repays the cold compile.
            model._unsloth_cpu_compile_pending = True
        elif wanted and not getattr(model, "_unsloth_cpu_compiled", False):
            compile_cpu_layers(model, explicit = True)

    @staticmethod
    @seed_default_lora_init
    def get_peft_model(
        model,
        r = 16,
        target_modules = None,
        lora_alpha = 16,
        lora_dropout = 0.0,
        bias = "none",
        layers_to_transform = None,
        layers_pattern = None,
        use_gradient_checkpointing = None,
        random_state = None,
        max_seq_length = None,
        use_rslora = False,
        modules_to_save = None,
        init_lora_weights = True,
        loftq_config = None,
        **kwargs,
    ):
        from peft import LoraConfig, PeftModel, get_peft_model

        # LoRA specifies QAT here. Apply the same CPU check before touching even a reloaded adapter.
        if "qat_scheme" in kwargs:
            _pop_gpu_loader_kwargs({"qat_scheme": kwargs["qat_scheme"]})
        if getattr(model, "_unsloth_full_finetuning", False):
            _print("Full finetuning is enabled, so get_peft_model has no effect.")
            return model
        lora_dtype = _cpu_lora_dtype(kwargs.pop("lora_dtype", None))
        # PEFT 0.18 - 0.20 read the layer index as group(1), so a group in the pattern crashes them.
        layers_pattern = _non_capturing_layers_pattern(layers_pattern)
        finetune_last_n_layers = kwargs.pop("finetune_last_n_layers", None)
        if finetune_last_n_layers is not None and layers_to_transform is None:
            total_layers = _total_transformer_layers(model)
            if total_layers:
                n = max(1, min(int(finetune_last_n_layers), total_layers))
                layers_to_transform = list(range(total_layers - n, total_layers))
        if isinstance(model, PeftModel):
            # Reloaded LoRA checkpoint: a second get_peft_model would reset the saved adapter weights.
            _apply_cpu_lora_dtype(model, lora_dtype)
            if use_gradient_checkpointing is not None:
                FastCPUModel.for_training(model, use_gradient_checkpointing = use_gradient_checkpointing)
            _print("this model already has LoRA adapters, keeping them.")
            return model
        caller_targets = target_modules
        requested_targets = _DEFAULT_TARGET_MODULES if target_modules is None else target_modules
        # PEFT iterates modules_to_save, so a bare name would be read character by character.
        if isinstance(modules_to_save, str):
            modules_to_save = [modules_to_save]
        # A model built by the caller (not through from_pretrained) may have imported its modeling module since.
        from . import runtime as _runtime
        _runtime.apply_cpu_security_patches()
        if use_gradient_checkpointing is None:
            use_gradient_checkpointing = getattr(model, "_unsloth_cpu_gradient_checkpointing", "unsloth")
        # The trainer reads the choice back (SFTConfig would otherwise turn checkpointing on for False).
        model._unsloth_cpu_gradient_checkpointing = use_gradient_checkpointing
        leaf_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
        # Models with their own projection names (Unsloth's native DeepSeek-V4.1) translate q/k/v/o/gate/up/down_proj,
        # "all-linear" and None into their real Linears, exactly as the GPU get_peft_model does.
        remap = getattr(model, "unsloth_lora_target_modules", None)
        remapped_targets = default_target_names = False
        if callable(remap) and kwargs.get("finetune_language_layers", True):
            embeddings = []
            if target_modules is not None and not isinstance(target_modules, str):
                embeddings = [m for m in target_modules if m in ("embed_tokens", "lm_head")]
                target_modules = [m for m in target_modules if m not in embeddings]
            remapped = remap(
                target_modules,
                attention = kwargs.get("finetune_attention_modules", True),
                mlp = kwargs.get("finetune_mlp_modules", True),
            )
            if remapped is not target_modules:
                target_modules = remapped
                remapped_targets = True
                frozen_experts_note = getattr(model, "unsloth_frozen_experts_note", None)
                if callable(frozen_experts_note):
                    # As on GPU: plain MLP names leave these expert stacks frozen, only target_parameters trains them.
                    named = {requested_targets} if isinstance(requested_targets, str) else set(requested_targets)
                    if kwargs.get("target_parameters") is None and kwargs.get("finetune_mlp_modules", True) and \
                            named & {"all-linear", *_MOE_MLP_LEAVES}:
                        print(frozen_experts_note(r))
                    requested_targets = []
            # Trained in full whatever the remapper returned (it may hand back the list it was given).
            if embeddings:
                modules_to_save = list(dict.fromkeys([*(modules_to_save or []), *embeddings]))
        if remapped_targets:
            pass
        elif target_modules is None:
            # Unsloth's usual projections where the model has them, else PEFT's per-architecture default.
            candidates = _with_fused_projections(_DEFAULT_TARGET_MODULES, leaf_names)
            target_modules = [m for m in candidates if m in leaf_names]
            # Only a set that reaches attention counts; a partial match (MPT: Wqkv + up/down_proj) would
            # leave attention frozen.
            if not set(target_modules) & {"q_proj", "k_proj", "v_proj", "qkv_proj"}:
                from peft.utils.constants import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING as _peft_defaults
                model_type = getattr(getattr(model, "config", None), "model_type", None)
                target_modules = None
                if model_type is not None and not _peft_defaults.get(model_type):
                    from unsloth_zoo.peft_utils import get_peft_regex
                    target_modules = get_peft_regex(
                        model,
                        finetune_vision_layers = kwargs.get("finetune_vision_layers", True),
                        finetune_language_layers = kwargs.get("finetune_language_layers", True),
                        finetune_attention_modules = kwargs.get("finetune_attention_modules", True),
                        finetune_mlp_modules = kwargs.get("finetune_mlp_modules", True),
                    )
                    if kwargs.get("layer_replication") or _peft_maps_expert_targets(model):
                        # PEFT (transformers 5 MoE) breaks string targets (0.19 iterates chars); pass Linear names,
                        # or suffixes when PEFT adds replicated layers later (its layer filter still applies).
                        default_target_names = True
                        matches = re.compile(target_modules).fullmatch
                        linears = [name for name, module in model.named_modules()
                                   if isinstance(module, torch.nn.Linear) and matches(name)]
                        if kwargs.get("layer_replication"):
                            target_modules = sorted({".".join(name.split(".")[-2:]) for name in linears})
                        elif layers_to_transform in (None, [], ()):
                            target_modules = linears
                        else:
                            target_modules = _cpu_layer_targets(
                                model, target_modules, [layers_to_transform] if isinstance(layers_to_transform, int)
                                else layers_to_transform, layers_pattern)
        elif not isinstance(target_modules, str):
            # As on GPU: embed_tokens / lm_head in target_modules are trained in full (continued pretraining).
            embeddings = [m for m in target_modules if m in ("embed_tokens", "lm_head")]
            if embeddings:
                target_modules = [m for m in target_modules if m not in embeddings]
                modules_to_save = list(dict.fromkeys([*(modules_to_save or []), *embeddings]))
            target_modules = _with_fused_projections(list(target_modules), leaf_names)
        attention = kwargs.get("finetune_attention_modules", True)
        mlp = kwargs.get("finetune_mlp_modules", True)
        if mlp and isinstance(target_modules, list):
            target_modules += [t for t in per_expert_targets(model, requested_targets) if t not in target_modules]
        if kwargs.get("target_parameters") is None and mlp and kwargs.get("finetune_language_layers", True):
            layer_filter = [layers_to_transform] if isinstance(layers_to_transform, int) and \
                not isinstance(layers_to_transform, bool) else (layers_to_transform or None)
            replicated = bool(kwargs.get("layer_replication")) and layer_filter is not None
            expert_parameters = _moe_expert_target_parameters(
                model, requested_targets, None if replicated else layer_filter, layers_pattern,
                kwargs.get("exclude_modules"), modules_to_save)
            blockers = ([f"lora_dropout = {lora_dropout}"] if lora_dropout else []) + \
                [f"{key} = {kwargs[key]!r}" for key in _PARAM_WRAPPER_BLOCKERS if kwargs.get(key)]
            # PEFT ignores loftq_config unless init_lora_weights = "loftq", so the init alone decides.
            if init_lora_weights not in (True, False, "gaussian"):
                blockers.append(f"init_lora_weights = {init_lora_weights!r}")
            if replicated:
                blockers.append("layer_replication with layers_to_transform")
            # PEFT recovers pre-fusion projections only for architectures in its conversion map; keep its route there
            # (fused rank/alpha included), otherwise add the expert stacks it cannot see.
            if not blockers and layer_filter is None and isinstance(target_modules, str) and \
                    target_modules.lower() == "all-linear" and not _peft_maps_expert_targets(model):
                expert_parameters = _moe_expert_target_parameters(
                    model, sorted(_MOE_MLP_LEAVES), exclude_modules = kwargs.get("exclude_modules"),
                    modules_to_save = modules_to_save)
            if blockers and isinstance(target_modules, str) and target_modules.lower() == "all-linear" and \
                    _moe_expert_target_parameters(model, sorted(_MOE_MLP_LEAVES)):
                # PEFT resolves "all-linear" to bare leaf names that its v5 MoE conversion maps onto the
                # frozen stacks; pass the Linears as parent-qualified suffixes (replicated layers match too).
                target_modules = _all_linear_suffixes(model)
                expert_parameters = expert_parameters or _moe_expert_target_parameters(
                    model, sorted(_MOE_MLP_LEAVES), None if replicated else layer_filter, layers_pattern,
                    kwargs.get("exclude_modules"), modules_to_save)
            # Stacks kept out of the automatic LoRA by modules_to_save still need the bare MLP leaves qualified below.
            frozen_stacks = expert_parameters or (blockers and _moe_expert_target_parameters(
                model, sorted(_MOE_MLP_LEAVES), None if replicated else layer_filter, layers_pattern,
                kwargs.get("exclude_modules")))
            if default_target_names and (blockers or layer_filter is not None) and \
                    _peft_maps_expert_targets(model) and not _peft_keeps_linear_targets() and \
                    _moe_expert_target_parameters(model, sorted(_MOE_MLP_LEAVES)):
                # PEFT would move dense gate/up/down_proj names onto the stacks too, past blockers and layer filter.
                remapped = _peft_expert_target_mapping(model)
                target_modules = [t for t in target_modules if t.rsplit(".", 1)[-1] not in remapped]
            if isinstance(target_modules, list) and frozen_stacks and blockers:
                # The stacks stay frozen, but PEFT's transformers v5 MoE conversion would map the bare MLP
                # leaves back onto them (a ParamWrapper that rejects lora_dropout / DoRA). Keep only the
                # real dense / shared projections, as parent-qualified suffixes so layer filters still work.
                target_modules = _qualified_leaves(model, target_modules, _MOE_MLP_LEAVES)
                if not target_modules:
                    raise ValueError(
                        f"Unsloth: {', '.join(blockers)} cannot apply to the stacked MoE expert weights "
                        f"{frozen_stacks}, and target_modules names nothing else to train. Drop "
                        f"{'it' if len(blockers) == 1 else 'them'} to train the experts, or add attention modules.")
            if expert_parameters and blockers:
                _print(f"{', '.join(blockers)} cannot apply to the stacked MoE expert weights "
                       f"{expert_parameters} (PEFT target_parameters), so they will NOT be trained. Drop "
                       f"{'it' if len(blockers) == 1 else 'them'} to train the experts too.")
            elif expert_parameters:
                kwargs["target_parameters"] = expert_parameters
                _print(f"MoE model: enabling LoRA on the stacked expert weights {expert_parameters}.")
        elif kwargs.get("target_parameters") and layers_to_transform not in (None, [], ()):
            # PEFT applies layers_to_transform to target_modules only.
            kwargs["target_parameters"] = _cpu_layer_parameters(
                model, kwargs["target_parameters"], layers_to_transform, layers_pattern)
        mapping = _peft_expert_target_mapping(model) if mlp and layers_to_transform not in (None, [], ()) and \
            isinstance(target_modules, list) and not kwargs.get("layer_replication") else {}
        # Routers (gate -> gate.weight) are left to PEFT.
        converted = [t for t in target_modules if isinstance(t, str) and t in mapping and
                     not mapping[t].endswith(".weight")] if mapping else []
        if converted and kwargs.get("finetune_language_layers", True):
            # PEFT's MoE conversion turns these bare names into suffix target_parameters reaching every layer.
            in_layers = _cpu_layer_parameters(
                model, sorted({mapping[t] for t in converted}), layers_to_transform, layers_pattern) or []
            kwargs["target_parameters"] = list(dict.fromkeys([*(kwargs.get("target_parameters") or []), *in_layers])) \
                or kwargs.get("target_parameters")
            target_modules = _qualified_leaves(model, target_modules, converted)
        if not attention and not mlp and target_modules != "all-linear":
            raise RuntimeError(
                "Unsloth: No modules to finetune - please select to finetune the attention and/or the mlp modules!"
            )
        if not remapped_targets and not (attention and mlp):
            if target_modules is None:
                from peft.utils.constants import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING
                default = TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING.get(
                    getattr(getattr(model, "config", None), "model_type", None))
                target_modules = default if isinstance(default, str) else (list(default) if default else None)
            # Regex strings and "all-linear" (every family, as on GPU) are used as given.
            if isinstance(target_modules, list) or (target_modules is None and kwargs.get("target_parameters")):
                kwargs["exclude_modules"], target_parameters = _apply_family_scope(
                    model, target_modules or [], attention, mlp, kwargs.get("exclude_modules"),
                    kwargs.get("target_parameters"))
                if "target_parameters" in kwargs:
                    kwargs["target_parameters"] = target_parameters
        from unsloth_zoo.peft_utils import exclude_token_selectors
        exclude_modules = exclude_token_selectors(
            model, caller_targets, target_modules, kwargs.get("exclude_modules"))
        if exclude_modules is not None:
            kwargs["exclude_modules"] = exclude_modules
        vision_layers = kwargs.get("finetune_vision_layers")
        # Text batches never run the towers, so LoRA there would not train.
        if vision_layers is False or (getattr(model, "_unsloth_cpu_image_text", False) and not vision_layers):
            from unsloth_zoo.peft_utils import merge_excluded_modules
            towers = _linears_outside_text_model(model)
            if towers:
                kwargs["exclude_modules"] = merge_excluded_modules(model, towers, [], kwargs.get("exclude_modules"))
        ensure_weight_tying = kwargs.pop("ensure_weight_tying", None)
        if getattr(model, "_need_to_train_embeddings", False) and kwargs.get("finetune_language_layers", True):
            # A layer filter keeps LoRA inside numbered layers, so it never adapts the vocabulary tables.
            lora_targets = target_modules if layers_to_transform is None else ()
            modules_to_save, indices, ensure_weight_tying = _train_added_token_rows(
                model, modules_to_save, lora_targets, kwargs.get("trainable_token_indices"), ensure_weight_tying,
                kwargs.get("exclude_modules"))
            if indices is not None:
                kwargs["trainable_token_indices"] = indices
        for key in ("finetune_vision_layers", "finetune_language_layers", "finetune_attention_modules",
                    "finetune_mlp_modules", "temporary_location", "qat_scheme"):
            kwargs.pop(key, None)
        if random_state is not None:
            torch.manual_seed(random_state)
        import inspect
        if ensure_weight_tying is not False and "ensure_weight_tying" in inspect.signature(LoraConfig).parameters:
            modules_to_save, ensure_weight_tying = _tie_saved_embeddings(model, modules_to_save, ensure_weight_tying)
        if ensure_weight_tying is not None and "ensure_weight_tying" in inspect.signature(LoraConfig).parameters:
            kwargs["ensure_weight_tying"] = ensure_weight_tying
        if isinstance(layers_to_transform, int) and not isinstance(layers_to_transform, bool):
            layers_to_transform = [layers_to_transform]  # PEFT can read a scalar 0 as an absent filter.
        if isinstance(target_modules, str) and layers_to_transform is not None:
            # A string that selects only expert stacks (already in target_parameters) names no module.
            target_modules = _cpu_layer_targets(model, target_modules, layers_to_transform, layers_pattern,
                                                allow_empty = bool(kwargs.get("target_parameters")))
            layers_to_transform = layers_pattern = None
        layers_pattern = _outer_layers_pattern(model, layers_to_transform, layers_pattern)
        # FastModel.get_peft_model(task_type = ...) is the caller's, as on GPU; omitted or None picks it from the model.
        task = kwargs.pop("task_type", None) or ("SEQ_CLS" if _is_sequence_classifier(model) else "CAUSAL_LM")
        config = LoraConfig(
            r = r,
            lora_alpha = lora_alpha,
            lora_dropout = lora_dropout,
            bias = bias,
            target_modules = target_modules,
            layers_to_transform = layers_to_transform,
            layers_pattern = layers_pattern,
            use_rslora = use_rslora,
            modules_to_save = modules_to_save,
            init_lora_weights = init_lora_weights,
            **({"loftq_config": loftq_config} if loftq_config is not None else {}),
            # SEQ_CLS makes PEFT train and save the classifier head (RewardTrainer's score), as on GPU.
            task_type = task,
            **kwargs,
        )
        # Before the adapters exist, so it is readable above an out-of-memory error.
        cost_note = getattr(model, "unsloth_expert_lora_cost_note", None)
        note = cost_note(config) if callable(cost_note) else None
        if note:
            print(note)
        FastCPUModel._prepare(model, use_gradient_checkpointing)
        if use_gradient_checkpointing in (True, "unsloth") and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        _install_wrapped_linear_lora(model)
        from unsloth_zoo.grouped_linear_lora import grouped_linear_classes, install_grouped_linear_lora
        install_grouped_linear_lora(grouped_linear_classes(model))
        from unsloth_zoo.portable_expert_adapters import patch_portable_expert_adapters
        patch_portable_expert_adapters()
        peft_model = get_peft_model(model, config)
        # Snapshot before the dtype casts below, as the GPU get_peft_model does.
        from .residual_lora import snapshot_residual_lora_init
        snapshot_residual_lora_init(peft_model, init_lora_weights)
        additions = getattr(model, "_unsloth_added_rows", None)
        if additions and kwargs.get("trainable_token_indices"):
            tokenizer = getattr(model, "_saved_temp_tokenizer", None)
            if isinstance(getattr(tokenizer, "init_kwargs", None), dict):
                tokenizer.init_kwargs[model._unsloth_added_rows_key] = additions
        _portable_wrapped_linear_targets(peft_model)
        if mlp:
            _warn_frozen_expert_stacks(peft_model, requested_targets)
        _frozen_bf16_for(peft_model, training = True)  # after PEFT froze the base weights
        widen_trainable_tables(peft_model)
        _apply_cpu_lora_dtype(peft_model, lora_dtype)
        if max_seq_length is not None:
            peft_model.max_seq_length = max_seq_length
        FastCPUModel._attach(peft_model)
        return peft_model

    @staticmethod
    def for_training(model, use_gradient_checkpointing = None):
        model.train()
        release_answer_weights(model)
        _frozen_bf16_for(model, training = True)
        _set_inference_mode(model, False)
        # None keeps whatever from_pretrained / get_peft_model set up; an explicit value switches it.
        if use_gradient_checkpointing is not None and hasattr(model, "gradient_checkpointing_enable"):
            model._unsloth_cpu_gradient_checkpointing = use_gradient_checkpointing
            from .trainer import restore_partial_checkpointing
            restore_partial_checkpointing(model)
            if use_gradient_checkpointing:
                if not _non_reentrant_checkpointing_on(model):
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
            elif _is_activation_checkpointing(model):
                model.gradient_checkpointing_disable()
        return model

    @staticmethod
    def for_inference(model):
        model.eval()
        release_fp16_decode(model)  # eval-mode generate decodes 16-bit models through their own weights
        release_onednn_decode(model)
        if cpu_bf16_supported():
            release_kept_packs(model)  # one row is as fast through plain bf16 weights
        _frozen_bf16_for(model, training = False)
        _set_inference_mode(model, True)
        return model

    @staticmethod
    def _attach(model):
        generate = getattr(model, "generate", None)
        func = getattr(generate, "__func__", None)
        if func is not None and generate.__self__ is model and not getattr(func, "_unsloth_cpu", False):
            # Bound per instance (MethodType), so deepcopy rebinds it to the copy.
            model.generate = types.MethodType(_unpack_encoding_generate(func), model)
        # CPU / MPS decode (GRPO rollouts too): KV written in place, not torch.cat of the whole cache per token.
        from .kv_cache import install as _install_growable_kv
        _install_growable_kv(model)
        # do_sample on CPU: torch.multinomial's one draw without the serial exponential_ fill (same samples).
        from .sampling import install as _install_fast_multinomial
        _install_fast_multinomial()
        if not isinstance(getattr(model, "warnings_issued", None), dict):
            # transformers >= 5.1 dropped it, but TRL's trainers still write to it.
            model.warnings_issued = {}
        model.for_training = types.MethodType(lambda self, *a, **k: FastCPUModel.for_training(self, *a, **k), model)
        model.for_inference = types.MethodType(lambda self: FastCPUModel.for_inference(self), model)
        model.save_pretrained_merged = types.MethodType(save_pretrained_merged, model)
        model.push_to_hub_merged = types.MethodType(push_to_hub_merged, model)
        model.save_pretrained_gguf = types.MethodType(save_pretrained_gguf, model)


# Unsloth's projection names -> the fused module some architectures use instead (Phi-3: qkv_proj, gate_up_proj).
_FUSED_PROJECTIONS = {"q_proj": "qkv_proj", "k_proj": "qkv_proj", "v_proj": "qkv_proj",
                      "gate_proj": "gate_up_proj", "up_proj": "gate_up_proj"}


def _embedding_leaf(name):
    leaf = name.rsplit(".", 1)[-1] if type(name) is str else None
    return leaf if leaf in ("embed_tokens", "lm_head") else None


def _lora_targets(target_modules, name, exclude_modules = None):
    if exclude_modules and _lora_targets(exclude_modules, name):
        return False
    if isinstance(target_modules, str):
        return target_modules != "all-linear" and re.fullmatch(target_modules, name) is not None
    return any(name == t or name.endswith("." + t) for t in target_modules or ())


def _tie_saved_embeddings(model, modules_to_save, ensure_weight_tying):
    """Keep a tied pair from training as two diverging copies: save only a bare embed_tokens and let PEFT re-tie lm_head."""
    if not isinstance(modules_to_save, (list, tuple)) or \
            not {"embed_tokens", "lm_head"} <= set(map(_embedding_leaf, modules_to_save)):
        return modules_to_save, ensure_weight_tying
    inputs, outputs = model.get_input_embeddings(), model.get_output_embeddings()
    if outputs is None or getattr(outputs, "weight", None) is not inputs.weight:
        return modules_to_save, ensure_weight_tying
    # PEFT resolves a bare name by suffix: only rewrite when it selects exactly this one table.
    found = [m for n, m in model.named_modules() if _embedding_leaf(n) == "embed_tokens"]
    if len(found) != 1 or found[0] is not inputs:
        return modules_to_save, ensure_weight_tying
    kept = ["embed_tokens" if _embedding_leaf(m) == "embed_tokens" else m
            for m in modules_to_save if _embedding_leaf(m) != "lm_head"]
    return list(dict.fromkeys(kept)), True


def _train_added_token_rows(model, modules_to_save, target_modules, trainable_token_indices, ensure_weight_tying,
                            exclude_modules = None):
    """add_new_tokens gives new tokens identical rows that frozen tables can't separate, so train both sides, as on GPU."""
    if trainable_token_indices:
        if isinstance(trainable_token_indices, dict):
            return modules_to_save, trainable_token_indices, ensure_weight_tying
        inputs, outputs = model.get_input_embeddings(), model.get_output_embeddings()
        if outputs is None or getattr(outputs, "weight", None) is inputs.weight:
            return modules_to_save, trainable_token_indices, ensure_weight_tying
        names = {id(m): n for n, m in model.named_modules()}
        input_name, output_name = names.get(id(inputs)), names.get(id(outputs))
        full = [modules_to_save] if isinstance(modules_to_save, str) else list(modules_to_save or ())
        # A LoRA head cannot also take a TrainableTokensWrapper in PEFT.
        if input_name is None or output_name is None or output_name in full or \
                "lm_head" == _embedding_leaf(output_name) and "lm_head" in map(_embedding_leaf, full) or \
                _lora_targets(target_modules, output_name, exclude_modules):
            return modules_to_save, trainable_token_indices, ensure_weight_tying
        _print(f"you added new tokens, so `{output_name}` also trains the rows in trainable_token_indices.")
        return modules_to_save, {input_name: trainable_token_indices, output_name: trainable_token_indices}, \
            ensure_weight_tying
    full = [modules_to_save] if isinstance(modules_to_save, str) else list(modules_to_save or ())
    inputs, outputs = model.get_input_embeddings(), model.get_output_embeddings()
    names = {id(m): n for n, m in model.named_modules()}
    tables = [(names.get(id(inputs)), "embed_tokens")]
    if outputs is not None:
        tables.append((names.get(id(outputs)), "lm_head"))
    # The model's own leaf names (GPT-2: wte); PEFT resolves a bare modules_to_save entry by suffix.
    leaves = [path.rsplit(".", 1)[-1] if path else default for path, default in tables]
    def trained(path, leaf):
        return any(type(m) is str and (m == path or m.rsplit(".", 1)[-1] == leaf) for m in full) or \
            _lora_targets(target_modules, path or leaf, exclude_modules)
    missing = [leaf for (path, _), leaf in zip(tables, leaves) if not trained(path, leaf)]
    if not missing:
        return full, None, ensure_weight_tying
    _print(f"you added new tokens, so {' and '.join(missing)} are trained too.")
    full.extend(missing)
    tied = outputs is not None and (getattr(outputs, "weight", None) is inputs.weight or
                                    bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False)))
    from peft import LoraConfig
    import inspect
    # Train one tied table: PEFT re-ties the head only for a bare "embed_tokens" entry; other names keep two copies.
    if tied and ensure_weight_tying is None and leaves[0] == "embed_tokens" and leaves[0] in full and \
            any(type(m) is str and m.rsplit(".", 1)[-1] == leaves[1] for m in full) and \
            "ensure_weight_tying" in inspect.signature(LoraConfig).parameters:
        full = [m for m in full if not (type(m) is str and m.rsplit(".", 1)[-1] == leaves[1])]
        ensure_weight_tying = True
    return full, None, ensure_weight_tying


def _non_capturing_pattern(pattern):
    """`pattern` with each capturing group made non-capturing; the same names match. None if it cannot be."""
    out, i, in_class = [], 0, False
    while i < len(pattern):
        c = pattern[i]
        if c == "\\":
            if not in_class and pattern[i + 1 : i + 2].isdigit():
                return None  # a backreference needs its group
            out.append(pattern[i : i + 2])
            i += 2
            continue
        if in_class:
            in_class = c != "]" or out[-1] == "[" or out[-2:] == ["[", "^"]  # a leading ] is literal
        elif c == "[":
            in_class = True
        elif c == "(" and pattern[i + 1 : i + 2] != "?":
            c = "(?:"
        elif pattern.startswith("(?P<", i):
            return None  # a named group may be referenced by (?P=name)
        out.append(c)
        i += 1
    rewritten = "".join(out)
    try:
        return rewritten if re.compile(rewritten).groups == 0 else None
    except re.error:
        return None


def _non_capturing_layers_pattern(layers_pattern):
    patterns = [layers_pattern] if isinstance(layers_pattern, str) else layers_pattern
    if not isinstance(patterns, (list, tuple)) or not all(isinstance(p, str) for p in patterns):
        return layers_pattern
    rewritten = [_non_capturing_pattern(p) for p in patterns]
    if any(r is None for r in rewritten):
        return layers_pattern
    return rewritten[0] if isinstance(layers_pattern, str) else type(layers_pattern)(rewritten)


def _total_transformer_layers(model):
    """The decoder block count FastModel reads for finetune_last_n_layers (config, then its text_config)."""
    config = getattr(model, "config", None)
    for source in (config, getattr(config, "text_config", None)):
        for key in ("num_hidden_layers", "n_layer", "n_layers", "num_layers"):
            value = getattr(source, key, None)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    return None


def _outer_layers_pattern(model, layers_to_transform, layers_pattern = None):
    """PEFT < 0.20 reads a name's last number as the layer, so name the outer stack ("layers") as the pattern."""
    if not layers_to_transform or layers_pattern:
        return layers_pattern
    from peft import LoraConfig
    from peft.tuners.tuners_utils import check_target_module_exists

    probe = LoraConfig(target_modules = ["proj"], layers_to_transform = [1])
    if check_target_module_exists(probe, "model.layers.1.experts.0.proj"):
        return layers_pattern
    names = [name.split(".") for name, _ in model.named_modules()]
    numbered = [(name, [i for i in range(2, len(name) - 1) if name[i].isdigit()]) for name in names]
    if not any(len(at) > 1 for _, at in numbered):
        return layers_pattern
    return sorted({name[at[0] - 1] for name, at in numbered if at})


def _cpu_layer_targets(model, targets, layers, pattern, allow_empty = False):
    if targets.lower() == "all-linear":
        from peft import LoraConfig
        from peft.tuners.tuners_utils import _maybe_include_all_linear_layers

        linear = _maybe_include_all_linear_layers(LoraConfig(target_modules = "all-linear"), model).target_modules

        def matches(name):
            return name in linear or name.rsplit(".", 1)[-1] in linear
    else:
        matches = re.compile(targets).fullmatch

    patterns = [pattern] if isinstance(pattern, str) else list(pattern or [])
    # Like FastModel, match the first numbered layer, not a nested expert index.
    selectors = [re.compile(rf"(?:^|.*?\.)(?:{p})\.(?P<idx>\d+)\.") for p in patterns if p]
    if not selectors:
        selectors = [re.compile(r".*?\.[^.]*\.(?P<idx>\d+)\.")]
    selected = []
    for name, _ in model.named_modules():
        if name and matches(name):
            for selector in selectors:
                match = selector.match(name)
                if match:
                    if int(match.group("idx")) in layers:
                        selected.append(name)
                    break
    if not selected and not allow_empty:
        raise ValueError("Unsloth: no LoRA targets match the requested layers_to_transform.")
    return selected


def _cpu_layer_parameters(model, targets, layers, pattern):
    layers = [layers] if isinstance(layers, int) else list(layers)
    targets = [targets] if isinstance(targets, str) else list(targets)
    patterns = [pattern] if isinstance(pattern, str) else list(pattern or [])
    selectors = [re.compile(rf"(?:^|.*?\.)(?:{p})\.(?P<idx>\d+)\.") for p in patterns if p] or \
        [re.compile(r".*?\.[^.]*\.(?P<idx>\d+)\.")]
    selected = []
    for name, _ in model.named_parameters():
        if not _lora_targets(targets, name):
            continue
        for selector in selectors:
            match = selector.match(name)
            if match:
                if int(match.group("idx")) in layers:
                    selected.append(name)
                break
    return selected or None


def _qualified_leaves(model, target_modules, leaves):
    """Bare `leaves` as parent-qualified suffixes of real modules, so layers_to_transform still applies."""
    leaves = set(leaves).intersection(target_modules)
    if not leaves:
        return target_modules
    live = {".".join(name.split(".")[-2:]) for name, _ in model.named_modules() if name.rsplit(".", 1)[-1] in leaves}
    return [t for t in target_modules if t not in leaves] + sorted(live)


_MOE_MLP_LEAVES = frozenset(("gate_proj", "up_proj", "down_proj", "gate_up_proj"))
_PARAM_WRAPPER_BLOCKERS = ("use_dora", "lora_bias", "fan_in_fan_out", "velora_config", "kasa_config",
                           "alora_invocation_tokens", "arrow_config", "monteclora_config", "use_bdlora")


def _peft_expert_target_mapping(model):
    try:
        from peft.utils import transformers_weight_conversion as conversion
    except ImportError:
        return {}
    kind = getattr(getattr(model, "config", None), "model_type", None)
    family = getattr(conversion, "_MODEL_TO_CONVERSION_PATTERN", {}).get(kind)
    return getattr(conversion, "_MOE_TARGET_MODULE_MAPPING", {}).get(family, {})


def _peft_keeps_linear_targets():
    try:
        from peft.utils import transformers_weight_conversion as conversion
    except ImportError:
        return False
    convert = getattr(conversion, "convert_peft_config_for_transformers", None)
    return getattr(convert, "_unsloth_keeps_linear_targets", False)


def _peft_maps_expert_targets(model):
    return bool(_peft_expert_target_mapping(model))


def _needs_native_expert_regex(model, regex, stacked):
    if not stacked or not re.search(r"(?<!\w)experts(?!\w)", regex):
        return False
    mapping = _peft_expert_target_mapping(model)
    if not mapping:
        return True
    matches = re.compile(regex).fullmatch
    # PEFT still remaps the router and pre-fusion names this regex matches; a native adapter would double them.
    for old, new in mapping.items():
        if old == new:
            continue
        if any(matches(f"{path}.{old}") for path, _ in stacked.get(new, ())):
            return False
        if new.endswith(".weight") and any(
            path.rsplit(".", 1)[-1] == old and matches(path) for path, _ in model.named_modules()
        ):
            return False
    # PEFT only maps module leaves, so stacks it keeps (Qwen3-MoE down_proj) or never maps (gate_up_proj) fall here.
    return any(mapping.get(leaf, leaf) == leaf and matches(f"{path}.{leaf}")
               for leaf, entries in stacked.items() for path, _ in entries)


def _all_linear_suffixes(model):
    """"all-linear" as parent-qualified suffixes of every nn.Linear except the output head, as PEFT selects them."""
    output = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    return sorted({".".join(name.split(".")[-2:]) for name, module in model.named_modules()
                   if isinstance(module, torch.nn.Linear) and module is not output})


def _is_bnb_expert_stack(param):
    # Bnb4bitQuantize stores packed bytes. ParamWrapper uses the logical shape recorded at conversion.
    shape = getattr(param, "_original_shape", None)
    if shape is None or len(shape) != 3 or getattr(param, "quant_state", None) is None:
        return False
    from peft.utils.integrations import get_bnb_param_type
    return get_bnb_param_type(param) == "4bit"


def _is_packed_expert_stack(param):
    # Left out, PEFT's v4 conversion fuses bare gate_proj / up_proj onto gate_up_proj at rank 2r (or freezes it).
    shape = getattr(param, "_original_shape", None)
    # An MXFP4 stack takes one only where its model gives PEFT the logical shape as `ds_shape` (NemoChonk).
    packed = getattr(param, "packed_format", None) is not None or (
        getattr(param, "mxfp4_scales", None) is not None and getattr(param, "ds_shape", None) is not None
    )
    return packed and shape is not None and len(shape) == 3


def _moe_expert_target_parameters(model, requested, layers = None, pattern = None, exclude_modules = None,
                                  modules_to_save = None):
    """target_parameters for stacked expert weights named by requested MLP leaves; target_modules cannot reach them."""
    regex = requested if isinstance(requested, str) and requested not in _MOE_MLP_LEAVES else None
    if isinstance(requested, str):
        requested = [] if regex else [requested]
    wanted = {t for t in requested or () if isinstance(t, str) and t in _MOE_MLP_LEAVES}
    if not wanted and not regex:
        return None
    leaves = []
    if wanted & {"gate_proj", "up_proj", "gate_up_proj"}:
        leaves.append("gate_up_proj")
    if "down_proj" in wanted:
        leaves.append("down_proj")
    stacked = {}
    for module_name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) or module_name.rsplit(".", 1)[-1] != "experts":
            continue
        for param_name, param in module.named_parameters(recurse = False):
            # Other low-bit stacks (plain float8 / float4 tensors) cannot take a ParamWrapper delta.
            if _is_bnb_expert_stack(param) or _is_packed_expert_stack(param) or (
                param.dim() >= 3 and param.is_floating_point() and not _is_low_bit_float(param.dtype)
            ):
                stacked.setdefault(param_name, []).append((module_name, param_name))
    if regex:
        if layers is None and not _needs_native_expert_regex(model, regex, stacked):
            return None
        leaves = sorted(_MOE_MLP_LEAVES.intersection(stacked))
    if "gate_up_proj" in leaves and "gate_up_proj" not in stacked:
        leaves.remove("gate_up_proj")
        leaves[:0] = [leaf for leaf in ("gate_proj", "up_proj")
                      if leaf in stacked and (leaf in wanted or "gate_up_proj" in wanted)]
    selectors = None
    if layers is not None:
        patterns = [pattern] if isinstance(pattern, str) else list(pattern or [])
        selectors = [re.compile(rf"(?:^|.*?\.)(?:{p})\.(?P<idx>\d+)\.") for p in patterns if p] or \
            [re.compile(r".*?\.[^.]*\.(?P<idx>\d+)\.")]
    kept, skipped = [], False
    full = [modules_to_save] if isinstance(modules_to_save, str) else list(modules_to_save or ())
    for leaf in leaves:
        for module_name, param_name in stacked.get(leaf, ()):
            # PEFT excludes modules_to_save (and their children) from target_modules only, then raises on a ParamWrapper.
            if full and any(isinstance(name, str) and f".{name}." in f".{module_name}." for name in full):
                skipped = True
                continue
            if regex and regex.lower() != "all-linear":
                aliases = [param_name] + (["gate_proj", "up_proj"] if param_name == "gate_up_proj" else [])
                if not any(re.fullmatch(regex, f"{module_name}.{alias}") for alias in aliases):
                    skipped = True
                    continue
            if exclude_modules and (_lora_targets(exclude_modules, module_name) or
                                    _lora_targets(exclude_modules, f"{module_name}.{param_name}")):
                skipped = True
                continue
            if selectors is not None:
                match = next((m for m in (s.match(module_name + ".") for s in selectors) if m), None)
                if match is None or int(match.group("idx")) not in layers:
                    skipped = True
                    continue
            kept.append((module_name, param_name))
    # Suffix form (as on GPU) unless a filter dropped stacks: PEFT matches by suffix, so the dropped ones would return.
    out = [f"{m}.{p}" if skipped else ".".join(m.split(".")[-2:] + [p]) for m, p in kept]
    return list(dict.fromkeys(out)) or None


def _warn_frozen_expert_stacks(peft_model, requested):
    if not isinstance(requested, str) or requested in _MOE_MLP_LEAVES:
        return
    if not re.search(r"gate|up_proj|down|mlp|expert|all-linear", requested):
        return
    from peft.tuners.lora.layer import ParamWrapper
    stacked, wrapped = {}, set()
    for name, module in peft_model.named_modules():
        if isinstance(module, ParamWrapper):
            wrapped.add((id(module.get_base_layer()), module.parameter_name))
        elif ".experts" in f".{name}" and not isinstance(module, torch.nn.Linear):
            for n, p in module.named_parameters(recurse = False):
                if p.dim() >= 3 or _is_bnb_expert_stack(p):
                    stacked[(id(module), n)] = n
    frozen = sorted({n for key, n in stacked.items() if key not in wrapped})
    if frozen:
        _print(f"target_modules = {requested!r} does not reach the stacked MoE expert weights {frozen}, so they "
               "will NOT be trained. Pass a list such as ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', "
               "'up_proj', 'down_proj'] to train them.")


def _with_fused_projections(target_modules, leaf_names):
    """Add fused projections for split names, else Llama-style targets freeze Phi-3's Q/K/V."""
    out = list(target_modules)
    for name in target_modules:
        fused = _FUSED_PROJECTIONS.get(name)
        if fused and fused in leaf_names and name not in leaf_names and fused not in out:
            out.append(fused)
    return out


# Nearest ancestor decides, by attribute name and class: RecurrentGemma's temporal_block is an attention class on
# attention layers, and Nemotron-H keeps attention, MLP and Mamba blocks all under .mixer.
# LFM2's ShortConv replaces attention, so it follows the attention flag as in get_peft_regex.
_ATTENTION_WORDS = re.compile(r"attention|attn|shortconv")
_MLP_WORDS = re.compile(r"mlp|feed_?forward|ffn|expert|moe")
# Mamba mixers hold both the attention-like and the MLP-like projections.
_EITHER_WORDS = re.compile(r"mamba")


def _module_family(modules, name):
    parts = name.split(".")
    for depth in range(len(parts), 0, -1):
        module = modules.get(".".join(parts[:depth]))
        text = parts[depth - 1].lower() + " " + type(module).__name__.lower()
        for words, family in ((_EITHER_WORDS, "either"), (_ATTENTION_WORDS, "attention"), (_MLP_WORDS, "mlp")):
            if words.search(text):
                return family
    return "mlp"


def _apply_family_scope(model, target_modules, attention, mlp, exclude_modules = None, target_parameters = None):
    """(exclude_modules, target_parameters) without the switched-off family. Bare leaf targets stay leaves (so
    layers_to_transform and layer_replication still apply) and lose that family through exclude_modules; dotted
    paths are kept as given. Prunes inactive bare targets in place when the MLP is off."""
    from peft import LoraConfig
    from peft.tuners.tuners_utils import check_target_module_exists
    modules = dict(model.named_modules())
    enabled = {"attention": attention, "mlp": mlp, "either": attention or mlp}
    requested = list(target_modules)
    bare = [t for t in target_modules if "." not in t]
    dotted = [t for t in target_modules if "." in t]
    kept, dropped = list(dotted), []
    if bare:
        probe = LoraConfig(target_modules = bare)
        pinned = LoraConfig(target_modules = dotted) if dotted else None
        for name in modules:
            if not name or (pinned is not None and check_target_module_exists(pinned, name)):
                continue
            if check_target_module_exists(probe, name):
                (kept if enabled[_module_family(modules, name)] else dropped).append(name)
        if not mlp:
            # PEFT can convert bare MLP names (even absent or excluded modules) into stacked expert
            # target_parameters. Prune the loader's private list before conversion. Keep dotted pins
            # and any leaf used by an enabled module, including leaves shared across families.
            active = {name.rsplit(".", 1)[-1] for name in kept[len(dotted):]}
            target_modules[:] = [t for t in target_modules if "." in t or t in active]
    if target_parameters:
        selected = [p for p, _ in model.named_parameters()
                    if any(p == t or p.endswith("." + t) for t in target_parameters)]
        on = [p for p in selected if enabled[_module_family(modules, p.rsplit(".", 1)[0])]]
        if len(on) != len(selected):
            target_parameters = on or None
        kept += on
    if not kept:
        family = "attention" if not attention else "mlp"
        raise RuntimeError(
            f"Unsloth: target_modules = {requested} only selects {family} modules, which "
            f"finetune_{family}_modules = False switches off. Add the other family's projections to target_modules."
        )
    if not dropped:
        return exclude_modules, target_parameters
    from unsloth_zoo.peft_utils import merge_excluded_modules
    return merge_excluded_modules(model, dropped, kept, exclude_modules), target_parameters


def _install_wrapped_linear_lora(model):
    """LoRA on the inner .linear of Gemma4ClippableLinear (PEFT cannot target it); shares the GPU patch's marker."""
    if not any(type(m).__name__ == "Gemma4ClippableLinear" for m in model.modules()):
        return
    from peft.tuners.lora.model import LoraModel
    original = LoraModel._create_and_replace
    if getattr(original, "_unsloth_gemma4_clippable_linear_patched", False):
        return

    def create_and_replace(self, peft_config, adapter_name, target, target_name, parent, current_key = None, **kwargs):
        if type(target).__name__ == "Gemma4ClippableLinear" and hasattr(target, "linear"):
            return original(self, peft_config, adapter_name, target.linear, "linear", target,
                            current_key = current_key, **kwargs)
        return original(self, peft_config, adapter_name, target, target_name, parent,
                        current_key = current_key, **kwargs)

    create_and_replace._unsloth_gemma4_clippable_linear_patched = True
    create_and_replace._unsloth_original_create_and_replace = original
    LoraModel._create_and_replace = create_and_replace


def _portable_wrapped_linear_targets(peft_model):
    """Regex of the LoRA-wrapped modules as target_modules, so plain PEFT (not the Gemma4 wrapper) can reload it."""
    import re
    if not hasattr(peft_model, "get_base_model") or not isinstance(getattr(peft_model, "peft_config", None), dict):
        return
    base_model = peft_model.get_base_model()
    for adapter_name, config in peft_model.peft_config.items():
        wrapped, redirected = [], False
        for name, module in base_model.named_modules():
            lora = getattr(module, "lora_A", None), getattr(module, "lora_embedding_A", None)
            if not hasattr(module, "base_layer") or not any(hasattr(d, "keys") and adapter_name in d for d in lora):
                continue
            if hasattr(module, "parameter_name"):
                continue  # PEFT ParamWrapper (stacked experts): reloaded via target_parameters, which collides here
            wrapped.append(name)
            if name.endswith(".linear"):
                parent = base_model.get_submodule(name[: -len(".linear")])
                redirected = redirected or type(parent).__name__ == "Gemma4ClippableLinear"
        if not redirected:
            continue
        all_names = [n for n, _ in base_model.named_modules() if n and ".lora_" not in n and ".base_layer" not in n]
        collapsed = sorted({re.sub(r"\\\.\d+(?=\\\.|$)", r"\\.\\d+", re.escape(n)) for n in wrapped})
        regex = "(?:" + "|".join(collapsed) + ")"
        if {n for n in all_names if re.fullmatch(regex, n)} != set(wrapped):
            regex = "(?:" + "|".join(re.escape(n) for n in sorted(wrapped)) + ")"
        config.target_modules = regex
        # Rank / alpha keys fullmatch the inner .linear on reload, so each one matching a wrapper gets a .linear twin.
        inner = [n[: -len(".linear")] for n in wrapped if n.endswith(".linear")]
        for field in ("rank_pattern", "alpha_pattern"):
            patterns = getattr(config, field, None)
            if isinstance(patterns, dict) and patterns:
                # PEFT takes the first matching key, so each twin sits right after its key.
                out = {}
                for key, value in patterns.items():
                    out[key] = value
                    twin = f"(?:{key})\\.linear"
                    if twin not in patterns and any(re.match(rf"(.*\.)?({key})$", n) for n in inner):
                        out[twin] = value
                setattr(config, field, out)
        # The regex names exactly the wrapped modules: layer selectors (PEFT rejects them beside a str target) and
        # exclusions (which could drop an inner .linear the regex names) no longer apply.
        config.layers_to_transform = None
        config.layers_pattern = None
        if hasattr(config, "exclude_modules"):
            config.exclude_modules = None


def _apply_rope_overrides(resolver, model_name, max_seq_length, kwargs, token, revision, trust_remote_code,
                          probe_kwargs):
    """Overrides go into kwargs, or onto a config copy (transformers 5 would not let kwargs override a passed config)."""
    from transformers import AutoConfig, PretrainedConfig
    config = kwargs.get("config")
    # Hand a GGUF config read here to the load below, or transformers parses the GGUF header a second time.
    reuse_gguf = False
    if not isinstance(config, PretrainedConfig):
        try:
            gguf = {"gguf_file": kwargs["gguf_file"]} if kwargs.get("gguf_file") else {}
            config = AutoConfig.from_pretrained(config or model_name, token = token, revision = revision,
                                                trust_remote_code = trust_remote_code, **probe_kwargs, **gguf)
        except Exception:
            return
        # Only for a config with a causal LM class: the text-model fallback in _causal_lm_from_pretrained reads its own.
        from transformers import AutoModelForCausalLM
        reuse_gguf = (bool(gguf) and kwargs.get("config") is None
                      and type(config) in AutoModelForCausalLM._model_mapping)
    # VLM RoPE lives on the text config (the GPU route scales it too).
    # Composites get no max_seq_length auto-scaling: the GPU vision route applies only the caller's rope_scaling.
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    composite = text is not config
    overrides = resolver(text, kwargs.get("rope_scaling"), None if composite else max_seq_length)
    if not overrides and not reuse_gguf:
        return
    overrides = overrides or {}
    with warnings.catch_warnings():
        # transformers 5's rope_scaling alias FutureWarning: the caller did not write it.
        warnings.simplefilter("ignore", FutureWarning)
        # Undeclared keys (rope_scaling on transformers 4's Mistral / Gemma 2) would reach the model constructor as kwargs.
        if (not reuse_gguf and not composite and not isinstance(kwargs.get("config"), PretrainedConfig)
                and all(hasattr(config, k) for k in overrides)):
            kwargs.update(overrides)
            return
        import copy
        caller_config = isinstance(kwargs.get("config"), PretrainedConfig)
        config = copy.deepcopy(config)
        if not caller_config:
            # Config fields in kwargs move onto this config; with config= set, transformers would pass them to the model.
            loading = {"dtype", "torch_dtype", "quantization_config", "attn_implementation", "_attn_implementation"}
            fields = config.to_dict()
            # rope_scaling is an alias of rope_parameters on transformers 5, so it is not in to_dict().
            for key in [k for k in kwargs if (k in fields or k == "rope_scaling") and k not in loading]:
                value = kwargs.pop(key)
                rope = getattr(config, "rope_parameters", None)
                if key == "rope_scaling" and isinstance(value, dict) and isinstance(rope, dict) \
                        and "rope_theta" not in value and rope.get("rope_theta") is not None:
                    # Its setter replaces rope_parameters whole: keep the checkpoint's rope_theta.
                    value = {**value, "rope_theta": rope["rope_theta"]}
                setattr(config, key, value)
        target = config.get_text_config() if composite else config
        for key, value in overrides.items():
            setattr(target, key, value)
    kwargs.pop("rope_scaling", None)
    kwargs["config"] = config


def _is_sequence_classifier(model):
    return type(model).__name__.endswith("ForSequenceClassification")


def _causal_lm_from_pretrained(model_name, load_kwargs, kwargs):
    """Configs with no causal LM class (Inkling 2) load their text model, as transformers does for Qwen3.5/Qwen4.
    An explicit num_labels loads AutoModelForSequenceClassification, as the GPU route does (reward models)."""
    from transformers import AutoConfig, AutoModelForCausalLM
    if kwargs.get("num_labels") is not None:
        from transformers import AutoModelForSequenceClassification
        if kwargs.get("config") is not None:
            # transformers would hand these to the model constructor beside an explicit config (the RoPE override sets
            # one), so they go on a copy of it; num_labels first, since its setter rebuilds id2label.
            import copy
            kwargs = dict(kwargs)
            kwargs["config"] = copy.deepcopy(kwargs["config"])
            for key in ("num_labels", "id2label", "label2id", "problem_type"):
                if key in kwargs:
                    setattr(kwargs["config"], key, kwargs.pop(key))
        return _load_with_its_weights(AutoModelForSequenceClassification, model_name, **load_kwargs, **kwargs)
    try:
        return _load_with_its_weights(AutoModelForCausalLM, model_name, **load_kwargs, **kwargs)
    except ValueError as error:
        from transformers import PretrainedConfig
        passed = kwargs.get("config")
        if "Unrecognized configuration class" not in str(error) or \
                (passed is not None and not isinstance(passed, PretrainedConfig)):
            raise
        if passed is not None:
            # Reuse the passed config: re-reading it from disk would drop the RoPE override.
            config = passed
            kwargs = {k: v for k, v in kwargs.items() if k != "config"}
        else:
            config_kwargs = {k: v for k, v in kwargs.items() if k in ("cache_dir", "local_files_only", "subfolder")}
            config = AutoConfig.from_pretrained(
                model_name, token = load_kwargs.get("token"), revision = load_kwargs.get("revision"),
                trust_remote_code = load_kwargs.get("trust_remote_code", False), **config_kwargs,
            )
        text = config.get_text_config() if hasattr(config, "get_text_config") else None
        if text is None or text is config or type(text) not in AutoModelForCausalLM._model_mapping:
            if not _has_image_text_class(config):
                raise
            return _image_text_from_pretrained(model_name, config, load_kwargs, kwargs)
        quantization_config = getattr(config, "quantization_config", None)
        if quantization_config is not None and getattr(text, "quantization_config", None) is None:
            text.quantization_config = quantization_config
        _print(f"{type(config).__name__} has no causal LM class; loading its text model ({type(text).__name__}).")
        if "key_mapping" in kwargs or "output_loading_info" in kwargs:
            return AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs, config = text, **kwargs)
        # Llava-style checkpoints nest text weights under language_model; unmapped, they would load random.
        names = _nested_text_names(model_name, text, load_kwargs, kwargs)
        if names is None:
            model, info = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs, config = text,
                                                               output_loading_info = True, **kwargs)
            if not _text_weights_under_language_model(info):
                if _misses_weights(model, info, model_name) and _has_image_text_class(config):
                    del model, info
                    return _image_text_from_pretrained(model_name, config, load_kwargs, kwargs)
                _refuse_missing_weights(model, info, model_name)
                return model
            names = info["unexpected_keys"]
            del model, info
            gc.collect()
        legacy = any(key.startswith("language_model.") for key in names)
        from transformers import __version__
        from packaging.version import Version
        # transformers 4.x prefixes "model." onto keys when none starts with it, and rejects renames onto lm_head.
        old_prefixing = legacy and Version(__version__) < Version("5.0.0")
        key_mapping = {r"^language_model\.model\.": ""} if old_prefixing else _TEXT_KEY_MAPPING
        model, info = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs, config = text,
                                                           key_mapping = key_mapping, output_loading_info = True,
                                                           **kwargs)
        _drop_text_key_mapping(model)
        head = model.get_output_embeddings()
        if old_prefixing and "lm_head.weight" in info["missing_keys"] and head is not None \
                and head.weight is not model.get_input_embeddings().weight:
            config_kwargs = {k: v for k, v in kwargs.items() if k in ("cache_dir", "local_files_only", "subfolder")}
            weight = _checkpoint_tensor(model_name, "language_model.lm_head.weight", token = load_kwargs.get("token"),
                                        revision = load_kwargs.get("revision"), **config_kwargs)
            if weight is None:
                _print("could not read language_model.lm_head.weight: lm_head keeps its random initialisation.")
            else:
                with torch.no_grad():
                    head.weight.copy_(weight)
        if _misses_weights(model, info, model_name) and _has_image_text_class(config):
            del model, info, head
            return _image_text_from_pretrained(model_name, config, load_kwargs, kwargs)
        _refuse_missing_weights(model, info, model_name)
        return model


def _has_image_text_class(config):
    from transformers import AutoModelForImageTextToText
    # Encoder-decoders (Kosmos, UDOP) need more than text rows.
    return type(config) in AutoModelForImageTextToText._model_mapping and not getattr(config, "is_encoder_decoder", False)


def _misses_weights(model, info, model_name):
    """transformers renames some checkpoints' weights only for the full model (MiniMax-M3)."""
    try:
        _refuse_missing_weights(model, info, model_name)
    except ValueError:
        return True
    return False


def _image_text_from_pretrained(model_name, config, load_kwargs, kwargs):
    from transformers import AutoModelForImageTextToText
    gc.collect()
    _print(f"{type(config).__name__} has no text-only class; loading the full model. Only text is supported on CPU.")
    quantization = kwargs.get("quantization_config")
    if hasattr(quantization, "llm_int8_skip_modules"):
        # transformers 5.x matches skip names only at the start or end of the module path: "visual" misses model.visual.blocks.
        import copy
        from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES
        quantization = copy.deepcopy(quantization)
        quantization.llm_int8_skip_modules = sorted({*(quantization.llm_int8_skip_modules or ()),
                                                     *SKIP_QUANTIZATION_MODULES,
                                                     *(f"model.{name}" for name in SKIP_QUANTIZATION_MODULES)})
        kwargs = {**kwargs, "quantization_config": quantization}
    model = _load_with_its_weights(AutoModelForImageTextToText, model_name, **load_kwargs, config = config, **kwargs)
    model._unsloth_cpu_image_text = True
    model._unsloth_cpu_processor_files = _processor_files(model_name, load_kwargs, kwargs)
    return model


def _processor_files(model_name, load_kwargs, kwargs):
    """Processor config paths; merged saves must copy them, since the CPU backend loads only the tokenizer."""
    from transformers.utils import cached_file
    hub = {k: v for k, v in kwargs.items() if k in ("cache_dir", "local_files_only", "subfolder") and v is not None}
    found = []
    for name in ("processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
        try:
            path = cached_file(model_name, name, token = load_kwargs.get("token"), revision = load_kwargs.get("revision"),
                               _raise_exceptions_for_missing_entries = False, **hub)
        except Exception:
            path = None
        if path is not None:
            found.append(path)
    return found


def _kept_processor_files(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return [path for path in getattr(base, "_unsloth_cpu_processor_files", None) or () if os.path.isfile(path)]


def _copy_processor_files(model, save_directory):
    for path in _kept_processor_files(model):
        target = os.path.join(save_directory, os.path.basename(path))
        if not os.path.exists(target):
            shutil.copyfile(path, target)


def _text_model_prefixes(model):
    text_config = model.config.get_text_config()
    # Gemma 4 without shared KV layers (12B, 26B, 31B) hands out a proxy of its text config.
    text_config = getattr(text_config, "_real", text_config)
    return tuple(name + "." for name, module in model.named_modules()
                 if name and type(getattr(module, "config", None)) is type(text_config))


def _linears_outside_text_model(model):
    prefixes = _text_model_prefixes(model)
    head = model.get_output_embeddings()
    # PEFT targets Gemma 4's tower Linears by their wrapper (`q_proj`, not `q_proj.linear`).
    return [name for name, module in model.named_modules()
            if (isinstance(module, torch.nn.Linear) or isinstance(getattr(module, "linear", None), torch.nn.Linear))
            and module is not head and not name.startswith(prefixes)] if prefixes else []


def _freeze_outside_text_model(model):
    prefixes = _text_model_prefixes(model)
    if not prefixes:
        return
    head = model.get_output_embeddings()
    kept = {id(p) for p in head.parameters()} if head is not None else set()
    for name, param in model.named_parameters():
        if not name.startswith(prefixes) and id(param) not in kept:
            param.requires_grad_(False)


def _load_with_its_weights(auto_class, model_name, **kwargs):
    if kwargs.get("output_loading_info"):
        return auto_class.from_pretrained(model_name, **kwargs)
    loaded = None
    try:
        loaded = auto_class.from_pretrained(model_name, **{**kwargs, "output_loading_info": True})
    except (AttributeError, TypeError):
        if not kwargs.get("trust_remote_code"):
            raise
    if loaded is None:  # remote code whose own from_pretrained breaks on a (model, info) pair
        return auto_class.from_pretrained(model_name, **kwargs)
    if not isinstance(loaded, tuple):
        return loaded
    _refuse_missing_weights(*loaded, model_name)
    return loaded[0]


def _refuse_missing_weights(model, info, model_name):
    quantized = getattr(getattr(model, "config", None), "quantization_config", None)
    method = quantized.get("quant_method") if isinstance(quantized, dict) else getattr(quantized, "quant_method", None)
    packed = quantized is not None and getattr(method, "value", method) != "bitsandbytes"
    if packed and not hasattr(type(model), "_finalize_model_loading"):
        return  # transformers 4 reports packed tensors by other names than the parameters they fill
    missing = set(info.get("missing_keys") or ())
    parameters = dict(model.named_parameters(remove_duplicate = False)) if missing else {}
    found = {id(parameter) for name, parameter in parameters.items() if name not in missing}
    prefix = getattr(model, "base_model_prefix", "") + "."
    lost = [name for name in parameters
            if name in missing and name.startswith(prefix) and id(parameters[name]) not in found
            and "pooler" not in name.split(".")]  # masked LM checkpoints have none
    if not lost:
        return
    unused = sorted(info.get("unexpected_keys") or ())
    raise ValueError(
        f"Unsloth: {model_name} was not loaded: {len(lost)} of the {type(model).__name__} weights are not in the "
        f"checkpoint and would be random, for example {lost[0]}."
        + (f" The checkpoint has {len(unused)} tensors the model does not use, for example {unused[0]}."
           if unused else "")
    )


# Order matters: transformers 4.x takes the first match, so lm_head precedes the language_model prefixes.
_TEXT_KEY_MAPPING = {
    r"^language_model\.lm_head\.": "lm_head.",
    r"^model\.language_model\.": "model.",
    r"^model\.text_model\.": "model.",
    r"^language_model\.model\.": "model.",
}


def _text_weights_under_language_model(info):
    unexpected = set(info.get("unexpected_keys") or ())
    for key in info.get("missing_keys") or ():
        if key.startswith("lm_head."):
            candidates = ("language_model." + key,)
        elif key.startswith("model."):
            rest = key[len("model."):]
            candidates = ("language_model.model." + rest, "model.language_model." + rest, "model.text_model." + rest)
        else:
            continue
        if any(candidate in unexpected for candidate in candidates):
            return True
    return False


def _nested_text_names(model_name, text, load_kwargs, kwargs):
    """Tensor names when a load without _TEXT_KEY_MAPPING would find no text weights; None when unsure, and the load decides."""
    if any(kwargs.get(k) for k in ("gguf_file", "state_dict", "variant", "force_download")) \
            or kwargs.get("use_safetensors") is False or getattr(text, "transformers_weights", None):
        return None
    try:
        from safetensors import safe_open
        from transformers import AutoModelForCausalLM
        from transformers.utils import cached_file
        model_class = AutoModelForCausalLM._model_mapping[type(text)]
        if getattr(model_class, "_checkpoint_conversion_mapping", None):
            return None
        try:
            from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        except ImportError:
            pass
        else:
            # transformers may rename this text model's keys itself.
            if any(get_checkpoint_conversion_mapping(name) for name in (text.model_type, model_class.__name__)):
                return None
        hub = {k: v for k, v in kwargs.items() if k in ("cache_dir", "local_files_only", "subfolder") and v is not None}
        hub.update(token = load_kwargs.get("token"), revision = load_kwargs.get("revision"),
                   _raise_exceptions_for_missing_entries = False)
        path = cached_file(model_name, "model.safetensors", **hub)
        if path is not None:
            with safe_open(path, framework = "pt") as f:
                names = set(f.keys())
        else:
            path = cached_file(model_name, "model.safetensors.index.json", **hub)
            if path is None:
                return None
            with open(path, encoding = "utf-8") as f:
                names = set(json.load(f)["weight_map"])
    except Exception:
        return None
    if any(name.startswith(("model.embed_tokens.", "model.layers.", "model.norm.")) for name in names):
        return None
    nested = [prefix for prefix in ("language_model.model.", "model.language_model.", "model.text_model.")
              if prefix + "embed_tokens.weight" in names]
    return names if len(nested) == 1 else None


def _drop_text_key_mapping(model):
    """transformers 5.x reverses kept renamings on save: the text checkpoint keeps its own model. / lm_head. names."""
    conversions = getattr(model, "_weight_conversions", None)
    if not conversions:
        return
    ours = set(_TEXT_KEY_MAPPING) | {r"^language_model\.model\."}
    def is_ours(conversion):
        patterns = getattr(conversion, "source_patterns", None)
        patterns = [patterns] if isinstance(patterns, str) else list(patterns or ())
        return bool(patterns) and set(patterns) <= ours
    model._weight_conversions = [conversion for conversion in conversions if not is_ours(conversion)]


def _checkpoint_tensor(model_name, key, token = None, revision = None, subfolder = None, **hub_kwargs):
    try:
        import json
        from safetensors import safe_open
        from transformers.utils import cached_file

        def resolve(filename):
            return cached_file(model_name, filename, subfolder = subfolder or "", token = token, revision = revision,
                               _raise_exceptions_for_missing_entries = False, **hub_kwargs)

        index = resolve("model.safetensors.index.json")
        filename = json.load(open(index))["weight_map"][key] if index else "model.safetensors"
        with safe_open(resolve(filename), framework = "pt") as f:
            return f.get_tensor(key)
    except Exception:
        return None


def _pin_revision(model_name, revision, token, cache_dir = None, local_files_only = False):
    """Pin revision to the Hub's current commit; LookupError if the Hub lacks the repo or revision, else revision unchanged."""
    try:
        from huggingface_hub import constants
        from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError
        from transformers.utils.hub import hf_api, resolve_revision  # noqa: F401
    except ImportError:
        return revision
    if local_files_only or constants.HF_HUB_OFFLINE or os.path.exists(model_name):
        return revision
    try:
        return hf_api().resolve_revision(model_name, revision = revision, token = token, cache_dir = cache_dir)
    except (RepositoryNotFoundError, RevisionNotFoundError) as error:
        raise LookupError(model_name) from error
    except Exception:
        return revision


def _adapter_base_model(model_name, token, revision, **hub_kwargs):
    """(base model, base revision) when model_name is a PEFT adapter checkpoint (local dir or Hub repo), else None."""
    try:
        local = os.path.join(model_name, hub_kwargs.get("subfolder") or "")
        if os.path.isdir(model_name) and not os.path.isfile(os.path.join(local, "adapter_config.json")):
            return None
        from peft import PeftConfig
        # Cache-aware (works offline for a cached adapter); a plain model repo raises here.
        config = PeftConfig.from_pretrained(model_name, revision = revision, token = token, **hub_kwargs)
        if not config.base_model_name_or_path:
            return None
        base = config.base_model_name_or_path, getattr(config, "revision", None)
    except Exception:
        return None
    # A Hub adapter names its base itself: on Windows a UNC base would make the load probe a host the repo chose (SMB, NTLM).
    if not os.path.isdir(model_name):
        from unsloth_zoo.vision_utils import _is_network_share
        if _is_network_share(str(base[0])):
            raise ValueError(
                f"Unsloth: The adapter {model_name} names a base model on a network share ({base[0]!r}). "
                "Refusing to load it: download the base model and load the adapter from a local folder instead."
            )
    return base


_ADAPTER_VOCAB_SUFFIXES = (
    "embed_tokens.weight", "lm_head.weight", "wte.weight", "word_embeddings.weight", "embed_in.weight",
    "embed_out.weight",
)


def _fix_cpu_pad_token(model, tokenizer):
    # pad == EOS masks real stop labels; reuse an existing row only (a quantized / packed base cannot resize).
    from unsloth_zoo.pad_token import fix_pad_token
    fix_pad_token(tokenizer, model = model, allow_add = False)


def _restore_added_rows(model, tokenizer, rows, saved):
    """Must run before PEFT overlays its deltas; the highest trained ID only lower-bounds the vocab size."""
    history = (getattr(tokenizer, "init_kwargs", None) or {}).get(model._unsloth_added_rows_key)
    if not isinstance(history, list) or not history or not rows:
        return
    from unsloth_zoo.tokenizer_utils import _initialize_added_rows, _round_up_vocab
    size = model.get_input_embeddings().num_embeddings
    previous = None
    for entry in history:
        if not isinstance(entry, list) or len(entry) != 6:
            return
        base, start, end, multiple, pieces, alpha = entry
        if not all(type(i) is int for i in (base, start, end)) or base != size:
            return
        if not 0 < start <= size or not start < end <= len(tokenizer) or previous not in (None, start):
            return
        if multiple is not None and (type(multiple) is not int or multiple <= 1):
            return
        if type(alpha) not in (int, float) or not 0 <= alpha <= 1:
            return
        if pieces is not None and (
            not isinstance(pieces, list) or len(pieces) != end - start or
            any(not isinstance(p, list) or any(type(i) is not int or not 0 <= i < start for i in p) for p in pieces)
        ):
            return
        previous = end
        if end > size:
            size = _round_up_vocab(end, multiple)
    # A saved lm_head can coexist with sparse input deltas (or vice versa). Replay the missing
    # rows before PEFT overlays both, but a full table fixes the exact size it can load into.
    if previous != len(tokenizer) or rows > size or any(n != size for n in saved.values()):
        return
    for _, start, end, multiple, pieces, alpha in history:
        _initialize_added_rows(model, start, end, multiple, pieces, alpha)


def _saved_trimmed_vocab(model, paths, saved, rows, tokenizer_rows):
    """The adapter saved every vocabulary table in full at `rows` < the base's (resize_model_vocab shrank padding
    rows when training, e.g. to the tokenizer length): the base must be trimmed to match before PEFT loads it."""
    embeddings = model.get_input_embeddings()
    if not paths or not (0 < rows < embeddings.num_embeddings) or tokenizer_rows != rows:
        return False
    output = model.get_output_embeddings()
    tied = output is not None and getattr(output, "weight", None) is embeddings.weight
    for path in paths:
        module = model.get_submodule(path)
        size = next((n for name, n in saved.items() if name == path or name.endswith("." + path)), None)
        if size is None and tied and module is output:
            continue  # a tied head saved through the input table
        if size != rows:
            return False
    return True


def _adapter_vocab_rows(adapter_name, token = None, revision = None, subfolder = None, table_suffixes = (),
                        saved_tables = None, **hub_kwargs):
    """Vocab rows the adapter's embedding/lm_head tensors need, from the safetensors header; None if unreadable.
    `saved_tables` (a dict) receives {module path: rows} for each vocabulary table saved in full."""
    try:
        from safetensors import safe_open
        local = os.path.join(adapter_name, subfolder or "")
        if os.path.isdir(local):
            path = os.path.join(local, "adapter_model.safetensors")
            if not os.path.isfile(path):
                return None
        else:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(adapter_name, "adapter_model.safetensors", subfolder = subfolder,
                                   revision = revision, token = token, **hub_kwargs)
        rows, trainable_tokens = 0, False
        with safe_open(path, framework = "pt") as f:
            for key in f.keys():
                shape = f.get_slice(key).get_shape()
                trainable_tokens = trainable_tokens or "trainable_tokens_delta" in key
                if len(shape) != 2:
                    continue
                name = key.replace(".base_layer.", ".").replace(".token_adapter.", ".").replace(".lora_B.", ".")
                tables = _ADAPTER_VOCAB_SUFFIXES + tuple(table_suffixes)
                if name.endswith(tables):
                    rows = max(rows, shape[0])
                    if saved_tables is not None and ".lora_B." not in key:
                        saved_tables[name.replace(".modules_to_save.", ".").rsplit(".", 1)[0]] = shape[0]
                elif ".lora_embedding_A" in name:
                    # Only a vocabulary table's LoRA: GPT-2's wpe (positions) would read as the vocabulary size.
                    if (name.split(".lora_embedding_A", 1)[0] + ".weight").endswith(tables):
                        rows = max(rows, shape[1])
        if trainable_tokens:
            # Added tokens trained as trainable_token_indices deltas: the table must reach the highest index.
            if os.path.isdir(local):
                config_path = os.path.join(local, "adapter_config.json")
            else:
                config_path = hf_hub_download(adapter_name, "adapter_config.json", subfolder = subfolder,
                                              revision = revision, token = token, **hub_kwargs)
            with open(config_path, "r", encoding = "utf-8") as f:
                indices = json.load(f).get("trainable_token_indices")
            groups = indices.values() if isinstance(indices, dict) else [indices]
            flat = [int(i) for group in groups for i in (group or [])]
            if not flat:
                return None
            rows = max(rows, max(flat) + 1)
        return rows
    except Exception:
        return None


def _clamp_to_learned_positions(model, max_seq_length):
    """GPT-2 / OPT learned position tables cannot be extended, so a longer max_seq_length would index past them; RoPE models can run past their trained length."""
    config = getattr(model, "config", None)
    limit = getattr(config, "max_position_embeddings", None) or getattr(config, "n_positions", None)
    if not isinstance(limit, int) or max_seq_length is None or max_seq_length <= limit:
        return max_seq_length
    inputs = model.get_input_embeddings()
    learned = any(
        isinstance(m, torch.nn.Embedding) and m is not inputs and limit <= m.num_embeddings <= limit + 2
        for m in model.modules()
    )
    if learned:
        _print(f"max_seq_length = {max_seq_length} is longer than this model's {limit} learned positions, using {limit}.")
        return limit
    return max_seq_length


def _set_inference_mode(model, inference):
    """KV cache on and left padding for generate(), off and right padding for training, as on GPU."""
    inner = model
    for _ in range(3):
        if hasattr(inner, "config"):
            inner.config.use_cache = inference
        tokenizer = getattr(inner, "_saved_temp_tokenizer", None)
        if tokenizer is not None:
            tokenizer.padding_side = "left" if inference else "right"
        inner = getattr(inner, "base_model", None) or getattr(inner, "model", None)
        if inner is None:
            break


def _frozen_bf16_mode(model):
    inner, mode = model, None
    for _ in range(4):
        mode = mode or getattr(inner, "_unsloth_cpu_frozen_bf16", None)
        inner = getattr(inner, "base_model", None) or getattr(inner, "model", None)
        if inner is None:
            break
    return mode


# A rollout's fp32 copy of the frozen weights may use at most this share of the RAM still available.
_FP32_ROLLOUT_RAM_SHARE = 0.5


def _slow_bf16_upcast():
    """Apple Silicon: upcasting the bf16-stored projections on every decoded token made a Qwen3-0.6B GRPO step 1.6x
    slower (M1), so every train-mode rollout there decodes through an fp32 copy."""
    import platform
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


# AVX2-only x86 without native bf16 (EPYC 7763): the fp32 copy costs a fixed upcast and store-back per rollout and
# pays back per decoded token only for wide batches. Qwen3-0.6B GRPO step: 8 rollouts x 64 tokens 9.0-9.6% faster,
# 2 rollouts x 16 tokens 5.6-7.7% slower (two Linux EPYC 7763 runners).
_FP32_ROLLOUT_MIN_ROWS = 8
_FP32_ROLLOUT_MIN_NEW_TOKENS = 32


def _avx2_fp32_rollout(rows, new_tokens):
    """True on x86 without AVX-512 or native bf16 when the rollout decodes at least _FP32_ROLLOUT_MIN_ROWS rows for at
    least _FP32_ROLLOUT_MIN_NEW_TOKENS tokens. One decoded token through all Qwen3-0.6B projections took 200-231 ms
    with the per-call upcast and 159-197 ms through fp32 weights at 8 rows, but 96-113 vs 90-143 ms at 2 rows."""
    import platform
    if rows is None or new_tokens is None or rows < _FP32_ROLLOUT_MIN_ROWS or new_tokens < _FP32_ROLLOUT_MIN_NEW_TOKENS:
        return False
    if platform.machine().lower() not in ("x86_64", "amd64") or cpu_bf16_supported():
        return False
    from .runtime import cpu_flags
    flags = cpu_flags()
    return "avx2" in flags and "avx512f" not in flags


def _rollout_shape(model, args, kwargs):
    """(rows, new tokens) a generate call will decode, or (None, None) when they cannot be read."""
    ids = kwargs.get("input_ids", args[0] if args and isinstance(args[0], torch.Tensor) else None)
    if not isinstance(ids, torch.Tensor):
        ids = kwargs.get("inputs_embeds", None)
    if not isinstance(ids, torch.Tensor) or ids.dim() < 2:
        return None, None
    config = kwargs.get("generation_config", None) or getattr(model, "generation_config", None)
    def setting(name):
        value = kwargs.get(name, None)
        return getattr(config, name, None) if value is None else value
    rows = ids.shape[0] * max(1, int(setting("num_return_sequences") or 1))
    new_tokens = setting("max_new_tokens")
    if new_tokens is None and setting("max_length") is not None:
        new_tokens = int(setting("max_length")) - ids.shape[1]
    return rows, (int(new_tokens) if new_tokens is not None else None)


def _room_for_rollout_copy(extra):
    return room_for(extra, lambda: room_for_copies(_FP32_ROLLOUT_RAM_SHARE, available = available_ram() or 0, temporary = True))


def _fp32_rollout_fits(model, rows = None, new_tokens = None):
    """True when a train-mode rollout should decode through an fp32 copy of the frozen bf16 projections (Apple
    Silicon always, AVX2-only x86 for wide, long rollouts) and that copy (2 more bytes per weight) fits in RAM."""
    if not (_slow_bf16_upcast() or _avx2_fp32_rollout(rows, new_tokens)):
        return False
    extra = 2 * sum(m.weight.numel() for m in model.modules()
                    if isinstance(m, Bf16StoredLinear) and m.weight.dtype == torch.bfloat16 and not m.weight.requires_grad)
    if extra == 0:
        return False
    return extra <= _room_for_rollout_copy(extra)


# Train-mode rollouts of float32 weights under bf16 CPU autocast with the cast cache off (_disable_cpu_autocast_cache)
# cast every projection to bf16 per decoded token; cast each once per rollout instead (same rounding, same tokens).
ROLLOUT_BF16_CACHE_ENGAGED = [0]
_ROLLOUT_BF16_CACHE_MIN_NUMEL = 1 << 16  # LoRA adapters keep the per-call cast


def _rollout_bf16_cache_linears(model):
    if os.environ.get("UNSLOTH_CPU_ROLLOUT_BF16_CACHE", "1") == "0" or not isinstance(model, torch.nn.Module):
        return []
    if not cpu_bf16_supported():
        return []
    # Stock nn.Linear.forward only: subclasses (Falcon's matmul + bias, Llama4 / PhiMoE routers returning tuples)
    # and instance-patched forwards would change output.
    linears = [m for m in model.modules()
               if isinstance(m, torch.nn.Linear) and type(m).forward is torch.nn.Linear.forward
               and "forward" not in m.__dict__
               and isinstance(getattr(m, "weight", None), torch.Tensor) and m.weight.dtype == torch.float32
               and m.weight.device.type == "cpu" and m.weight.numel() >= _ROLLOUT_BF16_CACHE_MIN_NUMEL]
    if not linears:
        return []
    extra = 2 * sum(m.weight.numel() for m in {id(m.weight): m for m in linears}.values())
    if extra > _room_for_rollout_copy(extra):
        return []
    return linears


def _bf16_cached_linear_forward(module, cache, input):
    if not torch.is_grad_enabled() and torch.is_autocast_enabled("cpu") and \
            torch.get_autocast_dtype("cpu") == torch.bfloat16 and module.weight.dtype == torch.float32:
        weight = cache.get(module)
        if weight is None:
            weight = cache[module] = module.weight.detach().to(torch.bfloat16)
        return torch.nn.functional.linear(input, weight, module.bias)
    return torch.nn.Linear.forward(module, input)


@contextlib.contextmanager
def _rollout_bf16_weight_cache(model):
    linears = _rollout_bf16_cache_linears(model)
    if not linears:
        yield 0
        return
    cache = {}
    patched = []
    try:
        for m in linears:
            m.forward = functools.partial(_bf16_cached_linear_forward, m, cache)
            patched.append(m)
        yield len(patched)
    finally:
        for m in patched:
            m.__dict__.pop("forward", None)
        if cache:
            ROLLOUT_BF16_CACHE_ENGAGED[0] += 1
        cache.clear()


def _frozen_bf16_for(model, training):
    """Default frozen bf16 storage is for training only: generation upcasts the weights to fp32 (decode speed), and
    training stores them in bf16 again (half their RAM). UNSLOTH_CPU_FROZEN_BF16=1 keeps bf16 throughout."""
    if _frozen_bf16_mode(model) == "training" and isinstance(model, torch.nn.Module):
        # PEFT only: modules_to_save keep their bf16 optimizer dtype; a plain inference load still has requires_grad.
        set_bf16_stored_dtype(model, torch.bfloat16 if training else torch.float32,
                              frozen_only = bool(getattr(model, "peft_config", None)))


def _unpack_encoding_generate(generate):
    """Notebooks pass `input_ids = tokenizer.apply_chat_template(..., return_tensors = "pt")`, which is a
    BatchEncoding on transformers 5; generate() then fails on `.shape`. The GPU path unpacks it, so do the same."""
    @functools.wraps(generate)
    def wrapper(self, *args, **kwargs):
        encoding = kwargs.get("input_ids", None)
        if encoding is not None and not isinstance(encoding, torch.Tensor) and hasattr(encoding, "items"):
            for key, value in kwargs.pop("input_ids").items():
                kwargs.setdefault(key, value)
        restore = False
        decode16 = None
        allow_heap_trim()
        if isinstance(self, torch.nn.Module) and not self.training:
            # Inference-only loads and for_inference: fp32 frozen weights (a training-time callback keeps bf16).
            _frozen_bf16_for(self, training = False)
        # Decode only: SMT siblings where they speed up the per-token GEMVs (runtime.rollout_threads), then back.
        training_threads, threads = torch.get_num_threads(), None
        try:
            from .runtime import rollout_threads
            threads = rollout_threads()
            if threads:
                torch.set_num_threads(threads)
        except Exception:
            threads = None
        kept_beside_steps.start_rollout()
        try:
            rows, new_tokens = _rollout_shape(self, args, kwargs) if isinstance(self, torch.nn.Module) else (None, None)
            fp32_copy = isinstance(self, torch.nn.Module) and self.training and \
                _frozen_bf16_mode(self) == "training" and _fp32_rollout_fits(self, rows, new_tokens)
            if isinstance(self, torch.nn.Module) and self.training and fp16_decode_wanted(self, rows):
                # Train-mode rollouts on x86 without native bf16: frozen projections and the LM head decode through
                # fp16 packs (2 bytes per weight read, fp32 math), built on the rollout threads, instead of the
                # per-call bf16 upcast or the fp32 copy below.
                decode16 = fp16_decode(self, partial = not fp32_copy).__enter__()
                if not decode16.active:
                    decode16 = None
            if decode16 is None and isinstance(self, torch.nn.Module) and self.training:
                # Packs of only some layers would keep the others from the fp32 copy.
                decode16 = onednn_decode(self, rows, whole = fp32_copy).__enter__()
                if not decode16.active:
                    decode16 = None
            if decode16 is None and fp32_copy:
                # Generating mid-training (GRPO / online DPO rollouts, train mode) without packs: decode with fp32
                # frozen weights too, as upcasting every projection per token made a CPU GRPO step 1.6x slower on
                # Apple Silicon (and wide AVX2 rollouts slower), then store bf16.
                # inference_mode(False): converted under a caller's inference_mode, the weights would stay inference
                # tensors, and the next training forward could not save them for backward.
                with torch.inference_mode(False):
                    # Frozen projections only (the ones counted in _fp32_rollout_fits): a trainable one
                    # (modules_to_save) keeps bf16, as the restore below skips trainable weights and its optimizer
                    # state is bf16.
                    restore = set_bf16_stored_dtype(self, torch.float32, frozen_only = True) > 0
            set_stance = getattr(torch.compiler, "set_stance", None)
            modules = self.modules() if isinstance(self, torch.nn.Module) else ()
            # Train-mode rollouts of float32 weights: cast each projection to bf16 once, not per decoded token.
            weight_cache = _rollout_bf16_weight_cache(self) if isinstance(self, torch.nn.Module) and self.training \
                else contextlib.nullcontext()
            with weight_cache, dense_decode(self, new_tokens, rows):
                if set_stance is not None and any(getattr(m, "_compiled_call_impl", None) is not None for m in modules):
                    # Layers compiled for training would recompile per layer against the KV cache, up to the limit.
                    with set_stance("force_eager"):
                        return generate(self, *args, **kwargs)
                return generate(self, *args, **kwargs)
        finally:
            if decode16 is not None:
                decode16.__exit__(None, None, None)
            if threads:
                torch.set_num_threads(training_threads)
            if restore:
                with torch.inference_mode(False):
                    set_bf16_stored_dtype(self, torch.bfloat16)
            kept_beside_steps.end_rollout()
    wrapper._unsloth_cpu = True
    return wrapper


_FP8_TABLE_DTYPES = tuple(
    getattr(torch, name) for name in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, name)
)


def _scaled_fp8_table(module):
    """(weight, scale) of a per-tensor scaled fp8 table (transformers' FP8Embedding, Qwen4 n-gram), else None."""
    # TrainableTokensWrapper.weight constructs a dense merged vocabulary even on a dtype probe.
    scale = getattr(module, "weight_scale", None)
    if not isinstance(scale, torch.Tensor) or scale.numel() != 1:
        return None
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dtype not in _FP8_TABLE_DTYPES:
        return None
    return weight, scale


def _dequantized_fp8_table(weight, scale):
    return weight.detach().to(scale.dtype).mul_(scale.detach())


def _is_low_bit_float(dtype):
    return "float8_" in str(dtype) or "float4_" in str(dtype)


def _model_dtype(model):
    """model.dtype skipping scaled fp8 tables and float8 / float4 storage (an fp8 embed_tokens comes first)."""
    tables = {id(t) for m in model.modules() if (table := _scaled_fp8_table(m)) is not None for t in table}
    return next((p.dtype for p in model.parameters()
                 if p.is_floating_point() and id(p) not in tables and not _is_low_bit_float(p.dtype)),
                getattr(model, "dtype", None))


def _dequantize_fp8_tables(model):
    """Swap scaled fp8 tables for plain nn.Embedding: the CPU load dropped quantization_config, so fp8 codes on disk
    would be read back without their scale."""
    swapped = 0
    for name, module in list(model.named_modules()):
        table = _scaled_fp8_table(module)
        if table is None or not isinstance(module, torch.nn.Embedding):
            continue
        weight, scale = table
        plain = torch.nn.Embedding(
            module.num_embeddings, module.embedding_dim, padding_idx = module.padding_idx,
            device = "meta",
        )
        plain.weight = torch.nn.Parameter(_dequantized_fp8_table(weight, scale), requires_grad = False)
        model.set_submodule(name, plain)
        swapped += 1
    return swapped


def _is_compressed_tensors(model):
    quant = getattr(getattr(model, "config", None), "quantization_config", None)
    method = quant.get("quant_method") if isinstance(quant, dict) else getattr(quant, "quant_method", None)
    return str(getattr(method, "value", method)).lower() == "compressed-tensors"


def _check_experts_were_decoded(model, quant):
    """Fused experts are decoded by transformers' load conversions. A version that cannot do it leaves random or unscaled
    experts, without an error."""
    params = [name for name, _ in model.named_parameters()]
    linear = torch.nn.Linear(1, 1, device = "meta")
    for conversion in getattr(model, "_weight_conversions", None) or ():
        sources, targets = ([p.rstrip("$") for p in getattr(conversion, f"_original_{side}_patterns", None)
                             or getattr(conversion, f"{side}_patterns", None) or ()] for side in ("source", "target"))
        target = next(iter(targets), "")
        source = next((p for p in sources if ".experts.*." in p and ".weight" in p), None)
        param = next((name for name in params if target and name.endswith(target)), None)
        if source is None or param is None:
            continue
        from compressed_tensors.utils.match import is_match

        expert = param[: -len(target)] + source.rpartition(".weight")[0].replace("*", "0")
        scheme = next((group["weights"] for group in (quant.get("config_groups") or {}).values() if group.get("weights")
                       and is_match(expert, linear, group["targets"], quant.get("ignore") or ())), None)
        stored = ".weight" if scheme is None or scheme["num_bits"] == 8 else ".weight_packed"
        decodes = scheme is None or any(_is_fp8_dequantize(op) for op in getattr(conversion, "operations", None) or ())
        if not decodes or not any(p.endswith(stored) for p in sources):
            import transformers

            raise RuntimeError(
                f"Unsloth: transformers {transformers.__version__} cannot load the experts of this FP8 / NVFP4 model, so "
                "the model would be wrong. Update transformers, or load a 16-bit version of this model."
            )


def _is_packed_embedding(module):
    """An embedding stored as packed integers (Gemma 4 E2B / E4B `embed_tokens_per_layer` of the NVFP4 releases)."""
    scheme = getattr(getattr(module, "quantization_scheme", None), "weights", None)
    kind = getattr(scheme, "type", None)
    return (isinstance(module, torch.nn.Embedding) and getattr(module, "weight_packed", None) is not None
            and getattr(kind, "value", kind) == "int")


def _decode_packed_embedding(module, dtype):
    """In place: the class (Gemma scales its embeddings) and its buffers stay."""
    from compressed_tensors.compressors import decompress_module

    with torch.no_grad():
        decompress_module(module)
    weight = module.weight.detach().to(dtype)
    for name in [name for name in module._parameters if name.startswith("weight")]:
        del module._parameters[name]
    module.weight = torch.nn.Parameter(weight, requires_grad = False)
    for name in ("quantization_scheme", "quantization_status", "quantization_enabled", "forward"):
        vars(module).pop(name, None)


def _dequantize_compressed_linears(model):
    """Decode the FP8 / NVFP4 layers of a compressed-tensors model to its own dtype and make it a plain model.
    compressed-tensors itself decodes them in the first forward, so this takes no more memory. PEFT, full finetuning and
    merged saves need plain weights. False, and nothing changed, for another method or format."""
    if not _is_compressed_tensors(model):
        return False
    # Only now: saving_utils loads the GPU patch modules, which a dense CPU load must not.
    from unsloth_zoo.saving_utils import _FP8_WEIGHT_DTYPES, _fp8_block_size_of, _fp8_dequantize_weight, _nvfp4_dequantize

    layers = [(name, module) for name, module in model.named_modules()
              if getattr(module, "weight_scale", None) is not None]
    embeddings = [module for _, module in layers if _is_packed_embedding(module)]
    layers = [(name, module) for name, module in layers if not _is_packed_embedding(module)]
    for _, module in layers:
        packed = getattr(module, "weight_packed", None)
        if not isinstance(module, torch.nn.Linear) or (module.weight.dtype not in _FP8_WEIGHT_DTYPES if packed is None
                else packed.dtype != torch.uint8 or module.weight_scale.dtype != torch.float8_e4m3fn):
            return False

    dtype, quant = _model_dtype(model), model.config.quantization_config
    quant = quant if isinstance(quant, dict) else quant.to_dict()
    schemes = [group.get("weights") or {} for group in (quant.get("config_groups") or {}).values()]
    if not layers and not any(scheme.get("type") == "float" for scheme in schemes):
        return False  # only INT4 / INT8 experts
    _check_experts_were_decoded(model, quant)

    class _Tensors(dict):
        get_tensor = dict.__getitem__

    for module in embeddings:
        _decode_packed_embedding(module, dtype)
    block_size = _fp8_block_size_of(quant)
    while layers:  # popped, so each layer is freed once decoded
        name, module = layers.pop()
        scale = module.weight_scale.detach()
        if getattr(module, "weight_packed", None) is not None:
            weight = _nvfp4_dequantize(module.weight_packed, scale, getattr(module, "weight_global_scale", None))
        else:
            tensors = _Tensors({"weight": module.weight.detach(),
                                "weight.weight_scale": scale.float() if scale.is_floating_point() else scale})
            weight, _ = _fp8_dequantize_weight(tensors, tensors, "weight", block_size)
        layer = torch.nn.Linear(weight.shape[1], weight.shape[0], bias = module.bias is not None, device = "meta")
        layer.weight = torch.nn.Parameter(weight.detach().to(dtype))
        layer.bias = module.bias
        layer.train(module.training)
        model.set_submodule(name, layer)
    hook = vars(model).pop("ct_decompress_hook", None)
    if hook is not None:
        hook.remove()
    model.hf_quantizer = None
    # Trainer reads hf_quantizer of a model marked as quantized.
    model.is_quantized = False
    for config in (model.config, getattr(model.config, "text_config", None)):
        for name in ("quantization_config", "_pre_quantization_dtype"):
            if config is not None:
                vars(config).pop(name, None)
    return True


def _split_saved_vocab(model):
    config = getattr(model, "config", None)
    if not getattr(config, "tie_word_embeddings", False) or hasattr(config, "text_config"):
        return False
    try:
        inputs, outputs = model.get_input_embeddings(), model.get_output_embeddings()
    except (AttributeError, NotImplementedError):
        return False
    if not any(type(m).__name__ == "ModulesToSaveWrapper" for m in (inputs, outputs)):
        return False
    from peft.utils.other import ModulesToSaveWrapper

    originals, weights = [], []
    for module, kind in ((inputs, torch.nn.Embedding), (outputs, torch.nn.Linear)):
        original = module
        if type(module) is ModulesToSaveWrapper:
            active = module.active_adapters
            if module.disable_adapters or len(active) != 1 or active[0] not in module.modules_to_save:
                return False
            original, module = module.original_module, module.modules_to_save[active[0]]
        plain = _is_word_table(module, original) if kind is torch.nn.Embedding else type(module) is kind
        if not plain or type(original) is not type(module) or module.weight.shape != original.weight.shape:
            return False
        originals.append(original.weight)
        weights.append(module.weight)
    return originals[0] is originals[1] and weights[0].data_ptr() != weights[1].data_ptr()


def _dense_4bit_copy(model, dtype):
    """A copy of a 4-bit model without adapter that holds the values its codes decode to, for models the streamed save
    does not cover (vision-language ones)."""
    import copy
    from bitsandbytes.nn import Linear4bit
    model = copy.deepcopy(model)
    for name, module in list(model.named_modules()):
        if type(module) is Linear4bit and not getattr(module.weight.quant_state, "packing_format_for_cpu", False):
            dense = torch.nn.Linear(module.in_features, module.out_features, bias = False, device = "meta")
            dense.weight = torch.nn.Parameter(_merged_bnb_weight(module.weight, None).to(dtype), requires_grad = False)
            dense.bias = module.bias
            model.set_submodule(name, dense)
    # gpt-oss's per-expert Linears: only the streamed save stacks them back into tensors that load again.
    if (any(type(p).__name__ in ("Params4bit", "Int8Params") for p in model.parameters())
            or any(getattr(type(m), "_unsloth_per_expert", False) for m in model.modules())):
        raise NotImplementedError(
            "Unsloth (CPU): this model still holds bitsandbytes 4-bit or 8-bit weights that cannot be written as 16-bit "
            "here. Nothing was written. Load it with load_in_4bit = False for a merged or GGUF export.")
    for part in model.modules():
        for name in ("hf_quantizer", "is_loaded_in_4bit", "is_quantized", "quantization_method"):
            vars(part).pop(name, None)
        if hasattr(part, "config"):
            vars(part.config).pop("quantization_config", None)
            vars(part.config).pop("_pre_quantization_dtype", None)
    return model


def _merged_copy(model, save_method, grid = None):
    if save_method == "lora":
        return model, True
    if not hasattr(model, "merge_and_unload") and _bnb_4bit_config(
            getattr(getattr(model, "config", None), "quantization_config", None)) is not None:
        if save_method == "merged_float32":
            return _dense_4bit_copy(model, torch.float32).to(torch.float32), False
        target = _merged_16bit_dtype(model)
        return _cast_16bit(_dense_4bit_copy(model, target), target), False
    has_tables = any(_scaled_fp8_table(m) is not None for m in model.modules())
    if not hasattr(model, "merge_and_unload"):
        # Full finetuning: nothing to merge, but merged_16bit still means 16-bit weights on disk.
        widen = save_method == "merged_float32" and any(
            t.is_floating_point() and t.dtype != torch.float32
            for t in itertools.chain(model.parameters(), model.buffers())
        )
        if (save_method == "merged_16bit" and getattr(model, "dtype", None) == torch.float32) or has_tables or widen:
            import copy
            model = copy.deepcopy(model)
            # Before .to(): it would cast the fp8 codes without their scale.
            _dequantize_fp8_tables(model)
            if save_method == "merged_16bit" and model.dtype == torch.float32:
                model = _cast_16bit(model, _merged_16bit_dtype(model))
            elif save_method == "merged_float32":
                model = model.to(torch.float32)
        return model, False
    if getattr(getattr(model, "config", None), "quantization_config", None) is not None or any(
        type(m).__name__ == "Linear4bit" for m in model.modules()
    ):
        method = _quant_method_of(model.config)
        if method not in (None, "bitsandbytes"):
            raise NotImplementedError(
                f"Unsloth (CPU): a LoRA cannot be merged into the packed weights of a {method} checkpoint. Nothing was "
                "written. Save the adapter with model.save_pretrained(...): it loads again on top of the same model. For a "
                "merged or GGUF export, train from the 16-bit model."
            )
        raise NotImplementedError(
            "Unsloth (CPU): merging LoRA into a 4-bit model is not supported on CPU yet. "
            "Load with load_in_4bit = False to save merged 16-bit weights, or save_method = 'lora'. "
            "For plain LoRA, or one active standard DoRA adapter, on bitsandbytes 4-bit layers, "
            "UNSLOTH_QLORA_MERGE_BASE=dequant merges into the dequantized 4-bit weights instead."
        )
    import copy
    merged = copy.deepcopy(model)
    _dequantize_fp8_tables(merged)
    if save_method == "merged_float32":
        merged = merged.to(torch.float32)  # merge in fp32 so a 16-bit base does not round the delta
    for module in merged.modules():
        # bf16-stored frozen weights: merge in fp32 so the merged / GGUF weights are unrounded.
        if isinstance(module, Bf16StoredLinear) and module.weight.dtype == torch.bfloat16:
            module.weight.data = module.weight.data.float()
    target = _merged_16bit_dtype(model)
    split_vocab = _split_saved_vocab(merged)
    narrow = save_method == "merged_16bit" and _model_dtype(merged.get_base_model()) == torch.float32
    if save_method == "merged_16bit" or grid is not None:
        _merge_rounded(merged, grid or (target if narrow else None),
                       _kept_fp32(merged) if save_method == "merged_16bit" else None)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message = "All adapters are already merged")
        merged = merged.merge_and_unload()
    # Older PEFT leaves the base config unchanged. A reload would discard one trained table.
    if (split_vocab and merged.get_input_embeddings().weight.data_ptr()
            != merged.get_output_embeddings().weight.data_ptr()):
        merged.config.tie_word_embeddings = False
    if save_method == "merged_float32":
        merged = merged.to(torch.float32)
    elif narrow or merged.dtype == torch.float32:
        merged = _cast_16bit(merged, target)
    return merged, False


def _merge_rounded(merged, dtype, kept = None):
    """Merge each LoRA of this copy in float32 and round it as the streamed save does, to `dtype` or its own 16 bits."""
    from peft.tuners.lora import LoraLayer
    from unsloth_zoo.saving_utils import _sample_rows, _store_merged, _with_base_rows
    for name, module in merged.get_base_model().named_modules():
        if not isinstance(module, LoraLayer) or set(module.active_adapters) <= set(module.merged_adapters):
            continue
        base, field = module.get_base_layer(), getattr(module, "parameter_name", "weight")
        param = getattr(base, field, None)
        if (not isinstance(param, torch.Tensor) or param.ndim < 2 or getattr(base, "weight_packed", None) is not None
                or param.dtype not in (torch.float32, torch.bfloat16, torch.float16)):
            continue
        key = f"{name.replace('.base_layer', '')}.{field}"
        rounded = dtype or param.dtype
        if rounded == torch.float32 or (kept is not None and param.dtype == torch.float32 and kept(key)):
            continue
        param.data = param.data.float()
        for part, factor in module.named_parameters():
            if not part.startswith("base_layer") and factor.is_floating_point():
                factor.data = factor.data.float()
        before = _sample_rows(param.data)
        module.merge()
        param.data = _store_merged(_with_base_rows(param.data, before), rounded, key)


class _EmbeddingLoraSource:
    """Write the PEFT embedding delta in vocabulary blocks, without touching the live base."""
    def __init__(self, layer, rounded, key):
        self.layer, self.rounded, self.key = layer, rounded, key

    def write_blocks(self, f, shape, dtype):
        from unsloth_zoo.saving_utils import _sample_rows, _store_merged, _with_base_rows
        layer = self.layer
        name = layer.active_adapters[0]
        weight = layer.base_layer.weight.detach()
        a, b = layer.lora_embedding_A[name].detach(), layer.lora_embedding_B[name].detach().float()
        step = max(1, _WRITE_CAST_ELEMENTS // shape[1])
        for start in range(0, shape[0], step):
            delta = a[:, start:start + step].T.float() @ b.T
            before = _sample_rows(weight[start:start + step])
            block = _with_base_rows(delta.mul_(layer.scaling[name]).add_(weight[start:start + step]), before)
            block = _store_merged(block, self.rounded, f"{self.key}.{start}")
            f.write(memoryview(block.to(dtype).contiguous().view(torch.uint8).numpy()))
        return True


class _TokenTableSource:
    def __init__(self, weight, indices, rows):
        self.weight, self.indices, self.rows = weight, indices, rows

    def write_blocks(self, f, shape, dtype):
        if tuple(self.weight.shape) != shape:
            raise RuntimeError("Unsloth (CPU): vocabulary shape changed during merge.")
        step = max(1, _WRITE_CAST_ELEMENTS // shape[1])
        indices = torch.tensor(self.indices, dtype = torch.long, device = "cpu")
        for start in range(0, shape[0], step):
            block = self.weight.detach()[start:start + step]
            use = (indices >= start) & (indices < start + step)
            if use.any():
                # Cast rows to the base dtype first (PEFT's rounding). Out-of-place: block views the live base.
                block = block.index_copy(0, indices[use] - start, self.rows.detach()[use].to(block))
            f.write(memoryview(block.to(dtype).contiguous().view(torch.uint8).numpy()))
        return True


def _is_word_table(table, original):
    """nn.Embedding, or the scaled one of Gemma and others: it saves the raw weight, the config gives the scale back."""
    kind = type(table)
    if kind is torch.nn.Embedding:
        return True
    return (kind is type(original) and issubclass(kind, torch.nn.Embedding) and not table._modules
            and kind.__module__.startswith("transformers.models.") and kind.__name__.endswith("ScaledWordEmbedding")
            and table.weight.shape == original.weight.shape
            and torch.equal(*(torch.as_tensor(getattr(m, "embed_scale", 1.0)) for m in (table, original))))


def _cpu_saved_classifier_fields(table, original):
    if type(table) is not type(original) or not type(table).__module__.startswith("transformers.models."):
        return ()
    fields = ("dense.weight", "dense.bias", "out_proj.weight", "out_proj.bias")
    for head in (table, original):
        if (set(head.state_dict()) != set(fields) or type(getattr(head, "dense", None)) is not torch.nn.Linear
                or type(getattr(head, "out_proj", None)) is not torch.nn.Linear):
            return ()
    if any(table.get_parameter(key).shape != original.get_parameter(key).shape for key in fields):
        return ()
    return fields


def _stream_merge_source(model, table_keys = None, token_tables = None, expert_adapters = None):
    """The transformers model whose live weights a streamed merge reads, or None when the merge needs the full copy.
    Needs plain LoRA, or single-adapter DoRA on bitsandbytes 4-bit, on CPU bitsandbytes 4-bit or dense weights,
    and no remote code (save_pretrained also copies its modeling files)."""
    try:
        from peft import PeftModel
        from peft.tuners.lora import LoraLayer
        from peft.tuners.lora.layer import Linear as LoraLinear
        from peft.tuners.tuners_utils import BaseTunerLayer
    except Exception:
        return None
    if os.environ.get("UNSLOTH_CPU_STREAM_MERGE", "1") == "0":
        return None
    if isinstance(model, PeftModel):
        configs = getattr(model, "peft_config", None) or {}
        if any(str(getattr(config, "peft_type", "")).rsplit(".", 1)[-1] != "LORA" for config in configs.values()):
            return None
    hf = model.get_base_model() if isinstance(model, PeftModel) else model
    if not hasattr(hf, "save_pretrained") or getattr(hf, "_auto_class", None) is not None:
        return None
    quant = getattr(getattr(hf, "config", None), "quantization_config", None)
    packed = set()
    if quant is not None:
        # Also without an adapter: merge_and_unload() leaves the merged weights in 4 bits.
        if (_bnb_4bit_config(quant) is None or not getattr(hf, "is_loaded_in_4bit", False) or hasattr(hf.config, "text_config")):
            return None
        from bitsandbytes.nn import Linear4bit, Params4bit
        from peft.tuners.lora.bnb import Linear4bit as Lora4bit
        for layer in hf.modules():
            if type(layer) is Linear4bit:
                w = layer.weight
                state = getattr(w, "quant_state", None)
                if w.dtype != torch.uint8:
                    # FSDP-QLoRA stores the packed bytes in whole floating-point elements.
                    per_element = 2 * w.element_size()
                    count = (layer.in_features * layer.out_features + per_element - 1) // per_element
                    if (w.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                            or not isinstance(w, Params4bit) or not getattr(w, "bnb_quantized", False)
                            or getattr(w, "quant_storage", None) != w.dtype
                            or not w.is_contiguous() or w.numel() != count):
                        return None
                if (w.device.type != "cpu" or state is None
                        or state.quant_type not in ("nf4", "fp4") or getattr(state, "packing_format_for_cpu", False)
                        or tuple(state.shape) != (layer.out_features, layer.in_features)):
                    return None
                packed.add(id(w))
        banks = set()
        if expert_adapters is not None:
            # Stacked 4-bit expert banks (Unsloth quantizes them in place); the export dequantizes one expert at a time.
            banks = {id(p) for n, p in hf.named_parameters()
                     if n.replace(".base_layer", "").endswith((".experts.gate_up_proj", ".experts.down_proj"))
                     and _expert_bank_shape(p, True)}
        if not packed or any(id(p) not in packed and id(p) not in banks
                             for p in hf.parameters() if isinstance(p, Params4bit)):
            return None
    if getattr(hf, "_checkpoint_conversion_mapping", None):
        return None  # transformers 4.x VLMs: save_pretrained renames keys back to the checkpoint layout
    if table_keys is None:
        table_keys = {}
    if token_tables is None:
        token_tables = {}
    sparse, token_layers = {}, set()
    projection_storage = set()
    for path, module in hf.named_modules():
        name = type(module).__name__
        if packed and name == "ParamWrapper" and expert_adapters is not None:
            from peft.tuners.lora.layer import ParamWrapper
            if (type(module) is not ParamWrapper or module.disable_adapters or module.merged_adapters
                    or len(module.active_adapters) != 1 or getattr(module, "lora_variant", None)
                    or path.split(".base_layer", 1)[0].rsplit(".", 1)[-1] != "experts"
                    or module.parameter_name not in ("gate_up_proj", "down_proj")
                    or getattr(module, "_did_swap_in_out_features", True) is not True):
                return None  # the standard (experts, out, in) bank only; PEFT 0.18 has no swap record
            # The raw bank: Unsloth's get_param() may hand back a shape proxy for a 4-bit stack.
            param = getattr(module.get_base_layer(), module.parameter_name, None)
            shape = _expert_bank_shape(param)
            adapter = module.active_adapters[0]
            if (shape is None or shape[0] != getattr(module, "num_experts", None) or shape[0] < 2
                    or id(param) in expert_adapters or adapter not in module.lora_A or adapter not in module.lora_B
                    or type(module.lora_A[adapter]) is not torch.nn.Linear
                    or type(module.lora_B[adapter]) is not torch.nn.Linear
                    or module.lora_A[adapter].bias is not None or module.lora_B[adapter].bias is not None
                    or getattr(module, "fan_in_fan_out", False) or module.use_dora.get(adapter, False)):
                return None
            a, b = module.lora_A[adapter].weight, module.lora_B[adapter].weight
            rows, cols = shape[1:]
            if not hasattr(module, "_did_swap_in_out_features"):
                rows, cols = cols, rows  # PEFT 0.18: delta[e] = (B_e @ A_e).T
            if (a.device.type != "cpu" or b.device.type != "cpu" or not a.is_floating_point()
                    or not b.is_floating_point() or a.shape != (module.num_experts * module.r[adapter], cols)
                    or b.shape != (rows, a.shape[0])):
                return None
            expert_adapters[id(param)] = module
            continue
        if packed and name == "TrainableTokensWrapper":
            from peft.utils.other import TrainableTokensWrapper
            from peft.tuners.trainable_tokens import TrainableTokensLayer
            if type(module) is not TrainableTokensWrapper or module.disable_adapters:
                return None
            layer = module.token_adapter
            if type(layer) is not TrainableTokensLayer or layer.disable_adapters or layer.merged:
                return None
            active = layer.active_adapters
            if len(active) != 1 or active[0] not in layer.trainable_tokens_delta:
                return None
            table = layer.base_layer
            if not ((module is hf.get_input_embeddings() and _is_word_table(table, table))
                    or (module is hf.get_output_embeddings() and type(table) is torch.nn.Linear and table.bias is None)):
                return None
            weight, rows = table.weight, layer.trainable_tokens_delta[active[0]]
            indices = list(layer.token_indices[active[0]])
            if (type(weight) is not torch.nn.Parameter or not weight.is_floating_point()
                    or weight.device.type != "cpu" or rows.device.type != "cpu" or not rows.is_floating_point()
                    or rows.shape != (len(indices), weight.shape[1]) or len(set(indices)) != len(indices)
                    or any(i < 0 or i >= weight.shape[0] for i in indices)):
                return None
            for key in module.state_dict():
                table_keys[f"{path}.{key}"] = None
            table_keys[f"{path}.token_adapter.base_layer.weight"] = f"{path}.weight"
            sparse[module] = token_tables[f"{path}.weight"] = _TokenTableSource(weight, indices, rows)
            token_layers.add(layer)
            continue
        if module in token_layers:
            continue
        if packed and name == "ModulesToSaveWrapper":
            # PEFT unloads the active modules_to_save copy, not the original or any inactive adapter.
            from peft.utils.other import ModulesToSaveWrapper
            if type(module) is not ModulesToSaveWrapper or module.disable_adapters:
                return None
            active = module.active_adapters
            if len(active) != 1 or active[0] not in module.modules_to_save:
                return None
            table = module.modules_to_save[active[0]]
            # PEFT's SEQ_CLS adapter also saves the trained reward head under its active adapter.
            score_head = _is_sequence_classifier(hf) and path in ("score", "classifier")
            norm = (type(table) is type(module.original_module)
                    and type(table).__module__.startswith("transformers.models.")
                    and type(table).__name__.endswith("RMSNorm") and not table._modules
                    and isinstance(getattr(table, "weight", None), torch.nn.Parameter)
                    and table.weight.ndim == 1 and table.weight.shape == module.original_module.weight.shape)
            head = (score_head or module is hf.get_output_embeddings()) and type(table) is torch.nn.Linear
            original = module.original_module
            projection = (not head and type(table) is type(original) is torch.nn.Linear
                          and not table._modules and not original._modules
                          and table.weight.shape == original.weight.shape
                          and (table.bias is None) == (original.bias is None)
                          and _lora_targets(_bnb_4bit_config(quant).llm_int8_skip_modules, path))
            layer_norm = (type(table) is torch.nn.LayerNorm and type(module.original_module) is torch.nn.LayerNorm
                          and table.elementwise_affine and not table._modules
                          and len(table.normalized_shape) == 1
                          and table.normalized_shape == module.original_module.normalized_shape
                          and isinstance(table.weight, torch.nn.Parameter) and table.weight.shape == table.normalized_shape
                          and (table.bias is None) == (module.original_module.bias is None))
            nested = _cpu_saved_classifier_fields(table, original) if score_head and not head else ()
            if not (norm or layer_norm or head or projection or nested
                    or (module is hf.get_input_embeddings() and _is_word_table(table, original))):
                return None
            if projection or nested:
                projection_storage.update(p.untyped_storage().data_ptr() for m in (original, table) for p in m.parameters())
            has_bias = (head or projection or layer_norm) and table.bias is not None
            fields = nested or (("weight", "bias") if has_bias else ("weight",))
            if set(table.state_dict()) != set(fields):
                return None
            for field in fields:
                tensor = table.get_parameter(field) if nested else getattr(table, field)
                if type(tensor) is not torch.nn.Parameter or tensor.device.type != "cpu" or not tensor.is_floating_point():
                    return None
            if has_bias and table.bias.shape != (table.weight.shape[0],):
                return None
            for key in module.state_dict():
                table_keys[f"{path}.{key}"] = None
            for field in fields:
                table_keys[f"{path}.modules_to_save.{active[0]}.{field}"] = f"{path}.{field}"
            continue
        if name == "Linear4bit" and (not packed or type(module) not in (Linear4bit, Lora4bit)):
            return None
        if name in ("ModulesToSaveWrapper", "TrainableTokensWrapper", "Linear8bitLt") or \
            "AuxiliaryTrainingWrapper" in (cls.__name__ for cls in type(module).__mro__):
            return None
        if isinstance(module, BaseTunerLayer) and not isinstance(module, LoraLayer):
            return None  # IA3, trainable token adapters, other tuners: only merge_and_unload knows their merge
        if any(getattr(p, "packed_format", None) == "gguf" for p in module._parameters.values()) or \
                getattr(module, "weight_packed", None) is not None:
            return None  # packed GGUF: state_dict holds raw blocks; merge dequantizes
        if isinstance(module, LoraLayer):
            if packed and name == "Embedding":
                from peft.tuners.lora.layer import Embedding as LoraEmbedding
                if (type(module) is not LoraEmbedding or module is not hf.get_input_embeddings()
                        or type(module.base_layer) is not torch.nn.Embedding or module.base_layer.max_norm is not None
                        or getattr(hf.config, "tie_word_embeddings", False) or module.disable_adapters
                        or module.merged or getattr(module, "lora_variant", None) or len(module.active_adapters) != 1):
                    return None
                adapter = module.active_adapters[0]
                if (adapter not in module.lora_embedding_A or adapter not in module.lora_embedding_B
                        or module.use_dora.get(adapter, False)):
                    return None
                weight = module.base_layer.weight
                a, b = module.lora_embedding_A[adapter], module.lora_embedding_B[adapter]
                if (a.ndim != 2 or b.shape != (weight.shape[1], a.shape[0]) or a.shape[1] != weight.shape[0]
                        or any(p.device.type != "cpu" or p.dtype not in (torch.float32, torch.bfloat16, torch.float16)
                               for p in (weight, a, b))):
                    return None
                continue
            if type(module) is not LoraLinear and not (packed and type(module) is Lora4bit):
                return None
            if packed and module.disable_adapters:
                return None
            if getattr(module, "merged_adapters", None):
                return None
            active = module.active_adapters
            if any(getattr(module, "lora_bias", {}).get(name, False) for name in active):
                if not (packed and len(active) == 1 and type(module) is Lora4bit
                        and type(module.get_base_layer()) is Linear4bit and not getattr(module, "lora_variant", None)
                        and not module.use_dora.get(active[0], False) and active[0] in module.lora_A
                        and active[0] in module.lora_B and type(module.lora_B[active[0]]) is torch.nn.Linear):
                    return None
                bias, delta = module.get_base_layer().bias, module.lora_B[active[0]].bias
                if (bias is None or delta is None or bias.ndim != 1 or bias.shape != delta.shape
                        or any(p.device.type != "cpu" or not p.is_floating_point() for p in (bias, delta))):
                    return None
            dora = any(getattr(module, "use_dora", {}).get(name, False) for name in active)
            if dora or (packed and getattr(module, "lora_variant", None)):
                # Adapter sums cannot be normalized one adapter at a time; other variants change the forward pass.
                if not (packed and dora and len(active) == 1 and type(module) is Lora4bit
                        and type(module.get_base_layer()) is Linear4bit
                        and not getattr(module, "fan_in_fan_out", False)
                        and active[0] in module.lora_A and active[0] in module.lora_magnitude_vector):
                    return None
                try:
                    from peft.tuners.lora.variants import DoraLinearVariant
                except Exception:
                    return None
                if type(getattr(module, "lora_variant", {}).get(active[0])) is not DoraLinearVariant:
                    return None
    if projection_storage:
        # Reload could re-tie a projection whose active PEFT copy trained independently.
        seen = set()
        for _, param in hf.named_parameters(remove_duplicate = False):
            ptr = param.untyped_storage().data_ptr()
            if ptr in projection_storage:
                if ptr in seen:
                    return None
                seen.add(ptr)
    # A sequence classifier has no vocabulary output table to check for weight tying.
    if table_keys and not (_is_sequence_classifier(hf) and hf.get_output_embeddings() is None):
        inputs, outputs = hf.get_input_embeddings(), hf.get_output_embeddings()
        tied = sparse.get(inputs, inputs).weight is sparse.get(outputs, outputs).weight
        if tied and sparse:
            # Both names must denote the same effective table before deduplicating by base storage.
            left, right = sparse.get(inputs), sparse.get(outputs)
            if left is None or right is None or left.rows is not right.rows or left.indices != right.indices:
                return None
        if tied != bool(getattr(hf.config, "tie_word_embeddings", False)) and not _split_saved_vocab(hf):
            return None  # reloading would silently change the trained tables
    return hf


def _expert_bank_shape(param, quantized_only = False):
    """(experts, rows, cols) of a CPU expert bank: a floating 3D Parameter, or a bitsandbytes 4-bit stack
    quantized in place with its logical 3D shape kept. None for anything else."""
    if param is None or getattr(param, "device", None) is None or param.device.type != "cpu":
        return None
    if type(param).__name__ == "Params4bit":
        state = getattr(param, "quant_state", None)
        shape = getattr(param, "_original_shape", None)
        if (state is None or shape is None or len(shape) != 3 or tuple(state.shape) != tuple(shape)
                or state.quant_type not in ("nf4", "fp4") or getattr(state, "packing_format_for_cpu", False)
                or not getattr(param, "bnb_quantized", False)):
            return None
        return tuple(shape)
    if (quantized_only or type(param) is not torch.nn.Parameter or param.ndim != 3
            or param.dtype not in (torch.float32, torch.float16, torch.bfloat16)):
        return None
    return tuple(param.shape)


class _ExpertSource:
    """One dense expert of an (experts, out, in) bank at a time. PEFT packs A by expert and B by rank then expert."""
    def __init__(self, weight, wrapper):
        self.weight = weight
        self.wrapper = wrapper
        self.shape = _expert_bank_shape(weight)

    def expert(self, index):
        if type(self.weight).__name__ == "Params4bit":
            return decode_expert(self.weight, index)
        return self.weight[index]

    @torch.no_grad()
    def part(self, expert, part, parts):
        weight = self.expert(expert).chunk(parts, dim = 0)[part]
        layer = self.wrapper
        if layer is None:
            return weight.detach()
        adapter = layer.active_adapters[0]
        rank = layer.r[adapter]
        a = layer.lora_A[adapter].weight.narrow(0, expert * rank, rank)
        b = layer.lora_B[adapter].weight[:, expert::layer.num_experts]
        if hasattr(layer, "_did_swap_in_out_features"):
            delta = b.chunk(parts, dim = 0)[part].float() @ a.float()
        else:
            delta = a.t().chunk(parts, dim = 0)[part].float() @ b.t().float()
        return weight.float() + delta * layer.scaling[adapter]

    def write_blocks(self, f, shape, dtype):
        if _expert_bank_shape(self.weight) != shape:
            raise RuntimeError("Unsloth (CPU): expert shape changed during merge.")
        for i in range(shape[0]):
            value = self.part(i, 0, 1).to(dtype).contiguous()
            f.write(memoryview(value.view(torch.uint8).numpy()))
        return True


def _split_expert_entries(hf, entries, meta, reverted, revert):
    # Only the standard HF unstack and gate/up split. Let HF route small integer
    # labels through its own key conversion, including prefix and w1/w2/w3 renames.
    from transformers.core_model_loading import Concatenate, MergeModulelist, WeightConverter, WeightRenaming
    conversions = getattr(hf, "_weight_conversions", None)
    if not conversions:
        return False  # Cannot validate an implicit or custom conversion.
    for conversion in conversions:
        if type(conversion) is WeightRenaming:
            continue
        if type(conversion) is not WeightConverter:
            return False
        ops = [(type(op), getattr(op, "dim", None)) for op in conversion.operations]
        if ops not in ([(MergeModulelist, 0)], [(MergeModulelist, 0), (Concatenate, 1)]):
            return False
    names = {id(t): name for name, t in reverted.items()}
    result = []
    for key, make, dtype, size, shape in entries:
        if id(meta[key]) in names:
            result.append((names[id(meta[key])], make, dtype, size, shape))
            continue
        if not isinstance(make, _ExpertSource):
            return False
        count, rows, cols = shape
        parts = 2 if key.endswith(".gate_up_proj") else 1
        if rows % parts:
            return False
        labels = torch.arange(count * parts, device = "cpu").reshape(count, parts, 1)
        mapped = revert(hf, {key: labels})
        if len(mapped) != labels.numel() or any(v.numel() != 1 for v in mapped.values()):
            return False
        indices = [v.item() for v in mapped.values()]
        if sorted(indices) != list(range(labels.numel())):
            return False
        expected = (rows // parts, cols)
        for name, idx in zip(mapped, indices):
            if name not in reverted or tuple(reverted[name].shape) != expected or reverted[name].dtype != dtype:
                return False
            get = functools.partial(make.part, idx // parts, idx % parts, parts)
            result.append((name, get, dtype, expected[0] * expected[1], expected))
    if len(result) != len(reverted) or {entry[0] for entry in result} != set(reverted):
        return False
    entries[:] = result
    return True


def _prepare_stream_save_layout(hf, entries, allow_rename):
    """Dry-run HF conversion. For 4-bit exports accept pure renames and verified expert splits."""
    try:
        from transformers.core_model_loading import revert_weight_conversion
    except Exception:
        return True  # transformers 4.x: no save-time conversion beyond _checkpoint_conversion_mapping (checked above)
    meta = {out: torch.empty(shape, dtype = dtype, device = "meta") for out, _, dtype, _, shape in entries}
    try:
        reverted = revert_weight_conversion(hf, dict(meta))
    except Exception:
        return False
    if set(reverted) == set(meta):
        return all(tuple(reverted[k].shape) == tuple(meta[k].shape) for k in meta)
    if allow_rename and len(reverted) > len(entries) == len(meta) and any(isinstance(e[1], _ExpertSource) for e in entries):
        try:
            return _split_expert_entries(hf, entries, meta, reverted, revert_weight_conversion)
        except (ImportError, ValueError, TypeError, RuntimeError, AttributeError, KeyError):
            return False
    if not allow_rename or len(reverted) != len(entries) or len(meta) != len(entries):
        return False
    # Match by object identity, not shape: a same-shaped view such as .T is a conversion, not a rename.
    names = {id(tensor): key for key, tensor in reverted.items()}
    if any(id(meta[key]) not in names or meta[key].shape != shape or meta[key].dtype != dtype
           for key, _, dtype, _, shape in entries):
        return False
    entries[:] = [(names[id(meta[key])], make, dtype, size, shape)
                  for key, make, dtype, size, shape in entries]
    return True


def _merged_bnb_weight(weight, adapter):
    """PEFT's in-place 4-bit merge would round the delta back to 4 bits."""
    from bitsandbytes.functional import dequantize_4bit
    packed = weight.data
    if packed.dtype != torch.uint8:
        # Reinterpret the storage. Casting it numerically would change the nibbles.
        rows, cols = weight.quant_state.shape
        packed = packed.view(torch.uint8).reshape(-1, 1)[: (rows * cols + 1) // 2]  # drop storage padding
    dense = dequantize_4bit(packed, quant_state = weight.quant_state).float()
    if adapter is not None:
        for name in adapter.active_adapters:
            if name in adapter.lora_A:
                a = adapter.lora_A[name].weight.float()
                b = adapter.lora_B[name].weight.float()
                dense.add_((b @ a) * adapter.scaling[name])
                if adapter.use_dora.get(name, False):
                    # Apply DoRA before export rounding; PEFT's 4-bit merge would requantize here.
                    magnitude = adapter.lora_magnitude_vector[name].weight.float()
                    scale = magnitude / torch.linalg.vector_norm(dense, dim = 1)
                    if not torch.isfinite(scale).all():
                        raise ValueError("Unsloth (CPU): cannot export a non-finite DoRA scale.")
                    dense.mul_(scale[:, None])
    return dense


def _merged_weight(module, to_float, float_adapters = False):
    """PEFT's own merge on a scratch copy of the base weight: bit-identical to merge_and_unload, live model unchanged.
    float_adapters: 16-bit adapter factors join on fp32 scratch too (PEFT returns the delta in the adapter dtype)."""
    base = module.get_base_layer()
    live = base.weight.data
    scratch = live.float() if to_float and live.dtype != torch.float32 else live.clone()
    adapters = [(p, p.data) for n, p in module.named_parameters() if float_adapters and not n.startswith("base_layer")
                and p.dtype in (torch.bfloat16, torch.float16)]
    base.weight.data = scratch
    for p, data in adapters:
        p.data = data.float()
    try:
        module.merge()
    finally:
        base.weight.data = live
        for p, data in adapters:
            p.data = data
        module.merged_adapters.clear()
    return scratch


def _merged_weight_16bit(module, dtype, key):
    """The merge as the GPU save rounds it: in float32, then once to `dtype`, to nearest unless that drops more than 2%
    of the LoRA (UNSLOTH_MERGE_ROUNDING). `key`: the tensor's name, which makes the random rounding reproducible."""
    from unsloth_zoo.saving_utils import _sample_rows, _store_merged, _with_base_rows
    before = _sample_rows(module.get_base_layer().weight.data)
    return _store_merged(_with_base_rows(_merged_weight(module, True, True), before), dtype, key)


def _shard_bytes(size):
    """save_pretrained's max_shard_size: an int (bytes) or "5GB" / "500MB" / "2GiB" (decimal units, *iB binary)."""
    if isinstance(size, int):
        return size
    match = re.fullmatch(r"\s*([0-9.]+)\s*([KMGT]?)(I?)B?\s*", str(size).upper())
    if not match:
        raise ValueError(f"Unsloth (CPU): max_shard_size = {size!r} is not a size like '5GB'.")
    value, unit, binary = match.groups()
    base = 1024 if binary else 1000
    return int(float(value) * base ** "_KMGT".index(unit or "_"))


_SAFETENSORS_DTYPES = {
    torch.float64: "F64", torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16", torch.int64: "I64",
    torch.int32: "I32", torch.int16: "I16", torch.int8: "I8", torch.uint8: "U8", torch.bool: "BOOL",
}


def _safetensors_dtype_rank():
    """Reads save_file's dtype-then-name order live, so streamed output is byte-identical."""
    import json
    import struct
    try:
        from safetensors.torch import save
        blob = save({str(i): torch.zeros(1, dtype = dtype) for i, dtype in enumerate(_SAFETENSORS_DTYPES)})
        order = list(json.loads(blob[8:8 + struct.unpack("<Q", blob[:8])[0]]))
        dtypes = list(_SAFETENSORS_DTYPES)
        return {dtypes[int(k)]: rank for rank, k in enumerate(k for k in order if k != "__metadata__")}
    except Exception:
        return {dtype: rank for rank, dtype in enumerate((torch.int64, torch.float64, torch.float32, torch.int32,
            torch.bfloat16, torch.float16, torch.int16, torch.int8, torch.uint8, torch.bool))}


_WRITE_CAST_ELEMENTS = 1 << 24  # fewer parallel casts on busy many-core hosts


_TABLE_DECODE_THREADS = 16


class _ScaledTableSource:
    def __init__(self, weight, scale):
        self.weight, self.scale = weight, scale

    def __call__(self):
        return _dequantized_fp8_table(self.weight, self.scale)

    def write_blocks(self, f, shape, dtype):
        weight, scale = self.weight.detach(), self.scale.detach()
        if (not weight.is_contiguous() or tuple(weight.shape) != shape or weight.numel() <= _WRITE_CAST_ELEMENTS
                or scale.dtype not in (torch.float32, torch.bfloat16, torch.float16)):
            return False
        flat, scale = weight.view(-1), scale.reshape(())
        # Reused buffers (fresh blocks per run page-fault) and capped threads (a full pool woken between writes was slower).
        decoded = torch.empty(_WRITE_CAST_ELEMENTS, dtype = scale.dtype)
        cast = decoded if dtype == scale.dtype else torch.empty(_WRITE_CAST_ELEMENTS, dtype = dtype)
        threads = torch.get_num_threads()
        torch.set_num_threads(min(threads, _TABLE_DECODE_THREADS))
        try:
            for start in range(0, flat.numel(), _WRITE_CAST_ELEMENTS):
                codes = flat[start:start + _WRITE_CAST_ELEMENTS]
                block = decoded[:codes.numel()].copy_(codes).mul_(scale)
                if cast is not decoded:
                    block = cast[:codes.numel()].copy_(block)
                f.write(memoryview(block.view(torch.uint8).numpy()))
        finally:
            torch.set_num_threads(threads)
        del decoded, cast
        return True


def _write_safetensors(path, entries, rank = None):
    """Streams safetensors one tensor at a time, header from shapes/dtypes, unlike save_file's
    whole-file buffer; same layout (dtype, then name); returns payload bytes."""
    import json
    import struct
    rank = rank or _safetensors_dtype_rank()
    entries = sorted(entries, key = lambda entry: (rank.get(entry[2], len(rank)), entry[0]))
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for out, _, dtype, numel, shape in entries:
        if dtype not in _SAFETENSORS_DTYPES:
            raise TypeError(f"Unsloth (CPU): no safetensors dtype for {dtype}")
        nbytes = numel * torch.empty((), dtype = dtype).element_size()
        header[out] = {"dtype": _SAFETENSORS_DTYPES[dtype], "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    encoded = json.dumps(header, separators = (",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(encoded)))
        f.write(encoded)
        for out, make, dtype, numel, shape in entries:
            if isinstance(make, (_ScaledTableSource, _TokenTableSource, _EmbeddingLoraSource, _ExpertSource, FusedExpertsSource)) and make.write_blocks(f, shape, dtype):
                continue
            value = make()
            if tuple(value.shape) != shape:
                raise RuntimeError(f"Unsloth (CPU): merged {out} has shape {tuple(value.shape)}, expected {shape}")
            if value.dtype != dtype and value.is_contiguous():
                # Cast in bounded runs so the largest converted tensor never sets peak memory.
                flat = value.view(-1)
                for start in range(0, flat.numel(), _WRITE_CAST_ELEMENTS):
                    f.write(memoryview(flat[start:start + _WRITE_CAST_ELEMENTS].to(dtype).view(torch.uint8).numpy()))
                del flat
            else:
                value = value.to(dtype).contiguous()
                if value.numel():
                    f.write(memoryview(value.view(-1).view(torch.uint8).numpy()))
            del value
    return offset


def _default_shard_size(hf):
    """save_pretrained's own default (5GB on transformers 4.x, 50GB on 5.x)."""
    import inspect
    try:
        default = inspect.signature(type(hf).save_pretrained).parameters["max_shard_size"].default
        return default if isinstance(default, (int, str)) else "5GB"
    except Exception:
        return "5GB"


def _split_shards(entries, limit):
    """Shard grouping and names from huggingface_hub's splitter (what save_pretrained uses), on meta tensors."""
    try:
        from huggingface_hub import split_torch_state_dict_into_shards
        meta = {entry[0]: torch.empty(entry[4], dtype = entry[2], device = "meta") for entry in entries}
        split = split_torch_state_dict_into_shards(meta, filename_pattern = "model{suffix}.safetensors",
                                                   max_shard_size = limit)
        by_name = {entry[0]: entry for entry in entries}
        return [(name, [by_name[k] for k in keys]) for name, keys in split.filename_to_tensors.items()], split.metadata
    except Exception:
        pass
    shards, current, size = [], [], 0
    for entry in entries:
        nbytes = entry[3] * torch.empty((), dtype = entry[2]).element_size()
        if current and size + nbytes > limit:
            shards.append(current)
            current, size = [], 0
        current.append(entry)
        size += nbytes
    if current:
        shards.append(current)
    names = ["model.safetensors"] if len(shards) == 1 else \
        [f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors" for i in range(len(shards))]
    total = sum(e[3] * torch.empty((), dtype = e[2]).element_size() for e in entries)
    return list(zip(names, shards)), {"total_size": total}


_STALE_SHARD = re.compile(r"model-\d{5}-of-\d{5}\.safetensors")


def _remove_stale_weights(save_directory, names):
    """Re-exporting into the same folder: drop an earlier export's weights that are not part of this one, as
    save_pretrained does, so a different shard count leaves no obsolete shards (or a single file / index that
    transformers would load instead). Only model.safetensors, model-NNNNN-of-NNNNN.safetensors, the index and
    hf_quant_config.json; other files (adapters, tokenizer, other names) are never touched. Rank 0 only."""
    if os.environ.get("RANK", "0").strip() not in ("", "0"):
        return
    keep = set(names)
    # An earlier quantized export's: it would make the merged weights load as FP8 / NVFP4.
    with contextlib.suppress(FileNotFoundError):
        os.remove(os.path.join(save_directory, "hf_quant_config.json"))
    if len(names) > 1:
        keep.add("model.safetensors.index.json")
    for filename in os.listdir(save_directory):
        if filename in keep:
            continue
        if filename in ("model.safetensors", "model.safetensors.index.json") or _STALE_SHARD.fullmatch(filename):
            path = os.path.join(save_directory, filename)
            if os.path.isfile(path):
                os.remove(path)


def _weight_file_stats(save_directory):
    if not os.path.isdir(save_directory):
        return {}
    stats = {}
    for filename in os.listdir(save_directory):
        if filename in ("model.safetensors", "model.safetensors.index.json") or _STALE_SHARD.fullmatch(filename):
            try:
                stat = os.stat(os.path.join(save_directory, filename))
            except OSError:
                continue
            stats[filename] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return stats


def _holds_only(tensor, grid):
    """Every value survives a cast to `grid`, like those of a 16-bit checkpoint that was loaded in float32."""
    return tensor.dtype == grid or tensor.dtype == torch.float32 and all(
        torch.equal(part.to(grid).float(), part) for part in tensor.detach().flatten().split(1 << 24))


def _stream_merged_save(model, save_directory, save_method, max_shard_size = None, grid = None):
    """Writes the merged checkpoint shard by shard from the live model (peak RSS about the model plus one shard,
    instead of a full deepcopy). Same tensors, names, dtypes and config as merge_and_unload().save_pretrained().
    `grid`: 16-bit dtype a later step casts the weights to; merged ones are rounded to its values already here, so that
    the cast keeps the LoRA, and tensors that hold only such values are written in it (half the size). Returns False when
    the model needs the copying path."""
    # Merge the live 4-bit base only on request: it differs from the 16-bit originals, which the CPU path never reloads.
    if (hasattr(model, "merge_and_unload")
            and getattr(getattr(model, "config", None), "quantization_config", None) is not None):
        if (save_method not in ("merged_16bit", "merged_float32")
                or os.environ.get("UNSLOTH_QLORA_MERGE_BASE", "auto").strip().lower()
                not in ("dequant", "dequantized", "4bit")):
            return False
    table_keys, token_tables, expert_adapters = {}, {}, {}
    hf = _stream_merge_source(model, table_keys, token_tables, expert_adapters)
    if hf is None:
        return False
    import copy
    import json
    from peft.tuners.lora import LoraLayer

    expert_layers = set(expert_adapters.values())
    lora = {name: module for name, module in hf.named_modules()
            if isinstance(module, LoraLayer) and module not in expert_layers}
    bf16_stored = {name.replace(".base_layer", "") for name, module in hf.named_modules() if isinstance(module, Bf16StoredLinear)}
    model_dtype = _model_dtype(hf)
    target = _merged_16bit_dtype(hf) if save_method == "merged_16bit" and model_dtype == torch.float32 else None
    if save_method == "merged_float32":
        target = torch.float32
    kept_fp32 = _kept_fp32(hf) if save_method == "merged_16bit" else (lambda name: None)
    # bf16-stored frozen weights are upcast to fp32 first, as the copying path does (unrounded merge / GGUF staging).
    shared = {}
    for name, module in hf.named_parameters(remove_duplicate = False):
        shared.setdefault(module.untyped_storage().data_ptr(), []).append(name)
    bias_updates = {}
    for name, module in lora.items():
        weight = module.get_base_layer().weight
        for adapter in module.active_adapters:
            if getattr(module, "lora_bias", {}).get(adapter, False):
                bias = module.get_base_layer().bias
                if len(shared[bias.untyped_storage().data_ptr()]) > 1:
                    return False
                bias_updates[name + ".bias"] = (module.lora_B[adapter].bias, module.scaling[adapter])
        if len(shared.get(weight.untyped_storage().data_ptr(), ())) > 1:
            return False  # a LoRA on a tied weight: merge_and_unload edits the shared tensor, keep its semantics

    packed = {}
    if getattr(hf.config, "quantization_config", None) is not None:
        from bitsandbytes.nn import Linear4bit
        packed = {name: m.weight for name, m in hf.named_modules() if type(m) is Linear4bit}
        if any(len(shared[w.untyped_storage().data_ptr()]) > 1 for w in packed.values()):
            return False
    tables = {name: table for name, module in hf.named_modules()
              if (table := _scaled_fp8_table(module)) is not None}
    entries, seen = [], set()
    for key, tensor in hf.state_dict(keep_vars = True).items():
        key = table_keys.get(key, key)
        if key is None or ".lora_" in key:
            continue
        owner_key = key.rsplit(".", 1)[0]
        if packed and key.endswith((".gate_up_proj", ".down_proj")):
            out = ".".join(piece for piece in key.split(".") if piece != "base_layer")
            shape = _expert_bank_shape(tensor)
            if out.endswith((".experts.gate_up_proj", ".experts.down_proj")) and (shape is not None or tensor.ndim == 3):
                owner = hf.get_submodule(owner_key)
                if (shape is None or getattr(owner, "is_transposed", False)
                        or len(shared.get(tensor.untyped_storage().data_ptr(), ())) != 1):
                    return False
                make = _ExpertSource(tensor, expert_adapters.pop(id(tensor), None))
                dtype = tensor.dtype if tensor.is_floating_point() else model_dtype
                entries.append((out, make, target or dtype, shape[0] * shape[1] * shape[2], shape))
                continue
        if packed and ".weight." in key and key.split(".weight.", 1)[0] in packed:
            continue
        if key.endswith(".weight") and owner_key in packed:
            weight = packed[owner_key]
            shape = tuple(weight.quant_state.shape)
            out = key.replace(".base_layer.", ".")
            make = functools.partial(_merged_bnb_weight, weight, lora.get(out.rsplit(".", 1)[0]))
            entries.append((out, make, target or model_dtype, shape[0] * shape[1], shape))
            continue
        if owner_key in tables:
            if key.endswith(".weight_scale"):
                continue
            if key.endswith(".weight"):
                weight, scale = tables[owner_key]
                table_dtype = target or scale.dtype
                entries.append((key, _ScaledTableSource(weight, scale), table_dtype,
                                weight.numel(), tuple(weight.shape)))
                continue
        out = key.replace(".base_layer.", ".")
        storage = (tensor.untyped_storage().data_ptr(), tensor.storage_offset(), tuple(tensor.shape))
        if storage in seen:
            continue  # tied (lm_head = embed_tokens): save_pretrained keeps the first name only
        seen.add(storage)
        owner = out.rsplit(".", 1)[0]
        stored = owner in bf16_stored and out.endswith(".weight") and tensor.dtype == torch.bfloat16
        on_grid = False
        if out in bias_updates:
            # PEFT scales the whole B(A(x)) output, bias included.
            delta, scale = bias_updates[out]
            make = lambda b = tensor, d = delta, s = scale: b.detach().float() + d.detach().float() * s
            dtype = tensor.dtype
        elif out in token_tables:
            make, dtype = token_tables[out], tensor.dtype
        elif packed and owner in lora and key.endswith(".base_layer.weight") and type(lora[owner]).__name__ == "Embedding":
            make, dtype = _EmbeddingLoraSource(lora[owner], grid or target or tensor.dtype, out), tensor.dtype
        elif owner in lora and key.endswith(".base_layer.weight"):
            to_float = stored or (target == torch.float32 and tensor.dtype in (torch.bfloat16, torch.float16))
            dtype = torch.float32 if to_float else tensor.dtype
            rounded = dtype if dtype == torch.float32 and kept_fp32(out) else grid or target or dtype
            if tensor.ndim == 2 and rounded in (torch.bfloat16, torch.float16):
                make = functools.partial(_merged_weight_16bit, lora[owner], rounded, out)
                dtype, on_grid = rounded, rounded == grid
            else:
                make = functools.partial(_merged_weight, lora[owner], to_float, target == torch.float32)
        elif stored and tensor.dtype != grid:
            make, dtype = (lambda t = tensor: t.detach().float()), torch.float32
        else:
            make, dtype = (lambda t = tensor: t.detach()), tensor.dtype
            on_grid = grid is not None and _holds_only(tensor, grid)
            dtype = grid if on_grid else dtype
        if target is not None and not on_grid and dtype.is_floating_point and \
                not (dtype == torch.float32 and kept_fp32(out)):
            dtype = target
        entries.append((out, make, dtype, tensor.numel(), tuple(tensor.shape)))
    entries = fuse_per_expert_entries(entries)
    if expert_adapters or not _prepare_stream_save_layout(hf, entries, allow_rename = bool(packed)):
        return False

    limit = _shard_bytes(max_shard_size or _default_shard_size(hf))
    shards, split_metadata = _split_shards(entries, limit)
    names = [name for name, _ in shards]
    os.makedirs(save_directory, exist_ok = True)
    # Each file is written under a temporary name and moved into place only after every shard is complete: the live
    # weights may be memory-mapped from the files being replaced (a model loaded from save_directory), and an
    # interrupted export must not leave a half-written model.safetensors that loaders would pick.
    rank, staged = _safetensors_dtype_rank(), []
    # A different shard count writes new names: those take the mode of an earlier export's weights in this folder.
    earlier = [os.path.join(save_directory, f) for f in sorted(os.listdir(save_directory))
               if f == "model.safetensors" or _STALE_SHARD.fullmatch(f)]
    try:
        with torch.no_grad():
            for name, shard in shards:
                temporary = os.path.join(save_directory, f".{name}.unsloth-tmp")
                staged.append((temporary, os.path.join(save_directory, name)))
                # A new shard name (shard count changed) is kept private while written like the earlier export's.
                precreate_private_temp(temporary, next((p for p in (staged[-1][1], *earlier) if os.path.isfile(p)), staged[-1][1]))
                _write_safetensors(temporary, shard, rank)
        if len(shards) > 1:
            # Filter before deduplicating: a hidden original_module may alias the exported head.
            total_parameters = sum({id(p): p.numel() for n, p in hf.named_parameters(remove_duplicate = False)
                                    if ".lora_" not in n and table_keys.get(n, n) is not None}.values())
            total_parameters += sum(torch.Size(w.quant_state.shape).numel() - w.numel() for w in packed.values())
            index = {"metadata": {"total_parameters": total_parameters, **split_metadata},
                     "weight_map": {entry[0]: name for name, shard in shards for entry in shard}}
            temporary = os.path.join(save_directory, ".model.safetensors.index.json.unsloth-tmp")
            staged.append((temporary, os.path.join(save_directory, "model.safetensors.index.json")))
            precreate_private_temp(temporary, staged[-1][1])
            with open(temporary, "w", encoding = "utf-8") as f:
                f.write(json.dumps(index, indent = 2, sort_keys = True) + "\n")
        for temporary, final in staged:
            keep_mode(temporary, final, like = earlier)
            os.replace(temporary, final)
    finally:
        for temporary, _ in staged:
            if os.path.exists(temporary):
                os.remove(temporary)
    _remove_stale_weights(save_directory, names)
    config = copy.deepcopy(hf.config)
    if packed:
        if table_keys and _split_saved_vocab(hf):
            config.tie_word_embeddings = False
        del config.quantization_config
        vars(config).pop("_pre_quantization_dtype", None)
    # save_pretrained records the first floating parameter's dtype under the field this transformers reads.
    setattr(config, _DTYPE_KWARG, str(target or model_dtype).split(".")[1])
    config.architectures = [type(hf).__name__]
    config.save_pretrained(save_directory)
    generation = getattr(hf, "generation_config", None)
    if generation is not None and getattr(hf, "can_generate", lambda: False)():
        generation.save_pretrained(save_directory)
    return True


def _release_rollout_packs(model):
    """GRPO keeps every weight packed between rollouts, also after train(): up to the size of the 16-bit model."""
    release_fp16_decode(model)
    release_onednn_decode(model)
    if isinstance(model, torch.nn.Module):
        release_kept_packs(model)


def _save_merged(model, save_directory, save_method, grid = None, **kwargs):
    """Streamed merge when the model allows it, else the full merged copy. `grid`: see _stream_merged_save."""
    if save_method not in ("lora", "merged_16bit", "merged_float32"):
        # An unknown name would fall through every dtype branch and silently save the model's native dtype.
        raise ValueError(f"Unsloth (CPU): unknown internal save_method {save_method!r}.")
    release_mapped_tables(save_directory)
    if save_method != "lora":
        _release_rollout_packs(model)  # they would sit beside the export; the next rollout packs again
    # merge_and_overwrite_lora writes nothing without an adapter.
    if save_method != "lora" and hasattr(model, "merge_and_unload") and _quant_method_of(getattr(model, "config", None)) in ("gptq", "awq"):
        from unsloth_zoo.saving_utils import merge_and_overwrite_lora
        merge_and_overwrite_lora(
            lambda name, *args, **kwargs: name, model, save_directory = save_directory, token = kwargs.get("token"),
            output_dtype = grid or (torch.float32 if save_method == "merged_float32" else _merged_16bit_dtype(model)),
        )
        return
    if kwargs.get("safe_serialization", True) and _stream_merged_save(
        model, save_directory, save_method, kwargs.get("max_shard_size"), grid = grid,
    ):
        return
    merged, _ = _merged_copy(model, save_method, grid)
    before = _weight_file_stats(save_directory)
    merged.save_pretrained(save_directory, **{k: v for k, v in kwargs.items() if k in ("safe_serialization", "max_shard_size")})
    del merged
    # save_pretrained only prunes numbered shards: drop the stale model.safetensors / index a changed layout leaves.
    written = [name for name, stat in _weight_file_stats(save_directory).items() if before.get(name) != stat]
    if written and kwargs.get("safe_serialization", True):
        _remove_stale_weights(save_directory, written)


def _check_save_method(save_method):
    if save_method not in ("lora", "merged_16bit"):
        raise NotImplementedError(f"Unsloth (CPU): save_method = {save_method!r} is not supported on CPU.")


def _requests_float32(dtype):
    if isinstance(dtype, str):
        return dtype.strip().lower().removeprefix("torch.") in ("float32", "fp32", "f32")
    return dtype is torch.float32


def _merged_save_method(save_method, kwargs):
    """As on GPU: merged_16bit with dtype = torch.float32 (or "float32") writes float32 weights, the merged LoRA
    delta unrounded; any other dtype keeps the 16-bit export."""
    dtype = kwargs.pop("dtype", None)
    return "merged_float32" if save_method == "merged_16bit" and _requests_float32(dtype) else save_method


_LORA_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")


def _move_aside_lora_adapter(save_directory):
    """Move a LoRA adapter aside, never delete it (may be the only copy): with adapter_config.json present,
    transformers loads the base model plus adapter and ignores the merged weights."""
    if os.environ.get("RANK", "0").strip() not in ("", "0"):
        return None
    directory = os.fspath(save_directory)
    if not os.path.isfile(os.path.join(directory, "adapter_config.json")):
        return None
    target, suffix = os.path.join(directory, "lora_adapter_before_merge"), 1
    while os.path.lexists(target):
        suffix += 1
        target = os.path.join(directory, f"lora_adapter_before_merge_{suffix}")
    os.makedirs(target)
    moved = []
    for name in _LORA_ADAPTER_FILES:
        source = os.path.join(directory, name)
        if os.path.isfile(source):
            os.replace(source, os.path.join(target, name))
            moved.append(name)
    _print(f"{directory} held a LoRA adapter ({', '.join(moved)}), so a reload would load the base model plus that "
           f"adapter instead of the merged weights. Moved it to {target}.")
    return target


@contextlib.contextmanager
def _left_padding_side(tokenizer, model):
    """A saved tokenizer pads left for batched generate(), as the GPU save writes it; training keeps its side."""
    source = getattr(tokenizer, "tokenizer", tokenizer)
    # BERT classifiers pool the first token and BART positions are absolute: left pads would change their outputs.
    can_generate = getattr(model, "can_generate", None)
    # Repo-code models may define generate() without GenerationMixin; PeftModel always has one, so look at the wrapped model.
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    if (callable(can_generate) and not can_generate() and not hasattr(type(inner), "generate")) or \
            getattr(getattr(model, "config", None), "is_encoder_decoder", False) or \
            getattr(source, "_unsloth_keep_padding_side", False) or not hasattr(source, "padding_side"):
        yield
        return
    padding_side, source.padding_side = source.padding_side, "left"
    try:
        yield
    finally:
        source.padding_side = padding_side


def save_pretrained_merged(self, save_directory, tokenizer = None, save_method = "merged_16bit", **kwargs):
    """UNSLOTH_QLORA_MERGE_BASE=dequant merges into the dequantized 4-bit weights; may differ from the 16-bit original."""
    _check_save_method(save_method)
    if not kwargs.pop("is_main_process", True):
        return
    if kwargs.pop("push_to_hub", False):
        # As on GPU, save_directory is then the Hub repo id; push_to_hub_merged reads dtype itself.
        return push_to_hub_merged(self, save_directory, tokenizer, save_method, **kwargs)
    save_method = _merged_save_method(save_method, kwargs)
    for key in ("maximum_memory_usage", "temporary_location", "max_shard_size_gb"):
        kwargs.pop(key, None)
    if save_method == "lora":
        self.save_pretrained(save_directory, **{k: v for k, v in kwargs.items() if k in ("safe_serialization", "max_shard_size")})
    else:
        _save_merged(self, save_directory, save_method, **kwargs)
        # Runs after the merged write, so a failed save keeps the adapter in place.
        _move_aside_lora_adapter(save_directory)
        _copy_processor_files(self, save_directory)
    if tokenizer is not None:
        with _left_padding_side(tokenizer, self):
            tokenizer.save_pretrained(save_directory)
        preserve_sentencepiece_tokenizer_assets(tokenizer, save_directory, token = kwargs.get("token"),
                                                base_source = getattr(self, "_unsloth_tokenizer_base_source", None))
    return save_directory


def _refuse_public_repo_for_private_push(repo_id, token, private):
    # transformers' push_to_hub calls create_repo(private=True, exist_ok=True), which keeps an existing public repo
    # public: refuse before the first upload, as saving_utils.create_huggingface_repo does on the GPU path.
    if not private: return
    from huggingface_hub import HfApi
    try:
        api = HfApi(token = token)
        url = api.create_repo(repo_id = repo_id, private = True, exist_ok = True)
        is_private = getattr(api.repo_info(repo_id = getattr(url, "repo_id", None) or repo_id, repo_type = "model"), "private", None)
    except Exception as exc:
        print(f"Unsloth: Could not confirm the visibility of {repo_id} ({exc}); continuing.")
        return
    if is_private is False:
        raise RuntimeError(
            f"Unsloth: private=True was requested but the Hugging Face repo {repo_id!r} already exists and is "
            "public. Refusing to upload so private weights are not published. Make the repo private on the Hub, "
            "push to a new repo id, or pass private=False."
        )


@contextlib.contextmanager
def _pushes_merged(model, save_method, token = None):
    """The model whose push_to_hub uploads the merged weights. They are streamed to disk first, before anything exists
    on the Hub, and its save_pretrained moves them into the upload folder: no merged copy of the model in RAM."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if save_method == "lora" or not isinstance(base, torch.nn.Module) or "save_pretrained" in vars(base):
        if save_method != "lora":
            _release_rollout_packs(model)
        yield _merged_copy(model, save_method)[0]
        return
    with tempfile.TemporaryDirectory() as merged:
        _save_merged(model, merged, save_method, token = token)

        def save_pretrained(directory, **kwargs):
            os.makedirs(directory, exist_ok = True)
            # transformers 4.x uploads from ./<repo name> when that folder exists: the live model may be mapped from it.
            release_mapped_tables(directory)
            names = os.listdir(merged)
            earlier = [os.path.join(directory, name) for name in _weight_file_stats(directory)]
            for name in names:
                source, final = os.path.join(merged, name), os.path.join(directory, name)
                temporary = final + ".unsloth-tmp"
                keep_mode(source, final, like = earlier)
                precreate_private_temp(temporary, next((p for p in (final, *earlier) if os.path.isfile(p)), final))
                shutil.move(source, temporary)
                os.replace(temporary, final)
            _remove_stale_weights(directory, [name for name in names if name.endswith(".safetensors")])
        vars(base)["save_pretrained"] = save_pretrained
        try:
            yield base
        finally:
            vars(base).pop("save_pretrained", None)


def push_to_hub_merged(self, repo_id, tokenizer = None, save_method = "merged_16bit", token = None, private = None, **kwargs):
    _check_save_method(save_method)
    save_method = _merged_save_method(save_method, kwargs)
    if not kwargs.pop("is_main_process", True):
        return
    _refuse_public_repo_for_private_push(repo_id, token, private)
    # Branch / PR / message options shared by model and tokenizer push_to_hub on transformers 4.57 and 5.x.
    hub = {k: kwargs[k] for k in ("revision", "create_pr", "commit_message", "commit_description", "tags") if k in kwargs}
    with _pushes_merged(self, save_method, token) as model:
        info = model.push_to_hub(repo_id, token = token, private = private, **hub)
    pr_revision = getattr(info, "pr_revision", None)
    processor_files = _kept_processor_files(self)
    if processor_files:
        from huggingface_hub import HfApi
        api = HfApi(token = token)
        target = getattr(getattr(info, "repo_url", None), "repo_id", None) or repo_id
        for path in processor_files:
            api.upload_file(path_or_fileobj = path, path_in_repo = os.path.basename(path), repo_id = target,
                            revision = pr_revision if hub.get("create_pr") and pr_revision else hub.get("revision"))
    if tokenizer is not None:
        if hub.get("create_pr") and pr_revision:
            # Add the tokenizer to the model's PR instead of opening a second, model-less one.
            hub = {**hub, "create_pr": False, "revision": pr_revision}
        with _left_padding_side(tokenizer, self):
            tokenizer.push_to_hub(repo_id, token = token, private = private, **hub)
    return repo_id


# Shared with the MLX GGUF export (one guard for both converter paths).
from unsloth_zoo.llama_cpp import loaded_remote_code as _loaded_remote_code  # noqa: E402
from unsloth_zoo.llama_cpp import converter_remote_code_guard as _converter_remote_code  # noqa: E402
from unsloth_zoo.llama_cpp import preserve_sentencepiece_tokenizer_assets  # noqa: E402


def save_pretrained_gguf(self, save_directory, tokenizer = None, quantization_method = "q8_0", imatrix_file = None, **kwargs):
    """Merge to 16-bit, then llama.cpp's converter (+ llama-quantize for k-quants). Returns the GGUF paths."""
    if kwargs.get("push_to_hub"):
        raise NotImplementedError(
            "Unsloth (CPU): save_pretrained_gguf(push_to_hub = True) is not supported on CPU and would only write local files. "
            "Export locally, then upload the GGUF files with huggingface_hub."
        )

    if str(kwargs.get("save_method") or "").lower() == "lora":
        raise NotImplementedError(
            "Unsloth (CPU): save_pretrained_gguf(save_method = 'lora') is not supported on CPU and would write the merged model. "
            "Save the adapter with save_pretrained_merged(save_method = 'lora'), then convert it with llama.cpp's convert_lora_to_gguf.py."
        )
    methods = [quantization_method] if isinstance(quantization_method, str) else list(quantization_method)
    # Unsloth's GGUF aliases, as on the GPU save path.
    aliases = {"not_quantized": "bf16", "fast_quantized": "q8_0", "quantized": "q4_k_m", "none": "q8_0"}
    methods = list(dict.fromkeys(aliases.get(str(m).lower(), str(m).lower()) for m in methods))
    from unsloth_zoo.llama_cpp import quant_requires_imatrix, resolve_imatrix_file, imatrix_repo_candidates
    needs_imatrix = [m for m in methods if quant_requires_imatrix(m)]
    # Everything below fails before the merge and conversion, not after them.
    if needs_imatrix and not imatrix_file:
        raise NotImplementedError(
            f"Unsloth (CPU): {needs_imatrix} need an importance matrix. Pass imatrix_file=True to fetch the upstream "
            "Unsloth imatrix, imatrix_file='/path/to/imatrix' to use your own, or use q4_k_m / q5_k_m / q8_0 / bf16."
        )
    if not kwargs.pop("is_main_process", True):
        return
    if imatrix_file and all(m in ("bf16", "f16", "f32", "q8_0") for m in methods):
        _print(f"imatrix_file is ignored: {', '.join(methods)} is written without a llama-quantize pass.")
        imatrix_file = None
    names = [getattr(c, "base_model_name_or_path", None) for c in (getattr(self, "peft_config", None) or {}).values()]
    names.append(getattr(getattr(self, "config", None), "_name_or_path", None))
    imatrix_dir = tempfile.mkdtemp(prefix = "unsloth_imatrix_") if imatrix_file else None
    try:
        imatrix = resolve_imatrix_file(imatrix_file, imatrix_dir, imatrix_repo_candidates(names), kwargs.get("token"))
        return _save_gguf(self, save_directory, tokenizer, methods, imatrix, token = kwargs.get("token"))
    finally:
        if imatrix_dir is not None:
            shutil.rmtree(imatrix_dir, ignore_errors = True)


def _patched_converter(converter):
    """llama.cpp's converter with Unsloth's patches, as the GPU and MLX exports run it."""
    from unsloth_zoo import llama_cpp
    if not os.path.isfile(converter):
        return converter
    folder = os.path.dirname(os.path.abspath(converter))
    # As the MLX export: a converter tag or an incomplete install is left to the staged resolver.
    pinned = os.environ.get("UNSLOTH_LLAMA_CPP_CONVERTER_TAG", "").strip() or llama_cpp._converter_dir_is_incomplete(folder)
    pin = contextlib.nullcontext() if pinned else llama_cpp.internal_scripts_dir_pin(folder)
    with llama_cpp.use_local_gguf(os.path.join(folder, "gguf-py")), pin:
        return llama_cpp._download_convert_hf_to_gguf()[0]


def _save_gguf(self, save_directory, tokenizer, methods, imatrix, token = None):
    refuse = getattr(self, "unsloth_refuse_merged_gguf", None)
    if callable(refuse):
        refuse()
    from unsloth_zoo.llama_cpp import install_llama_cpp, convert_to_gguf, quantize_gguf
    os.makedirs(save_directory, exist_ok = True)
    merged_directory = os.path.join(save_directory, "merged_16bit")
    # Merged weights stay fp32 so converter casts once; fp16 (no native bf16) clips bf16 range.
    unrounded = [m for m in methods if m in ("f32", "f16")]
    direct = {"bf16", "f16", "q8_0", "f32"}
    # llama-quantize refuses to requantize from q8_0, so k-quants are made from a bf16 GGUF.
    first = "bf16" if len(methods) > 1 or any(m not in direct for m in methods) else methods[0]
    grid = torch.bfloat16 if first == "bf16" and not unrounded else None
    _save_merged(self, merged_directory, "merged_float32", grid = grid, token = token)
    if tokenizer is not None:
        with _left_padding_side(tokenizer, self):
            tokenizer.save_pretrained(merged_directory)
        preserve_sentencepiece_tokenizer_assets(tokenizer, merged_directory, token = token,
                                                base_source = getattr(self, "_unsloth_tokenizer_base_source", None))
    quantizer, converter = install_llama_cpp(print_output = False)
    converter = _patched_converter(converter)
    base_name = os.path.basename(os.path.normpath(save_directory)) or "model"
    approved = getattr(self, "_unsloth_trust_remote_code", False) is True or _loaded_remote_code(self, tokenizer)
    with _converter_remote_code(approved):
        outputs, _ = convert_to_gguf(
            os.path.join(save_directory, base_name), merged_directory, model_dtype = "bf16",
            quantization_type = first, converter_location = converter,
        )
    first_file = outputs[0]
    results = list(outputs)
    for method in methods:
        if method in direct and method == first:
            continue
        if method in unrounded:
            # Straight from the unrounded staging checkpoint; llama-quantize would re-cast the bf16 GGUF.
            with _converter_remote_code(approved):
                direct_outputs, _ = convert_to_gguf(
                    os.path.join(save_directory, base_name), merged_directory, model_dtype = "bf16",
                    quantization_type = method, converter_location = converter,
                )
            results.extend(direct_outputs)
            continue
        target = first_file.replace(f".{first.upper()}.gguf", f".{method.upper()}.gguf")
        if target == first_file:
            target = os.path.join(save_directory, f"{base_name}.{method.upper()}.gguf")
        quantize_gguf(first_file, target, method, quantizer_location = quantizer, print_output = False,
                      **({} if imatrix is None else {"imatrix": imatrix}))
        results.append(target)
    if first not in methods:
        # The bf16 GGUF only fed llama-quantize; drop it (all shards) like the GPU export does.
        for path in outputs:
            if os.path.exists(path):
                os.remove(path)
            if path in results:
                results.remove(path)
    return results
