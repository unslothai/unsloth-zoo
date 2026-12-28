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

"""unsloth's bnb_shim looks for this file by name: without it, its stand-in stays off on a computer without a card."""

import json
import os
import sys
import warnings

import torch

__all__ = ["stand_in_replaces_package", "use_16bit_without_package"]


def stand_in_replaces_package():
    """Linux and Mac without a card: unsloth's bnb_shim serves because bitsandbytes is missing. On Windows it always
    serves, and beside a card it already did."""
    asked = os.environ.get("UNSLOTH_BNB_SHIM", "auto").strip().lower() in ("1", "true", "yes", "on", "force", "always")
    return sys.platform != "win32" and not asked and \
        bool(getattr(sys.modules.get("bitsandbytes"), "__unsloth_shim__", False)) and not torch.cuda.is_available()


def _weights_are_cached(model_name, revision, token, subfolder = None, **hub_kwargs):
    from transformers.utils import cached_file

    def find(name):
        return cached_file(model_name, name, subfolder = subfolder or "", token = token, revision = revision,
                           _raise_exceptions_for_missing_entries = False, **hub_kwargs)

    try:
        index = find("model.safetensors.index.json")
        if not index:
            return bool(find("model.safetensors"))
        with open(index, encoding = "utf-8") as f:  # an interrupted download leaves the index without its files
            return all(find(name) for name in set(json.load(f)["weight_map"].values()))
    except Exception:
        return False


def _only_4bit_is_cached(model_name, revision, base, base_revision, token, **kwargs):
    from huggingface_hub import constants

    if not (kwargs.get("local_files_only") or constants.HF_HUB_OFFLINE):
        return False
    kwargs["local_files_only"] = True
    return not _weights_are_cached(base, base_revision, token, **kwargs) and \
        _weights_are_cached(model_name, revision, token, **kwargs)


# A 4-bit load takes this much above its weights and its largest layer. Measured: Qwen3-1.7B peaked 0.45 GB above them, and
# Qwen3-0.6B was killed with 0.4 GB above them free. Like the 16-bit check, nothing is held back for the training.
_LOAD_EXTRA = 1 << 29


def _nf4_load_bytes(model_name, dtype, packed_checkpoint, token, revision, trust_remote_code,
                    architecture_skip_modules = None, **kwargs):
    """The most a 4-bit load of this model holds in RAM, or None when its config does not say."""
    from . import loader

    config = kwargs.pop("config", None)
    try:
        from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig
        from transformers.pytorch_utils import Conv1D
        if not isinstance(config, PretrainedConfig):
            config = AutoConfig.from_pretrained(model_name, token = token, revision = revision,
                                                trust_remote_code = trust_remote_code, **kwargs)
        with warnings.catch_warnings(), torch.device("meta"):
            warnings.simplefilter("ignore")
            model = AutoModelForCausalLM.from_config(config, trust_remote_code = trust_remote_code)
    except Exception:
        return None
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if packed_checkpoint:
        skips = (loader._quant_config_of(config) or {}).get("llm_int8_skip_modules") or ()
    else:  # as from_pretrained builds them
        from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES
        types = loader._checkpoint_model_types(model_name, config = config) if architecture_skip_modules else ()
        skips = [*SKIP_QUANTIZATION_MODULES, *(types and architecture_skip_modules(types) or ())]
    packed = {id(module.weight): module.weight.numel() for name, module in model.named_modules()
              if type(module) in (torch.nn.Linear, Conv1D) and module is not head
              and not any(f".{skip}." in f".{name}." for skip in skips)}
    largest = max(packed.values(), default = 0)
    # Experts that transformers keeps in one stack: 4-bit only where the checkpoint holds them so (load_4bit_experts).
    stacks = {id(p): p.numel() for name, p in model.named_parameters() if ".experts." in name and p.dim() == 3}
    if stacks and packed_checkpoint and any(
            ".experts." in key and "bitsandbytes__" in key
            for key in loader._checkpoint_keys(model_name, token = token, revision = revision, **kwargs)):
        packed.update(stacks)
    width = 4 if dtype == torch.bfloat16 and not loader.cpu_bf16_supported() else 2 if dtype is None else \
        torch.empty((), dtype = dtype).element_size()
    # Half a byte per weight, and one float32 scale for 64 of them.
    weights = sum(packed[id(p)] * 9 // 16 if id(p) in packed else p.numel() * width for p in model.parameters())
    return weights + 2 * largest + _LOAD_EXTRA


def _check_4bit_fits(model_name, dtype, packed_checkpoint, size, available, *args, **kwargs):
    """Before, loading stopped here with an error. A load that the system kills would be worse."""
    need = _nf4_load_bytes(model_name, dtype, packed_checkpoint, *args, **kwargs)
    if need is None or available is None or need <= available:
        return
    in_16bit = "" if size is None else f" and {size / 1024 ** 3:.1f} GB in 16-bit"
    raise RuntimeError(
        f"Unsloth: {model_name} needs about {need / 1024 ** 3:.1f} GB of free RAM to load in 4-bit{in_16bit}, but only "
        f"{available / 1024 ** 3:.1f} GB are free. Close other programs or pick a smaller model. "
        "UNSLOTH_CPU_LOAD_IN_4BIT=1 loads it in 4-bit anyway.")


def use_16bit_without_package(model_name, dtype, auto_dtype, quant_method, token, revision, trust_remote_code,
                              revision_of, architecture_skip_modules = None, **kwargs):
    """(use 16-bit, its bytes, free bytes). `revision_of(repo)`: what the load asks of the 16-bit repo."""
    from . import loader

    if os.environ.get("UNSLOTH_CPU_LOAD_IN_4BIT", "").strip().lower() in ("1", "true", "yes", "on"):
        return False, None, None
    packed = quant_method is not None or loader._PREQUANTIZED_SUFFIX.search(model_name) is not None

    def keep_4bit(size = None, available = None, name = model_name, dtype = dtype, at = revision, config = dict(kwargs)):
        if auto_dtype:  # the load keeps the dtype that the checkpoint was saved in
            dtype, _ = loader._unquantized_load_dtype(name, dtype, True, "", token = token, revision = at,
                                                      trust_remote_code = trust_remote_code, **config)
        _check_4bit_fits(name, dtype, quant_method == "bitsandbytes", size,
                         loader.available_ram() if available is None else available, token, at, trust_remote_code,
                         architecture_skip_modules = architecture_skip_modules, **config)
        return False, size, available

    if packed:
        base = loader._PREQUANTIZED_SUFFIX.sub("", model_name)
        its_config = quant_method is not None and kwargs.get("config") is not None  # does not fit 16-bit weights
        if base == model_name or os.path.isdir(model_name) or its_config:
            return keep_4bit()
        kwargs.pop("config", None)
        base_revision = revision_of(base)
        if _only_4bit_is_cached(model_name, revision, base, base_revision, token, **kwargs):
            return keep_4bit()
        model_name, revision = base, base_revision
    if dtype == torch.bfloat16 and loader.cpu_bf16_crashes():
        dtype = torch.float32
    frozen_env = os.environ.get("UNSLOTH_CPU_FROZEN_BF16", "").strip().lower()
    dtype, frozen_mixed = loader._unquantized_load_dtype(model_name, dtype, auto_dtype, frozen_env, token = token,
                                                         revision = revision, trust_remote_code = trust_remote_code,
                                                         **kwargs)
    size, available = (None, None) if dtype is None else loader._fallback_weight_bytes(
        model_name, dtype, frozen_mixed, token, revision, trust_remote_code, **kwargs)
    if size is None and dtype is not None:  # an image-text model: its config still counts
        kwargs.pop("config", None)
        size, available = loader._16bit_weight_bytes(model_name, dtype, token, revision, trust_remote_code, **kwargs)
    if size is None or available is None:
        return keep_4bit() if packed else (True, None, None)
    if size > available and loader._multi_process():
        # Never 4-bit on one rank and 16-bit on another: each reads its own free RAM, and DDP then fails.
        raise RuntimeError(
            f"Unsloth: the 16-bit weights of {model_name} ({size / 1024 ** 3:.1f} GB) do not fit in the free RAM "
            f"({available / 1024 ** 3:.1f} GB). Set UNSLOTH_CPU_LOAD_IN_4BIT=1 to load 4-bit (NF4) weights in every "
            "training process.")
    return keep_4bit(size, available) if size > available else (True, size, available)
