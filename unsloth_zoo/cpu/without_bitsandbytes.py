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

"""load_in_4bit = True on a CPU without the bitsandbytes package. unsloth's bnb_shim looks for this file by name: beside
a zoo without it, the stand-in stays off on a computer without a graphics card."""

import os
import sys

import torch

__all__ = ["stand_in_replaces_package", "use_16bit_without_package"]


def stand_in_replaces_package():
    """Linux and Mac without a card: unsloth's bnb_shim serves because bitsandbytes is missing. On Windows it always
    serves, and beside a card it already did."""
    asked = os.environ.get("UNSLOTH_BNB_SHIM", "auto").strip().lower() in ("1", "true", "yes", "on", "force", "always")
    return sys.platform != "win32" and not asked and \
        bool(getattr(sys.modules.get("bitsandbytes"), "__unsloth_shim__", False)) and not torch.cuda.is_available()


def _only_4bit_is_cached(model_name, revision, base, base_revision, token, **kwargs):
    from huggingface_hub import constants
    from . import loader

    if not (kwargs.pop("local_files_only", False) or constants.HF_HUB_OFFLINE):
        return False
    cached = lambda name, at: loader._checkpoint_keys(name, token = token, revision = at, local_files_only = True, **kwargs)  # noqa: E731
    return not cached(base, base_revision) and bool(cached(model_name, revision))


def use_16bit_without_package(model_name, dtype, auto_dtype, quant_method, token, revision, trust_remote_code,
                              revision_of, **kwargs):
    """(use 16-bit, its bytes, free bytes): without the package 16-bit always loaded where it fits. `revision_of(repo)`:
    what the load asks of the 16-bit repo."""
    from . import loader

    if os.environ.get("UNSLOTH_CPU_LOAD_IN_4BIT", "").strip().lower() in ("1", "true", "yes", "on"):
        return False, None, None
    packed = quant_method is not None or loader._PREQUANTIZED_SUFFIX.search(model_name) is not None
    if packed:
        base = loader._PREQUANTIZED_SUFFIX.sub("", model_name)
        if base == model_name or os.path.isdir(model_name):
            return False, None, None  # no 16-bit weights to load instead
        kwargs.pop("config", None)
        base_revision = revision_of(base)
        if _only_4bit_is_cached(model_name, revision, base, base_revision, token, **kwargs):
            return False, None, None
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
        return not packed, None, None
    if size > available and loader._multi_process():
        # Never 4-bit on one rank and 16-bit on another: each reads its own free RAM, and DDP then fails.
        raise RuntimeError(
            f"Unsloth: the 16-bit weights of {model_name} ({size / 1024 ** 3:.1f} GB) do not fit in the free RAM "
            f"({available / 1024 ** 3:.1f} GB). Set UNSLOTH_CPU_LOAD_IN_4BIT=1 to load 4-bit (NF4) weights in every "
            "training process.")
    return size <= available, size, available
