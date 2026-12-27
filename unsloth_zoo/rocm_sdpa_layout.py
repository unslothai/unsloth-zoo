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

"""ROCm: compiled attention with one key / value head trains.

Such a head is repeated as a view of itself. PyTorch's compiler then expects another memory layout of its gradient than the
attention kernel returns, and the first backward pass stops with "expected size 8==8, stride 512==262144 at dim=1".
"""

__all__ = ["fix_flash_backward_layout"]

import os

_CACHE_TAG = "unsloth_flash_backward_layout"


def _flash_backward(
    grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p, is_causal,
    philox_seed, philox_offset, scale = None,
):
    # Its code runs as torch's function, with the names of torch/_meta_registrations.py.
    return tuple(
        torch.empty_like(t.transpose(1, 2), memory_format = torch.contiguous_format).transpose(1, 2)  # noqa: F821
        if any(size != 1 and stride == 0 for size, stride in zip(t.shape, t.stride())) else torch.empty_like(t)  # noqa: F821
        for t in (query, key, value)
    )


def _key_gradient_strides(torch, fn):
    query, key = torch.empty(2, 8, 3, 4, device = "meta"), torch.empty(2, 1, 3, 4, device = "meta").expand(2, 8, 3, 4)
    return fn(query, query, key, key, query, None, None, None, 3, 3, 0.0, True, None, None)[1].stride()


def _tag_inductor_cache():
    # Graphs that torch cached on disk with the wrong layout must not be loaded again.
    import torch.compiler.config as config
    current = getattr(config, "cache_key_tag", None)
    if not isinstance(current, str):
        return
    tags = [t for t in current.split(",") if t]
    if _CACHE_TAG not in tags:
        from unsloth_zoo.torch_config import set_torch_config
        set_torch_config(config, "cache_key_tag", ",".join(tags + [_CACHE_TAG]))
    # Inductor compile workers read the tag from the environment at startup.
    os.environ["TORCH_COMPILE_CACHE_KEY_TAG"] = config.cache_key_tag


def fix_flash_backward_layout(torch):
    """True if torch's rule was wrong and is now replaced. Needs no card."""
    try:
        from torch import _meta_registrations
        fn = _meta_registrations.meta__scaled_dot_product_flash_backward
        if fn.__code__ is _flash_backward.__code__:
            return True
        names = _flash_backward.__code__.co_varnames[:_flash_backward.__code__.co_argcount]
        if fn.__closure__ or fn.__code__.co_varnames[:fn.__code__.co_argcount] != names or _key_gradient_strides(torch, fn) == (96, 4, 32, 1):
            return False
        fn.__code__ = _flash_backward.__code__  # the same function is in all of torch's registries
        _tag_inductor_cache()
        return _key_gradient_strides(torch, fn) == (96, 4, 32, 1)
    except Exception:
        return False
