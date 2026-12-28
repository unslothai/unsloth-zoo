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

__all__ = ["fix_flash_backward_layout"]

from inspect import signature

from .torch_config import tag_inductor_cache

_CACHE_TAG = "unsloth_flash_backward_layout"


def _flash_backward(
    grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p, is_causal,
    philox_seed, philox_offset, scale = None,
):
    # Allocate in the kernel's (batch, tokens, heads, dim) order; torch's rule gets that wrong for a repeated KV head.
    return tuple(torch.empty_like(t.transpose(1, 2)).transpose(1, 2) for t in (query, key, value))  # noqa: F821


def _key_gradient_strides(torch, fn):
    query, key = torch.empty(2, 8, 3, 4, device = "meta"), torch.empty(2, 1, 3, 4, device = "meta").expand(2, 8, 3, 4)
    return fn(query, query, key, key, query, None, None, None, 3, 3, 0.0, True, None, None)[1].stride()


def fix_flash_backward_layout(torch):
    try:
        from torch import _meta_registrations
        fn = _meta_registrations.meta__scaled_dot_product_flash_backward
        if fn.__code__ is _flash_backward.__code__:
            return True
        if fn.__closure__ or list(signature(fn).parameters) != list(signature(_flash_backward).parameters):
            return False
        if _key_gradient_strides(torch, fn) == (96, 4, 32, 1):
            return False
        tag_inductor_cache(_CACHE_TAG)  # first: if it raises, torch keeps its rule
        original = fn.__code__
        fn.__code__ = _flash_backward.__code__  # the same function is in all of torch's registries
        try:
            fixed = _key_gradient_strides(torch, fn) == (96, 4, 32, 1)
        except Exception:
            fixed = False
        if not fixed:
            fn.__code__ = original
        return fixed
    except Exception:
        return False
