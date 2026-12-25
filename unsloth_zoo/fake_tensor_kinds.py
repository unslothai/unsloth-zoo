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

"""Less Python time per traced operation, with the same graphs. UNSLOTH_FASTER_TRACING=0 turns it off."""

__all__ = ["patch_fake_tensor_kinds"]

import functools
import inspect
import re

_FLAG = "_unsloth_tensor_kinds"


def _install():
    import torch
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode, in_kernel_invocation_manager
    from torch.fx.experimental.symbolic_shapes import has_free_unbacked_symbols

    info = FakeTensorMode._get_output_info_for_cache_entry
    if getattr(info, _FLAG, False):
        return True
    build = FakeTensorMode._output_from_cache_entry
    source = inspect.getsource(info)
    # The second tensor must be used for its keys and nothing else.
    if (source.count("self._output_from_cache_entry(") != 1 or len(re.findall(r"\bsynth_output\b", source)) != 2
            or "torch._C._dispatch_key_set(synth_output)" not in source):
        return False
    keys = torch._C._dispatch_key_set

    def sample(mode, metadata):
        """A tensor of one element of that kind, tied to no other tensor's storage."""
        with in_kernel_invocation_manager(mode):
            empty = torch.empty((1,), dtype = metadata.dtype, device = "meta", requires_grad = metadata.requires_grad)
        if metadata.is_conj:
            torch._C._set_conj(empty, True)
        if metadata.is_neg:
            torch._C._set_neg(empty, True)
        return FakeTensor(mode, empty, metadata.device)

    def reuse(mode, state, entry, *rest):   # torch 2.15 dropped an argument
        outputs = getattr(entry, "output_infos", None)
        metadata = outputs[0].metadata if outputs else None
        if metadata is None or metadata.layout is not torch.strided:
            return build(mode, state, entry, *rest)
        kind = (metadata.dtype, metadata.device, metadata.requires_grad, metadata.is_conj, metadata.is_neg,
                outputs[0].view_idx is not None, torch.is_inference_mode_enabled())
        known = mode.__dict__.setdefault(_FLAG, {})
        if kind not in known:
            built = build(mode, state, entry, *rest)
            small = sample(mode, metadata)
            if keys(small) != keys(built):
                return built
            known[kind] = small
        return known[kind]

    @functools.wraps(info)
    def checked_once(self, *args, **kwargs):
        output = args[-1] if args else None
        if kwargs or (isinstance(output, torch.Tensor) and has_free_unbacked_symbols(output)):
            return info(self, *args, **kwargs)   # building it may fail for sizes that depend on data: torch's check
        # On the mode, not the class: a cache hit still builds its tensor.
        self.__dict__["_output_from_cache_entry"] = functools.partial(reuse, self)
        try:
            return info(self, *args, **kwargs)
        finally:
            del self.__dict__["_output_from_cache_entry"]

    setattr(checked_once, _FLAG, True)
    FakeTensorMode._get_output_info_for_cache_entry = checked_once
    return True


def patch_fake_tensor_kinds():
    """For every new operation the FakeTensor cache builds the result a second time, symbolic shape included, only to
    compare its dispatch keys with the first one: 0.3 ms, 21,700 times in a first step of Gemma 4 E2B. The keys do not
    depend on the shape, so one small tensor per kind is enough. Idempotent; False where this torch does it otherwise."""
    from unsloth_zoo.faster_tracing import _enabled

    if not _enabled():
        return False
    try:
        return _install()
    except Exception:
        return False
