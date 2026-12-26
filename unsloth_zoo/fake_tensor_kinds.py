# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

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
        """One element, tied to no other tensor's storage."""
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
    """FakeTensor's cache builds each result twice to compare dispatch keys; reuse one small tensor per kind."""
    from unsloth_zoo.faster_tracing import _enabled

    if not _enabled():
        return False
    try:
        return _install()
    except Exception:
        return False
