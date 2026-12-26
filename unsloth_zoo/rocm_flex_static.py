# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""On ROCm gfx1151, flex_attention gradients with a symbolic sequence length were inf / NaN."""

__all__ = [
    "ROCM_FLEX_STATIC_STATS",
    "rocm_flex_static_enabled",
    "needs_static_flex",
    "specialize_flex_shapes",
    "compile_static_flex",
    "rocm_static_flex",
]

import inspect
import logging
import os
import warnings
import torch

from unsloth_zoo.rocm_build import is_rocm_torch

try:
    from torch._dynamo.comptime import comptime as _comptime
except Exception:
    _comptime = None

# Every new length is one more static graph; torch's default allows 8 per code object.
_RECOMPILE_FLOOR = 1024

ROCM_FLEX_STATIC_STATS = {"specialized": 0, "left_dynamic": 0, "failed": 0, "static_calls": 0}
_WARNED = set()
_logger = logging.getLogger(__name__)


def _warn_once(kind, message):
    # Under -W error the warning must not fail a trace.
    if kind in _WARNED:
        return
    _WARNED.add(kind)
    try:
        warnings.warn(f"Unsloth: {message}", RuntimeWarning, stacklevel = 3)
    except Exception:
        _logger.warning("Unsloth: %s", message)


def rocm_flex_static_enabled():
    return is_rocm_torch(torch) and os.environ.get("UNSLOTH_ROCM_FLEX_STATIC", "1") != "0"


def _affected_device(device):
    # ROCm GPU tensors report device type "cuda"; CPU tensors on a ROCm build keep the stock path.
    return device.type == "cuda"


def needs_static_flex(query, key, value):
    if not isinstance(query, torch.Tensor) or not _affected_device(query.device):
        return False
    if not torch.is_grad_enabled():
        return False
    return any(isinstance(t, torch.Tensor) and t.requires_grad for t in (query, key, value))


def _strict_symbols(ctx):
    """Symbols marked by mark_dynamic: specializing one raises ConstraintViolationError."""
    strict = set()
    tx = ctx._ComptimeContext__tx
    for tracked in tx.output.tracked_fakes:
        constraints = getattr(tracked.symbolic_context, "constraint_sizes", None) or ()
        fake = tracked.fake
        if not isinstance(fake, torch.Tensor):
            continue
        for dim, constraint in enumerate(constraints):
            # mark_dynamic sets warn_only False; maybe_mark_dynamic leaves the constraint None.
            if constraint is not None and not getattr(constraint, "warn_only", True) and dim < fake.dim():
                size = fake.size(dim)
                if isinstance(size, torch.SymInt):
                    strict |= size.node.expr.free_symbols
    return strict


def _sequence_sizes(ctx):
    """flex_attention takes (B, H, L, E); batch, heads and head dim stay as the enclosing graph has them."""
    sizes = []
    for name in ("query", "key", "value"):
        fake = ctx.get_local(name).as_fake()
        if isinstance(fake, torch.Tensor) and fake.dim() >= 2:
            size = fake.size(-2)
            if isinstance(size, torch.SymInt):
                sizes.append(size)
    return sizes


def _force_static_qkv(ctx):
    try:
        sizes = _sequence_sizes(ctx)
        if not sizes:
            return
        symbols = set().union(*(size.node.expr.free_symbols for size in sizes))
        if symbols & _strict_symbols(ctx):
            ROCM_FLEX_STATIC_STATS["left_dynamic"] += 1
            _warn_once(
                "left_dynamic",
                "a flex_attention sequence length inside a compiled graph derives from a torch._dynamo.mark_dynamic "
                "input, so it stays symbolic. On ROCm (gfx1151) symbolic-length flex gradients were inf / NaN.",
            )
            return
        for size in sizes:
            int(size)  # guard_int: specializes the symbol
        ROCM_FLEX_STATIC_STATS["specialized"] += 1
    except Exception as error:
        ROCM_FLEX_STATIC_STATS["failed"] += 1
        _warn_once(
            "failed",
            f"could not make flex_attention sequence lengths static inside a compiled graph on ROCm "
            f"(torch {torch.__version__}: {type(error).__name__}: {error}). Symbolic-length flex gradients were "
            f"inf / NaN on gfx1151.",
        )


def specialize_flex_shapes(query, key, value):
    """Inside a Dynamo trace: one graph per sequence length, unless an input is marked mark_dynamic; no-op outside."""
    if _comptime is not None:
        _comptime(_force_static_qkv)


def _note_static_call():
    ROCM_FLEX_STATIC_STATS["static_calls"] += 1


def _per_call_recompile_limit():
    # torch 2.12+: torch.compile(recompile_limit = N) limits that compile alone.
    try:
        return "recompile_limit" in inspect.signature(torch.compile).parameters
    except (TypeError, ValueError):
        return False


_PER_CALL_RECOMPILE_LIMIT = _per_call_recompile_limit()


def _raise_recompile_budget(per_frame = True):
    try:
        from unsloth_zoo.torch_config import set_torch_config
    except Exception:
        set_torch_config = lambda config, name, value: setattr(config, name, value)
    config = torch._dynamo.config
    groups = [("accumulated_recompile_limit", "accumulated_cache_size_limit")]
    if per_frame:
        groups.insert(0, ("recompile_limit", "cache_size_limit"))
    for names in groups:
        for name in names:
            if hasattr(config, name):
                try:
                    if getattr(config, name) < _RECOMPILE_FLOOR:
                        set_torch_config(config, name, _RECOMPILE_FLOOR)
                except Exception:
                    pass
                break


def _configured_recompile_limit():
    config = torch._dynamo.config
    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(config, name):
            try:
                return int(getattr(config, name))
            except Exception:
                return 0
    return 0


def compile_static_flex(entry, training = False):
    """`entry` should be the call site's own function, so its Dynamo cache is not shared."""
    options = {}
    if _PER_CALL_RECOMPILE_LIMIT:
        # The accumulated per-code-object cap counts across compiles.
        options["recompile_limit"] = max(_configured_recompile_limit(), _RECOMPILE_FLOOR)
        _raise_recompile_budget(per_frame = False)
    else:
        _raise_recompile_budget()
    # transformers' torch 2.6 training workaround (pytorch/pytorch#146260).
    if training and torch.__version__.startswith("2.6.0"):
        options["mode"] = "max-autotune-no-cudagraphs"
    return torch.compile(entry, dynamic = False, **options)


def _check_comptime():
    if _comptime is None:
        ROCM_FLEX_STATIC_STATS["failed"] += 1
        _warn_once(
            "failed",
            f"torch._dynamo.comptime is unavailable on torch {torch.__version__}, so flex_attention sequence lengths "
            f"inside compiled graphs stay symbolic on ROCm. Symbolic-length flex gradients were inf / NaN on gfx1151.",
        )


def _without_dynamic_marks(tensor):
    # mark_dynamic marks on an input win over dynamic = False; a view carries no marks.
    if isinstance(tensor, torch.Tensor) and (
        getattr(tensor, "_dynamo_dynamic_indices", None) or getattr(tensor, "_dynamo_weak_dynamic_indices", None)
    ):
        return tensor.view_as(tensor)
    return tensor


def rocm_static_flex(auto, entry):
    """`auto` is the compiled flex, `entry` calls the uncompiled one; off ROCm `auto` is returned unchanged."""
    if not rocm_flex_static_enabled() or getattr(auto, "_unsloth_rocm_static", False):
        return auto
    _check_comptime()
    static = []

    def flex_attention(query, key, value, *args, **kwargs):
        if needs_static_flex(query, key, value):
            if torch.compiler.is_compiling():
                specialize_flex_shapes(query, key, value)
                return auto(query, key, value, *args, **kwargs)
            if not static:
                static.append(compile_static_flex(entry, training = True))
            query, key, value = map(_without_dynamic_marks, (query, key, value))
            _note_static_call()
            return static[0](query, key, value, *args, **kwargs)
        return auto(query, key, value, *args, **kwargs)

    flex_attention._unsloth_rocm_static = True
    flex_attention.__wrapped__ = auto
    return flex_attention
