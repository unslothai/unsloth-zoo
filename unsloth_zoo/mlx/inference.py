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

"""Scoped MLX inference fusions: quantized MoE gate and up projections,
the recurrent decode convolution, the MoE routing chain, Qwen MoE routed experts,
small-batch quantized projections, int8 prefill on the neural accelerators, the pre-norm residual handoff,
Qwen exact speculative verify blocks, wide-head decode and Gemma 4 verify-block attention, Qwen sparse attention block selection,
QSA indexer blocks kept across cache trims, dilated depthwise convolutions, and SSD-backed PLE row reads."""

import ast
import contextvars
import functools
import copy
import gc
import hashlib
import importlib.util
import inspect
import itertools
import json
import logging
import math
import operator
import os
import re
import struct
import sys
import textwrap
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import RLock, local
from types import FunctionType, MethodType, ModuleType, SimpleNamespace
from typing import Callable, NamedTuple
from weakref import finalize, ref

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import ane, attention, matmul, nax, offload, repack
from .ane import ane_prefill_available, ane_prefill_checkpoint_available, ane_prefill_mlp, release_ane_prefill
from .nax import _SCOPED_MOE_TRACE, _cache_first_use, _first_use


logger = logging.getLogger(__name__)


def _fusion_modules(model, modules):
    return modules if modules is not None else (
        model.named_modules() if hasattr(model, "named_modules") else ()
    )


# Pin the upstream function bodies the fusions read, rewrite or reimplement, since a fusion
# mirroring an upstream body would compute the old arithmetic once that body changes.
_ALIASES = (("mx", mx), ("nn", nn))
_CONTRACT_MISSES = set()


@functools.cache
def _function_ast(function):
    return ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]


@functools.cache
def _ast_fingerprint(function):
    # ast.unparse is version-stable once the 3.9/3.10 tuple parentheses are dropped; ast.dump is not.
    source = ast.unparse(_function_ast(function))
    source = re.sub(r"^(\s*)\(([^()\n]+)\) = ", r"\1\2 = ", source, flags = re.M)
    source = re.sub(r"\bfor \(([^()\n]+)\) in ", r"for \1 in ", source)
    return hashlib.sha256(source.encode()).hexdigest()[:16]


def _resolve_dotted(module, path):
    target = module
    for part in path.split("."):
        target = getattr(target, part, None)
        if target is None:
            return None
    return target


@functools.cache
def _class_namespace(cls):
    return vars(cls)


def _resolved_bindings(contract, *, report=True):
    """Resolve a `{module: {dotted name: fingerprint}}` contract, None pinning the name not the body.

    A fingerprint may be a tuple of alternatives, for a body that differs across the supported
    range of an upstream package.

    Returns what each name resolved to, for `_bindings_intact` to recheck, or None when an entry
    differs. A fusion has to recheck the bindings of the resolution that produced the callables it
    captured, so these are returned rather than written into a list a later resolution would reuse.
    """
    holds, found = True, {}
    for module_name, names in contract.items():
        module = sys.modules.get(module_name)
        if module is None:
            continue  # never imported, so no model instance can use it
        for path, expected in names.items():
            owner, _, name = path.rpartition(".")
            holder = _resolve_dotted(module, owner) if owner else module
            target = getattr(holder, name, None)
            namespace = _class_namespace(holder) if isinstance(holder, type) else getattr(holder, "__dict__", None)
            target = _binding_target(namespace, name, target)
            # The sparse-attention training wrapper outlives training and calls what it wraps outside it. A wrapper
            # around it inherits the marker through functools.wraps, but its own __wrapped__ is not the marked one.
            marked = getattr(target, "_unsloth_sparse_attention_original", None)
            source = marked if marked is not None and getattr(target, "__wrapped__", None) is marked else target
            try:
                # inspect follows __wrapped__ to the original source, so a wrapped target is refused.
                accepted = (expected,) if isinstance(expected, str) else expected
                matches = namespace is not None and target is not None and (expected is None or (
                    not hasattr(source, "__wrapped__") and _ast_fingerprint(source) in accepted
                    and all(source.__globals__.get(alias, mod) is mod for alias, mod in _ALIASES)))
            except (OSError, TypeError, SyntaxError, AttributeError):
                matches = False
            if matches:
                # A static method's class entry is its descriptor, which is what a rebinding replaces.
                raw = namespace.get(name)
                found[id(holder), name] = (namespace, name, raw if isinstance(raw, staticmethod) else target)
                for alias, mod in (_ALIASES if expected is not None else ()):
                    if alias in source.__globals__:
                        found[id(source.__globals__), alias] = (source.__globals__, alias, mod)
            else:
                holds = False
                if report and (module_name, path) not in _CONTRACT_MISSES:
                    _CONTRACT_MISSES.add((module_name, path))
                    logger.warning("%s.%s differs from the version the MLX fusions were written "
                                   "against; the native method stays in use", module_name, path)
    return list(found.values()) if holds else None


def _first_resolved(contracts):
    """The first of several accepted contracts that resolves; only when none does is the newest one's miss reported."""
    found = next(filter(None, (_resolved_bindings(contract, report=False) for contract in contracts)), None)
    return found if found is not None else _resolved_bindings(contracts[-1])


def _binding_target(namespace, name, function):
    installed = repack._VERIFY_BINDINGS.get((id(namespace), name))
    if installed is not None:
        native, route, code = installed
        return native if function is native or (function is route and route.__code__ is code) else None
    return _exact_route_native(function) or function


def _exact_route_native(function):
    """The native a route marked `_unsloth_exact_route_of` runs unchanged; a wrapper's own __wrapped__ gives it away."""
    native = getattr(function, "_unsloth_exact_route_of", None)
    return None if native is None or hasattr(function, "__wrapped__") else native


_OP_IS = operator.is_
_OP_EQ = operator.eq
_DICT_GET = dict.get


def _bindings_intact(bindings):
    for namespace, name, target in bindings:
        current = namespace.get(name)
        if current is not target and (target is None or _binding_target(namespace, name, current) is not target):
            return False
    return True


def _verify_bindings_intact(bindings):
    checks = getattr(_VERIFY_STATE, "verify_checks", None)
    if checks is None:
        return _bindings_intact(bindings)
    key = id(bindings)
    cached = checks.get(key)
    if cached is not None:
        return cached[1]
    ok = _bindings_intact(bindings)
    checks[key] = (bindings, ok)
    return ok


def _verify_nax_gpu():
    checks = getattr(_VERIFY_STATE, "verify_checks", None)
    if checks is None:
        return nax._nax_gpu()
    cached = checks.get("nax_gpu")
    if cached is None:
        cached = checks["nax_gpu"] = bool(nax._nax_gpu())
    return cached


def _verify_nax_available():
    checks = getattr(_VERIFY_STATE, "verify_checks", None)
    if checks is None:
        return nax.nax_available()
    cached = checks.get("nax_available")
    if cached is None:
        cached = checks["nax_available"] = bool(nax.nax_available())
    return cached


_FAILED_BUFFER = matmul._FAILED_BUFFER
_FAILED_BUILD = "[metal::Device] Unable to build metal library"
_FIRST_USE_WORK = [0]
_PACKING_VERDICTS = ContextVar("packing_verdicts", default = None)
_PACKING_VERDICTS_ACTIVE = [0]
_MISSING = object()


def first_use_work():
    return _FIRST_USE_WORK[0]


def _settled(verdict):
    """`verdict`, after synchronizing on a mismatch: a failed command buffer's garbage reads as one, and MLX
    raises that error only at the next synchronize."""
    if _PACKING_VERDICTS.get() is None:
        _FIRST_USE_WORK[0] += 1
        if getattr(offload.STAGED_FILLS, "fills", None) and not _STAGED_ROWS_OFF:
            _STAGED_ROWS_OFF.append(True)
            logger.warning("a first-use check ran while disk PLE rows were staged; rows are read in the forward from now on")
    if not verdict:
        mx.synchronize()
    return verdict


# Each first-use check calls this before it evaluates any of the forward's arrays.
def _staged_ready():
    if _PACKING_VERDICTS.get() is None:
        offload.read_staged()


_STAGED_SUBMIT_ROOTS = 40


def _staged_forward_rows(inputs):
    """Bound the forward; each disk table also bounds its expanded row IDs before staging."""
    if not isinstance(inputs, mx.array) or inputs.ndim != 2:
        return 0
    batch, rows = inputs.shape

    if batch != 1 or not 0 < rows <= offload._STAGED_ROWS:
        return 0
    return rows


def _simd_matrix_gpu():
    return nax._gpu_generation() is not None and not nax._nax_gpu()


@functools.cache
def _staged_submit_window(plain = False):
    if mx.__version__ != "0.32.5":
        return 0
    if not mx.metal.is_available():
        return 0
    # Tensor-unit GPUs hold one-row plain steps only; their speculative forwards keep submitting per layer.
    if not (_simd_matrix_gpu() or plain and nax._gpu_generation() is not None):
        return 0
    return _STAGED_SUBMIT_ROOTS


def _submit(*arrays):
    held = getattr(offload.STAGED_FILLS, "held", None)
    if held is not None and getattr(offload.STAGED_FILLS, "fills", None):
        held.append(arrays)
        after = getattr(offload.STAGED_FILLS, "submit_after", 0)
        if after and len(held) >= after:
            _staged_ready()
    else:
        mx.async_eval(*arrays)


class _HeldMx(ModuleType):
    def __getattr__(self, name):
        return getattr(mx, name)


_HELD_MX = _HeldMx("mlx.core")
_HELD_MX.async_eval = _submit


_unless_failed_buffer = matmul._unless_failed_buffer


_MOE_PROJECTION_FIELDS = ("weight", "scales", "biases", "bias")


_MOE_PACK_ROW_MULTIPLE = 8


_MOE_GATE_UP_CLASSES = {}
_MOE_GENERATED_CALLS = {}
_MOE_GENERATED_BINDINGS = {}
_MOE_GATE_UP_LOCK = RLock()
_MOE_GATE_UP_PACKS = {}  # MLX modules are unhashable dicts; validate identity through a weak reference.


def _moe_gate_up_pack(module, *, active = True):
    pack = _MOE_GATE_UP_PACKS.get(id(module))
    if pack is not None and pack.owner() is module and (not active or pack.active_scopes):
        return pack


def _moe_contract_bindings(*contracts):
    found = {}
    for bindings in contracts:
        if bindings is None or not _bindings_intact(bindings):
            return None
        for space, name, value in bindings:
            found.setdefault((id(space), name), (space, name, value))
    return list(found.values())


def _moe_generated_bindings(cls):
    expected = _MOE_GENERATED_CALLS.get(cls)
    if expected is None or cls.__call__ is not expected[0] or cls.__mro__ != expected[1]:
        return None
    return _moe_contract_bindings(_MOE_GENERATED_BINDINGS.get(cls))


# Bodies the fused expert call reimplements. The two switch layer packages no longer share a
# `SwitchGLU.__call__`: mlx-vlm 0.7.1 gave it a short-sequence decode path that mlx-lm has not
# taken, so that one name is hashed per package and mlx-vlm accepts either body. mlx-lm 0.32
# passes an nvfp4 per-expert `global_scale`, which `_moe_gate_up_packable` refuses.
_QUANTIZED_SWITCH_CALLS = ("59bbb193612cbe06", "dc4bcc9ffe32ef12")
_MOE_GATE_UP_FUNCTIONS = {
    "QuantizedSwitchLinear.__call__": _QUANTIZED_SWITCH_CALLS,
    "_gather_sort": "75657d7fb03060c6",
    "_scatter_unsort": "78d5aa7dbef7183e",
}
_MOE_SWITCH_GLU_CALLS = {
    "mlx_lm.models.switch_layers": ("ed00798a68bad37d", "3a412610c5b9c112"),
    "mlx_vlm.models.switch_layers": ("ed00798a68bad37d", "4e3d80f1396fb265", "b3f8c684857eb8fe"),
}


def _moe_switch_specs():
    specs = {}
    for path, switch_glu_call in _MOE_SWITCH_GLU_CALLS.items():
        native = sys.modules.get(path)
        if native is None or not hasattr(native, "QuantizedSwitchLinear"):
            continue
        contract = dict(_MOE_GATE_UP_FUNCTIONS, **{"SwitchGLU.__call__": switch_glu_call})
        bindings = _resolved_bindings({path: contract})
        if bindings is not None:  # one drifted package still leaves the other
            specs[native.SwitchGLU] = (
                native.QuantizedSwitchLinear, native._scatter_unsort,
                # 0 where upstream has no short-sequence decode path, making the guard inert.
                getattr(native, "DECODE_BLOCK_SIZE", 0), bindings,
            )
    return specs


def _native_type(projection):
    return getattr(type(projection), "_unsloth_nax_qmm_native", type(projection))


def _moe_gate_up_eligible(module, projection_type):
    return (_moe_gate_up_packable(module, projection_type)
            and not (module.training or module.gate_proj.training or module.up_proj.training))


def _moe_gate_up_packable(module, projection_type):
    """`_moe_gate_up_eligible` in any training mode."""
    gate, up = getattr(module, "gate_proj", None), getattr(module, "up_proj", None)
    if _native_type(gate) is not projection_type or _native_type(up) is not projection_type:
        return False
    if gate.trainable_parameters() or up.trainable_parameters():
        return False
    if gate.get("global_scale") is not None or up.get("global_scale") is not None:
        return False
    # mlx-vlm 0.8.0 sorts the routes of a rank's share of the experts on its own threshold.
    if getattr(module, "num_experts", gate.num_experts) != gate.num_experts:
        return False
    if (gate.group_size, gate.bits, gate.mode) != (up.group_size, up.bits, up.mode):
        return False
    for name in _MOE_PROJECTION_FIELDS:
        a, b = gate.get(name), up.get(name)
        if (a is None) != (b is None):
            return False
        if a is not None and (
            not isinstance(a, mx.array)
            or not isinstance(b, mx.array)
            or a.shape != b.shape
            or a.dtype != b.dtype
        ):
            return False
    if gate.weight.ndim != 3 or gate.scales.ndim != 3:
        return False
    # MLX reads a row-count remainder to pick the single-row gather matmul, so a pack whose
    # doubled rows cross that boundary would take a different kernel than the pair it replaces.
    if gate.weight.shape[1] % _MOE_PACK_ROW_MULTIPLE:
        return False
    return all(
        gate[name].shape[:-1] == gate.weight.shape[:-1]
        for name in ("scales", "biases") if gate.get(name) is not None
    ) and (gate.get("bias") is None or gate.bias.shape == gate.weight.shape[:-1])


def _moe_view_storage(array):
    view = np.asarray(array.view(mx.uint16) if array.dtype == mx.bfloat16 else array)
    return view.ctypes.data, view.shape, view.strides


def _moe_view_storages(arrays):
    # One evaluation for every bf16 view: one each would wait on the GPU once per array.
    views = [array.view(mx.uint16) if array.dtype == mx.bfloat16 else array for array in arrays]
    mx.eval(views)
    return [_moe_view_storage(view) for view in views]


class _PackedMoEGateUp:
    def __init__(self, module):
        gate, up = module.gate_proj, module.up_proj
        key = id(module)
        self.owner = ref(module, lambda _: _MOE_GATE_UP_PACKS.pop(key, None))
        self.original_class = type(module)
        self.active_scopes = 0
        self.gate, self.up = gate, up
        self.metadata = (gate.group_size, gate.bits, gate.mode)
        self.arrays = {
            name: mx.concatenate([gate[name], up[name]], axis = -1 if name == "bias" else -2)
            for name in _MOE_PROJECTION_FIELDS
            if gate.get(name) is not None
        }
        mx.eval(list(self.arrays.values()))
        self.views = {
            name: mx.split(array, 2, axis = -1 if name == "bias" else -2)
            for name, array in self.arrays.items()
        }
        mx.eval([view for pair in self.views.values() for view in pair])
        self.storage = tuple(_moe_view_storage(view) for pair in self.views.values() for view in pair)

    def attach(self):
        for name, (gate_view, up_view) in self.views.items():
            setattr(self.gate, name, gate_view)
            setattr(self.up, name, up_view)

    def matches(self, module):
        gate, up, views = self.gate, self.up, self.views   # a closing scope may swap these for weak references
        return (getattr(module, "gate_proj", None) is gate and getattr(module, "up_proj", None) is up
                and self._matches_views(gate, up, views))

    def _matches_views(self, gate, up, views):
        for projection in (gate, up):
            if (
                projection.training
                or projection.trainable_parameters()
                or (projection.group_size, projection.bits, projection.mode) != self.metadata
            ):
                return False
        for name in _MOE_PROJECTION_FIELDS:
            expected = views.get(name, (None, None))
            if gate.get(name) is not expected[0] or up.get(name) is not expected[1]:
                return False
        return True

    def _matches_storage(self, views):
        # MLX indexed assignment can replace a view's storage without changing its Python identity.
        return self.storage == tuple(_moe_view_storages([view for pair in views.values() for view in pair]))

    def close(self, reuse):
        # Verifier plans own the projection views and must expire with the scope.
        vars(self).pop("verify_ffn", None)
        vars(self).pop("verify_ffn_tensor", None)
        if not reuse:
            self.gate = self.up = None
            self.views.clear()
            self.arrays.clear()
            return
        arrays = self.arrays

        # Drop the pack when the projections stop owning its views.
        def release(_):
            arrays.clear()

        self.gate, self.up = ref(self.gate, release), ref(self.up, release)
        # In place: plans kept across scopes bind this table.
        self.views.update({name: (ref(gate, release), ref(up, release)) for name, (gate, up) in self.views.items()})

    def reopen(self, module):
        if self.owner() is not module or not self.arrays:
            return False
        gate, up = self.gate(), self.up()
        if module.gate_proj is not gate or module.up_proj is not up:
            return False
        views = {name: (g(), u()) for name, (g, u) in self.views.items()}
        if not self._matches_views(gate, up, views) or not self._matches_storage(views):
            return False
        self.gate, self.up = gate, up
        self.views.update(views)
        return True

    def project(self, x, indices, sorted_indices, token_rows = None):
        """`x` holds one row per token when `token_rows` maps each sorted row to its token."""
        group_size, bits, mode = self.metadata
        call = (self.gate, x, self.arrays["weight"], self.arrays["scales"], self.arrays.get("biases"), indices,
                sorted_indices, group_size, bits, mode, None, token_rows)
        result = _nax_int8_prefill_gather(*call)
        if result is None:
            result = _nax_sorted_gather(*call)
        if result is None:
            result = mx.gather_qmm(
                x if token_rows is None else x[token_rows],
                self.arrays["weight"],
                self.arrays["scales"],
                self.arrays.get("biases"),
                rhs_indices = indices,
                transpose = True,
                group_size = group_size,
                bits = bits,
                mode = mode,
                sorted_indices = sorted_indices,
            )
        if "bias" in self.arrays:
            result = result + mx.expand_dims(self.arrays["bias"][indices], -2)
        return mx.split(result, 2, axis = -1)


# mlx-vlm's short-sequence gate/up kernel copied a pack's strided views whole per call; this variant reads each expert
# at the stride of the array it is given.
_STRIDED_GATE_UP_CONTRACT = {"mlx_vlm.models.fast_ops": {
    "exact_affine_switch_gate_up": "0efec46de80b6c84", "_affine_switch_gate_up_kernel": None, "_affine_source": "501ec0eb4c013693"}}
_STRIDED_GATE_UP_EDITS = tuple(edit for p in ("up", "gate") for edit in (
    (f"(const device uint8_t*){p}_w +\n    expert * W_EXPERT_BYTES +", f"(const device uint8_t*){p}_w +\n    int64_t(expert) * {p}_w_strides[0] * 4 +"),
    (f"{p}_scales + expert * S_EXPERT_SIZE +", f"{p}_scales + int64_t(expert) * {p}_scales_strides[0] +"),
    (f"{p}_biases + expert * S_EXPERT_SIZE +", f"{p}_biases + int64_t(expert) * {p}_biases_strides[0] +"),
))
_STRIDED_GATE_UP = contextvars.ContextVar("unsloth_strided_gate_up", default = False)


@functools.cache
def _strided_gate_up_kernel(bits, dtype, length, k_size, n_size, top_k, group_size):
    fast_ops = sys.modules["mlx_vlm.models.fast_ops"]
    source = fast_ops._affine_source(fast_ops._AFFINE5_SWITCH_GATE_UP_SOURCE, bits)
    for old, new in _STRIDED_GATE_UP_EDITS:
        if source.count(old) != 1:
            return None
        source = source.replace(old, new)
    return mx.fast.metal_kernel(
        name = f"unsloth_strided_affine{bits}_switch_gate_up_{fast_ops._dtype_name(dtype)}_t{length}_k{k_size}_n{n_size}_e{top_k}_g{group_size}",
        input_names = ["x", "indices", "up_w", "up_scales", "up_biases", "gate_w", "gate_scales", "gate_biases"],
        output_names = ["up_y", "gate_y"], header = fast_ops._affine_exact_header(bits, group_size, 4, 2), source = source,
        ensure_row_contiguous = False)


def _holds_gate_up_views(switch):
    """Whether every gate/up array is a view of the switch's pack with contiguous rows, as the strided kernel reads."""
    pack = _MOE_GATE_UP_PACKS.get(id(switch))
    if pack is None or pack.owner() is not switch:
        return False
    gate, views = pack.gate, dict(pack.views)   # a scope closing on another thread may clear these
    views = {name: tuple(v() if isinstance(v, ref) else v for v in pair) for name, pair in views.items()}
    if ((gate() if isinstance(gate, ref) else gate) is None or not views
            or any(view is None for pair in views.values() for view in pair)):
        return False
    for name in _MOE_PROJECTION_FIELDS:
        for projection, view in zip(("gate_proj", "up_proj"), views.get(name, (None, None))):
            if getattr(getattr(switch, projection, None), name, None) is not view:
                return False
    # An in-place assignment can give a view broadcast or transposed storage under the same object. A memoryview of an
    # evaluated array reads its strides without waiting on the GPU, as evaluating a fresh view would.
    for pair in views.values():
        for view in map(memoryview, pair):
            if view.strides[-1] != view.itemsize or view.strides[-2] != view.shape[-1] * view.itemsize:
                return False
    return True


def _strided_switch_gate_up(upstream, build, bindings):
    def exact_affine_switch_gate_up(switch, x, indices):
        token = _STRIDED_GATE_UP.set(_bindings_intact(bindings) and _holds_gate_up_views(switch))
        try:
            return upstream(switch, x, indices)
        finally:
            _STRIDED_GATE_UP.reset(token)

    def _affine_switch_gate_up_kernel(*key):
        kernel = _strided_gate_up_kernel(*key) if _STRIDED_GATE_UP.get() else None
        return build(*key) if kernel is None else kernel

    def cache_clear():  # loader._ensure_exact_verify_sums_promoted clears every fast_ops cache after rewriting the headers
        build.cache_clear()
        _strided_gate_up_kernel.cache_clear()

    exact_affine_switch_gate_up.unsloth_upstream = upstream
    _affine_switch_gate_up_kernel.unsloth_upstream = build
    _affine_switch_gate_up_kernel.cache_clear = cache_clear
    _affine_switch_gate_up_kernel.__module__ = build.__module__
    return exact_affine_switch_gate_up, _affine_switch_gate_up_kernel


def _install_strided_gate_up():
    try:
        fast_ops = importlib.import_module("mlx_vlm.models.fast_ops")  # mlx-vlm imports it only at the first short call
    except ImportError:
        return
    if getattr(getattr(fast_ops, "exact_affine_switch_gate_up", None), "unsloth_upstream", None) is not None:
        return
    bindings = _resolved_bindings(_STRIDED_GATE_UP_CONTRACT, report = False)
    if bindings is not None:
        replaced = ("exact_affine_switch_gate_up", "_affine_switch_gate_up_kernel")
        kept = [binding for binding in bindings if binding[1] not in replaced]
        fast_ops.exact_affine_switch_gate_up, fast_ops._affine_switch_gate_up_kernel = _strided_switch_gate_up(
            fast_ops.exact_affine_switch_gate_up, fast_ops._affine_switch_gate_up_kernel, kept)


def _fused_moe_gate_up_class(original_class, projection_type, scatter_unsort, decode_block, bindings):
    key = (original_class, projection_type, scatter_unsort, decode_block)  # each class guards its own resolution
    if key not in _MOE_GATE_UP_CLASSES:

        def fused_call(self, x, indices, *args, **kwargs):
            packed = _moe_gate_up_pack(self)
            # Short sequences reach a separate upstream decode path, and routing weights, shared
            # expert output and residuals are combined by one this body does not reimplement.
            if (packed is None or self.training or not packed.matches(self) or not _bindings_intact(bindings)
                    or (x.ndim == 3 and 1 < x.shape[1] <= decode_block)
                    or any(extra is not None for extra in (*args, *kwargs.values()))):
                return original_class.__call__(self, x, indices, *args, **kwargs)
            x = mx.expand_dims(x, (-2, -3))
            do_sort = indices.size >= 64
            idx = indices
            inv_order = token_rows = None
            if do_sort:   # `_gather_sort` inlined: projections read the token rows through `token_rows`
                order = mx.argsort(indices.flatten())
                inv_order = mx.argsort(order)
                x, idx, token_rows = x.flatten(0, -3), indices.flatten()[order], order // indices.shape[-1]
            x_gate, x_up = packed.project(x, idx, do_sort, token_rows)
            x = self.down_proj(self.activation(x_up, x_gate), idx, sorted_indices = do_sort)
            if do_sort:
                x = scatter_unsort(x, inv_order, indices.shape)
            return x.squeeze(-2)

        def sorted_experts(self, x, indices):
            """Expert outputs in expert-sorted route order and the inverse order, or None for the native call."""
            packed = _moe_gate_up_pack(self)
            if (packed is None or self.training or not packed.matches(self) or not _bindings_intact(bindings)
                    or x.ndim != 3 or x.shape[1] <= max(decode_block, 1) or indices.size < 64):
                return None
            order = mx.argsort(indices.flatten())
            x, idx, token_rows = mx.expand_dims(x, (-2, -3)).flatten(0, -3), indices.flatten()[order], order // indices.shape[-1]
            x_gate, x_up = packed.project(x, idx, True, token_rows)
            inv_order = mx.argsort(order)
            return self.down_proj(self.activation(x_up, x_gate), idx, sorted_indices = True), inv_order

        _MOE_GATE_UP_CLASSES[key] = type(
            f"_FusedMoEGateUp{original_class.__name__}", (original_class,),
            {"__call__": fused_call, "sorted_experts": sorted_experts},
        )
        _MOE_GENERATED_CALLS[_MOE_GATE_UP_CLASSES[key]] = (fused_call, _MOE_GATE_UP_CLASSES[key].__mro__)
        _MOE_GENERATED_BINDINGS[_MOE_GATE_UP_CLASSES[key]] = tuple(bindings)
    fused = _MOE_GATE_UP_CLASSES[key]
    return fused if _moe_generated_bindings(fused) is not None else None


@contextmanager
def _uncached_allocations():
    """Free buffers to the driver: a pack replaces two arrays with one of their combined size,
    which neither freed buffer can serve, so cached they only accumulate."""
    previous_limit = mx.set_cache_limit(0)
    try:
        yield
    finally:
        mx.set_cache_limit(previous_limit)


def _close_moe_gate_up(module, fused, pack):
    with _MOE_GATE_UP_LOCK:
        pack.active_scopes -= 1
        if pack.active_scopes:
            return
        key = id(module)
        del _MOE_GATE_UP_PACKS[key]
        try:
            if type(module) is fused:
                module.__class__ = pack.original_class
                if not module.training and pack.matches(module):
                    pack.close(True)
                    _MOE_GATE_UP_PACKS[key] = pack
        finally:
            if key not in _MOE_GATE_UP_PACKS:
                pack.close(False)


@contextmanager
def fused_moe_gate_up(model, *, _modules = None):
    """Fuse quantized MoE gate and up projections while their weights stay fixed.

    Scopes reuse the pack while the projections still hold its views. Training and
    custom projections retain native calls.
    """
    restore = ExitStack()
    try:
        with _MOE_GATE_UP_LOCK, _uncached_allocations():
            if not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None):
                specs = _moe_switch_specs()
                modules = _fusion_modules(model, _modules)
                for _, module in modules:
                    fused = type(module)
                    packed = _moe_gate_up_pack(module, active = False)
                    if packed is None or not packed.active_scopes:
                        if packed is not None:
                            del _MOE_GATE_UP_PACKS[id(module)]
                        original = fused
                        if fused in _MOE_GATE_UP_CLASSES.values():
                            module.__class__ = original = _MOE_GENERATED_CALLS[fused][1][1]
                        spec = specs.get(original)
                        if spec is None or not _moe_gate_up_eligible(module, spec[0]):
                            continue
                        fused = _fused_moe_gate_up_class(original, *spec)
                        if fused is None:
                            continue
                        if (packed is None or packed.original_class is not original
                                or not packed.reopen(module)):
                            packed = _PackedMoEGateUp(module)
                            packed.attach()
                        _install_strided_gate_up()
                        _MOE_GATE_UP_PACKS[id(module)] = packed
                    packed.active_scopes += 1
                    restore.callback(_close_moe_gate_up, module, fused, packed)
                    if type(module) is not fused:
                        module.__class__ = fused
        yield model
    except BaseException:
        with suppress(BaseException):
            restore.close()
        raise
    else:
        restore.close()


@functools.cache
def _decode_conv_kernel():
    try:
        if not mx.metal.is_available():
            return None
        return mx.fast.metal_kernel(
            name = "unsloth_decode_conv",
            input_names = ["state", "x", "w"], output_names = ["window", "q", "k", "v"],
            ensure_row_contiguous = False,
            compile_options = {"math_mode": "safe"},
            source = """
                #pragma clang fp contract(off) reassociate(off)
                uint c = thread_position_in_grid.x;
                uint b = thread_position_in_grid.y;
                uint C = x_shape[2];
                if (c >= C) return;
                float acc = 0.0f;
                #pragma unroll
                for (uint tap = 0; tap < K; ++tap) {
                    T value = tap + 1 < K
                        ? state[b*state_strides[0] + tap*state_strides[1] + c*state_strides[2]]
                        : x[b*x_strides[0] + c*x_strides[2]];
                    window[(b*K + tap)*C + c] = value;
                    float product = float(value) * w[tap*w_strides[0] + c*w_strides[1]];
                    acc = product + acc;
                }
                T conv = T(acc);
                auto y = 1 / (1 + metal::precise::exp(metal::abs(conv)));
                T sigmoid = (conv < 0) ? y : 1 - y;
                T out = conv * sigmoid;
                if (c < KEY) q[b*KEY + c] = out;
                else if (c < 2*KEY) k[b*KEY + c - KEY] = out;
                else v[b*(C - 2*KEY) + c - 2*KEY] = out;
            """,
        )
    except (AttributeError, TypeError):
        return None


@mx.compile
def _decode_conv(state, x, weight, key_dim):
    # Native small-column reduction order and both half-precision casts, plus the window and q/k/v split.
    batch, taps, channels = x.shape[0], weight.shape[0], x.shape[2]
    return _decode_conv_kernel()(
        inputs = [state, x, weight], template = [("T", x.dtype), ("K", taps), ("KEY", key_dim)],
        grid = (channels, batch, 1), threadgroup = (256, 1, 1),
        output_shapes = [(batch, taps, channels), (batch, 1, key_dim), (batch, 1, key_dim),
                         (batch, 1, channels - 2 * key_dim)],
        output_dtypes = [x.dtype] * 4,
    )


_CONV_SILU_CONTRACT = {"mlx.nn": {"silu": "78867fdb7e42731c"}}


def _source_expression(node):
    return ast.unparse(node)


def _function_from_ast(original, tree):
    tree.decorator_list = []
    tree.returns = None
    for arg in (*tree.args.posonlyargs, *tree.args.args, *tree.args.kwonlyargs):
        arg.annotation = None
    tree.args.defaults = []
    tree.args.kw_defaults = [None] * len(tree.args.kwonlyargs)
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body = [tree], type_ignores = [])),
                 original.__code__.co_filename, "exec"), original.__globals__, namespace)
    function = namespace[tree.name]
    result = FunctionType(function.__code__, original.__globals__, tree.name,
                          original.__defaults__, original.__closure__)
    result.__kwdefaults__ = original.__kwdefaults__
    result.__annotations__ = original.__annotations__
    return result


_CONCATENATE = "conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)"
_DECODE_TEST = ("S == 1 and conv_input.shape[1] == self.conv_kernel_size"
                " and self.conv1d.weight.dtype in (mx.bfloat16, mx.float16)")
_DECODE_BRANCH = "conv_out = nn.silu(self._causal_conv1d_decode(conv_input))"
_SPLIT = "mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1)"
_PURE_TEST_NODES = (ast.expr_context, ast.boolop, ast.unaryop, ast.cmpop,
                    ast.Name, ast.Attribute, ast.Constant, ast.Compare, ast.BoolOp, ast.UnaryOp)


def _decode_conv_sites(outer):
    """(concatenate index, branch chain index, tests ahead of the decode branch), or None.

    The fused call decides at the concatenate, so those tests must be call-free and read nothing assigned after it."""
    body = outer.body
    starts = [i for i, statement in enumerate(body) if _source_expression(statement) == _CONCATENATE]
    if len(starts) != 1:
        return None
    start = starts[0]
    for index in range(start + 1, len(body)):
        node, before = body[index], []
        while isinstance(node, ast.If):
            if (ast.dump(node.test) == ast.dump(ast.parse(_DECODE_TEST, mode = "eval").body) and len(node.body) == 1
                    and _source_expression(node.body[0]) == _DECODE_BRANCH):
                between = [n for statement in body[start:index] for n in ast.walk(statement)]
                assigned = {n.id for n in between if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
                # A window write would land after the fused call already read it; cache slots are native.
                if "S" in assigned or any(isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(n.ctx, ast.Store)
                                          and not (isinstance(n, ast.Subscript) and _source_expression(n.value) == "cache")
                                          for n in between):
                    return None
                # The split reads conv_out and key_dim, which the fused call also fixes at the concatenate.
                if index + 1 == len(body) or _SPLIT not in [
                        _source_expression(n) for n in ast.walk(body[index + 1]) if isinstance(n, ast.Call)]:
                    return None
                if all(isinstance(n, _PURE_TEST_NODES) and not (isinstance(n, ast.Name) and n.id in assigned)
                       for test in before for n in ast.walk(test)):
                    return start, index, before
                return None
            before.append(node.test)
            node = node.orelse[0] if len(node.orelse) == 1 else None
    return None


@functools.cache
def _decode_conv_bodies_hold(call, prepare, conv):
    """Whether these bodies are the ones the fused decode convolution rewrites; live bindings are the caller's."""
    outer, inner = _function_ast(call), _function_ast(prepare)
    target = inner.body[-1].value
    if not (isinstance(inner.body[-1], ast.Return) and isinstance(target, ast.Call)
            and isinstance(target.func, ast.Name)
            and [_source_expression(a) for a in target.args] == ["conv_input", "weight"]
            and not target.keywords):
        return False
    # The fused call reads the prepared taps before any window exists.
    if any(isinstance(n, ast.Name) and n.id == "conv_input"
           for statement in inner.body[:-1] for n in ast.walk(statement)):
        return False
    if [_source_expression(n) for n in _function_ast(conv).body] != [
        "out = mx.sum(conv_input.astype(mx.float32) * weight[None, :, :], axis=1)",
        "return out.astype(conv_input.dtype)[:, None, :]",
    ]:
        return False
    names = [n for n in ast.walk(outer) if isinstance(n, ast.Name)]
    if (sum(n.id == "conv_input" and isinstance(n.ctx, ast.Store) for n in names) != 1
            or sum(n.id == "conv_out" and isinstance(n.ctx, ast.Load) for n in names) != 1
            or any(n.id == "_unsloth_qkv" for n in names)):
        return False
    calls = [_source_expression(n) for n in ast.walk(outer) if isinstance(n, ast.Call)]
    return (calls.count("nn.silu(self._causal_conv1d_decode(conv_input))") == 1
            and calls.count(_SPLIT) == 1 and _decode_conv_sites(outer) is not None)


def _decode_conv_contract(base):
    call = getattr(base, "__call__", None)
    prepare = getattr(base, "_causal_conv1d_decode", None)
    if not isinstance(call, FunctionType) or not isinstance(prepare, FunctionType):
        return None
    try:
        conv = prepare.__globals__.get(_function_ast(prepare).body[-1].value.func.id)
        if any(hasattr(f, "__wrapped__") for f in (call, prepare, conv)):
            return None
        if not _decode_conv_bodies_hold(call, prepare, conv) or inspect.unwrap(conv).__globals__.get("mx") is not mx:
            return None
        if _resolved_bindings(_CONV_SILU_CONTRACT) is None:
            return None
        if call.__closure__ or prepare.__closure__:
            return None
        if call.__globals__.get("nn") is not nn or call.__globals__.get("mx") is not mx:
            return None
        return call, prepare, conv, nn.silu
    except (OSError, TypeError, SyntaxError, AttributeError, IndexError):
        return None


# The single-token step below repeats each stock kernel's per-lane order and calls the elementwise functors
# MLX's compiled kernels call, on the same typed temporaries, so every intermediate rounds where stock rounds.
_DECODE_STEP_SOURCE = """
    constexpr uint NT = 32 * TY;
    constexpr uint KEY = Hk * Dk;
    constexpr uint C = 2 * KEY + Hv * Dv;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tid = sg * 32 + lane;
    uint n = threadgroup_position_in_grid.z;
    uint row = n / Hv;
    uint hv = n % Hv;
    uint hk = hv / (Hv / Hk);
    threadgroup T qs[Dk];
    threadgroup T ks[Dk];
    threadgroup T vs[Dv];
    threadgroup T ys[Dv];
    threadgroup float inv_norm[1];

    {
        // The window, depthwise taps and SiLU, as the decode convolution kernel computes them.
        #pragma clang fp contract(off) reassociate(off)
        for (uint i = tid; i < 2 * Dk + Dv; i += NT) {
            uint c = i < Dk ? hk * Dk + i : i < 2 * Dk ? KEY + hk * Dk + i - Dk : 2 * KEY + hv * Dv + i - 2 * Dk;
            bool owner = i >= 2 * Dk || hv % (Hv / Hk) == 0;
            float acc = 0.0f;
            for (uint tap = 0; tap < K; ++tap) {
                T value = tap + 1 < K ? conv_state[(row * (K - 1) + tap) * C + c] : qkv[row * C + c];
                if (owner) window[(row * K + tap) * C + c] = value;
                float product = float(value) * conv_weight[tap * C + c];
                acc = product + acc;
            }
            T conv = static_cast<T>(acc);
            T act = Multiply()(conv, static_cast<T>(Sigmoid()(conv)));
            if (i < Dk) qs[i] = act;
            else if (i < 2 * Dk) ks[i - Dk] = act;
            else vs[i - 2 * Dk] = act;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Q/K head norm: L2 norm (qwen4_exp) or mx.fast.rms_norm without a weight, then the scalar head scale.
    if (sg < 2) {
        threadgroup T* x = sg == 0 ? qs : ks;
        if (QK_L2) {
            T vals[4];
            T total = static_cast<T>(0);
            for (int i = 0; i < 4; i++) {
                vals[i] = x[lane * 4 + i];
                total = Add()(Square()(vals[i]), total);
            }
            total = simd_sum(total);
            T inv = Rsqrt()(Add()(total, static_cast<T>(qk_eps[0])));
            for (int i = 0; i < 4; i++) {
                T normed = Multiply()(vals[i], inv);
                x[lane * 4 + i] = sg == 0 ? Multiply()(normed, q_scale[0]) : normed;
            }
        } else {
            T scale = sg == 0 ? q_scale[0] : k_scale[0];
            float thread_x[4];
            float acc = 0;
            for (int i = 0; i < 4; i++) {
                thread_x[i] = x[lane * 4 + i];
                acc += thread_x[i] * thread_x[i];
            }
            acc = simd_sum(acc);
            acc = simd_sum(lane == 0 ? acc : 0.0f);
            float inv = metal::precise::rsqrt(acc / Dk + qk_eps[0]);
            for (int i = 0; i < 4; i++) {
                T normed = static_cast<T>(1) * static_cast<T>(thread_x[i] * inv);
                x[lane * 4 + i] = Multiply()(scale, normed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    PT gate = Add()(static_cast<PT>(a[n]), static_cast<PT>(dt_bias[hv]));
    float softplus = static_cast<float>(static_cast<PT>(LogAddExp()(gate, static_cast<PT>(0))));
    float decay = Exp()(Multiply()(Negative()(Exp()(static_cast<float>(A_log[hv]))), softplus));
    T beta = Sigmoid()(b[n]);

    // The generic gated-delta kernel's recurrence, one simdgroup per value row.
    for (uint j = 0; j < Dv / TY; ++j) {
        uint dv = sg * (Dv / TY) + j;
        auto i_state = state_in + (n * Dv + dv) * Dk + lane * 4;
        auto o_state = state_out + (n * Dv + dv) * Dk + lane * 4;
        float state[4];
        for (int i = 0; i < 4; ++i) {
            state[i] = static_cast<float>(i_state[i]);
        }
        float kv_mem = 0.0f;
        for (int i = 0; i < 4; ++i) {
            state[i] = state[i] * decay;
            kv_mem += state[i] * ks[lane * 4 + i];
        }
        kv_mem = simd_sum(kv_mem);
        auto delta = (vs[dv] - kv_mem) * beta;
        float out = 0.0f;
        for (int i = 0; i < 4; ++i) {
            state[i] = state[i] + ks[lane * 4 + i] * delta;
            out += state[i] * qs[lane * 4 + i];
        }
        out = simd_sum(out);
        if (lane == 0) {
            ys[dv] = static_cast<T>(out);
        }
        for (int i = 0; i < 4; ++i) {
            o_state[i] = state[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The gated RMSNorm: rms_single_row with the norm weight, then the float32 SiLU gate.
    if (sg == 0) {
        float acc = 0;
        for (int i = 0; i < 4; i++) {
            float xi = ys[lane * 4 + i];
            acc += xi * xi;
        }
        acc = simd_sum(acc);
        acc = simd_sum(lane == 0 ? acc : 0.0f);
        if (lane == 0) {
            inv_norm[0] = metal::precise::rsqrt(acc / Dv + norm_eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < Dv; d += NT) {
        T normed = norm_weight[d] * static_cast<T>(static_cast<float>(ys[d]) * inv_norm[0]);
        float zf = static_cast<float>(z[n * Dv + d]);
        float gate = SIGMOID_GATE ? Sigmoid()(zf) : Multiply()(zf, Sigmoid()(zf));
        y[n * Dv + d] = static_cast<T>(Multiply()(gate, static_cast<float>(normed)));
    }
"""
# Simdgroups per value head; each carries Dv / 16 state rows. Layers run one after another in a decode step, so
# a few heads per row must fill the GPU: 16 measured up to 18% faster per layer than 8 at <= 64 heads.
_DECODE_STEP_ROWS = 16


@functools.cache
def _decode_step_kernel():
    try:
        header = mx.metal.is_available() and nax._mlx_kernel_header("unary_ops.h")
        binary = header and nax._mlx_kernel_header("binary_ops.h")
        return binary and mx.fast.metal_kernel(
            name = "unsloth_gated_delta_decode_step",
            input_names = ["conv_state", "qkv", "conv_weight", "a", "b", "A_log", "dt_bias", "z", "norm_weight",
                           "q_scale", "k_scale", "qk_eps", "norm_eps", "state_in"],
            output_names = ["window", "y", "state_out"], header = header + binary,
            compile_options = {"math_mode": "safe"}, source = _DECODE_STEP_SOURCE,
        ) or None
    except (AttributeError, TypeError):
        return None


@functools.lru_cache(maxsize = 64)
def _decode_step_scalars(head_dim, dtype, qk_eps, eps):
    # `inv_scale * x` converts the Python scale to x's dtype; going through the same multiply keeps its rounding.
    inv_scale, one = head_dim ** -0.5, mx.ones((1,), dtype)
    scalars = ((inv_scale ** 2) * one, inv_scale * one, mx.array([qk_eps], mx.float32), mx.array([eps], mx.float32))
    mx.eval(*scalars)
    return scalars


def _decode_step(conv_state, qkv, weight, a, b, A_log, dt_bias, z, norm_weight, qk_eps, eps, state, key_heads,
                 l2 = False, sigmoid = False):
    B, value_heads, Dv, Dk = state.shape
    dtype = qkv.dtype
    q_scale, k_scale, qk_norm_eps, norm_eps = _decode_step_scalars(Dk, dtype, qk_eps, eps)
    if l2:
        q_scale = k_scale
    return _decode_step_kernel()(
        inputs = [conv_state, qkv, weight, a, b, A_log, dt_bias, z, norm_weight, q_scale, k_scale, qk_norm_eps,
                  norm_eps, state],
        template = [("T", dtype), ("PT", a.dtype if a.dtype == dt_bias.dtype else mx.float32), ("K", weight.shape[0]),
                    ("Hk", key_heads), ("Hv", value_heads), ("Dk", Dk), ("Dv", Dv), ("TY", _DECODE_STEP_ROWS),
                    ("QK_L2", l2), ("SIGMOID_GATE", sigmoid)],
        grid = (32, _DECODE_STEP_ROWS, B * value_heads), threadgroup = (32, _DECODE_STEP_ROWS, 1),
        output_shapes = [(B, weight.shape[0], qkv.shape[-1]), (B, 1, value_heads, Dv), state.shape],
        output_dtypes = [dtype, dtype, state.dtype],
    )


# The `_normalize_qk` bodies the decode step mirrors, by the RMSNorm epsilon each uses for a head width.
_NORMALIZE_QK_EPS = {"8f16e229aec08b7a": lambda width: 1e-6, "f23945a25dd3df5f": lambda width: 1e-6 / width}
# Bodies the decode step mirrors. `gated_delta_kernel` is left out: the packed scope rebinds it, and its
# single-token route is the generic kernel whose arithmetic `_make_gated_delta_kernel` pins.
_DECODE_STEP_CONTRACT = {
    "mlx_vlm.models.qwen3_5.language": {
        "Qwen3_5GatedDeltaNet.__call__": "f8deff65c803d4da",
        "Qwen3_5GatedDeltaNet._normalize_qk": tuple(_NORMALIZE_QK_EPS),
        "Qwen3_5GatedDeltaNet._project_gates": "817d9767396ec3f8",
        "Qwen3_5RMSNormGated.__call__": "7c0c74be3b59d596",
        "_precise_swiglu": "d5cc9afa38657b66",
        "_qwen3_5_advance_lengths_info": "67db74645bc98ea9",
    },
    "mlx_vlm.models.qwen3_5.gated_delta": {
        "_compute_g_beta": "1185629ef7a77fba", "compute_g": "837fdb794c06f7f5",
        "_make_gated_delta_kernel": "d3141d83bfd26d47",
    },
    "mlx_vlm.models.cache": {"ArraysCache.update_window": "5580299b90d3a0b1",
                             "ArraysCache.update_recurrent": "c181bba469444c22"},
    "mlx.nn": {"silu": "78867fdb7e42731c", "softplus": "4d48a9bee57aeadd"},
}
_DECODE_STEP_UPDATE = "dc29a058a40f2dce"
_DECODE_STEP_METHODS = ("_causal_conv1d_decode", "_normalize_qk")  # the kernel replaces their calls
_DECODE_STEP_VERDICTS = {}


def _decode_step_contract(base):
    """The functions the decode step of `base` calls, when it decodes through the pinned bodies, else None."""
    language, source = (sys.modules.get(f"mlx_vlm.models.qwen3_5.{name}") for name in ("language", "gated_delta"))
    cache = sys.modules.get("mlx_vlm.models.cache")
    if language is None or source is None or cache is None or os.environ.get("UNSLOTH_MLX_FUSED_GDN_DECODE") == "0":
        return None
    layer = language.Qwen3_5GatedDeltaNet
    # mlx-vlm below 0.6.17 has no _normalize_qk and below 0.7.1 no _project_gates.
    if any(getattr(layer, name, None) is None or getattr(base, name, None) is not getattr(layer, name)
           for name in ("__call__", "_normalize_qk", "_project_gates", "_causal_conv1d_decode")):
        return None
    if language.ArraysCache is not cache.ArraysCache or "gated_delta_update" not in vars(language):
        return None
    if _resolved_bindings(_DECODE_STEP_CONTRACT) is None:
        return None
    # Unsloth's training wrapper hands inference calls, which carry a state, to the update it replaced.
    bound = update = vars(language)["gated_delta_update"]
    if getattr(source, "_unsloth_gated_delta_patched", False) and update is source.gated_delta_update:
        update = source._unsloth_gated_delta_original
    try:
        if _ast_fingerprint(update) != _DECODE_STEP_UPDATE or update.__globals__ is not vars(source):
            return None
    except (OSError, TypeError, SyntaxError, AttributeError):
        return None
    return (language, bound, update, cache.ArraysCache.update_window, cache.ArraysCache.update_recurrent,
            language._qwen3_5_advance_lengths_info, language.Qwen3_5RMSNormGated.__call__,
            _NORMALIZE_QK_EPS[_ast_fingerprint(layer._normalize_qk)])


def _decode_step_route(language, bound, update, update_window, update_recurrent, advance_lengths, norm_call,
                       qk_eps):
    bindings = _resolved_bindings(_DECODE_STEP_CONTRACT)  # this resolution's, not a later one's
    if bindings is None:
        return None
    bindings.append((vars(language), "gated_delta_update", bound))

    def decode_step(self, inputs, mask = None, cache = None):
        """The layer's output for one decode token on the fused kernel, or None where the native call decides."""
        if (mask is not None or cache is None or inputs.ndim != 3 or inputs.shape[1] != 1
                or getattr(type(cache), "update_window", None) is not update_window
                or getattr(type(cache), "update_recurrent", None) is not update_recurrent
                or any(name in getattr(cache, "__dict__", ()) for name in ("update_window", "update_recurrent"))
                or type(self.norm).__call__ is not norm_call or not _bindings_intact(bindings)):
            return None
        B, K, Dk, Dv = inputs.shape[0], self.conv_kernel_size, self.head_k_dim, self.head_v_dim
        conv_state, state = cache[0], cache[1]
        if (conv_state is None or state is None or B == 0 or Dk != 128 or Dv != 128 or not 2 <= K <= 8
                or self.num_v_heads % self.num_k_heads or any(name in vars(self) for name in _DECODE_STEP_METHODS)
                or conv_state.shape != (B, K - 1, self.conv_dim) or conv_state.dtype not in (mx.bfloat16, mx.float16)
                or state.shape != (B, self.num_v_heads, Dv, Dk) or state.dtype != mx.float32
                or self.conv1d.weight.dtype not in (mx.bfloat16, mx.float16)
                or self.norm.weight.dtype != conv_state.dtype or self.norm.weight.shape != (Dv,)
                or self.A_log.shape != (self.num_v_heads,) or self.dt_bias.shape != self.A_log.shape
                or any(t.dtype not in (mx.float32, mx.bfloat16, mx.float16) for t in (self.A_log, self.dt_bias))):
            return None
        dtype = conv_state.dtype
        verdict_key = (self.num_k_heads, self.num_v_heads, K, dtype, self.A_log.dtype, self.dt_bias.dtype)
        verdict = _DECODE_STEP_VERDICTS.get(verdict_key)
        if verdict is False:
            return None
        mixed_qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs)
        b, a = self._project_gates(inputs)
        # Past the projections the stock branch finishes whatever the kernel cannot take, so none runs twice.
        fits = (all(t.dtype == dtype for t in (mixed_qkv, z, a, b)) and mixed_qkv.shape == (B, 1, self.conv_dim)
                and z.shape == (B, 1, self.value_dim) and a.shape == (B, 1, self.num_v_heads) and b.shape == a.shape)
        z = z.reshape(B, 1, -1, Dv)
        if fits:
            weight = self._unsloth_decode_conv_weight(None)
            cached = self.__dict__.get("_unsloth_decode_step_weight")
            if cached is None or cached[0] is not weight:
                cached = (weight, mx.contiguous(weight))
                mx.eval(cached[1])
                self.__dict__["_unsloth_decode_step_weight"] = cached
            fused = lambda: _decode_step(conv_state, mixed_qkv, cached[1], a, b, self.A_log, self.dt_bias, z,
                                         self.norm.weight, qk_eps(Dk), self.norm.eps, state, self.num_k_heads)
        if fits and verdict:
            window, out, new_state = fused()
        else:
            window = mx.concatenate([conv_state, mixed_qkv], axis = 1)
            conv_out = nn.silu(self._causal_conv1d_decode(window))
            q, k, v = [t.reshape(B, 1, h, d) for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads], [Dk, Dk, Dv])]
            q, k = self._normalize_qk(q, k)
            out, new_state = update(q, k, v, a, b, self.A_log, self.dt_bias, state = state, use_kernel = True)
            out = self.norm(out, z)
            if fits and verdict is None:
                _staged_ready()
                try:
                    verdict = _settled(all(bool(mx.array_equal(x.view(mx.uint8), y.view(mx.uint8)).item())
                                           for x, y in zip(fused(), (window, out, new_state))))
                except (RuntimeError, ValueError) as error:
                    _unless_failed_buffer(error)
                    verdict = None  # inside a function transformation, which cannot evaluate; checked later
                else:
                    _DECODE_STEP_VERDICTS[verdict_key] = verdict
                    if not verdict:
                        logger.warning("the fused gated-delta decode step differs from the native layer for %d key "
                                       "heads, %d value heads, a %d-tap convolution and %s inputs; the native "
                                       "layer stays in use", *verdict_key[:4])
        cache.update_window(0, window, K - 1, lengths = cache.lengths)
        cache.update_recurrent(1, 1, lambda initial, steps: (out, new_state))
        if hasattr(cache, "advance"):
            cache.advance(1)
            advance_lengths(cache, 1)
        return self.out_proj(out.reshape(B, 1, -1))

    return decode_step


@functools.cache
def _fused_decode_conv_class(base, call, prepare, conv, silu, step = None):
    bindings = _resolved_bindings(_CONV_SILU_CONTRACT) or []  # this resolution's, not a later one's
    outer, inner = copy.deepcopy(_function_ast(call)), copy.deepcopy(_function_ast(prepare))
    start, index, before = _decode_conv_sites(outer)
    guard = " and ".join(f"not ({_source_expression(test)})" for test in before) or "True"
    outer.body[start] = ast.parse(
        f"conv_input, _unsloth_qkv = self._unsloth_decode_conv(conv_state, mixed_qkv, S, {guard})").body[0]
    outer.body[index] = ast.If(test = ast.parse("_unsloth_qkv is None", mode = "eval").body,
                               body = [outer.body[index]], orelse = [])

    class Rewrite(ast.NodeTransformer):
        def visit_Call(self, node):
            if _source_expression(node) == _SPLIT:
                return ast.IfExp(test = ast.parse("_unsloth_qkv is not None", mode = "eval").body,
                                 body = ast.Name(id = "_unsloth_qkv", ctx = ast.Load()), orelse = node)
            return self.generic_visit(node)

    outer = Rewrite().visit(outer)
    conv_name = inner.body[-1].value.func.id
    inner.body[-1] = ast.Return(value = ast.Name(id = "weight", ctx = ast.Load()))
    inner.name = "_unsloth_decode_conv_weight"
    adapted_call = _function_from_ast(call, outer)

    def decode_conv(self, state, x, rows, eligible):
        if (eligible and rows == 1 and x.ndim == 3 and state.ndim == 3 and x.shape[1] == 1
                and state.shape[0] == x.shape[0] > 0 and state.shape[2] == x.shape[2]
                and state.shape[1] + 1 == self.conv_kernel_size
                and self.conv1d.weight.dtype in (mx.bfloat16, mx.float16)
                and x.dtype in (mx.bfloat16, mx.float16) and state.dtype == x.dtype):
            weight = self._unsloth_decode_conv_weight(None)
            if (weight.dtype == mx.float32 and weight.shape == (state.shape[1] + 1, x.shape[2])
                    and 2 <= weight.shape[0] <= 8 and 0 < 2 * self.key_dim < x.shape[2]):
                window, q, k, v = _decode_conv(state, x, weight, self.key_dim)
                return window, (q, k, v)
        return mx.concatenate([state, x], axis = 1), None

    decode_step = step and _decode_step_route(*step)

    def fused_call(self, *args, **kwargs):
        if (self.training or prepare.__globals__.get(conv_name) is not conv
                or not _verify_bindings_intact(bindings)):
            return call(self, *args, **kwargs)
        if decode_step is not None and (out := decode_step(self, *args, **kwargs)) is not None:
            return out
        return adapted_call(self, *args, **kwargs)

    return type(f"_FusedDecodeConv{base.__name__}", (base,), {
        "__call__": fused_call,
        "_unsloth_decode_conv_weight": _function_from_ast(prepare, inner),
        "_unsloth_decode_conv": decode_conv,
    })


@contextmanager
def fused_decode_conv_silu(model, *, _modules = None):
    """Fuse the recurrent decode conv window, convolution, SiLU and q/k/v split into one launch during serialized inference.

    mlx-vlm's Qwen3.5 layer runs its whole single-token step, through the gated RMSNorm, in that launch instead,
    once its first step of each head layout and dtype matched the native layer bit for bit;
    `UNSLOTH_MLX_FUSED_GDN_DECODE=0` keeps it on the convolution-only launch.
    Prefill, unsupported convolution shapes, and training keep their native paths.
    Instance classes are restored when the context exits, including on cancellation.
    """
    changed = []
    specs = {}
    try:
        modules = _fusion_modules(model, _modules)
        if not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None):
            for _, module in modules:
                base = type(module)
                # mlx's nn.Module subclasses dict, and the membership tests below read
                # the instance's own entries. Generation enters this scope for whatever
                # named_modules() yields, including the plain stand-ins the generate
                # tests pass, so anything that is not a Module is simply not a candidate.
                # Type first: a stand-in need not carry `training` either, and reading
                # it before the check raises out of generation instead of skipping.
                if not isinstance(module, dict) or module.training:
                    continue
                if "_causal_conv1d_decode" in module or "__call__" in module:
                    continue
                if hasattr(base, "_unsloth_decode_conv"):
                    # Already fused by another scope. Count this one as an owner too,
                    # so that scope's exit cannot unfuse a module this scope still
                    # holds; only the last owner restores. Generation enters this
                    # alongside fused_moe_gate_up, and Studio enters it again per
                    # request, so overlapping ownership is the normal case.
                    if getattr(module, "_unsloth_decode_scopes", 0):
                        module._unsloth_decode_scopes += 1
                        changed.append(module)
                    continue
                if base not in specs:
                    contract = _decode_conv_contract(base)
                    step = contract and _decode_step_kernel() and _decode_step_contract(base)
                    specs[base] = contract and (*contract, step or None)
                contract = specs[base]
                if contract is None or _decode_conv_kernel() is None:
                    continue
                patched = _fused_decode_conv_class(base, *contract)
                module.__class__ = patched
                module._unsloth_decode_native = base
                module._unsloth_decode_patched = patched
                module._unsloth_decode_scopes = 1
                changed.append(module)
        yield model
    finally:
        for module in reversed(changed):
            scopes = getattr(module, "_unsloth_decode_scopes", 0)
            if scopes > 1:
                module._unsloth_decode_scopes = scopes - 1
                continue
            if type(module) is getattr(module, "_unsloth_decode_patched", None):
                module.__class__ = module._unsloth_decode_native
            for name in ("_unsloth_decode_scopes", "_unsloth_decode_native",
                         "_unsloth_decode_patched", "_unsloth_decode_step_weight"):
                module.__dict__.pop(name, None)


# The generic kernel builder is pinned because the packed kernel repeats its arithmetic.
_GATED_DELTA_BODIES = {"gated_delta_kernel": "84cd89879cc05264", "_make_gated_delta_kernel": "d3141d83bfd26d47",
                       "_gated_delta_kernel": None}
_GATED_DELTA_CONTRACT = {"mlx_vlm.models.qwen3_5.gated_delta": _GATED_DELTA_BODIES,
                         "mlx_lm.models.gated_delta": _GATED_DELTA_BODIES}
_GATED_DELTA_LOCK = RLock()
_GATED_DELTA_SCOPES = {}
_GATED_DELTA_VERDICTS = {}


@functools.cache
def _packed_gated_delta_kernel():
    # The layout and reduction order of mlx-lm's packed kernel (ml-explore/mlx-lm#1559): four lanes own
    # a value row and hold 32 state elements each, and the sums follow the tree simd_sum lowers to.
    try:
        if not mx.metal.is_available():
            return None
        return mx.fast.metal_kernel(
            name = "unsloth_gated_delta_packed",
            input_names = ["q", "k", "v", "g", "beta", "state_in", "T"], output_names = ["y", "state_out"],
            source = """
                constexpr int lanes_per_row = 4;
                constexpr int rows_per_simdgroup = 32 / lanes_per_row;
                constexpr int values_per_lane = Dk / lanes_per_row;
                constexpr int partials_per_lane = values_per_lane / 4;

                auto n = thread_position_in_grid.z;
                auto b_idx = n / Hv;
                auto hv_idx = n % Hv;
                auto hk_idx = hv_idx / (Hv / Hk);

                auto lane = thread_index_in_simdgroup;
                auto row_in_simdgroup = lane / lanes_per_row;
                auto lane_in_row = lane & (lanes_per_row - 1);
                auto dv_idx = thread_position_in_grid.y * rows_per_simdgroup + row_in_simdgroup;

                auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
                auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
                auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
                y += (b_idx * T * Hv + hv_idx) * Dv;
                auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
                auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

                float state[values_per_lane];
                for (int i = 0; i < values_per_lane; ++i) {
                    state[i] = static_cast<float>(i_state[i]);
                }

                auto g_ = g + b_idx * T * Hv;
                auto beta_ = beta + b_idx * T * Hv;

                for (int t = 0; t < T; ++t) {
                    float gt = static_cast<float>(g_[hv_idx]);

                    // Each 4-element chain is one lane's sequential accumulation in the generic kernel.
                    float part[partials_per_lane];
                    for (int pb = 0; pb < partials_per_lane; ++pb) {
                        float acc = 0.0f;
                        for (int i = 0; i < 4; ++i) {
                            int e = pb * 4 + i;
                            state[e] = state[e] * gt;
                            acc += state[e] * static_cast<float>(k_[e]);
                        }
                        part[pb] = acc;
                    }
                    // Butterfly levels xor 1, 2, 4 fall inside this lane; 8 and 16 are the row shuffles.
                    float kv_mem =
                        ((part[0] + part[1]) + (part[2] + part[3])) +
                        ((part[4] + part[5]) + (part[6] + part[7]));
                    kv_mem += simd_shuffle_xor(kv_mem, 1);
                    kv_mem += simd_shuffle_xor(kv_mem, 2);

                    auto delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);

                    for (int pb = 0; pb < partials_per_lane; ++pb) {
                        float acc = 0.0f;
                        for (int i = 0; i < 4; ++i) {
                            int e = pb * 4 + i;
                            state[e] = state[e] + static_cast<float>(k_[e]) * delta;
                            acc += state[e] * static_cast<float>(q_[e]);
                        }
                        part[pb] = acc;
                    }
                    float out =
                        ((part[0] + part[1]) + (part[2] + part[3])) +
                        ((part[4] + part[5]) + (part[6] + part[7]));
                    out += simd_shuffle_xor(out, 1);
                    out += simd_shuffle_xor(out, 2);
                    if (lane_in_row == 0) {
                        y[dv_idx] = static_cast<InT>(out);
                    }

                    q_ += Hk * Dk;
                    k_ += Hk * Dk;
                    v_ += Hv * Dv;
                    y += Hv * Dv;
                    g_ += Hv;
                    beta_ += Hv;
                }

                for (int i = 0; i < values_per_lane; ++i) {
                    o_state[i] = static_cast<StT>(state[i]);
                }
            """,
        )
    except (AttributeError, TypeError):
        return None


def _packed_gated_delta(q, k, v, g, beta, state):
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    return _packed_gated_delta_kernel()(
        inputs = [q, k, v, g, beta, state, T],
        template = [("InT", q.dtype), ("StT", state.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid = (32, Dv // 8, B * Hv), threadgroup = (32, 2, 1),
        output_shapes = [(B, T, Hv, Dv), state.shape], output_dtypes = [q.dtype, state.dtype],
    )


def _packed_gated_delta_route(native, bindings):
    def gated_delta_kernel(q, k, v, g, beta, state, mask = None):
        if (mask is not None or g.ndim != 3 or k.shape[1] < 2 or k.shape[3] != 128 or v.shape[3] % 8
                or g.dtype != mx.float32 or state.dtype != mx.float32 or not _bindings_intact(bindings)):
            return native(q, k, v, g, beta, state, mask)
        key = (k.shape[2], *v.shape[2:], q.dtype, k.dtype, v.dtype, beta.dtype)
        verdict = _GATED_DELTA_VERDICTS.get(key)
        if verdict:
            return _packed_gated_delta(q, k, v, g, beta, state)
        stock = native(q, k, v, g, beta, state, mask)
        if verdict is None:
            _staged_ready()
            try:
                verdict = _settled(all(bool(mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item())
                                       for a, b in zip(_packed_gated_delta(q, k, v, g, beta, state), stock)))
            except (RuntimeError, ValueError) as error:
                _unless_failed_buffer(error)
                return stock  # inside a function transformation, which cannot evaluate; checked later
            _GATED_DELTA_VERDICTS[key] = verdict
            if not verdict:
                logger.warning("the packed gated-delta kernel differs from the generic one for %d key heads, "
                               "%d value heads of width %d and %s inputs; the generic kernel stays in use",
                               *key[:4])
        return stock

    return gated_delta_kernel


def _gated_delta_sources(modules):
    """The pinned gated-delta modules whose `gated_delta_update` a layer of these modules calls."""
    updates = set()
    for cls in {type(module) for _, module in modules}:
        for base in cls.__mro__:
            update = getattr(sys.modules.get(base.__module__), "gated_delta_update", None)
            if update is not None:
                updates.add(id(update))
    return [name for name in _GATED_DELTA_CONTRACT
            if id(getattr(sys.modules.get(name), "gated_delta_update", None)) in updates]


@contextmanager
def fused_packed_gated_delta(model, *, _modules = None):
    """Run multi-token gated-delta calls on a packed kernel, bit-identical to the generic one.

    Each head layout and dtype is compared bit for bit on first use. `gated_delta_kernel` is rebound
    process-wide while any scope is open. `UNSLOTH_MLX_PACKED_GATED_DELTA=0` turns the route off.
    """
    entered = []
    try:
        with _GATED_DELTA_LOCK:
            if (os.environ.get("UNSLOTH_MLX_PACKED_GATED_DELTA", "1") != "0"
                    and not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None)
                    and _packed_gated_delta_kernel() is not None):
                for name in _gated_delta_sources(_fusion_modules(model, _modules)):
                    namespace = vars(sys.modules[name])
                    held = _GATED_DELTA_SCOPES.get(name)
                    if held is None:
                        if "_gated_delta_kernel_packed" in namespace:
                            continue
                        bindings = _resolved_bindings({name: _GATED_DELTA_BODIES})
                        if bindings is None:
                            continue
                        native = namespace["gated_delta_kernel"]
                        route = _packed_gated_delta_route(native, [b for b in bindings if b[2] is not native])
                        namespace["gated_delta_kernel"] = route
                        held = _GATED_DELTA_SCOPES[name] = [0, name, namespace, native, route]
                    held[0] += 1
                    entered.append(held)
        yield model
    finally:
        with _GATED_DELTA_LOCK:
            for held in entered:
                held[0] -= 1
                if not held[0]:
                    _, name, namespace, native, route = held
                    del _GATED_DELTA_SCOPES[name]
                    if namespace.get("gated_delta_kernel") is route:
                        namespace["gated_delta_kernel"] = native


# Qwen4-Exp prefill hyper-connection read, bit for bit with mlx-vlm: native reduction order, sigmoid table.
_QWEN4_PREFILL_CONTRACT = {
    "mlx_vlm.models.qwen4_exp.language": {
        "Qwen4ExpGatedResidual": None,
        "Qwen4ExpRMSNorm": None,
        "Qwen4ExpGatedResidual.__call__": "04cef0824dc1add0",
        "Qwen4ExpRMSNorm.__call__": "b47a270c1b0eade5",
        "_row_invariant_quantized_projection": "75dc4975ef847716",
    },
}
_QWEN4_PREFILL_CACHED = {"_qwen4_rms_norm": "4474fbab75e313c3", "_qwen4_hyper_pointwise": "5a6f9a76f981f7c0"}
_QWEN4_PREFILL_LOCK = RLock()
_QWEN4_PREFILL_VERDICTS = {}
_QWEN4_PREFILL_BINDINGS = [None]
# Below this many token rows MLX picks other reduction kernels; decode and verify widths stay native.
_QWEN4_PREFILL_MIN_ROWS = 32
_QWEN4_SAFE_MATH = {"math_mode": "safe"}


def _qwen4_bindings(contract):
    language = sys.modules.get("mlx_vlm.models.qwen4_exp.language")
    bindings = None if language is None else _resolved_bindings(contract)
    if bindings is None:
        return None
    for name, expected in _QWEN4_PREFILL_CACHED.items():
        cached = getattr(language, name, None)
        builder = getattr(cached, "__wrapped__", None)
        try:
            held = (hasattr(cached, "cache_info") and not hasattr(builder, "__wrapped__")
                    and _ast_fingerprint(builder) == expected)
        except (OSError, TypeError, SyntaxError, AttributeError):
            held = False
        if not held:
            if (language.__name__, name) not in _CONTRACT_MISSES:
                _CONTRACT_MISSES.add((language.__name__, name))
                logger.warning("%s.%s differs from the version the MLX fusions were written against; "
                               "the native method stays in use", language.__name__, name)
            return None
        bindings.append((vars(language), name, cached))
    return bindings


@functools.cache
def _qwen4_table(fn, dtype):
    return fn(mx.arange(1 << 16, dtype = mx.uint32).astype(mx.uint16).view(dtype))


@functools.cache
def _qwen4_scalar(value, dtype):
    return mx.array(value, dtype)


@functools.cache
def _qwen4_kernels():
    if not mx.metal.is_available():
        return None
    pragma = "#pragma clang fp contract(off) reassociate(off)\n"
    try:
        # MLX's simple row reduction: thread i sums 4i..4i+3 from +0, then simd_sum of threads and partials.
        norm = mx.fast.metal_kernel(
            name = "unsloth_qwen4_hc_norm", input_names = ["x", "w", "inv_n", "eps"], output_names = ["out"],
            compile_options = _QWEN4_SAFE_MATH, source = pragma + """
            const uint row = threadgroup_position_in_grid.x;
            const uint t = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint weights = (row % STREAMS) * G + t * 4;
            threadgroup float partial[32];
            float y[4];
            float total = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                y[i] = float(x[size_t(row) * G + t * 4 + i]);
                total = y[i] * y[i] + total;
            }
            total = simd_sum(total);
            if (sg == 0) partial[lane] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0) partial[sg] = total;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            total = simd_sum(partial[lane]);
            const float r = metal::precise::rsqrt(total * inv_n + eps);
            for (uint i = 0; i < 4; ++i) {
                const float gain = 1.0f + float(w[weights + i]);
                out[size_t(row) * G + t * 4 + i] = T((y[i] * r) * gain);
            }
            """)
        # Native small column reduction: each stream from +0 in stream order, times 1/n rounded to T.
        mix = mx.fast.metal_kernel(
            name = "unsloth_qwen4_hc_mix", input_names = ["up", "normed", "sigmoid", "inv_n"],
            output_names = ["out"], compile_options = _QWEN4_SAFE_MATH, source = pragma + """
            const uint i = thread_position_in_grid.x;
            const size_t base = size_t(i / G) * STREAMS * G + i % G;
            T total = T(0);
            for (uint h = 0; h < STREAMS; ++h) {
                const T gate = sigmoid[as_type<ushort>(up[base + h * G])];
                const T product = gate * normed[base + h * G];
                const T partial = product + T(0);
                total = h == 0 ? partial : T(partial + total);
            }
            out[i] = total * inv_n;
            """)
        return norm, mix
    except (AttributeError, TypeError, RuntimeError):
        return None


def _qwen4_rows(x):
    return x.size // x.shape[-1] if x.ndim and x.shape[-1] else 0


def _qwen4_hc_norm(x, weight, group, eps):
    streams = weight.size // group
    return _qwen4_kernels()[0](
        inputs = [x, weight, _qwen4_scalar(1.0 / group, mx.float32), _qwen4_scalar(eps, mx.float32)],
        template = [("T", x.dtype), ("G", group), ("STREAMS", streams)],
        grid = (x.size // 4, 1, 1), threadgroup = (group // 4, 1, 1),
        output_shapes = [x.shape], output_dtypes = [x.dtype])[0]


def _qwen4_hc_mix(up, normed, streams, group):
    return _qwen4_kernels()[1](
        inputs = [up, normed, _qwen4_table(mx.sigmoid, up.dtype), _qwen4_scalar(1.0 / streams, up.dtype)],
        template = [("T", up.dtype), ("STREAMS", streams), ("G", group)],
        grid = (up.size // streams, 1, 1), threadgroup = (256, 1, 1),
        output_shapes = [(*up.shape[:-1], group)], output_dtypes = [up.dtype])[0]


def _qwen4_verified(key, fused, native, what):
    """`fused()` once `key`'s first call matched `native()` bit for bit; that call and a failed key take `native()`."""
    verdict = _QWEN4_PREFILL_VERDICTS.get(key)
    if verdict:
        return fused()
    reference = native()
    if verdict is None:
        candidate = fused()
        outputs = [out if isinstance(out, tuple) else (out,) for out in (reference, candidate)]
        _staged_ready()
        try:
            verdict = _settled(len(outputs[0]) == len(outputs[1]) and all(
                a.dtype == b.dtype and a.shape == b.shape and mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
                for a, b in zip(*outputs)))
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            return reference  # inside a function transformation, which cannot evaluate; checked later
        _QWEN4_PREFILL_VERDICTS[key] = verdict
        if not verdict:
            logger.warning("the fused Qwen4-Exp %s differs from mlx-vlm's for %s; the native path stays in use",
                           what, key)
    return reference


def _qwen4_hc_eligible(language, module):
    norm, group, streams = module.hc_norm, module.hidden_size, module.hc_count
    # Kernels repeat MLX's one-pass row reduction (1024 < group <= 4096) and per-lane column sum (<= 8 streams).
    return (not module.training and type(norm).__call__ is language.Qwen4ExpRMSNorm.__call__ and 1 < streams <= 8
            and norm.group_size == group and 1024 < group <= 4096 and not group % 128
            and norm.weight.shape == (group * streams,))


def _qwen4_hc_read(module, x, native):
    group, streams = module.hidden_size, module.hc_count
    if (x.ndim != 3 or _qwen4_rows(x) < _QWEN4_PREFILL_MIN_ROWS or x.dtype not in _HALF
            or x.shape[-1] != group * streams):
        return native(module, x)
    language, norm = sys.modules["mlx_vlm.models.qwen4_exp.language"], module.hc_norm
    combine = "block_inject_weight" in module

    def fused():
        normed = _qwen4_hc_norm(x, norm.weight, group, norm.eps)
        activate, mix_streams, injection_gate = language._qwen4_hyper_pointwise(streams, group)
        up = module.input_mix_weight_up(activate(module.input_mix_weight_down(normed)))
        # The table is indexed by the 16-bit gate and the kernel does not broadcast.
        mixed = (_qwen4_hc_mix(up, normed, streams, group) if up.dtype == normed.dtype and up.shape == normed.shape
                 else mix_streams(up, normed))
        if not combine:
            return mixed
        injection = language._row_invariant_quantized_projection(module.block_inject_weight, normed)
        return mixed, x, injection_gate(injection)

    key = ("hyper-connection read", streams, group, x.dtype, norm.weight.dtype, combine)
    return _qwen4_verified(key, fused, lambda: native(module, x), "hyper-connection read")


@functools.cache
def _qwen4_prefill_class(base):
    def call(self, hyper_input):
        return _qwen4_hc_read(self, hyper_input, base.__call__)
    return type(f"_Qwen4Prefill{base.__name__}", (base,), {"__call__": call, "_unsloth_qwen4_prefill_native": base})


@contextmanager
def fused_qwen4_prefill(model, *, _modules = None):
    """Run Qwen4-Exp prefill's hyper-connection reads (norm and stream mix) as fused kernels.

    Calls of 32 or more token rows take kernels bit-identical to mlx-vlm, each layout and dtype compared on
    its first use; decode, verify, training and any drifted mlx-vlm body keep the native calls. Eligibility is
    settled when the scope opens. `UNSLOTH_MLX_QWEN4_PREFILL=0` turns the route off.
    """
    changed = []
    try:
        with _QWEN4_PREFILL_LOCK:
            language = sys.modules.get("mlx_vlm.models.qwen4_exp.language")
            if (language is not None and os.environ.get("UNSLOTH_MLX_QWEN4_PREFILL", "1") != "0"
                    and not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None)
                    and mx.default_device() == mx.gpu and _qwen4_kernels() is not None):
                if _QWEN4_PREFILL_BINDINGS[0] is None or not _bindings_intact(_QWEN4_PREFILL_BINDINGS[0]):
                    _QWEN4_PREFILL_BINDINGS[0] = _qwen4_bindings(_QWEN4_PREFILL_CONTRACT)
                seen = set()
                for _, module in _fusion_modules(model, _modules) if _QWEN4_PREFILL_BINDINGS[0] is not None else ():
                    if id(module) in seen or not isinstance(module, language.Qwen4ExpGatedResidual):
                        continue
                    seen.add(id(module))
                    if module.__dict__.get("_unsloth_qwen4_prefill_scopes"):
                        module._unsloth_qwen4_prefill_scopes += 1
                        changed.append(module)
                        continue
                    if (type(module).__call__ is not language.Qwen4ExpGatedResidual.__call__
                            or not _qwen4_hc_eligible(language, module)):
                        continue
                    module.__class__ = _qwen4_prefill_class(type(module))
                    module._unsloth_qwen4_prefill_scopes = 1
                    changed.append(module)
        yield model
    finally:
        with _QWEN4_PREFILL_LOCK:
            for module in reversed(changed):
                module._unsloth_qwen4_prefill_scopes -= 1
                if not module._unsloth_qwen4_prefill_scopes:
                    native = getattr(type(module), "_unsloth_qwen4_prefill_native", None)
                    if native is not None:
                        module.__class__ = native
                    module.__dict__.pop("_unsloth_qwen4_prefill_scopes", None)


# Qwen4-Exp decode: the batch-invariant forward's hyper-connection read, built from
# MLX's qmv_fast and qmv bodies (mlx/backend/metal/kernels/quantized.h, Copyright © 2023-2024 Apple Inc., MIT).
_QWEN4_DECODE_CONTRACT = {
    "mlx_vlm.models.qwen4_exp.language": {
        "Qwen4ExpBatchInvariantForward": None,
        "Qwen3_5BatchInvariantForward": None,
        "Qwen4ExpGatedResidual": None,
        "Qwen4ExpRMSNorm": None,
        "Qwen4ExpBatchInvariantForward._hyper_connection": "0b22ede797c90e60",
        "Qwen4ExpBatchInvariantForward._inject": "e05cbb2d38af4834",
        "_qwen4_inject": "c10145b754c19ce1",
        "Qwen4ExpRMSNorm.__call__": "b47a270c1b0eade5",
    },
    "mlx_vlm.models.qwen3_5.speculative_verifier": {
        "Qwen3_5BatchInvariantForward._linear": "6e38296bd3f89d5a",
        "_target_verify_linear": "190517e318ba4d7b",
    },
    # 0.7.9 also admits ScaledQuantizedLinear blocks; a one-row call still takes the layer.
    "mlx_vlm.speculative.ops.linear": {"_use_target_verify_dense": ("29df386e9a7b137a", "7e630b199d5cdb4c")},
    "mlx.nn.layers.quantized": {"QuantizedLinear.__call__": "ca5cafb6d038d955"},
    "mlx.nn": {"QuantizedLinear": None},
}
_QWEN4_DECODE_LOCK = RLock()
_QWEN4_DECODE_BINDINGS = [None]
_QWEN4_DECODE_SIMDGROUPS = (16, 10, 8, 5, 4, 2, 1)
# The `QuantizedLinear` calls zoo's own scopes install that leave a one-row call on the stock quantized matmul.
_ONE_ROW_STOCK_CALLS = set()


@functools.cache
def _qwen4_decode_kernels():
    if not mx.metal.is_available():
        return None
    pragma = "#pragma clang fp contract(off) reassociate(off)\n"
    try:
        seen = set()
        _inline("mlx/backend/metal/kernels/utils.h", seen)   # already in metal_kernel's preamble
        quantized = _inline("mlx/backend/metal/kernels/quantized.h", seen, "get_pack_factor", "dequantize")
        signature = "template <typename T, typename U, int values_per_thread, int bits>\ninline U "
        load = quantized[quantized.index(signature + "load_vector("):quantized.index(signature + "load_vector_safe(")]
        load_tg = load.replace("load_vector(const device T* x", "load_vector_tg(const threadgroup T* x")
        if load_tg == load:
            return None
        # Norm in MLX's row reduction order (a simdgroup per 128 values), kept in threadgroup memory for qmv_fast; each
        # grid row (y) is one token row, read as its own one-row call. FOLD reads `x + branch * weights` (the residual
        # inject before this read) in mlx-vlm's two rounded ops and writes it out; INJECT adds a last threadgroup for
        # the inject projection (MLX's qmv_fast with partial rows) and gate.
        norm_down = mx.fast.metal_kernel(
            name = "unsloth_qwen4_decode_norm_down",
            input_names = ["x", "branch", "weights", "w", "inv_n", "eps", "wd", "sd", "bd", "activate", "w_inject",
                           "s_inject", "b_inject", "gate"],
            output_names = ["normed", "act", "inj", "hidden"],
            header = quantized + load_tg, compile_options = _QWEN4_SAFE_MATH, source = pragma + """
            #define INPUT(e) (FOLD ? T(x[e] + T(branch[(e) % G] * weights[(e) / G])) : x[e])
            const uint token = threadgroup_position_in_grid.y;
            x += token * STREAMS * G;
            normed += token * STREAMS * G;
            act += token * LR;
            if (FOLD) {
                branch += token * G;
                weights += token * STREAMS;
                hidden += token * STREAMS * G;
            }
            if (INJECT) inj += token * STREAMS;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tile = threadgroup_position_in_grid.x;
            const uint t = sg * 32 + lane;
            constexpr uint THREADS = NSG * 32;
            constexpr uint CHUNKS = G / 128;
            threadgroup T normed_tg[STREAMS * G];
            threadgroup float partial[STREAMS][32];
            threadgroup float inverse[STREAMS];
            for (uint i = t; i < STREAMS * 32; i += THREADS) partial[i / 32][i % 32] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = sg; c < STREAMS * CHUNKS; c += NSG) {
                const uint g = c / CHUNKS, v = c % CHUNKS;
                float total = 0.0f;
                for (uint i = 0; i < 4; ++i) {
                    const float y = float(INPUT(g * G + (v * 32 + lane) * 4 + i));
                    total = y * y + total;
                }
                total = simd_sum(total);
                if (lane == 0) partial[g][v] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                for (uint g = 0; g < STREAMS; ++g) {
                    const float total = simd_sum(partial[g][lane]);
                    if (lane == 0) inverse[g] = metal::precise::rsqrt(total * inv_n + eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint span = (STREAMS * G + threadgroups_per_grid.x - 1) / threadgroups_per_grid.x;
            for (uint e = t; e < STREAMS * G; e += THREADS) {
                const T input = INPUT(e);
                const T value = T((float(input) * inverse[e / G]) * (1.0f + float(w[e])));
                normed_tg[e] = value;
                if (e / span == tile) {
                    normed[e] = value;
                    if (FOLD) hidden[e] = input;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (INJECT && tile == threadgroups_per_grid.x - 1) {
                if (sg != 0) return;
                constexpr int pack_factor = get_pack_factor<IBITS, 32>();
                constexpr int bytes_per_pack = get_bytes_per_pack<IBITS, 32>();
                constexpr int packs = IBITS == 2 ? 1 : 2;
                constexpr int values_per_thread = pack_factor * packs;
                constexpr int block_size = values_per_thread * 32;
                constexpr int scale_step_per_thread = IGS / values_per_thread;
                constexpr int in_vec_size = STREAMS * G;
                constexpr int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
                constexpr int in_vec_size_g = in_vec_size / IGS;
                thread float x_thread[values_per_thread];
                thread float result[STREAMS] = {0};
                const device uint8_t* ws = (const device uint8_t*)w_inject + lane * packs * bytes_per_pack;
                const device T* sc = s_inject + lane / scale_step_per_thread;
                const device T* bs = b_inject + lane / scale_step_per_thread;
                const threadgroup T* xp = normed_tg + lane * values_per_thread;
                for (int k = 0; k < in_vec_size; k += block_size) {
                    float sum = load_vector_tg<T, float, values_per_thread, IBITS>(xp, x_thread);
                    for (int r = 0; r < STREAMS; r++) {
                        auto wl = (const device uint8_t*)(ws + r * in_vec_size_w);
                        result[r] += qdot<float, values_per_thread, IBITS>(
                            wl, x_thread, float(sc[r * in_vec_size_g]), float(bs[r * in_vec_size_g]), sum);
                    }
                    ws += block_size * bytes_per_pack / pack_factor;
                    sc += block_size / IGS;
                    bs += block_size / IGS;
                    xp += block_size;
                }
                for (int r = 0; r < STREAMS; r++) {
                    result[r] = simd_sum(result[r]);
                    if (lane == 0) inj[r] = gate[as_type<ushort>(static_cast<T>(result[r]))];
                }
                return;
            }

            constexpr int results = 4;
            constexpr int pack_factor = get_pack_factor<BITS, 32>();
            constexpr int bytes_per_pack = get_bytes_per_pack<BITS, 32>();
            constexpr int packs = BITS == 2 ? 1 : 2;
            constexpr int values_per_thread = pack_factor * packs;
            constexpr int block_size = values_per_thread * 32;
            constexpr int scale_step_per_thread = GS / values_per_thread;
            constexpr int in_vec_size = STREAMS * G;
            constexpr int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
            constexpr int in_vec_size_g = in_vec_size / GS;
            thread float x_thread[values_per_thread];
            thread float result[results] = {0};
            const int out_row = tile * (NSG * results) + sg * results;
            const device uint8_t* ws = (const device uint8_t*)wd + out_row * in_vec_size_w + lane * packs * bytes_per_pack;
            const device T* sc = sd + out_row * in_vec_size_g + lane / scale_step_per_thread;
            const device T* bi = bd + out_row * in_vec_size_g + lane / scale_step_per_thread;
            const threadgroup T* xp = normed_tg + lane * values_per_thread;
            for (int k = 0; k < in_vec_size; k += block_size) {
                float sum = load_vector_tg<T, float, values_per_thread, BITS>(xp, x_thread);
                for (int r = 0; r < results; r++) {
                    auto wl = (const device uint8_t*)(ws + r * in_vec_size_w);
                    result[r] += qdot<float, values_per_thread, BITS>(
                        wl, x_thread, float(sc[r * in_vec_size_g]), float(bi[r * in_vec_size_g]), sum);
                }
                ws += block_size * bytes_per_pack / pack_factor;
                sc += block_size / GS;
                bi += block_size / GS;
                xp += block_size;
            }
            for (int r = 0; r < results; r++) {
                result[r] = simd_sum(result[r]);
                if (lane == 0) act[out_row + r] = activate[as_type<ushort>(static_cast<T>(result[r]))];
            }
            """)
        up_mix = mx.fast.metal_kernel(
            name = "unsloth_qwen4_decode_up_mix", input_names = ["act", "normed", "wu", "su", "bu", "sigmoid", "inv_n"],
            output_names = ["out"], header = quantized, compile_options = _QWEN4_SAFE_MATH, source = pragma + """
            const uint token = threadgroup_position_in_grid.y;
            act += token * K;
            normed += token * STREAMS * G;
            out += token * G;
            const uint lane = thread_index_in_simdgroup;
            const uint h = simdgroup_index_in_threadgroup;
            const uint i0 = threadgroup_position_in_grid.x * 4;
            threadgroup T up[STREAMS][4];
            constexpr int results = 4;
            constexpr int pack_factor = get_pack_factor<BITS, 32>();
            constexpr int bytes_per_pack = get_bytes_per_pack<BITS, 32>();
            constexpr int packs = FAST && BITS > 2 ? 2 : 1;   // qmv_fast's two packs per thread for a whole-block K
            constexpr int values_per_thread = pack_factor * packs;
            constexpr int block_size = values_per_thread * 32;
            constexpr int scale_step_per_thread = GS / values_per_thread;
            constexpr int in_vec_size_w = K * bytes_per_pack / pack_factor;
            constexpr int in_vec_size_g = K / GS;
            thread float x_thread[values_per_thread];
            thread float result[results] = {0};
            const int out_row = h * G + i0;
            const device uint8_t* ws = (const device uint8_t*)wu + out_row * in_vec_size_w + lane * packs * bytes_per_pack;
            const device T* sc = su + out_row * in_vec_size_g + lane / scale_step_per_thread;
            const device T* bi = bu + out_row * in_vec_size_g + lane / scale_step_per_thread;
            const device T* xp = act + lane * values_per_thread;
            int k = 0;
            for (; k < (FAST ? K : K - block_size); k += block_size) {
                float sum = load_vector<T, float, values_per_thread, BITS>(xp, x_thread);
                for (int r = 0; r < results; r++) {
                    auto wl = (const device uint8_t*)(ws + r * in_vec_size_w);
                    result[r] += qdot<float, values_per_thread, BITS>(
                        wl, x_thread, float(sc[r * in_vec_size_g]), float(bi[r * in_vec_size_g]), sum);
                }
                ws += block_size * bytes_per_pack / pack_factor;
                sc += block_size / GS;
                bi += block_size / GS;
                xp += block_size;
            }
            const int remaining = clamp(static_cast<int>(K - k - lane * values_per_thread), 0, values_per_thread);
            if (remaining > 0) {
                float sum = load_vector_safe<T, float, values_per_thread, BITS>(xp, x_thread, remaining);
                for (int r = 0; r < results; r++) {
                    auto wl = (const device uint8_t*)(ws + r * in_vec_size_w);
                    result[r] += qdot_safe<float, values_per_thread, BITS>(
                        wl, x_thread, float(sc[r * in_vec_size_g]), float(bi[r * in_vec_size_g]), sum, remaining);
                }
            }
            for (int r = 0; r < results; r++) {
                result[r] = simd_sum(result[r]);
                if (lane == 0) up[h][r] = static_cast<T>(result[r]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (h == 0 && lane < 4) {
                T total = T(0);
                for (uint s = 0; s < STREAMS; ++s) {
                    const T gate = sigmoid[as_type<ushort>(up[s][lane])];
                    const T product = gate * normed[s * G + i0 + lane];
                    const T partial = product + T(0);
                    total = s == 0 ? partial : T(partial + total);
                }
                out[i0 + lane] = total * inv_n;
            }
            """)
        return norm_down, up_mix
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None


def _qwen4_qmv(linear, fast):
    """Whether MLX runs `linear` on one row as the qmv body the decode kernels repeat (qmv_fast if `fast`)."""
    # The kernels bypass the layer's call, so it must be one whose one-row result is the stock one.
    call = type(linear).__call__
    if call is not nn.QuantizedLinear.__call__ and call not in _ONE_ROW_STOCK_CALLS:
        return False
    if (linear.mode != "affine" or linear.bits not in (2, 3, 4, 5, 6, 8) or linear.group_size not in (32, 64, 128)
            or "bias" in linear or linear.scales.dtype not in _HALF or linear.biases.dtype != linear.scales.dtype):
        return False
    N, K = linear.weight.shape[0], linear.weight.shape[1] * 32 // linear.bits
    if linear.weight.shape[1] * 32 != K * linear.bits or K % linear.group_size:
        return False
    aligned = K % (_values_per_thread("affine", linear.bits) * 32) == 0
    # MLX takes qmv_fast for aligned K, qmv_quad for K of 64 or 128; this route also needs whole 8-row tiles.
    return N % 8 == 0 and (aligned if fast else not aligned and K not in (64, 128))


class _Qwen4DecodePlan(NamedTuple):
    dtype: object
    width: int
    key: tuple
    launch: Callable
    fold: bool
    streams: int
    bounded: Callable | None = None


def _qwen4_inject_qmv(linear, streams, width, dtype):
    """Whether MLX runs `linear` on one row as the qmv_fast body (partial rows) the read's inject tile repeats."""
    call = type(linear).__call__
    if call is not nn.QuantizedLinear.__call__ and call not in _ONE_ROW_STOCK_CALLS:
        return False
    # MLX 0.32.5 takes qmv_fast for K in whole fast blocks whatever N is.
    return (linear.mode == "affine" and linear.bits in (2, 3, 4, 5, 6, 8) and "bias" not in linear
            and linear.scales.dtype == dtype and linear.biases.dtype == dtype
            and width * linear.bits % 32 == 0 and linear.weight.shape == (streams, width * linear.bits // 32)
            and streams < 8 and linear.group_size in (32, 64, 128) and width % linear.group_size == 0
            and width % (_values_per_thread("affine", linear.bits) * 32) == 0
            and mx.__version__ == "0.32.5")


@functools.cache
def _qwen4_ordered_down_kernel():
    if mx.__version__ != "0.32.5" or not mx.metal.is_available():
        return None
    try:
        seen = set()
        _inline("mlx/backend/metal/kernels/utils.h", seen)
        quantized = _inline("mlx/backend/metal/kernels/quantized.h", seen, "get_pack_factor", "dequantize")
        # Keep each lane's qdot terms, then add them in the native block order: summing K-slice partial sums
        # instead would change rounding. The norm and up projection retain their existing arithmetic.
        return mx.fast.metal_kernel(
            name = "unsloth_qwen4_ordered_decode_down",
            input_names = ["x", "wd", "sd", "bd", "activate", "wi", "si", "bi", "gate"],
            output_names = ["act", "inj"], compile_options = _QWEN4_SAFE_MATH,
            header = quantized + "\n#pragma clang fp contract(off) reassociate(off)\n" + """
            template <typename T, int BITS, int GS, int K, int N>
            METAL_FUNC void ordered_hc_qmv(
                const device T* x, const device uint* w, const device T* s, const device T* b,
                const device T* table, device T* out, int row0, uint lane, uint sg, uint nsg,
                threadgroup float* parts) {
                constexpr int PF = get_pack_factor<BITS, 32>();
                constexpr int BP = get_bytes_per_pack<BITS, 32>();
                constexpr int PACKS = BITS == 2 ? 1 : 2;
                constexpr int VPT = PF * PACKS;
                constexpr int BLOCK = VPT * 32;
                constexpr int BLOCKS = K / BLOCK;
                constexpr int KW = K * BP / PF;
                constexpr int KG = K / GS;
                constexpr int STEP = GS / VPT;
                for (uint block = sg; block < BLOCKS; block += nsg) {
                    thread float xt[VPT];
                    const float sum = load_vector<T, float, VPT, BITS>(x + block * BLOCK + lane * VPT, xt);
                    for (int r = 0; r < 4; ++r) {
                        if (row0 + r < N) {
                            const device uint8_t* wp = (const device uint8_t*)w + (row0 + r) * KW
                                + block * BLOCK * BP / PF + lane * PACKS * BP;
                            const int qi = (row0 + r) * KG + block * BLOCK / GS + lane / STEP;
                            parts[(block * 4 + r) * 32 + lane] = qdot<float, VPT, BITS>(
                                wp, xt, float(s[qi]), float(b[qi]), sum);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    for (int r = 0; r < 4; ++r) {
                        if (row0 + r < N) {
                            float result = 0.0f;
                            for (int block = 0; block < BLOCKS; ++block) result += parts[(block * 4 + r) * 32 + lane];
                            result = simd_sum(result);
                            if (lane == 0) out[row0 + r] = table[as_type<ushort>(static_cast<T>(result))];
                        }
                    }
                }
            }
            """,
            source = """
            #pragma clang fp contract(off) reassociate(off)
            const uint token = threadgroup_position_in_grid.y;
            const uint tile = threadgroup_position_in_grid.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            constexpr int K = STREAMS * G;
            constexpr int DB = K / (get_pack_factor<BITS, 32>() * (BITS == 2 ? 1 : 2) * 32);
            constexpr int IB = K / (get_pack_factor<IBITS, 32>() * (IBITS == 2 ? 1 : 2) * 32);
            constexpr int MB = DB > IB ? DB : IB;
            threadgroup float parts[MB * 4 * 32];
            x += token * K;
            if (tile < LR / 4) {
                ordered_hc_qmv<T, BITS, GS, K, LR>(x, wd, sd, bd, activate, act + token * LR,
                    tile * 4, lane, sg, NSG, parts);
            } else if (INJECT) {
                ordered_hc_qmv<T, IBITS, IGS, K, STREAMS>(x, (const device uint*)wi, si, bi, gate, inj + token * STREAMS,
                    (tile - LR / 4) * 4, lane, sg, NSG, parts);
            }
            """)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None


_QWEN4_STREAM_VERDICTS = {}


@functools.cache
def _qwen4_stream_header():
    seen = set()
    _inline("mlx/backend/metal/kernels/utils.h", seen)
    quantized = _inline("mlx/backend/metal/kernels/quantized.h", seen, "get_pack_factor", "dequantize")
    signature = "template <typename T, typename U, int values_per_thread, int bits>\ninline U "
    start = quantized.index(signature + "load_vector(")
    stop = quantized.index(signature + "load_vector_safe(")
    load = quantized[start:stop].replace("load_vector(const device T* x", "load_vector_tg(const threadgroup T* x")
    end = quantized.index("\n}", stop) + 2
    safe = quantized[stop:end].replace("load_vector_safe(const device T* x", "load_vector_safe_tg(const threadgroup T* x")
    header = quantized + load + safe
    return header


def _qwen4_stream_down_source(reuse = 1, store_normed = True):
    source = """
    const uint row = threadgroup_position_in_grid.z;
    const uint stream = threadgroup_position_in_grid.y % STREAMS;
    const uint tile = threadgroup_position_in_grid.y / STREAMS;
    const uint t = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr int K = STREAMS * G, PR = LR + STREAMS, PER = G / 256, NTILES = LR / 8 + INJECT;
    threadgroup N xs[G];
    threadgroup float part[8];
    const size_t base = (size_t)row * K + (size_t)stream * G;
    const device T* xp = x + base;
    const auto wp = w + (size_t)stream * G;
    float wv[PER], v[PER];
    for (int i = 0; i < PER; ++i) wv[i] = float(wp[t + i * 256]);
    float ss = 0.0f;
    if (FOLD) {
        const device T* bp = branch + (size_t)row * G;
        const T gw = weights[row * STREAMS + stream];
        for (int i = 0; i < PER; ++i) {
            const uint k = t + i * 256;
            const T h = T(xp[k] + T(bp[k] * gw));
            if (uint(i) % NTILES == tile) hidden[base + k] = h;
            v[i] = float(h);
            ss += v[i] * v[i];
        }
    } else {
        for (int i = 0; i < PER; ++i) {
            v[i] = float(xp[t + i * 256]);
            ss += v[i] * v[i];
        }
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int i = 0; i < 8; ++i) total += part[i];
    const float inv = metal::precise::rsqrt(total * inv_n + eps);
    if (STORE_INV) {
        if (tile == 0 && t == 0) inv_rms[row * STREAMS + stream] = inv;
    }
    for (int i = 0; i < PER; ++i) {
        const uint k = t + i * 256;
        const N y = N((v[i] * inv) * (1.0f + wv[i]));
        xs[k] = y;
        if (STORE_NORMED && uint(i) % NTILES == tile) normed[base + k] = y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tile < LR / 8) {
        constexpr int PF = get_pack_factor<BITS, 32>();
        constexpr int BP = get_bytes_per_pack<BITS, 32>();
        constexpr int VPT = PF * (BITS == 2 ? 1 : 2), BLOCK = VPT * 32;
        const int n = tile * 8 + sg;
        float result = 0.0f;
        thread float xt[VPT];
        for (int b0 = 0; b0 < G; b0 += BLOCK) {
            const float sum = load_vector_tg<N, float, VPT, BITS>(xs + b0 + lane * VPT, xt);
            const int e = stream * G + b0;
            const device uint8_t* wp = (const device uint8_t*)wd + n * K * BP / PF + (e + lane * VPT) * BP / PF;
            const int qi = n * (K / GS) + e / GS + lane / (GS / VPT);
            result += qdot<float, VPT, BITS>(wp, xt, float(sd[qi]), float(bd[qi]), sum);
        }
        result = simd_sum(result);
        if (lane == 0) parts[(row * STREAMS + stream) * PR + n] = result;
    } else if (INJECT && sg < STREAMS) {
        constexpr int PF = get_pack_factor<IBITS, 32>();
        constexpr int BP = get_bytes_per_pack<IBITS, 32>();
        constexpr int VPT = PF * (IBITS == 2 ? 1 : 2), BLOCK = VPT * 32;
        float result = 0.0f;
        thread float xt[VPT];
        for (int b0 = 0; b0 < G; b0 += BLOCK) {
            const float sum = load_vector_tg<N, float, VPT, IBITS>(xs + b0 + lane * VPT, xt);
            const int e = stream * G + b0;
            const device uint8_t* wp = (const device uint8_t*)wi + sg * K * BP / PF + (e + lane * VPT) * BP / PF;
            const int qi = sg * (K / IGS) + e / IGS + lane / (IGS / VPT);
            result += qdot<float, VPT, IBITS>(wp, xt, float(si[qi]), float(bi[qi]), sum);
        }
        result = simd_sum(result);
        if (lane == 0) parts[(row * STREAMS + stream) * PR + LR + sg] = result;
    }
"""
    if store_normed:
        source = (source.replace("    if (STORE_INV) {\n        if (tile == 0 && t == 0) inv_rms[row * STREAMS + stream] = inv;\n    }\n", "")
                  .replace("STORE_NORMED && ", ""))
    else:
        source = (source.replace("    if (STORE_INV) {\n        if (tile == 0 && t == 0) inv_rms[row * STREAMS + stream] = inv;\n    }\n",
                                 "    if (tile == 0 && t == 0) inv_rms[row * STREAMS + stream] = inv;\n")
                  .replace("        if (STORE_NORMED && uint(i) % NTILES == tile) normed[base + k] = y;\n", ""))
    if reuse == 1:
        return source
    source = (source.replace("G / 256", "G / THREADS").replace("i * 256", "i * THREADS")
              .replace("part[8]", "part[NSG]").replace("i < 8", "i < NSG")
              .replace("LR / 8", "LR / (NSG * ROWS)")
              .replace("const int n = tile * 8 + sg;", "const int n = tile * (NSG * ROWS) + sg * ROWS;"))
    start = source.index("        float result = 0.0f;")
    end = source.index("    } else if (INJECT", start)
    projection = source[start:end].replace("float result = 0.0f;", "float result[ROWS] = {0};")
    begin = projection.index("            const device uint8_t* wp =")
    stop = projection.index("        }\n        result = simd_sum", begin)
    rows = projection[begin:stop].replace("n * K", "(n + r) * K").replace("n * (K / GS)", "(n + r) * (K / GS)")
    rows = rows.replace("result +=", "result[r] +=")
    projection = projection[:begin] + "            for (int r = 0; r < ROWS; ++r) {\n" + rows + "            }\n" + projection[stop:]
    projection = projection.replace("        result = simd_sum(result);\n        if (lane == 0) parts[(row * STREAMS + stream) * PR + n] = result;",
                                    "        for (int r = 0; r < ROWS; ++r) {\n            result[r] = simd_sum(result[r]);\n"
                                    "            if (lane == 0) parts[(row * STREAMS + stream) * PR + n + r] = result[r];\n        }")
    return source[:start] + projection + source[end:]


# Outputs per simdgroup (down, up) and up column groups per threadgroup. Each output keeps its lanes and reduction
# order, so reads of any width round alike; more outputs per threadgroup amortize its norm and activation passes.
_QWEN4_STREAM_DOWN_ROWS = 4
_QWEN4_STREAM_UP_RESULTS, _QWEN4_STREAM_UP_GROUPS = 8, 2


@functools.cache
def _qwen4_stream_kernels():
    if mx.__version__ != "0.32.5" or not mx.metal.is_available() or nax._gpu_generation() is None:
        return None
    try:
        header = _qwen4_stream_header()
        pragma = "#pragma clang fp contract(off) reassociate(off)\n"
        down = mx.fast.metal_kernel(
            name = "unsloth_qwen4_stream_norm_down",
            input_names = ["x", "branch", "weights", "w", "inv_n", "eps", "wd", "sd", "bd", "wi", "si", "bi"],
            output_names = ["inv_rms", "parts", "hidden"], header = header, compile_options = _QWEN4_SAFE_MATH,
            source = pragma + _qwen4_stream_down_source(reuse = _QWEN4_STREAM_DOWN_ROWS, store_normed = False))
        up = mx.fast.metal_kernel(
            name = "unsloth_qwen4_stream_up_mix",
            input_names = ["parts", "hidden", "w", "inv_rms", "wu", "su", "bu"],
            output_names = ["out", "inj"], header = header, compile_options = _QWEN4_SAFE_MATH,
            # Stream norm, activation, up projection, gates and mix stay fp32; each output rounds once.
            source = pragma + """
            const uint token = threadgroup_position_in_grid.y;

            threadgroup float act[K];
            constexpr int PR = K + STREAMS;
            parts += token * STREAMS * PR;
            const uint t = thread_index_in_threadgroup;
            for (uint i = t; i < K; i += 32 * STREAMS * M) {
                float sum = 0.0f;
                for (int s = 0; s < STREAMS; ++s) sum += parts[s * PR + i];
                const float a = sum / float(STREAMS);
                act[i] = a / (1.0f + metal::precise::exp(-a));
            }
            if (INJECT && threadgroup_position_in_grid.x == 0 && t < STREAMS) {
                float sum = 0.0f;
                for (int s = 0; s < STREAMS; ++s) sum += parts[s * PR + K + t];
                inj[token * STREAMS + t] = T(2.0f / (1.0f + metal::precise::exp(-sum / float(STREAMS))));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            hidden += token * STREAMS * G;
            inv_rms += token * STREAMS;
            out += token * G;
            const uint lane = thread_index_in_simdgroup;
            const uint h = simdgroup_index_in_threadgroup % STREAMS;
            const uint m = simdgroup_index_in_threadgroup / STREAMS;
            const uint i0 = (threadgroup_position_in_grid.x * M + m) * R;
            threadgroup float up[M][STREAMS][R];
            constexpr int results = R;
            constexpr int pack_factor = get_pack_factor<BITS, 32>();
            constexpr int bytes_per_pack = get_bytes_per_pack<BITS, 32>();
            constexpr int packs = FAST && BITS > 2 ? 2 : 1;   // qmv_fast's two packs per thread for a whole-block K
            constexpr int values_per_thread = pack_factor * packs;
            constexpr int block_size = values_per_thread * 32;
            constexpr int scale_step_per_thread = GS / values_per_thread;
            constexpr int in_vec_size_w = K * bytes_per_pack / pack_factor;
            constexpr int in_vec_size_g = K / GS;
            thread float x_thread[values_per_thread];
            thread float result[results] = {0};
            const int out_row = h * G + i0;
            const device uint8_t* ws = (const device uint8_t*)wu + out_row * in_vec_size_w + lane * packs * bytes_per_pack;
            const device T* sc = su + out_row * in_vec_size_g + lane / scale_step_per_thread;
            const device T* bi = bu + out_row * in_vec_size_g + lane / scale_step_per_thread;
            const threadgroup float* xp = act + lane * values_per_thread;
            int k = 0;
            for (; k < (FAST ? K : K - block_size); k += block_size) {
                float sum = load_vector_tg<float, float, values_per_thread, BITS>(xp, x_thread);
                for (int r = 0; r < results; r++) {
                    auto wl = (const device uint8_t*)(ws + r * in_vec_size_w);
                    result[r] += qdot<float, values_per_thread, BITS>(
                        wl, x_thread, float(sc[r * in_vec_size_g]), float(bi[r * in_vec_size_g]), sum);
                }
                ws += block_size * bytes_per_pack / pack_factor;
                sc += block_size / GS;
                bi += block_size / GS;
                xp += block_size;
            }
            const int remaining = clamp(static_cast<int>(K - k - lane * values_per_thread), 0, values_per_thread);
            if (remaining > 0) {
                float sum = load_vector_safe_tg<float, float, values_per_thread, BITS>(xp, x_thread, remaining);
                for (int r = 0; r < results; r++) {
                    auto wl = (const device uint8_t*)(ws + r * in_vec_size_w);
                    result[r] += qdot_safe<float, values_per_thread, BITS>(
                        wl, x_thread, float(sc[r * in_vec_size_g]), float(bi[r * in_vec_size_g]), sum, remaining);
                }
            }
            for (int r = 0; r < results; r++) {
                result[r] = simd_sum(result[r]);
                if (lane == 0) up[m][h][r] = result[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (h == 0 && lane < R) {
                float total = 0.0f;
                for (uint s = 0; s < STREAMS; ++s) {
                    const uint idx = s * G + i0 + lane;
                    const float n = (float(hidden[idx]) * inv_rms[s]) * (1.0f + float(w[idx]));
                    total += n / (1.0f + metal::precise::exp(-up[m][s][lane]));
                }
                out[i0 + lane] = T(total / float(STREAMS));
            }
            """)
        return down, up
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as error:
        _unless_failed_buffer(error)
        return None


def _qwen4_stream_matches(module, normed, parts):
    projections = [module.input_mix_weight_down]
    if "block_inject_weight" in module:
        projections.append(module.block_inject_weight)
    summed = mx.zeros_like(parts[:, 0])
    for stream in range(module.hc_count):
        summed = summed + parts[:, stream]
    offset = 0
    for projection in projections:
        width = projection.weight.shape[0]
        got = summed[:, offset:offset + width].astype(normed.dtype)
        if not _nax_qmm_matches_native(normed.reshape(-1, normed.shape[-1]), projection.weight,
                                       projection.scales, projection.biases, projection.group_size,
                                       projection.bits, got):
            return False
        offset += width
    return True


def _qwen4_stream_plan(module, unused, inject):
    norm, d, u = module.hc_norm, module.input_mix_weight_down, module.input_mix_weight_up
    g, streams, lr, dtype = module.hidden_size, module.hc_count, d.weight.shape[0], d.scales.dtype
    results, groups = _QWEN4_STREAM_UP_RESULTS, _QWEN4_STREAM_UP_GROUPS
    # The mixer's fp32 activations and up partials share 32 KB of threadgroup memory.
    reuse = _QWEN4_STREAM_DOWN_ROWS
    narrow = min(2, reuse)
    if (streams != 4 or g % 512 or lr % (8 * reuse) or lr % (8 * narrow) or g // 256 > lr // 8 + inject
            or lr * 4 + groups * streams * results * 4 > 32768
            or inject != ("block_inject_weight" in module) or _qwen4_stream_kernels() is None):
        return None
    kernels = _qwen4_stream_kernels()
    ip = module.block_inject_weight if inject else None
    key = (dtype, g, streams, lr, d.bits, d.group_size, u.bits, u.group_size,
           (ip.bits, ip.group_size) if inject else None, norm.weight.dtype, norm.eps)
    template = [("T", dtype), ("G", g), ("STREAMS", streams), ("LR", lr), ("BITS", d.bits),
                ("GS", d.group_size), ("INJECT", inject), ("IBITS", ip.bits if inject else 4),
                ("IGS", ip.group_size if inject else 32)]
    inv_n, epsilon = _qwen4_scalar(1.0 / g, mx.float32), _qwen4_scalar(norm.eps, mx.float32)
    up_template = [("T", dtype), ("G", g), ("STREAMS", streams), ("K", lr), ("GS", u.group_size),
                   ("BITS", u.bits), ("INJECT", inject), ("FAST", _qwen4_qmv(u, True)), ("R", results), ("M", groups)]

    down_tail = (norm.weight, inv_n, epsilon, d.weight, d.scales, d.biases,
                 *((ip.weight, ip.scales, ip.biases) if inject else (unused,) * 3))
    up_tail = (u.weight, u.scales, u.biases)
    # N stores the normalized streams: fp32 here, the input dtype for Fast Verify's reads.
    down_cfg = {
        (fold_flag, dr): ([*template, ("FOLD", fold_flag), ("N", mx.float32), ("NSG", 8), ("THREADS", 256), ("ROWS", dr)],
                          streams * (lr // (8 * dr) + inject))
        for dr in {1, narrow, reuse} for fold_flag in (False, True)
    }
    down_dtypes, up_dtypes = [mx.float32, mx.float32, dtype], [dtype, dtype]
    up_gx, up_tg = 32 * streams * g // results, (32 * streams * groups, 1, 1)

    def launch(module, x, folded):
        rows = x.size // x.shape[-1]
        if not rows or _QWEN4_STREAM_VERDICTS.get(key) is False:
            return None
        branch, weights, h = folded or (unused, unused, x)
        is_folded = folded is not None
        # Fewer outputs per simdgroup keeps threadgroups busy at 1-3 rows; 4+ rows amortize norm work.
        down_rows = 1 if rows == 1 else (narrow if rows <= 3 else reuse)
        down_tmpl, grid_y = down_cfg[(is_folded, down_rows)]
        inv_rms, parts, hidden = kernels[0](
            inputs = [h, branch, weights, *down_tail],
            template = down_tmpl,
            grid = (256, grid_y, rows), threadgroup = (256, 1, 1),
            output_shapes = [(rows, streams), (rows, streams, lr + streams), x.shape if is_folded else (1,)],
            output_dtypes = down_dtypes)
        stream_in = hidden if is_folded else x
        if key not in _QWEN4_STREAM_VERDICTS:
            _staged_ready()
            try:
                normed = ((stream_in.reshape(rows, streams, g).astype(mx.float32) * inv_rms[..., None])
                          * (1.0 + norm.weight.reshape(1, streams, g).astype(mx.float32))).reshape(x.shape)
                good = _settled(_qwen4_stream_matches(module, normed, parts))
            except (RuntimeError, ValueError) as error:
                _unless_failed_buffer(error)
                return None
            _QWEN4_STREAM_VERDICTS[key] = good
            if not good:
                return None
        mixed, injection = kernels[1](
            inputs = [parts, stream_in, norm.weight, inv_rms, *up_tail], template = up_template,
            grid = (up_gx, rows, 1), threadgroup = up_tg,
            output_shapes = [(*x.shape[:-1], g), (*x.shape[:-1], streams) if inject else (1,)],
            output_dtypes = up_dtypes)
        return (mixed, stream_in, injection) if inject else mixed

    return launch


def _qwen4_ordered_read(language, module, x, folded, kernel, template, tables, inject):
    norm, down = module.hc_norm, module.input_mix_weight_down
    streams, group, lowrank = module.hc_count, module.hidden_size, down.weight.shape[0]
    rows, dtype = x.size // x.shape[-1], down.scales.dtype
    activate, gate, unused = tables
    branch, weights, hidden = folded or (unused, unused, x)
    if folded is not None:
        hidden = language.Qwen4ExpBatchInvariantForward._inject(branch, hidden, weights)
    normed = _qwen4_hc_norm(hidden, norm.weight, group, norm.eps)
    projection = module.block_inject_weight if inject else None
    tiles = lowrank // 4 + ((streams + 3) // 4 if inject else 0)
    act, injection = kernel(
        inputs = [normed, down.weight, down.scales, down.biases, activate,
                  *((projection.weight, projection.scales, projection.biases, gate) if inject else (unused,) * 4)],
        template = template, grid = (32 * 16 * tiles, rows, 1), threadgroup = (32 * 16, 1, 1),
        output_shapes = [(*x.shape[:-1], lowrank), (*x.shape[:-1], streams) if inject else (1,)],
        output_dtypes = [dtype] * 2)
    return normed, act, injection, hidden


def _qwen4_decode_plan(language, module, fold = False):
    """The fused decode/verify read of `module`, settled when the scope opens; None keeps the native read.

    `fold` reads the residual inject that produced the input in the same launch (the MLP read of a layer)."""
    norm, down, up = module.hc_norm, module.input_mix_weight_down, module.input_mix_weight_up
    group, streams = module.hidden_size, module.hc_count
    # Same reduction bounds as prefill; the normalized streams must fit 32 KB of threadgroup memory.
    if (module.training or type(norm).__call__ is not language.Qwen4ExpRMSNorm.__call__
            or not _qwen4_qmv(down, True) or not (_qwen4_qmv(up, False) or _qwen4_qmv(up, True))
            or up.scales.dtype != down.scales.dtype
            or not 1 < streams <= 8 or not 1024 < group <= 4096 or group % 128 or streams * group > 12288
            or norm.group_size != group or norm.weight.shape != (streams * group,)
            or down.weight.shape[1] * 32 // down.bits != streams * group
            or up.weight.shape != (streams * group, down.weight.shape[0] * up.bits // 32)):
        return None
    dtype, lowrank, combine = down.scales.dtype, down.weight.shape[0], "block_inject_weight" in module
    norm_down, up_mix = _qwen4_decode_kernels()
    activate, _, injection_gate = language._qwen4_hyper_pointwise(streams, group)
    simdgroups = next(n for n in _QWEN4_DECODE_SIMDGROUPS if lowrank // 4 % n == 0)
    norm_constants = [_qwen4_scalar(1.0 / group, mx.float32), _qwen4_scalar(norm.eps, mx.float32)]
    activate_table, sigmoid_table = _qwen4_table(activate, dtype), _qwen4_table(mx.sigmoid, dtype)
    inv_streams = _qwen4_scalar(1.0 / streams, dtype)
    norm_template = [("T", dtype), ("G", group), ("STREAMS", streams), ("GS", down.group_size),
                     ("BITS", down.bits), ("NSG", simdgroups), ("LR", lowrank)]
    mix_template = [("T", dtype), ("G", group), ("STREAMS", streams), ("K", lowrank), ("GS", up.group_size),
                    ("BITS", up.bits), ("FAST", _qwen4_qmv(up, True))]
    inject = combine and _qwen4_inject_qmv(module.block_inject_weight, streams, streams * group, dtype)
    fold = fold and inject
    gate_table = _qwen4_table(injection_gate, dtype) if inject else None
    inject_template = ([("IGS", module.block_inject_weight.group_size), ("IBITS", module.block_inject_weight.bits)]
                       if inject else [("IGS", 32), ("IBITS", 4)])
    ordered = _qwen4_ordered_down_kernel()
    ordered_template = ([(k, v) for k, v in (*norm_template, *inject_template) if k != "NSG"]
                        + [("NSG", 16), ("INJECT", inject)])
    unused = mx.zeros((8,), dtype)   # MLX binds a smaller input in the constant address space
    tiles = lowrank // 4 // simdgroups + inject

    def launch(module, x, folded = None):
        norm, down, up = module.hc_norm, module.input_mix_weight_down, module.input_mix_weight_up
        rows = x.size // x.shape[-1]
        branch, weights, h = folded or (unused, unused, x)
        projection = module.block_inject_weight if inject else None
        if 1 <= rows <= 4 and ordered is not None:
            normed, act, injection, hidden = _qwen4_ordered_read(
                language, module, x, folded, ordered, ordered_template, (activate_table, gate_table, unused), inject)
        else:
            normed, act, injection, hidden = norm_down(
                inputs = [h, branch, weights, norm.weight, *norm_constants, down.weight, down.scales, down.biases,
                          activate_table, *((projection.weight, projection.scales, projection.biases, gate_table)
                                            if inject else (unused,) * 4)],
                template = [*norm_template, *inject_template, ("FOLD", folded is not None), ("INJECT", inject)],
                grid = (32 * simdgroups * tiles, rows, 1), threadgroup = (32 * simdgroups, 1, 1),
                output_shapes = [x.shape, (*x.shape[:-1], lowrank), (*x.shape[:-1], streams) if inject else (1,),
                                 x.shape if folded else (1,)],
                output_dtypes = [dtype] * 4)
        mixed = up_mix(
            inputs = [act, normed, up.weight, up.scales, up.biases, sigmoid_table, inv_streams],
            template = mix_template, grid = (32 * streams * group // 4, rows, 1), threadgroup = (32 * streams, 1, 1),
            output_shapes = [(*x.shape[:-1], group)], output_dtypes = [dtype])[0]
        if not combine:
            return mixed
        if not inject:
            injection = injection_gate(module.block_inject_weight(normed))
        return mixed, hidden if folded else x, injection

    key = ("decode hyper-connection read", streams, group, lowrank, dtype, norm.weight.dtype, down.bits,
           down.group_size, up.bits, up.group_size, ordered is not None, combine, inject)
    bounded = _qwen4_stream_plan(module, unused, inject)
    return _Qwen4DecodePlan(dtype, streams * group, key, launch, fold, streams, bounded)


# The last residual inject each thread's decode forward built: (output, branch, hyper input, injection weights).
_QWEN4_LAST_INJECT = local()


@functools.cache
def _qwen4_inject_kernel():
    return mx.fast.metal_kernel(
        name = "unsloth_qwen4_residual_inject", input_names = ["branch", "hyper", "weights"], output_names = ["out"],
        compile_options = {"math_mode": "safe"}, source = """
        #pragma clang fp contract(off) reassociate(off)
        const uint col = thread_position_in_grid.x;
        const uint stream = thread_position_in_grid.y;
        const uint row = thread_position_in_grid.z;
        const uint idx = (row * STREAMS + stream) * D + col;
        const T scaled = T(branch[row * D + col] * weights[row * STREAMS + stream]);
        out[idx] = T(hyper[idx] + scaled);
    """)


def _qwen4_decode_inject(forward, branch, hyper_input, injection_weights):
    if (getattr(_VERIFY_STATE, "lane", False) and branch.ndim == hyper_input.ndim == injection_weights.ndim == 3
            and branch.shape[0] == 1 and 2 <= branch.shape[1] <= _VERIFY_FUSED_ROWS
            and branch.shape[-1] > 0 and injection_weights.shape[-1] > 0
            and branch.dtype == hyper_input.dtype == injection_weights.dtype == mx.bfloat16
            and branch.shape[:2] == hyper_input.shape[:2] == injection_weights.shape[:2]
            and branch.shape[-1] * injection_weights.shape[-1] == hyper_input.shape[-1]
            and mx.default_device() == mx.gpu):
        _, rows, width = branch.shape
        streams = injection_weights.shape[-1]
        out = _qwen4_inject_kernel()(
            inputs = [branch, hyper_input, injection_weights],
            template = [("T", branch.dtype), ("D", width), ("STREAMS", streams)],
            grid = (width, streams, rows), threadgroup = (min(128, width), 1, 1),
            output_shapes = [hyper_input.shape], output_dtypes = [hyper_input.dtype])[0]
    else:
        out = type(forward)._inject(branch, hyper_input, injection_weights)
    _QWEN4_LAST_INJECT.slot = (out, branch, hyper_input, injection_weights)
    return out


def _qwen4_pending_inject(x):
    slot = getattr(_QWEN4_LAST_INJECT, "slot", None)
    if slot is None or slot[0] is not x:
        return None
    _, branch, hidden, weights = slot
    if (branch.dtype == weights.dtype == hidden.dtype == x.dtype and hidden.shape == x.shape
            and branch.shape[:-1] == weights.shape[:-1] == x.shape[:-1]
            and branch.shape[-1] * weights.shape[-1] == x.shape[-1]):
        return branch, hidden, weights
    return None


def _qwen4_submit(*arrays):
    queued = getattr(_VERIFY_STATE, "prefix_states", None)
    state = (queued.popleft(),) if queued else ()
    if (len(arrays) == 1 and getattr(offload.STAGED_FILLS, "plain_step", True)
            and getattr(offload.STAGED_FILLS, "submit_after", 0)):
        pending = _qwen4_pending_inject(arrays[0])
        if pending is not None:
            return _submit(*pending, *state)
    return _submit(*arrays, *state)


_HELD_MX.async_eval = _qwen4_submit


def _qwen4_decode_read(forward, module, x):
    native = type(forward)._hyper_connection
    plan = module.__dict__.get("_unsloth_qwen4_decode_plan")
    rows = x.size // x.shape[-1] if x.ndim == 3 and x.shape[-1] else 0
    if plan is None or not rows or x.dtype != plan.dtype or x.shape[-1] != plan.width:
        return native(forward, module, x)
    fold = plan.fold or (getattr(offload.STAGED_FILLS, "plain_step", True)
                         and getattr(offload.STAGED_FILLS, "submit_after", 0) and "block_inject_weight" in module)
    pending = _qwen4_pending_inject(x) if fold else None
    _QWEN4_LAST_INJECT.slot = None
    folded = ((pending[0], pending[2], pending[1])
              if fold and pending is not None and pending[2].shape[-1] == plan.streams else None)
    if plan.bounded is not None:
        # The stream read rounds unlike mlx-vlm's, so it serves every width or a wide verify drifts from decode.
        output = plan.bounded(module, x, folded)
        if output is not None:
            return _record_layer_tap(module, output)
    down = module.input_mix_weight_down
    # Projections Fast Verify holds keep its arithmetic, except in the stream read, which never calls them.
    lane = down.__dict__.get("_unsloth_lane_qmm") and not _lane_low(down, rows)
    if lane or rows >= _QWEN4_PREFILL_MIN_ROWS:
        return native(forward, module, x)
    output = _qwen4_verified((*plan.key, folded is not None, rows), lambda: plan.launch(module, x, folded),
                             lambda: _qwen4_row_reads(lambda row: native(forward, module, row), x),
                             "decode hyper-connection read")
    return _record_layer_tap(module, output)


def _qwen4_row_reads(read, x):
    # Each row's one-row read: a native multi-row read can take other MLX kernels (qmv_wide, or the guarded
    # gather_qmv for the inject projection's few outputs) that round differently from a decode step's qmv_fast.
    if x.size == x.shape[-1]:
        return read(x)
    flat = x.reshape(-1, 1, x.shape[-1])
    outs = [read(flat[i:i + 1]) for i in range(flat.shape[0])]
    join = lambda parts: mx.concatenate(parts).reshape(*x.shape[:-1], parts[0].shape[-1])
    if isinstance(outs[0], tuple):   # (mixed, the input itself, injection)
        return join([out[0] for out in outs]), x, join([out[2] for out in outs])
    return join(outs)


@contextmanager
def fused_qwen4_decode(model, *, _modules = None):
    """Run Qwen4-Exp's decode and verify-block hyper-connection reads on checked fused kernels.

    mlx-vlm's batch-invariant forward reads each hyper-connection through a norm, two quantized projections and a
    stream mix; a read of fewer than 32 rows of this model's modules takes kernels that read each row as a one-row
    call. Reads that fit the stream kernels keep the normalized streams, projections, gates and stream mix in fp32
    and round each output once, to the nearest value of the exact read up to fp32 arithmetic, at every row count;
    projections may be reordered within the fp32-reordering bound of a per-row reference, checked on first use per
    layout, quantization and dtype. The written residual matches bit for bit. Routes requiring exact
    projections are compared bit for bit with mlx-vlm's one-row reads on first use per row count as well.
    Eligibility is settled when the scope opens: modules, projections and mlx-vlm methods replaced while it is open
    are not rechecked. Fast Verify's projections keep the native read except on the stream kernels; training and a
    drifted mlx-vlm keep it always.
    `UNSLOTH_MLX_QWEN4_DECODE=0` turns the route off.
    """
    changed, forward = [], None
    try:
        with _QWEN4_DECODE_LOCK:
            language = sys.modules.get("mlx_vlm.models.qwen4_exp.language")
            target = getattr(language, "_QWEN4_BATCH_INVARIANT_FORWARD", None)
            hooks = [(vars(target).get(name), fn) for name, fn in (("_hyper_connection", _qwen4_decode_read),
                                                                     ("_inject", _qwen4_decode_inject))
                     ] if target is not None else ()
            if (target is not None and os.environ.get("UNSLOTH_MLX_QWEN4_DECODE", "1") != "0"
                    and all(_qwen4_decode_hook(target, hook, fn) for hook, fn in hooks)
                    and not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None)
                    and mx.default_device() == mx.gpu and _qwen4_decode_kernels() is not None):
                if _QWEN4_DECODE_BINDINGS[0] is None or not _bindings_intact(_QWEN4_DECODE_BINDINGS[0]):
                    _QWEN4_DECODE_BINDINGS[0] = _qwen4_bindings(_QWEN4_DECODE_CONTRACT)
                # Match the scoped verifier's own wrappers by code identity.
                native_class = getattr(type(target), "_unsloth_verify_native", type(target))
                linear = getattr(getattr(target, "_linear", None), "__func__", None)
                read = getattr(type(target), "_hyper_connection", None)
                wrappers = {getattr(code, "co_name", None): code for code in _exact_verify_class.__wrapped__.__code__.co_consts}
                native_read = language.Qwen4ExpBatchInvariantForward._hyper_connection
                stock = (_QWEN4_DECODE_BINDINGS[0] is not None and linear is not None
                         and getattr(native_class, "_hyper_connection", None) is native_read
                         and (read is native_read or getattr(read, "__code__", None) is wrappers["tapped_hyper_connection"])
                         and getattr(type(target), "_inject", None) is language.Qwen4ExpBatchInvariantForward._inject
                         and getattr(native_class, "_linear", None) is language.Qwen3_5BatchInvariantForward._linear
                         and (linear is native_class._linear or getattr(linear, "__code__", None) is wrappers["sliced_linear"]))
                seen = set()
                for name, module in _fusion_modules(model, _modules) if stock else ():
                    if id(module) in seen or not isinstance(module, language.Qwen4ExpGatedResidual):
                        continue
                    seen.add(id(module))
                    scopes = module.__dict__.get("_unsloth_qwen4_decode_scopes", 0)
                    if not scopes:
                        plan = _qwen4_decode_plan(language, module, name.endswith("mlp_hyper_connection"))
                        if plan is None:
                            continue
                        vars(module)["_unsloth_qwen4_decode_plan"] = plan   # a tuple attribute would become a child
                    module._unsloth_qwen4_decode_scopes = scopes + 1
                    changed.append(module)
                if changed:
                    if not target.__dict__.get("_unsloth_qwen4_decode_scopes"):
                        target._hyper_connection = functools.partial(_qwen4_decode_read, target)
                        target._inject = functools.partial(_qwen4_decode_inject, target)
                    target._unsloth_qwen4_decode_scopes = target.__dict__.get("_unsloth_qwen4_decode_scopes", 0) + 1
                    forward = target
        yield model
    finally:
        with _QWEN4_DECODE_LOCK:
            for owner in changed + ([forward] if forward is not None else []):
                owner._unsloth_qwen4_decode_scopes -= 1
                if not owner._unsloth_qwen4_decode_scopes:
                    owner.__dict__.pop("_unsloth_qwen4_decode_scopes", None)
                    owner.__dict__.pop("_unsloth_qwen4_decode_plan", None)
                    if owner is forward:
                        _QWEN4_LAST_INJECT.slot = None
                    for name, fn in (("_hyper_connection", _qwen4_decode_read), ("_inject", _qwen4_decode_inject)):
                        if owner is forward and getattr(owner.__dict__.get(name), "func", None) is fn:
                            del owner.__dict__[name]


@functools.cache
def _qwen4_fast_hc_down(reuse):
    if _qwen4_stream_kernels() is None or not _simd_matrix_gpu():
        return None
    try:
        return mx.fast.metal_kernel(
            name = f"unsloth_qwen4_fast_hc_down_{reuse}",
            input_names = ["x", "branch", "weights", "w", "inv_n", "eps", "wd", "sd", "bd", "wi", "si", "bi"],
            output_names = ["normed", "parts", "hidden"], header = _qwen4_stream_header(),
            compile_options = _QWEN4_SAFE_MATH,
            source = "#pragma clang fp contract(off) reassociate(off)\n" + _qwen4_stream_down_source(reuse))
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as error:
        _unless_failed_buffer(error)
        return None


_QWEN4_FAST_HC_VERDICTS = {}
_QWEN4_FAST_HC_MAX_ROWS = 32
_QWEN4_FAST_HC_WIDE_MIN_NAX = 6
_QWEN4_FAST_HC_WIDE_MIN_SIMD = 10
_QWEN4_TILED_HC_ROWS = (3, 4, 5, 6, 7, 8)


@functools.cache
def _qwen4_wide_hc_kernels():
    if _qwen4_stream_kernels() is None:
        return None
    try:
        seen = set()
        _inline("mlx/backend/metal/kernels/utils.h", seen)
        deq = _inline("mlx/backend/metal/kernels/quantized.h", seen, "dequantize", "QuantizedBlockLoader")
        norm_inj = mx.fast.metal_kernel(
            name = "unsloth_qwen4_fast_hc_norm_inj",
            input_names = ["x", "branch", "weights", "w", "inv_n", "eps", "wi", "si", "bi"],
            output_names = ["normed", "inj_parts", "hidden"],
            header = _qwen4_stream_header(), compile_options = _QWEN4_SAFE_MATH,
            source = "#pragma clang fp contract(off) reassociate(off)\n" + """
    const uint row = threadgroup_position_in_grid.z;
    const uint stream = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr int K = STREAMS * G;
    threadgroup T xs[G];
    threadgroup float part[32];
    x += row * K + stream * G;
    w += stream * G;
    if (t < 32) part[t] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = sg; c < G / 128; c += 8) {
        float s = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const uint k = (c * 32 + lane) * 4 + i;
            const T h = FOLD ? T(x[k] + T(branch[row * G + k] * weights[row * STREAMS + stream])) : x[k];
            const float v = float(h);
            s = v * v + s;
        }
        s = simd_sum(s);
        if (lane == 0) part[c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt(simd_sum(part[lane]) * inv_n + eps);
    for (uint k = t; k < G; k += 256) {
        const T h = FOLD ? T(x[k] + T(branch[row * G + k] * weights[row * STREAMS + stream])) : x[k];
        const T nv = T((float(h) * inv) * (1.0f + float(w[k])));
        xs[k] = nv;
        normed[row * K + stream * G + k] = nv;
        if (TILE_ROWS)
            for (uint pad = row + PAD_ROWS; pad < TILE_ROWS; pad += PAD_ROWS)
                normed[pad * K + stream * G + k] = T(0);
        if (FOLD) hidden[row * K + stream * G + k] = h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (INJECT && sg < STREAMS) {
        constexpr int PF = get_pack_factor<IBITS, 32>();
        constexpr int BP = get_bytes_per_pack<IBITS, 32>();
        constexpr int VPT = PF * (IBITS == 2 ? 1 : 2), BLOCK = VPT * 32;
        float result = 0.0f;
        thread float xt[VPT];
        for (int base = 0; base < G; base += BLOCK) {
            const float sum = load_vector_tg<T, float, VPT, IBITS>(xs + base + lane * VPT, xt);
            const int e = stream * G + base;
            const device uint8_t* wp = (const device uint8_t*)wi + sg * K * BP / PF + (e + lane * VPT) * BP / PF;
            const int qi = sg * (K / IGS) + e / IGS + lane / (IGS / VPT);
            result += qdot<float, VPT, IBITS>(wp, xt, float(si[qi]), float(bi[qi]), sum);
        }
        result = simd_sum(result);
        if (lane == 0) inj_parts[(row * STREAMS + stream) * STREAMS + sg] = result;
    }
""")
        up_mat = mx.fast.metal_kernel(
            name = "unsloth_qwen4_fast_hc_up_mat",
            input_names = ["down_out", "inj_parts", "normed", "wu", "su", "bu"],
            output_names = ["out", "inj"],
            header = deq + "\n#include <metal_simdgroup_matrix>\n",
            source = """
    const uint bcnt = (uint)ROWS_TOTAL;
    constexpr int THREADS = NSG * 32;
    constexpr int B_PAD = 8 * BM;
    const uint t = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup T act[B_PAD * K];
    threadgroup T wtile[NSG * 8 * 32];
    threadgroup float otile[NSG * 64];

    for (uint idx = t; idx < bcnt * K; idx += THREADS) {
        const float a = float(down_out[idx]) * (1.0f / float(STREAMS));
        act[idx] = T(a / (1.0f + fast::exp(-a)));
    }
    for (uint idx = bcnt * K + t; idx < B_PAD * K; idx += THREADS) act[idx] = T(0);
    if (INJECT && threadgroup_position_in_grid.x == 0 && t < bcnt * STREAMS) {
        const uint lb = t / STREAMS, s_out = t % STREAMS;
        float sum = 0.0f;
        #pragma unroll
        for (int s = 0; s < STREAMS; ++s) sum += inj_parts[(lb * STREAMS + s) * STREAMS + s_out];
        inj[lb * STREAMS + s_out] = T(2.0f / (1.0f + fast::exp(-sum * (1.0f / float(STREAMS)))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint h = sg % STREAMS;
    const uint mg = sg / STREAMS;
    const uint feat0 = (threadgroup_position_in_grid.x * (NSG / STREAMS) + mg) * 8;
    const uint out_row0 = h * G + feat0;
    constexpr int W_ROW_BYTES = K * BITS / 8;
    constexpr int G_ROW = K / GS;
    const uint w_r = lane & 7;
    const uint w_c = lane >> 3;
    threadgroup T* wt = wtile + sg * 256;

    simdgroup_matrix<float, 8, 8> acc[BM];
    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) acc[bm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < K; k0 += 32) {
        const uint row = out_row0 + w_r;
        const int kc = k0 + w_c * 8;
        const int g = kc / GS;
        float dq[8];
        dequantize<float, 8, BITS>((const device uint8_t*)wu + row * W_ROW_BYTES + kc * BITS / 8,
                                   float(su[row * G_ROW + g]), float(bu[row * G_ROW + g]), dq);
        #pragma unroll
        for (int i = 0; i < 8; ++i) wt[w_r * 32 + w_c * 8 + i] = T(dq[i]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_matrix<T, 8, 8> mb;
            simdgroup_load(mb, wt + kk, 32, ulong2(0, 0), true);
            #pragma unroll
            for (int bm = 0; bm < BM; ++bm) {
                simdgroup_matrix<T, 8, 8> ma;
                simdgroup_load(ma, act + bm * 8 * K + k0 + kk, K);
                simdgroup_multiply_accumulate(acc[bm], ma, mb, acc[bm]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        simdgroup_store(acc[bm], otile + sg * 64, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (h == 0) {
            const uint base_b = bm * 8;
            const uint rows_here = bcnt > base_b ? min((uint)8, bcnt - base_b) : 0;
            for (uint idx = lane; idx < rows_here * 8; idx += 32) {
                const uint lb = idx >> 3, lf = idx & 7;
                float total = 0.0f;
                #pragma unroll
                for (uint s = 0; s < STREAMS; ++s) {
                    const float uval = otile[(mg * STREAMS + s) * 64 + idx];
                    total += float(normed[((base_b + lb) * STREAMS + s) * G + feat0 + lf]) / (1.0f + fast::exp(-uval));
                }
                out[(base_b + lb) * G + feat0 + lf] = T(total * (1.0f / float(STREAMS)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
""")
        return norm_inj, up_mat
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as error:
        _unless_failed_buffer(error)
        return None


@functools.cache
def _qwen4_fast_hc_kernel():
    if _qwen4_stream_kernels() is None or not _simd_matrix_gpu():
        return None
    try:
        return mx.fast.metal_kernel(
            name = "unsloth_qwen4_fast_hc_mix", input_names = ["parts", "normed", "w", "s", "b"],
            output_names = ["out", "inj"], header = _qwen4_stream_header(), source = """
    const uint token = threadgroup_position_in_grid.y;
    const uint tile = threadgroup_position_in_grid.x;
    const uint worker = thread_position_in_threadgroup.x;
    constexpr int PF = get_pack_factor<BITS, 32>();
    constexpr int BP = get_bytes_per_pack<BITS, 32>();
    constexpr int PIECES = LR / STEP;
    constexpr int FEATURES = OUT / STREAMS;
    constexpr int STRIDE = OUT + 1;
    constexpr int PR = LR + STREAMS;
    threadgroup T activated[LR];
    threadgroup float sums[PIECES * STRIDE];
    threadgroup float gated[OUT];
    parts += token * STREAMS * PR;
    normed += token * STREAMS * G;
    for (uint j = worker; j < LR; j += THREADS) {
        float value = 0.0f;
        for (int h = 0; h < STREAMS; ++h) value += parts[h * PR + j];
        value *= 1.0f / STREAMS;
        activated[j] = T(value / (1.0f + fast::exp(-value)));
    }
    if (INJECT && tile == 0 && worker < STREAMS) {
        float value = 0.0f;
        for (int h = 0; h < STREAMS; ++h) value += parts[h * PR + LR + worker];
        value *= 1.0f / STREAMS;
        inj[token * STREAMS + worker] = T(2.0f / (1.0f + fast::exp(-value)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint job = worker; job < OUT * PIECES; job += THREADS) {
        const int local = job / PIECES;
        const int piece = job % PIECES;
        const int feature = tile * FEATURES + local / STREAMS;
        const int stream = local % STREAMS;
        const int row = stream * G + feature;
        const int k = piece * STEP;
        float values[STEP];
        const float total = load_vector_tg<T, float, STEP, BITS>(activated + k, values);
        const device uint8_t* codes = (const device uint8_t*)w + row * (LR * BP / PF) + (k / PF) * BP;
        const int group = row * (LR / GS) + k / GS;
        sums[piece * STRIDE + local] = qdot<float, STEP, BITS>(codes, values, float(s[group]), float(b[group]), total);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (worker < OUT) {
        float value = 0.0f;
        for (int piece = 0; piece < PIECES; ++piece) value += sums[piece * STRIDE + worker];
        const int feature = tile * FEATURES + worker / STREAMS;
        const int stream = worker % STREAMS;
        gated[worker] = float(normed[stream * G + feature]) / (1.0f + fast::exp(-value));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (worker < FEATURES) {
        const float left = gated[worker * STREAMS] + gated[worker * STREAMS + 1];
        const float right = gated[worker * STREAMS + 2] + gated[worker * STREAMS + 3];
        out[token * G + tile * FEATURES + worker] = T((left + right) * (1.0f / STREAMS));
    }
""")
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as error:
        _unless_failed_buffer(error)
        return None


_QWEN4_TILED_HC_DOWN_COLUMNS = 16


def _qwen4_tiled_hc_padded_rows(rows):
    if rows <= 4:
        return 8
    return 16


_QWEN4_TILED_HC_SOURCE = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row_in_lane = (lane >> 2 & 4) | (lane >> 1 & 3);
    const uint col_in_lane = ((lane >> 2 & 2) | (lane & 1)) * 4;
    const uint rows = active_rows;
    const uint tile = threadgroup_position_in_grid.x;
    const uint first_col = DOWN ? tile * COLUMNS : tile * 32 + sg * WIDTH;
    constexpr uint groups = K / 64, splits = DOWN ? 8 : 1;
    const auto metadata_at = [&](uint j, uint g) {
        const uint col = row_in_lane + j * 8;
        return DOWN ? (tile * groups + g) * COLUMNS + col : (first_col + col) * groups + g;
    };
    const uint first_group = DOWN ? sg : 0;

    constexpr uint fragment_cols = DOWN && TILE_ROWS == 8 ? COLUMNS : 32;
    constexpr auto descriptor = matmul2d_descriptor(
        TILE_ROWS, fragment_cols, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> mm;
    auto rhs = mm.template get_right_input_cooperative_tensor<bfloat, half, float>();
    // Not decltype(rhs): macOS 27 adds `thread` to it, which MPP's operand traits reject.
    using rhs_t = decltype(mm.template get_right_input_cooperative_tensor<bfloat, half, float>());
    auto lhs = [&](uint offset) {
        return tensor((device bfloat*)x + offset, extents<int, 16, TILE_ROWS>{}, array<int, 2>{1, K});
    };
    auto result = mm.template get_destination_cooperative_tensor<decltype(lhs(0)), rhs_t, float>();
    #pragma unroll
    for (uint i = 0; i < fragment_cols / 2; ++i) result[i] = 0.0f;

    #pragma clang loop unroll(disable)
    for (uint g = first_group; g < groups; g += splits) {
        float scale[4], bias[4];
        #pragma unroll
        for (uint j = 0; j < fragment_cols / 8; ++j) {
            const uint offset = metadata_at(j, g);
            scale[j] = j * 8 < COLUMNS ? float(scales[offset]) : 0;
            bias[j] = j * 8 < COLUMNS ? float(biases[offset]) : 0;
        }
        #pragma unroll
        for (uint k = 0; k < 64; k += 16) {
            #pragma unroll
            for (uint j = 0; j < fragment_cols / 8; ++j) {
                const uint word = j * 8 < COLUMNS ? codes[metadata_at(j, g) * 16 + (k + col_in_lane) / 4] : 0;
                const uchar4 q = as_type<uchar4>(word);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) rhs[4 * j + i] = half(fma(float(q[i]), scale[j], bias[j]));
            }
            auto a = lhs(g * 64 + k);
            mm.run(a, rhs, result);
        }
    }
    threadgroup float tile_out[(DOWN ? 8 * COLUMNS : 4 * 32) * 8];
    const uint row_stride = COLUMNS;
    #pragma unroll
    for (uint i = 0; i < TILE_ROWS * fragment_cols / 32; ++i) {
        // The 8-row fragment keeps the column blocks at their 16-row offsets.
        const uint e = TILE_ROWS == 8 ? (i / 4) * 8 + i % 4 : i;
        const uint row = row_in_lane + 8 * (e >> 2 & 1);
        const uint col = col_in_lane + 16 * (e >> 3) + (e & 3);
        if (row < rows && col < COLUMNS) tile_out[(sg * 8 + row) * row_stride + col] = result[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""

_QWEN4_TILED_HC_DOWN_SOURCE = _QWEN4_TILED_HC_SOURCE + """
    for (uint i = thread_index_in_threadgroup; i < rows * COLUMNS; i += 256) {
        float sum = 0.0f;
        #pragma unroll
        for (uint part = 0; part < 8; ++part) sum += tile_out[part * 8 * COLUMNS + i];
        const float low = float(bfloat(sum)) * 0.25f;
        activated[i / COLUMNS * WIDTH + first_col + i % COLUMNS] = bfloat(low / (1.0f + fast::exp(-low)));
    }
    for (uint i = rows * COLUMNS + thread_index_in_threadgroup; i < TILE_ROWS * COLUMNS; i += 256)
        activated[i / COLUMNS * WIDTH + first_col + i % COLUMNS] = bfloat(0);
"""

_QWEN4_TILED_HC_UP_SOURCE = _QWEN4_TILED_HC_SOURCE + """
    const uint tid = thread_index_in_threadgroup;
    for (uint i = tid; i < rows * 32; i += 128) {
        const uint row = i / 32, feature = tile * 32 + i % 32;
        float sum = 0.0f;
        #pragma unroll
        for (uint stream = 0; stream < 4; ++stream) {
            const float gate = tile_out[(stream * 8 + row) * 32 + i % 32];
            const float norm = float(normed[(row * 4 + stream) * WIDTH + feature]);
            sum += norm / (1.0f + fast::exp(-gate));
        }
        mixed[row * WIDTH + feature] = bfloat(sum * 0.25f);
    }
    if (INJECT && tile == 0 && tid < rows * 4) {
        const uint row = tid / 4, stream = tid % 4;
        float sum = 0.0f;
        #pragma unroll
        for (uint h = 0; h < PARTS; ++h) sum += inj_parts[(row * PARTS + h) * 4 + stream];
        inject[tid] = bfloat(2.0f / (1.0f + fast::exp(-sum * 0.25f)));
    }
"""


# The down tile with the RMS norm, residual fold and injection folded in. Each group of DOWN_SPLITS / 4 simdgroups
# reads one stream of the folded bf16 residual h: it accumulates sum(h^2) and stages bf16(h * (1 + w)) as the matrix
# input, so each stream's FP32 partial is scaled by its 1 / rms after the K loop (the matrix input is rounded before
# that scale; `normed` keeps bf16(h * inv * (1 + w))). Tile t then writes normed, hidden and injection partials for
# its own K / tiles slice.
_QWEN4_TILED_HC_NORM_DOWN_SOURCE = """
    #pragma clang fp contract(off) reassociate(off)
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint row_in_lane = (lane >> 2 & 4) | (lane >> 1 & 3);
    const uint col_in_lane = ((lane >> 2 & 2) | (lane & 1)) * 4;
    const uint rows = active_rows;
    const uint tile = threadgroup_position_in_grid.x;
    constexpr uint THREADS = 32 * DOWN_SPLITS, SPS = DOWN_SPLITS / 4, TILES = WIDTH / COLUMNS, SLICE = K / TILES;
    constexpr uint groups = K / 64, stream_groups = G / 64;
    const uint stream = sg / SPS;
    const auto metadata_at = [&](uint j, uint g) { return (tile * groups + g) * COLUMNS + row_in_lane + j * 8; };
    const auto fold = [&](uint r, uint k) {
        return FOLD ? bfloat(x[r * K + k] + bfloat(branch[r * G + k % G] * weights[r * 4 + k / G])) : x[r * K + k];
    };

    // An 8-row fragment holds every active row; the activations are still padded to TILE_ROWS for the up tile.
    constexpr uint fragment_cols = COLUMNS;
    constexpr auto descriptor = matmul2d_descriptor(
        8, fragment_cols, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> mm;
    auto rhs = mm.template get_right_input_cooperative_tensor<bfloat, half, float>();
    // Not decltype(rhs): macOS 27 adds `thread` to it, which MPP's operand traits reject.
    using rhs_t = decltype(mm.template get_right_input_cooperative_tensor<bfloat, half, float>());
    threadgroup bfloat staged[DOWN_SPLITS][8 * 64];
    threadgroup bfloat* buf = staged[sg];
    auto lhs = [&](uint k) {
        return tensor(buf + k, extents<int, 16, 8>{}, array<int, 2>{1, 64});
    };
    auto result = mm.template get_destination_cooperative_tensor<decltype(lhs(0)), rhs_t, float>();
    #pragma unroll
    for (uint i = 0; i < fragment_cols / 2; ++i) result[i] = 0.0f;

    // Lane l stages row l / 8 (+ 4) and K offsets (l % 8) * 8 .. + 8 of each 64-wide group.
    const uint row_sub = lane / 8, kq = (lane % 8) * 8;
    bfloat4 xr[2][2], br[2][2], wr[2];
    float gate[2], squares[2] = {};
    #pragma unroll
    for (uint p = 0; p < 2; ++p) {
        const uint r = row_sub + 4 * p;
        gate[p] = FOLD && r < rows ? float(weights[r * 4 + stream]) : 0.0f;
    }
    const auto load = [&](uint g) {
        const uint k0 = g * 64 + kq;
        wr[0] = *(const device bfloat4*)(w + k0);
        wr[1] = *(const device bfloat4*)(w + k0 + 4);
        #pragma unroll
        for (uint p = 0; p < 2; ++p) {
            const uint r = row_sub + 4 * p;
            if (r < rows) {
                xr[p][0] = *(const device bfloat4*)(x + r * K + k0);
                xr[p][1] = *(const device bfloat4*)(x + r * K + k0 + 4);
                if (FOLD) {
                    br[p][0] = *(const device bfloat4*)(branch + r * G + k0 % G);
                    br[p][1] = *(const device bfloat4*)(branch + r * G + k0 % G + 4);
                }
            }
        }
    };
    const uint first_group = stream * stream_groups + sg % SPS;
    load(first_group);
    #pragma clang loop unroll(disable)
    for (uint g = first_group; g < (stream + 1) * stream_groups; g += SPS) {
        float scale[4], bias[4];
        #pragma unroll
        for (uint j = 0; j < fragment_cols / 8; ++j) {
            const uint offset = metadata_at(j, g);
            scale[j] = float(scales[offset]);
            bias[j] = float(biases[offset]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint p = 0; p < 2; ++p) {
            const uint r = row_sub + 4 * p;
            bfloat4 out[2] = {bfloat4(0), bfloat4(0)};
            if (r < rows) {
                #pragma unroll
                for (uint h = 0; h < 2; ++h) {
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        const float v = float(FOLD ? bfloat(xr[p][h][i] + bfloat(br[p][h][i] * bfloat(gate[p]))) : xr[p][h][i]);
                        squares[p] = v * v + squares[p];
                        out[h][i] = bfloat(v * (1.0f + float(wr[h][i])));
                    }
                }
            }
            *(threadgroup bfloat4*)(buf + r * 64 + kq) = out[0];
            *(threadgroup bfloat4*)(buf + r * 64 + kq + 4) = out[1];
        }
        if (g + SPS < (stream + 1) * stream_groups) load(g + SPS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0; k < 64; k += 16) {
            #pragma unroll
            for (uint j = 0; j < fragment_cols / 8; ++j) {
                const uchar4 q = as_type<uchar4>(codes[metadata_at(j, g) * 16 + (k + col_in_lane) / 4]);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) rhs[4 * j + i] = half(fma(float(q[i]), scale[j], bias[j]));
            }
            auto a = lhs(k);
            mm.run(a, rhs, result);
        }
    }

    threadgroup float tile_out[DOWN_SPLITS * COLUMNS * 8];
    threadgroup float square_parts[DOWN_SPLITS][8];
    threadgroup float inv[4][8];
    #pragma unroll
    for (uint i = 0; i < 8 * fragment_cols / 32; ++i) {
        const uint e = (i / 4) * 8 + i % 4;
        const uint row = row_in_lane + 8 * (e >> 2 & 1);
        const uint col = col_in_lane + 16 * (e >> 3) + (e & 3);
        if (row < rows && col < COLUMNS) tile_out[(sg * 8 + row) * COLUMNS + col] = result[e];
    }
    #pragma unroll
    for (uint p = 0; p < 2; ++p) {
        float s = squares[p];
        #pragma unroll
        for (ushort d = 1; d < 8; d <<= 1) s += simd_shuffle_xor(s, d);
        if (lane % 8 == 0) square_parts[sg][row_sub + 4 * p] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float total = 0.0f;
        for (uint part = 0; part < SPS; ++part) total += square_parts[tid / 8 * SPS + part][tid % 8];
        inv[tid / 8][tid % 8] = metal::precise::rsqrt(total * inv_n + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < rows * COLUMNS; i += THREADS) {
        float sum = 0.0f;
        #pragma unroll
        for (uint part = 0; part < DOWN_SPLITS; ++part)
            sum += tile_out[part * 8 * COLUMNS + i] * inv[part / SPS][i / COLUMNS];
        const float low = float(bfloat(sum)) * 0.25f;
        activated[i / COLUMNS * WIDTH + tile * COLUMNS + i % COLUMNS] = bfloat(low / (1.0f + fast::exp(-low)));
    }
    for (uint i = rows * COLUMNS + tid; i < TILE_ROWS * COLUMNS; i += THREADS)
        activated[i / COLUMNS * WIDTH + tile * COLUMNS + i % COLUMNS] = bfloat(0);

    threadgroup float dots[DOWN_SPLITS][8 * 4];
    const uint first = tile * SLICE;
    for (uint r = 0; r < rows; ++r) {
        float dot[4] = {};
        for (uint k = first + tid; k < first + SLICE; k += THREADS) {
            const bfloat h = fold(r, k);
            const bfloat nv = bfloat((float(h) * inv[first / G][r]) * (1.0f + float(w[k])));
            normed[r * K + k] = nv;
            if (FOLD) hidden[r * K + k] = h;
            if (INJECT) {
                const float v = float(nv);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint g = j * (K / IGS) + k / IGS;
                    dot[j] += v * fma(float(((const device uint8_t*)wi)[j * K + k]), float(si[g]), float(bi[g]));
                }
            }
        }
        if (INJECT) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const float d = simd_sum(dot[j]);
                if (lane == 0) dots[sg][r * 4 + j] = d;
            }
        }
    }
    if (INJECT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < rows * 4) {
            float total = 0.0f;
            for (uint part = 0; part < DOWN_SPLITS; ++part) total += dots[part][tid];
            inj_parts[(tid / 4 * TILES + tile) * 4 + tid % 4] = total;
        }
    }
"""
_QWEN4_TILED_HC_FUSED_SPLITS = 16
_QWEN4_TILED_HC_UNUSED = mx.zeros((8,), mx.bfloat16)


def _qwen4_tiled_hc_kernels():
    return _qwen4_tiled_hc_build_kernels() if nax.nax_available() else None


@functools.cache
def _qwen4_tiled_hc_build_kernels():
    header = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;"
    inputs = ["x", "codes", "scales", "biases", "active_rows"]
    down = mx.fast.metal_kernel(
        name = "unsloth_qwen4_hc_tiled_down", header = header, source = _QWEN4_TILED_HC_DOWN_SOURCE,
        input_names = inputs, output_names = ["activated"],
    )
    up = mx.fast.metal_kernel(
        name = "unsloth_qwen4_hc_tiled_up", header = header, source = _QWEN4_TILED_HC_UP_SOURCE,
        input_names = [*inputs, "normed", "inj_parts"], output_names = ["mixed", "inject"],
    )
    fused = mx.fast.metal_kernel(
        name = "unsloth_qwen4_hc_tiled_norm_down", header = header, source = _QWEN4_TILED_HC_NORM_DOWN_SOURCE,
        input_names = ["x", "branch", "weights", "w", "inv_n", "eps", "codes", "scales", "biases",
                       "wi", "si", "bi", "active_rows"],
        output_names = ["activated", "normed", "inj_parts", "hidden"],
    )
    return down, up, fused


def _qwen4_tiled_hc_down_operands(down):
    operands = down.weight, down.scales, down.biases
    held = vars(down).get("_unsloth_hc_down_operands")
    if held is not None and all(a is b for a, b in zip(operands, held[0])):
        return held[1]
    weight, scales, biases = operands
    groups = scales.shape[-1]
    packed = (
        mx.contiguous(weight.reshape(-1, _QWEN4_TILED_HC_DOWN_COLUMNS, groups, 16).transpose(0, 2, 1, 3)),
        mx.contiguous(scales.reshape(-1, _QWEN4_TILED_HC_DOWN_COLUMNS, groups).transpose(0, 2, 1)),
        mx.contiguous(biases.reshape(-1, _QWEN4_TILED_HC_DOWN_COLUMNS, groups).transpose(0, 2, 1)),
    )
    vars(down)["_unsloth_hc_down_operands"] = operands, packed
    return packed


def _qwen4_tiled_hc_up(low_rows, normed, inj_parts, up, inject, kernels, rows, padded_rows, parts):
    rank, width = low_rows.shape[-1], normed.shape[-1] // 4
    return kernels[1](
        inputs = [low_rows, up.weight, up.scales, up.biases, rows, normed, inj_parts],
        template = [("K", rank), ("WIDTH", width), ("COLUMNS", 32), ("DOWN", False), ("TILE_ROWS", padded_rows),
                    ("INJECT", inject), ("PARTS", parts)],
        grid = (128 * (width // 32), 1, 1), threadgroup = (128, 1, 1),
        output_shapes = [(1, rows, width), (1, rows, 4) if inject else (1,)],
        output_dtypes = [mx.bfloat16, mx.bfloat16],
    )


def _qwen4_tiled_hc_project(normed, inj_parts, down, up, inject, kernels, rows):
    if rows > 8:  # `tile_out`, its `sg * 8 + row` store and the `_QWEN4_TILED_HC_DOWN_SOURCE` reduction hold eight rows
        raise ValueError(f"the tiled Qwen4 HC projection takes at most 8 rows, got {rows}")
    rank, width = down.weight.shape[0], normed.shape[-1] // 4
    padded_rows = normed.shape[1]
    low_rows = kernels[0](
        inputs = [normed.reshape(padded_rows, 4 * width), *_qwen4_tiled_hc_down_operands(down), rows],
        template = [("K", 4 * width), ("WIDTH", rank), ("COLUMNS", _QWEN4_TILED_HC_DOWN_COLUMNS), ("DOWN", True),
                    ("TILE_ROWS", padded_rows)],
        grid = (256 * (rank // _QWEN4_TILED_HC_DOWN_COLUMNS), 1, 1), threadgroup = (256, 1, 1),
        output_shapes = [(padded_rows, rank)], output_dtypes = [mx.bfloat16],
    )[0]
    return _qwen4_tiled_hc_up(low_rows, normed, inj_parts, up, inject, kernels, rows, padded_rows, 4)


def _qwen4_tiled_hc_fused_fits(width, rank):
    """Whether `_qwen4_tiled_hc_fused_project` takes a hidden width and low rank: each tile's K slice must stay inside one stream."""
    tiles, k = rank // _QWEN4_TILED_HC_DOWN_COLUMNS, 4 * width
    return rank % _QWEN4_TILED_HC_DOWN_COLUMNS == 0 and k % tiles == 0 and width % (k // tiles) == 0 and width % 256 == 0


def _qwen4_tiled_hc_fused_project(x, folded, norm, constants, down, up, injection, kernels):
    """Norm, residual fold, down projection, up projection and mix for up to 8 tiled rows in two launches.

    `folded` is (branch, weights) or None; `injection` the 8-bit block injection projection or None. Returns the
    mixed rows, the folded hidden rows (None without `folded`) and the injection gates (None without `injection`).
    """
    rows, k = x.size // x.shape[-1], x.shape[-1]
    if rows > 8:  # the fused tile stages one 8-row fragment
        raise ValueError(f"the tiled Qwen4 HC projection takes at most 8 rows, got {rows}")
    rank, width = down.weight.shape[0], k // 4
    padded_rows, tiles = _qwen4_tiled_hc_padded_rows(rows), rank // _QWEN4_TILED_HC_DOWN_COLUMNS
    if not _qwen4_tiled_hc_fused_fits(width, rank):
        raise ValueError(f"a tile's K slice must stay inside one stream, got width {width} and rank {rank}")
    branch, weights = folded or (_QWEN4_TILED_HC_UNUSED, _QWEN4_TILED_HC_UNUSED)
    inject = injection is not None
    wi, si, bi = (injection.weight, injection.scales, injection.biases) if inject else (_QWEN4_TILED_HC_UNUSED,) * 3
    low_rows, normed, inj_parts, hidden = kernels[2](
        inputs = [x, branch, weights, norm, *constants, *_qwen4_tiled_hc_down_operands(down), wi, si, bi, rows],
        template = [("G", width), ("K", k), ("WIDTH", rank), ("COLUMNS", _QWEN4_TILED_HC_DOWN_COLUMNS), ("TILE_ROWS", padded_rows),
                    ("DOWN_SPLITS", _QWEN4_TILED_HC_FUSED_SPLITS), ("FOLD", folded is not None), ("INJECT", inject),
                    ("IGS", injection.group_size if inject else 64)],
        grid = (32 * _QWEN4_TILED_HC_FUSED_SPLITS * tiles, 1, 1), threadgroup = (32 * _QWEN4_TILED_HC_FUSED_SPLITS, 1, 1),
        output_shapes = [(padded_rows, rank), (1, rows, k), (rows, tiles, 4) if inject else (1,),
                         (1, rows, k) if folded is not None else (1,)],
        output_dtypes = [mx.bfloat16, mx.bfloat16, mx.float32, mx.bfloat16],
    )
    mixed, gates = _qwen4_tiled_hc_up(low_rows, normed, inj_parts, up, inject, kernels, rows, padded_rows, tiles)
    return mixed, hidden if folded is not None else None, gates if inject else None


# SIMD-group-matrix HC tile for GPUs without tensor units. Each 8x8 fragment is C^T = W x^T: lane (fm, fn) holds weight
# column fm and two K positions of its 16 contiguous code bytes, and the staged rows use the same K order.
_QWEN4_SG_HC_COMMON = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint fm = (lane >> 2 & 4) | (lane >> 1 & 3);
    const uint fn = ((lane >> 2 & 2) | (lane & 1)) * 2;
    const uint row0 = 8 * threadgroup_position_in_grid.y;
    const uint rows = min(8u, uint(active_rows) - row0);
    const uint tile = threadgroup_position_in_grid.x;
    typedef vec<bfloat16_t, 4> b4;
    const auto code_pair = [&](uint4 q, uint s) {
        const uint word = q[s / 2] >> ((s & 1) * 16);
        return float2(float(word & 0xFF), float(word >> 8 & 0xFF));
    };
"""

_QWEN4_SG_HC_NORM_DOWN_SOURCE = "#pragma clang fp contract(off) reassociate(off)\n" + _QWEN4_SG_HC_COMMON + """
    constexpr uint THREADS = 32 * SPLITS, SPS = SPLITS / 4, TILES = WIDTH / COLUMNS, SLICE = K / TILES;
    constexpr uint NF = COLUMNS / 8, groups = K / 64, stream_groups = G / 64;
    const uint stream = sg / SPS;
    threadgroup bfloat16_t staged[SPLITS][8 * 64];
    threadgroup bfloat16_t* buf = staged[sg];
    simdgroup_float8x8 acc[NF];
    for (uint f = 0; f < NF; ++f) acc[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint row_sub = lane / 8, kq = (lane % 8) * 8;
    b4 xr[2][2], br[2][2], wr[2];
    bfloat16_t gate[2];
    float squares[2] = {0.0f, 0.0f};
    for (uint p = 0; p < 2; ++p) {
        const uint r = row_sub + 4 * p;
        gate[p] = FOLD && r < rows ? weights[(row0 + r) * 4 + stream] : bfloat16_t(0.0f);
    }
    const auto load = [&](uint g) {
        const uint k0 = g * 64 + kq;
        wr[0] = *(const device b4*)(w + k0);
        wr[1] = *(const device b4*)(w + k0 + 4);
        for (uint p = 0; p < 2; ++p) {
            const uint r = row_sub + 4 * p;
            if (r < rows) {
                xr[p][0] = *(const device b4*)(x + (row0 + r) * K + k0);
                xr[p][1] = *(const device b4*)(x + (row0 + r) * K + k0 + 4);
                if (FOLD) {
                    br[p][0] = *(const device b4*)(branch + (row0 + r) * G + k0 % G);
                    br[p][1] = *(const device b4*)(branch + (row0 + r) * G + k0 % G + 4);
                }
            }
        }
    };
    const uint first_group = stream * stream_groups + sg % SPS;
    load(first_group);
    for (uint g = first_group; g < (stream + 1) * stream_groups; g += SPS) {
        uint4 q[NF];
        float scale[NF], bias[NF];
        for (uint f = 0; f < NF; ++f) {
            const uint n = tile * COLUMNS + f * 8 + fm;
            q[f] = *(const device uint4*)((const device uint8_t*)codes + n * K + g * 64 + 8 * fn);
            scale[f] = float(scales[n * groups + g]);
            bias[f] = float(biases[n * groups + g]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p = 0; p < 2; ++p) {
            const uint r = row_sub + 4 * p;
            for (uint h = 0; h < 2; ++h) {
                for (uint i = 0; i < 4; ++i) {
                    bfloat16_t out = bfloat16_t(0.0f);
                    if (r < rows) {
                        const bfloat16_t hv = FOLD ? bfloat16_t(xr[p][h][i] + bfloat16_t(br[p][h][i] * gate[p])) : xr[p][h][i];
                        const float v = float(hv);
                        squares[p] += v * v;
                        out = bfloat16_t(v * (1.0f + float(wr[h][i])));
                    }
                    const uint k = kq + 4 * h + i;
                    buf[((k >> 1 & 7) * 8 + (k >> 4) * 2 + (k & 1)) * 8 + r] = out;
                }
            }
        }
        if (g + SPS < (stream + 1) * stream_groups) load(g + SPS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0; s < 8; ++s) {
            simdgroup_float8x8 b;
            b.thread_elements()[0] = float(buf[(s * 8 + fm) * 8 + fn]);
            b.thread_elements()[1] = float(buf[(s * 8 + fm) * 8 + fn + 1]);
            for (uint f = 0; f < NF; ++f) {
                simdgroup_float8x8 a;
                const float2 c = code_pair(q[f], s);
                a.thread_elements()[0] = fma(c.x, scale[f], bias[f]);
                a.thread_elements()[1] = fma(c.y, scale[f], bias[f]);
                simdgroup_multiply_accumulate(acc[f], a, b, acc[f]);
            }
        }
    }

    threadgroup float tile_out[SPLITS * COLUMNS * 8];
    threadgroup float square_parts[SPLITS][8];
    threadgroup float inv[4][8];
    for (uint f = 0; f < NF; ++f) {
        tile_out[(sg * COLUMNS + f * 8 + fm) * 8 + fn] = acc[f].thread_elements()[0];
        tile_out[(sg * COLUMNS + f * 8 + fm) * 8 + fn + 1] = acc[f].thread_elements()[1];
    }
    for (uint p = 0; p < 2; ++p) {
        float s = squares[p];
        for (ushort d = 1; d < 8; d <<= 1) s += simd_shuffle_xor(s, d);
        if (lane % 8 == 0) square_parts[sg][row_sub + 4 * p] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float total = 0.0f;
        for (uint part = 0; part < SPS; ++part) total += square_parts[tid / 8 * SPS + part][tid % 8];
        inv[tid / 8][tid % 8] = metal::precise::rsqrt(total * inv_n + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 8 * COLUMNS; i += THREADS) {
        const uint r = i / COLUMNS, c = i % COLUMNS;
        float low = 0.0f;
        if (r < rows) {
            for (uint part = 0; part < SPLITS; ++part)
                low += tile_out[(part * COLUMNS + c) * 8 + r] * inv[part / SPS][r];
            low *= 0.25f;
        }
        activated[(row0 + r) * WIDTH + tile * COLUMNS + c] = bfloat16_t(low / (1.0f + fast::exp(-low)));
    }

    threadgroup float dots[SPLITS][8 * 4];
    const uint first = tile * SLICE;
    for (uint r = 0; r < rows; ++r) {
        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = first + tid; k < first + SLICE; k += THREADS) {
            const bfloat16_t h = FOLD ? bfloat16_t(x[(row0 + r) * K + k] + bfloat16_t(branch[(row0 + r) * G + k % G] * weights[(row0 + r) * 4 + k / G])) : x[(row0 + r) * K + k];
            const bfloat16_t nv = bfloat16_t((float(h) * inv[k / G][r]) * (1.0f + float(w[k])));
            normed[(row0 + r) * K + k] = nv;
            if (FOLD) hidden[(row0 + r) * K + k] = h;
            if (INJECT) {
                const float v = float(nv);
                for (uint j = 0; j < 4; ++j) {
                    const uint q = j * (K / IGS) + k / IGS;
                    dot[j] += v * fma(float(((const device uint8_t*)wi)[j * K + k]), float(si[q]), float(bi[q]));
                }
            }
        }
        if (INJECT) {
            for (uint j = 0; j < 4; ++j) {
                const float d = simd_sum(dot[j]);
                if (lane == 0) dots[sg][r * 4 + j] = d;
            }
        }
    }
    if (INJECT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < rows * 4) {
            float total = 0.0f;
            for (uint part = 0; part < SPLITS; ++part) total += dots[part][tid];
            inj_parts[((row0 + tid / 4) * TILES + tile) * 4 + tid % 4] = total;
        }
    }
"""

_QWEN4_SG_HC_UP_SOURCE = _QWEN4_SG_HC_COMMON + """
    constexpr uint groups = K / 64;
    threadgroup bfloat16_t staged[K * 8];
    for (uint i = tid; i < K * 8; i += 128) {
        const uint r = i / K, k = i % K, kp = k % 64;
        staged[(((k / 64) * 8 + (kp >> 1 & 7)) * 8 + (kp >> 4) * 2 + (kp & 1)) * 8 + r] = x[(row0 + r) * K + k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc[4];
    for (uint f = 0; f < 4; ++f) acc[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = 0; g < groups; ++g) {
        uint4 q[4];
        float scale[4], bias[4];
        for (uint f = 0; f < 4; ++f) {
            const uint n = sg * WIDTH + tile * 32 + f * 8 + fm;
            q[f] = *(const device uint4*)((const device uint8_t*)codes + n * K + g * 64 + 8 * fn);
            scale[f] = float(scales[n * groups + g]);
            bias[f] = float(biases[n * groups + g]);
        }
        for (uint s = 0; s < 8; ++s) {
            simdgroup_float8x8 b;
            const uint at = ((g * 8 + s) * 8 + fm) * 8 + fn;
            b.thread_elements()[0] = float(staged[at]);
            b.thread_elements()[1] = float(staged[at + 1]);
            for (uint f = 0; f < 4; ++f) {
                simdgroup_float8x8 a;
                const float2 c = code_pair(q[f], s);
                a.thread_elements()[0] = fma(c.x, scale[f], bias[f]);
                a.thread_elements()[1] = fma(c.y, scale[f], bias[f]);
                simdgroup_multiply_accumulate(acc[f], a, b, acc[f]);
            }
        }
    }
    threadgroup float tile_out[4 * 32 * 8];
    for (uint f = 0; f < 4; ++f) {
        tile_out[(sg * 32 + f * 8 + fm) * 8 + fn] = acc[f].thread_elements()[0];
        tile_out[(sg * 32 + f * 8 + fm) * 8 + fn + 1] = acc[f].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < rows * 32; i += 128) {
        const uint row = i / 32, feature = tile * 32 + i % 32;
        float gated[4];
        for (uint stream = 0; stream < 4; ++stream) {
            const float value = tile_out[(stream * 32 + i % 32) * 8 + row];
            gated[stream] = float(normed[((row0 + row) * 4 + stream) * WIDTH + feature]) / (1.0f + fast::exp(-value));
        }
        mixed[(row0 + row) * WIDTH + feature] = bfloat16_t(((gated[0] + gated[1]) + (gated[2] + gated[3])) * 0.25f);
    }
    if (INJECT && tile == 0 && tid < rows * 4) {
        float sum = 0.0f;
        for (uint h = 0; h < PARTS; ++h) sum += inj_parts[((row0 + tid / 4) * PARTS + h) * 4 + tid % 4];
        inject[row0 * 4 + tid] = bfloat16_t(2.0f / (1.0f + fast::exp(-sum * 0.25f)));
    }
"""
_QWEN4_SG_HC_SPLITS = 16
_QWEN4_SG_HC_COLUMNS = 8
_QWEN4_SG_HC_ROWS = tuple(range(6, 33))   # below six rows the padded tile saves no round time over the per-row reads


def _qwen4_sg_hc_fits(width, rank):
    # Each tile's normalize slice stays inside one stream; the up kernel stages every row of the low rank.
    tiles = rank // _QWEN4_SG_HC_COLUMNS
    return rank % 64 == 0 and rank <= 1024 and width % 64 == 0 and 4 * width % tiles == 0 and width % (4 * width // tiles) == 0


@functools.cache
def _qwen4_sg_hc_kernels():
    if nax.nax_available() or not _simd_matrix_gpu():
        return None
    try:
        header = "#include <metal_simdgroup_matrix>\n"
        down = mx.fast.metal_kernel(
            name = "unsloth_qwen4_hc_sg_norm_down", header = header, source = _QWEN4_SG_HC_NORM_DOWN_SOURCE,
            input_names = ["x", "branch", "weights", "w", "inv_n", "eps", "codes", "scales", "biases",
                           "wi", "si", "bi", "active_rows"],
            output_names = ["activated", "normed", "inj_parts", "hidden"], compile_options = _QWEN4_SAFE_MATH,
        )
        up = mx.fast.metal_kernel(
            name = "unsloth_qwen4_hc_sg_up", header = header, source = _QWEN4_SG_HC_UP_SOURCE,
            input_names = ["x", "codes", "scales", "biases", "active_rows", "normed", "inj_parts"],
            output_names = ["mixed", "inject"], compile_options = _QWEN4_SAFE_MATH,
        )
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as error:
        _unless_failed_buffer(error)
        return None
    return down, up


def _qwen4_sg_hc_project(x, folded, norm, constants, down, up, injection, kernels, unused):
    """`_qwen4_tiled_hc_fused_project` on SIMD-group matrices: one 8-row tile per row block, one weight read per tile."""
    rows, k = x.size // x.shape[-1], x.shape[-1]
    rank, width, columns = down.weight.shape[0], k // 4, _QWEN4_SG_HC_COLUMNS
    tiles, blocks = rank // columns, -(-rows // 8)
    branch, weights = folded or (unused, unused)
    inject = injection is not None
    wi, si, bi = (injection.weight, injection.scales, injection.biases) if inject else (unused,) * 3
    low_rows, normed, inj_parts, hidden = kernels[0](
        inputs = [x, branch, weights, norm, *constants, down.weight, down.scales, down.biases, wi, si, bi, rows],
        template = [("G", width), ("K", k), ("WIDTH", rank), ("COLUMNS", columns), ("SPLITS", _QWEN4_SG_HC_SPLITS),
                    ("FOLD", folded is not None), ("INJECT", inject), ("IGS", injection.group_size if inject else 64)],
        grid = (32 * _QWEN4_SG_HC_SPLITS * tiles, blocks, 1), threadgroup = (32 * _QWEN4_SG_HC_SPLITS, 1, 1),
        output_shapes = [(8 * blocks, rank), x.shape, (rows, tiles, 4) if inject else (1,),
                         x.shape if folded is not None else (1,)],
        output_dtypes = [mx.bfloat16, mx.bfloat16, mx.float32, mx.bfloat16],
    )
    mixed, gates = kernels[1](
        inputs = [low_rows, up.weight, up.scales, up.biases, rows, normed, inj_parts],
        template = [("K", rank), ("WIDTH", width), ("INJECT", inject), ("PARTS", tiles)],
        grid = (128 * (width // 32), blocks, 1), threadgroup = (128, 1, 1),
        output_shapes = [(*x.shape[:-1], width), (*x.shape[:-1], 4) if inject else (1,)],
        output_dtypes = [mx.bfloat16, mx.bfloat16],
    )
    return mixed, hidden if folded is not None else None, gates if inject else None


def _qwen4_fast_hc_plan(module):
    exact = vars(module).get("_unsloth_qwen4_decode_plan")
    down, up = module.input_mix_weight_down, module.input_mix_weight_up
    inject = "block_inject_weight" in module
    projection = module.block_inject_weight if inject else None
    g, streams, lr = module.hidden_size, module.hc_count, down.weight.shape[0]
    affine_bits, affine_groups = (2, 3, 4, 5, 6, 8), (32, 64, 128)
    if (exact is None or exact.bounded is None or module.training or exact.dtype != mx.bfloat16
            or streams != 4 or g % 512 or exact.width != streams * g
            or down.mode != "affine" or up.mode != "affine"
            or down.bits not in affine_bits or down.group_size not in affine_groups
            or up.bits not in affine_bits or up.group_size not in affine_groups
            or streams * g * down.bits % 32 or down.weight.shape != (lr, streams * g * down.bits // 32)
            or down.scales.shape != (lr, streams * g // down.group_size)
            or down.biases.shape != down.scales.shape
            or lr * up.bits % 32 or up.weight.shape != (streams * g, lr * up.bits // 32)
            or lr % up.group_size or up.scales.shape != (streams * g, lr // up.group_size)
            or up.biases.shape != up.scales.shape
            or inject and (not _qwen4_inject_qmv(projection, streams, streams * g, mx.bfloat16)
                           or projection.scales.shape != (streams, streams * g // projection.group_size)
                           or projection.biases.shape != projection.scales.shape)):
        return None
    pf = _values_per_thread("affine", up.bits, False)
    step = pf * 2 if lr % (pf * 2) == 0 and up.group_size % (pf * 2) == 0 else pf
    out, threads = 64, 320
    pieces = lr // step
    mix = _qwen4_fast_hc_kernel()
    norm_down = {1: _qwen4_fast_hc_down(1), 2: _qwen4_fast_hc_down(2), 4: _qwen4_fast_hc_down(4)} if mix is not None else None
    narrow = (mix is not None and all(kernel is not None for kernel in norm_down.values())
              and not (lr % step or up.group_size % step or (g * streams) % out or g > 256 * (lr // 32 + inject))
              and pieces * (out + 1) * 4 + lr * 2 + out * 4 <= 32768)
    wide = (_qwen4_wide_hc_kernels() if lr % 32 == 0 and 32 * lr + 6144 <= 32768 else None)
    # The up kernel stages 8 bf16 activation rows of `lr` per row block beside 6 KB of weight and output tiles.
    wide_rows = min(_QWEN4_FAST_HC_MAX_ROWS, 8 * ((32768 - 6144) // (16 * lr)))
    tiled = (_qwen4_tiled_hc_kernels() if wide is not None
             and (down.bits, down.group_size, up.bits, up.group_size) == (8, 64, 8, 64) else None)
    fused = tiled is not None and _qwen4_tiled_hc_fused_fits(g, lr) and (not inject or projection.bits == 8)
    sg = (_qwen4_sg_hc_kernels() if tiled is None and narrow and _qwen4_sg_hc_fits(g, lr)
          and (down.bits, down.group_size, up.bits, up.group_size) == (8, 64, 8, 64)
          and (not inject or projection.bits == 8) else None)
    if not narrow and wide is None:
        return None
    wide_min = _QWEN4_FAST_HC_WIDE_MIN_NAX if nax._nax_gpu() else _QWEN4_FAST_HC_WIDE_MIN_SIMD
    unused = mx.zeros((8,), mx.bfloat16)
    unused_f32 = mx.zeros((8,), mx.float32)
    constants = [_qwen4_scalar(1.0 / g, mx.float32), _qwen4_scalar(module.hc_norm.eps, mx.float32)]
    base_template = [("T", mx.bfloat16), ("G", g), ("STREAMS", streams), ("LR", lr), ("INJECT", inject)]
    down_quant = (down.bits, down.group_size)
    up_quant = (up.bits, up.group_size)
    inj_quant = (projection.bits, projection.group_size) if inject else None
    key = (g, streams, lr, down_quant, up_quant, inj_quant)
    ibits, igs = (inj_quant[0], inj_quant[1]) if inject else (4, 32)
    down_template = [*base_template, ("BITS", down.bits), ("GS", down.group_size), ("IBITS", ibits), ("IGS", igs)]
    up_template = [*base_template, ("BITS", up.bits), ("GS", up.group_size),
                   ("STEP", step), ("OUT", out), ("THREADS", threads)]
    wide_norm_template = [("T", mx.bfloat16), ("G", g), ("STREAMS", streams),
                          ("INJECT", inject), ("IBITS", ibits), ("IGS", igs)]
    wide_up_template = [("T", mx.bfloat16), ("G", g), ("STREAMS", streams), ("K", lr),
                        ("GS", up.group_size), ("BITS", up.bits), ("INJECT", inject), ("NSG", 8)]
    tiles = (g * streams) // out

    def launch(x, folded):
        rows = x.size // x.shape[-1]
        use_tiled = tiled is not None and x.shape[0] == 1 and rows in _QWEN4_TILED_HC_ROWS
        use_wide = wide is not None and wide_min <= rows <= wide_rows
        n, d, u = module.hc_norm, module.input_mix_weight_down, module.input_mix_weight_up
        # The fused and SIMD-group tiles read the norm weight and folded branch as bf16 vectors.
        bf16 = n.weight.dtype == mx.bfloat16 and (folded is None or folded[0].dtype == mx.bfloat16)
        use_sg = sg is not None and rows in _QWEN4_SG_HC_ROWS and bf16
        if not (use_tiled or use_wide or use_sg) and (not narrow or rows > 9):
            return None
        use_fused = use_tiled and fused and bf16
        verdict_key = (*key, rows, folded is not None, use_wide, use_tiled, use_fused, use_sg)
        # A fused tile that failed to build or verify keeps the three-launch tile.
        if use_fused and _QWEN4_FAST_HC_VERDICTS.get(verdict_key) is False:
            use_fused = False
            verdict_key = verdict_key[:-2] + (False, use_sg)
        if _QWEN4_FAST_HC_VERDICTS.get(verdict_key) is False:
            return None
        branch, weights, hidden = folded or (unused, unused, x)
        if use_sg:
            mixed, h, injection = _qwen4_sg_hc_project(
                hidden, folded[:2] if folded else None, n.weight, constants, d, u, projection if inject else None, sg, unused)
        elif use_fused:
            try:
                mixed, h, injection = _qwen4_tiled_hc_fused_project(
                    hidden, folded[:2] if folded else None, n.weight, constants, d, u, projection if inject else None, tiled)
            except (RuntimeError, ValueError) as error:
                _unless_failed_buffer(error)
                _QWEN4_FAST_HC_VERDICTS[verdict_key] = False
                return launch(x, folded)
        elif use_tiled or use_wide:
            norm_inj, up_mat = wide
            padded_rows = _qwen4_tiled_hc_padded_rows(rows) if use_tiled else 0
            bm = -(-rows // 8)
            normed, inj_parts, h = norm_inj(
                inputs = [hidden, branch, weights, n.weight, *constants,
                          *((projection.weight, projection.scales, projection.biases) if inject else (unused,) * 3)],
                template = [*wide_norm_template, ("FOLD", folded is not None), ("PAD_ROWS", rows if use_tiled else 1), ("TILE_ROWS", padded_rows)],
                grid = (256, streams, rows), threadgroup = (256, 1, 1),
                output_shapes = [(1, padded_rows, x.shape[-1]) if use_tiled else x.shape,
                                 (rows, streams, streams) if inject else (1,), x.shape if folded else (1,)],
                output_dtypes = [x.dtype, mx.float32, x.dtype])
            if use_tiled:
                mixed, injection = _qwen4_tiled_hc_project(normed, inj_parts, d, u, inject, tiled, rows)
            else:
                down_out = mx.quantized_matmul(
                    normed, d.weight, d.scales, d.biases, transpose = True, group_size = d.group_size, bits = d.bits)
                mixed, injection = up_mat(
                    inputs = [down_out, inj_parts if inject else unused_f32, normed, u.weight, u.scales, u.biases],
                    template = [*wide_up_template, ("BM", bm), ("ROWS_TOTAL", rows)],
                    grid = (256 * (g // 16), 1, 1), threadgroup = (256, 1, 1),
                    output_shapes = [(*x.shape[:-1], g), (*x.shape[:-1], streams) if inject else (1,)],
                    output_dtypes = [x.dtype] * 2)
        else:
            reuse = 4 if rows > 4 else 2 if rows >= 3 else 1
            row_template = [] if reuse == 1 else [("NSG", 8), ("THREADS", 256), ("ROWS", reuse)]
            normed, parts, h = norm_down[reuse](
                inputs = [hidden, branch, weights, n.weight, *constants, d.weight, d.scales, d.biases,
                          *((projection.weight, projection.scales, projection.biases) if inject else (unused,) * 3)],
                template = [*down_template, *row_template, ("FOLD", folded is not None), ("N", x.dtype)],
                grid = (256, streams * (lr // (8 * reuse) + inject), rows), threadgroup = (256, 1, 1),
                output_shapes = [x.shape, (rows, streams, lr + streams), x.shape if folded else (1,)],
                output_dtypes = [x.dtype, mx.float32, x.dtype])
            mixed, injection = mix(
                inputs = [parts, normed, u.weight, u.scales, u.biases],
                template = up_template, grid = (threads * tiles, rows, 1),
                threadgroup = (threads, 1, 1), output_shapes = [(*x.shape[:-1], g),
                                                                 (*x.shape[:-1], streams) if inject else (1,)],
                output_dtypes = [x.dtype] * 2)
        output = (mixed, h if folded else x, injection) if inject else mixed
        if verdict_key not in _QWEN4_FAST_HC_VERDICTS:
            _staged_ready()
            try:
                leaves = output if inject else (output,)
                good = _settled(
                    all(bool(mx.all(mx.isfinite(value)).item()) for value in leaves)
                    and (not inject or bool(mx.all((injection >= 0) & (injection <= 2)).item()))
                )
            except (RuntimeError, ValueError) as error:
                _unless_failed_buffer(error)
                good = False
            _QWEN4_FAST_HC_VERDICTS[verdict_key] = good
            if not good:
                return launch(x, folded) if use_fused else None
        return output

    launch._min_rows = 1 if narrow else (min((wide_min, *_QWEN4_TILED_HC_ROWS)) if tiled is not None else wide_min)
    launch._max_rows = max((wide_rows if wide is not None else 9, *(_QWEN4_SG_HC_ROWS if sg is not None else ())))
    return launch


def _qwen4_fast_hc_read(forward, module, x):
    fallback = forward._unsloth_qwen4_fast_hc_native
    plan = vars(module).get("_unsloth_qwen4_fast_hc_plan")
    exact = vars(module).get("_unsloth_qwen4_decode_plan")
    rows = x.size // x.shape[-1] if exact is not None and x.ndim == 3 and x.shape[-1] == exact.width else 0
    if (plan is None or not getattr(_VERIFY_STATE, "lane", False) or module.training
            or not module.input_mix_weight_down.__dict__.get("_unsloth_lane_verify_scopes")
            or not getattr(plan, "_min_rows", 1) <= rows <= getattr(plan, "_max_rows", 9) or x.dtype != mx.bfloat16):
        return fallback(module, x)
    pending = _qwen4_pending_inject(x) if exact.fold else None
    folded = ((pending[0], pending[2], pending[1])
              if pending is not None and pending[2].shape[-1] == exact.streams else None)
    try:
        output = plan(x, folded)
    except (RuntimeError, ValueError) as error:
        _unless_failed_buffer(error)
        return fallback(module, x)
    if output is None:
        return fallback(module, x)
    _QWEN4_LAST_INJECT.slot = None
    return _record_layer_tap(module, output)


@contextmanager
def fast_qwen4_hc(model, *, _modules = None):
    """Fast Verify's Qwen4-Exp read: short FP32 chunks and one rounded stream mix, or at wide widths a quantized
    matmul down projection and a matrix-tile up projection and mix.

    Only the speculative lane scope owns these plans. Eligibility is settled on entry, as in fused_qwen4_decode;
    the target's per-call lane marker keeps concurrent plain and exact calls on their original route.
    """
    changed, forward = [], None
    try:
        with _QWEN4_DECODE_LOCK:
            language = sys.modules.get("mlx_vlm.models.qwen4_exp.language")
            target = getattr(language, "_QWEN4_BATCH_INVARIANT_FORWARD", None)
            hook = vars(target).get("_hyper_connection") if target is not None else None
            if (target is not None and _fast_verify_held(model)
                    and getattr(hook, "func", None) in (_qwen4_decode_read, _qwen4_fast_hc_read)
                    and not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None)
                    and mx.default_device() == mx.gpu):
                seen = set()
                for _, module in _fusion_modules(model, _modules):
                    if (not isinstance(module, language.Qwen4ExpGatedResidual) or id(module) in seen
                            or not module.input_mix_weight_down.__dict__.get("_unsloth_lane_verify_scopes")):
                        continue
                    scopes = vars(module).get("_unsloth_qwen4_fast_hc_scopes", 0)
                    if not scopes:
                        plan = _qwen4_fast_hc_plan(module)
                        if plan is None:
                            continue
                        vars(module)["_unsloth_qwen4_fast_hc_plan"] = plan
                    module._unsloth_qwen4_fast_hc_scopes = scopes + 1
                    changed.append(module)
                    seen.add(id(module))
                if changed:
                    depth = vars(target).get("_unsloth_qwen4_fast_hc_scopes", 0)
                    if not depth:
                        target._unsloth_qwen4_fast_hc_native = target._hyper_connection
                        target._hyper_connection = functools.partial(_qwen4_fast_hc_read, target)
                    target._unsloth_qwen4_fast_hc_scopes = depth + 1
                    forward = target
        yield model
    finally:
        with _QWEN4_DECODE_LOCK:
            for owner in changed + ([forward] if forward is not None else []):
                owner._unsloth_qwen4_fast_hc_scopes -= 1
                if not owner._unsloth_qwen4_fast_hc_scopes:
                    owner.__dict__.pop("_unsloth_qwen4_fast_hc_scopes", None)
                    owner.__dict__.pop("_unsloth_qwen4_fast_hc_plan", None)
                    if owner is forward:
                        held = owner.__dict__.pop("_unsloth_qwen4_fast_hc_native")
                        if getattr(vars(owner).get("_hyper_connection"), "func", None) is _qwen4_fast_hc_read:
                            owner._hyper_connection = held


def _qwen4_decode_hook(target, hook, native):
    if hook is None or getattr(hook, "func", None) is native:
        return True
    if native is not _qwen4_decode_read:
        return False
    return (getattr(hook, "func", None) is _qwen4_fast_hc_read
            and vars(target).get("_unsloth_qwen4_fast_hc_scopes", 0) > 0
            and getattr(vars(target).get("_unsloth_qwen4_fast_hc_native"), "func", None) is native)


def _single_row(x):
    # The fused kernel reduces one row per launch, so anything wider keeps the native path.
    return x.size == x.shape[-1]

@functools.cache
def _residual_norm_kernel():
    if not mx.metal.is_available():
        return None
    try:
        return mx.fast.metal_kernel(
            name='unsloth_norm_add', input_names=['x', 'w', 'residual', 'scale', 'epsilon'], output_names=['out'],
            compile_options={'math_mode': 'safe'},
            source='''
            // The scope only replaces the native path because it reproduces mx.fast.rms_norm
            // bit for bit, which pins the arithmetic: each thread folds a contiguous SPAN of
            // the row, both reduction levels are simd_sum, and the squares accumulate through
            // fma. Regrouping the spans already diverges on ordinary activations; dropping the
            // fma needs a row spanning a wide dynamic range to show up.
            #pragma clang fp contract(off) reassociate(off)
            constexpr uint LANES = 32;
            constexpr uint SPAN = 4;

            const uint slot = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint group = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.x * D;

            threadgroup float staged[LANES];

            float kept[SPAN];
            float square = 0.0f;
            for (uint i = 0; i < SPAN; ++i) {
                const uint c = slot * SPAN + i;
                kept[i] = c < D ? float(x[row + c]) : 0.0f;
                square = metal::fma(kept[i], kept[i], square);
            }
            square = simd_sum(square);

            // Live partials and padding have disjoint writers.
            if (lane == 0) staged[group] = square;
            if (slot >= (D + LANES * SPAN - 1) / (LANES * SPAN) && slot < LANES)
                staged[slot] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float total = simd_sum(staged[lane]);
            const float inv = metal::precise::rsqrt(total / D + epsilon);

            for (uint i = 0; i < SPAN; ++i) {
                const uint c = slot * SPAN + i;
                if (c < D) {
                    const T weighted = T(w[c] * T(kept[i] * inv));
                    const T merged = T(residual[row + c] + weighted);
                    out[row + c] = SCALED ? T(merged * scale[0]) : merged;
                }
            }
            ''')
    except (TypeError, RuntimeError):
        return None

@functools.cache
def _norm_epsilon(eps):
    return mx.array(eps, mx.float32)

@mx.compile
def _norm_add_apply(x, weight, residual, scale, eps, scaled):
    width = x.shape[-1]
    group = ((width + 127) // 128) * 32
    return _residual_norm_kernel()(
        inputs = [x, weight, residual, scale.reshape(-1), eps],
        template = [("T", x.dtype), ("D", width), ("SCALED", scaled)],
        grid = (group, 1, 1), threadgroup = (group, 1, 1),
        output_shapes = [x.shape], output_dtypes = [x.dtype],
    )[0]

def _residual_norm_add(norm, x, residual, scale = None):
    weight = norm.weight if type(norm) is nn.RMSNorm else None
    if (weight is not None and not norm.training and mx.default_device() == mx.gpu
            and x.ndim > 0 and x.shape == residual.shape and _single_row(x)
            and 0 < x.shape[-1] <= 4096 and weight.shape == (x.shape[-1],)
            and x.dtype in (mx.float16, mx.bfloat16, mx.float32)
            and x.dtype == weight.dtype == residual.dtype
            and (scale is None or (isinstance(scale, mx.array) and scale.size == 1 and scale.ndim <= x.ndim
                                   and scale.dtype == x.dtype))):
        return _norm_add_apply(x, weight, residual, weight if scale is None else scale,
                               _norm_epsilon(norm.eps), scale is not None)
    out = residual + norm(x)
    return out if scale is None else out * scale

_RESIDUAL_NORM_CONTRACT = {
    "mlx.nn": {"RMSNorm.__call__": "db2a29e3c13e7ef9"},
    "mlx.core": {"fast.rms_norm": None},
}

@functools.cache
def _residual_norm_class(base):
    rms = mx.fast.rms_norm
    if not (type(rms) is type(mx.add) and rms.__module__ == "mlx.core.fast" and rms.__name__ == "rms_norm"):
        return None
    call = getattr(base, "__call__", None)
    if not isinstance(call, FunctionType) or call.__closure__ or hasattr(call, "__wrapped__"):
        return None
    try:
        tree = copy.deepcopy(_function_ast(call))
    except (OSError, TypeError, SyntaxError, AttributeError):
        return None
    names = set()
    scale = None
    tail_return = None
    scale_branch = None
    if len(tree.body) >= 3 and isinstance(tree.body[-1], ast.Return):
        tail = tree.body[-2]
        if (isinstance(tail, ast.If) and not tail.orelse and len(tail.body) == 1
                and isinstance(tail.test, ast.Compare) and len(tail.test.ops) == 1
                and isinstance(tail.test.ops[0], ast.IsNot)
                and isinstance(tail.test.comparators[0], ast.Constant)
                and tail.test.comparators[0].value is None):
            product = tail.body[0]
            if (isinstance(product, ast.Assign) and len(product.targets) == 1
                    and isinstance(product.targets[0], ast.Name)
                    and isinstance(product.value, ast.BinOp) and isinstance(product.value.op, ast.Mult)
                    and _source_expression(product.value.left) == product.targets[0].id
                    and _source_expression(product.value.right) == _source_expression(tail.test.left)
                    and isinstance(tail.test.left, ast.Attribute)
                    and isinstance(tail.test.left.value, ast.Name) and tail.test.left.value.id == "self"
                    and isinstance(tree.body[-3], ast.If) and not tree.body[-3].orelse
                    and isinstance(tree.body[-1].value, ast.Tuple)
                    and all(isinstance(item, ast.Name) for item in tree.body[-1].value.elts)):
                scale = (product.targets[0].id, tail.test.left)
                tail_return, scale_branch = tree.body[-1], tree.body[-3]

    def rewrite(body, owner):
        index = 0
        while index + 1 < len(body):
            first, second = body[index:index + 2]
            if (isinstance(first, ast.Assign) and len(first.targets) == 1
                    and isinstance(first.targets[0], ast.Name) and isinstance(first.value, ast.Call)
                    and len(first.value.args) == 1 and not first.value.keywords
                    and isinstance(first.value.func, ast.Attribute)
                    and isinstance(first.value.func.value, ast.Name) and first.value.func.value.id == "self"
                    and isinstance(first.value.args[0], ast.Name)
                    and first.value.args[0].id == first.targets[0].id
                    and isinstance(second, ast.Assign) and len(second.targets) == 1
                    and isinstance(second.targets[0], ast.Name) and isinstance(second.value, ast.BinOp)
                    and isinstance(second.value.op, ast.Add) and isinstance(second.value.left, ast.Name)
                    and isinstance(second.value.right, ast.Name)
                    and second.value.right.id == first.targets[0].id
                    and second.value.left.id != first.targets[0].id
                    and (second.targets[0].id == first.targets[0].id
                         or (owner is scale_branch and index + 2 == len(body)
                             and all(item.id != first.targets[0].id for item in tail_return.value.elts)))):
                names.add(first.value.func.attr)
                args = [first.value.func, first.value.args[0], second.value.left]
                fused_tail = (owner is scale_branch and index + 2 == len(body)
                              and second.targets[0].id == scale[0])
                if fused_tail:
                    args.append(scale[1])
                second.value = ast.Call(func = ast.Attribute(value = ast.Name(id = "self", ctx = ast.Load()),
                    attr = "_unsloth_norm_add", ctx = ast.Load()), args = args, keywords = [])
                body[index:index + 2] = [second]
                if fused_tail:
                    body.append(copy.deepcopy(tail_return))
            index += 1
        for statement in body:
            for field in ("body", "orelse", "finalbody"):
                nested = getattr(statement, field, None)
                if isinstance(nested, list):
                    rewrite(nested, statement)

    rewrite(tree.body, tree)
    if not names:
        return None
    fused = _function_from_ast(call, tree)
    bindings = _resolved_bindings(_RESIDUAL_NORM_CONTRACT)
    if bindings is None:
        return None

    def invoke(self, *args, **kwargs):
        if self.training or base.__call__ is not call:
            return base.__call__(self, *args, **kwargs)
        return fused(self, *args, **kwargs)

    def norm_add(norm, x, residual, scale = None):
        if not _bindings_intact(bindings):
            out = residual + norm(x)
            return out if scale is None else out * scale
        return _residual_norm_add(norm, x, residual, scale)

    return type(f"_ResidualNorm{base.__name__}", (base,), {
        "__call__": invoke, "_unsloth_norm_add": staticmethod(norm_add),
        "_unsloth_residual_norm_base": base, "_unsloth_residual_norm_names": tuple(names),
    })

_HALF = (mx.bfloat16, mx.float16)


@functools.lru_cache(maxsize = 64)
def _scalar(value):
    return mx.array(value, mx.int32)


# MLX's rms_norm reads N_READS values per thread, and rows wider than RMS_LOOPED_LIMIT take its
# looped kernel with a full 1024-thread group; the add-then-norm kernels partition rows the same way.
_NORM_READS = 4
_NORM_LOOPED_LIMIT = 4096
_NORM_LOOPED_GROUP = 1024

_NORM = r"""
constant constexpr int N_READS = 4;
constant constexpr int SIMD_SIZE = 32;

template <typename T>
using Vec = vec<T, N_READS>;

template <typename T>
inline Vec<T> load(const device T* p) {
  return *reinterpret_cast<const device Vec<T>*>(p);
}

template <typename T>
inline Vec<T> load(const constant T* p) {
  return *reinterpret_cast<const constant Vec<T>*>(p);
}

template <typename T>
inline void store(device T* p, Vec<T> v) {
  *reinterpret_cast<device Vec<T>*>(p) = v;
}

// Rows and buffer offsets are multiples of N_READS elements, so N_READS-wide vector loads are legal.
template <typename T, typename P>
inline bool vector_aligned(P p) {
  return reinterpret_cast<ulong>(p) % (N_READS * sizeof(T)) == 0;
}

// MLX zeroes local_sums behind a barrier; reading unused lanes as 0 gives simd_sum the same inputs.
inline float inv_rms(
    float acc,
    uint axis_size,
    float eps,
    uint simd_lane_id,
    uint simd_group_id,
    uint simd_groups,
    threadgroup float* local_sums,
    threadgroup float* local_inv_mean) {
  acc = simd_sum(acc);
  if (simd_lane_id == 0) {
    local_sums[simd_group_id] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group_id == 0) {
    acc = simd_sum(simd_lane_id < simd_groups ? local_sums[simd_lane_id] : 0.0f);
    if (simd_lane_id == 0) {
      local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return local_inv_mean[0];
}

template <typename T, bool divisible, typename X, typename R, typename W>
METAL_FUNC void add_rms_single_row_body(
    X x,
    R r,
    W w,
    device T* h,
    device T* out,
    float eps,
    uint axis,
    uint gid,
    uint lid,
    uint simd_lane_id,
    uint simd_group_id,
    uint simd_groups,
    threadgroup float* local_sums,
    threadgroup float* local_inv_mean) {
  const uint axis_size = axis;
  const bool aligned = divisible && vector_aligned<T>(x) && vector_aligned<T>(r) && vector_aligned<T>(w);

  size_t offset = gid * size_t(axis_size) + lid * N_READS;
  x += offset;
  r += offset;
  h += offset;
  out += offset;
  w += lid * N_READS;

  float acc = 0;
  float thread_x[N_READS];
  bool full = lid * N_READS + N_READS <= axis_size;
  if (full && aligned) {
    Vec<T> v = load(x) + load(r);
    store(h, v);
    for (int i = 0; i < N_READS; i++) {
      thread_x[i] = v[i];
      acc += thread_x[i] * thread_x[i];
    }
  } else {
    for (int i = 0; i < N_READS; i++) {
      if (full || lid * N_READS + i < axis_size) {
        T v = x[i] + r[i];
        h[i] = v;
        thread_x[i] = v;
      } else {
        thread_x[i] = 0;
      }
      acc += thread_x[i] * thread_x[i];
    }
  }
  float inv = inv_rms(
      acc, axis_size, eps, simd_lane_id, simd_group_id, simd_groups, local_sums, local_inv_mean);

  if (full && aligned) {
    Vec<T> wv = load(w);
    Vec<T> o;
    for (int i = 0; i < N_READS; i++) {
      o[i] = wv[i] * static_cast<T>(thread_x[i] * inv);
    }
    store(out, o);
  } else {
    for (int i = 0; i < N_READS; i++) {
      if (full || lid * N_READS + i < axis_size) {
        out[i] = w[i] * static_cast<T>(thread_x[i] * inv);
      }
    }
  }
}

template <typename T, bool divisible, typename X, typename R, typename W>
METAL_FUNC void add_rms_looped_body(
    X x,
    R r,
    W w,
    device T* h,
    device T* out,
    float eps,
    uint axis,
    uint gid,
    uint lid,
    uint lsize,
    uint simd_lane_id,
    uint simd_group_id,
    uint simd_groups,
    threadgroup float* local_sums,
    threadgroup float* local_inv_mean) {
  const uint axis_size = axis;
  const bool aligned = divisible && vector_aligned<T>(x) && vector_aligned<T>(r) && vector_aligned<T>(w);

  size_t offset = gid * size_t(axis_size) + lid * N_READS;
  x += offset;
  r += offset;
  h += offset;
  out += offset;
  w += lid * N_READS;

  float acc = 0;
  for (uint rr = 0; rr < axis_size; rr += lsize * N_READS) {
    bool full = rr + lid * N_READS + N_READS <= axis_size;
    if (full && aligned) {
      Vec<T> v = load(x + rr) + load(r + rr);
      store(h + rr, v);
      for (int i = 0; i < N_READS; i++) {
        float xi = v[i];
        acc += xi * xi;
      }
    } else {
      for (int i = 0; i < N_READS; i++) {
        if (full || rr + lid * N_READS + i < axis_size) {
          T v = x[rr + i] + r[rr + i];
          h[rr + i] = v;
          float xi = v;
          acc += xi * xi;
        }
      }
    }
  }
  float inv = inv_rms(
      acc, axis_size, eps, simd_lane_id, simd_group_id, simd_groups, local_sums, local_inv_mean);

  for (uint rr = 0; rr < axis_size; rr += lsize * N_READS) {
    bool full = rr + lid * N_READS + N_READS <= axis_size;
    if (full && aligned) {
      Vec<T> hv = load(h + rr);
      Vec<T> wv = load(w + rr);
      Vec<T> o;
      for (int i = 0; i < N_READS; i++) {
        o[i] = wv[i] * static_cast<T>(hv[i] * inv);
      }
      store(out + rr, o);
    } else {
      for (int i = 0; i < N_READS; i++) {
        if (full || rr + lid * N_READS + i < axis_size) {
          out[rr + i] = w[rr + i] * static_cast<T>(h[rr + i] * inv);
        }
      }
    }
  }
}
"""

_NORM_BODIES = {
    False: r"""
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[SIMD_SIZE];
  add_rms_single_row_body<T, divisible>(
      x, r, w, h, out, eps, axis, threadgroup_position_in_grid.x, thread_position_in_threadgroup.x,
      thread_index_in_simdgroup, simdgroup_index_in_threadgroup, simdgroups_per_threadgroup, local_sums,
      local_inv_mean);
""",
    True: r"""
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[SIMD_SIZE];
  add_rms_looped_body<T, divisible>(
      x, r, w, h, out, eps, axis, threadgroup_position_in_grid.x, thread_position_in_threadgroup.x,
      threads_per_threadgroup.x, thread_index_in_simdgroup, simdgroup_index_in_threadgroup, simdgroups_per_threadgroup,
      local_sums, local_inv_mean);
""",
}

@functools.cache
def _norm_kernel(looped):
    try:
        if not mx.metal.is_available():
            return None
        return mx.fast.metal_kernel(
            name = f"unsloth_add_rms_{'looped' if looped else 'single_row'}",
            input_names = ["x", "r", "w", "eps", "axis"],
            output_names = ["h", "out"],
            source = _NORM_BODIES[looped],
            header = _NORM,
        )
    except (AttributeError, RuntimeError, TypeError):
        return None


@functools.lru_cache(maxsize = 64)
def _epsilon(eps):
    return mx.array(eps, mx.float32)


_LANE_NORM_MAX_THREADS = 1024

_LANE_NORM = """
    const uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;
    constexpr uint G = K / GS, PAD = GS + 2;
    threadgroup float local_sums[32], local_inv[1];
    threadgroup T values[G * PAD];
    float acc = 0;
    for (uint base = 4 * lid; base < K; base += 4 * TH) {
        for (uint j = 0; j < 4; ++j) {
            const uint col = base + j, i = row * K + col;
            LOAD_NORM_VALUE
            values[col / GS * PAD + col % GS] = value;
            acc += float(value) * float(value);
        }
    }
    const float inv = inv_rms(acc, K, eps, thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
                              simdgroups_per_threadgroup, local_sums, local_inv);
    for (uint base = 4 * lid; base < K; base += 4 * TH) {
        for (uint j = 0; j < 4; ++j) {
            const uint col = base + j, slot = col / GS * PAD + col % GS;
            const T value = w[col] * T(float(values[slot]) * inv);
            out[row * K + col] = values[slot] = value;
"""
_LANE_NORM_TRANSPOSE = "        xt[col * ROWS + row] = value;\n"
_LANE_NORM_SUMS = """
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid >= 2 * G) return;
    const uint group = lid / 2;
    float half_sum = 0;
    {
        #pragma clang fp reassociate(off)
        for (uint j = 0; j < GS / 2; ++j)
            half_sum += float(values[group * PAD + (lid % 2) * (GS / 2) + j]);
    }
    const float total = half_sum + simd_shuffle_xor(half_sum, 1);
    if (lid % 2) return;
    const uint offset = row * G + group;
    sums[offset] = total;
"""
_LANE_NORM_SPLIT = """
    sums_hi[offset] = T(total);
    sums_lo[offset] = T(total - float(T(total)));
"""

_DENSE_SIMD_NORM = """
    #pragma clang fp contract(off) reassociate(off)
    const uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, simd = simdgroup_index_in_threadgroup;
    threadgroup float parts[32];
    threadgroup bfloat values[K];
    float squares = 0;
    for (uint base = lid * 4; base < K; base += 4096) {
        for (uint j = 0; j < 4; ++j) {
            const uint col = base + j, index = row * K + col;
            const bfloat value = MERGE;
            STORE
            values[col] = value;
            squares = metal::fma(float(value), float(value), squares);
        }
    }
    squares = simd_sum(squares);
    if (lane == 0) parts[simd] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt(simd_sum(parts[lane]) / K + eps);
    for (uint col = lid; col < K; col += 1024) {
        const bfloat value = w[col] * bfloat(float(values[col]) * inv);
        values[col] = value;
        out[row * K + col] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint inner = lid & 7;
    // A lane's run of GS / 8 values: words of 2 * H codes, the low or high H of each, as a paired reader holds them.
    for (uint group = lid >> 3; group < K / GS; group += 128) {
        const uint offset = group * GS + GS / 4 * (inner >> 1) + H * (inner & 1);
        float sum = 0;
        for (uint j = 0; j < GS / 8; ++j) sum += float(values[offset + 2 * H * (j / H) + j % H]);
        // Contiguous lane bits 0, 1, 2 are paired reader bits 1, 2, 4.
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        sum += simd_shuffle_xor(sum, 4);
        // The last real row fills the padding of the eight-row tile.
        for (uint r = row; r < 8; r += (row + 1 == M ? 1 : 8)) {
            const uint l = ((inner & 4) << 2) | ((inner & 3) << 1) | ((r & 4) << 1) | ((r & 2) >> 1);
            for (uint j = 0; j < GS / 8; ++j)
                table[(group * 32 + l) * (GS / 4) + 2 * j + (r & 1)] = values[offset + 2 * H * (j / H) + j % H];
            if (inner == 0) sums[group * 8 + r] = sum;
        }
    }
"""

_DENSE_SIMD_SWIGLU = """
    #pragma clang fp contract(off) reassociate(off)
    const uint group = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    if (group >= K / GS) return;
    const uint lane = thread_index_in_simdgroup;
    const uint inner = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint row = ((lane >> 1) & 4) | ((lane & 1) << 1);
    const uint col = group * GS + GS / 4 * (inner >> 1) + H * (inner & 1);
    const uint2 rows = min(uint2(row, row + 1), uint(M - 1));
    float2 sum = 0;
    for (uint j = 0; j < GS / 8; ++j) {
        const uint2 index = rows * K + col + 2 * H * (j / H) + j % H;
        const bfloat a = silu[as_type<ushort>(gate[index.x])] * up[index.x];
        const bfloat b = silu[as_type<ushort>(gate[index.y])] * up[index.y];
        *(device bfloat2*)(table + (group * 32 + lane) * (GS / 4) + 2 * j) = bfloat2(a, b);
        sum += float2(float(a), float(b));
    }
    sum += float2(simd_shuffle_xor(sum.x, 2), simd_shuffle_xor(sum.y, 2));
    sum += float2(simd_shuffle_xor(sum.x, 4), simd_shuffle_xor(sum.y, 4));
    sum += float2(simd_shuffle_xor(sum.x, 16), simd_shuffle_xor(sum.y, 16));
    if (inner == 0) *(device float2*)(sums + group * 8 + row) = sum;
"""


def _dense_simd_half(group_size, bits):
    """A table layout: the codes in each half of a paired reader's words, 0 for generic runs; None for 2-bit codes off
    the paired reader."""
    return 16 // bits if matmul._lane_paired(group_size, bits) else None if bits == 2 else 0


def _dense_simd_layout(source, half):
    if half:
        return source
    return (source.replace("GS / 4 * (inner >> 1) + H * (inner & 1)", "inner * (GS / 8)")
            .replace("2 * H * (j / H) + j % H", "j"))


@functools.cache
def _lane_norm_kernel(split, residual):
    load = "const T value = x[i];"
    if residual:
        load = "const T value = T(float(x[i]) + float(skip[i])); merged[i] = value;"
    return mx.fast.metal_kernel(
        name = "unsloth_lane_norm" + "_split" * split + "_residual" * residual, header = _NORM,
        input_names = ["x", "w", "eps", *(("skip",) if residual else ())],
        output_names = ["out", "sums", *(("sums_hi", "sums_lo", "xt") if split else ()), *(("merged",) if residual else ())],
        source = (_LANE_NORM.replace("LOAD_NORM_VALUE", load)
                  + _LANE_NORM_TRANSPOSE * split + _LANE_NORM_SUMS + _LANE_NORM_SPLIT * split),
    )


@functools.cache
def _lane_norm_launch(rows, width, split, residual = False, group_size = 64):
    dtype, threads = mx.bfloat16, min(width // 4, _LANE_NORM_MAX_THREADS)
    shape, sums = (1, rows, width), (rows, width // group_size)
    return functools.partial(
        _lane_norm_kernel(split, residual), template = [("T", dtype), ("ROWS", rows), ("K", width), ("GS", group_size), ("TH", threads)],
        grid = (threads * rows, 1, 1), threadgroup = (threads, 1, 1),
        output_shapes = [shape, sums, *([sums, sums, (width, rows)] if split else ()), *([shape] if residual else ())],
        output_dtypes = [dtype, mx.float32, *([dtype] * 3 if split else ()), *([dtype] if residual else ())],
    )


def _lane_norm_input(x):
    # Match MLX's single-row RMS reduction with four inputs per thread and whole SIMD groups.
    return (x.ndim == 3 and x.shape[0] == 1 and x.shape[1] > 0 and x.dtype == mx.bfloat16
            and 0 < x.shape[-1] <= 8 * _LANE_NORM_MAX_THREADS and x.shape[-1] % (4 * 32) == 0
            and x.size < 1 << 32)


def _lane_norm_fits(layer, x):
    if (not _lane_norm_input(x) or not max(4, _LANE_LOW_ROWS) < x.shape[1] <= _VERIFY_GDN_MAX_ROWS
            or not getattr(_VERIFY_STATE, "serving", False)
            or not getattr(_VERIFY_STATE, "lane", False) or getattr(_VERIFY_STATE, "lane_low", False)
            or getattr(_LANE_STATE, "native", False) or not _verify_nax_available()):
        return False
    return not layer.training


@functools.lru_cache(maxsize = 512)
def _lane_norm_layout(geometry, rows, width, dtype, fast):
    widths, split = {}, set()
    for columns, gs, bits, packed in geometry:
        reader = "packed" if packed else matmul.lane_qmm_geometry(rows, columns, width, gs, bits = bits, dtype = dtype, packed = False)[1]
        if reader != "simd":
            widths[gs] = widths.get(gs, 0) + columns
            if reader == "bias":
                split.add(gs)
    gs = max(widths, key = widths.get, default = None)
    return gs, gs in split


def _lane_norm_readers(projections, x):
    geometry = []
    shape, dtype = x.shape, x.dtype
    for p in projections:
        if isinstance(p, repack.RepackedLinear):
            # Repacked tiles take the norm's sums at their own group size; compact records only at 64.
            if not p.training and (p.group_size == 64 or not isinstance(p, repack.RepackedRecordLinear)):
                geometry.append((p.logical_shape[0], p.group_size, p.bits, True))
        elif isinstance(p, nn.QuantizedLinear) and not p.training and vars(p).get("_unsloth_lane_qmm"):
            w = dict.get(p, "weight")
            if (type(w) is mx.array and w.ndim == 2
                    and _lane_plain_ready(p, shape, shape[1], shape[-1], dtype, _NAX_QMM_VERIFIED) is not None):
                geometry.append((w.shape[0], p.group_size, p.bits, False))
    return _lane_norm_layout(tuple(geometry), shape[1], shape[-1], dtype, matmul.fast_lane_verify.get())


def _lane_post_layout(block, x):
    common = getattr(block, "shared_expert", block)
    return _lane_norm_readers((getattr(common, "gate_proj", None), getattr(common, "up_proj", None),
                               getattr(block, "gate", None), getattr(block, "shared_expert_gate", None)), x)


def _lane_norm_weight(norm, x):
    weight = norm.get("weight") if type(norm) is nn.RMSNorm else None
    if (_lane_norm_input(x) and type(weight) is mx.array and weight.dtype == x.dtype
            and weight.shape == (x.shape[-1],)):
        return weight
    return None


@contextmanager
def _lane_norm_scope(out, prepared, group_size):
    outer = getattr(_VERIFY_STATE, "lane_norm", None)
    _VERIFY_STATE.lane_norm = out, prepared, group_size
    try:
        yield
    finally:
        _VERIFY_STATE.lane_norm = outer


@contextmanager
def _lane_normalized(norm, x, *, group_size = 64, split = False):
    weight = _lane_norm_weight(norm, x) if group_size is not None else None
    if weight is None:
        yield norm(x)
        return
    out, *prepared = _lane_norm_launch(x.shape[1], x.shape[-1], split, group_size = group_size)(inputs = [x, weight, _epsilon(norm.eps)])
    with _lane_norm_scope(out, prepared, group_size):
        yield out


@contextmanager
def _lane_residual_normalized(norm, x, residual, group_size = 64, split = True):
    weight = _lane_norm_weight(norm, x) if group_size is not None else None
    if weight is None or residual.dtype != x.dtype or residual.shape != x.shape:
        merged = x + residual
        with _lane_normalized(norm, merged, group_size = group_size, split = split) as out:
            yield merged, out
        return
    out, *prepared, merged = _lane_norm_launch(x.shape[1], x.shape[-1], split, True, group_size)(
        inputs = [x, weight, _epsilon(norm.eps), residual])
    with _lane_norm_scope(out, prepared, group_size):
        yield merged, out


def _lane_norm_operands(x, group_size = None):
    entry = getattr(_VERIFY_STATE, "lane_norm", None)
    return entry[1] if entry is not None and entry[0] is x and group_size in (None, entry[2]) else None


@functools.cache
def _dense_simd_norm_launch(rows, width, residual, group_size = 64, half = 4):
    shape = (1, rows, width)
    source = _DENSE_SIMD_NORM.replace("MERGE", "bfloat(x[index] + residual[index])" if residual else "x[index]")
    source = _dense_simd_layout(source.replace("STORE", "merged[index] = value;" if residual else ""), half)
    call = mx.fast.metal_kernel(
        name = "unsloth_dense_simd_norm" + "_residual" * residual + ("" if half else "_generic"),
        input_names = ["x", "w", "eps", *(["residual"] if residual else [])],
        output_names = ["out", "table", "sums", *(["merged"] if residual else [])],
        source = source, compile_options = {"math_mode": "safe"},
    )
    return functools.partial(
        call, template = [("M", rows), ("K", width), ("GS", group_size), *([("H", half)] if half else [])],
        grid = (1024 * rows, 1, 1), threadgroup = (1024, 1, 1),
        output_shapes = [shape, (width // group_size, 32, group_size // 4), (width // group_size, 8), *([shape] if residual else [])],
        output_dtypes = [mx.bfloat16, mx.bfloat16, mx.float32, *([mx.bfloat16] if residual else [])],
    )


@functools.cache
def _dense_simd_swiglu_launch(rows, width, half = 4, group_size = 64):
    call = mx.fast.metal_kernel(name = "unsloth_dense_simd_swiglu" + ("" if half else "_generic"),
                                input_names = ["gate", "up", "silu"], output_names = ["table", "sums"],
                                source = _dense_simd_layout(_DENSE_SIMD_SWIGLU, half))
    groups = width // group_size
    return functools.partial(
        call, template = [("M", rows), ("K", width), ("GS", group_size), *([("H", half)] if half else [])],
        grid = (128 * (-(-groups // 4)), 1, 1),
        threadgroup = (128, 1, 1), output_shapes = [(groups, 32, group_size // 4), (groups, 8)],
        output_dtypes = [mx.bfloat16, mx.float32],
    )


def _dense_simd_norm_width(width, group_size = 64):
    # One group of 1024 threads per row stages the row in threadgroup memory.
    return 0 < width <= 8192 and width % group_size == 0


@contextmanager
def _dense_simd_normalized(norm, x, residual = None, layout = (64, 4)):
    """`(x + residual, norm(x + residual))`, publishing the lane table of `layout`, `(group_size, half)`, for its
    output's readers; with no layout, the fused residual norm."""
    weight = norm.get("weight") if type(norm) is nn.RMSNorm else None
    width = x.shape[-1]
    if (layout is None or x.ndim != 3 or x.shape[0] != 1 or not 1 <= x.shape[1] <= 8
            or not _dense_simd_norm_width(width, layout[0])
            or type(weight) is not mx.array or weight.shape != (width,)
            or x.dtype != mx.bfloat16 or weight.dtype != mx.bfloat16
            or (residual is not None and (residual.dtype != mx.bfloat16 or residual.shape != x.shape))):
        if (isinstance(residual, mx.array) and isinstance(x, mx.array) and type(weight) is mx.array
                and mx.default_device() == mx.gpu
                and (pair := _fused_add_rms_norm(x, residual, weight, norm.eps)) is not None
                and _add_norm_verified(x.dtype, width)):
            yield pair
        else:
            merged = x if residual is None else x + residual
            yield merged, norm(merged)
        return
    out, table, sums, *merged = _dense_simd_norm_launch(x.shape[1], width, residual is not None, *layout)(
        inputs = [x, weight, _epsilon(norm.eps), *([residual] if residual is not None else [])])
    outer = getattr(_VERIFY_STATE, "dense_simd_norm", None)
    _VERIFY_STATE.dense_simd_norm = out, (table, sums), layout
    try:
        yield merged[0] if merged else x, out
    finally:
        _VERIFY_STATE.dense_simd_norm = outer


def _dense_simd_down(gate, up, residual, weights, *, bits = 4):
    if gate.ndim != 3 or gate.shape != up.shape or residual.ndim != 3:
        return None
    batch, rows, width = gate.shape
    n, scales = residual.shape[-1], weights[1]
    group_size = width // scales.shape[-1] if scales.ndim == 2 and scales.shape[-1] else 0
    half = _dense_simd_half(group_size, bits)
    if (batch != 1 or not 1 <= rows <= 8 or residual.shape != (1, rows, n) or half is None
            or not gate.dtype == up.dtype == residual.dtype == mx.bfloat16
            or not matmul._dense_simd_reader(n, width, gate.dtype, bits)
            or weights[0].shape != (n, width * bits // 32) or group_size not in matmul._LANE_GROUP_SIZES
            or width % group_size or width * 8 >= 1 << 32):
        return None
    table = _qwen4_table(nn.silu, mx.bfloat16)
    if table.dtype != mx.bfloat16:
        return None
    operands = _dense_simd_swiglu_launch(rows, width, half, group_size)(inputs = [gate, up, table])
    result = matmul._lane_simd_dense(gate.reshape(rows, -1), [weights], bits = bits, operands = operands, residual = residual)
    return result[0].reshape(residual.shape) if result is not None else None


_DENSE_SIMD_PROBE = (5, 8192, 16)   # rows, width, outputs


def _dense_simd_down_bits():
    _, width, n = _DENSE_SIMD_PROBE
    return tuple(bits for bits in _DENSE_SIMD_BITS if matmul._dense_simd_reader(n, width, mx.bfloat16, bits))


def probe_dense_simd_tables(group_sizes = None):
    rows, width, n = _DENSE_SIMD_PROBE
    x = mx.random.normal((1, rows, width), key = mx.random.key(13)).astype(mx.bfloat16)
    norm = nn.RMSNorm(width)
    norm.set_dtype(mx.bfloat16)
    w = mx.random.normal((n, width), key = mx.random.key(17)).astype(x.dtype)
    expected = norm(x)
    skip = mx.random.normal((1, rows, n), key = mx.random.key(19)).astype(mx.bfloat16)
    act = (nn.silu(x) * expected).reshape(rows, width)
    for group_size in group_sizes or matmul._LANE_GROUP_SIZES:
        for bits in _dense_simd_down_bits():
            if _dense_simd_half(group_size, bits) is None:
                continue
            arrays = mx.quantize(w, group_size = group_size, bits = bits)
            reference = matmul.lane_qmm(expected.reshape(rows, width), *arrays, group_size, bits)
            with _dense_simd_normalized(norm, x, layout = (group_size, _dense_simd_half(group_size, bits))) as (_, out):
                operands = _VERIFY_STATE.dense_simd_norm[1]
                got, = matmul._lane_simd_dense(out.reshape(rows, width), [arrays], bits = bits, operands = operands)
                assert mx.array_equal(out.view(mx.uint16), expected.view(mx.uint16)).item()
                assert mx.array_equal(got.view(mx.uint16), reference.view(mx.uint16)).item()
            reference = skip + matmul.lane_qmm(act, *arrays, group_size, bits).reshape(skip.shape)
            got = _dense_simd_down(x, expected, skip, arrays, bits = bits)
            assert got is not None and mx.array_equal(got.view(mx.uint16), reference.view(mx.uint16)).item()


# One probe per group size, so a failure at one size leaves the others in use.
def probe_dense_simd_tables_g32():
    probe_dense_simd_tables((32,))


def probe_dense_simd_tables_g64():
    probe_dense_simd_tables((64,))


def probe_dense_simd_tables_g128():
    probe_dense_simd_tables((128,))


@functools.cache
def _dense_simd_tables_available(group_size):
    source = _DENSE_SIMD_NORM + _DENSE_SIMD_SWIGLU + matmul.LANE_QMM_PROBE_KEY
    key = ("dense_simd_norm_v3:" + hashlib.sha256(source.encode()).hexdigest()[:12] + ":" + nax._gpu_architecture()
           + ":" + "".join(map(str, _dense_simd_down_bits())) + f":g{group_size}")
    return nax.kernel_probe_passed(key, __name__, f"probe_dense_simd_tables_g{group_size}", matmul.lane_qmm_available)


@functools.lru_cache(maxsize = 64)
def _add_rms_plan(shape, dtype):
    axis = shape[-1]
    looped = axis > _NORM_LOOPED_LIMIT
    call = _norm_kernel(looped)
    if call is None:
        return None
    group = _NORM_LOOPED_GROUP if looped else 32 * -(-axis // (32 * _NORM_READS))
    args = dict(
        template = [("T", dtype), ("divisible", axis % _NORM_READS == 0)],
        grid = (math.prod(shape) // axis * group, 1, 1),
        threadgroup = (group, 1, 1),
        output_shapes = [shape, shape],
        output_dtypes = [dtype, dtype],
    )
    width = _scalar(axis)
    return mx.compile(lambda x, r, w, eps: tuple(call(inputs = [x, r, w, eps, width], **args)))


def _fused_add_rms_norm(x, r, w, eps):
    """`(h, mx.fast.rms_norm(h, w, eps))` with `h = x + r`, bitwise, or None for inputs the kernels do not take."""
    if (x.dtype != w.dtype or r.dtype != w.dtype or x.shape != r.shape or x.ndim == 0 or w.ndim != 1
            or x.shape[-1] != w.shape[0] or x.dtype not in (*_HALF, mx.float32) or x.size == 0):
        return None
    launch = _add_rms_plan(x.shape, x.dtype)
    return None if launch is None else launch(x, r, w, _epsilon(eps))


class _Handoff:
    """The residual a decoder layer returns, already normalized by the next layer's input norm."""

    # One (residual, normed, weight, eps) tuple, swapped whole: overlapping generate calls share the
    # slot, and a field-by-field read could pair one call's residual with another's normed output.
    __slots__ = ("consumer", "value")

    def __init__(self, consumer):
        self.consumer = consumer
        self.value = None


_ADD_NORM_VERDICTS = {}


def _add_norm_verified(dtype, axis):
    _staged_ready()
    verdict = _ADD_NORM_VERDICTS.get((dtype, axis))
    if verdict is None:
        keys = mx.random.split(mx.random.key(axis), 3)
        x, r = ((mx.random.normal((3, axis), key = key) * 4).astype(dtype) for key in keys[:2])
        w = mx.random.normal((axis,), key = keys[2]).astype(dtype)
        fused = _fused_add_rms_norm(x, r, w, 1e-6)
        h = x + r
        verdict = _settled(fused is not None and bool(mx.array_equal(fused[0], h).item()) and bool(
            mx.array_equal(fused[1], mx.fast.rms_norm(h, w, 1e-6), equal_nan = True).item()))
        _ADD_NORM_VERDICTS[dtype, axis] = verdict
        if not verdict:
            logger.warning("The fused residual RMS norm differs from mx.fast.rms_norm for %s rows of %d; "
                           "the native ops stay in use", dtype, axis)
    return verdict


def _add_rms_norm(norm, a, b):
    if (type(norm) is not nn.RMSNorm or mx.default_device() != mx.gpu
            or not isinstance(a, mx.array) or not isinstance(b, mx.array)):
        return None
    out = _fused_add_rms_norm(a, b, norm.weight, norm.eps)
    return out if out is not None and _add_norm_verified(a.dtype, a.shape[-1]) else None


def _is_self_call(node, arg):
    return (isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords
            and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self" and isinstance(node.args[0], ast.Name) and node.args[0].id == arg)


def _self_method(name, *args):
    return ast.Call(func = ast.Attribute(value = ast.Name(id = "self", ctx = ast.Load()), attr = name,
                                         ctx = ast.Load()), args = list(args), keywords = [])


_PLAIN_NODES = (ast.Assign, ast.Return, ast.Name, ast.Attribute, ast.Call, ast.keyword, ast.BinOp,
                ast.Constant, ast.Tuple, ast.expr_context, ast.operator)


@functools.cache
def _prenorm_class(base):
    """A pre-norm decoder layer whose `h = a + b` feeds one `self.<norm>(h)` and whose output is `h + E`.

    Both additions run with the RMS norm that follows them, and the output's normalization under
    the next layer's input norm is handed to that layer, which takes it only for the exact array
    it is called with.
    """
    call = getattr(base, "__call__", None)
    if not isinstance(call, FunctionType) or call.__closure__ or hasattr(call, "__wrapped__"):
        return None
    try:
        tree = copy.deepcopy(_function_ast(call))
    except (OSError, TypeError, SyntaxError, AttributeError):
        return None
    params = [*tree.args.posonlyargs, *tree.args.args]
    names = [node for node in ast.walk(tree) if isinstance(node, ast.Name)]
    if len(params) < 2 or any(node.id == "_unsloth_normed" for node in names):
        return None
    stored = {node.id for node in names if isinstance(node.ctx, ast.Store)}
    body = tree.body
    tail = body[-1] if isinstance(body[-1], ast.Return) else None
    if len(body) >= 2 and isinstance(body[-2], ast.Assign) and tail is not None and isinstance(tail.value, ast.Name):
        tail = body[-2] if [_source_expression(t) for t in body[-2].targets] == [tail.value.id] else None
    total = tail.value if tail is not None else None
    if not (isinstance(total, ast.BinOp) and isinstance(total.op, ast.Add) and isinstance(total.left, ast.Name)):
        return None
    h = total.left.id
    adds = [i for i, s in enumerate(body) if isinstance(s, ast.Assign) and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name) and s.targets[0].id == h]
    if len(adds) != 1:
        return None
    first = body[adds[0]]
    if not (isinstance(first.value, ast.BinOp) and isinstance(first.value.op, ast.Add)
            and isinstance(first.value.left, ast.Name) and isinstance(first.value.right, ast.Name)):
        return None
    # The norm moves up to the addition, so it must be the first call of the plain statement right
    # after it (nothing there binds a name): every other call there encloses it.
    norms = [node for s in body[adds[0] + 1:] for node in ast.walk(s) if _is_self_call(node, h)]
    nodes = list(ast.walk(body[adds[0] + 1]))
    calls = [node for node in nodes if isinstance(node, ast.Call)]
    if (len(norms) != 1 or not any(call is norms[0] for call in calls)
            or not all(isinstance(node, _PLAIN_NODES) for node in nodes)
            or not all(any(inner is norms[0] for inner in ast.walk(call)) for call in calls)):
        return None
    post = norms[0].func.attr

    incoming = set()

    class Rewrite(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if node is norms[0]:
                return ast.Name(id = "_unsloth_normed", ctx = ast.Load())
            if params[1].arg not in stored and _is_self_call(node, params[1].arg):
                incoming.add(node.func.attr)
                return _self_method("_unsloth_take_norm", node.func, node.args[0])
            return node

    tree = Rewrite().visit(tree)
    if len(incoming) > 1:
        return None
    first.targets = [ast.Tuple(elts = [ast.Name(id = h, ctx = ast.Store()),
                                       ast.Name(id = "_unsloth_normed", ctx = ast.Store())], ctx = ast.Store())]
    first.value = _self_method("_unsloth_add_norm", ast.Attribute(
        value = ast.Name(id = "self", ctx = ast.Load()), attr = post, ctx = ast.Load()),
        first.value.left, first.value.right)
    tail.value = _self_method("_unsloth_add_handoff", total.left, total.right)
    fused = _function_from_ast(call, tree)
    bindings = _resolved_bindings(_RESIDUAL_NORM_CONTRACT)
    if bindings is None:
        return None

    def invoke(self, *args, **kwargs):
        if self.training or base.__call__ is not call:
            return base.__call__(self, *args, **kwargs)
        return fused(self, *args, **kwargs)

    def add_norm(self, norm, a, b):
        out = _add_rms_norm(norm, a, b) if _verify_bindings_intact(bindings) else None
        if out is not None:
            return out
        out = a + b
        return out, norm(out)

    def add_handoff(self, h, m):
        slot = self.__dict__.get("_unsloth_handoff_out")
        name = getattr(type(slot.consumer), "_unsloth_handoff_norm", None) if slot is not None else None
        if name is not None and _verify_bindings_intact(bindings):
            norm = getattr(slot.consumer, name, None)
            out = _add_rms_norm(norm, h, m)
            if out is not None:
                slot.value = (*out, norm.weight, norm.eps)
                return out[0]
        return h + m

    def take_norm(self, norm, x):
        slot = self.__dict__.get("_unsloth_handoff_in")
        value = None
        if slot is not None:
            value, slot.value = slot.value, None
        if value is not None:
            residual, normed, weight, eps = value
            if (residual is x and type(norm) is nn.RMSNorm and norm.weight is weight and norm.eps == eps
                    and _verify_bindings_intact(bindings)):
                return normed
        return norm(x)

    incoming = next(iter(incoming), None)
    return type(f"_ResidualNorm{base.__name__}", (base,), {
        "__call__": invoke, "_unsloth_add_norm": add_norm, "_unsloth_add_handoff": add_handoff,
        "_unsloth_take_norm": take_norm, "_unsloth_handoff_norm": incoming,
        "_unsloth_residual_norm_base": base,
        "_unsloth_residual_norm_names": (post,) if incoming is None else (post, incoming),
    })


_RESIDUAL_NORM_LOCK = RLock()

@contextmanager
def fused_residual_norm(model, *, _modules = None):
    """Fuse eligible single-row RMS normalization and residual additions during inference."""
    patched = []
    try:
        with _RESIDUAL_NORM_LOCK:
            if not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None) and _residual_norm_kernel() is not None:
                for _, module in _fusion_modules(model, _modules):
                    base = type(module)
                    # Type first, for the reason fused_decode_conv_silu gives: generation enters
                    # this scope for whatever named_modules() yields, including plain stand-ins
                    # that need not carry `training`, and reading it before the check raises out
                    # of generation instead of skipping an ineligible entry.
                    if not isinstance(module, dict) or module.training:
                        continue
                    if hasattr(base, "_unsloth_residual_norm_base"):
                        continue
                    fused = _residual_norm_class(base)
                    if (fused is not None and all(type(getattr(module, name, None)) is nn.RMSNorm
                                                 for name in fused._unsloth_residual_norm_names)):
                        patched.append((module, base, fused))
                        module.__class__ = fused
        yield model
    finally:
        with _RESIDUAL_NORM_LOCK:
            for module, base, fused in reversed(patched):
                if type(module) is fused:
                    module.__class__ = base


@contextmanager
def fused_residual_norm_handoff(model, *, _modules = None):
    """Hand each pre-norm decoder layer's output, normalized, to the next layer during inference.

    A layer whose `h = a + b` feeds one RMS norm and whose output is `h + E` adds both residuals
    with the RMS norm that follows them in one launch each, and normalizes its output under the
    next layer's input norm, which that layer takes only for the exact array it is called with.
    Layers `fused_residual_norm` covers keep that scope's path; training and distributed models
    stay native. Instance classes are restored when the context exits.
    """
    patched, fresh = [], set()
    try:
        with _RESIDUAL_NORM_LOCK:
            if not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None) and mx.metal.is_available():
                for _, module in _fusion_modules(model, _modules):
                    base = type(module)
                    # Type first, as in fused_residual_norm: named_modules() may yield plain stand-ins.
                    if not isinstance(module, dict) or module.training:
                        continue
                    # model.generate enters this without generation_mode's lock, so scopes can
                    # overlap: count owners, as fused_decode_conv_silu does, and let the last restore.
                    if module.__dict__.get("_unsloth_handoff_scopes", 0):
                        module._unsloth_handoff_scopes += 1
                        patched.append(module)
                        continue
                    if hasattr(base, "_unsloth_residual_norm_base") or _residual_norm_class(base) is not None:
                        continue
                    fused = _prenorm_class(base)
                    if (fused is not None and all(type(getattr(module, name, None)) is nn.RMSNorm
                                                 for name in fused._unsloth_residual_norm_names)):
                        patched.append(module)
                        module.__class__ = fused
                        # The last owner to exit restores, whichever scope patched the module.
                        module._unsloth_handoff_native = base
                        module._unsloth_handoff_scopes = 1
                        fresh.add(id(module))
                for module in (module for _, module in _fusion_modules(model, _modules)) if fresh else ():
                    layers = module.get("layers") if isinstance(module, dict) else None
                    if not isinstance(layers, list):
                        continue
                    for producer, consumer in zip(layers, layers[1:]):
                        if (id(producer) in fresh and id(consumer) in fresh
                                and getattr(type(consumer), "_unsloth_handoff_norm", None) is not None):
                            producer.__dict__["_unsloth_handoff_out"] = consumer.__dict__["_unsloth_handoff_in"] = _Handoff(consumer)
        yield model
    finally:
        with _RESIDUAL_NORM_LOCK:
            for module in reversed(patched):
                scopes = module.__dict__.get("_unsloth_handoff_scopes", 0)
                if scopes > 1:
                    module._unsloth_handoff_scopes = scopes - 1
                    continue
                base = module.__dict__.get("_unsloth_handoff_native")
                for name in ("_unsloth_handoff_out", "_unsloth_handoff_in", "_unsloth_handoff_scopes",
                             "_unsloth_handoff_native"):
                    module.__dict__.pop(name, None)
                if base is not None and getattr(type(module), "_unsloth_residual_norm_base", None) is base:
                    module.__class__ = base

_QWEN_ROUTING, _GEMMA_ROUTING = 0, 1  # kernel MODE

# The kernel emulates the chain's rounding: softmax partials and reciprocal, stable tie order,
# sequential bf16 sum of the top-k scores. `_moe_router_verified` checks that at first use.
# unary_ops.h's Sigmoid, as mx.sigmoid evaluates the shared-expert gate.
_MOE_ROUTER_SIGMOID = """
    template <typename T>
    METAL_FUNC T unsloth_sigmoid(T x) {
      auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
      return (x < 0) ? y : 1 - y;
    }
"""


# MLX's block softmax adds per-simdgroup totals with one simd_sum over lanes; past two
# simdgroups (256 experts) that differs from adding them in turn, so wide routing has its own source.
_MOE_ROUTER_GROUP_TOTAL = "total += simd_sum(partial);"
_MOE_ROUTER_WIDE_GROUP_TOTAL = """
                        const float group = simd_sum(partial);
                        if (lane == uint(g)) total = group;
                        if (g == R / 4 - 1) total = simd_sum(total);"""


@functools.cache
def _moe_router_kernel(shared = False, wide = False):
    """The routing kernel; `shared` also writes the sigmoid of each row's shared-expert gate logit,
    `wide` serves Qwen routing over more than 256 experts."""
    try:
        if not mx.metal.is_available():
            return None
        return mx.fast.metal_kernel(
            name = "unsloth_moe_router" + ("_wide" if wide else "") + ("_shared" if shared else ""),
            input_names = ["logits", "scale"] + (["shared_logit"] if shared else []),
            output_names = ["inds", "weights"] + (["shared"] if shared else []),
            compile_options = {"math_mode": "safe"},
            header = _MOE_ROUTER_SIGMOID if shared else "",
            source = """
                #pragma clang fp contract(off) reassociate(off)
                // One simdgroup per row. Register r of lane l holds element
                // 128*(r/4) + 4*l + r%4, the element the native softmax's thread 32*(r/4)+l
                // reads at offset r%4, so the fp32 normalizer sums in the native order.
                constexpr int R = (E + 127) / 128 * 4;
                const uint row = thread_position_in_grid.x / 32;
                const uint lane = thread_index_in_simdgroup;
                if (row >= uint(logits_shape[0])) return;
                const device T* x = logits + row * E;

                float v[R];
                uint taken = 0u;
                for (int r = 0; r < R; ++r) {
                    const int e = 128 * (r / 4) + 4 * lane + (r % 4);
                    if (e < E) {
                        v[r] = float(x[e]);
                    } else {
                        v[r] = -INFINITY;
                        taken |= 1u << r;
                    }
                }

                if (MODE == 0) {
                    float m = v[0];
                    for (int r = 1; r < R; ++r) m = max(m, v[r]);
                    m = simd_max(m);
                    float total = 0.0f;
                    for (int g = 0; g < R / 4; ++g) {
                        float partial = 0.0f;
                        for (int i = 0; i < 4; ++i) {
                            v[4 * g + i] = fast::exp(v[4 * g + i] - m);
                            partial += v[4 * g + i];
                        }
                        GROUP_TOTAL
                    }
                    const float normalizer = 1 / total;
                    for (int r = 0; r < R; ++r) v[r] = float(T(v[r] * normalizer));
                }

                bool nan_row = false;  // NaN sorts last in mx.argpartition and poisons the weights
                for (int r = 0; r < R; ++r) { nan_row |= isnan(v[r]); if (isnan(v[r])) v[r] = INFINITY; }
                nan_row = simd_any(nan_row);
                float sel_val[K];
                uint sel_idx[K];
                for (int k = 0; k < K; ++k) {
                    float best = -INFINITY;
                    int bi = -1;
                    for (int r = 0; r < R; ++r) {
                        if (!(taken & (1u << r)) && v[r] >= best) { best = v[r]; bi = r; }
                    }
                    const float m = simd_max(best);
                    const uint cand = (bi >= 0 && best == m)
                        ? uint(128 * (bi / 4) + 4 * lane + (bi % 4)) : 0u;
                    const uint win = simd_max(cand);
                    if ((win / 4) % 32 == lane) taken |= 1u << (4 * (win / 128) + win % 4);
                    sel_idx[K - 1 - k] = win;
                    sel_val[K - 1 - k] = m;
                }

                if (lane != 0) return;
                SHARED_SCALE
                device uint* oi = inds + row * K;
                device OUT_T* ow = weights + row * K;
                for (int k = 0; k < K; ++k) oi[k] = sel_idx[k];
                if (nan_row) { for (int k = 0; k < K; ++k) ow[k] = OUT_T(NAN); return; }
                if (MODE == 0) {
                    float denom = sel_val[0];
                    for (int k = 1; k < K; ++k) denom = float(T(denom + sel_val[k]));
                    for (int k = 0; k < K; ++k) {
                        ow[k] = OUT_T(NORM ? sel_val[k] / denom : sel_val[k]);
                    }
                } else {
                    const float m = sel_val[K - 1];
                    float e[K];
                    float part[2] = {0.0f, 0.0f};
                    for (int k = 0; k < K; ++k) {
                        e[k] = float(T(fast::exp(float(T(sel_val[k] - m)))));
                        part[k / 4] = float(T(part[k / 4] + e[k]));
                    }
                    const float recip = float(T(1.0f / float(T(part[0] + part[1]))));
                    for (int k = 0; k < K; ++k) {
                        ow[k] = OUT_T(float(T(e[k] * recip)) * float(scale[sel_idx[k]]));
                    }
                }
            """.replace("SHARED_SCALE", "shared[row] = unsloth_sigmoid(shared_logit[row]);" if shared else "")
               .replace("GROUP_TOTAL", _MOE_ROUTER_WIDE_GROUP_TOTAL if wide else _MOE_ROUTER_GROUP_TOTAL),
        )
    except (AttributeError, TypeError):
        return None


_MOE_ROUTER_DTYPES = (mx.bfloat16, mx.float16, mx.float32)


def _moe_router_shape_ok(experts, top_k, mode):
    # The 32-bit `taken` mask caps both modes at 1024; Gemma's top-k softmax sums at most two parts.
    return experts % 32 == 0 and experts <= 1024 and 1 <= top_k <= (16 if mode == _QWEN_ROUTING else 8)


def _run_moe_router(logits, scale, top_k, mode, normalize, out_dtype, shared_logit = None):
    experts = logits.shape[-1]
    rows = logits.size // experts
    shared = shared_logit is not None
    outputs = _moe_router_kernel(shared, mode == _QWEN_ROUTING and experts > 256)(
        inputs = [logits.reshape(rows, experts), scale] + ([shared_logit.reshape(rows)] if shared else []),
        template = [("T", logits.dtype), ("OUT_T", out_dtype), ("E", experts), ("K", top_k),
                    ("MODE", mode), ("NORM", int(normalize))],
        grid = ((rows + 7) // 8 * 256, 1, 1), threadgroup = (256, 1, 1),
        output_shapes = [(rows, top_k), (rows, top_k)] + ([(rows,)] if shared else []),
        output_dtypes = [mx.uint32, out_dtype] + ([logits.dtype] if shared else []),
    )
    lead = logits.shape[:-1]
    routed = (outputs[0].reshape(*lead, top_k), outputs[1].reshape(*lead, top_k))
    return routed + (outputs[2].reshape(shared_logit.shape),) if shared else routed


def _native_moe_router(logits, scale, top_k, mode, normalize):
    if mode == _QWEN_ROUTING:
        gates = mx.softmax(logits, axis = -1, precise = True)
        inds = mx.argpartition(gates, kth = -top_k, axis = -1)[..., -top_k:]
        weights = mx.take_along_axis(gates, inds, axis = -1)
        if normalize:
            weights = weights / weights.sum(axis = -1, keepdims = True)
        return inds, weights
    inds = mx.argpartition(logits, kth = -top_k, axis = -1)[..., -top_k:]
    weights = mx.softmax(mx.take_along_axis(logits, inds, axis = -1), axis = -1)
    return inds, weights * scale[inds]


def _moe_router_out_dtype(logits, scale, mode):
    return mx.result_type(logits, scale) if mode == _GEMMA_ROUTING else logits.dtype


# Qwen routing never reads `scale`; the kernel takes one because its input list is fixed.
_MOE_ROUTER_NO_SCALE = mx.zeros((1,), dtype = mx.float32)


@_cache_first_use
def _moe_router_verified(dtype, scale_dtype, experts, top_k, mode, normalize):
    _staged_ready()
    if mode == _QWEN_ROUTING:
        scale = _MOE_ROUTER_NO_SCALE
    else:
        scale = mx.random.uniform(0.5, 1.5, (experts,), key = mx.random.key(experts)).astype(scale_dtype)
    probes = [mx.random.normal((rows, experts), key = mx.random.key(rows)) * 3 for rows in (1, 9)]
    probes.append(mx.random.randint(0, 4, (9, experts), key = mx.random.key(0)))  # top-k boundary ties
    for logits in probes:
        logits = logits.astype(dtype)
        native = _native_moe_router(logits, scale, top_k, mode, normalize)
        fused = _run_moe_router(logits, scale, top_k, mode, normalize,
                                _moe_router_out_dtype(logits, scale, mode))
        if not _settled(all(a.dtype == b.dtype and mx.array_equal(a, b) for a, b in zip(native, fused))):
            logger.warning("the fused MoE router does not reproduce this MLX build's native rounding "
                           "for %s x%d top-%d; the native chain stays in use", dtype, experts, top_k)
            return False
    return True


def _fused_moe_router(logits, scale, top_k, mode, normalize, run = True):
    """The fused routing, or None when this call has to take the native chain; `run=False` only checks."""
    # A 1-D input normalizes with a sum that rounds differently.
    if (logits.dtype not in _MOE_ROUTER_DTYPES or logits.size == 0 or logits.ndim < 2
            or not _moe_router_shape_ok(logits.shape[-1], top_k, mode)
            or not _moe_router_verified(logits.dtype, scale.dtype, logits.shape[-1], top_k,
                                        mode, normalize)):
        return None
    if not run:
        return ()
    return _run_moe_router(logits, scale, top_k, mode, normalize,
                           _moe_router_out_dtype(logits, scale, mode))


@_cache_first_use
def _moe_router_shared_verified(dtype, experts, top_k, normalize):
    _staged_ready()
    for rows in (1, 9):
        logits = (mx.random.normal((rows, experts), key = mx.random.key(rows)) * 3).astype(dtype)
        gate = (mx.random.normal((rows, 1), key = mx.random.key(rows + 1)) * 8).astype(dtype)
        native = _native_moe_router(logits, _MOE_ROUTER_NO_SCALE, top_k, _QWEN_ROUTING, normalize)
        fused = _run_moe_router(logits, _MOE_ROUTER_NO_SCALE, top_k, _QWEN_ROUTING, normalize, dtype, gate)
        if not _settled(all(a.dtype == b.dtype and mx.array_equal(a, b)
                            for a, b in zip(native + (mx.sigmoid(gate),), fused))):
            logger.warning("the fused MoE router does not reproduce this MLX build's sigmoid for %s; "
                           "the shared-expert gate stays a separate sigmoid", dtype)
            return False
    return True


def _fused_moe_router_shared(logits, gate, top_k, normalize):
    """The Qwen routing and `mx.sigmoid(gate)` from one launch, or None for the separate sigmoid."""
    if (gate.dtype != logits.dtype or gate.shape != (*logits.shape[:-1], 1)
            or _fused_moe_router(logits, _MOE_ROUTER_NO_SCALE, top_k, _QWEN_ROUTING, normalize, run = False) is None
            or not _moe_router_shared_verified(logits.dtype, logits.shape[-1], top_k, normalize)):
        return None
    return _run_moe_router(logits, _MOE_ROUTER_NO_SCALE, top_k, _QWEN_ROUTING, normalize, logits.dtype, gate)


# mlx_vlm 0.7.1+ `_shared_expert_scale`: `mx.sigmoid(self.shared_expert_gate(x))`. qwen4_exp overrides it.
_STOCK_SHARED_EXPERT_SCALE = "6399d93293b7fedd"


@functools.cache
def _stock_shared_expert_scale(function):
    if not isinstance(function, FunctionType) or hasattr(function, "__wrapped__") or function.__closure__:
        return False
    try:
        return (_ast_fingerprint(function) == _STOCK_SHARED_EXPERT_SCALE
                and function.__globals__.get("mx") is mx)
    except (OSError, TypeError, SyntaxError):
        return False


def _drifted_call(self, native):
    """The base class's routing body once it or its `mx` alias drifted from the pinned one, else None."""
    current = type(self)._unsloth_router_native.__call__
    if current is native and native.__globals__.get("mx") is mx:
        return None
    return current


# Bitwise copies of MLX's unsorted one-row gather (qmv_fast / fp_qmv_fast), compiled SwiGLU and the block's
# combine. Headers are trimmed from the installed MLX since `metal_kernel` hashes its whole source per launch.
_INCLUDE = re.compile(r'#include "([^"]+)"')
# (header, first declaration kept, first declaration dropped); None is the header's start or end.
_SIGMOID = ("unary_ops.h", "Sigmoid", "Sign")
_FAMILIES = {
    True: (("quantized.h", None, "qdot"), _SIGMOID),
    False: (("fp_quantized.h", None, "qdot"), _SIGMOID),
}

_HALF = (mx.bfloat16, mx.float16)
_INDS = (mx.uint32, mx.int32)
# Stock sums fewer than 32 slots with col_reduce_small, whose order the kernel reproduces.
_MAX_SLOTS = 31
_MAX_SIMDS = 16
_GATE_UP_ROWS = 2
_DOWN_ROWS = 4
_INPUTS = {
    "gate_up": ("wg", "sg", "bg", "wu", "su", "bu", "x", "inds", "k", "n", "top_k"),
    "down": ("w", "ws", "wb", "x", "inds", "scores", "shared", "s", "k", "n", "top_k"),
    "gate_up_fold": ("wg", "sg", "bg", "wu", "su", "bu", "cg", "csg", "cbg", "cu", "csu", "cbu", "x", "inds", "k", "n", "top_k", "routes"),
    "down_fold": ("w", "ws", "wb", "cw", "cs", "cb", "x", "inds", "scores", "shared", "k", "n", "top_k", "routes"),
}

_QDOT = r"""
#define UNROLL _Pragma("clang loop unroll(full)")

#ifdef UNSLOTH_AFFINE
// qmv_fast reads two packs per lane (one at 2 bits); qmv reads one.
template <typename T, int bits, int fast>
struct Lane {
  typedef T scale_t;
  static constexpr constant int packs = fast && bits != 2 ? 2 : 1;
  static constexpr constant int pack_factor = get_pack_factor<bits, 32>();
  static constexpr constant int bytes_per_pack = get_bytes_per_pack<bits, 32>();
};

#ifdef UNSLOTH_GROUPED_HALF_CODES
// Subnormal half masks multiply activations shifted by 24 exponent bits.

struct AffineTerm {
  float value;
  void operator=(ushort code) { value = float(as_type<half>(code)); }
  operator float() const { return value; }
};
#else
using AffineTerm = float;
#endif

template <typename U, int values_per_thread, int bits>
struct Terms;

template <typename U, int values_per_thread>
struct Terms<U, values_per_thread, 2> {
  U t[values_per_thread];
  void load(const device uint8_t* w) {
    UNROLL for (int i = 0; i < values_per_thread / 4; i++) {
      t[4 * i] = w[i] & 0x03;
      t[4 * i + 1] = w[i] & 0x0c;
      t[4 * i + 2] = w[i] & 0x30;
      t[4 * i + 3] = w[i] & 0xc0;
    }
  }
  U dot(const thread U* x) {
    U accum = 0;
    UNROLL for (int i = 0; i < values_per_thread / 4; i++) {
      accum += (x[4 * i] * t[4 * i] + x[4 * i + 1] * t[4 * i + 1] + x[4 * i + 2] * t[4 * i + 2] + x[4 * i + 3] * t[4 * i + 3]);
    }
    return accum;
  }
};

template <typename U, int values_per_thread>
struct Terms<U, values_per_thread, 3> {
  AffineTerm t[values_per_thread / 8 * 10];
  void load(const device uint8_t* w) {
    UNROLL for (int i = 0; i < values_per_thread / 8; i++) {
      t[10 * i] = w[3 * i] & 0x07;
      t[10 * i + 1] = w[3 * i] & 0x38;
      t[10 * i + 2] = w[3 * i] & 0xc0;
      t[10 * i + 3] = w[3 * i + 1] & 0x01;
      t[10 * i + 4] = w[3 * i + 1] & 0x0e;
      t[10 * i + 5] = w[3 * i + 1] & 0x70;
      t[10 * i + 6] = w[3 * i + 1] & 0x80;
      t[10 * i + 7] = w[3 * i + 2] & 0x03;
      t[10 * i + 8] = w[3 * i + 2] & 0x1c;
      t[10 * i + 9] = w[3 * i + 2] & 0xe0;
    }
  }
  U dot(const thread U* x) {
    U accum = 0;
    UNROLL for (int i = 0; i < values_per_thread / 8; i++) {
      accum += t[10 * i] * x[8 * i];
      accum += t[10 * i + 1] * x[8 * i + 1];
      accum += t[10 * i + 2] * x[8 * i + 2];
      accum += t[10 * i + 3] * (x[8 * i + 2] * 256.0f);
      accum += t[10 * i + 4] * x[8 * i + 3];
      accum += t[10 * i + 5] * x[8 * i + 4];
      accum += t[10 * i + 6] * x[8 * i + 5];
      accum += t[10 * i + 7] * (x[8 * i + 5] * 256.0f);
      accum += t[10 * i + 8] * x[8 * i + 6];
      accum += t[10 * i + 9] * x[8 * i + 7];
    }
    return accum;
  }
};

template <typename U, int values_per_thread>
struct Terms<U, values_per_thread, 4> {
  U t[values_per_thread];
  // Codes as subnormal halves, q * 2^-24: no integer conversion, about 10% of a route's time on M5. With x left
  // unscaled every product is stock's times 2^-24 exactly, so sums round alike unless a product underflows fp32.
  void load(const device uint8_t* w) {
    const device uint* ws = (const device uint*)w;
    UNROLL for (int i = 0; i < values_per_thread / 8; i++) {
      const uint v = ws[i];
      UNROLL for (int m = 0; m < 4; m++) {
        const half2 c = as_type<half2>((v >> (4 * m)) & 0x000F000Fu);
        t[8 * i + m] = c.x;
        t[8 * i + 4 + m] = c.y;
      }
    }
  }
  U dot(const thread U* x) {
    U accum = 0;
    UNROLL for (int i = 0; i < values_per_thread / 4; i++) {
      accum += (x[4 * i] * t[4 * i] + x[4 * i + 1] * t[4 * i + 1] + x[4 * i + 2] * t[4 * i + 2] + x[4 * i + 3] * t[4 * i + 3]);
    }
    return accum;
  }
};

template <typename U, int values_per_thread>
struct Terms<U, values_per_thread, 5> {
  AffineTerm t[values_per_thread / 8 * 12];
  void load(const device uint8_t* w) {
    UNROLL for (int i = 0; i < values_per_thread / 8; i++) {
      t[12 * i] = w[5 * i] & 0x1f;
      t[12 * i + 1] = w[5 * i] & 0xe0;
      t[12 * i + 2] = w[5 * i + 1] & 0x3;
      t[12 * i + 3] = w[5 * i + 1] & 0x7c;
      t[12 * i + 4] = w[5 * i + 1] & 0x80;
      t[12 * i + 5] = w[5 * i + 2] & 0xf;
      t[12 * i + 6] = w[5 * i + 2] & 0xf0;
      t[12 * i + 7] = w[5 * i + 3] & 0x1;
      t[12 * i + 8] = w[5 * i + 3] & 0x3e;
      t[12 * i + 9] = w[5 * i + 3] & 0xc0;
      t[12 * i + 10] = w[5 * i + 4] & 0x7;
      t[12 * i + 11] = w[5 * i + 4] & 0xf8;
    }
  }
  U dot(const thread U* x) {
    U accum = 0;
    UNROLL for (int i = 0; i < values_per_thread / 8; i++) {
      accum += t[12 * i] * x[8 * i];
      accum += t[12 * i + 1] * x[8 * i + 1];
      accum += t[12 * i + 2] * (x[8 * i + 1] * 256.0f);
      accum += t[12 * i + 3] * x[8 * i + 2];
      accum += t[12 * i + 4] * x[8 * i + 3];
      accum += t[12 * i + 5] * (x[8 * i + 3] * 256.0f);
      accum += t[12 * i + 6] * x[8 * i + 4];
      accum += t[12 * i + 7] * (x[8 * i + 4] * 256.0f);
      accum += t[12 * i + 8] * x[8 * i + 5];
      accum += t[12 * i + 9] * x[8 * i + 6];
      accum += t[12 * i + 10] * (x[8 * i + 6] * 256.0f);
      accum += t[12 * i + 11] * x[8 * i + 7];
    }
    return accum;
  }
};

template <typename U, int values_per_thread>
struct Terms<U, values_per_thread, 6> {
  AffineTerm t[values_per_thread / 4 * 6];
  void load(const device uint8_t* w) {
    UNROLL for (int i = 0; i < values_per_thread / 4; i++) {
      t[6 * i] = w[3 * i] & 0x3f;
      t[6 * i + 1] = w[3 * i] & 0xc0;
      t[6 * i + 2] = w[3 * i + 1] & 0x0f;
      t[6 * i + 3] = w[3 * i + 1] & 0xf0;
      t[6 * i + 4] = w[3 * i + 2] & 0x03;
      t[6 * i + 5] = w[3 * i + 2] & 0xfc;
    }
  }
  U dot(const thread U* x) {
    U accum = 0;
    UNROLL for (int i = 0; i < values_per_thread / 4; i++) {
      accum += t[6 * i] * x[4 * i];
      accum += t[6 * i + 1] * x[4 * i + 1];
      accum += t[6 * i + 2] * (x[4 * i + 1] * 256.0f);
      accum += t[6 * i + 3] * x[4 * i + 2];
      accum += t[6 * i + 4] * (x[4 * i + 2] * 256.0f);
      accum += t[6 * i + 5] * x[4 * i + 3];
    }
    return accum;
  }
};

template <typename U, int values_per_thread>
struct Terms<U, values_per_thread, 8> {
  U t[values_per_thread];
  void load(const device uint8_t* w) {
    UNROLL for (int i = 0; i < values_per_thread; i++) {
      t[i] = w[i];
    }
  }
  U dot(const thread U* x) {
    U accum = 0;
    UNROLL for (int i = 0; i < values_per_thread; i++) {
      accum += x[i] * t[i];
    }
    return accum;
  }
};

// x as `Terms<bits>` reads it; a dot of its 4-bit codes wants `code_unit` on its scale.
template <typename T, typename U, int values_per_thread, int bits>
inline U load_terms_x(const device T* x, thread U* x_thread) {
  if constexpr (bits != 4) {
    return load_vector<T, U, values_per_thread, bits>(x, x_thread);
  } else {
    U sum = 0;
    UNROLL for (int i = 0; i < values_per_thread; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1];
      x_thread[i + 2] = x[i + 2];
      x_thread[i + 3] = x[i + 3];
    }
    return sum;
  }
}

template <int bits>
constexpr float code_unit() { return bits == 4 ? 16777216.0f : 1.0f; }
#else
template <typename T, int bits, int fast>
struct Lane {
  typedef uint8_t scale_t;
  static constexpr constant int packs = 2;
  static constexpr constant int pack_factor = get_pack_factor<32, bits>();
  static constexpr constant int bytes_per_pack = get_bytes_per_pack<32>();
};

template <typename U, int values_per_thread, int bits>
struct Terms {
  U t[values_per_thread];
  void load(const device uint8_t* w) {
    if constexpr (bits == 4) {
      const device uint16_t* ws = (const device uint16_t*)w;
      UNROLL for (int i = 0; i < values_per_thread / 4; i++) {
        t[4 * i] = Dequantize<4>{}(ws[i]);
        t[4 * i + 1] = Dequantize<4>{}(ws[i] >> 4);
        t[4 * i + 2] = Dequantize<4>{}(ws[i] >> 8);
        t[4 * i + 3] = Dequantize<4>{}(ws[i] >> 12);
      }
    } else {
      UNROLL for (int i = 0; i < values_per_thread; i++) {
        t[i] = Dequantize<8>{}(w[i]);
      }
    }
  }
  U dot(const thread U* x) {
    U accum = 0;
    if constexpr (bits == 4) {
      UNROLL for (int i = 0; i < values_per_thread / 4; i++) {
        accum += (x[4 * i] * t[4 * i] + x[4 * i + 1] * t[4 * i + 1] + x[4 * i + 2] * t[4 * i + 2] + x[4 * i + 3] * t[4 * i + 3]);
      }
    } else {
      UNROLL for (int i = 0; i < values_per_thread; i++) {
        accum += x[i] * t[i];
      }
    }
    return accum;
  }
};
#endif
"""

_SLOTS = r"""
// Stock's `(y * scores[..., None]).sum(axis=-2)` over k < 32 products `stride` apart: MLX's col_reduce_small, whose
// min(8, k) row groups each sum from T(0), then fold into the first; a single product is copied as it is.
template <typename T, typename Products>
T slot_sum(Products p, int stride, int k) {
  if (k == 1) {
    return p[0];
  }
  const int groups = min(k, 8);
  T acc;
  for (int j = 0; j < groups; j++) {
    T total = T(0);
    for (int i = j; i < k; i += groups) {
      total = p[i * stride] + total;
    }
    acc = j == 0 ? total : total + acc;
  }
  return acc;
}

template <typename T>
T shared_add(T acc, T shared, T s) {
  T scaled = shared * s;
  return acc + scaled;
}
"""

_ROUTED = r"""
struct ExpertParams {
  int K;
  int N;
  int top_k;
  int64_t w[2][3]; // per-expert byte strides of (weight, scales, biases) per projection
};

template <typename T, int group_size, int bits, int out, int fast>
struct Dots {
  typedef float U;
  typedef Lane<T, bits, fast> lane;
  static constexpr constant int values_per_thread = lane::pack_factor * lane::packs;
  static constexpr constant int block_size = values_per_thread * SIMD_SIZE;
  static constexpr constant int scale_step = group_size / values_per_thread;
  struct Proj {
    const device uint8_t* w;
    const device typename lane::scale_t* s;
    const device T* b;
  };

  static Proj proj(const device uint8_t* w, const device uint8_t* s, const device uint8_t* b, int K, int n0, int lane_id) {
    const int K_w = K * lane::bytes_per_pack / lane::pack_factor;
    const int K_g = K / group_size;
    return Proj{
        w + n0 * K_w + lane_id * lane::packs * lane::bytes_per_pack,
        (const device typename lane::scale_t*)s + n0 * K_g + lane_id / scale_step,
        (const device T*)b + n0 * K_g + lane_id / scale_step};
  }

  static void rows(Proj p, int K, thread Terms<U, values_per_thread, bits>& terms, const thread U* xt, U sum, thread U* result) {
    const int K_w = K * lane::bytes_per_pack / lane::pack_factor;
    const int K_g = K / group_size;
    UNROLL for (int o = 0; o < out; o++) {
      terms.load(p.w + o * K_w);
#ifdef UNSLOTH_AFFINE
      U s = p.s[o * K_g] * code_unit<bits>();
      U b = p.b[o * K_g];
      result[o] += s * terms.dot(xt) + sum * b;
#else
      U s = dequantize_scale<U, group_size>(p.s[o * K_g]);
      result[o] += s * terms.dot(xt);
#endif
    }
  }

  template <int P>
  static void run(thread Proj* p, const device T* x, int K, int lane_id, thread U* result) {
    thread U xt[values_per_thread];
    U sum = 0;
    Terms<U, values_per_thread, bits> terms;
    x += lane_id * values_per_thread;
    for (int k = 0; k < K; k += block_size) {
      // qmv's last block: lanes past K add nothing.
      if (fast || k + lane_id * values_per_thread < K) {
#ifdef UNSLOTH_AFFINE
        sum = load_terms_x<T, U, values_per_thread, bits>(x, xt);
#else
        load_vector<T, U, values_per_thread>(x, xt);
#endif
        UNROLL for (int j = 0; j < P; j++) {
          rows(p[j], K, terms, xt, sum, result + j * out);
        }
      }
      UNROLL for (int j = 0; j < P; j++) {
        p[j].w += block_size * lane::bytes_per_pack / lane::pack_factor;
        p[j].s += block_size / group_size;
        p[j].b += block_size / group_size;
      }
      x += block_size;
    }
    UNROLL for (int i = 0; i < P * out; i++) {
      result[i] = simd_sum(result[i]);
    }
  }
};

template <typename T, int group_size, int bits, int out, int fast>
METAL_FUNC void gate_up_rows(
    const device uint8_t* wg,
    const device uint8_t* sg,
    const device uint8_t* bg,
    const device uint8_t* wu,
    const device uint8_t* su,
    const device uint8_t* bu,
    const device T* x,
    int64_t e,
    uint row,
    device T* y,
    ExpertParams p,
    uint3 tid,
    uint3 lid) {
  typedef Dots<T, group_size, bits, out, fast> dots;
  const int lane = lid.x;
  const int n0 = tid.x * (2 * out) + lid.y * out;
  x += size_t(row) * p.K;
  y += size_t(tid.y) * p.N + n0;
  thread typename dots::U result[2 * out] = {};
  thread typename dots::Proj proj[2] = {
      dots::proj(wg + e * p.w[0][0], sg + e * p.w[0][1], bg + e * p.w[0][2], p.K, n0, lane),
      dots::proj(wu + e * p.w[1][0], su + e * p.w[1][1], bu + e * p.w[1][2], p.K, n0, lane)};
  dots::template run<2>(proj, x, p.K, lane, result);
  // Lane o finishes activation o.
  UNROLL for (int o = 0; o < out; o++) {
    if (lane == o) {
      T gate = static_cast<T>(result[o]);
      T up = static_cast<T>(result[out + o]);
      T s = Sigmoid{}(gate);
      T a = gate * s;
      y[o] = a * up;
    }
  }
}

// With `fold`, a row's top_k routes take one more simdgroup, the shared expert's, whose rows follow the `routes` routes in x.
template <typename T, int group_size, int bits, int out, int fast, int fold, typename Inds, typename Scores, typename Shared, typename S>
METAL_FUNC void down_rows(
    const device uint8_t* w,
    const device uint8_t* ws,
    const device uint8_t* wb,
    const device uint8_t* cw,
    const device uint8_t* cs,
    const device uint8_t* cb,
    size_t routes,
    const device T* x,
    Inds inds,
    Scores scores,
    Shared shared,
    S s,
    device T* y,
    ExpertParams p,
    threadgroup T* products,
    uint3 tid,
    uint3 lid,
    uint3 lsize) {
  typedef Dots<T, group_size, bits, out, fast> dots;
  const int lane = lid.x;
  const int n0 = tid.x * out;
  const size_t route = size_t(tid.y) * p.top_k;
  for (int slot = lid.y; slot < p.top_k + fold; slot += lsize.y) {
    const bool common = fold && slot == p.top_k;
    const T score = common ? T(0) : T(scores[route + slot]);
    thread typename dots::U result[out] = {};
    thread typename dots::Proj proj;
    if (common) {
      proj = dots::proj(cw, cs, cb, p.K, n0, lane);
      dots::template run<1>(&proj, x + (routes + tid.y) * p.K, p.K, lane, result);
    } else {
      const int64_t e = inds[route + slot];
      proj = dots::proj(w + e * p.w[0][0], ws + e * p.w[0][1], wb + e * p.w[0][2], p.K, n0, lane);
      dots::template run<1>(&proj, x + (route + slot) * p.K, p.K, lane, result);
    }
    UNROLL for (int o = 0; o < out; o++) {
      if (lane == o) {
        products[slot * out + o] = common ? static_cast<T>(result[o]) : static_cast<T>(result[o]) * score;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid.y == 0 && lane < out) {
    const size_t i = size_t(tid.y) * p.N + n0 + lane;
    T common;
    if constexpr (fold) {
      common = products[p.top_k * out + lane];
    } else {
      common = s[i];
    }
    y[i] = shared_add(slot_sum<T>(products + lane, out, p.top_k), shared[tid.y], common);
  }
}
"""

_BODIES = {
    "gate_up": r"""
  const ExpertParams p{k, n, top_k, {
      {wg_strides[0] * int64_t(sizeof(*wg)), sg_strides[0] * int64_t(sizeof(*sg)), bg_strides[0] * int64_t(sizeof(*bg))},
      {wu_strides[0] * int64_t(sizeof(*wu)), su_strides[0] * int64_t(sizeof(*su)), bu_strides[0] * int64_t(sizeof(*bu))}}};
  gate_up_rows<T, group_size, bits, out, fast>(
      (const device uint8_t*)wg, (const device uint8_t*)sg, (const device uint8_t*)bg,
      (const device uint8_t*)wu, (const device uint8_t*)su, (const device uint8_t*)bu,
      x, inds[threadgroup_position_in_grid.y], threadgroup_position_in_grid.y / top_k, y, p,
      threadgroup_position_in_grid, thread_position_in_threadgroup);
""",
    "gate_up_fold": r"""
  const ExpertParams p{k, n, top_k, {
      {wg_strides[0] * int64_t(sizeof(*wg)), sg_strides[0] * int64_t(sizeof(*sg)), bg_strides[0] * int64_t(sizeof(*bg))},
      {wu_strides[0] * int64_t(sizeof(*wu)), su_strides[0] * int64_t(sizeof(*su)), bu_strides[0] * int64_t(sizeof(*bu))}}};
  const int route = threadgroup_position_in_grid.y;
  const bool common = route >= routes;
  gate_up_rows<T, group_size, bits, out, fast>(
      common ? (const device uint8_t*)cg : (const device uint8_t*)wg, common ? (const device uint8_t*)csg : (const device uint8_t*)sg,
      common ? (const device uint8_t*)cbg : (const device uint8_t*)bg, common ? (const device uint8_t*)cu : (const device uint8_t*)wu,
      common ? (const device uint8_t*)csu : (const device uint8_t*)su, common ? (const device uint8_t*)cbu : (const device uint8_t*)bu,
      x, common ? 0 : int64_t(inds[route]), common ? route - routes : route / top_k, y, p,
      threadgroup_position_in_grid, thread_position_in_threadgroup);
""",
    "down": r"""
  threadgroup T products[31 * out];
  const ExpertParams p{k, n, top_k, {{w_strides[0] * int64_t(sizeof(*w)), ws_strides[0] * int64_t(sizeof(*ws)), wb_strides[0] * int64_t(sizeof(*wb))}, {}}};
  down_rows<T, group_size, bits, out, fast, 0>(
      (const device uint8_t*)w, (const device uint8_t*)ws, (const device uint8_t*)wb, nullptr, nullptr, nullptr, 0, x, inds, scores, shared, s, y, p,
      products, threadgroup_position_in_grid, thread_position_in_threadgroup, threads_per_threadgroup);
""",
    "down_fold": r"""
  threadgroup T products[32 * out];
  const ExpertParams p{k, n, top_k, {{w_strides[0] * int64_t(sizeof(*w)), ws_strides[0] * int64_t(sizeof(*ws)), wb_strides[0] * int64_t(sizeof(*wb))}, {}}};
  down_rows<T, group_size, bits, out, fast, 1>(
      (const device uint8_t*)w, (const device uint8_t*)ws, (const device uint8_t*)wb,
      (const device uint8_t*)cw, (const device uint8_t*)cs, (const device uint8_t*)cb, routes, x, inds, scores, shared, shared, y, p,
      products, threadgroup_position_in_grid, thread_position_in_threadgroup, threads_per_threadgroup);
""",
}


def _boundary(text, name):
    # Start of the top-level declaration of `name`: the line after the previous closing brace.
    match = re.search(rf"^\w.*\b{name}\s*[({{]", text, re.M)
    if match is None:
        raise RuntimeError(f"the installed MLX headers no longer declare {name}")
    at = match.start()
    return text.index("\n", text.rfind("\n}", 0, at) + 1) + 1


def _inline(path, seen, first = None, stop = None):
    if path in seen:
        return ""
    seen.add(path)
    text = (Path(mx.__file__).parent / "include" / path).read_text()
    text = text[_boundary(text, first) if first else 0 : _boundary(text, stop) if stop else len(text)]
    return _INCLUDE.sub(lambda m: _inline(m.group(1), seen), text).replace("#pragma once", "")


def _mlx_headers(affine):
    # utils.h and what it includes are already in metal_kernel's preamble.
    seen = set()
    _inline("mlx/backend/metal/kernels/utils.h", seen)
    return "".join(
        _inline(f"mlx/backend/metal/kernels/{name}", seen, first, stop)
        for name, first, stop in _FAMILIES[affine]
    )


_EXPERT_DIMENSIONS = ("k", "n", "top_k")
_SHORT_MOE_QUANT = (64, 4, "affine")


@functools.cache
def _kernel(name, affine, fixed_dimensions = False):
    try:
        if not mx.metal.is_available():
            return None
        header = _mlx_headers(affine) + ("#define UNSLOTH_AFFINE 1\n" if affine else "")
        return mx.fast.metal_kernel(
            name = f"unsloth_moe_{name}_{'affine' if affine else 'fp'}" + ("_fixed" if fixed_dimensions else ""),
            input_names = [arg for arg in _INPUTS[name] if not fixed_dimensions or arg not in _EXPERT_DIMENSIONS],
            output_names = ["y"],
            source = _BODIES[name],
            header = header + _QDOT + _SLOTS + _ROUTED,
            ensure_row_contiguous = False,
        )
    except (AttributeError, OSError, RuntimeError, TypeError):
        return None


@functools.lru_cache(maxsize = 64)
def _scalar(value):
    return mx.array(value, mx.int32)


def _values_per_thread(mode, bits, fast = True):
    if mode != "affine":
        return 2 * 32 // bits
    pack_factor = 8 if bits in (3, 5) else 4 if bits == 6 else 32 // bits
    return pack_factor * (1 if bits == 2 or not fast else 2)


def _trailing(a, dtype, rows, cols):
    return a.dtype == dtype and a.ndim >= 2 and a.shape[-2:] == (rows, cols)


def _one_row_kernel(mode, group_size, bits, dtype, k, n, w, scales, biases):
    """MLX's one-row gather kernel for (K, N) with these weights: 1 for qmv_fast / fp_qmv_fast, 0 for the affine
    qmv, -1 for one the routed kernels do not reproduce."""
    affine = mode == "affine"
    known = (
        (affine and 2 <= bits <= 8 and bits != 7 and group_size in (32, 64, 128))
        or (mode == "mxfp4" and bits == 4 and group_size == 32)
        or (mode == "mxfp8" and bits == 8 and group_size == 32)
        or (mode == "nvfp4" and bits == 4 and group_size == 16)
    )
    if not known or scales is None or affine != (biases is not None):
        return -1
    # MLX's qmv_fast_k_alignment: qmv_fast's K step.
    fast = k % (_values_per_thread(mode, bits) * 32) == 0
    if n % 8 != 0 or n < 16 or not (fast or affine) or group_size < _values_per_thread(mode, bits, fast):
        return -1
    shaped = (
        _trailing(w, mx.uint32, n, k * bits // 32)
        and _trailing(scales, dtype if affine else mx.uint8, n, k // group_size)
        and (not affine or _trailing(biases, dtype, n, k // group_size))
    )
    return int(fast) if shaped else -1


def _key(a):
    return None if a is None else (a.shape, a.dtype)


class _Spec:
    __slots__ = ("shape", "dtype", "ndim", "size")

    def __init__(self, key):
        self.shape, self.dtype = key
        self.ndim, self.size = len(self.shape), math.prod(self.shape)


def _specs(keys):
    return [None if k is None else _Spec(k) for k in keys]


def _projection(t, mode, group_size, bits, dtype, k):
    """(N, MLX's one-row kernel) of one projection's (weight, scales[, biases]) with one weight per expert, else (-1, -1)."""
    if len(t) != (3 if mode == "affine" else 2) or any(a.ndim != 3 or a.shape[0] != t[0].shape[0] for a in t):
        return -1, -1
    n = t[0].shape[-2]
    scales, biases = (list(t[1:]) + [None])[:2]
    fast = _one_row_kernel(mode, group_size, bits, dtype, k, n, t[0], scales, biases)
    return (n, fast) if fast >= 0 else (-1, -1)


def _launch(name, affine, dtype, quant, out_rows, per, projections, experts, shape, grid, threadgroup, k, n, top_k, routes):
    fixed_dimensions = (
        affine and dtype == mx.bfloat16 and quant[2] == 1
        and 5 <= routes // top_k <= 8 and not _prefer_grouped_experts(routes // top_k, quant[1])
    )
    call = _kernel(name, affine, fixed_dimensions)
    if call is None:
        return None
    dimensions = (k, n, top_k)
    scalars = [] if fixed_dimensions else list(map(_scalar, dimensions))
    args = dict(
        template = [("T", dtype), ("group_size", quant[0]), ("bits", quant[1]), ("out", out_rows), ("fast", quant[2])],
        grid = grid,
        threadgroup = threadgroup,
        output_shapes = [shape],
        output_dtypes = [dtype],
    )
    if fixed_dimensions:
        args["template"].extend(zip(_EXPERT_DIMENSIONS, dimensions))

    def run(*arrays):
        weights, activations = arrays[: projections * per], arrays[projections * per :]
        bound = []
        for j in range(projections):
            t = weights[j * per : (j + 1) * per]
            # The fp kernel never reads the biases stand-in; slicing to reachable experts bounds the command buffer size.
            bound += [t[min(i, per - 1)][: min(routes, experts)] for i in range(3)]
        return call(inputs = [*bound, *map(mx.contiguous, activations), *scalars], **args)[0]

    return mx.compile(run)


@functools.lru_cache(maxsize = 1024)
def _gate_up_plan(x, inds, gate, up, group_size, bits, mode):
    x, inds = _specs((x, inds))
    gate, up = _specs(gate), _specs(up)
    if (
        x.ndim == 0
        or x.dtype not in _HALF
        or inds.ndim != x.ndim
        or inds.dtype not in _INDS
        or inds.shape[-1] < 1
        or x.shape[:-1] != inds.shape[:-1]
    ):
        return None
    k = x.shape[-1]
    n, fast = _projection(gate, mode, group_size, bits, x.dtype, k)
    if (n < 0 or n % (2 * _GATE_UP_ROWS) != 0
            or _projection(up, mode, group_size, bits, x.dtype, k) != (n, fast)
            or gate[0].shape[0] != up[0].shape[0]):
        return None
    shape, routes = (*inds.shape, n), math.prod(inds.shape)
    if routes == 0:
        return shape, x.dtype
    return _launch(
        "gate_up", mode == "affine", x.dtype, (group_size, bits, fast), _GATE_UP_ROWS, len(gate), 2,
        gate[0].shape[0], shape, grid = (32 * n // (2 * _GATE_UP_ROWS), 2 * routes, 1),
        threadgroup = (32, 2, 1), k = k, n = n, top_k = inds.shape[-1], routes = routes,
    )


def _combinable(x, scores, shared, s, n):
    t = x.dtype
    if t not in _HALF or any(a.dtype != t for a in (scores, shared, s)) or x.ndim < 2 or scores.ndim != x.ndim - 1:
        return False
    if shared.ndim != scores.ndim or s.ndim != scores.ndim:
        return False
    lead = scores.shape[:-1]
    return (
        1 <= scores.shape[-1] <= _MAX_SLOTS
        and x.shape[: scores.ndim] == scores.shape
        and shared.shape == (*lead, 1)
        and s.shape == (*lead, n)
    )


@functools.lru_cache(maxsize = 1024)
def _down_plan(x, inds, scores, shared, s, w, group_size, bits, mode):
    x, inds, scores, shared, s = _specs((x, inds, scores, shared, s))
    w = _specs(w)
    if x.ndim < 2 or inds.dtype not in _INDS or inds.shape != scores.shape:
        return None
    n, fast = _projection(w, mode, group_size, bits, x.dtype, x.shape[-1])
    if n < 0 or n % _DOWN_ROWS != 0 or not _combinable(x, scores, shared, s, n):
        return None
    routes, top_k = math.prod(inds.shape), scores.shape[-1]
    if math.prod(s.shape) == 0:
        return s.shape, x.dtype
    simds = min(top_k, _MAX_SIMDS)
    return _launch(
        "down", mode == "affine", x.dtype, (group_size, bits, fast), _DOWN_ROWS, len(w), 1, w[0].shape[0],
        s.shape, grid = (32 * n // _DOWN_ROWS, simds * (routes // top_k), 1),
        threadgroup = (32, simds, 1), k = x.shape[-1], n = n, top_k = top_k, routes = routes,
    )


def _run(launch, weights, activations):
    if launch is None:
        return None
    if not callable(launch):
        return mx.zeros(*launch)
    return launch(*weights, *activations)


def _routed_gate_up(x, inds, gate, up, group_size, bits, mode):
    """SwiGLU(gate, up) of experts `inds` (..., top_k) on x (..., K): (..., top_k, N), or None.

    `gate` and `up` are a projection's (weight, scales[, biases]) shaped (E, N, ...), read with their
    own expert stride, so row-slice views of a packed weight serve as they are.
    """
    launch = _gate_up_plan(_key(x), _key(inds), tuple(map(_key, gate)), tuple(map(_key, up)), group_size, bits, mode)
    return _run(launch, [*gate, *up], [x, inds])


def _routed_down(x, inds, scores, shared, s, w, group_size, bits, mode):
    """`(y * scores[..., None]).sum(-2) + shared * s` for y the down projections of x (..., top_k, K)
    by experts `inds`, or None."""
    launch = _down_plan(*map(_key, (x, inds, scores, shared, s)), tuple(map(_key, w)), group_size, bits, mode)
    return _run(launch, list(w), [x, inds, scores, shared, s])


# Rows up to which the shared expert rides the routed launches: only launch-bound GPUs (4-bit, no tensor units) gain.
_FOLD_GATE_UP_ROWS = 4
_FOLD_ROWS = 5


def _fold_launch(name, dtype, quant, out_rows, owned, shape, grid, threadgroup, k, n, top_k, routes, experts):
    call = _kernel(name, True)
    if call is None:
        return None
    scalars = [_scalar(k), _scalar(n), _scalar(top_k), _scalar(routes)]
    args = dict(template = [("T", dtype), ("group_size", quant[0]), ("bits", quant[1]), ("out", out_rows), ("fast", quant[2])],
                grid = grid, threadgroup = threadgroup, output_shapes = [shape], output_dtypes = [dtype])
    reachable = min(routes, experts)

    def run(*arrays):
        return call(inputs = [*(t[:reachable] for t in arrays[:owned]), *arrays[owned : 2 * owned],
                              *map(mx.contiguous, arrays[2 * owned:]), *scalars], **args)[0]

    return mx.compile(run)


@functools.lru_cache(maxsize = 1024)
def _fold_plan(x, inds, scores, shared, routed, common, group_size, bits):
    """The gate/up and down launches running a sparse block's routes and shared expert together, or None."""
    x, inds, scores, shared = _specs((x, inds, scores, shared))
    gate, up, down = map(_specs, routed)
    if (x.ndim == 0 or x.dtype not in _HALF or inds.ndim != x.ndim or inds.dtype not in _INDS or x.shape[:-1] != inds.shape[:-1]
            or scores.shape != inds.shape or scores.dtype != x.dtype or shared.dtype != x.dtype
            or shared.shape != (*inds.shape[:-1], 1) or not 1 <= inds.shape[-1] < min(_MAX_SLOTS, _MAX_SIMDS)):
        return None
    k, top_k, routes = x.shape[-1], inds.shape[-1], math.prod(inds.shape)
    n, fast = _projection(gate, "affine", group_size, bits, x.dtype, k)
    h, fast_down = _projection(down, "affine", group_size, bits, x.dtype, n) if n > 0 else (-1, -1)
    keys = [tuple(t.shape[1:] for t in p) for p in (gate, up, down)]
    if (n < 0 or h != k or n % (2 * _FOLD_GATE_UP_ROWS) != 0 or h % _DOWN_ROWS != 0 or routes == 0
            or _projection(up, "affine", group_size, bits, x.dtype, k) != (n, fast)
            or gate[0].shape[0] != up[0].shape[0] or gate[0].shape[0] != down[0].shape[0]
            or any(tuple(a[0] for a in c) != key or tuple(a[1] for a in c) != tuple(t.dtype for t in p)
                   for c, key, p in zip(common, keys, (gate, up, down)))):
        return None
    rows, experts = routes // top_k, gate[0].shape[0]
    quant = (group_size, bits, fast)
    gate_up = _fold_launch("gate_up_fold", x.dtype, quant, _FOLD_GATE_UP_ROWS, 6, (routes + rows, n),
                           (32 * n // (2 * _FOLD_GATE_UP_ROWS), 2 * (routes + rows), 1), (32, 2, 1), k, n, top_k, routes, experts)
    simds = top_k + 1
    last = _fold_launch("down_fold", x.dtype, (group_size, bits, fast_down), _DOWN_ROWS, 3, (*inds.shape[:-1], h),
                        (32 * h // _DOWN_ROWS, simds * rows, 1), (32, simds, 1), n, h, top_k, routes, experts)
    return (gate_up, last) if gate_up is not None and last is not None else None


@functools.cache
def _shared_expert_bindings(cls):
    """What a stock `down(swiglu(gate(x), up(x)))` shared expert class resolves to, or None."""
    name = f"{cls.__name__}.__call__"
    return _resolved_bindings({cls.__module__: {name: "ec6fbfefb1f0b4c0", "swiglu": _MOE_ROUTED_FUNCTIONS["swiglu"]}, **_CONV_SILU_CONTRACT})


def _rows_packed(tensor):
    try:
        strides = memoryview(tensor).strides
    except (TypeError, ValueError, BufferError):
        return False
    return tensor.ndim == 2 and strides == (tensor.shape[1] * tensor.itemsize, tensor.itemsize)


_MOE_FOLD_VERDICTS = {}

_GROUPED_TILE = 2
_MOE_GROUPED_CHOICES = {}

_GROUPED_MAP = r"""
  // One thread per expert: its routes, in route order, split into tiles of TILE; tiles laid out by expert.
  const uint e = thread_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  threadgroup uint totals[32];
  uint count = 0;
  for (uint r = 0; r < R; ++r) count += uint(inds[r]) == e;
  const uint tiles = (count + TILE - 1) / TILE;
  const uint before = simd_prefix_exclusive_sum(tiles);
  if (lane == 31) totals[sg] = before + tiles;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint offset = before;
  for (uint j = 0; j < sg; ++j) offset += totals[j];
  uint live = 0;
  for (uint j = 0; j < E / 32; ++j) live += totals[j];
  for (uint t = 0; t < tiles; ++t) {
    experts[offset + t] = e;
    counts[offset + t] = min(uint(TILE), count - t * TILE);
  }
  uint at = 0;
  for (uint r = 0; r < R; ++r) {
    if (uint(inds[r]) == e) {
      routes[(offset + at / TILE) * TILE + at % TILE] = r;
      ++at;
    }
  }
  for (uint t = live + e; t < R; t += E) counts[t] = 0;
"""

_GROUPED_DOT = r"""
// Each route's dot is the routed kernels' own: lanes accumulate the same K blocks, then simd_sum. A tile's routes
// share one expert, so each weight block is loaded once for all of them, all of a block's rows before any dot.
template <typename T, int GS, int BITS, int OUT, int FAST, int ROWS, int P, typename X>
METAL_FUNC void grouped_dot(thread typename Dots<T, GS, BITS, OUT, FAST>::Proj* proj, const device X* x,
                            thread uint* rr, uint count, int K, int top_k, uint lane,
                            thread float (&result)[ROWS][P * OUT]) {
  typedef Dots<T, GS, BITS, OUT, FAST> D;
  constexpr int V = D::values_per_thread;
  Terms<float, V, BITS> terms[P * OUT];
  for (int k = 0; k < K; k += D::block_size) {
    if (FAST || k + lane * V < K) {
      float scale[P * OUT], bias[P * OUT];
      UNROLL for (int p = 0; p < P; ++p) {
        UNROLL for (int o = 0; o < OUT; ++o) {
          terms[p * OUT + o].load(proj[p].w + o * K * D::lane::bytes_per_pack / D::lane::pack_factor);
          scale[p * OUT + o] = proj[p].s[o * (K / GS)] * code_unit<BITS>();
          bias[p * OUT + o] = proj[p].b[o * (K / GS)];
        }
      }
      UNROLL for (int r = 0; r < ROWS; ++r) if (r < count) {
        thread float xt[V];
        float sum;
#ifdef UNSLOTH_GROUPED_HALF_CODES
        if constexpr (8 % BITS != 0) {
          const int chunk = k / V + lane;
          const device float* row = x + size_t(rr[r] / top_k) * (K + 2 * (K / V));
          UNROLL for (int j = 0; j < V; ++j) xt[j] = row[chunk * V + j];
          sum = row[K + chunk];
          if (row[K + K / V + chunk] != 0.0f) {
            UNROLL for (int i = 0; i < P * OUT; ++i) {
              auto term = terms[i];
              UNROLL for (int j = 0; j < sizeof(term.t) / sizeof(term.t[0]); ++j) term.t[j].value *= 16777216.0f;
              result[r][i] += scale[i] * term.dot(xt) + sum * bias[i];
            }
            continue;
          }
        } else
#endif
          sum = load_terms_x<T, float, V, BITS>(x + size_t(rr[r] / top_k) * K + k + lane * V, xt);
        UNROLL for (int i = 0; i < P * OUT; ++i) result[r][i] += scale[i] * terms[i].dot(xt) + sum * bias[i];
      }
    }
    UNROLL for (int p = 0; p < P; ++p) {
      proj[p].w += D::block_size * D::lane::bytes_per_pack / D::lane::pack_factor;
      proj[p].s += D::block_size / GS;
      proj[p].b += D::block_size / GS;
    }
  }
  UNROLL for (int r = 0; r < ROWS; ++r) if (r < count)
    UNROLL for (int i = 0; i < P * OUT; ++i) result[r][i] = simd_sum(result[r][i]);
}

// grouped_dot with the loops turned, so more outputs fit a SIMD group: a block's activations load once per row, then
// each output's codes load and meet every row. Each route's sum keeps grouped_dot's expression and order.
template <typename T, int GS, int BITS, int OUT, int FAST, int ROWS, int P, typename X>
METAL_FUNC void grouped_dot_wide(thread typename Dots<T, GS, BITS, OUT, FAST>::Proj* proj, const device X* x,
                                 thread uint* rr, uint count, int K, int top_k, uint lane,
                                 thread float (&result)[ROWS][P * OUT]) {
  static_assert(8 % BITS == 0, "whole-byte codes");
  typedef Dots<T, GS, BITS, OUT, FAST> D;
  constexpr int V = D::values_per_thread;
  for (int k = 0; k < K; k += D::block_size) {
    if (FAST || k + lane * V < K) {
      thread float xt[ROWS][V];
      float sum[ROWS];
      UNROLL for (int r = 0; r < ROWS; ++r) if (r < count)
        sum[r] = load_terms_x<T, float, V, BITS>(x + size_t(rr[r] / top_k) * K + k + lane * V, xt[r]);
      UNROLL for (int p = 0; p < P; ++p) {
        UNROLL for (int o = 0; o < OUT; ++o) {
          Terms<float, V, BITS> terms;
          terms.load(proj[p].w + o * K * D::lane::bytes_per_pack / D::lane::pack_factor);
          const float scale = proj[p].s[o * (K / GS)] * code_unit<BITS>();
          const float bias = proj[p].b[o * (K / GS)];
          UNROLL for (int r = 0; r < ROWS; ++r) if (r < count)
            result[r][p * OUT + o] += scale * terms.dot(xt[r]) + sum[r] * bias;
        }
      }
    }
    UNROLL for (int p = 0; p < P; ++p) {
      proj[p].w += D::block_size * D::lane::bytes_per_pack / D::lane::pack_factor;
      proj[p].s += D::block_size / GS;
      proj[p].b += D::block_size / GS;
    }
  }
  UNROLL for (int r = 0; r < ROWS; ++r) if (r < count)
    UNROLL for (int i = 0; i < P * OUT; ++i) result[r][i] = simd_sum(result[r][i]);
}
"""

_GROUPED_COMBINE = r"""
  const uint i = thread_position_in_grid.x;
  if (i >= M * N) return;
  const uint row = i / N, col = i % N;
  thread T products[TOP];
  for (uint j = 0; j < TOP; ++j) products[j] = y[(row * TOP + j) * N + col] * scores[row * TOP + j];
  out[i] = shared_add(slot_sum<T>(products, 1, TOP), shared[row], s[i]);
"""


_GROUPED_DOWN_SIMDS = 8

_GROUPED_DOWN_FUSED = r"""
  const uint lane = thread_index_in_simdgroup;
  const uint simd = simdgroup_index_in_threadgroup;
  const uint n0 = threadgroup_position_in_grid.x * OUT;
  threadgroup T products[ROUTES * OUT];
  for (uint tile = simd; tile < ROUTES; tile += SIMDS) {
    const uint count = counts[tile];
    if (!count) break;
    PROJECT
    UNROLL for (int r = 0; r < TILE; ++r) if (r < count && lane < OUT)
      products[rr[r] * OUT + lane] = T(result[r][lane]) * scores[rr[r]];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd < ROWS && lane < OUT) {
    const uint i = simd * N + n0 + lane;
    const T sum = slot_sum<T>(products + simd * TOP_K * OUT + lane, OUT, TOP_K);
    y[i] = shared_add(sum, shared[simd], s[i]);
  }
"""


def _grouped_projection_source(gate, fused = False):
    proj = lambda p, w, s, b: (
        f"p[{p}] = D::proj((const device uint8_t*){w} + e * {w}_strides[0] * sizeof(*{w}), "
        f"(const device uint8_t*){s} + e * {s}_strides[0] * sizeof(*{s}), "
        f"(const device uint8_t*){b} + e * {b}_strides[0] * sizeof(*{b}), K, n0, lane);\n")
    project = (
        "const uint e = experts[tile];\n"
        "thread uint rr[TILE];\n"
        "UNROLL for (int r = 0; r < TILE; ++r) if (r < count) rr[r] = routes[tile * TILE + r];\n"
        "typedef Dots<T, GS, BITS, OUT, FAST> D;\n"
        "typename D::Proj p[P];\n"
        + proj(0, "wg", "sg", "bg") + (proj(1, "wu", "su", "bu") if gate else "")
        + "thread float result[TILE][P * OUT] = {};\n"
        "static_assert(TILE == 2, \"a tile that is not a singleton is full\");\n"
        "if (count == 1) grouped_dot<T, GS, BITS, OUT, FAST, TILE, P>(p, x, rr, 1, K, TOP, lane, result); else grouped_dot<T, GS, BITS, OUT, FAST, TILE, P>(p, x, rr, TILE, K, TOP, lane, result);\n"
    )
    if fused:
        return _GROUPED_DOWN_FUSED.replace("PROJECT", project)
    store = ("T a = T(result[r][o]); T b = T(result[r][OUT + o]); T sig = Sigmoid{}(a); T g = a * sig; y[size_t(rr[r]) * N + n0 + o] = g * b;"
             if gate else "y[size_t(rr[r]) * N + n0 + o] = T(result[r][o]);")
    return (
        "const uint tile = threadgroup_position_in_grid.y;\n"
        "const uint count = counts[tile];\n"
        "if (!count) return;\n"
        "const uint lane = thread_index_in_simdgroup;\n"
        "const uint n0 = threadgroup_position_in_grid.x * OUT;\n"
        + project
        + "UNROLL for (int r = 0; r < TILE; ++r) if (r < count) UNROLL for (int o = 0; o < OUT; ++o) if (lane == o) {\n"
        + store + "}\n"
    )


@functools.cache
def _grouped_header(half_codes):
    flags = "#define UNSLOTH_AFFINE 1\n"
    if half_codes:
        flags += "#define UNSLOTH_GROUPED_HALF_CODES 1\n"
    return _mlx_headers(True) + flags + _QDOT + _SLOTS + _ROUTED + _GROUPED_DOT


@functools.cache
def _grouped_down_kernel(half_codes):
    try:
        return mx.fast.metal_kernel(
            name = "unsloth_moe_grouped_down_fused",
            input_names = ["wg", "sg", "bg", "x", "experts", "routes", "counts", "scores", "shared", "s"],
            output_names = ["y"], header = _grouped_header(half_codes), source = _grouped_projection_source(False, fused = True),
            ensure_row_contiguous = False,
        )
    except (AttributeError, OSError, RuntimeError, TypeError):
        return None


@functools.cache
def _grouped_gate_up_wide(half_codes):
    try:
        return mx.fast.metal_kernel(
            name = "unsloth_moe_grouped_gate_up_wide",
            input_names = ["wg", "sg", "bg", "wu", "su", "bu", "x", "experts", "routes", "counts"],
            output_names = ["y"], header = _grouped_header(half_codes),
            source = _grouped_projection_source(True).replace("grouped_dot<", "grouped_dot_wide<"),
            ensure_row_contiguous = False,
        )
    except (AttributeError, OSError, RuntimeError, TypeError):
        return None


@functools.cache
def _grouped_inputs():
    return mx.fast.metal_kernel(
        name = "unsloth_grouped_inputs", input_names = ["x"], output_names = ["prepared"],
        header = _mlx_headers(True) + "#define UNSLOTH_AFFINE 1\n" + _QDOT,
        source = """
        const uint chunk = thread_position_in_grid.x, row = thread_position_in_grid.y;
        float xt[V];
        float sum = load_terms_x<T, float, V, BITS>(x + size_t(row) * K + chunk * V, xt);
        bool large = false;
        UNROLL for (int j = 0; j < V; ++j) large |= abs(xt[j]) >= 0x1p94f;
        device float* dst = prepared + size_t(row) * (K + 2 * (K / V));
        UNROLL for (int j = 0; j < V; ++j) dst[chunk * V + j] = large ? xt[j] : xt[j] * 16777216.0f;
        dst[K + chunk] = sum;
        dst[K + K / V + chunk] = large;
        """)


@functools.cache
def _grouped_kernels(half_codes = False):
    try:
        if not mx.metal.is_available():
            return None
        header = _grouped_header(half_codes)
        projections = tuple(
            mx.fast.metal_kernel(
                name = f"unsloth_moe_grouped_{'gate_up' if gate else 'down'}",
                input_names = [*(["wg", "sg", "bg", "wu", "su", "bu"] if gate else ["wg", "sg", "bg"]),
                               "x", "experts", "routes", "counts"],
                output_names = ["y"], header = header, source = _grouped_projection_source(gate),
                ensure_row_contiguous = False,
            )
            for gate in (True, False)
        )
        mapping = mx.fast.metal_kernel(name = "unsloth_moe_grouped_map", input_names = ["inds"],
                                       output_names = ["experts", "routes", "counts"], source = _GROUPED_MAP)
        combine = mx.fast.metal_kernel(name = "unsloth_moe_grouped_combine", input_names = ["y", "scores", "shared", "s"],
                                       output_names = ["out"], header = _SLOTS, source = _GROUPED_COMBINE)
        return mapping, *projections, combine
    except (AttributeError, OSError, RuntimeError, TypeError):
        return None


def _grouped_routed(x, inds, scores, shared, s, tensors, group_size, bits, down_quant = None, half_codes = False,
                    combine_down = False, wide_gate_up = False):
    """`_routed_down(_routed_gate_up(...))` of affine experts with each expert's routes grouped into tiles, or None.

    Each route keeps the routed kernels' dot product and the combine preserves slot order.
    """
    kernels = _grouped_kernels(half_codes)
    quants = ((group_size, bits), down_quant or (group_size, bits))
    experts, top_k, hidden_width = tensors[0][0].shape[0], inds.shape[-1], tensors[0][0].shape[-2]
    width, routes = x.shape[-1], inds.size
    keys = [tuple(map(_key, t)) for t in tensors]
    if (kernels is None or experts % 32 or experts > 1024
            or not callable(_gate_up_plan(_key(x), _key(inds), keys[0], keys[1], group_size, bits, "affine"))
            or not callable(_down_plan(((*inds.shape, hidden_width), x.dtype), _key(inds), _key(scores), _key(shared),
                                       _key(s), keys[2], *quants[1], "affine"))):
        return None
    mapping, gate_up, down, combine = kernels
    tile = _GROUPED_TILE
    owners, routed, counts = mapping(
        inputs = [inds.reshape(-1)], template = [("R", routes), ("E", experts), ("TILE", tile)],
        grid = (experts, 1, 1), threadgroup = (experts, 1, 1),
        output_shapes = [(routes,), (routes * tile,), (routes,)], output_dtypes = [mx.uint32] * 3)

    def operand(a, bits, fast):
        k = a.shape[-1]
        operand = mx.contiguous(a)
        if half_codes and 8 % bits:
            v = _values_per_thread("affine", bits, fast)
            rows, chunks = a.size // k, k // v
            operand, = _grouped_inputs()(
                inputs = [operand], template = [("T", a.dtype), ("BITS", bits), ("K", k), ("V", v)],
                grid = (chunks, rows, 1), threadgroup = (min(32, chunks), 1, 1),
                output_shapes = [(rows, k + 2 * chunks)], output_dtypes = [mx.float32])
        return operand

    def project(a, weights, gate):
        k, n = a.shape[-1], weights[0][0].shape[1]
        group_size, bits = quants[not gate]
        fast = _one_row_kernel("affine", group_size, bits, a.dtype, k, n, *weights[0])
        wide = gate and wide_gate_up and _grouped_gate_up_wide(half_codes)
        per_simd = _WIDE_GATE_UP_ROWS if wide else _GATE_UP_ROWS if gate else _DOWN_ROWS
        return (wide or (gate_up if gate else down))(
            inputs = [*(t for p in weights for t in p), operand(a, bits, fast), owners, routed, counts],
            template = [("T", a.dtype), ("GS", group_size), ("BITS", bits), ("OUT", per_simd), ("FAST", fast), ("TILE", tile),
                        ("P", 2 if gate else 1), ("TOP", top_k if gate else 1), ("K", k), ("N", n)],
            grid = (32 * n // per_simd, routes, 1), threadgroup = (32, 1, 1),
            output_shapes = [(routes, n)], output_dtypes = [a.dtype])[0]

    activations = project(x.reshape(-1, width), tensors[:2], True)
    rows = routes // top_k
    fused = (_grouped_down_kernel(half_codes) if combine_down and 4 < rows <= _GROUPED_DOWN_SIMDS
             and s.shape == x.shape else None)
    if fused is not None:
        threads = 32 * _GROUPED_DOWN_SIMDS
        gs, db = quants[1]
        fast = _one_row_kernel("affine", gs, db, x.dtype, hidden_width, width, *tensors[2])
        return fused(
            inputs = [*tensors[2], operand(activations, db, fast), owners, routed, counts, *map(mx.contiguous, (scores, shared, s))],
            template = [("T", x.dtype), ("GS", gs), ("BITS", db), ("OUT", _DOWN_ROWS),
                        ("FAST", fast), ("TILE", tile), ("P", 1), ("TOP", 1), ("K", hidden_width), ("N", width),
                        ("SIMDS", _GROUPED_DOWN_SIMDS), ("ROWS", rows), ("ROUTES", routes), ("TOP_K", top_k)],
            grid = (threads * width // _DOWN_ROWS, 1, 1), threadgroup = (threads, 1, 1),
            output_shapes = [s.shape], output_dtypes = [s.dtype])[0]
    y = project(activations, tensors[2:], False)
    return combine(inputs = [y, scores, shared, s], template = [("T", x.dtype), ("M", rows), ("N", width), ("TOP", top_k)],
                   grid = (rows * width, 1, 1), threadgroup = (256, 1, 1),
                   output_shapes = [s.shape], output_dtypes = [x.dtype])[0]


_GROUPED_ROW_BITS_WITH_NAX = 20
_GROUPED_THREE_BIT_ROWS_WITH_NAX = 3
# Fast Verify blocks from this many rows read gate/up through grouped_dot_wide; narrower blocks lose by it.
_GROUPED_WIDE_GATE_UP_MIN_ROWS = 7
_WIDE_GATE_UP_ROWS = 4
# Measured to here: wider Fast Verify blocks keep the half codes and the wide gate/up past the fused down's eight rows.
_GROUPED_VERIFY_MAX_ROWS = 16


def _grouped_verify_options(rows, bits, down_bits, fast_verify):
    if not (fast_verify and 4 < rows <= _GROUPED_VERIFY_MAX_ROWS and _verify_nax_available()):
        return False, False, False
    half_codes = 8 % bits != 0 or 8 % down_bits != 0
    combine = down_bits in (4, 5, 6)
    return half_codes, rows <= _GROUPED_DOWN_SIMDS and combine, rows >= _GROUPED_WIDE_GATE_UP_MIN_ROWS and 8 % bits == 0


def _grouped_choice_key(base, operands, tensors, gate_quant, down_quant, options):
    return (base, *operands, tensors, *gate_quant, *down_quant, *options)


def _prefer_grouped_experts(rows, bits, fast_verify = False, down_bits = None, *, group_size = None):
    if down_bits is not None:   # down quantized unlike gate and up
        return fast_verify and rows * max(bits, down_bits) >= _GROUPED_ROW_BITS_WITH_NAX and nax._nax_gpu()
    if rows > _VERIFY_FUSED_ROWS:
        return nax._nax_gpu()
    if fast_verify and (group_size, bits) == (64, 2) and rows > max(4, _LANE_LOW_ROWS):
        return _verify_nax_available()
    return (rows * bits >= _GROUPED_ROW_BITS_WITH_NAX
            or fast_verify and bits == 3 and rows >= _GROUPED_THREE_BIT_ROWS_WITH_NAX) and nax._nax_gpu()


def _grouped_selection(rows, quants, select):
    gate, up, down = quants
    gs, bits, mode = gate
    fast_verify = getattr(_VERIFY_STATE, "lane", False)
    if (select and mode == "affine" and up == gate and down[2] == "affine"
            and _prefer_grouped_experts(rows, bits, fast_verify, None if down == gate else down[1], group_size = gs)):
        return _grouped_verify_options(rows, bits, down[1], fast_verify)


def _projection_quants(projections):
    return tuple((p.group_size, p.bits, p.mode) for p in projections)


def _grouped_routed_matches(routed, grouped):
    _staged_ready()
    try:
        native, candidate = routed(), grouped()
        return native is not None and candidate is not None and _settled(
            native.dtype == candidate.dtype and bool(mx.array_equal(native, candidate, equal_nan = True)))
    except (AttributeError, OSError, RuntimeError, TypeError) as error:
        _unless_failed_buffer(error)
        return False


_MOE_UNSORTED_ROUTES = 64


def _moe_unsorted_routes(routes, num_experts):
    if routes < _MOE_UNSORTED_ROUTES:
        return True
    if routes > _MOE_UNSORTED_ROUTES:
        return False
    return routes < 4 * num_experts


def _moe_unsorted_max_rows(num_experts, top_k):
    limit = _MOE_UNSORTED_ROUTES if _moe_unsorted_routes(_MOE_UNSORTED_ROUTES, num_experts) else _MOE_UNSORTED_ROUTES - 1
    return limit // top_k
# The switch layer bodies the routed-expert kernels reimplement besides the gate/up contract's.
_MOE_ROUTED_FUNCTIONS = {"SwiGLU.__call__": "b6e81906a2a7d4c9", "swiglu": "bc9e3d24f39fe8b1"}
_VERIFY_NORM_CONTRACT = {
    "mlx.nn.layers.normalization": {"RMSNorm.__call__": "db2a29e3c13e7ef9"},
    "mlx.core": {"fast": None},
    "mlx.core.fast": {"rms_norm": None},
}
_VERIFY_FFN_CONTRACT = {
    "mlx_vlm.models.activations": {"swiglu": _MOE_ROUTED_FUNCTIONS["swiglu"]},
    "mlx_vlm.models.qwen3_5.speculative_verifier": {"swiglu": _MOE_ROUTED_FUNCTIONS["swiglu"]},
}
_MOE_ROUTED_VERDICTS = {}


def _projection_tensors(linear):
    return tuple(linear[name] for name in ("weight", "scales", "biases") if name in linear)


def _expert_rows_packed(tensor):
    # The kernels take only the expert stride from the array; gate/up pack row-slice views keep the rest packed.
    try:
        strides = memoryview(tensor).strides
    except (TypeError, ValueError, BufferError):
        return False
    return tensor.ndim == 3 and strides[1:] == (tensor.shape[2] * tensor.itemsize, tensor.itemsize)


def _switch_base(cls, specs):
    """The native switch class `cls` dispatches to unchanged: itself, or the one the gate/up pack wraps."""
    if cls in specs:
        return cls
    if cls in _MOE_GATE_UP_CLASSES.values() and cls.__bases__[0] in specs:
        return cls.__bases__[0]
    return None


_PLAIN_MOE_ROUTING = r"""
template <typename T, int E, int TOP>
METAL_FUNC uint plain_routes(const device T* logits, uint lane, int stop, bool write,
                            device uint* inds, device T* scores) {
    constexpr int R = E / 32;
    float values[R];
    float maximum = -INFINITY;
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) {
        values[r] = float(logits[128 * (r / 4) + 4 * lane + r % 4]);
        maximum = max(maximum, values[r]);
    }
    maximum = simd_max(maximum);
    float total = 0;
    #pragma clang loop unroll(full)
    for (int g = 0; g < R / 4; ++g) {
        float partial = 0;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            values[4 * g + i] = fast::exp(values[4 * g + i] - maximum);
            partial += values[4 * g + i];
        }
        float group = simd_sum(partial);
        if (lane == uint(g)) total = group;
    }
    total = simd_sum(total);
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) values[r] = float(T(values[r] * (1 / total)));
    uint used = 0, selected = 0, ranked = 0;
    T probability = T(0);
    for (int k = TOP - 1; k >= stop; --k) {
        float best = -INFINITY;
        int at = -1;
        #pragma clang loop unroll(full)
        for (int r = 0; r < R; ++r) {
            if (!(used & (1u << r)) && values[r] >= best) { best = values[r]; at = r; }
        }
        float winner = simd_max(best);
        uint index = (at >= 0 && best == winner) ? uint(128 * (at / 4) + 4 * lane + at % 4) : 0;
        index = simd_max(index);
        if ((index / 4) % 32 == lane) used |= 1u << (4 * (index / 128) + index % 4);
        if (k == stop) selected = index;
        if (lane == uint(k)) { ranked = index; probability = T(winner); }
    }
    if (write) {
        T denominator = simd_shuffle(probability, 0);
        for (int k = 1; k < TOP; ++k) denominator = T(float(denominator) + float(simd_shuffle(probability, k)));
        if (lane < TOP) { inds[lane] = ranked; scores[lane] = T(float(probability) / float(denominator)); }
    }
    return selected;
}
"""

_PLAIN_MOE_DOT = r"""
template <typename T, int BITS, int GS, int K, int N, bool FAST, int ROWS, typename Scales, typename Biases>
METAL_FUNC void plain_qmv(const device T* x, const device uint* w, Scales scales,
                         Biases biases, int row, uint lane, thread float* result) {
    constexpr int PF = get_pack_factor<BITS, 32>();
    constexpr int BP = get_bytes_per_pack<BITS, 32>();
    constexpr int VPT = PF * ((FAST && BITS != 2) ? 2 : 1);
    constexpr int BLOCK = 32 * VPT;
    constexpr int STEP = GS / VPT;
    const device uint8_t* packed = (const device uint8_t*)w;
    #pragma clang loop unroll(disable)
    for (int block = 0; block < K; block += BLOCK) {
        int remaining = min(VPT, max(0, K - block - int(lane) * VPT));
        if (!remaining) continue;
        // Generic qmv uses safe arithmetic for its final block, including lanes with a full pack.
        bool tail = !FAST && block + BLOCK >= K;
        thread float xt[VPT];
        float sum = tail ? load_vector_safe<T, float, VPT, BITS>(x + block + lane * VPT, xt, remaining)
                         : load_vector<T, float, VPT, BITS>(x + block + lane * VPT, xt);
        for (int r = 0; r < ROWS; ++r) {
            if (row + r >= N) continue;
            const device uint8_t* wp = packed + (row + r) * (K * BP / PF) + (block / PF + lane * (VPT / PF)) * BP;
            int q = (row + r) * (K / GS) + block / GS + lane / STEP;
            result[r] += tail ? qdot_safe<float, VPT, BITS>(wp, xt, float(scales[q]), float(biases[q]), sum, remaining)
                              : qdot<float, VPT, BITS>(wp, xt, float(scales[q]), float(biases[q]), sum);
        }
    }
    for (int r = 0; r < ROWS; ++r) result[r] = simd_sum(result[r]);
}
"""


@functools.cache
def _plain_moe_router_kernel():
    # MLX's one-row gemv arithmetic (mlx/backend/metal/kernels/gemv.metal, Copyright © 2023-2024 Apple Inc., MIT) for bf16 router rows.
    if _plain_moe_kernels() is None:
        return None
    try:
        return mx.fast.metal_kernel(
            name = "unsloth_plain_moe_router", input_names = ["x", "w"], output_names = ["y"],
            compile_options = {"math_mode": "safe"}, source = r"""
            constexpr int TN = 4, blockN = 32 * TN, n_iter = K / blockN;
            const int out_row = (threadgroup_position_in_grid.x * NSG + simdgroup_index_in_threadgroup) * RR;
            const device T* mat = w + size_t(out_row) * K;
            thread float result[RR] = {0};
            thread T inter[TN];
            thread float v_coeff[TN];
            int bn = int(thread_index_in_simdgroup) * TN;
            for (int i = 0; i < n_iter; ++i) {
                for (int tn = 0; tn < TN; tn++) v_coeff[tn] = static_cast<float>(x[bn + tn]);
                int mat_offset = 0;
                for (int tm = 0; tm < RR; tm++) {
                    for (int tn = 0; tn < TN; tn++) inter[tn] = mat[mat_offset + bn + tn];
                    for (int tn = 0; tn < TN; tn++) result[tm] += inter[tn] * v_coeff[tn];
                    mat_offset += K;
                }
                bn += blockN;
            }
            for (int tm = 0; tm < RR; tm++) {
                for (ushort sn = 16; sn >= 1; sn >>= 1) result[tm] += simd_shuffle_down(result[tm], sn);
            }
            if (thread_index_in_simdgroup == 0) {
                for (int tm = 0; tm < RR; tm++) y[out_row + tm] = static_cast<T>(result[tm]);
            }
            """)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None


@functools.cache
def _plain_moe_kernels(rows = False):
    if (mx.__version__ != "0.32.5" or not mx.metal.is_available()
            or nax._gpu_generation() is None):
        return None
    try:
        seen = set()
        _inline("mlx/backend/metal/kernels/utils.h", seen)
        header = _inline("mlx/backend/metal/kernels/quantized.h", seen, "get_pack_factor", "dequantize")
        header += _inline("mlx/backend/metal/kernels/unary_ops.h", seen, "Sigmoid", "Sign")
        header += "#define UNSLOTH_AFFINE 1\n" + _QDOT + _ROUTED + _PLAIN_MOE_ROUTING + _PLAIN_MOE_DOT + _SLOTS
        gate_offset = r"""
            uint batch = threadgroup_position_in_grid.z;
            x += batch * H; routes += batch * TOP;
            h += batch * (TOP + 1) * I; shared_scale += batch;
            """ if rows else ""
        down_offset = r"""
            uint batch = threadgroup_position_in_grid.z;
            h += batch * (TOP + 1) * I; indices += batch * TOP; scores += batch * TOP;
            shared_scale += batch; y += batch * H;
            """ if rows else ""
        gate_up = mx.fast.metal_kernel(
            name = "unsloth_verify_moe_route_gate_up" if rows else "unsloth_plain_moe_route_gate_up", ensure_row_contiguous = False,
            input_names = ["x", "routes" if rows else "logits", "wg", "sg", "bg", "wu", "su", "bu", "cg", "csg", "cbg", "cu", "csu", "cbu", "gw", "gs", "gb"],
            output_names = ["h", "shared_scale"] if rows else ["h", "indices", "scores", "shared_scale"], header = header,
            compile_options = {"math_mode": "safe"}, source = "#pragma clang fp contract(off) reassociate(off)\n" + gate_offset + r"""
            uint lane = thread_index_in_simdgroup;
            uint simd = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * (GSG * GR) + simd * GR;
            uint slot = threadgroup_position_in_grid.y;
            bool common = slot == TOP;
            uint expert = 0;
            if (!common) {
                ROUTE
            }
            thread float values[2 * GR] = {};
            if (common) {
                typedef Dots<T, CGS, CBITS, GR, CFAST> dots;
                thread typename dots::Proj projections[2] = {
                    dots::proj((const device uint8_t*)cg, (const device uint8_t*)csg, (const device uint8_t*)cbg, H, row, lane),
                    dots::proj((const device uint8_t*)cu, (const device uint8_t*)csu, (const device uint8_t*)cbu, H, row, lane)};
                dots::template run<2>(projections, x, H, lane, values);
            } else {
                typedef Dots<T, GS, BITS, GR, FAST> dots;
                thread typename dots::Proj projections[2] = {
                    dots::proj((const device uint8_t*)(wg + expert * wg_strides[0]), (const device uint8_t*)(sg + expert * sg_strides[0]), (const device uint8_t*)(bg + expert * bg_strides[0]), H, row, lane),
                    dots::proj((const device uint8_t*)(wu + expert * wu_strides[0]), (const device uint8_t*)(su + expert * su_strides[0]), (const device uint8_t*)(bu + expert * bu_strides[0]), H, row, lane)};
                dots::template run<2>(projections, x, H, lane, values);
            }
            if (lane == 0) {
                for (int r = 0; r < GR; ++r) {
                    T g = T(values[r]), u = T(values[GR + r]);
                    T activated = g * Sigmoid{}(g);
                    h[slot * I + row + r] = activated * u;
                }
            }
            if (common && row == 0) {
                thread float value[1] = {};
                plain_qmv<T, GBITS, GGS, H, 1, GFAST, 1>(x, gw, gs, gb, 0, lane, value);
                if (lane == 0) shared_scale[0] = Sigmoid{}(T(value[0]));
            }
            """.replace("ROUTE", "expert = routes[slot];" if rows else
                        "expert = plain_routes<T, E, TOP>(logits, lane, slot, row == 0 && slot == 0, indices, scores);"))
        # Verify rows route once each instead of once per simdgroup.
        route = mx.fast.metal_kernel(
            name = "unsloth_verify_moe_route", input_names = ["logits"], output_names = ["indices", "scores"], header = header,
            compile_options = {"math_mode": "safe"}, source = "#pragma clang fp contract(off) reassociate(off)\n" + r"""
            uint batch = threadgroup_position_in_grid.y;
            logits += batch * E; indices += batch * TOP; scores += batch * TOP;
            plain_routes<T, E, TOP>(logits, thread_index_in_simdgroup, 0, true, indices, scores);
            """) if rows else None
        down = mx.fast.metal_kernel(
            name = "unsloth_verify_moe_down_combine" if rows else "unsloth_plain_moe_down_combine", ensure_row_contiguous = False,
            input_names = ["h", "indices", "scores", "shared_scale", "w", "s", "b", "cw", "cs", "cb"],
            output_names = ["y"], header = header, compile_options = {"math_mode": "safe"}, source = "#pragma clang fp contract(off) reassociate(off)\n" + down_offset + r"""
            uint lane = thread_index_in_simdgroup;
            uint simd = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * DR;
            threadgroup T products[(TOP + 1) * DR];
            uint slot = simd;
            bool common = slot == TOP;
            uint expert = common ? 0 : indices[slot];
            thread float value[DR] = {};
            if (common) {
                typedef Dots<T, CDGS, CDBITS, DR, CDFAST> dots;
                thread typename dots::Proj projection = dots::proj(
                    (const device uint8_t*)cw, (const device uint8_t*)cs, (const device uint8_t*)cb, I, row, lane);
                dots::template run<1>(&projection, h + slot * I, I, lane, value);
            } else {
                typedef Dots<T, DGS, DBITS, DR, DFAST> dots;
                thread typename dots::Proj projection = dots::proj(
                    (const device uint8_t*)(w + expert * w_strides[0]),
                    (const device uint8_t*)(s + expert * s_strides[0]),
                    (const device uint8_t*)(b + expert * b_strides[0]), I, row, lane);
                dots::template run<1>(&projection, h + slot * I, I, lane, value);
            }
            if (lane == 0) {
                for (int r = 0; r < DR; ++r) products[slot * DR + r] = common ? T(value[r]) : T(value[r]) * scores[slot];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0 && lane < DR) {
                y[row + lane] = shared_add(slot_sum<T>(products + lane, DR, TOP), shared_scale[0], products[TOP * DR + lane]);
            }
            """)
        return gate_up, down, route
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None


# Fast Verify's routed down on SIMD-group matrices (GPUs without tensor units): each expert of the block runs once over
# every route that picks it, with its rows padded to 8, so its weights are read and dequantized once per block.
_UNION_DOWN_HEADER = r"""
#include <metal_simdgroup_matrix>
// 16 consecutive affine codes of an output row from `p`: lo(t) is code t, hi(t) code 8 + t.
template <int BITS>
struct Codes16 {
  ulong lo_bits, hi_bits;
  void load(const device uint8_t* p) {
    const device ushort* s = (const device ushort*)p;   // 2 * BITS bytes, two-byte aligned
    ulong q[2] = {0, 0};
    UNROLL for (int i = 0; i < BITS; ++i) q[i / 4] |= ulong(s[i]) << (16 * (i % 4));
    if (BITS == 8) {
      lo_bits = q[0]; hi_bits = q[1];
    } else {
      lo_bits = q[0] & ((1ul << (8 * BITS)) - 1);
      hi_bits = (q[0] >> (8 * BITS)) | (BITS > 4 ? q[1] << (64 - 8 * BITS) : 0ul);
    }
  }
  uint lo(uint t) const { return uint(lo_bits >> (BITS * t)) & ((1u << BITS) - 1); }
  uint hi(uint t) const { return uint(hi_bits >> (BITS * t)) & ((1u << BITS) - 1); }
};

// C^T = W X^T over K for outputs [n0, n0 + 8) and the tile's rows ra (B column fn) and rb (fn + 1), zero when absent:
// lane (fm, fn) dequantizes output fm's codes from 64g + 8fn into its A elements, two per step t (codes t and 8 + t),
// and holds rows' activations at 64g + 8fm + t. Every row of every tile takes this arithmetic.
template <typename T, int BITS, int GS, int K>
METAL_FUNC simdgroup_float8x8 union_down_tile(const device uint8_t* w, const device T* s, const device T* b, const device T* x,
                                              uint ra, uint rb, bool va, bool vb, uint n, uint fm, uint fn) {
  constexpr uint ROW = K * BITS / 8;
  typedef vec<T, 4> v4;
  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (uint g = 0; g < K / 64; ++g) {
    Codes16<BITS> c;
    const uint k = 64 * g + 8 * fn;
    c.load(w + n * ROW + k * BITS / 8);
    const float scale = float(s[n * (K / GS) + k / GS]), bias = float(b[n * (K / GS) + k / GS]);
    const uint j = 64 * g + 8 * fm;
    const v4 a0 = va ? *(const device v4*)(x + ra * K + j) : v4(0), a1 = va ? *(const device v4*)(x + ra * K + j + 4) : v4(0);
    const v4 b0 = vb ? *(const device v4*)(x + rb * K + j) : v4(0), b1 = vb ? *(const device v4*)(x + rb * K + j + 4) : v4(0);
    UNROLL for (uint t = 0; t < 8; ++t) {
      simdgroup_float8x8 rows, weights;
      rows.thread_elements()[0] = float(t < 4 ? a0[t] : a1[t - 4]);
      rows.thread_elements()[1] = float(t < 4 ? b0[t] : b1[t - 4]);
      weights.thread_elements()[0] = fma(float(c.lo(t)), scale, bias);
      weights.thread_elements()[1] = fma(float(c.hi(t)), scale, bias);
      simdgroup_multiply_accumulate(acc, weights, rows, acc);
    }
  }
  return acc;
}
"""

_UNION_DOWN_SOURCE = r"""
const uint lane = thread_index_in_simdgroup;
const uint fm = (lane >> 2 & 4) | (lane >> 1 & 3);
const uint fn = ((lane >> 2 & 2) | (lane & 1)) * 2;
const uint n0 = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * 8;
const uint tile = threadgroup_position_in_grid.y;
if (tile == 0) {   // the shared expert: every row
  const simdgroup_float8x8 acc = union_down_tile<T, CDBITS, CDGS, I>(
      (const device uint8_t*)cw, cs, cb, h, fn * (TOP + 1) + TOP, (fn + 1) * (TOP + 1) + TOP, fn < ROWS, fn + 1 < ROWS, n0 + fm, fm, fn);
  UNROLL for (uint j = 0; j < 2; ++j) if (fn + j < ROWS) p[(ROWS * TOP + fn + j) * H + n0 + fm] = T(acc.thread_elements()[j]);
  return;
}
const uint t = tile - 1, count = counts[t];
if (count == 0) return;
const uint e = experts[t];
const uint qa = fn < count ? routes[t * ROWS + fn] : 0, qb = fn + 1 < count ? routes[t * ROWS + fn + 1] : 0;
const simdgroup_float8x8 acc = union_down_tile<T, DBITS, DGS, I>(
    (const device uint8_t*)(w + e * w_strides[0]), s + e * s_strides[0], b + e * b_strides[0], h,
    (qa / TOP) * (TOP + 1) + qa % TOP, (qb / TOP) * (TOP + 1) + qb % TOP, fn < count, fn + 1 < count, n0 + fm, fm, fn);
UNROLL for (uint j = 0; j < 2; ++j) {
  if (fn + j < count) {
    const uint q = j ? qb : qa;
    p[q * H + n0 + fm] = T(acc.thread_elements()[j]) * scores[q];
  }
}
"""

# The plan's down epilogue over the routes' scored products: slot order, then the gated shared expert.
_UNION_COMBINE_SOURCE = r"""
const uint i = thread_position_in_grid.x;
if (i >= ROWS * H) return;
const uint r = i / H, n = i % H;
y[i] = shared_add(slot_sum<T>(p + r * TOP * H + n, H, TOP), shared_scale[r], p[(ROWS * TOP + r) * H + n]);
"""

# Simdgroups per union down threadgroup, each taking 8 outputs.
_UNION_DOWN_SIMDGROUPS = 4
# Fast Verify blocks from this many rows take the union down; on M3 Max narrower ones gain nothing by it.
_UNION_DOWN_MIN_ROWS = 6
_UNION_MOE_VERDICTS = {}


@functools.cache
def _union_down_kernels():
    """The grouped map (each expert's routes as one tile), the union down and its combine, or None."""
    if not _simd_matrix_gpu() or _plain_moe_kernels(True) is None:
        return None
    try:
        tiles = mx.fast.metal_kernel(name = "unsloth_moe_grouped_map", input_names = ["inds"],
                                     output_names = ["experts", "routes", "counts"], source = _GROUPED_MAP)
        header = '#define UNROLL _Pragma("clang loop unroll(full)")\n' + _SLOTS + _UNION_DOWN_HEADER
        options = {"math_mode": "safe"}
        pragma = "#pragma clang fp contract(off) reassociate(off)\n"
        down = mx.fast.metal_kernel(
            name = "unsloth_verify_moe_union_down", ensure_row_contiguous = False,
            input_names = ["h", "experts", "routes", "counts", "scores", "w", "s", "b", "cw", "cs", "cb"],
            output_names = ["p"], header = header, compile_options = options, source = pragma + _UNION_DOWN_SOURCE)
        combine = mx.fast.metal_kernel(
            name = "unsloth_verify_moe_union_combine", input_names = ["p", "shared_scale"], output_names = ["y"],
            header = header, compile_options = options, source = pragma + _UNION_COMBINE_SOURCE)
        return tiles, down, combine
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None


# (gate/up rows per simdgroup, gate/up simdgroups, down rows per simdgroup); tiling never changes a row's arithmetic.
_PLAIN_MOE_DECODE_TILES = (2, 2, 1)
_PLAIN_MOE_VERIFY_TILES = (4, 4, 8)
# A one-row bf16 router's (simdgroups per threadgroup, experts per simdgroup); None keeps MLX's gemv.
_PLAIN_MOE_ROUTER_TILES = (8, 1)
_PLAIN_MOE_CONTRACT = {
    "mlx_vlm.models.qwen4_exp.language": {
        "Qwen4ExpSparseMoeBlock._shared_expert_scale": "ebaed577eec4a7ae",
        "_row_invariant_quantized_projection": "75dc4975ef847716",
    },
    "mlx.nn.layers.linear": {
        "Linear.__call__": "370500b0748add3e",
    },
    "mlx_vlm.models.exact_speculative_verify": {
        "exact_speculative_verify_weight": "2652d6d874255898",
    },
}


def _followed_code(value):
    function = value.fget if isinstance(value, property) else getattr(value, "__func__", value)
    return getattr(function, "__code__", None)


def _replayed_walk(records, trace):
    bindings = []
    for i, position, name, code in trace[1]:
        space_key, space = records[i][1][position]
        if isinstance(space_key, tuple) and name not in space:
            return None
        value = space.get(name)
        if _followed_code(value) is not code:
            return None
        bindings.append((space, name, value))
    if all((name in records[j][0] if item else hasattr(records[j][0], name)) is outcome for j, name, item, outcome in trace[2]):
        return tuple(bindings)
    return None


def _moe_dispatch_bindings(objects, roots = ("__call__", "__getattribute__", "__getattr__", "__getitem__", "__contains__"), *, follow = True,
                           walks = None):
    """Bind instance and full-MRO entries reached by native dispatch bodies.
    Attribute discovery is conservative and follows Python helpers and property getters.
    Child mappings contribute stored fields; methods resolve through instance/class dictionaries.
    `walks` (one scope's table) replays the walk of objects with the same class hierarchies, rechecking every followed
    body and every attribute and item probe against them; any difference walks again. Probes must be pure lookups.
    """
    records, found, seen = [], {}, {}
    for obj in objects:
        if obj is None or id(obj) in seen:
            continue
        seen[id(obj)] = len(records)
        hierarchy = obj.__mro__ if isinstance(obj, type) else type(obj).__mro__
        spaces = [(id(cls), _class_namespace(cls)) for cls in hierarchy]
        if not isinstance(obj, type):
            spaces.append((id(obj), vars(obj)))
            if isinstance(obj, dict):
                spaces.append(((id(obj), "items"), obj))
        records.append((obj, spaces, hierarchy))
    key = None
    if walks is not None:
        # The trace holds the hierarchies, so the class ids in its key stay unique while it lives.
        key = (roots, follow, tuple((isinstance(obj, type), tuple(map(id, hierarchy))) for obj, _, hierarchy in records))
        trace = walks.get(key)
        if trace is not None:
            try:
                bindings = _replayed_walk(records, trace)
            except Exception:   # a mismatched replay may touch what a full walk would not; that walk decides
                bindings = None
            if bindings is not None:
                return bindings
    steps, probes = {}, {}

    def probe(j, name, item = False):
        outcome = name in records[j][0] if item else hasattr(records[j][0], name)
        if key is not None:
            probes.setdefault((j, name, item), outcome)
        return outcome

    pending = [(i, name) for i in range(len(records)) for name in roots]
    seen = set()
    while pending:
        i, name = pending.pop()
        if (i, name) in seen:
            continue
        seen.add((i, name))
        for position, (space_key, space) in enumerate(records[i][1]):
            if isinstance(space_key, tuple) and not probe(i, name, True):
                continue
            value = space.get(name)
            code = _followed_code(value)
            found[space_key, name] = (space, name, value)
            if key is not None:
                steps.setdefault((space_key, name), (i, position, name, code))
            if follow and code is not None:
                pending.extend((j, attr) for attr in code.co_names for j in range(len(records))
                               if (j, attr) not in seen and probe(j, attr))
    if key is not None:
        walks[key] = (tuple(hierarchy for _, _, hierarchy in records), tuple(steps.values()),
                      tuple((j, name, item, outcome) for (j, name, item), outcome in probes.items()))
    return tuple(found.values())


class _PlainMoEShared:
    def __init__(self):
        self.entries, self.hierarchies = {}, {}
        self.bindings, self.version = (), 0

    def add(self, bindings, classes):
        size = len(self.entries), len(self.hierarchies)
        for space, name, value in bindings:
            self.entries.setdefault((id(space), name), (space, name, value))
        for cls, hierarchy in classes:
            self.hierarchies.setdefault(cls, hierarchy)
        if size != (len(self.entries), len(self.hierarchies)):
            self.bindings = tuple(self.entries.values())
            self.version += 1

    def check(self):
        return (_bindings_intact(self.bindings)
                and all(cls.__mro__ == hierarchy for cls, hierarchy in self.hierarchies.items()))

    def matches(self):
        step = getattr(_VERIFY_STATE, "plain_moe", None)
        if step is None or step[0] is not self:
            return self.check()
        if step[1] != self.version:
            step[1:] = self.version, self.check()
        return step[2]


def _code_name(code):
    return getattr(code, "co_qualname", code.co_name)  # co_qualname is Python 3.11+


@functools.cache
def _moe_module_codes(module):
    path = sys.modules[module].__file__
    pending, codes = [compile(Path(path).read_text(), path, "exec", dont_inherit = True)], {}
    while pending:
        code = pending.pop()
        codes.setdefault(_code_name(code), set()).add(code)
        pending.extend(c for c in code.co_consts if inspect.iscode(c))
    return codes


_MOE_VERIFY_DISPATCH = {}
_MOE_VERIFY_METHODS = {}


class _MoEVerifyDispatch:
    """The native feed-forward dispatch that a row plan bypasses, pinned before serving."""

    def __init__(self, cls, native, contracts):
        self.cls, self.names, self.methods = cls, set(), set()
        self.functions, self.cells, self.objects = [], [], []
        classes, bindings, pending, seen = {cls}, list(contracts), [native._feed_forward], set()
        receivers = {id(native._feed_forward): cls}
        allowed = {id(getattr(v, "__func__", v)) for _, _, v in contracts}
        allowed.add(id(object.__getattribute__))
        for parent in cls.__mro__:
            allowed.update(_MOE_VERIFY_METHODS.get(parent, ()))

        def visit(value, receiver = None):
            if isinstance(value, (staticmethod, classmethod)):
                value = value.__func__
            bound = getattr(value, "__self__", None)
            if bound is not None:
                receiver = bound
            value = getattr(value, "__func__", value)
            if receiver is not None:
                receivers[id(value)] = receiver
            if isinstance(value, FunctionType):
                pending.append(value)
            elif callable(value) and isinstance(getattr(value, "__wrapped__", None), FunctionType):
                bindings.append((vars(value), "__wrapped__", value.__wrapped__))
                pending.append(value.__wrapped__)

        for name in ("__getattribute__", "__getattr__"):
            value = getattr(cls, name, None)
            if value is not None and id(getattr(value, "__func__", value)) not in allowed:
                raise ValueError("the verifier attribute dispatch is not pinned")
            visit(value, cls)
        while pending:
            fn = pending.pop()
            if id(fn) in seen:
                continue
            seen.add(id(fn))
            module = fn.__globals__.get("__name__", "")
            owner = sys.modules.get(module)
            # Repack copies the pinned affine bodies with private kernel factories. Walk those globals too.
            if owner is None or (fn.__globals__ is not vars(owner) and repack._ADAPTED_VERIFY.get(fn) is not fn.__code__):
                raise ValueError("the verifier helper has an unverified namespace")
            self.functions.append((fn, fn.__code__, fn.__defaults__, fn.__kwdefaults__))
            if fn.__kwdefaults__:
                bindings.extend((fn.__kwdefaults__, n, v) for n, v in fn.__kwdefaults__.items())
            values = [*(fn.__defaults__ or ()), *(fn.__kwdefaults__ or {}).values()]
            environment = dict(fn.__globals__)
            for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
                value = cell.cell_contents
                self.cells.append((cell, value))
                environment[name] = value
                values.append(value)
            for value in values:
                visit(value)
            trusted = module.startswith(("mlx.", "mlx_vlm.", "unsloth_zoo.mlx."))
            if not trusted and module.split(".")[0] not in sys.stdlib_module_names:
                raise ValueError("the verifier helper is outside the verified runtime")
            if not fn.__code__.co_filename.startswith("<frozen "):
                if fn.__code__ not in _moe_module_codes(module).get(_code_name(fn.__code__), ()):
                    raise ValueError("the verifier helper differs from its installed body")
            if not trusted:
                continue
            codes, names = [fn.__code__], set()
            while codes:
                code = codes.pop()
                names.update(code.co_names)
                codes.extend(c for c in code.co_consts if inspect.iscode(c))
            for name in names & fn.__globals__.keys():
                value = fn.__globals__[name]
                bindings.append((fn.__globals__, name, value))
                visit(value)
            if id(fn) in receivers:
                environment["self"] = receivers[id(fn)]

            tree = ast.parse(textwrap.dedent(inspect.getsource(fn.__code__)))
            called = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}

            def resolve(node):
                if isinstance(node, ast.Name):
                    return environment.get(node.id)
                if not isinstance(node, ast.Attribute) or node.attr not in names:
                    return None
                obj = resolve(node.value)
                if isinstance(obj, type):
                    classes.add(obj)
                    bindings.extend(_moe_dispatch_bindings((obj,), (node.attr,), follow = False))
                elif isinstance(obj, ModuleType):
                    bindings.append((vars(obj), node.attr, vars(obj).get(node.attr)))
                elif hasattr(obj, "__dict__") and callable(getattr(obj, node.attr, None)):
                    classes.add(type(obj))
                    self.objects.append((obj, type(obj)))
                    bindings.extend(_moe_dispatch_bindings((obj,), (node.attr, "__getattribute__", "__getattr__"), follow = False))
                else:
                    return None
                value = getattr(obj, node.attr, None)
                parent = obj is not object and any(obj is c for c in cls.__mro__)
                if parent and (callable(value) or node.attr in called):
                    if id(getattr(value, "__func__", value)) not in allowed:
                        raise ValueError(f"the verifier method {obj.__name__}.{node.attr} is not a pinned or generated body")
                if obj is cls and isinstance(node.value, ast.Name) and node.value.id == "self":
                    self.names.add(node.attr)
                    if callable(value):
                        self.methods.add(node.attr)
                # Recursive shared-expert calls use this same native body, not the fusion being guarded.
                visit(native._feed_forward if node.attr == "_feed_forward" else value, cls if parent else obj)
                return value

            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    resolve(node)
        bindings.extend(_moe_dispatch_bindings((cls,), ("__getattribute__", "__getattr__")))
        for i, (space, name, value) in enumerate(bindings):
            if (id(space), name) in repack._VERIFY_BINDINGS:
                native = _binding_target(space, name, value)
                if native is None:
                    raise ValueError(f"the verifier binding {name} differs from its installed route")
                bindings[i] = space, name, native
        self.shared = _PlainMoEShared()
        self.shared.add(bindings, tuple((c, c.__mro__) for c in classes))
        self.names, self.methods = frozenset(self.names), frozenset(self.methods)

    def check(self):
        return (self.shared.check()
                and all(f.__code__ is code and f.__defaults__ is defaults and f.__kwdefaults__ is kw
                        for f, code, defaults, kw in self.functions)
                and all(cell.cell_contents is value for cell, value in self.cells)
                and all(type(obj) is cls for obj, cls in self.objects))


def _moe_verifier_class(cls):
    _MOE_VERIFY_METHODS[cls] = tuple(id(getattr(v, "__func__", v)) for v in vars(cls).values()
                                   if isinstance(getattr(v, "__func__", v), FunctionType))
    native = _verifier_native(cls)
    target = getattr(sys.modules.get("mlx_vlm.models.qwen4_exp.language"), "Qwen4ExpBatchInvariantForward", None)
    if target is not None and issubclass(native, target):
        try:
            contracts = _resolved_bindings(_QWEN4_FORWARD_CONTRACT)
            _MOE_VERIFY_DISPATCH[cls] = _MoEVerifyDispatch(cls, native, contracts) if contracts is not None else None
        except (AttributeError, OSError, RuntimeError, SyntaxError, TypeError, ValueError):
            _MOE_VERIFY_DISPATCH[cls] = None
    return cls


def _moe_verifier_context(verifier):
    state = vars(verifier)
    context = state.get("_unsloth_moe_verify_context")
    if context is None:
        dispatch = _MOE_VERIFY_DISPATCH.get(type(verifier))
        if dispatch is None or not dispatch.methods.isdisjoint(state):
            return None
        local_bindings = tuple((state, name, state.get(name)) for name in dispatch.names)
        context = verifier, dispatch, local_bindings
        state["_unsloth_moe_verify_context"] = context
    return context


def _moe_verifier_matches(verifier, experts = None):
    step = getattr(_VERIFY_STATE, "moe_verifier", None)
    if experts is None or step is None or step[0] is not verifier:
        context = _moe_verifier_context(verifier)
        valid = (context is not None and type(verifier) is context[1].cls
                 and context[1].check())
    else:
        _, context, valid = step
    if experts is None:
        return context, valid
    if experts.verify_context is None:
        experts.verify_context = context
    return (valid and context is experts.verify_context and type(verifier) is context[1].cls
            and _bindings_intact(context[2]))


# Plan verdicts by (geometry, width) and device: a block's plans are rechecked in each scope, verdicts outlive them.
_PLAIN_MOE_VERDICTS = {}


class _PlainMoE:
    def __init__(self, block, experts, bindings, rows = 1):
        self.block, self.mlp = block, experts.mlp
        common = block.shared_expert
        self.projections = (self.mlp.gate_proj, self.mlp.up_proj, self.mlp.down_proj,
                            common.gate_proj, common.up_proj, common.down_proj, block.shared_expert_gate)
        self.parents = (block, self.mlp, common, self.mlp.activation, _moe_gate_up_pack(self.mlp))
        self.parents = tuple(parent for parent in self.parents if parent is not None)
        self.classes = tuple((type(p), type(p).__mro__) for p in (*self.projections, *self.parents))
        self.router = block.gate
        self.router_quantized = isinstance(self.router, nn.QuantizedLinear)
        self.weights_router = _projection_tensors(self.router)
        self.router_class = (type(self.router), type(self.router).__mro__)
        self.objects = (*self.projections, *self.parents, self.router)
        self.class_ids = tuple(id(type(obj)) for obj in self.objects)
        self.shared = experts.shared or _PlainMoEShared()
        self.weights = tuple(_projection_tensors(p) for p in self.projections)
        self.bindings = _moe_dispatch_bindings((*self.projections, *self.parents, self.router,
                                                getattr(type(block), "_unsloth_router_native", type(block))),
                                               walks = experts.walks)
        self.bindings += tuple(bindings)
        self.bindings += tuple(
            (p, name, tensor) for p in self.projections for name, tensor in zip(("weight", "scales", "biases"), _projection_tensors(p)))
        self.bindings += ((self.mlp if "activation" in self.mlp else vars(self.mlp), "activation", self.mlp.activation),)
        self.bindings += tuple((vars(block), name, vars(block).get(name)) for name in ("top_k", "num_experts", "norm_topk_prob"))
        self.bindings += tuple((p, "bias", None) for p in (*self.projections, self.router))
        quantized = (*self.projections, self.router) if self.router_quantized else self.projections
        for projection in quantized:
            self.bindings += tuple((vars(projection), name, getattr(projection, name)) for name in ("bits", "group_size", "mode"))
        router_names = ("weight", "scales", "biases") if self.router_quantized else ("weight",)
        self.bindings += tuple((self.router, name, tensor) for name, tensor in zip(router_names, self.weights_router))
        self._router_verify = None
        if not self.router_quantized:
            self.bindings += ((vars(self.router), "_training", False),)
            esv = sys.modules.get("mlx_vlm.models.exact_speculative_verify")
            if esv is not None:
                self._router_verify = getattr(esv, "exact_speculative_verify_weight", None)
                self.bindings += ((vars(esv), "_EXACT_SPECULATIVE_VERIFY_GEMV", getattr(esv, "_EXACT_SPECULATIVE_VERIFY_GEMV", None)),)
        self.bindings += tuple((parent, name, projection) for parent, names in ((self.mlp, ("gate_proj", "up_proj", "down_proj")),
                                                                              (common, ("gate_proj", "up_proj", "down_proj")))
                               for name in names for projection in (parent[name],))
        self.bindings = tuple({(id(space), name): (space, name, value) for space, name, value in self.bindings}.values())
        local = {id(space) for obj in self.objects for space in (vars(obj), obj)}
        self.shared_bindings = tuple(binding for binding in self.bindings if id(binding[0]) not in local)
        self.bindings = tuple(binding for binding in self.bindings if id(binding[0]) in local)
        absent = {}
        for binding in self.bindings:
            space, name, value = binding
            if value is None:
                absent.setdefault(id(space), (space, []))[1].append(binding)
        groups = {}
        for space, bindings in absent.values():
            names = frozenset(name for _, name, _ in bindings)
            spaces, entries = groups.setdefault(names, ([], []))
            spaces.append(dict.keys(space))
            entries.extend(bindings)
        self.absent = tuple((names.isdisjoint, tuple(spaces), tuple(entries))
                            for names, (spaces, entries) in groups.items())
        self.bindings = tuple(binding for binding in self.bindings if binding[2] is not None)
        self.share(self.shared)
        self.verdict = None
        self.dtype = self.weights[0][1].dtype
        self.hidden = self.mlp.down_proj.weight.shape[1]
        self.width = self.mlp.gate_proj.weight.shape[1]
        self.top_k = block.top_k
        self.stale = False
        slots = self.top_k + 1   # the routed experts, then the shared one
        r_gate, _, r_down, c_gate, _, c_down, shared_gate = self.projections
        is_fast = lambda p, k: k % (_values_per_thread("affine", p.bits) * 32) == 0
        common_template = [("T", self.dtype), ("H", self.hidden), ("I", self.width), ("E", block.num_experts), ("TOP", self.top_k)]
        first_template = [*common_template, ("BITS", r_gate.bits), ("GS", r_gate.group_size), ("FAST", is_fast(r_gate, self.hidden)),
                          ("CBITS", c_gate.bits), ("CGS", c_gate.group_size), ("CFAST", is_fast(c_gate, self.hidden)),
                          ("GBITS", shared_gate.bits), ("GGS", shared_gate.group_size), ("GFAST", is_fast(shared_gate, self.hidden))]
        last_template = [*common_template, ("DBITS", r_down.bits), ("DGS", r_down.group_size), ("DFAST", is_fast(r_down, self.width)),
                         ("CDBITS", c_down.bits), ("CDGS", c_down.group_size), ("CDFAST", is_fast(c_down, self.width))]
        self.tiles = (_PLAIN_MOE_DECODE_TILES, _PLAIN_MOE_VERIFY_TILES)
        router_weight, experts_count = self.weights_router[0], block.num_experts
        tiles = _PLAIN_MOE_ROUTER_TILES
        self.router_tiles = (tiles if tiles is not None and not self.router_quantized and router_weight.dtype == self.dtype
                             and router_weight.shape == (experts_count, self.hidden) and _rows_packed(router_weight)
                             and 64 < self.hidden < 16 * experts_count and not self.hidden % 128   # MLX's one-row gemv layout
                             and not experts_count % (tiles[0] * tiles[1]) and _plain_moe_router_kernel() is not None else None)
        self.first = dict(template = first_template, output_shapes = [(slots, self.width), (1, 1, self.top_k), (1, 1, self.top_k), (1, 1, 1)],
                          output_dtypes = [self.dtype, mx.uint32, self.dtype, self.dtype])
        self.last = dict(template = last_template, threadgroup = (32, slots, 1),
                         output_shapes = [(1, 1, self.hidden)], output_dtypes = [self.dtype])
        router_quant = (self.router.bits, self.router.group_size, self.router.mode) if self.router_quantized else None
        self.geometry = (tuple(self.first["template"]), tuple(self.last["template"]), self.tiles, self.router_tiles, self.class_ids,
                         *((t.dtype, t.shape) for t in self.weights_router), router_quant)
        routed = tuple(tuple(t[:self.top_k] for t in group) for group in self.weights[:3])
        mx.eval(routed)
        self.first_weights = (*routed[0], *routed[1], *self.weights[3], *self.weights[4], *self.weights[6])
        self.last_weights = (*routed[2], *self.weights[5])
        self.union_down = (all(p.group_size in (32, 64, 128) for p in (r_down, c_down)) and not self.width % 64
                           and not self.hidden % (8 * _UNION_DOWN_SIMDGROUPS) and _union_down_kernels() is not None)
        self.configure_rows(rows)

    def for_rows(self, rows):
        # Constants and bindings are shared; launch dictionaries and real-input verdicts belong to each width.
        plan = copy.copy(self)
        plan.first, plan.last = dict(self.first), dict(self.last)
        plan.verdict, plan.stale = None, False
        plan.configure_rows(rows)
        return plan

    def configure_rows(self, rows):
        self.shape = (1, rows, self.hidden)
        self.key = (self.geometry, rows)
        self.gate_up, self.down, self.route = _plain_moe_kernels(rows > 1)
        self.router_kernel = (mx.quantized_matmul if self.router_quantized else None) if rows > 1 else None
        self.router_verify = (None if self.router_quantized else self._router_verify) if rows > 1 else None
        self.router_gemv = None
        if rows == 1 and self.router_tiles is not None:
            simdgroups, per_simdgroup = self.router_tiles
            self.router_gemv = dict(template = [("T", self.dtype), ("K", self.hidden), ("NSG", simdgroups), ("RR", per_simdgroup)],
                                    grid = (32 * self.block.num_experts // (simdgroups * per_simdgroup), simdgroups, 1),
                                    threadgroup = (32, simdgroups, 1), output_shapes = [(1, 1, self.block.num_experts)],
                                    output_dtypes = [self.dtype])
        self.router_shape = (rows, 1, self.hidden)
        self.router_output_shape = (1, rows, self.block.num_experts)
        self.router_args = (dict(transpose = True, group_size = self.router.group_size,
                                 bits = self.router.bits, mode = self.router.mode)
                            if self.router_quantized else None)
        slots = self.top_k + 1
        rows_per_simdgroup, simdgroups, down_rows = self.tiles[rows > 1]
        base = self.geometry[0]
        self.first.update(template = [*base, ("GR", rows_per_simdgroup), ("GSG", simdgroups)],
                          grid = (32 * (self.width // (rows_per_simdgroup * simdgroups)), simdgroups * slots, rows),
                          threadgroup = (32, simdgroups, 1))
        if rows == 1:
            self.first.update(output_shapes = [(slots, self.width), (1, 1, self.top_k), (1, 1, self.top_k), (1, 1, 1)],
                              output_dtypes = [self.dtype, mx.uint32, self.dtype, self.dtype])
        else:
            self.first.update(output_shapes = [(rows, slots, self.width), (1, rows, 1)], output_dtypes = [self.dtype] * 2)
            self.routing = dict(template = [("T", self.dtype), ("E", self.block.num_experts), ("TOP", self.top_k)],
                                grid = (32, rows, 1), threadgroup = (32, 1, 1),
                                output_shapes = [(1, rows, self.top_k)] * 2, output_dtypes = [mx.uint32, self.dtype])
        self.last.update(template = [*self.geometry[1], ("DR", down_rows)], grid = (32 * (self.hidden // down_rows), slots, rows),
                         output_shapes = [self.shape])
        self.union, self.union_verdict = None, None
        if self.union_down and _UNION_DOWN_MIN_ROWS <= rows <= 8:   # a tile holds 8 routes, one per B column
            routes, top, simdgroups = rows * self.top_k, self.top_k, _UNION_DOWN_SIMDGROUPS
            r_down, c_down = self.projections[2], self.projections[5]
            common = [("T", self.dtype), ("H", self.hidden), ("I", self.width), ("TOP", top), ("ROWS", rows)]
            self.union = (
                dict(template = [("R", routes), ("E", self.block.num_experts), ("TILE", rows)], grid = (self.block.num_experts, 1, 1),
                     threadgroup = (self.block.num_experts, 1, 1), output_shapes = [(routes,), (routes * rows,), (routes,)],
                     output_dtypes = [mx.uint32] * 3),
                dict(template = [*common, ("SG", simdgroups), ("DBITS", r_down.bits), ("DGS", r_down.group_size),
                                 ("CDBITS", c_down.bits), ("CDGS", c_down.group_size)],
                     grid = (32 * self.hidden // (8 * simdgroups), simdgroups * (1 + routes), 1), threadgroup = (32, simdgroups, 1),
                     output_shapes = [(routes + rows, self.hidden)], output_dtypes = [self.dtype]),
                dict(template = common, grid = (rows * self.hidden, 1, 1), threadgroup = (256, 1, 1),
                     output_shapes = [self.shape], output_dtypes = [self.dtype]))

    def share(self, shared):
        self.shared = shared
        shared.add(self.shared_bindings, (*self.classes, self.router_class))

    def current(self, block):
        mlp, common = getattr(block, "switch_mlp", None), getattr(block, "shared_expert", None)
        now = (*(getattr(mlp, name, None) for name in ("gate_proj", "up_proj", "down_proj")),
               *(getattr(common, name, None) for name in ("gate_proj", "up_proj", "down_proj")),
               getattr(block, "shared_expert_gate", None), getattr(block, "gate", None))
        held = (*self.projections, self.router)
        return (block is self.block and all(a is b for a, b in zip(now, held))
                and all(tuple(map(id, _projection_tensors(p))) == tuple(map(id, w))
                        for p, w in zip(held, (*self.weights, self.weights_router))))

    def intact(self, block):
        """Whether a plan kept from an earlier scope passes what its build checked, so serves where a fresh build would."""
        stock = (nn.QuantizedLinear.__call__, nn.Linear.__call__, *_ONE_ROW_STOCK_CALLS)
        return (self.current(block) and tuple(map(id, map(type, self.objects))) == self.class_ids
                and all(cls.__mro__ == mro for cls, mro in (*self.classes, self.router_class))
                and all(_stock_call(p, self.shape[1]) in stock for p in (*self.projections[3:], self.router))
                and _bindings_intact(self.bindings) and _bindings_intact(self.shared_bindings)
                and all(all(map(disjoint, spaces)) or _bindings_intact(bindings) for disjoint, spaces, bindings in self.absent))

    def run(self, x, union = False):
        x = mx.contiguous(x)
        if self.router_kernel is not None:
            # Fresh weight batches avoid qmv_wide and stale views after parameter writes.
            logits = self.router_kernel(x.reshape(self.router_shape), *(w[None] for w in self.weights_router), **self.router_args).reshape(self.router_output_shape)
        elif self.router_verify is not None:
            logits = self.router_verify(self.weights_router[0], x)
            if logits is None:
                logits = mx.concatenate([self.router(x[:, i : i + 1]) for i in range(x.shape[1])], axis = 1)
        elif self.router_gemv is not None:
            logits = _plain_moe_router_kernel()(inputs = [x, self.weights_router[0]], **self.router_gemv)[0]
        else:
            logits = self.router(x)
        if self.route is None:
            h, inds, scores, scale = self.gate_up(inputs = [x, logits, *self.first_weights], **self.first)
        else:
            inds, scores = self.route(inputs = [logits], **self.routing)
            h, scale = self.gate_up(inputs = [x, inds, *self.first_weights], **self.first)
            if union:
                tiles, down, combine = _union_down_kernels()
                experts, routes, counts = tiles(inputs = [inds.reshape(-1)], **self.union[0])
                products = down(inputs = [h, experts, routes, counts, scores, *self.last_weights], **self.union[1])[0]
                return combine(inputs = [products, scale], **self.union[2])[0]
        return self.down(inputs = [h, inds, scores, scale, *self.last_weights], **self.last)[0]

    def _union_call(self, x, native):
        # Fast Verify only, admitted apart from the plan's bitwise verdict (which Exact relies on).
        if self.union_verdict is None:
            key = (self.key, mx.default_device().type)
            self.union_verdict = os.environ.get("UNSLOTH_MLX_UNION_MOE", "1") != "0" and _UNION_MOE_VERDICTS.get(key)
            if self.union_verdict is None:
                _staged_ready()
        try:
            if self.union_verdict is None:
                self.union_verdict = _UNION_MOE_VERDICTS[key] = _union_admitted(self, x, native)
                if not self.union_verdict:
                    logger.warning("the union MoE down failed its check against native; the plan stays in use")
            return self.run(x, union = True) if self.union_verdict else None
        except (RuntimeError, ValueError, TypeError) as error:
            _unless_failed_buffer(error)
            self.union_verdict = False
            logger.warning("the union MoE down cannot run; the plan stays in use: %s", error)
            return None

    def __call__(self, block, x, native):
        if (x.shape != self.shape or x.dtype != self.dtype or self.verdict is False
                or block is not self.block or tuple(map(id, map(type, self.objects))) != self.class_ids
                or not self.shared.matches() or not _bindings_intact(self.bindings)):
            return None
        for disjoint, spaces, bindings in self.absent:
            if not all(map(disjoint, spaces)) and not _bindings_intact(bindings):
                return None
        if self.union is not None and getattr(_VERIFY_STATE, "lane", False):
            output = self._union_call(x, native)
            if output is not None:
                return output
        key = None
        if self.verdict is None:
            key = (self.key, mx.default_device().type)   # Device itself hashes by identity
            self.verdict = _PLAIN_MOE_VERDICTS.get(key)
            if self.verdict is False:
                return None
        if self.verdict is None:
            _staged_ready()
        try:
            candidate = self.run(x)
            if self.verdict is None:
                reference = native()
                self.verdict = _settled(candidate.dtype == reference.dtype and bool(mx.array_equal(candidate.view(mx.uint16), reference.view(mx.uint16))))
                _PLAIN_MOE_VERDICTS[key] = self.verdict
                if not self.verdict:
                    logger.warning("the MoE plan differs from native; the native graph stays in use")
                    return reference
        except (RuntimeError, ValueError, TypeError) as error:
            _unless_failed_buffer(error)
            self.verdict = False
            logger.warning("the MoE plan cannot run; the native graph stays in use: %s", error)
            return native()
        return candidate


def _union_admitted(plan, x, native):
    """Whether the union down reproduces native to rounding and keeps each row's bits its own: every row's are the same
    in each place of a block of its copies, where all its experts' tiles are full."""
    from .attention import rounding_close
    same = lambda a, b: bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)))
    candidate, reference = plan.run(x, union = True), native()
    return _settled(candidate.dtype == reference.dtype and rounding_close(candidate, reference) and all(
        same(plan.run(mx.broadcast_to(x[:, r : r + 1], x.shape), union = True), mx.broadcast_to(candidate[:, r : r + 1], x.shape))
        for r in range(x.shape[1])))


def _plain_moe_routes(experts, top_k):
    """Whether the routing kernel covers these: a lane holds experts / 32 logits in runs of four under a 32-bit mask,
    and a threadgroup of 32 threads per slot holds the top_k routed slots and the shared one."""
    return (isinstance(experts, int) and isinstance(top_k, int)
            and not isinstance(experts, bool) and not isinstance(top_k, bool)
            and experts % 128 == 0 and 0 < top_k < min(32, experts) and experts <= 1024)


def _plain_moe_plan(block, experts, rows = 1):
    if (os.environ.get("UNSLOTH_MLX_PLAIN_MOE", "1") == "0" or _plain_moe_kernels() is None
            or getattr(type(block), "_unsloth_router_native", type(block)).__module__ != "mlx_vlm.models.qwen4_exp.language"
            or not _plain_moe_routes(block.num_experts, block.top_k)
            or not getattr(block, "norm_topk_prob", True)):  # < 0.7.8 always normalizes
        return None
    language = sys.modules["mlx_vlm.models.qwen4_exp.language"]
    native = getattr(type(block), "_unsloth_router_native", type(block))
    common = getattr(block, "shared_expert", None)
    router_cls = _moe_router_class(native)
    if common is None or router_cls is None:
        return None
    contracts = [_resolved_bindings({**_PLAIN_MOE_CONTRACT, **_DENSE_QMM_CONTRACT}),
                 _shared_expert_bindings(type(common)), experts.bindings, _MOE_PACK_BINDINGS,
                 _moe_generated_bindings(router_cls[0])]
    for obj, base in ((block, native), (experts.mlp, experts.base)):
        if type(obj) is not base:
            contracts.append(_moe_generated_bindings(type(obj)))
    bindings = _moe_contract_bindings(*contracts)
    if bindings is None:
        return None
    scale = type(block)._shared_expert_scale
    if (scale is not language.Qwen4ExpSparseMoeBlock._shared_expert_scale
            or scale.__globals__.get("_row_invariant_quantized_projection") is not language._row_invariant_quantized_projection):
        return None
    bindings.append((scale.__globals__, "_row_invariant_quantized_projection", language._row_invariant_quantized_projection))
    pack = _moe_gate_up_pack(experts.mlp)
    if pack is not None and (type(pack) is not _PackedMoEGateUp or type(pack).__mro__ != _MOE_PACK_MRO):
        return None
    if type(experts.mlp.activation) is not experts.activation_type:
        return None
    projections = (experts.mlp.gate_proj, experts.mlp.up_proj, experts.mlp.down_proj,
                   common.gate_proj, common.up_proj, common.down_proj)
    dense_quant = (*projections[3:], block.shared_expert_gate)
    router = block.gate
    router_quant = isinstance(router, nn.QuantizedLinear)
    router_linear = isinstance(router, nn.Linear) and not router_quant
    if (any(_native_type(p) is not experts.projection_type for p in projections[:3])
            # Packed tiles unpack a fresh stock weight per read, which neither binds nor stays resident.
            or any(not isinstance(p, nn.QuantizedLinear) or isinstance(p, repack.RepackedProjection)
                   or (_stock_call(p, rows) is not nn.QuantizedLinear.__call__
                       and _stock_call(p, rows) not in _ONE_ROW_STOCK_CALLS) for p in dense_quant)
            or not (router_quant or router_linear)
            or (router_quant and (isinstance(router, repack.RepackedProjection)
                                  or _stock_call(router, rows) is not nn.QuantizedLinear.__call__
                                  and _stock_call(router, rows) not in _ONE_ROW_STOCK_CALLS))
            or (router_linear and _stock_call(router, rows) is not nn.Linear.__call__)):
        return None
    affine_bits = (2, 3, 4, 5, 6, 8)
    affine_groups = (32, 64, 128)
    if (any(p.training or getattr(p, "bits", None) not in affine_bits or p.group_size not in affine_groups
            or p.mode != "affine" or "bias" in p or len(_projection_tensors(p)) != 3
            or p.scales.dtype != mx.bfloat16 or p.biases.dtype != mx.bfloat16 for p in projections)
            or (projections[0].bits, projections[0].group_size) != (projections[1].bits, projections[1].group_size)
            or (projections[3].bits, projections[3].group_size) != (projections[4].bits, projections[4].group_size)):
        return None
    hidden, width = projections[2].weight.shape[1], projections[0].weight.shape[1]
    # Refuse K in (64, 128) for every bit width (shared linears take native qmv_quad there for power-of-two bits).
    if (any(width % (tile[0] * tile[1]) or hidden % tile[2] for tile in (_PLAIN_MOE_DECODE_TILES, _PLAIN_MOE_VERIFY_TILES))
            or hidden in (64, 128) or width in (64, 128)
            or any(not _expert_rows_packed(t) for p in projections[:3] for t in _projection_tensors(p))
            or any(not _rows_packed(t) for p in projections[3:] for t in _projection_tensors(p))):
        return None
    dimensions = ((hidden, width), (hidden, width), (width, hidden))
    for p, (k, n) in zip(projections[:3], dimensions):
        if (k % p.group_size or p.weight.shape[0] != block.num_experts
                or _projection(_projection_tensors(p), "affine", p.group_size, p.bits, mx.bfloat16, k)[0] != n):
            return None
    for p, (k, n) in zip(projections[3:], dimensions):
        if k % p.group_size or _one_row_kernel("affine", p.group_size, p.bits, mx.bfloat16, k, n, *_projection_tensors(p)) < 0:
            return None
    gate = block.shared_expert_gate
    if (gate.training or gate.bits not in affine_bits or gate.group_size not in affine_groups
            or gate.mode != "affine" or "bias" in gate or len(_projection_tensors(gate)) != 3
            or not all(_rows_packed(t) for t in _projection_tensors(gate))
            or hidden % gate.group_size or gate.weight.ndim != 2
            or not _trailing(gate.weight, mx.uint32, 1, hidden * gate.bits // 32)
            or not _trailing(gate.scales, mx.bfloat16, 1, hidden // gate.group_size)
            or not _trailing(gate.biases, mx.bfloat16, 1, hidden // gate.group_size)
            or "_shared_expert_scale" in block.__dict__
            or router.training or "bias" in router):
        return None
    if router_quant:
        if (router.bits not in affine_bits or router.group_size not in affine_groups or router.mode != "affine"
                or len(_projection_tensors(router)) != 3 or hidden % router.group_size
                or router.weight.dtype != mx.uint32 or router.scales.dtype != mx.bfloat16 or router.biases.dtype != mx.bfloat16
                or router.weight.shape != (block.num_experts, hidden * router.bits // 32)
                or router.scales.shape != (block.num_experts, hidden // router.group_size)
                or router.biases.shape != router.scales.shape
                or (rows > 1 and not all(_rows_packed(t) for t in _projection_tensors(router)))):
            return None
    else:
        esv = sys.modules.get("mlx_vlm.models.exact_speculative_verify")
        if (len(_projection_tensors(router)) != 1 or router.weight.dtype != mx.bfloat16
                or router.weight.shape != (block.num_experts, hidden)
                or (rows > 1 and (not _rows_packed(router.weight)
                                  or esv is None or getattr(esv, "exact_speculative_verify_weight", None) is None))):
            return None
    return _PlainMoE(block, experts, bindings, rows)


@contextmanager
def _plain_moe_verify_rows():
    outer = getattr(_LANE_STATE, "low_rows", None)
    if 0 < _LANE_LOW_ROWS and _simd_matrix_gpu():
        # Without tensor units the plan's launches beat Fast Verify's lanes on its block's dense projections.
        _LANE_STATE.low_rows = _VERIFY_FUSED_ROWS
    try:
        yield
    finally:
        _LANE_STATE.low_rows = outer


class _RoutedExperts:
    """A sparse block's routed experts on the decode kernels, for unsorted routes outside the short-block band."""

    def __init__(self, mlp, base, projection_type, activation_type, decode_block, bindings):
        self.mlp, self.base, self.classes = mlp, base, {base}
        self.projection_type, self.activation_type = projection_type, activation_type
        self.decode_block, self.bindings = decode_block, bindings
        self.verdicts = {}
        self.layout = (None, False)
        self.plain_plan = None
        self.plain_built = False
        self.plain_enabled = False
        self.verify_enabled = False
        self.verify_plans = {}
        self.batch_plans = {}
        self.plan_classes, self.plan_sets = None, {}
        self.verify_context = None
        self.shared = None
        self.walks = None
        self.storage, self.owner = (), None

    def _plan_tables(self):
        yield from (self.verify_plans, self.batch_plans)
        for tables in list(self.plan_sets.values()):
            yield from tables

    def drop_plans(self):
        self.plain_plan, self.plain_built = None, False
        for tables in self._plan_tables():
            tables.clear()
        self.plan_sets.clear()

    def plans(self):
        if self.plain_plan is not None:
            yield self.plain_plan
        for plans in self._plan_tables():
            yield from [plan for plan in plans.values() if plan is not None]

    def __deepcopy__(self, memo):
        return None   # scope state: a deep-copied block builds its own

    def park(self, block):
        self.owner = ref(block)   # a shallow copy of the block carries this table but not its plans
        # In-place writes can swap an array's storage under the same Python object, which the bindings cannot see.
        arrays = {id(t): t for plan in self.plans() for group in (*plan.weights, plan.weights_router) for t in group}
        self.storage = tuple(zip(arrays.values(), _moe_view_storages(arrays.values())))

    def adopt(self, fresh, block):
        """Whether this parked table, its plans rechecked, stands in for `fresh` in a new scope."""
        if (self.owner is None or self.owner() is not block or os.environ.get("UNSLOTH_MLX_PLAIN_MOE", "1") == "0"
                or self.mlp is not fresh.mlp or self.base is not fresh.base or self.bindings is not fresh.bindings
                or (self.projection_type, self.activation_type, self.decode_block, self.plain_enabled, self.verify_enabled)
                != (fresh.projection_type, fresh.activation_type, fresh.decode_block, fresh.plain_enabled, fresh.verify_enabled)
                or _moe_view_storages([t for t, _ in self.storage]) != [storage for _, storage in self.storage]):
            return False
        # Plans off the block's current projections and arrays go now; the rest is rechecked at first use, once every
        # scope has swapped its classes in. Failed builds are retried, as a fresh scope would.
        if self.plain_plan is None or not self.plain_plan.current(block):
            self.plain_plan, self.plain_built = None, False
        for plans in self._plan_tables():
            for rows in [rows for rows, plan in plans.items() if plan is None or not plan.current(block)]:
                del plans[rows]
        self.plan_sets = {classes: tables for classes, tables in self.plan_sets.items() if any(tables)}
        for plan in self.plans():
            plan.stale = True
        self.verdicts, self.layout = {}, (None, False)
        self.verify_context = self.shared = None
        self.storage, self.owner = (), None
        return True

    def _checked(self, plan, block):
        if plan.stale:
            if not plan.intact(block):
                return None
            plan.verdict = plan.union_verdict = None   # verdicts are per device, which may differ in this scope
            plan.share(self.shared or _PlainMoEShared())
            plan.stale = False
        return plan

    def plain(self, block, x, native):
        if x.ndim != 3 or x.shape[:2] != (1, 1) or block.training:
            return None
        if self.plain_plan is not None and self._checked(self.plain_plan, block) is None:
            self.plain_plan, self.plain_built = None, False
        if not self.plain_built:
            self.plain_built = True
            try:
                self.plain_plan = _plain_moe_plan(block, self)
            except (RuntimeError, ValueError, TypeError) as error:
                _unless_failed_buffer(error)
                logger.warning("the plain MoE plan cannot be built; the native graph stays in use: %s", error)
        if self.plain_plan is None:
            return None
        output = self.plain_plan(block, x, native)
        return native() if output is None else output

    def verify(self, block, x, native, verifier = None):
        if x.ndim != 3 or x.shape[0] != 1 or not 1 < x.shape[1] <= _VERIFY_FUSED_ROWS or block.training:
            return None
        if verifier is not None and not _moe_verifier_matches(verifier, self):
            return native()
        with _plain_moe_verify_rows():
            plan = self._width_plan(block, x.shape[1])
            if plan is None:
                return None  # main's admitted routed path
            output = plan(block, x, native)
            return native() if output is None else output

    def batch(self, block, x, native):
        # Batched decode rows [B, 1, H]: the verify-width kernels, checked against native at this shape.
        rows = x.shape[0]
        if x.ndim != 3 or x.shape[1] != 1 or not 1 < rows <= _BATCH_FUSED_ROWS or block.training:
            return None
        plan = self._width_plan(block, rows, batched = True)
        if plan is None:
            return None
        flat = (1, rows, x.shape[-1])
        output = plan(block, x.reshape(flat), lambda: native().reshape(flat))
        return None if output is None else output.reshape(x.shape)

    def _width_plan(self, block, rows, batched = False):
        # Fast Verify swaps the dense projections' classes in and out; plans of other classes would only decline.
        common = getattr(block, "shared_expert", None)
        classes = tuple(type(getattr(owner, name, None)) for owner, name in (
            (block, "gate"), (block, "shared_expert_gate"), *((common, n) for n in ("gate_proj", "up_proj", "down_proj"))))
        if classes != self.plan_classes:
            self.plan_sets[self.plan_classes] = (self.verify_plans, self.batch_plans)
            self.verify_plans, self.batch_plans = self.plan_sets.pop(classes, ({}, {}))
            self.plan_classes = classes
        plans = self.batch_plans if batched else self.verify_plans
        if plans.get(rows) is not None and self._checked(plans[rows], block) is None:
            plans.pop(rows, None)
        if rows not in plans:
            try:
                existing = next((plan for plan in (*self.verify_plans.values(), *self.batch_plans.values())
                                 if plan is not None and not plan.stale), None)
                # As a fresh build would: Fast Verify's lane kernel may hold this width's projections.
                stock = (nn.QuantizedLinear.__call__, nn.Linear.__call__, *_ONE_ROW_STOCK_CALLS)
                if existing is not None and any(_stock_call(p, rows) not in stock
                                                for p in (*existing.projections[3:], existing.router)):
                    existing = None
                plan = existing.for_rows(rows) if existing is not None else _plain_moe_plan(block, self, rows)
                if plan is not None and batched:
                    plan.key += ("batch",)
                plans[rows] = plan
            except (RuntimeError, ValueError, TypeError) as error:
                _unless_failed_buffer(error)
                plans[rows] = None
        return plans[rows]

    def _tensors(self, block, x):
        mlp = block.switch_mlp
        pack = _moe_gate_up_pack(mlp)
        if (mlp is not self.mlp or mlp.training or (x.ndim == 3 and 1 < x.shape[1] <= self.decode_block)
                or (self.plain_enabled and pack is not None and (type(pack) is not _PackedMoEGateUp or type(pack).__mro__ != _MOE_PACK_MRO))
                or (type(mlp) in _MOE_GENERATED_CALLS and (type(mlp).__call__, type(mlp).__mro__) != _MOE_GENERATED_CALLS[type(mlp)])
                or not _bindings_intact(self.bindings)):
            return None
        if type(mlp) not in self.classes:
            if _switch_base(type(mlp), {self.base: None}) is not self.base:
                return None
            self.classes.add(type(mlp))
        projections = (mlp.gate_proj, mlp.up_proj, mlp.down_proj)
        if (type(mlp.activation) is not self.activation_type or "_combine" in mlp.__dict__
                or any(_native_type(p) is not self.projection_type or "bias" in p for p in projections)):
            return None
        tensors = tuple(map(_projection_tensors, projections))
        key = tuple(id(t) for group in tensors for t in group)
        if self.layout[0] != key:
            self.layout = (key, all(_expert_rows_packed(t) for group in tensors for t in group))
        return tensors if self.layout[1] else None

    def __call__(self, block, x, inds, scores, shared, s):
        tensors = self._tensors(block, x)
        if tensors is None:
            return None
        verdict = self.verdicts.get(x.dtype)
        if verdict is None:
            verdict = self._verified(x.dtype, inds.shape[-1])
            if verdict is not None:
                self.verdicts[x.dtype] = verdict
        if not verdict:
            return None
        return self._run(tensors, x, inds, scores, shared, s, select = "_unsloth_speculative_call" in block.__dict__)

    def _fold_candidate(self, block, rows, dtype, top_k, quant, tensors):
        if (rows > _FOLD_ROWS or quant[1:] != (4, "affine")
                or "_unsloth_speculative_call" not in vars(block)):
            return None
        expert = getattr(block, "shared_expert", None)
        if expert is None or expert.training:
            return None
        projections = tuple(getattr(expert, name, None) for name in ("gate_proj", "up_proj", "down_proj"))
        if any(not isinstance(p, nn.QuantizedLinear) or "bias" in p or (
                hasattr(type(p), "_unsloth_lane_native") and not _lane_low(p, rows)) for p in projections):
            return None
        bindings = _shared_expert_bindings(type(expert))
        if bindings is None or not _bindings_intact(bindings):
            return None
        common = tuple(map(_projection_tensors, projections))
        if not all(_rows_packed(t) for group in common for t in group):
            return None
        signature = (dtype, top_k, self.base, *(tuple(map(_key, t)) for t in (*tensors, *common)), quant,
                     *(type(p).__call__ for p in projections))
        return common, signature

    def folded(self, block, x, inds, scores, shared):
        if _verify_nax_gpu() or "_unsloth_speculative_call" not in vars(block):
            return None
        if (tensors := self._tensors(block, x)) is None:
            return None
        top_k = inds.shape[-1]
        gate = self.mlp.gate_proj
        if (candidate := _first_use(self._fold_candidate,
                block, inds.size // top_k, x.dtype, top_k, (gate.group_size, gate.bits, gate.mode), tensors)) is None:
            return None
        common, signature = candidate
        if signature not in _MOE_FOLD_VERDICTS:
            _MOE_FOLD_VERDICTS[signature] = self._fold_probe(block, tensors, common, x.dtype, top_k)
        return self._fold(tensors, common, x, inds, scores, shared) if _MOE_FOLD_VERDICTS[signature] else None

    def _fold(self, tensors, common, x, inds, scores, shared):
        gate = self.mlp.gate_proj
        plan = _fold_plan(*map(_key, (x, inds, scores, shared)), *(tuple(tuple(map(_key, t)) for t in g) for g in (tensors, common)),
                          gate.group_size, gate.bits)
        if plan is None:
            return None
        activations = plan[0](*tensors[0], *tensors[1], *common[0], *common[1], x, inds)
        return plan[1](*tensors[2], *common[2], activations, inds, scores, shared)

    def _fold_probe(self, block, tensors, common, dtype, top_k):
        _staged_ready()
        gate = self.mlp.gate_proj
        experts, width = gate.weight.shape[0], gate.scales.shape[-1] * gate.group_size
        for rows in (1, _FOLD_ROWS):
            kx, ki, kw, kg = mx.random.split(mx.random.key(rows), 4)
            x = mx.random.normal((rows, 1, width), key = kx).astype(dtype)
            inds = mx.random.randint(0, experts, (rows, 1, top_k), key = ki).astype(mx.uint32)
            scores = mx.softmax(mx.random.normal((rows, 1, top_k), key = kw), axis = -1).astype(dtype)
            shared = mx.sigmoid(mx.random.normal((rows, 1, 1), key = kg)).astype(dtype)
            fused = self._fold(tensors, common, x, inds, scores, shared)
            if fused is None:
                return False
            y = self.base.__call__(self.mlp, x, inds)
            s = mx.concatenate([block.shared_expert(x[i : i + 1]) for i in range(rows)])
            native = (y * scores[..., None]).sum(axis = -2) + shared * s
            if not _settled(fused.dtype == native.dtype and bool(mx.array_equal(fused, native, equal_nan = True))):
                logger.warning("the folded shared expert does not reproduce this MLX build's native experts; "
                               "its own launches stay in use")
                return False
        return True

    def _run(self, tensors, x, inds, scores, shared, s, select = False):
        gate, up, down = self.mlp.gate_proj, self.mlp.up_proj, self.mlp.down_proj

        def routed():
            activations = _routed_gate_up(x, inds, tensors[0], tensors[1], gate.group_size, gate.bits, gate.mode)
            if activations is None:
                return None
            return _routed_down(activations, inds, scores, shared, s, tensors[2],
                                down.group_size, down.bits, down.mode)

        rows = inds.size // inds.shape[-1]
        quants = _projection_quants((gate, up, down))
        if (options := _grouped_selection(rows, quants, select)) is not None:
            tensors_key = tuple(tuple(map(_key, t)) for t in tensors)
            gate_quant, down_quant = quants[0][:2], quants[2][:2]
            key = _grouped_choice_key(self.base, map(_key, (x, inds, scores, shared, s)), tensors_key,
                                      gate_quant, down_quant, options)
            grouped = lambda: _grouped_routed(x, inds, scores, shared, s, tensors, *gate_quant, down_quant, *options)
            verdict = _MOE_GROUPED_CHOICES.get(key)
            if verdict is None:
                try:
                    verdict = _first_use(_grouped_routed_matches, routed, grouped)
                except ValueError:
                    return routed()
                if verdict is not None:
                    _MOE_GROUPED_CHOICES[key] = verdict
            if verdict:
                return grouped()
        return routed()

    def _verified(self, dtype, top_k):
        mlp = self.mlp
        signature = (dtype, top_k, self.base) + tuple(
            (p.group_size, p.bits, p.mode, p.weight.shape, p.weight.dtype)
            for p in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
        if signature not in _MOE_ROUTED_VERDICTS:
            verdict = _first_use(self._probe, dtype, top_k)
            if verdict is None:
                return None
            _MOE_ROUTED_VERDICTS[signature] = verdict
            if not verdict:
                logger.warning("the routed-expert decode kernels do not reproduce this MLX build's "
                               "native experts for %s; the native experts stay in use", signature[3:])
        return _MOE_ROUTED_VERDICTS[signature]

    def _probe(self, dtype, top_k):
        _staged_ready()
        mlp = self.mlp
        tensors = tuple(map(_projection_tensors, (mlp.gate_proj, mlp.up_proj, mlp.down_proj)))
        experts, hidden = mlp.gate_proj.weight.shape[0], mlp.down_proj.weight.shape[1]
        width = mlp.gate_proj.scales.shape[-1] * mlp.gate_proj.group_size
        most = _moe_unsorted_max_rows(experts, top_k)
        # At most eight rows also reach the fixed-dimension kernels, which `most` rows miss below top-8.
        for rows in dict.fromkeys((1, max(2, most), max(1, min(8, most)))):
            kx, ki, kw, kg, ks = mx.random.split(mx.random.key(rows), 5)
            x = mx.random.normal((rows, 1, width), key = kx).astype(dtype)
            inds = mx.random.randint(0, experts, (rows, 1, top_k), key = ki).astype(mx.uint32)
            scores = mx.softmax(mx.random.normal((rows, 1, top_k), key = kw), axis = -1).astype(dtype)
            shared = mx.sigmoid(mx.random.normal((rows, 1, 1), key = kg)).astype(dtype)
            s = mx.random.normal((rows, 1, hidden), key = ks).astype(dtype)
            fused = self._run(tensors, x, inds, scores, shared, s)
            y = self.base.__call__(mlp, x, inds)
            native = (y * scores[..., None]).sum(axis = -2) + shared * s
            if fused is None or not _settled(fused.dtype == native.dtype
                                             and bool(mx.array_equal(fused, native, equal_nan = True))):
                return False
        return True


_MOE_ROUTED_BINDINGS_CACHE = {}


def _canonical_routed_bindings(bindings):
    key = tuple((id(space), name, id(value)) for space, name, value in bindings)
    cached = _MOE_ROUTED_BINDINGS_CACHE.get(key)
    if cached is None:
        if len(_MOE_ROUTED_BINDINGS_CACHE) >= 64:
            _MOE_ROUTED_BINDINGS_CACHE.pop(next(iter(_MOE_ROUTED_BINDINGS_CACHE)))
        cached = _MOE_ROUTED_BINDINGS_CACHE[key] = tuple(bindings)
    return cached


def _moe_routed_experts(block):
    mlp = getattr(block, "switch_mlp", None)
    if not isinstance(mlp, dict) or mlp.training:
        return None
    specs = _moe_switch_specs()
    base = _switch_base(type(mlp), specs)
    if base is None:
        return None
    projection_type, _, decode_block, bindings = specs[base]
    if any(_native_type(getattr(mlp, name, None)) is not projection_type
           for name in ("gate_proj", "up_proj", "down_proj")):
        return None
    functions = dict(_MOE_ROUTED_FUNCTIONS)
    if "_combine" in vars(base):  # mlx-vlm's SwitchGLU returns through this static helper
        functions[f"{base.__name__}._combine"] = "fe6e29351fdc9b1e"
    routed_bindings = _resolved_bindings({base.__module__: functions, **_CONV_SILU_CONTRACT})
    native = sys.modules[base.__module__]
    family = getattr(type(block), "_unsloth_router_native", type(block))
    router = _moe_router_class(family)
    plain = family.__module__ == "mlx_vlm.models.qwen4_exp.language"
    bindings = _moe_contract_bindings(bindings, routed_bindings,
                                     _moe_generated_bindings(router[0]) if router is not None else None,
                                     _MOE_PACK_BINDINGS if plain else ())
    if bindings is None or type(getattr(mlp, "activation", None)) is not native.SwiGLU:
        return None
    routed = _RoutedExperts(mlp, base, projection_type, native.SwiGLU, decode_block, _canonical_routed_bindings(bindings))
    routed.plain_enabled = plain
    routed.verify_enabled = routed.plain_enabled and os.environ.get("UNSLOTH_MLX_VERIFY_MOE", "1") != "0"
    return routed


# MLX multiplies in the array dtype, then sums the routes in the array dtype over eight lanes (route k into lane k % 8,
# in order), adding the lanes in order; the kernel rounds at the same places. Single precision is left native.
_MOE_COMBINE_DTYPES = (mx.bfloat16, mx.float16)
_MOE_COMBINE_MAX_ELEMENTS = 1 << 32
_MOE_COMBINE_SOURCE = """
    uint token = thread_position_in_grid.y;
    uint d = thread_position_in_grid.x;
    T lanes[8] = {T(0), T(0), T(0), T(0), T(0), T(0), T(0), T(0)};
    for (uint k = 0; k < K; ++k) {
        uint route = token * K + k;
        lanes[k % 8] = T(float(lanes[k % 8]) + float(T(float(y[rows[route] * D + d]) * float(scores[route]))));
    }
    T acc = T(0);
    for (uint lane = 0; lane < 8; ++lane) {
        acc = T(float(acc) + float(lanes[lane]));
    }
    out[token * D + d] = acc;
"""


@functools.cache
def _moe_combine_kernel():
    return mx.fast.metal_kernel(name = "unsloth_moe_combine", input_names = ["y", "rows", "scores"],
                                output_names = ["out"], source = _MOE_COMBINE_SOURCE)


def _run_moe_combine(y, inv_order, scores):
    top_k, width = scores.shape[-1], y.shape[-1]
    tokens = scores.size // top_k
    return _moe_combine_kernel()(
        inputs = [y, inv_order.astype(mx.uint32), scores],
        template = [("T", y.dtype), ("K", top_k), ("D", width)],
        grid = (width, tokens, 1), threadgroup = (min(width, 64), 1, 1),
        output_shapes = [(*scores.shape[:-1], width)], output_dtypes = [y.dtype],
    )[0]


@functools.cache
def _moe_combine_verified(dtype, top_k, width):
    _staged_ready()
    for tokens in (1, 67):
        routes = tokens * top_k
        y = (mx.random.normal((routes, 1, width), key = mx.random.key(tokens)) * 3).astype(dtype)
        y[..., 0] = -0.0  # a single route keeps the sign a sum from zero drops
        scores = mx.softmax(mx.random.normal((1, tokens, top_k), key = mx.random.key(tokens + 1)) * 2,
                            axis = -1).astype(dtype)
        inv_order = mx.random.permutation(routes, key = mx.random.key(tokens + 2)).astype(mx.uint32)
        native = (y[inv_order].reshape(1, tokens, top_k, width) * scores[..., None]).sum(axis = -2)
        fused = _run_moe_combine(y, inv_order, scores)
        if not _settled(native.dtype == fused.dtype
                        and bool(mx.array_equal(native.view(mx.uint16), fused.view(mx.uint16)))):
            logger.warning("the fused MoE combine does not reproduce this MLX build's native rounding "
                           "for %s top-%d; the native chain stays in use", dtype, top_k)
            return False
    return True


def _fused_moe_combine(switch_mlp, x, inds, scores):
    """The routed experts' weighted sum read from their sorted rows, or None for the native chain."""
    if (not callable(getattr(type(switch_mlp), "sorted_experts", None))
            or scores.dtype not in _MOE_COMBINE_DTYPES or scores.shape != inds.shape):
        return None
    routed = switch_mlp.sorted_experts(x, inds)
    if routed is None:
        return None
    y, inv_order = routed
    # The kernel indexes in 32 bits; MLX's own ops switch to 64-bit indexing past that.
    if (y.size > _MOE_COMBINE_MAX_ELEMENTS or y.dtype != scores.dtype
            or not _moe_combine_verified(y.dtype, scores.shape[-1], y.shape[-1])):
        return None
    return _run_moe_combine(y, inv_order, scores)


def _qwen3_5_moe_call(native, scaled_shared, top_k_norm):
    # 0.7.1 scales the shared expert by `_shared_expert_scale`, earlier bodies gate it
    # by a sigmoid. mlx_lm honours `norm_topk_prob`; mlx_vlm always normalizes.
    def fused_call(self, x, target_verify = False):
        drifted = _drifted_call(self, native)
        if drifted is not None:
            return drifted(self, x, target_verify) if target_verify else drifted(self, x)
        if target_verify or self.training or getattr(self, "sharding_group", None) is not None:
            return native(self, x, target_verify) if target_verify else native(self, x)
        normalize = bool(self.norm_topk_prob) if top_k_norm else True
        experts = getattr(self, "_unsloth_moe_routed", None)
        if experts is not None and experts.plain_enabled:
            out = experts.plain(self, x, lambda: native(self, x))
            if out is not None:
                return out
        logits = self.gate(x)
        experts = getattr(self, "_unsloth_moe_routed", None)
        # Fold the shared-gate sigmoid into the routing launch only where the routed kernel consumes it.
        gate = None
        num_experts = getattr(self, "num_experts", 0)
        if (experts is not None and _moe_unsorted_routes(x.size // x.shape[-1] * self.top_k, num_experts)
                and (not scaled_shared or ("_shared_expert_scale" not in self.__dict__
                                           and _stock_shared_expert_scale(type(self)._shared_expert_scale)))):
            gate = self.shared_expert_gate(x)
        routed = None if gate is None else _fused_moe_router_shared(logits, gate, self.top_k, normalize)
        if routed is None:
            routed = _fused_moe_router(logits, _MOE_ROUTER_NO_SCALE, self.top_k, _QWEN_ROUTING, normalize)
            if routed is None:
                return native(self, x)
            routed += (None,)
        inds, scores, shared_scale = routed
        if shared_scale is not None and experts is not None and _moe_unsorted_routes(inds.size, num_experts):
            out = experts.folded(self, x, inds, scores, shared_scale)
            if out is not None:
                return out
        shared_y = self.shared_expert(x)
        if gate is not None and shared_scale is None:
            shared_scale = mx.sigmoid(gate)
        elif shared_scale is None:
            shared_scale = self._shared_expert_scale(x) if scaled_shared else mx.sigmoid(self.shared_expert_gate(x))
        if experts is not None and _moe_unsorted_routes(inds.size, num_experts):
            out = experts(self, x, inds, scores, shared_scale, shared_y)
            if out is not None:
                return out
        y = _fused_moe_combine(self.switch_mlp, x, inds, scores)
        if y is None:
            y = (self.switch_mlp(x, inds) * scores[..., None]).sum(axis = -2)
        return y + shared_scale * shared_y

    return fused_call


class _RouterNormScale:
    """The Gemma router's `scale * root_size`, built at scope entry, used while `scale` is that array."""

    def __init__(self, module):
        self.scale = module.scale
        self.weight = self.scale * module._root_size

    def matches(self, module):
        return module.scale is self.scale


def _gemma4_router_call(native):
    def fused_call(self, x):
        drifted = _drifted_call(self, native)
        if drifted is not None:
            return drifted(self, x)
        norm = getattr(self, "_unsloth_router_norm", None)
        if self.training or norm is None or not norm.matches(self):
            return native(self, x)
        normed = mx.fast.rms_norm(x, norm.weight, self.eps)
        routed = _fused_moe_router(self.proj(normed), self.per_expert_scale,
                                   self.config.top_k_experts, _GEMMA_ROUTING, False)
        return native(self, x) if routed is None else routed

    return fused_call


# Routing bodies the fused calls reimplement: builder, kernel mode, expert-count and top-k attributes.
_MOE_ROUTER_BODIES = {
    # mlx_vlm qwen3_5_moe: 0.4.4-0.5.0 and 0.6.16-0.7.0; 0.6.0-0.6.15 takes a target-verify
    # argument; 0.7.1 scales the shared expert. qwen4_exp reuses the block, subclassing it in 0.7.1.
    # mlx_vlm 0.7.5 adds stop_gradient on the indices below; 0.7.8 qwen3_5_moe honours norm_topk_prob.
    "903a5a99afcad95a": (functools.partial(_qwen3_5_moe_call, scaled_shared = False, top_k_norm = False), _QWEN_ROUTING, "num_experts", "top_k"),
    "0ca80e0451802015": (functools.partial(_qwen3_5_moe_call, scaled_shared = False, top_k_norm = False), _QWEN_ROUTING, "num_experts", "top_k"),
    "b948b94a9d18333f": (functools.partial(_qwen3_5_moe_call, scaled_shared = True, top_k_norm = False), _QWEN_ROUTING, "num_experts", "top_k"),
    "10bab29b882b810a": (functools.partial(_qwen3_5_moe_call, scaled_shared = True, top_k_norm = False), _QWEN_ROUTING, "num_experts", "top_k"),
    "bc11d59e3b1a7d5f": (functools.partial(_qwen3_5_moe_call, scaled_shared = True, top_k_norm = True), _QWEN_ROUTING, "num_experts", "top_k"),
    # qwen3_next in mlx_lm and mlx_vlm, reused by mlx_lm qwen3_5
    "6d29bc869fdde5aa": (functools.partial(_qwen3_5_moe_call, scaled_shared = False, top_k_norm = True), _QWEN_ROUTING, "num_experts", "top_k"),
    "6b15c950ad0c22a1": (functools.partial(_qwen3_5_moe_call, scaled_shared = False, top_k_norm = True), _QWEN_ROUTING, "num_experts", "top_k"),
    # gemma4 Router in mlx_vlm gemma4_text, gemma4 and mlx_lm gemma4_text
    "c64fed4e7e7514ea": (_gemma4_router_call, _GEMMA_ROUTING, "config.num_experts", "config.top_k_experts"),
    "09b6eefdbdfb7f24": (_gemma4_router_call, _GEMMA_ROUTING, "config.num_experts", "config.top_k_experts"),
    "c8835cdceb1c6c95": (_gemma4_router_call, _GEMMA_ROUTING, "config.num_experts", "config.top_k_experts"),
}


@functools.cache
def _moe_router_class(base):
    call = getattr(base, "__call__", None)
    if not isinstance(call, FunctionType) or hasattr(call, "__wrapped__") or call.__closure__:
        return None
    try:
        spec = _MOE_ROUTER_BODIES.get(_ast_fingerprint(call))
    except (OSError, TypeError, SyntaxError):
        return None
    if spec is None or call.__globals__.get("mx") is not mx:
        return None
    owner = next(cls for cls in base.__mro__ if "__call__" in vars(cls))
    bindings = _resolved_bindings({owner.__module__: {f"{owner.__name__}.__call__": tuple(_MOE_ROUTER_BODIES)}})
    if bindings is None or not _bindings_intact(bindings):
        return None
    bindings += list(_moe_dispatch_bindings((base,), ("__call__",), follow = False))
    build, mode, experts_path, top_k_path = spec
    patched = type(f"_FusedMoERouter{base.__name__}", (base,),
                   {"__call__": build(call), "_unsloth_router_native": base})
    _MOE_GENERATED_CALLS[patched] = (patched.__call__, patched.__mro__)
    _MOE_GENERATED_BINDINGS[patched] = tuple(bindings)
    return patched, mode, experts_path, top_k_path


# `generation_mode` serializes, but the loader's two generate() wrappers enter this scope directly
# and do not, and this is the only one of the four carrying a per-module count: unlocked,
# `count += 1` against a `finally` that pops the same key strands the patched class or raises
# AttributeError out of generation (5 of 40 contended rounds).
_MOE_ROUTER_LOCK = RLock()

@contextmanager
def fused_moe_router(model, *, _modules = None):
    """Fuse the MoE routing chain into one Metal dispatch during serialized inference.

    Modules whose routing body, expert count, or top-k the kernel does not cover keep
    their native call, as do training and distributed models; the native call is also
    taken per invocation when the kernel cannot reproduce this MLX build's rounding.
    Instance classes are restored when the context exits, including on cancellation.
    Gemma routers fold `scale` into a normalization weight held until the outermost
    scope exits, so `scale` must stay fixed while the scope is open, as the gate and up
    packing requires of its own weights: replacing it is detected and takes the native
    call, editing it in place is not detected. Edits between scopes are always picked up.

    Bit-identity covers every index and every finite weight, not the NaN payload of a poisoned
    row: MLX's own payload is not stable across Apple GPU families, so nothing can match it
    everywhere. Both paths return NaN in the same positions.
    """
    changed = []
    try:
        with _MOE_ROUTER_LOCK:
            modules = _fusion_modules(model, _modules)
            if (not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None)
                    and _moe_router_kernel() is not None):
                for _, module in modules:
                    # Type before `training`: named_modules() may yield plain stand-ins.
                    if not isinstance(module, dict) or module.training or "__call__" in module:
                        continue
                    base = type(module)
                    if getattr(base, "_unsloth_router_native", None) is not None:
                        if getattr(module, "_unsloth_router_scopes", 0):
                            module._unsloth_router_scopes += 1
                            changed.append(module)
                        continue
                    spec = _moe_router_class(base)
                    if spec is None or _moe_generated_bindings(spec[0]) is None:
                        continue
                    patched, mode, experts_path, top_k_path = spec
                    experts = _resolve_dotted(module, experts_path)
                    top_k = _resolve_dotted(module, top_k_path)
                    if not (isinstance(experts, int) and isinstance(top_k, int)
                            and _moe_router_shape_ok(experts, top_k, mode)):
                        continue
                    module.__class__ = patched
                    module._unsloth_router_scopes = 1
                    changed.append(module)
                    if mode == _GEMMA_ROUTING:
                        module._unsloth_router_norm = _RouterNormScale(module)
        yield model
    finally:
        with _MOE_ROUTER_LOCK:
            for module in reversed(changed):
                scopes = getattr(module, "_unsloth_router_scopes", 0)
                if scopes > 1:
                    module._unsloth_router_scopes = scopes - 1
                    continue
                native = getattr(type(module), "_unsloth_router_native", None)
                if native is not None:
                    module.__class__ = native
                for name in ("_unsloth_router_scopes", "_unsloth_router_norm"):
                    module.__dict__.pop(name, None)


@contextmanager
def fused_moe_routed_experts(model, *, _modules = None):
    """Run Qwen sparse MoE blocks' routed experts on two decode kernels during serialized inference.

    Gate/up with SwiGLU, and down with the routing-weight combine and shared-expert add, serve
    calls whose routes MLX gathers unsorted, each checked bitwise against the native experts at
    first use; where they serve a call, the routing launch also writes the shared-expert gate's
    sigmoid. The kernels run from `fused_moe_router`'s fused call and from `exact_speculative_verify`'s
    verify blocks, so without either scope the blocks stay native. Training and distributed models keep the native experts, and so does
    every model while UNSLOTH_MLX_ROUTED_EXPERTS=0.

    A block keeps its row plans after the outermost scope exits, holding the weights they were built on; the next outermost
    entry takes them back only where its own contract resolution, bindings and weight storage match, and builds afresh otherwise.
    """
    changed, walks = [], {}   # this scope's binding walks, shared by structurally identical layers
    try:
        with _MOE_ROUTER_LOCK:
            modules = _fusion_modules(model, _modules)
            enabled = (os.environ.get("UNSLOTH_MLX_ROUTED_EXPERTS", "1") != "0"
                       and not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None)
                       and _moe_router_kernel() is not None)
            for _, module in modules:
                # Type before `training`: named_modules() may yield plain stand-ins.
                if not isinstance(module, dict):
                    continue
                # Taken off every block, served or not, so a kept table holds its weights until the next entry at most.
                kept = module.__dict__.pop("_unsloth_moe_routed_kept", None)
                if not enabled or module.training or "__call__" in module:
                    continue
                if getattr(module, "_unsloth_moe_routed_scopes", 0):
                    module._unsloth_moe_routed_scopes += 1
                    changed.append(module)
                    continue
                base = getattr(type(module), "_unsloth_router_native", None) or type(module)
                spec = _moe_router_class(base)
                if spec is None or spec[1] != _QWEN_ROUTING:
                    continue
                experts = _moe_routed_experts(module)
                if experts is None:
                    continue
                if kept is not None and kept.adopt(experts, module):
                    experts = kept
                experts.walks = walks
                module._unsloth_moe_routed = experts
                module._unsloth_moe_routed_scopes = 1
                changed.append(module)
        yield model
    finally:
        with _MOE_ROUTER_LOCK:
            for module in reversed(changed):
                scopes = module._unsloth_moe_routed_scopes
                if scopes > 1:
                    module._unsloth_moe_routed_scopes = scopes - 1
                    continue
                module.__dict__.pop("_unsloth_moe_routed_scopes", None)
                experts = module.__dict__.pop("_unsloth_moe_routed", None)
                if experts is not None and any(experts.plans()):
                    experts.walks = experts.verify_context = experts.shared = None
                    try:
                        experts.park(module)
                    except Exception:   # a plan whose arrays cannot be read is never kept
                        continue
                    module.__dict__["_unsloth_moe_routed_kept"] = experts


def _release_kept_moe_plans(model):
    with _MOE_ROUTER_LOCK:
        for _, module in _fusion_modules(model, None):
            if isinstance(module, dict):
                module.__dict__.pop("_unsloth_moe_routed_kept", None)
                experts = module.__dict__.get("_unsloth_moe_routed")   # plans adopted into the open scope hold the weights too
                if experts is not None:
                    experts.drop_plans()


# Bodies the NAX small-M routes stand in for: each falls back to exactly this call.
_NAX_QMM_CONTRACT = {"mlx.nn.layers.quantized": {
    "QuantizedLinear.__call__": "ca5cafb6d038d955",
    "QuantizedEmbedding.as_linear": "4617094b8a99a71a",
}}
_NAX_QMM_LOCK = RLock()


def _packing_cache(cache):
    if not _PACKING_VERDICTS_ACTIVE[0]:
        return cache
    local = _PACKING_VERDICTS.get()
    if local is None:
        return cache
    key = id(cache)
    if key not in local:
        local[key] = cache.copy()
    return local[key]


_NAX_QMM_VERIFIED = {}
_NAX_INT8_QMM_VERIFIED = {}
_NAX_SORTED_GATHER_VERIFIED = {}
_INT8_PREFILL_CHECKS = ContextVar("int8_prefill_checks", default = None)


_ONE_TOKEN_FORWARD = ContextVar("one_token_forward", default = False)


@contextmanager
def forward_tokens(tokens):
    """Scope of a forward running `tokens` tokens per sequence. At one, int8 prefill is declined: the row minimums
    count rows after the batch is flattened, which a batched decode step also reaches."""
    token = _ONE_TOKEN_FORWARD.set(tokens == 1)
    try:
        yield
    finally:
        _ONE_TOKEN_FORWARD.reset(token)


class _SmallRowRoute(NamedTuple):
    """A small-row kernel, by its module and the prefix its functions share there (resolved at call time);
    its module state lives under `_unsloth_{state}_*`."""
    module: object
    kernel: str
    tag: str
    label: str
    switch: str
    gap: str
    probe: tuple
    takes_blocks: bool   # whether one sequence's [1, T, K] block routes
    state: str = "nax_qmm"
    reader: str = None
    code_offset: bool = False   # the kernel may fold `s * (sum x (2^bits + q) - 2^bits * sum x)` out of each group
    stock_rows: str = None   # names `module`'s (lowest, highest) rows within the kernel's range that stay native

    def call(self, suffix, *args):
        kernel = getattr(self.module, self.kernel + suffix)
        return kernel(*args, reader = self.reader) if self.reader and not suffix else kernel(*args)


# On 0.32.5 stock handles small rows; this scope still carries int8 prefill and sorted gather.
_NAX_QMM_ROUTE = _SmallRowRoute(nax, None, "Nax", "NAX", None, None, None, True)
# Leaves single-sequence blocks native: Auto depth drafts those shallow, where a few-row verify gains nothing.
_SIMD_QMM_ROUTE = _SmallRowRoute(matmul, "simd_qmm", "Simd", "SIMD small-row", "UNSLOTH_MLX_SIMD_QMM",
                                 "small_m_qmm_simd", ("SIMD_QMM_PROBE_KEY", "probe_simd_qmm"), False,
                                 stock_rows = "SIMD_QMM_STOCK_ROWS")
_LANE_QMM_ROUTE = _SmallRowRoute(matmul, "lane_qmm", "Lane", "row-invariant lane", "UNSLOTH_MLX_LANE_QMM", None,
                                 ("LANE_QMM_PROBE_KEY", "probe_lane_qmm"), True, "lane_qmm", code_offset = True)


def _small_row_route():
    """The small-row route this GPU's scope takes, or None: stock's NAX kernels decide, not `UNSLOTH_MLX_NAX`."""
    if nax.nax_available():
        return _NAX_QMM_ROUTE
    return _SIMD_QMM_ROUTE if matmul.simd_qmm_available() else None


_NATIVE_ROW_CACHE: ContextVar[dict | None] = ContextVar("nax_qmm_native_row_cache", default = None)


def _nax_qmm_matches_native(x, w, scales, biases, group_size, bits, routed, code_offset = False, tile = None):
    """Compare the kernel with stock's fp32 qmv of each row, within fp32 reordering of K products, and with
    `code_offset` of the kernel's offset terms too.

    A batched native call is no reference: its qmm rounds dequantized weights to the input dtype.
    """
    x32 = x.astype(mx.float32)
    if tile is not None:
        reference = matmul.packed_native_qmv(x32, tile, x.dtype, bits = bits, group_size = group_size)
        magnitude = matmul.packed_native_qmv(mx.abs(x32), tile, x.dtype, 2 ** (bits + 1) if code_offset else 0, bits = bits,
                                           group_size = group_size)
    else:
        row = lambda i, a, s, b: mx.quantized_matmul(a[i:i + 1], w, s, b, transpose = True,
                                                     group_size = group_size, bits = bits)
        rc = _NATIVE_ROW_CACHE.get()
        if (rc is not None and rc["source"][0] is w and rc["source"][1] is scales and rc["source"][2] is biases
                and rc["group_size"] == group_size and rc["bits"] == bits and x.shape[0] <= rc["x"].shape[0]):
            entry = rc["rows"].get(bool(code_offset))
            if entry is None:
                scales32, biases32 = scales.astype(mx.float32), biases.astype(mx.float32)
                abs_scales32 = mx.abs(scales32)
                spread = mx.abs(biases32) + (2.0 ** (bits + 1) if code_offset else 0.0) * abs_scales32
                entry = ([], [], scales32, biases32, abs_scales32, spread)
                rc["rows"][bool(code_offset)] = entry
            ref_rows, mag_rows, scales32, biases32, abs_scales32, spread = entry
            if x.shape[0] > len(ref_rows):
                ax32 = mx.abs(x32)
                for i in range(len(ref_rows), x.shape[0]):
                    ref_rows.append(row(i, x32, scales32, biases32))
                    mag_rows.append(row(i, ax32, abs_scales32, spread))
            reference = mx.concatenate(ref_rows[:x.shape[0]])
            magnitude = mx.concatenate(mag_rows[:x.shape[0]])
        else:
            scales32, biases32 = scales.astype(mx.float32), biases.astype(mx.float32)
            rows = range(x.shape[0])
            reference = mx.concatenate([row(i, x32, scales32, biases32) for i in rows])
            # |s q + b| <= |s| q + |b|, so this is a bound on sum_k |x_k w_k|; a folded offset adds |s| 2^(bits + 1) |x_k|,
            # which a column of zero codes under a nonzero scale leaves as the whole error.
            spread = mx.abs(biases32) + (2.0 ** (bits + 1) if code_offset else 0.0) * mx.abs(scales32)
            magnitude = mx.concatenate([row(i, mx.abs(x32), mx.abs(scales32), spread) for i in rows])
    got = routed.astype(mx.float32)
    bound = mx.finfo(x.dtype).eps * mx.abs(reference) + x.shape[-1] * 2.0 ** -23 * magnitude
    agree = (mx.abs(got - reference) <= bound) | (got == reference) | (mx.isnan(got) & mx.isnan(reference))
    return bool(mx.all(agree).item())


@functools.cache
def _lane_runtime_key(M, N, K, group_size, bits, dtype, tiled, nax_on, fast_verify):
    geometry = matmul.lane_qmm_geometry(M, N, K, group_size, bits = bits, dtype = dtype, packed = tiled)
    return _LANE_QMM_ROUTE.tag, N, K, bits, group_size, dtype, geometry, M % geometry[0] == 0, tiled


def _small_m_runtime_key(route, M, N, K, group_size, bits, dtype, tiled):
    if route is _LANE_QMM_ROUTE:
        nax_on = bool(_verify_nax_available())
        fast_verify = bool(matmul.fast_lane_verify.get())
        if not (nax_on and fast_verify and not tiled and 8 < M <= 16):
            return _lane_runtime_key(M, N, K, group_size, bits, dtype, tiled, nax_on, fast_verify)
        geometry = matmul.lane_qmm_geometry(M, N, K, group_size, bits = bits, dtype = dtype, packed = tiled)
    else:
        geometry = route.call("_geometry", M, N, K, group_size)
    return route.tag, N, K, bits, group_size, dtype, geometry, M % geometry[0] == 0, tiled


def _lane_ready_shape(shape, module = None, dtype = None):
    if not _verify_nax_available():
        return shape
    if (module is not None and len(shape) >= 2 and dtype == mx.bfloat16 and getattr(module, "bits", None) in (2, 3, 5, 6)
            and getattr(module, "group_size", None) == 64 and (K := shape[-1]) and matmul.fast_lane_verify.get()
            and (not repack._live or not isinstance(module, repack.RepackedLinear))):
        w = dict.get(module, "weight")
        if isinstance(w, mx.array) and w.ndim == 2:
            reader = matmul._lane_code_reader(math.prod(shape[:-1]), w.shape[0], K, module.group_size, module.bits,
                                               dtype, nax_on = True)
            if reader == "codes_guarded":
                return (shape, "nax"), reader
    return shape, "nax"


def _lane_ready_key(module, x):
    return _lane_ready_shape(x.shape, module, x.dtype)


def _same_arrays(entry, w, scales, biases):
    # In-place array ops keep identity but may change dtype or shape.
    return (w is entry[2]() is not None and scales is entry[3]() is not None and biases is entry[4]() is not None
            and entry[1][1:7] == (w.dtype, w.shape, scales.dtype, scales.shape, biases.dtype, biases.shape))


def _lane_plain_ready(module, shape, M, K, dtype, verdicts):
    if _lane_low(module, M):   # before any warm entry: a verify scope may raise the low-row width
        return None
    shape_key = _lane_ready_shape(shape, module, dtype)
    w, scales, biases = _DICT_GET(module, "weight"), _DICT_GET(module, "scales"), _DICT_GET(module, "biases")
    md = module.__dict__
    rmap = md.get("_unsloth_lane_qmm_ready")
    ready = rmap.get(shape_key) if rmap is not None else None
    if (ready is not None and len(ready) > 2 and _same_arrays(ready, w, scales, biases)
            and dtype == ready[8] and md.get("group_size") == ready[5] and md.get("bits") == ready[6]
            and md.get("mode") == ready[7]):
        return w, scales, biases
    if ready is None and rmap:
        prev = next(iter(rmap.values()))
        if (len(prev) > 9 and _same_arrays(prev, w, scales, biases)
                and dtype == prev[8] and K == prev[10] and md.get("group_size") == prev[5]
                and md.get("bits") == prev[6] and md.get("mode") == prev[7]):
            if not 1 <= M <= matmul.LANE_QMM_MAX_ROWS:
                return None
            key = _small_m_runtime_key(_LANE_QMM_ROUTE, M, prev[9], K, prev[5], prev[6], dtype, False)
            if verdicts.get(key) is not True:
                return None
            rmap[shape_key] = (M, prev[1], *prev[2:5], prev[5], prev[6], prev[7], dtype, prev[9], K)
            return w, scales, biases
    if not (type(w) is type(scales) is type(biases) is mx.array):
        return None
    group_size, bits, mode = module.group_size, module.bits, module.mode
    sig = (dtype, w.dtype, w.shape, scales.dtype, scales.shape, biases.dtype, biases.shape,
           group_size, bits, mode)
    if ready is not None:
        if ready[1] != sig:
            return None
        rmap[shape_key] = (ready[0], sig, ref(w), ref(scales), ref(biases), group_size, bits, mode, dtype, w.shape[0], K)
        return w, scales, biases
    if not 1 <= M <= matmul.LANE_QMM_MAX_ROWS:
        return None
    N = w.shape[0]
    if (not matmul.lane_qmm_supported(N, K, group_size, bits, mode)
            or dtype not in (mx.bfloat16, mx.float16) or not dtype == scales.dtype == biases.dtype
            or w.dtype != mx.uint32 or w.shape != (N, K * bits // 32)
            or scales.shape != (N, K // group_size) or biases.shape != scales.shape):
        return None
    key = _small_m_runtime_key(_LANE_QMM_ROUTE, M, N, K, group_size, bits, dtype, False)
    if verdicts.get(key) is not True:
        return None
    md.setdefault("_unsloth_lane_qmm_ready", {})[shape_key] = (
        M, sig, ref(w), ref(scales), ref(biases), group_size, bits, mode, dtype, N, K)
    return w, scales, biases


def _nax_small_m_qmm(module, x, bindings, route = None, rows = None, tile = None, *, prepared = None):
    """The small-row kernel's result for this call, or None when it takes the native call."""
    route = route or module._unsloth_nax_qmm_route
    # A verified shape for this weight layout skips the checks (they cost more host time than a few rows save).
    if type(x) is mx.array:
        md = module.__dict__
        rmap = md.get(f"_unsloth_{route.state}_ready")
        if rmap is not None:
            shape = _lane_ready_key(module, x) if route is _LANE_QMM_ROUTE else x.shape
            ready = rmap.get(shape)
            if ready is not None and not module.training and _verify_bindings_intact(bindings):
                if tile is not None:
                    N, K = tile.shape[0], x.shape[-1]
                    meta = (N, K // module.group_size)
                    if ready[1] == (x.dtype, mx.uint32, (N, K * module.bits // 32), module.dtype, meta, module.dtype, meta,
                                    module.group_size, module.bits, module.mode):
                        product = repack.repacked_small_m_qmm(x.reshape(-1, K), tile, module.group_size, module.bits, prepared)
                        return None if product is None else product.reshape(*x.shape[:-1], N)
                else:
                    w, scales, biases = dict.get(module, "weight"), dict.get(module, "scales"), dict.get(module, "biases")
                    if (len(ready) > 2 and _same_arrays(ready, w, scales, biases)
                            and x.dtype == ready[8] and md.get("group_size") == ready[5]
                            and md.get("bits") == ready[6] and md.get("mode") == ready[7]):
                        flat = x.reshape(ready[0], -1)
                        product = (route.call("", flat, w, scales, biases, ready[5], ready[6]) if prepared is None else
                                   matmul.lane_qmm(flat, w, scales, biases, ready[5], ready[6], prepared = prepared))
                        return product.reshape(*x.shape[:-1], -1)
                    if type(w) is type(scales) is type(biases) is mx.array:
                        gs, bits, mode = module.group_size, module.bits, module.mode
                        sig = (x.dtype, w.dtype, w.shape, scales.dtype, scales.shape, biases.dtype, biases.shape,
                               gs, bits, mode)
                        if ready[1] == sig:
                            rmap[shape] = (ready[0], sig, ref(w), ref(scales), ref(biases), gs, bits, mode, x.dtype)
                            flat = x.reshape(ready[0], -1)
                            product = (route.call("", flat, w, scales, biases, gs, bits) if prepared is None else
                                       matmul.lane_qmm(flat, w, scales, biases, gs, bits, prepared = prepared))
                            return product.reshape(*x.shape[:-1], -1)
    verdicts = _packing_cache(_NAX_QMM_VERIFIED)
    low, high = rows or module._unsloth_nax_qmm_rows
    if not isinstance(x, mx.array) or x.ndim < 2 or not x.shape[-1] or not low <= x.size // x.shape[-1] <= high:
        return None
    if module.training or not _verify_bindings_intact(bindings):
        return None
    K = x.shape[-1]
    M = x.size // K
    group_size, bits = module.group_size, module.bits
    if tile is not None:
        N, width = module.logical_shape
        if K != width or not route.call("_supported", N, K, group_size, bits, module.mode):
            return None
        signature = module._lane_signature(x.dtype)
    else:
        w, scales, biases = module.get("weight"), module.get("scales"), module.get("biases")
        if not all(isinstance(a, mx.array) for a in (w, scales, biases)):
            return None
        N = w.shape[0]
        if (not route.call("_supported", N, K, group_size, bits, module.mode)
                or x.dtype not in (mx.bfloat16, mx.float16) or not x.dtype == scales.dtype == biases.dtype
                or w.dtype != mx.uint32 or w.shape != (N, K * bits // 32)
                or scales.shape != (N, K // group_size) or biases.shape != scales.shape):
            return None
        signature = (x.dtype, w.dtype, w.shape, scales.dtype, scales.shape, biases.dtype, biases.shape,
                     group_size, bits, module.mode)
    # Every kernel variant a call can select is checked on its own first use; a ragged row count
    # selects the bounds-checked one.
    tiled = tile is not None
    key = _small_m_runtime_key(route, M, N, K, group_size, bits, x.dtype, tiled)
    verified = verdicts.get(key)
    if verified is False:
        return None
    flat = x.reshape(M, K)
    routed = (route.call("", flat, w, scales, biases, group_size, bits) if not tiled else
              repack.repacked_small_m_qmm(flat, tile, group_size, bits))
    if routed is None:
        return None
    if verified is None:
        def prepare():
            _staged_ready()
            mx.eval(*((flat, tile) if tiled else (flat, w, scales, biases)))
            return True

        try:
            if _first_use(prepare) is None:
                return None
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            return None
        try:
            if tile is None:
                verified = _settled(_nax_qmm_matches_native(flat, w, scales, biases, group_size, bits, routed, route.code_offset))
            else:
                verified = _settled(_nax_qmm_matches_native(flat, None, None, None, group_size, bits, routed,
                                                            route.code_offset, tile))
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            if not str(error).startswith(_FAILED_BUILD):
                return None  # inside a function transformation, which cannot evaluate; checked later
            # MLX keeps no failed build, so every later call would compile it again.
            _FIRST_USE_WORK[0] += 1   # the failed compile was this call's one-off cost
            logger.warning("the %s small-row quantized matmul does not build for N=%d K=%d %d-bit group %d %s; "
                           "the native call stays in use", route.label, N, K, bits, group_size, x.dtype)
            verdicts[key] = False
            return None
        if verified and not any(v for k, v in verdicts.items() if k[0] == route.tag):
            logger.info("small-batch quantized projections now run on the %s kernel; "
                        "%s=0 keeps the native call", route.label, route.switch)
        verdicts[key] = verified
        if not verified:
            logger.warning("the %s small-row quantized matmul disagrees with the native one for "
                           "N=%d K=%d %d-bit group %d %s; the native call stays in use", route.label, N, K, bits,
                           group_size, x.dtype)
    if not verified:
        return None
    entry = (M, signature) if tiled else (M, signature, ref(w), ref(scales), ref(biases), group_size, bits, module.mode,
                                          x.dtype, N, K)
    module.__dict__.setdefault(f"_unsloth_{route.state}_ready", {})[
        _lane_ready_key(module, x) if route is _LANE_QMM_ROUTE else x.shape] = entry
    return routed.reshape(*x.shape[:-1], N)


def _nax_qmm_eligible(supported, K, dtype, w, scales, biases, group_size, bits, mode):
    return (all(isinstance(a, mx.array) for a in (w, scales, biases))
            and supported(w.shape[-2], K, group_size, bits, mode)
            and dtype in (mx.bfloat16, mx.float16) and dtype == scales.dtype == biases.dtype
            and w.dtype == mx.uint32 and w.shape[-1] == K * bits // 32
            and scales.shape == (*w.shape[:-1], K // group_size) and biases.shape == scales.shape)


def _nax_int8_quantized_sample(x, group_size, bits):
    M, K = x.shape
    rows = mx.array(sorted({round(i * (M - 1) / 31) for i in range(32)}))
    codes, step, *_ = nax._int8_quantize_activations(x[rows], group_size, bits)
    span = nax._int8_qmm_activation_group(group_size)
    if bits == 4:   # stored in the kernel's nibble order
        codes = codes.reshape(-1, K // 16, 2, 2, 4).swapaxes(-1, -2).reshape(-1, K)
    x32 = x[rows].astype(mx.float32)
    rounded = (codes.reshape(-1, K // span, span) * step.T[..., None]).reshape(-1, K)
    finite = mx.isfinite(step.T)[..., None]
    error = mx.abs(rounded - x32).reshape(-1, K // span, span)
    quant_ok = mx.all(~finite | (error <= step.T[..., None] * (0.5 + 2.0 ** -12)))
    return rows, rounded, mx.abs(rounded), quant_ok


def _nax_int8_qmm_agree_expr(x_dtype, rows, rounded, abs_rounded, w, scales, biases, group_size, bits, routed, indices = None):
    K = rounded.shape[-1]
    if indices is None:
        product = lambda a, s, b: mx.quantized_matmul(a, w, s, b, transpose = True, group_size = group_size,
                                                      bits = bits)
    else:
        picked = indices[rows]
        product = lambda a, s, b: mx.gather_qmm(a[:, None], w, s, b, rhs_indices = picked, transpose = True,
                                                group_size = group_size, bits = bits)[:, 0]
    scales32, biases32 = scales.astype(mx.float32), biases.astype(mx.float32)
    reference = product(rounded, scales32, biases32)
    magnitude = product(abs_rounded, mx.abs(scales32), mx.abs(biases32))
    got = routed[rows].astype(mx.float32)
    bound = mx.finfo(x_dtype).eps * mx.abs(reference) + K * 2.0 ** -22 * magnitude
    if bits == 8:   # centred codes against b + 128 * s cancel only to rounding, even where stock gives exactly 0
        bound += 2.0 ** -15 * product(abs_rounded, mx.abs(scales32), mx.abs(biases32) + 256 * mx.abs(scales32))
    return mx.all((mx.abs(got - reference) <= bound) | (mx.isnan(got) & mx.isnan(reference)))


def _nax_int8_qmm_matches_native(x, w, scales, biases, group_size, bits, routed, indices):
    """Whether rows spread over the call quantize to x within half a code step and the kernel matches
    stock's fp32 product of those rounded rows."""
    rows, rounded, abs_rounded, quant_ok = _nax_int8_quantized_sample(x, group_size, bits)
    if not quant_ok.item():
        return False
    return bool(_nax_int8_qmm_agree_expr(x.dtype, rows, rounded, abs_rounded, w, scales, biases,
                                         group_size, bits, routed, indices).item())


def _checked_int8_result(result, *, checks = None):
    if result is not None:
        value, valid = result
        if checks is not None:
            checks.append(valid)
            return value
        pending = _INT8_PREFILL_CHECKS.get()
        try:
            if isinstance(pending, list):
                mx.async_eval(valid)
                pending.append(valid)
                return value
            if pending is not False and _int8_checks_pass((valid,)):
                return value
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)


def _int8_checks_pass(checks):
    mx.eval(checks)
    return all(np.asarray(valid).all() for status in checks for valid in status)


def _nax_verified_int8_qmm(key, flat, w, scales, biases, group_size, bits, indices = None, token_rows = None,
                           owner = None):
    """With a packed `owner`, its tile, which conversion verified gives the stock kernel's bits, replaces the weight."""
    if _INT8_PREFILL_CHECKS.get() is False or _ONE_TOKEN_FORWARD.get():
        return None
    verdicts = _packing_cache(_NAX_INT8_QMM_VERIFIED)
    verified = verdicts.get(key)
    if owner is None and verified is False:
        return None
    pending = _INT8_PREFILL_CHECKS.get()
    deferred = len(pending) if isinstance(pending, list) else None
    if owner is not None:
        if not repack.repacked_int8_ready(owner):
            return None
        ready = vars(owner).get("_unsloth_repacked_int8_ready")
        bounded = ready is not None and ready[1]
        routed = repack.repacked_prefill_qmm("int8", group_size, bits = bits, check_finite = not bounded,
                                          bounded = bounded)(flat, owner.repacked)
        if ready is not None:
            return routed
    elif indices is None:
        routed = nax.int8_qmm(flat, w, scales, biases, bits, fallback = False)
    else:
        routed = nax.int8_gather_qmm(flat, w, scales, biases, indices, bits, token_rows, fallback = False)
    if routed is None:
        return None
    if verified is None:
        rows = flat if token_rows is None else flat[token_rows]
        if owner is not None:
            w, scales, biases = owner.borrow()
        _staged_ready()
        try:
            # An activation the int8 kernel cannot represent says nothing about the kernel.
            if deferred is not None and len(pending) > deferred and not _int8_checks_pass(pending[deferred:]):
                del pending[deferred:]
                return None
            verified = _settled(_nax_int8_qmm_matches_native(rows, w, scales, biases, group_size, bits, routed,
                                                             indices))
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            return None  # inside a function transformation, which cannot evaluate; checked later
        if verified and not any(verdicts.values()):
            logger.info("prefill projections now run with int8 activations on the NAX kernel")
        verdicts[key] = verified
        if not verified:
            logger.warning("the int8-activation NAX kernel disagrees with the native quantized matmul "
                           "for %s; the native call stays in use", key)
    return routed if verified else None


def _nax_int8_prefill_dense(module, x, bindings):
    """The int8-activation kernel's result for this dense call, or None when it takes the native call."""
    low = getattr(module, "_unsloth_nax_int8_prefill_rows", 0)
    if not low or not isinstance(x, mx.array) or x.ndim < 2 or not x.shape[-1] or x.size // x.shape[-1] < low:
        return None
    if module.training or not _bindings_intact(bindings):
        return None
    owner = module if isinstance(module, repack.RepackedLinear) else None
    if owner is not None:
        N, K = module.logical_shape
        if (not repack.repacked_int8_ready(owner)
                or not nax.int8_qmm_supported(N, K, module.group_size, module.bits, module.mode) or K != x.shape[-1]
                or x.dtype not in _HALF or x.dtype != module.dtype):
            return None
        w = scales = biases = None
    else:
        w, scales, biases = module.get("weight"), module.get("scales"), module.get("biases")
        if (not _nax_qmm_eligible(nax.int8_qmm_supported, x.shape[-1], x.dtype, w, scales, biases, module.group_size,
                                  module.bits, module.mode)
                or w.ndim != 2):
            return None
        N, K = w.shape[0], x.shape[-1]
    routed = _nax_verified_int8_qmm(("dense", N, K, module.group_size, module.bits, x.dtype), x.reshape(-1, K),
                                    w, scales, biases, module.group_size, module.bits, owner = owner)
    return None if routed is None else routed.reshape(*x.shape[:-1], N)


class _NaxOwner:
    """Shared by a routed switch projection and the tables copied from it; their routes run while a scope holds it."""
    __slots__ = ("live", "holders")

    def __init__(self):
        self.live, self.holders = True, 0


def _nax_held(module):
    token = module.__dict__.get("_unsloth_nax_owner")
    return token is not None and token.live


def _nax_gather_rows(owner, flag, x, w, indices, sorted_indices, bindings, token_rows):
    """The sorted rows of a gathered call that the NAX route `flag` enables on `owner` may take, or 0."""
    if not sorted_indices or not isinstance(x, mx.array) or x.ndim != 3 or x.shape[1] != 1:
        return 0
    if not getattr(owner, flag, False) or owner.training or not _nax_held(owner):
        return 0
    if bindings is not None and not _bindings_intact(bindings):
        return 0
    T = x.shape[0] if token_rows is None else token_rows.shape[0]
    if (not isinstance(indices, mx.array) or indices.shape != (T,)
            or indices.dtype not in (mx.uint32, mx.int32) or not isinstance(w, mx.array) or w.ndim != 3):
        return 0
    return T


def _nax_int8_prefill_gather(owner, x, w, scales, biases, indices, sorted_indices, group_size, bits, mode, bindings,
                     token_rows = None):
    """The gathered int8 kernel's result for x of shape [T, 1, K] sorted by expert, or None for the
    native call. `owner` enabled the route; `w` may pack several projections. With `token_rows`, x
    holds one row per token and sorted row i is `x[token_rows[i]]`."""
    T = _nax_gather_rows(owner, "_unsloth_nax_int8_prefill", x, w, indices, sorted_indices, bindings, token_rows)
    if not T or not _nax_qmm_eligible(nax.int8_qmm_supported, x.shape[-1], x.dtype, w, scales, biases, group_size,
                                      bits, mode):
        return None
    (E, N, _), K = w.shape, x.shape[-1]
    low = nax.int8_prefill_expert_min_rows(E, bits, token_rows is not None)
    if not low or T < low:
        return None
    routed = _nax_verified_int8_qmm(("gather", E, N, K, group_size, bits, x.dtype, token_rows is not None),
                                    x.reshape(-1, K), w, scales, biases, group_size, bits, indices, token_rows)
    return None if routed is None else routed.reshape(T, 1, N)


def _nax_sorted_gather(owner, x, w, scales, biases, indices, sorted_indices, group_size, bits, mode, bindings,
                       token_rows = None):
    """The sorted gather kernel's result, or None for the native call."""
    T = _nax_gather_rows(owner, "_unsloth_nax_sorted_gather", x, w, indices, sorted_indices, bindings, token_rows)
    if not T or not _nax_qmm_eligible(nax.sorted_gather_qmm_supported, x.shape[-1], x.dtype, w, scales, biases,
                                      group_size, bits, mode):
        return None
    (E, N, _), K = w.shape, x.shape[-1]
    low, high = nax.sorted_gather_row_range(E, bits)
    if not low <= T <= high or (token_rows is not None and token_rows.dtype not in (mx.uint32, mx.int32)):
        return None
    key = (E, N, K, group_size, bits, x.dtype, token_rows is not None)
    verified = _NAX_SORTED_GATHER_VERIFIED.get(key)
    if verified is False:
        return None
    routed = nax.sorted_gather_qmm(x.reshape(-1, K), w, scales, biases, indices, bits, token_rows).reshape(T, 1, N)
    if verified is None:
        _staged_ready()
        try:
            native = mx.gather_qmm(x if token_rows is None else x[token_rows], w, scales, biases, rhs_indices = indices,
                                   transpose = True, group_size = group_size, bits = bits, sorted_indices = True)
            verified = _settled(mx.array_equal(routed.view(mx.uint16), native.view(mx.uint16)).item())
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            return None  # inside a function transformation, which cannot evaluate; checked later
        if verified and not any(_NAX_SORTED_GATHER_VERIFIED.values()):
            logger.info("sorted routed-expert projections now run on the NAX gather kernel; "
                        "UNSLOTH_MLX_NAX_SORTED_GATHER=0 keeps the native call")
        _NAX_SORTED_GATHER_VERIFIED[key] = verified
        if not verified:
            logger.warning("the NAX sorted gather kernel does not reproduce the native one for %s; "
                           "the native call stays in use", key)
    return routed if verified else None


def _nax_sorted_gather_route(module):
    w, scales, biases = module.get("weight"), module.get("scales"), module.get("biases")
    if not isinstance(w, mx.array) or w.ndim != 3:
        return False
    low, high = nax.sorted_gather_row_range(w.shape[0], module.bits)
    return low <= high and _nax_qmm_eligible(
        nax.sorted_gather_qmm_supported, w.shape[-1] * 32 // module.bits, getattr(scales, "dtype", None), w, scales,
        biases, module.group_size, module.bits, module.mode)


# Keyed by the current methods: a transient wrapper, such as the training patches', misses only
# while it is installed. Fallbacks read the base method at call time so a later one is honored.
@functools.cache
def _nax_qmm_classes(route, *cache_key):
    bindings = _resolved_bindings(_NAX_QMM_CONTRACT)
    if bindings is None:
        return {}

    # Calls no route takes (including a route's stock rows) skip the checks.
    def declined(self, x):
        if type(x) is not mx.array:
            return False
        n = x.size
        if (n < self._unsloth_nax_qmm_floor or self._unsloth_nax_qmm_ceiling < n < self._unsloth_nax_qmm_next
                or getattr(self, "_unsloth_nax_qmm_stock_low", 0) <= n <= getattr(self, "_unsloth_nax_qmm_stock_high", -1)):
            return True
        if route.takes_blocks or n > self._unsloth_nax_qmm_ceiling:
            return False
        shape = x.shape
        return len(shape) > 2 and shape[-2] * shape[-1] == n

    def linear(self, x):
        if declined(self, x):
            return self._native(x) if isinstance(self, repack.RepackedLinear) else nn.QuantizedLinear.__call__(self, x)
        routed = _nax_small_m_qmm(self, x, bindings)
        if routed is None:
            routed = _nax_int8_prefill_dense(self, x, bindings)
        if routed is None:
            routed = _dense_prefill_in_scope(self, x)
        if routed is None:
            return self._native(x) if isinstance(self, repack.RepackedLinear) else nn.QuantizedLinear.__call__(self, x)
        return routed + self["bias"] if "bias" in self else routed

    def as_linear(self, x):
        if declined(self, x):
            return nn.QuantizedEmbedding.as_linear(self, x)
        routed = _nax_small_m_qmm(self, x, bindings)
        return nn.QuantizedEmbedding.as_linear(self, x) if routed is None else routed

    _ONE_ROW_STOCK_CALLS.update((linear, as_linear))   # the small-row routes start at two rows
    return {
        base: type(f"_{route.tag}SmallM{base.__name__}", (base,),
                   {name: method, "_unsloth_nax_qmm_native": base, "_unsloth_nax_qmm_route": route,
                    "_unsloth_nax_qmm_floor": 0, "_unsloth_nax_qmm_ceiling": 0, "_unsloth_nax_qmm_next": 0,
                    "_unsloth_nax_qmm_stock_low": 0, "_unsloth_nax_qmm_stock_high": -1,
                    "_unsloth_nax_int8_prefill_rows": 0})
        for base, name, method in ((nn.QuantizedLinear, "__call__", linear),
                                   (nn.QuantizedEmbedding, "as_linear", as_linear))
    }


_NAX_SWITCH_CONTRACT = {path: {"QuantizedSwitchLinear.__call__": _QUANTIZED_SWITCH_CALLS}
                        for path in ("mlx_lm.models.switch_layers", "mlx_vlm.models.switch_layers")}


@functools.cache
def _nax_switch_class(base, call, path):
    bindings = _resolved_bindings({path: _NAX_SWITCH_CONTRACT[path]})
    if bindings is None:
        return None

    def switch(self, x, indices, sorted_indices = False):
        call = (self, x, self.get("weight"), self.get("scales"), self.get("biases"), indices, sorted_indices,
                self.group_size, self.bits, self.mode, bindings)
        routed = _nax_int8_prefill_gather(*call)
        if routed is None:
            routed = _nax_sorted_gather(*call)
        if routed is None:
            return base.__call__(self, x, indices, sorted_indices = sorted_indices)
        return routed + mx.expand_dims(self["bias"][indices], -2) if "bias" in self else routed

    return type(f"_NaxGather{base.__name__}", (base,), {"__call__": switch, "_unsloth_nax_qmm_native": base})


def _nax_switch_classes():
    classes = {}
    for path in _NAX_SWITCH_CONTRACT:
        base = getattr(sys.modules.get(path), "QuantizedSwitchLinear", None)
        if isinstance(base, type) and base not in classes:
            swapped = _nax_switch_class(base, base.__call__, path)
            if swapped is not None:
                classes[base] = swapped
                slot = offload.slot_class(base)
                classes[slot] = _nax_slot_class(slot, swapped)
    return classes


@functools.cache
def _nax_slot_class(slot, swapped):
    # Offloaded experts' slot projections: the offload rule for sorted calls applies before the routes see them.
    return type(f"_NaxGather{slot.__name__}", (offload.slot_class(swapped),), {"_unsloth_nax_qmm_native": slot})


def _nax_modules(model, modules):
    """`_fusion_modules`, plus the expert projections offloaded experts run outside the module tree."""
    for path, module in _fusion_modules(model, modules):
        yield path, module
        if isinstance(module, offload.OffloadSwitchGLU):
            yield from ((path, projection) for projection in module.projections())


def _nax_restore(module):
    native = getattr(type(module), "_unsloth_nax_qmm_native", None)
    if native is not None:
        module.__class__ = native
    for name in ("_unsloth_nax_qmm_scopes", "_unsloth_nax_qmm_floor", "_unsloth_nax_qmm_ceiling",
                 "_unsloth_nax_qmm_next", "_unsloth_nax_qmm_stock_low", "_unsloth_nax_qmm_stock_high",
                 "_unsloth_nax_int8_prefill_rows",
                 "_unsloth_nax_int8_prefill", "_unsloth_nax_sorted_gather", "_unsloth_nax_qmm_ready",
                 "_unsloth_nax_owner"):
        module.__dict__.pop(name, None)
    if vars(module).pop("_unsloth_repacked_nax_call", None) is not None:
        for name in ("_unsloth_nax_qmm_rows", "_unsloth_nax_qmm_route"):
            vars(module).pop(name, None)
    module.pop("_unsloth_nax_qmm_rows", None)   # a tuple is stored in the module mapping
    if isinstance(module, repack.RepackedLinear):
        with repack.publication_lock:
            if isinstance(module, repack.RepackedLinear):
                module._publish_serving()


def _nax_qmm_shape(module, route):
    """The `(N, K)` of this module's weight when the route's kernel covers it, else None."""
    if repack._live and isinstance(module, repack.RepackedLinear):
        # Not the storage lock: callers hold the publication lock, and a cast takes the storage lock first.
        with repack.publication_lock:
            if isinstance(module, repack.RepackedLinear):
                N, K = module.logical_shape
                return (N, K) if not module.training and route.call("_supported", N, K, module.group_size, module.bits, module.mode) else None
    weight = module.get("weight")
    if module.training or not isinstance(weight, mx.array) or weight.ndim != 2 or module.get("biases") is None:
        return None
    N, K = weight.shape[0], weight.shape[1] * 32 // module.bits
    return (N, K) if route.call("_supported", N, K, module.group_size, module.bits, module.mode) else None


def _nax_qmm_row_range(module, route):
    """The rows at which this module's calls take the route's kernel, or None when none ever would."""
    shape = _nax_qmm_shape(module, route)
    if shape is None:
        return None
    low, high = route.call("_row_range", *shape, module.group_size, module.bits)
    return (low, high) if low <= high else None


def _nax_int8_prefill_packed(model):
    """Ids of the gate and up projections packed now or by a `fused_moe_gate_up` entered later."""
    specs = _moe_switch_specs()
    packed = set()
    for _, module in model.named_modules() if hasattr(model, "named_modules") else ():
        pack = _moe_gate_up_pack(module)
        if isinstance(pack, _PackedMoEGateUp) and type(module) in _MOE_GATE_UP_CLASSES.values():
            packed.update((id(pack.gate), id(pack.up)))
        elif type(module) in specs and _moe_gate_up_packable(module, specs[type(module)][0]):
            packed.update((id(module.gate_proj), id(module.up_proj)))
    return packed


def _nax_int8_prefill_route(module, classes, switches, packed_experts):
    """The fewest rows at which a quantized linear takes the int8 route, True for a routed-expert
    projection whose calls it can take (their rows are checked per call), or 0."""
    with repack.read_repacked(module) as owner:
        if owner is not None:
            N, K = owner.logical_shape
            if (owner.dtype in _HALF and nn.QuantizedLinear in classes and repack.repacked_int8_ready(owner)
                    and nax.int8_qmm_supported(N, K, owner.group_size, owner.bits, owner.mode)):
                return nax.int8_prefill_min_rows(N, K)
            return 0
    base = _native_type(module)
    dense = base is nn.QuantizedLinear and base in classes
    if not (dense or base in switches):
        return 0
    w, scales, biases = module.get("weight"), module.get("scales"), module.get("biases")
    if not isinstance(w, mx.array) or w.ndim != (2 if dense else 3):
        return 0
    N, K = w.shape[-2], w.shape[-1] * 32 // module.bits
    dtype = getattr(scales, "dtype", None)
    if not _nax_qmm_eligible(nax.int8_qmm_supported, K, dtype, w, scales, biases, module.group_size, module.bits,
                             module.mode):
        return 0
    if dense:
        return nax.int8_prefill_min_rows(N, K)
    E, bits = w.shape[0], module.bits
    return bool(nax.int8_prefill_expert_min_rows(E, bits)
                or id(module) in packed_experts and nax.int8_prefill_expert_min_rows(E, bits, True))


class Int8PrefillStatus(NamedTuple):
    available: bool
    # "", nax_unavailable, distributed, not_downloaded, no_eligible_projections or probe_failed
    reason: str
    projections: int   # linears and routed-expert projections the int8 route can take; approximate before load

    def __bool__(self):
        return self.available


def int8_prefill_available(model):
    """Whether `int8_prefill=True` can route any of `model`'s projections to int8 activations
    when it generates here through `generation_mode`.

    Checks the device, the model's quantization and shapes, then, once per macOS build and MLX
    version, that the kernels pass their numerical probe. It ignores `UNSLOTH_MLX_INT8_PREFILL` and training
    mode, and leaves the model unchanged.
    """
    if not nax.nax_available():
        return Int8PrefillStatus(False, "nax_unavailable", 0)
    if getattr(model, "_unsloth_mlx_distributed_parallel_mode", None):
        return Int8PrefillStatus(False, "distributed", 0)
    classes = _nax_qmm_classes(_NAX_QMM_ROUTE, nn.QuantizedLinear.__call__, nn.QuantizedEmbedding.as_linear)
    switches, packed = _nax_switch_classes(), _nax_int8_prefill_packed(model)
    modules = {id(module): module for _, module in _nax_modules(model, None)}
    return _int8_prefill_status(sum(bool(_nax_int8_prefill_route(module, classes, switches, packed))
                                    for module in modules.values()))


def _module_path(name):
    name = name.removeprefix("language_model.")
    return "model." + name[len("model.language_model."):] if name.startswith("model.language_model.") else name


def _layer_quantization(quantization):
    paths = {}
    for key, value in quantization.items():
        if isinstance(value, (dict, bool)):
            paths.setdefault(_module_path(key), value)
    return lambda prefix: quantization[prefix] if prefix in quantization else paths.get(_module_path(prefix), quantization)


def int8_prefill_checkpoint_available(model_dir):
    """`int8_prefill_available` for the directory of a downloaded MLX checkpoint, judged from its
    config.json and safetensors headers without loading it: reason "not_downloaded" when either is
    missing. Headers cannot tell an embedding from a linear, and an expert projection counts when
    either its packed or its other calls can route, so `projections` is approximate."""
    if not nax.nax_available():
        return Int8PrefillStatus(False, "nax_unavailable", 0)
    model_dir = Path(model_dir)
    shards = list(model_dir.glob("*.safetensors"))
    if not (model_dir / "config.json").is_file() or not shards:
        return Int8PrefillStatus(False, "not_downloaded", 0)
    quantization = json.loads((model_dir / "config.json").read_text()).get("quantization") or {}
    layer_quantization = _layer_quantization(quantization)
    tensors = {}
    for shard in shards:
        with open(shard, "rb") as file:
            tensors.update(json.loads(file.read(struct.unpack("<Q", file.read(8))[0])))
    projections = 0
    for name, scales in tensors.items():
        if not name.endswith(".scales"):
            continue
        prefix = name.removesuffix(".scales")
        weight = tensors.get(f"{prefix}.weight")
        layer = layer_quantization(prefix)
        if weight is None or not isinstance(layer, dict) or scales["dtype"] not in ("BF16", "F16"):
            continue
        bits, shape = layer.get("bits", 4), weight["shape"]
        N, K = shape[-2], shape[-1] * 32 // bits
        if not nax.int8_qmm_supported(N, K, layer.get("group_size", 64), bits, layer.get("mode", "affine")):
            continue
        if len(shape) == 2:
            projections += bool(nax.int8_prefill_min_rows(N, K))
        else:
            projections += bool(nax.int8_prefill_expert_min_rows(shape[0], bits)
                                or nax.int8_prefill_expert_min_rows(shape[0], bits, True))
    return _int8_prefill_status(projections)


def _int8_prefill_status(projections):
    if not projections:
        return Int8PrefillStatus(False, "no_eligible_projections", 0)
    if not nax.kernel_probe_passed(nax.INT8_QMM_PROBE_KEY, nax.__name__, "probe_int8_qmm"):
        return Int8PrefillStatus(False, "probe_failed", projections)
    return Int8PrefillStatus(True, "", projections)


@contextmanager
def nax_quantized_linear(model, int8_prefill = None, *, _modules = None):
    """Run affine quantized projections on unsloth's kernels where measured faster than stock.

    Where stock MLX has no NAX kernels (the GPUs before M5), quantized linears and tied quantized
    embedding heads take 4- and 8-bit small-row kernels of `matmul` at the row counts measured
    faster than stock for their shape; each (shape, quantization, dtype, kernel variant) is checked
    against stock's fp32 arithmetic at first use. Single rows, training and other quantizations
    keep the native call. `UNSLOTH_MLX_SIMD_QMM=0` turns that route off.

    `int8_prefill=True`, or `UNSLOTH_MLX_INT8_PREFILL=1` when it is None, also runs affine 2- to
    8-bit linears and routed experts with int8 activations: faster, but lossy enough to raise the
    loss of precision-sensitive checkpoints. Linears route from 17 rows, so wider speculative verification
    also runs int8; unsloth's batch generation loops keep their one-token-per-sequence forwards, decoding steps
    among them, off it. The outermost scope
    decides; `int8_prefill_available(model)` says whether it takes effect here.

    Sorted routed-expert projections run on a NAX gather kernel that reproduces `mx.gather_qmm`
    bit for bit where it is measured faster; `UNSLOTH_MLX_NAX_SORTED_GATHER=0` turns it off.
    """
    changed, held, owners, released, tracked = [], {}, [], set(), hasattr(model, "__dict__")
    checks_token = None
    try:
        with _NAX_QMM_LOCK:
            depth, outer = getattr(model, "__dict__", {}).get("_unsloth_nax_int8_prefill_scope", (0, None))
            if outer is not None:
                int8_prefill = outer
            elif int8_prefill is None:
                int8_prefill = os.environ.get("UNSLOTH_MLX_INT8_PREFILL", "0") == "1"
            if tracked:
                model.__dict__["_unsloth_nax_int8_prefill_scope"] = (depth + 1, bool(int8_prefill))
            route = _small_row_route()
            small_m = (route is not None and route.kernel is not None and os.environ.get(route.switch, "1") != "0"
                       and nax.gap_open(route.gap))
            int8_prefill = bool(int8_prefill) and route is _NAX_QMM_ROUTE
            sorted_gather = (route is _NAX_QMM_ROUTE and os.environ.get("UNSLOTH_MLX_NAX_SORTED_GATHER", "1") != "0"
                             and nax.gap_open("sorted_gather_qmm"))
            if ((small_m or int8_prefill or sorted_gather)
                    and not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None)):
                classes = _nax_qmm_classes(route, nn.QuantizedLinear.__call__, nn.QuantizedEmbedding.as_linear)
                switches = _nax_switch_classes() if int8_prefill or sorted_gather else {}
                packed_experts = _nax_int8_prefill_packed(model) if int8_prefill else set()
                nested, fresh, seen = [], [], set()
                for _, module in _nax_modules(model, _modules):
                    if id(module) in seen:   # named_modules() yields a shared module once per path
                        continue
                    seen.add(id(module))
                    base = type(module)
                    # A routed copy whose owner is gone (outlived its scopes, or copied as they exited) starts afresh.
                    if base in switches.values() and not _nax_held(module):
                        _nax_restore(module)
                        base = type(module)
                    if base is offload.OffloadSwitchGLU:
                        owners.append(module)
                    if base in classes.values() or base in switches.values() or vars(module).get("_unsloth_repacked_nax_call"):
                        if getattr(module, "_unsloth_nax_qmm_scopes", 0) or "_unsloth_nax_owner" in vars(module):
                            nested.append(module)
                    elif base in classes or (isinstance(module, repack.RepackedLinear) and nn.QuantizedLinear in classes
                                             and not vars(module).get("_unsloth_dense_qmm_scopes")
                                             and not vars(module).get("_unsloth_lane_qmm")):
                        rows = _nax_qmm_row_range(module, route) if small_m else None
                        int8_prefill_rows = (int8_prefill and not module.training
                                     and _nax_int8_prefill_route(module, classes, switches, packed_experts))
                        if rows is not None or int8_prefill_rows:
                            fresh.append((module, rows, int8_prefill_rows, False))
                    elif base in switches and not module.training:
                        int8 = bool(int8_prefill and _nax_int8_prefill_route(module, classes, switches, packed_experts))
                        gather = sorted_gather and _nax_sorted_gather_route(module)
                        if int8 or gather:
                            fresh.append((module, None, int8, gather))
                if any(rows is not None for _, rows, _, _ in fresh) and not nax.kernel_probe_passed(
                        getattr(route.module, route.probe[0]), route.module.__name__, route.probe[1],
                        _small_row_route):
                    fresh = [(module, None, int8, gather) for module, _, int8, gather in fresh]
                if any(int8 for _, _, int8, _ in fresh) and not nax.kernel_probe_passed(
                        nax.INT8_QMM_PROBE_KEY, nax.__name__, "probe_int8_qmm"):
                    fresh = [(module, rows, 0, gather) for module, rows, _, gather in fresh]
                if any(gather for *_, gather in fresh) and not nax.kernel_probe_passed(
                        nax.SORTED_GATHER_PROBE_KEY, nax.__name__, "probe_sorted_gather_qmm"):
                    fresh = [(module, rows, int8, False) for module, rows, int8, _ in fresh]
                fresh = [entry for entry in fresh if entry[1] is not None or entry[2] or entry[3]]
                tiled = any(rows is not None for _, rows, _, _ in fresh) and _tiled_prefill_enabled()
                for module, rows, int8_prefill_rows, gather in fresh:
                    if type(module) in switches:
                        module._unsloth_nax_owner = _NaxOwner()   # inherited by the tables copied from it
                        # Cleared as well as set: a table copied mid-swap on another thread may carry stale flags.
                        for flag, on in (("_unsloth_nax_int8_prefill", int8_prefill_rows),
                                         ("_unsloth_nax_sorted_gather", gather)):
                            if on:
                                module.__dict__[flag] = True
                            else:
                                module.__dict__.pop(flag, None)
                        module.__class__ = switches[type(module)]
                        continue
                    with repack.publication_lock:
                        limits = (0, -1) if rows is None else rows
                        if isinstance(module, repack.RepackedLinear):
                            vars(module)["_unsloth_nax_qmm_rows"] = limits
                            vars(module)["_unsloth_nax_qmm_route"] = route
                            vars(module)["_unsloth_repacked_nax_call"] = classes[nn.QuantizedLinear].__call__
                            K = module.logical_shape[1]
                        else:
                            module._unsloth_nax_qmm_rows = limits
                            K = module["weight"].shape[-1] * 32 // module.bits
                        prefill = _TILED_QMM_MIN_ROWS if tiled else _DENSE_QMM_MIN_ROWS
                        after = min(row for row in (prefill, int8_prefill_rows) if row)
                        module._unsloth_nax_qmm_floor = min(after, rows[0] if rows else after) * K
                        module._unsloth_nax_qmm_ceiling = (rows[1] if rows else -1) * K
                        module._unsloth_nax_qmm_next = after * K
                        if rows is not None and route.stock_rows:
                            module._unsloth_nax_qmm_stock_low, module._unsloth_nax_qmm_stock_high = (
                                row * K for row in getattr(route.module, route.stock_rows))
                        if int8_prefill_rows:
                            module._unsloth_nax_int8_prefill_rows = int8_prefill_rows
                        if type(module) in classes:
                            module.__class__ = classes[type(module)]
                        elif isinstance(module, repack.RepackedLinear):
                            module._publish_serving()
                for module in nested + [entry[0] for entry in fresh]:
                    token = module.__dict__.get("_unsloth_nax_owner")
                    if token is not None:
                        token.holders += token not in held
                        held.setdefault(token, []).append(module)
                        continue
                    module._unsloth_nax_qmm_scopes = getattr(module, "_unsloth_nax_qmm_scopes", 0) + 1
                    changed.append(module)
        if (_INT8_PREFILL_CHECKS.get() is None and int8_prefill
                and (any(getattr(module, "_unsloth_nax_int8_prefill_rows", 0) for module in changed)
                     or any(vars(module).get("_unsloth_nax_int8_prefill") for modules in held.values() for module in modules))):
            checks_token = _INT8_PREFILL_CHECKS.set(True)
        yield model
    finally:
        if checks_token is not None:
            _INT8_PREFILL_CHECKS.reset(checks_token)
        with _NAX_QMM_LOCK:
            if tracked:
                depth, decision = model.__dict__.pop("_unsloth_nax_int8_prefill_scope")
                if depth > 1:
                    model.__dict__["_unsloth_nax_int8_prefill_scope"] = (depth - 1, decision)
            for module in reversed(changed):
                scopes = getattr(module, "_unsloth_nax_qmm_scopes", 0)
                if scopes > 1:
                    module._unsloth_nax_qmm_scopes = scopes - 1
                    continue
                _nax_restore(module)
            for token, modules in held.items():
                token.holders -= 1
                if not token.holders:
                    token.live = False
                    released.add(token)
                    for module in modules:
                        _nax_restore(module)
            for owner in owners:
                for projection in owner.projections():
                    if projection.__dict__.get("_unsloth_nax_owner") in released:
                        _nax_restore(projection)


_DENSE_QMM_CONTRACT = {"mlx.nn.layers.quantized": {"QuantizedLinear.__call__": "ca5cafb6d038d955"}}
_DENSE_QMM_LOCK = RLock()
_DENSE_QMM_VERIFIED = {}
_DENSE_QMM_MIN_ROWS = 1024
# MLX's quantized and dense matmuls each split the sum over K for small outputs, by different rules,
# and then round differently; at or below this many 16x16 output tiles the comparison would mostly fail.
_DENSE_QMM_MIN_TILES = 4096
# The dequantized weight is a transient the size of the float layer; a vocabulary head would be gigabytes.
_DENSE_QMM_MAX_WEIGHTS = 1 << 28
_DENSE_QMM_DISPATCH_MLX = ("0.32.5",)


def _dense_prefill_serves():
    # Where stock runs its NAX kernels, its staged qmm_t_nax beats dequantizing once.
    return mx.__version__ in _DENSE_QMM_DISPATCH_MLX and not attention._stock_runs_nax()


def _dense_qmm_rows(M, N, K):
    """MLX 0.32.5's row-count decisions past the tile floor (dense steel_matmul_axpby split K, tiles,
    K blocks, row alignment; qmm reads rows only in bounds checks): one comparison per distinct tuple."""
    widest = max(M, N)
    return (K >= 3 * widest, M <= 2048 and N <= 2048, K >= 8192 and K > M + N, N > M, M * N >= 1 << 20,
            2 * widest > K, next((rows for rows in (128, 64, 32) if M % rows == 0), 0))


# Stock's transposed affine qmm (`qmm_t_impl`) at a 64x32x64 tile instead of 32x32x32: every output element
# still sums its 32-wide K steps in the same order, so it reproduces stock's plain qmm bit for bit.
_TILED_QMM_BITS = (2, 3, 4, 5, 6, 8)
_TILED_QMM_GROUP_SIZES = (32, 64, 128)
_TILED_QMM_TILE = {"BM": 64, "BK": 32, "BN": 64}
_TILED_QMM_ARGUMENTS = ("w", "scales", "biases", "x", "y", "Xs", "Ws", "K", "N", "M", "K_eff",
                        "tid", "lid", "simd_gid", "simd_lid")
_TILED_QMM_SOURCE = """
    constexpr int BM = {BM}, BK = {BK}, BN = {BN};
    constexpr int BK_padded = (BK + 16 / sizeof(T));
    threadgroup T Xs[BM * BK_padded];
    threadgroup T Ws[BN * BK_padded];
    qmm_t_impl<{template}>(w, scales, biases, x, y, Xs, Ws, K, N, M, K, threadgroup_position_in_grid,
        thread_index_in_threadgroup, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""
TILED_QMM_PROBE_KEY = "tiled_qmm:" + hashlib.sha256(
    _TILED_QMM_SOURCE.format(template = "", **_TILED_QMM_TILE).encode()).hexdigest()[:12]
# Releases whose quantized matmul dispatch `_tile_shape_loses` keeps clear of split-K and qmv.
_TILED_QMM_DISPATCH_MLX = ("0.32.5",)
# Stock may run qmv up to 32 rows, and fewer rows pad one 64-row tile past stock's 32-row one.
_TILED_QMM_MIN_ROWS = _TILED_QMM_TILE["BM"] // 2 + 1


def _tiled_qmm_source(header):
    """The kernel body calling `header`'s `qmm_t_impl` at the wider tile; None for a signature it does not know."""
    found = re.search(r"template\s*<([^<>]*)>\s*METAL_FUNC void qmm_t_impl\s*\(([^)]*)\)", header)
    if found is None:
        return None
    named = {"T": "T", "group_size": "GS", "bits": "BITS", "aligned_N": "true", "U": "T",
             **{name: name for name in _TILED_QMM_TILE}}
    parameters = [parameter.partition("=")[0].split()[-1] for parameter in found.group(1).split(",")]
    arguments = tuple(re.sub(r"\[\[.*?\]\]", "", argument).split()[-1].lstrip("*&")
                      for argument in found.group(2).split(","))
    if (not set(parameters) <= named.keys() or not {"aligned_N", *_TILED_QMM_TILE} <= set(parameters)
            or arguments != _TILED_QMM_ARGUMENTS):
        return None
    return _TILED_QMM_SOURCE.format(template = ", ".join(named[name] for name in parameters), **_TILED_QMM_TILE)


@functools.cache
def _tiled_qmm_kernel():
    try:
        if not mx.metal.is_available():
            return None
        seen = set()
        _inline("mlx/backend/metal/kernels/utils.h", seen)   # already in metal_kernel's preamble
        header = "".join(_inline(f"mlx/backend/metal/kernels/{name}", seen, None, stop) for name, stop in (
            ("steel/gemm/loader.h", None), ("steel/gemm/mma.h", None), ("quantized.h", "qmm_n_impl")))
        source = _tiled_qmm_source(header)
        return source and mx.fast.metal_kernel(
            name = "unsloth_tiled_qmm", input_names = ["w", "scales", "biases", "x", "K", "N", "M"],
            output_names = ["y"], header = header, source = source)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None


# Stock's qmm_splitk splits K to bring its grid up to about this many threadgroups, enough to fill the GPU.
_QMM_SPLITK_THREADGROUPS = 512


def _tile_shape_loses(M, N):
    """Whether the tile pads more rows than stock's 32-row tiles, or its grid has fewer threadgroups than stock's
    split-K aims for: a quarter of stock's grid leaves the GPU idle between a layer's dependent calls.

    Otherwise stock runs plain qmm: its grid is four times the tile's, and 33+ rows are past its qmv limit."""
    BM, BN = _TILED_QMM_TILE["BM"], _TILED_QMM_TILE["BN"]
    return -(-M // BM) * BM > -(-M // 32) * 32 or (N // BN) * -(-M // BM) < _QMM_SPLITK_THREADGROUPS


def tiled_qmm(x, w, scales, biases, group_size, bits):
    """`quantized_matmul(x, w, scales, biases, transpose=True)` for a 2-D x, as stock's plain qmm computes it."""
    (M, K), N = x.shape, w.shape[0]
    return _tiled_qmm_kernel()(
        inputs = [w, scales, biases, x, _scalar(K), _scalar(N), _scalar(M)],
        template = [("T", x.dtype), ("GS", group_size), ("BITS", bits)],
        grid = (128 * (N // _TILED_QMM_TILE["BN"]), -(-M // _TILED_QMM_TILE["BM"]), 1), threadgroup = (128, 1, 1),
        output_shapes = [(M, N)], output_dtypes = [x.dtype])[0]


@functools.cache
def _differentiable_tiled_qmm(group_size, bits):
    """`tiled_qmm` with stock's vjp (Metal kernels have none); the packed weight gets zeros."""
    def stock(x, w, scales, biases):
        return mx.quantized_matmul(x, w, scales, biases, transpose = True, group_size = group_size, bits = bits)

    @mx.custom_function
    def routed(x, w, scales, biases):
        return tiled_qmm(x, w, scales, biases, group_size, bits)

    @routed.vjp
    def routed_vjp(primals, cotangent, output):
        x, w, scales, biases = primals
        with mx.stream(mx.gpu):   # where the forward ran, as stock's vjp keeps its op's stream
            _, (dx, ds, db) = mx.vjp(lambda x, s, b: stock(x, w, s, b), (x, scales, biases), (cotangent,))
        return dx, mx.zeros_like(w), ds, db

    return routed


def probe_tiled_qmm():
    """Subprocess probe: bit-identical to stock at each bit width and group size, ragged and full row tiles."""
    for dtype, bits, group_size in itertools.product((mx.bfloat16, mx.float16), _TILED_QMM_BITS,
                                                     _TILED_QMM_GROUP_SIZES):
        w = mx.random.normal((4096, 512), key = mx.random.key(group_size)) * 0.05
        w, scales, biases = mx.quantize(w.astype(dtype), group_size = group_size, bits = bits)
        for M in (100, 256):
            x = mx.random.normal((M, 512), key = mx.random.key(M)).astype(dtype)
            native = mx.quantized_matmul(x, w, scales, biases, transpose = True, group_size = group_size, bits = bits)
            got = tiled_qmm(x, w, scales, biases, group_size, bits)
            assert mx.array_equal(got.view(mx.uint16), native.view(mx.uint16)).item(), (dtype, bits, group_size, M)


def _tiled_prefill_enabled():
    """Whether the tile serves here: on, stock runs no NAX kernels, and its kernel built and passed its probe."""
    # It runs inside the dense prefill scope, so that scope's opt-out turns it off too.
    if (any(os.environ.get(name, "1") == "0" for name in ("UNSLOTH_MLX_TILED_PREFILL", "UNSLOTH_MLX_DENSE_PREFILL"))
            or mx.__version__ not in _TILED_QMM_DISPATCH_MLX):
        return False
    # Where stock runs its NAX kernels (another tile and K order) it keeps them, whatever `UNSLOTH_MLX_NAX` says.
    return (matmul.simd_qmm_available() and _tiled_qmm_kernel() is not None and nax.kernel_probe_passed(
        TILED_QMM_PROBE_KEY, __name__, "probe_tiled_qmm", matmul.simd_qmm_available))


def _dense_prefill_qmm(module, x, bindings):
    """`x` times the dequantized weight for a prefill-sized call, or None when it takes the native call.

    MLX's quantized matmul dequantizes inside every tile; dequantizing once is the same arithmetic.
    Compared bit for bit on first use per (`_dense_qmm_rows`, shape, quantization, dtypes). Another MLX or a
    one-column output (matvec, kernel picked per row count) would need a check per prompt length: native.
    Calls it declines go to the tiled route when that is on, exact by construction and not compared.
    """
    if not isinstance(x, mx.array) or x.ndim < 2 or x.dtype not in (mx.bfloat16, mx.float16) or not x.shape[-1]:
        return None
    if x.size == x.shape[-1]:  # one row: the dense route needs 1024, the tiled tile pads past stock's
        return None
    packed_tile = isinstance(module, repack.RepackedLinear)
    if packed_tile:
        w, scales, biases = module.repacked, None, None
    else:
        w, scales, biases = module.get("weight"), module.get("scales"), module.get("biases")
        if not isinstance(w, mx.array) or w.ndim != 2 or not isinstance(scales, mx.array):
            return None
    N, K, M = w.shape[0], x.shape[-1], x.shape[-2]
    if x.size != M * K:  # MLX reads the row count of a batch from its memory layout
        return None
    if (packed_tile and repack.verified_repacked_prefill(module, M, N, K, x.dtype) and module._direct(x)
            and mx.quantized_matmul is repack._native_qmm and _bindings_intact(bindings)):
        staged = repack.repacked_prefill_qmm("qmm", module.group_size, bits = module.bits)(x, w)
        if staged is not None:
            return staged
    # The dense route dequantizes a packed tile itself; the tiled route and first-use checks read stock tensors.
    tile = w if packed_tile and module.dtype == x.dtype and not module.__dict__.get("_unsloth_tiled_qmm") else None
    if packed_tile and tile is None:
        w, scales, biases = module.borrow()
    if not _dense_prefill_serves():
        return None
    if (M < _DENSE_QMM_MIN_ROWS or N == 1 or -(-M // 16) * -(-N // 16) <= _DENSE_QMM_MIN_TILES
            or N * K > _DENSE_QMM_MAX_WEIGHTS or module.training or not _bindings_intact(bindings)):
        if module.__dict__.get("_unsloth_tiled_qmm"):
            return _tiled_prefill_qmm(module, x, w, scales, biases, M, N, K, bindings)
        return None
    group_size, bits, mode = module.group_size, module.bits, module.mode
    family = (N, K, bits, group_size, mode, x.dtype, w.dtype,
              *((x.dtype, x.dtype) if tile is not None else (scales.dtype, getattr(biases, "dtype", None))))
    key = (_dense_qmm_rows(M, N, K), *family)
    verdicts = _packing_cache(_DENSE_QMM_VERIFIED)
    verified = verdicts.get(key)
    if tile is None and (verified is False or family in verdicts):   # one differing row count retires the projection shape
        return (_tiled_prefill_qmm(module, x, w, scales, biases, M, N, K, bindings)
                if module.__dict__.get("_unsloth_tiled_qmm") else None)
    if tile is not None:
        weight = matmul.packed_dequantize(tile, group_size, x.dtype, dense_key = key, bits = bits)
        if weight is None:
            return None
    else:
        weight = mx.dequantize(w, scales, biases, group_size = group_size, bits = bits, mode = mode).astype(x.dtype)
    dense = x @ weight.T
    if verified is None:
        if tile is not None:
            w, scales, biases = module.borrow()
        native = mx.quantized_matmul(x, w, scales = scales, biases = biases, transpose = True,
                                     group_size = group_size, bits = bits, mode = mode)
        _staged_ready()
        try:
            verified = _settled(native.dtype == dense.dtype and bool(
                mx.array_equal(native.view(mx.uint16), dense.view(mx.uint16)).item()))
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            return None  # inside a function transformation, which cannot evaluate; checked later
        verdicts[key] = verified
        if not verified:
            verdicts[family] = False
            logger.warning("the dense prefill matmul differs from the quantized one for N=%d K=%d %d-bit "
                           "%s group %d %s at %d rows; the dense route stays disabled",
                           N, K, bits, mode, group_size, x.dtype, M)
    if verified:
        return dense
    return (_tiled_prefill_qmm(module, x, w, scales, biases, M, N, K, bindings)
            if module.__dict__.get("_unsloth_tiled_qmm") else None)


def _tiled_prefill_qmm(module, x, w, scales, biases, M, N, K, bindings):
    group_size, bits, mode = module.group_size, module.bits, module.mode
    if (mx.default_device() != mx.gpu or mode != "affine" or bits not in _TILED_QMM_BITS
            or group_size not in _TILED_QMM_GROUP_SIZES
            or not isinstance(biases, mx.array) or not x.dtype == scales.dtype == biases.dtype
            or w.dtype != mx.uint32 or w.shape != (N, K * bits // 32) or K % group_size
            or scales.shape != (N, K // group_size) or biases.shape != scales.shape
            or N % _TILED_QMM_TILE["BN"] or _tile_shape_loses(M, N)
            or module.training or not _bindings_intact(bindings)):
        return None
    return _differentiable_tiled_qmm(group_size, bits)(x.reshape(M, K), w, scales, biases).reshape(*x.shape[:-1], N)


@functools.cache
def _dense_qmm_bindings(*cache_key):
    return _resolved_bindings(_DENSE_QMM_CONTRACT)


def _dense_prefill_in_scope(module, x):
    """The dense result for a small-row-routed linear inside a `dense_prefill_linear` scope, else None."""
    if not module.__dict__.get("_unsloth_dense_qmm_scopes"):
        return None
    bindings = _dense_qmm_bindings(nn.QuantizedLinear.__call__)
    return None if bindings is None else _dense_prefill_qmm(module, x, bindings)


def prefill_route(module, rows):
    """The route a `rows`-row call of this quantized linear takes under the scopes it holds now: "int8", "dense",
    "staged" (repacked tiles only), "tiled", "compact" (repacked records) or "stock". An unchecked route counts as taken."""
    d = vars(module)
    with repack.read_repacked(module) as owner:
        int8_ready = owner is None or repack.repacked_int8_ready(owner)
        if owner is not None:
            (N, K), dtype = owner.logical_shape, owner.dtype
            codes, bias = mx.uint32, dtype
        else:
            w, scales = module["weight"], module["scales"]
            N, K, dtype = w.shape[0], scales.shape[-1] * module.group_size, scales.dtype
            codes, bias = w.dtype, getattr(module.get("biases"), "dtype", None)
    low = getattr(module, "_unsloth_nax_int8_prefill_rows", 0)
    if _INT8_PREFILL_CHECKS.get() is not False and low and rows >= low and int8_ready and _NAX_INT8_QMM_VERIFIED.get(
            ("dense", N, K, module.group_size, module.bits, dtype)) is not False:
        return "int8"
    if not d.get("_unsloth_dense_qmm_scopes"):
        return "compact" if isinstance(module, repack.RepackedRecordLinear) else "stock"
    if (owner is not None and repack.verified_repacked_prefill(module, rows, N, K, dtype)
            and repack._REPACKED_STAGED_VERIFIED.get((rows, N, K, module.group_size, module.bits, dtype)) is not False):
        return "staged"
    if (_dense_prefill_serves() and rows >= _DENSE_QMM_MIN_ROWS and N != 1
            and -(-rows // 16) * -(-N // 16) > _DENSE_QMM_MIN_TILES and N * K <= _DENSE_QMM_MAX_WEIGHTS):
        family = (N, K, module.bits, module.group_size, module.mode, dtype, codes, dtype, bias)
        if family not in _DENSE_QMM_VERIFIED:
            return "dense"
    if (_dense_prefill_serves() and d.get("_unsloth_tiled_qmm") and module.mode == "affine" and not N % _TILED_QMM_TILE["BN"]
            and not _tile_shape_loses(rows, N)):
        return "tiled"
    return "stock"


def _dense_linear(module, x, bindings, native):
    routed = _dense_prefill_qmm(module, x, bindings)
    if routed is None:
        return native(module, x)
    return routed + module["bias"] if "bias" in module else routed


@functools.cache
def _dense_qmm_class(*cache_key):
    bindings = _dense_qmm_bindings(*cache_key)
    if bindings is None:
        return None

    def linear(self, x):
        return _dense_linear(self, x, bindings, nn.QuantizedLinear.__call__)

    _ONE_ROW_STOCK_CALLS.add(linear)
    return type("_DensePrefillQuantizedLinear", (nn.QuantizedLinear,),
                {"__call__": linear, "_unsloth_dense_qmm_native": nn.QuantizedLinear})


@contextmanager
def dense_prefill_linear(model, *, _modules = None):
    """Run prefill-sized quantized projections as one dequantize and a dense matmul.

    Calls of 1024 or more rows on a large enough output dequantize the weight once and multiply
    densely, bit-identical to the quantized matmul; smaller calls,
    training, and any shape that fails its first-use comparison keep the exact tiled route when eligible,
    otherwise the native call. A linear `nax_quantized_linear` already routes keeps its small-row route and
    takes this one for the rest. Where stock MLX runs its NAX kernels, those beat this route and it stays off.
    `UNSLOTH_MLX_DENSE_PREFILL=0` turns the route off.

    Where stock MLX runs no NAX kernels, affine calls this route leaves to stock's plain quantized matmul
    run that kernel at a 64x32x64 tile instead. It sums K in stock's order, so it is bit-identical by
    construction (checked once per MLX version by a probe, not per shape); `UNSLOTH_MLX_TILED_PREFILL=0`
    turns that off.
    """
    changed = []
    try:
        with _DENSE_QMM_LOCK:
            fused = None
            if (os.environ.get("UNSLOTH_MLX_DENSE_PREFILL", "1") != "0"
                    and not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None)):
                fused = _dense_qmm_class(nn.QuantizedLinear.__call__)
                tiled = None   # its probe waits for a linear it could serve
            if fused is not None:
                seen = set()
                for _, module in _fusion_modules(model, _modules):
                    if id(module) in seen:   # named_modules() yields a shared module once per path
                        continue
                    seen.add(id(module))
                    if (type(module) not in (fused, nn.QuantizedLinear, repack.RepackedLinear)
                            and getattr(type(module), "_unsloth_nax_qmm_native", None) is not nn.QuantizedLinear):
                        continue
                    if module.__dict__.get("_unsloth_dense_qmm_scopes"):
                        module._unsloth_dense_qmm_scopes += 1
                    elif module.training or type(module) is fused or vars(module).get("_unsloth_lane_qmm"):
                        continue
                    else:
                        if tiled is None:   # before this module changes, so an interrupted probe leaves none behind
                            tiled = _tiled_prefill_enabled()
                        if type(module) is nn.QuantizedLinear:
                            module.__class__ = fused
                        module._unsloth_dense_qmm_scopes = 1
                        if tiled:
                            module.__dict__["_unsloth_tiled_qmm"] = True
                    changed.append((module, fused))
        yield model
    finally:
        with _DENSE_QMM_LOCK:
            for module, fused in reversed(changed):
                module._unsloth_dense_qmm_scopes -= 1
                if not module._unsloth_dense_qmm_scopes:
                    if type(module) is fused:   # a small-row-routed linear keeps that scope's class
                        module.__class__ = nn.QuantizedLinear
                    module.__dict__.pop("_unsloth_dense_qmm_scopes", None)
                    module.__dict__.pop("_unsloth_tiled_qmm", None)


_WINDOW_MASK_LOCK = RLock()
_WINDOW_MASK_MODULE = "mlx_vlm.models.gemma4.language"
_WINDOW_MASK_CONTRACT = {
    _WINDOW_MASK_MODULE: {
        "Gemma4TextModel._make_masks": ("d02d670a2d988a1d", "1aa47525d32da822"),
        "Gemma4TextModel.__call__": "bad1bb823b9aa527",
        "create_attention_mask": "a5e4c86965a3c8dc",
        "RotatingKVCache.make_mask": "7868d53d8c02ff7c",
        "RotatingKVCache.update_and_fetch": "7a59166cc2b5aa39",
        "RotatingKVCache._update_concat": "fa642883e696d809",
        "RotatingKVCache._trim": "d7e33b6fefc66bde",
        "RotatingKVCache._temporal_order": "a83d18372d17df76",
    },
    "mlx_vlm.models.cache": {"create_causal_mask": "f1b52d364f9131c5"},
}


def _native_window_mask_source_matches(original):
    """Follow only our known compiler wrapper to a pinned runtime mask builder."""
    leaf = original
    seen = set()
    try:
        while isinstance(leaf, FunctionType) and _ast_fingerprint(leaf) == "1aa47525d32da822":
            if id(leaf) in seen:
                return False
            seen.add(id(leaf))
            cells = dict(zip(leaf.__code__.co_freevars, leaf.__closure__ or ()))
            leaf = cells["original_make_masks"].cell_contents
        if not isinstance(leaf, FunctionType):
            return False
        return not hasattr(leaf, "__wrapped__") and _ast_fingerprint(leaf) == "d02d670a2d988a1d"
    except (AttributeError, KeyError, OSError, TypeError, SyntaxError):
        return False


@functools.cache
def _native_window_class(base, cache_type, *cache_key):
    original = base._make_masks
    bindings = _resolved_bindings(_WINDOW_MASK_CONTRACT)
    if bindings is None or not _native_window_mask_source_matches(original):
        return None

    @functools.wraps(original)
    def masks(self, h, cache, mm_token_type_ids = None):
        if not _bindings_intact(bindings):
            return base._make_masks(self, h, cache, mm_token_type_ids)
        result = original(self, h, cache, mm_token_type_ids)
        if (self.training or mm_token_type_ids is not None or h.ndim != 3 or h.shape[0] != 1
                or h.shape[1] <= 1 or not attention.native_window_available()):
            return result
        window = self.window_size
        if type(window) is not int or window <= 0:
            return result
        rotating = [c for layer, c in zip(self.layers, cache)
                    if layer.layer_type == "sliding_attention" and c is not None]
        if (not rotating or any(type(c) is not cache_type or c.keep != 0 or c.max_size != window
                or type(c.offset) is not int or getattr(c, "left_padding", None) is not None
                or getattr(c, "right_padding", None) is not None for c in rotating)
                or any(c.offset != rotating[0].offset for c in rotating[1:])):
            return result
        # The pinned builder owns these masks; caller-supplied masks bypass it entirely.
        return [attention.WindowMask(mask, window) if layer.layer_type == "sliding_attention" else mask
                for layer, mask in zip(self.layers, result)]

    return type("_NativeWindowTextModel", (base,), {
        "_make_masks": masks, "_unsloth_window_native": base,
    })


@contextmanager
def native_window_attention(model, *, _modules = None):
    """Run unpadded text-only Gemma4 sliding prefill on the native window kernel when available."""
    changed = []
    try:
        runtime = sys.modules.get(_WINDOW_MASK_MODULE)
        bindings = _resolved_bindings(_WINDOW_MASK_CONTRACT) if runtime is not None else None
        if bindings is not None and attention.native_window_available():
            attention.install_fused_attention()
            base, cache_type = runtime.Gemma4TextModel, runtime.RotatingKVCache
            patched = _native_window_class(base, cache_type, *(target for _, _, target in bindings))
            if patched is None:
                yield model
                return
            with _WINDOW_MASK_LOCK:
                seen = set()
                for _, module in _fusion_modules(model, _modules):
                    if id(module) in seen or type(module) not in (base, patched) or module.training:
                        continue
                    seen.add(id(module))
                    state = module.__dict__
                    if state.get("_unsloth_window_scopes"):
                        state["_unsloth_window_scopes"] += 1
                    else:
                        module.__class__ = patched
                        state["_unsloth_window_scopes"] = 1
                    changed.append((module, base, patched))
        yield model
    finally:
        with _WINDOW_MASK_LOCK:
            for module, base, patched in reversed(changed):
                module._unsloth_window_scopes -= 1
                if not module._unsloth_window_scopes:
                    if type(module) is patched:
                        module.__class__ = base
                    del module.__dict__["_unsloth_window_scopes"]


@functools.cache
def _singleton_quantized_class(base, method, original, *cache_key):
    bindings = _resolved_bindings(_NAX_QMM_CONTRACT)
    if bindings is None:
        return None

    def call(self, x):
        native = getattr(base, method)
        if (isinstance(x, mx.array) and x.ndim == 3 and x.shape[0] > 1 and x.shape[1] == 1 and not self.training
                and native is original
                and (isinstance(self, repack.RepackedLinear) or isinstance(self.get("weight"), mx.array) and self.weight.ndim == 2)
                and _bindings_intact(bindings)):
            return mx.concatenate([native(self, x[row:row + 1]) for row in range(x.shape[0])], axis = 0)
        return native(self, x)

    _ONE_ROW_STOCK_CALLS.add(call)
    return type(f"_Singleton{base.__name__}", (base,), {method: call, "_unsloth_singleton_native": base})


@contextmanager
def singleton_quantized_decode(model, *, _modules = None):
    """Keep each request's one-row quantized arithmetic in a speculative call's batched decode and tied verify heads, which
    its rows must match. A plain batch keeps stock's multi-row call, and a projection Fast Verify moves to the lane kernel
    its row-independent one."""
    changed = []
    lanes = _lane_coverage(model, _modules)[3] if _fast_verify_held(model) else []
    try:
        with _NAX_QMM_LOCK:
            if not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None):
                seen = {id(module) for module in lanes} if lanes and _fast_verify_status(len(lanes)) else set()
                for _, module in _fusion_modules(model, _modules):
                    if id(module) in seen:
                        continue
                    seen.add(id(module))
                    base = type(module)
                    if vars(module).get("_unsloth_singleton_scopes"):
                        module._unsloth_singleton_scopes += 1
                        changed.append(module)
                        continue
                    stock = (nn.QuantizedEmbedding if isinstance(module, nn.QuantizedEmbedding)
                             else nn.QuantizedLinear if isinstance(module, nn.QuantizedLinear) else None)
                    if stock is None or module.training:
                        continue
                    if isinstance(module, repack.RepackedLinear):
                        # Packed projections split singleton rows themselves; a class swap breaks their exact-type checks.
                        module._unsloth_singleton_scopes = 1
                        changed.append(module)
                        continue
                    method = "as_linear" if stock is nn.QuantizedEmbedding else "__call__"
                    original = getattr(base, method)
                    if base is not stock and original not in _ONE_ROW_STOCK_CALLS:
                        continue
                    swapped = _singleton_quantized_class(base, method, original,
                                                        nn.QuantizedLinear.__call__, nn.QuantizedEmbedding.as_linear)
                    if swapped is not None:
                        module.__class__ = swapped
                        module._unsloth_singleton_scopes = 1
                        changed.append(module)
        yield model
    finally:
        with _NAX_QMM_LOCK:
            for module in reversed(changed):
                module._unsloth_singleton_scopes -= 1
                if not module._unsloth_singleton_scopes:
                    module.__dict__.pop("_unsloth_singleton_scopes", None)
                    if "_unsloth_singleton_native" in vars(type(module)):
                        module.__class__ = type(module)._unsloth_singleton_native


# The mlx-vlm bodies the verify scope wraps, and the projection kernels whose row bound its slices follow.
# 0.7.1 added the verifier's `verify` entry; earlier releases miss it and stay native.
_EXACT_VERIFY_CONTRACT = {
    "mlx_vlm.models.qwen3_5.speculative_verifier": {
        "Qwen3_5BatchInvariantForward.verify": "14bdd46f35e8adfa",
        "Qwen3_5BatchInvariantForward._linear": "6e38296bd3f89d5a",
        "Qwen3_5BatchInvariantForward._linears": "1f44efb5714938af",
        "Qwen3_5BatchInvariantForward._layer": "f3f59ff9d0b68a50",
        "Qwen3_5BatchInvariantForward._model": "142df8a42c27c4f7",
        # 0.7.5 stops the gradient on routed indices; the third hash honours norm_topk_prob.
        "Qwen3_5BatchInvariantForward._feed_forward": ("d1c424074fbf0c21", "b04b66c926777a23", "ef3a6fe5803fffed"),
        "Qwen3_5BatchInvariantForward._switch_glu": "6aa1f4defb45f54a",
        "_target_verify_linear": "190517e318ba4d7b",
        # 0.7.9 also batches NVFP4 scaled linears, which are not affine, so the slices never take them.
        "_target_verify_linears": ("2d4c9adbc50be66e", "ae9a374ec7aad3e4"),
    },
    "mlx_vlm.speculative.ops.linear": {
        "_target_verify_quantized_linear": "539dce1a6026f87e",
        "_target_verify_optimized_affine_linear": "44955d8d8dd32a15",
        "_target_verify_quantized_linears": "447c68b85e4e7dda",
    },
    "mlx_vlm.models.quantized_verifier": {
        "_can_optimized_affine_linear": "22c2675d5a30e1f4",
        "supports_optimized_affine_head": "b0611c0de3000a20",
    },
}
# qwen4_exp runs its decode steps as well as its verify blocks on one batch-invariant forward, entered at
# `__call__`, whose `_model` already submits each layer. It inherits the Qwen3.5 bodies pinned above.
_QWEN4_FORWARD_CONTRACT = {
    **_EXACT_VERIFY_CONTRACT,
    "mlx_vlm.models.qwen4_exp.language": {
        "Qwen4ExpBatchInvariantForward.__call__": "d7a813b4f944d125",
        "Qwen4ExpBatchInvariantForward._layer": "537ce3afba7c9732",
    },
}


_LAZY_REPLAY_CONTRACT = {"mlx_vlm.models.qwen4_exp.language": {
    "LanguageModel._speculative_verify": "9ea85a31b8caa1b4",
    "LanguageModel.speculative_verify_logits": "34737ce85732b150",
}}


@functools.cache
def _lazy_replay_verifier(verify, body):
    if verify is None or body is None:
        return None
    bindings = _resolved_bindings(_LAZY_REPLAY_CONTRACT)
    if (bindings is None or not any(name == "_speculative_verify" and target is body for _, name, target in bindings)
            or not any(name == "speculative_verify_logits" and target is verify for _, name, target in bindings)):
        return None
    tree = copy.deepcopy(_function_ast(body))
    submissions = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                   and _source_expression(node) == "mx.async_eval([entry.state for entry in cache])"]
    if len(submissions) != 1:
        return None
    submission = submissions[0]
    submission.args[0].elt = ast.Call(func = ast.Name(id = "_unsloth_prefix_state", ctx = ast.Load()),
                                    args = [ast.Name(id = "entry", ctx = ast.Load())], keywords = [])
    function = _function_from_ast(body, tree)
    namespace = {**body.__globals__, "_unsloth_prefix_state": _queued_prefix_state}
    bindings += [(body.__globals__, name, body.__globals__[name])
                 for name in body.__code__.co_names if name in body.__globals__]
    routed = FunctionType(function.__code__, namespace, function.__name__, body.__defaults__, body.__closure__)
    routed.__kwdefaults__ = body.__kwdefaults__
    return routed, bindings


def _promote_qwen4_tapes(transaction):
    transaction_cls = getattr(sys.modules.get("mlx_vlm.speculative.cache_state"), "SpeculativeCacheTransaction", None)
    if type(transaction) is not transaction_cls or not transaction._active or not transaction._entries:
        return
    entries, tapes = [], []
    for entry, generation in transaction._entries:
        native = getattr(type(entry), "_unsloth_tape_native", None)
        active, recorded = vars(entry).get("_unsloth_tapes", (None, ()))
        if (native is None or len(recorded) != 1 or active is None or active is not entry._speculation
                or active["generation"] != generation):
            return
        entries.append((entry, native))
        tapes.extend(recorded)
    for entry, native in entries:
        entry.__class__ = native
        del entry._unsloth_tapes
    transaction.__class__ = _taped_transaction_class(type(transaction))
    transaction._unsloth_tapes = tapes


_UNREAD_STATE = ("index_keys", "index_position_ids", "index_block_keys")


def _queued_prefix_state(entry):
    """Hands `entry`'s committed-state submit to its layer inside a lazy verify, where an up-front submit would delay the first layer while the GPU has nothing queued."""
    queued = getattr(_VERIFY_STATE, "prefix_states", None)
    if queued is None:
        from .speculative import _committed_eval_state

        return _committed_eval_state(entry)
    # The layer reads its keys and values, so a view held past their in-place update makes MLX copy the whole buffer; only indexer arrays may go unread.
    queued.append(tuple(state for name in _UNREAD_STATE if isinstance(state := getattr(entry, name, None), mx.array)))
    return []


def _verify_with_lazy_replay(model, inputs, cache, sampler, greedy_rows = ()):
    verify, queued = model.speculative_verify_logits, None
    if any("_unsloth_pending" in vars(entry) for entry in cache):
        body = getattr(model, "_speculative_verify", None)
        bound = getattr(verify, "__self__", None) is model and getattr(body, "__self__", None) is model
        plan = (_lazy_replay_verifier(getattr(verify, "__func__", None), getattr(body, "__func__", None))
                if bound else None)
        if (plan is not None and not model.training and getattr(model, "_unsloth_verify_scopes", 0)
                and _bindings_intact(plan[1])):
            verify, queued = functools.partial(plan[0], model), deque()
    outer, outer_greedy = getattr(_VERIFY_STATE, "prefix_states", None), getattr(_VERIFY_STATE, "greedy_rows", ())
    _VERIFY_STATE.prefix_states, _VERIFY_STATE.greedy_rows = queued, tuple(greedy_rows)
    try:
        result = verify(inputs, cache, sampler)
    finally:
        _VERIFY_STATE.prefix_states, _VERIFY_STATE.greedy_rows = outer, outer_greedy
        if queued:
            mx.async_eval(list(queued))
    # Inside an engine round (it set `deferred`), a lone chain moves its tapes onto the transaction; a tree always does.
    if getattr(_VERIFY_STATE, "tree", None) is not None:
        _promote_qwen4_tapes(result[2])
        if not vars(result[2]).get("_unsloth_tapes"):
            result[2].abort()
            raise RuntimeError("a draft tree's gated delta layers need their replay tapes")
    elif inputs.shape[0] == 1 and getattr(_VERIFY_STATE, "deferred", None) is not None:
        _promote_qwen4_tapes(result[2])
    return result


class SpeculativeFamily(NamedTuple):
    """`language`'s forward object `target`, a `module.forward` entered at `entry` ("verify", or "__call__" when it also
    decodes), served once `contract` holds. The fused gated-delta block takes `gdn_layer`s with a `gdn_norm` once
    `gdn_contract` holds and `gdn_qk_eps(normalize)` gives each layer's q/k epsilon from the forward's normalization.
    `capabilities` maps the further optimizations its arithmetic admits, "attention", "lanes",
    "invariant_attention" (its one-token decode attention body), "verify_norm" and "verify_ffn" (the fused norm and
    feed-forward of its pinned layer body), "layer_taps" (`layer_taps` captures, mirroring the pinned capture body),
    to the bodies each pins apart (the lanes' own contract is the kernel's); `causal_mask(attention, cache, length)` tells when a verify
    block's mask array is its causal mask."""
    language: str
    target: str
    module: str
    forward: str
    entry: str
    submit_layers: bool
    contract: dict
    gdn_layer: str
    gdn_norm: str
    gdn_contract: dict
    gdn_qk_eps: Callable
    gdn_l2: bool = False
    capabilities: dict = {}
    causal_mask: Callable = None


# mlx-vlm's `optimized_affine_linears` serves 1 < rows <= 8; a wider block leaves its fused verify kernels.
_VERIFY_FUSED_ROWS = 8
_BATCH_FUSED_ROWS = 4   # wider batches gain nothing on M3 Max and lose ~1% on M5 Pro
# Pinned apart, so a drifted attention body leaves only the attention route native.
_EXACT_ATTENTION_CONTRACT = {"mlx_vlm.models.qwen3_5.speculative_verifier": {
    "Qwen3_5BatchInvariantForward._attention": "0c8e3b361ee34362"}}
# qwen4_exp attends a dense-regime verify block through `_attention` with the mask `build_mask` gives it.
_QWEN4_ATTENTION_CONTRACT = {**_EXACT_ATTENTION_CONTRACT, "mlx_vlm.models.qwen4_exp.language": {
    "QSAKVCache": None, "Qwen4ExpBatchInvariantForward._qsa_attention": "19e3c72333ce7c72",
    "Qwen4ExpQSAIndexer.from_projected": "df79546e849cb1e1",
    "Qwen4ExpQSAIndexer.select_from_projected": "379bb821075d65a8", "Qwen4ExpQSAIndexer.build_mask": "b11b51a6551a398c"}}


def _qwen4_causal_mask(attention, cache, length):
    """Whether `build_mask` gave this block the causal mask: one sequence, no row past the indexer's `block_topk`."""
    qsa = getattr(sys.modules.get("mlx_vlm.models.qwen4_exp.language"), "QSAKVCache", None)
    indexer, offset = getattr(attention, "indexer", None), getattr(cache, "offset", None)
    return (qsa is not None and type(cache) is qsa and type(offset) is int and indexer is not None
            and (offset + length) // indexer.compress_ratio <= indexer.block_topk)


_VERIFY_METHODS = ("verify", "__call__", "_linear", "_linears", "_layer", "_feed_forward", "_gated_delta", "_attention")
_VERIFY_LOCK = RLock()
_VERIFY_VERDICTS = {}
# The verifier is one object per process: whether a call is served is kept per thread, not on it.
_VERIFY_STATE = local()
# mlx-vlm's Qwen4 layer capture, which the forward's taps mirror: a layer's output mixed down by the final mixer.
_QWEN4_TAPS_CONTRACT = {"mlx_vlm.models.qwen4_exp.language": {"Qwen4ExpModel.__call__": "bb8b36bfca046961"}}


class _LayerTaps(NamedTuple):
    slots: dict
    reads: list
    hidden: list
    ordinary: dict


def _record_layer_tap(module, output):
    taps = getattr(_VERIFY_STATE, "layer_taps", None)
    if taps is not None and (slot := taps.ordinary.get(id(module))) is not None:
        taps.hidden[slot] = output[0] if isinstance(output, tuple) else output
    return output


@dataclass(slots = True)
class _TapRequest:
    language: ref
    layer_ids: tuple
    owner: ref
    outer: "_TapRequest | None"
    read: str
    recording: dict
    recorded: list
    released: bool = False


def _tap_reads(language_model, layer_ids, read):
    """(layer, module reading its tap) in layer order: "mixer" is mlx-vlm's final mixer; "next" the next layer's attention read."""
    layers, mixer = language_model.model.layers, language_model.model.hyper_connection_mixer
    return [(i, layers[i + 1].attn_hyper_connection if read == "next" and i + 1 < len(layers) else mixer)
            for i in sorted(set(layer_ids))]


@functools.cache
def _tap_recording_class(base):
    def __call__(self, hidden_states, *args, **kwargs):
        request = _live_tap_request()
        if request is not None and (slot := request.recording.get(id(self))) is not None:
            request.recorded[slot] = self.attn_hyper_connection(hidden_states)[0]
        return base.__call__(self, hidden_states, *args, **kwargs)

    return type(base.__name__, (base,), {"__call__": __call__, "_unsloth_tap_recording_native": base})


def _hold_tap_recording(layers, hold):
    with _VERIFY_LOCK:
        for layer in layers:
            held = vars(layer).pop("_unsloth_tap_recording", 0) + (1 if hold else -1)
            if hold and held == 1:
                layer.__class__ = _tap_recording_class(type(layer))
            elif not held:
                layer.__class__ = type(layer)._unsloth_tap_recording_native
            if held:
                vars(layer)["_unsloth_tap_recording"] = held


def _live_tap_request():
    """This thread's innermost unreleased request: a released one gives way to the one it nests in."""
    request = getattr(_VERIFY_STATE, "tap_request", None)
    while request is not None and request.released:
        request = request.outer
    return request


def _release_tap_request(request):
    with _VERIFY_LOCK:
        if not request.released and request.recording and (language := request.language()) is not None:
            _hold_tap_recording([layer for layer in language.model.layers if id(layer) in request.recording], False)
        request.released, request.recorded[:] = True, [None] * len(request.recorded)


def _drop_tap_requests(request, kept = ()):
    while request is not None and not any(request is held for held in kept):
        _release_tap_request(request)
        request = request.outer


def layer_taps_served(language_model) -> bool:
    """Whether a batch-invariant forward of `language_model` run now fills `layer_taps`."""
    for family in SPECULATIVE_FAMILIES.values():
        language = sys.modules.get(family.language)
        if "layer_taps" in family.capabilities and type(language_model).__call__ is getattr(getattr(language, "LanguageModel", None), "__call__", None):
            target = getattr(language, family.target, None)
            bindings = getattr(type(target), "_unsloth_layer_taps", None)
            supports = getattr(language_model, "_supports_batch_invariant_decode", None)
            return bool(getattr(language_model, "_unsloth_verify_scopes", 0) and not language_model.training and getattr(target, "_unsloth_verify_scopes", 0)
                        and bindings is not None and _verify_bindings_intact(bindings) and callable(supports) and supports())
    return False


def request_layer_taps(language_model, layer_ids, owner, read = "mixer") -> None:
    """Until `release_layer_taps(owner)` or `owner` dies, this thread's one-row calls of `language_model`, whose captures
    mlx-vlm's batch-invariant forward drops, return the taps of `layer_ids` as their hidden states, and its standard
    forward records the taps `recorded_layer_taps` returns."""
    recording = {}
    # Outside the verify scopes decode reads mlx-vlm's captures, so the whole prefill keeps them too.
    read = read if layer_taps_served(language_model) else "mixer"
    if read != "mixer":
        layers, mixer = language_model.model.layers, language_model.model.hyper_connection_mixer
        recording = {id(layers[i + 1]): n for n, (i, module) in enumerate(_tap_reads(language_model, layer_ids, read)) if module is not mixer}
        _hold_tap_recording([layer for layer in layers if id(layer) in recording], True)
    request = _TapRequest(ref(language_model), tuple(layer_ids), ref(owner), getattr(_VERIFY_STATE, "tap_request", None),
                          read, recording, [None] * len(set(layer_ids)))
    finalize(owner, _release_tap_request, request)   # also when no scope on its thread drops it
    _VERIFY_STATE.tap_request = request


def release_layer_taps(owner) -> None:
    request = top = getattr(_VERIFY_STATE, "tap_request", None)
    while request is not None and (request.released or request.owner() is owner):
        request = request.outer
    _drop_tap_requests(top, (request,))
    _VERIFY_STATE.tap_request = request


def recorded_layer_taps(owner, captured):
    """`owner`'s taps recorded by the standard forward since the last call, the rest from `captured`; None if any is missing."""
    request = _live_tap_request()
    if request is None or request.owner() is not owner or not request.recording:
        return None
    recorded, request.recorded[:] = list(request.recorded), [None] * len(request.recorded)
    if len(captured or ()) != len(recorded) or any(recorded[n] is None or recorded[n].shape != captured[n].shape
                                                   for n in request.recording.values()):
        return None
    return [tap if tap is not None else native for tap, native in zip(recorded, captured)]


@contextmanager
def layer_tap_requests():
    """Drops the requests made inside, so a prefill that raised before its finish leaves none behind."""
    outer = entered = getattr(_VERIFY_STATE, "tap_request", None)
    kept = []
    while entered is not None:
        kept.append(entered)
        entered = entered.outer
    try:
        yield
    finally:
        _drop_tap_requests(getattr(_VERIFY_STATE, "tap_request", None), kept)
        _VERIFY_STATE.tap_request = outer


@contextmanager
def layer_taps(language_model, layer_ids, read = "mixer"):
    """Yields one entry per `layer_ids` layer, in layer order (as mlx-vlm captures), filled with its `read` tap by a
    batch-invariant forward run inside the verify scopes; entries of layers no such forward ran stay None."""
    layers, reads = language_model.model.layers, _tap_reads(language_model, layer_ids, read)
    slots, ordinary = {}, {}
    for n, (i, module) in enumerate(reads):
        # PLE changes the next layer's input before its attention read.
        if i + 1 == len(layers) or read == "next" and "ple" not in layers[i + 1]:
            ordinary[id(module)] = n
        else:
            slots[id(layers[i])] = n
    taps = _LayerTaps(slots, [module for _, module in reads], [None] * len(reads), ordinary)
    outer = getattr(_VERIFY_STATE, "layer_taps", None)
    _VERIFY_STATE.layer_taps = taps
    try:
        yield taps.hidden
    finally:
        _VERIFY_STATE.layer_taps = outer


def _moe_verify_key(block, x, projections, options):
    return (x.shape[:2], x.dtype, block.top_k,
            *((p.weight.shape, p.bits, p.group_size, p.mode) for p in projections), options)


def _verify_admitted(key, native, fused):
    """`fused()` once `key`'s first block matched `native()` bit for bit; that block, a failed key and a `fused()` of None take `native()`."""
    verdicts = _packing_cache(_VERIFY_VERDICTS)
    verdict = verdicts.get(key)
    served = fused() if verdict else None
    if served is not None:
        return served
    reference = native()
    if verdict is None and (candidate := _first_use(fused)) is not None:
        pairs = zip(reference, candidate) if isinstance(reference, tuple) else ((reference, candidate),)
        _staged_ready()
        try:
            verdict = _settled(all(a.dtype == b.dtype and a.shape == b.shape
                                   and mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item() for a, b in pairs))
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            return reference  # inside a function transformation, which cannot evaluate; checked later
        verdicts[key] = verdict
        if not verdict:
            logger.warning("a verify block differs from mlx-vlm's verifier for %s; the native verifier "
                           "stays in use there", key)
    return reference


def _verify_gathers(linear, x, eligible):
    """Whether verification would gather a frozen projection with different rounding from one-row decode."""
    return (getattr(_VERIFY_STATE, "serving", False) and not getattr(_VERIFY_STATE, "plain_decode", False)
            and isinstance(linear, nn.QuantizedLinear)
            and (not repack._live or not isinstance(linear, repack.RepackedRecordLinear))
            and x.ndim == 3 and x.shape[0] * x.shape[1] > 1 and not eligible(linear, x) and not linear.trainable_parameters())


def _stock_source(p):
    return ((_DICT_GET(p, "weight"), _DICT_GET(p, "scales"), _DICT_GET(p, "biases")),
            getattr(p, "group_size", 0), getattr(p, "bits", 0), getattr(p, "mode", ""), None, None)


def _read_unrepacked(unlocked, locked):
    # Relies on every writer that mutates a projection's stock operands bumping repack._live_epoch before the change (and after leaving repack._live) or mutating while a RepackedLinear is in repack._live.
    if not repack._live:
        epoch = repack._live_epoch[0]
        result = unlocked()
        if result is not _MISSING and not repack._live and repack._live_epoch[0] == epoch:
            return result
    with repack.publication_lock:
        return locked()


def _batched_weights(linear):
    """A projection's tensors under a batch axis, contiguous once: stock copies such a view at every call."""
    source = _read_unrepacked(lambda: _stock_source(linear), lambda: repack.capture_source(linear))
    if source[4] is not None:
        return tuple(mx.contiguous(a[None]) for a in source.borrow())
    arrays = source[0]
    held = linear.__dict__.get("_unsloth_batched_weights")
    if held is None or any(a is not b for a, b in zip(held[0], arrays)):
        held = (arrays, tuple(None if a is None else mx.contiguous(a[None]) for a in arrays))
        with repack.publication_lock:
            if repack.same_source(linear, arrays):
                linear.__dict__["_unsloth_batched_weights"] = held
    return held[1]


def _code_shape(p):
    return _read_unrepacked(
        lambda: w.shape if isinstance(p, dict) and (w := _DICT_GET(p, "weight")) is not None else _MISSING,
        lambda: (p.logical_shape[0], p.logical_shape[1] * p.bits // 32)
        if isinstance(p, repack.RepackedLinear) else p.weight.shape,
    )


def _verify_row_weight_views(operands, rows, dtype):
    weight, scales, biases = operands
    if weight.shape[-2] != 1 or scales.dtype != dtype or biases is not None and biases.dtype != dtype:
        return operands
    # MLX's broadcast zeroes the singleton matrix-row stride, so qmv copies each operand.
    return tuple(None if a is None else mx.as_strided(a, (rows, *a.shape[-2:]), (0, a.shape[-1], 1))
                 for a in operands)


def _verify_rows_alone(linear, x):
    K = x.shape[-1]

    def one_row_calls():
        return mx.concatenate([linear(row[None]) for row in mx.contiguous(x).reshape(-1, 1, K)]).reshape(*x.shape[:-1], -1)

    def batched():
        with repack.read_repacked(linear) as p:
            if p is not None and p._direct(x) and mx.quantized_matmul is repack._native_qmm:
                y = p._qmv(x)
                return y + p["bias"] if "bias" in p else y
        weight, scales, biases = _verify_row_weight_views(_batched_weights(linear), x.size // K, x.dtype)
        y = mx.quantized_matmul(x.reshape(-1, 1, K), weight, scales = scales, biases = biases, transpose = True,
                                group_size = linear.group_size, bits = linear.bits, mode = linear.mode)
        y = y.reshape(*x.shape[:-1], -1)
        return y + linear["bias"] if "bias" in linear else y

    key = ("rows alone", x.dtype, _code_shape(linear), linear.bits, linear.group_size, linear.mode, "bias" in linear)
    return _verify_admitted(key, one_row_calls, batched)


def _verify_sliced(project, linears, x, eligible):
    """`project(x)`, over balanced row slices when the block is wider than mlx-vlm's fused verify bound."""
    if (not getattr(_VERIFY_STATE, "serving", False) or x.ndim != 3 or x.shape[1] <= _VERIFY_FUSED_ROWS
            or not all(eligible(linear, x) and not linear.trainable_parameters() for linear in linears)):
        return project(x)
    # As few slices as the bound allows and as equal as possible, so none is a one- or two-row tail.
    count = -(-x.shape[1] // _VERIFY_FUSED_ROWS)
    size, extra = divmod(x.shape[1], count)
    stops = [(i + 1) * size + min(i + 1, extra) for i in range(count)]

    def sliced():
        outs = [project(x[:, start:stop]) for start, stop in zip([0, *stops], stops)]
        if isinstance(outs[0], tuple):
            return tuple(mx.concatenate(column, axis = 1) for column in zip(*outs))
        return mx.concatenate(outs, axis = 1)

    key = (x.shape[:2], x.dtype, *((_code_shape(p), p.bits, p.group_size, p.mode, "bias" in p) for p in linears))
    return _verify_admitted(key, lambda: project(x), sliced)


# A taped verify block writes only each recurrent layer's final state, and its commit replays the retained
# prefix with the same kernel, where stock writes the state after every step and commits one of them.
_VERIFY_TAPE_CONTRACT = {
    "mlx_vlm.models.qwen3_5.speculative_verifier": {"Qwen3_5BatchInvariantForward._gated_delta": "a2958b13863bfa3f"},
    "mlx_vlm.models.qwen3_5.gated_delta": {"gated_delta_update": "dc29a058a40f2dce",
                                           "gated_delta_update_with_states": "b6184aa75f301467"},
    "mlx_vlm.models.cache": {"ArraysCache.update_recurrent": "c181bba469444c22",
                             "ArraysCache.commit_speculation": "a36c75395d84c19f"},
    "mlx_vlm.speculative.cache_state": {"SpeculativeCacheTransaction.commit": "657125b51fe60be7"},
}
_TAPE_VERDICTS = {}


def _retained_mask(lengths, length, mask):
    retained = mx.arange(length)[None] < mx.array(lengths)[:, None]
    return retained if mask is None else mx.logical_and(retained, mask)


def _replay_matches(stock, replay, mask, initial):
    """Whether replays reproduce stock's output, final state, and the state after any retained length, per row."""
    y, final, states = stock
    batch, length = y.shape[:2]
    retained = [mx.zeros_like(final) if initial is None else initial, *(states[:, step] for step in range(length - 1)), final]
    # Every partial length on all rows, then rows retaining none and all side by side.
    patterns = [*([count] * batch for count in range(1, length)), [row % 2 * length for row in range(batch)]]
    pairs = list(zip((y, final), replay(mask = mask)[:2]))
    for lengths in patterns:
        expected = mx.stack([retained[count][row] for row, count in enumerate(lengths)])
        pairs.append((expected, replay(mask = _retained_mask(lengths, length, mask))[1]))
    return all(a.dtype == b.dtype and a.shape == b.shape
               and mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item() for a, b in pairs)


def _tape_key(q, k, v, a, b, initial, mask):
    return (*k.shape[2:], *v.shape[2:], q.shape[1], a.ndim, q.dtype, k.dtype, v.dtype, a.dtype, b.dtype,
            getattr(initial, "dtype", None), getattr(mask, "dtype", None))


class _VerifyTape(NamedTuple):
    cache: object
    index: int
    replay: functools.partial
    mask: object
    folds: bool = False
    has_final: bool = True


def _taped_update(native, with_states):
    """`gated_delta_update` keeping no per-step states for a block that fills its cache's speculative window."""
    def gated_delta_update(q, k, v, a, b, A_log, dt_bias, state = None, mask = None, use_kernel = True,
                           state_steps = None, cache = None, cache_index = 1):
        tapes, length = getattr(_VERIFY_STATE, "tapes", None), q.shape[1]
        # A one-step block's only per-step state is its final one, and stock commits an entry state of another
        # batch size for rows retaining nothing.
        if (tapes is None or cache is None or state is not None or state_steps is not None or length < 2
                or getattr(cache, "history_capacity", 0) != length
                or getattr(cache[cache_index], "shape", q.shape)[0] != q.shape[0]):
            return native(q, k, v, a, b, A_log, dt_bias, state = state, mask = mask, use_kernel = use_kernel,
                          state_steps = state_steps, cache = cache, cache_index = cache_index)

        def update(initial, steps):
            replay = functools.partial(with_states, q, k, v, a, b, A_log, dt_bias, initial,
                                       use_kernel = use_kernel, state_steps = 0)
            key = _tape_key(q, k, v, a, b, initial, mask)
            verdict = _TAPE_VERDICTS.get(key)
            if not verdict:
                stock = with_states(q, k, v, a, b, A_log, dt_bias, initial, mask, use_kernel = use_kernel,
                                    state_steps = steps)
                if verdict is None:
                    _staged_ready()
                    try:
                        verdict = _settled(_replay_matches(stock, replay, mask, initial))
                    except (RuntimeError, ValueError) as error:
                        _unless_failed_buffer(error)
                        return stock  # inside a function transformation, which cannot evaluate; checked later
                    _TAPE_VERDICTS[key] = verdict
                    if not verdict:
                        logger.warning("replaying a verify block's gated-delta prefix differs from its per-step "
                                       "states for %s; verify keeps writing every step's state there", key)
                return stock
            y, final, _ = replay(mask = mask)
            tapes.append(_VerifyTape(cache, cache_index, replay, mask))
            return y, final, mx.broadcast_to(final[:, None], (final.shape[0], steps, *final.shape[1:]))

        return cache.update_recurrent(cache_index, length, update)

    return gated_delta_update


def _committed_lengths(lengths):
    if isinstance(lengths, int):
        return lengths
    return [int(value) for value in (lengths.reshape(-1).tolist() if isinstance(lengths, mx.array) else lengths)]


@contextmanager
def _defer_gdn_replay(store, retained = None):
    outer = getattr(_VERIFY_STATE, "deferred", None)
    outer_retained = getattr(_VERIFY_STATE, "retained", None)
    _VERIFY_STATE.deferred = store
    _VERIFY_STATE.retained = retained
    try:
        yield
    finally:
        _VERIFY_STATE.deferred = outer
        _VERIFY_STATE.retained = outer_retained


def _materialize_deferred(cache, store = None):
    store = getattr(_VERIFY_STATE, "deferred", None) if store is None else store
    deferred = None if store is None else store.pop(id(cache), None)
    if deferred is None:
        return None
    _, index, replay, retained, mask, rows, path_info = deferred
    if path_info is not None:
        k, v, a, b, path_rows = path_info
        q, _, _, _, _, A_log, dt_bias, entry = replay.args
        gather = lambda x: mx.take(x, path_rows, axis = 1)
        actual_replay = functools.partial(replay.func, gather(q), gather(k), gather(v), gather(a), gather(b),
                                          A_log, dt_bias, entry, **replay.keywords)
        state = actual_replay(mask = mask)[1]
        cache.__dict__["_unsloth_pending_path"] = path_info
    else:
        length = replay.args[0].shape[1]
        actual_replay = replay
        state = replay(mask = _retained_mask(rows, length, mask))[1]
        cache.__dict__.pop("_unsloth_pending_path", None)
    cache.cache[index] = state
    cache.__dict__["_unsloth_pending"] = (state, actual_replay, retained)
    spec = getattr(cache, "_speculation", None)
    if spec is not None:
        spec["initial_state"][index] = state
    return state


def _materialize_all_deferred(store):
    for entry in [item[0] for item in list(store.values())]:
        _materialize_deferred(entry, store)


def _install_deferred_replay(cache, index, replay, retained, mask, rows, path_info = None):
    store = getattr(_VERIFY_STATE, "deferred", None)
    arrays_cls = getattr(sys.modules.get("mlx_vlm.models.cache"), "ArraysCache", None)
    if store is not None and arrays_cls is not None and type(cache) is arrays_cls and type(replay.args[-1]) is mx.array:
        cache.cache[index] = replay.args[-1]
        store[id(cache)] = (cache, index, replay, retained, mask, rows, path_info)
        cache.__dict__["_unsloth_pending"] = None
        cache.__dict__.pop("_unsloth_pending_path", None)
        return True
    if store is not None:
        store.pop(id(cache), None)
    return False


def _replay_tapes(tapes, lengths):
    counts = {lengths} if isinstance(lengths, int) else set(lengths)
    store = getattr(_VERIFY_STATE, "deferred", None)
    retained = None
    for cache, index, replay, mask, folds, has_final in tapes:
        length = replay.args[0].shape[1]  # its own block's: a sized tree's first layers verify more rows than the rest
        # Path-sum leaves the entry state in the final slot, so even a fully accepted block needs replay.
        if counts == {0}:
            continue
        if has_final and counts == {length}:
            if store is not None:
                store.pop(id(cache), None)
            continue
        rows = [lengths] * replay.args[0].shape[0] if isinstance(lengths, int) else lengths
        if folds:
            if retained is None:
                retained = mx.array(rows, mx.uint32)
            if _install_deferred_replay(cache, index, replay, retained, mask, rows):
                continue
        elif store is not None:
            store.pop(id(cache), None)
        cache[index] = replay(mask = _retained_mask(rows, length, mask))[1]
        if folds:  # the next fused block can advance from the replay's own entry instead
            cache._unsloth_pending = (cache[index], replay, retained)


def _fast_commit_taped_single(transaction, tapes, keep):
    if (not transaction._active or transaction._rotating or not tapes
            or keep < 0 or keep > transaction.length or len(tapes) != len(transaction._entries)):
        return False
    arrays_cls = getattr(sys.modules.get("mlx_vlm.models.cache"), "ArraysCache", None)
    if arrays_cls is None:
        return False
    positions = transaction._positions
    if len(positions) + len(transaction._entries) != len(transaction.caches):
        return False
    plans = []
    for (entry, gen), tape in zip(transaction._entries, tapes):
        if tape[0] is not entry or tape[1] != 1 or type(entry) is not arrays_cls or entry.batch_size != 1:
            return False
        spec = entry._speculation
        if spec is None or spec["generation"] != gen or len(entry.cache) != len(spec["initial_state"]):
            return False
        total = spec["length"]
        if keep > total:
            return False
        records = spec["records"]
        # Slot 1 is the recurrent state; every other recorded slot is a window, and unrecorded slots must be untouched.
        st = records.get(1)
        if st is None or st[0] != "states" or (1 if st[1] is None else st[1].shape[1] + 1) != total:
            return False
        if any(before is not after and slot not in records
               for slot, (before, after) in enumerate(zip(spec["initial_state"], entry.cache))):
            return False
        windows = [(slot, record) for slot, record in records.items() if slot != 1]
        if any(not 0 <= slot < len(entry.cache) or record[0] != "window" or record[1].shape[1] - record[2] != total
               for slot, record in windows):
            return False
        plans.append((entry, spec, total, windows, st, tape))
    for cache, read_pos, initial in positions.values():
        adv = read_pos() - initial
        if adv > keep:
            cache.trim(adv - keep)
    store = getattr(_VERIFY_STATE, "deferred", None)
    retained = getattr(_VERIFY_STATE, "retained", None)
    if retained is None and keep > 0:
        retained = mx.array([keep], mx.uint32)
    rows = [keep]
    for entry, spec, total, windows, (_, _, final), (_, index, replay, mask, folds, has_final) in plans:
        initial_state = spec["initial_state"]
        lp, lpa, vl, vla = spec["initial_metadata"]
        for slot, (_, source, width) in windows:
            if keep < total or vl is not None:
                entry.cache[slot] = mx.contiguous(source[:, keep : keep + width])
        if keep == 0:
            entry.cache[1] = initial_state[1]
        else:
            if has_final and keep == total:
                entry.cache[1] = final
                if store is not None:
                    store.pop(id(entry), None)
                entry.__dict__.pop("_unsloth_pending", None)
                entry.__dict__.pop("_unsloth_pending_path", None)
            elif folds and _install_deferred_replay(entry, index, replay, retained, mask, rows):
                pass
            else:
                if store is not None:
                    store.pop(id(entry), None)
                entry.cache[1] = replay(mask = _retained_mask(rows, replay.args[0].shape[1], mask))[1]
                if folds:
                    entry.__dict__["_unsloth_pending"] = (entry.cache[1], replay, retained)
        entry._left_padding = lp
        entry._left_padding_advance = lpa + (keep if lp is not None else 0)
        entry._lengths = vl
        entry._lengths_advance = vla + (keep if vl is not None else 0)
        entry.metadata_revision += 1
        entry._speculation = None
    transaction._active = False
    return True


@functools.cache
def _taped_transaction_class(base):
    def commit_single(self, keep):
        tapes = self.__dict__.get("_unsloth_tapes")
        if tapes and _fast_commit_taped_single(self, tapes, keep):
            self.__dict__.pop("_unsloth_tapes")
            return True
        return False

    def commit(self, lengths):
        lengths = _committed_lengths(lengths)
        if isinstance(lengths, list) and len(lengths) == 1 and commit_single(self, lengths[0]):
            return
        base.commit(self, lengths)
        _replay_tapes(self.__dict__.pop("_unsloth_tapes", ()), lengths)

    def abort(self):
        self.__dict__.pop("_unsloth_tapes", None)
        base.abort(self)

    return type(f"_Taped{base.__name__}", (base,), {"commit": commit, "abort": abort, "_unsloth_commit_single": commit_single})


# A forward entered at `__call__` never sees the transaction, so its taped caches replay on their own commit.
_CACHE_TAPE_CONTRACT = {**_VERIFY_TAPE_CONTRACT, "mlx_vlm.models.cache": {
    **_VERIFY_TAPE_CONTRACT["mlx_vlm.models.cache"], "ArraysCache.start_speculation": "ef020ee767e8a8fc",
    "ArraysCache.abort_speculation": "b029b95363a7f3ff"}}


@functools.cache
def _taped_cache_class(base):
    def commit_speculation(self, lengths, generation = None):
        lengths, speculation = _committed_lengths(lengths), self._speculation
        base.commit_speculation(self, lengths, generation)
        self.__class__ = base
        taped, tapes = self.__dict__.pop("_unsloth_tapes")
        if taped is speculation:  # not a later block this cache started without committing the taped one
            _replay_tapes(tapes, lengths)

    def abort_speculation(self, generation = None):
        base.abort_speculation(self, generation)
        self.__class__ = base
        self.__dict__.pop("_unsloth_tapes", None)

    return type(f"_Taped{base.__name__}", (base,), {"commit_speculation": commit_speculation,
                                                   "abort_speculation": abort_speculation,
                                                   "_unsloth_tape_native": base})


# A verify block's convolution through gated norm in one launch per head, the decode step's arithmetic per row:
# every row's taps, SiLU, q/k norms and gates, then the recurrence over the rows, then every row's gated norm.
_VERIFY_GDN_SOURCE = """
    constexpr uint NT = 32 * TY;
    constexpr uint KEY = Hk * Dk;
    constexpr uint C = 2 * KEY + Hv * Dv;
    constexpr uint W = 2 * Dk + Dv;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tid = sg * 32 + lane;
    uint n = threadgroup_position_in_grid.z;
    uint row = n / Hv;
    uint hv = n % Hv;
    uint hk = hv / (Hv / Hk);
    const uint L = length;
    threadgroup T qs[LMAX * Dk];
    threadgroup T ks[LMAX * Dk];
    threadgroup T vs[LMAX * Dv];
    threadgroup T ys[LMAX * Dv];
    threadgroup float decay[LMAX];
    threadgroup T beta[LMAX];

    {
        // MLX's depthwise_conv_1d over each row's window, then SiLU.
        #pragma clang fp contract(off) reassociate(off)
        for (uint i = tid; i < L * W; i += NT) {
            uint t = i / W, j = i % W;
            uint c = j < Dk ? hk * Dk + j : j < 2 * Dk ? KEY + hk * Dk + j - Dk : 2 * KEY + hv * Dv + j - 2 * Dk;
            float acc = 0.0f;
            for (uint tap = 0; tap < K; ++tap) {
                float product = static_cast<float>(conv_input[(row * (K - 1 + L) + t + tap) * C + c]) * conv_weight[c * K + tap];
                acc = acc + product;
            }
            T conv = static_cast<T>(acc);
            T act = Multiply()(conv, static_cast<T>(Sigmoid()(conv)));
            if (j < Dk) qs[t * Dk + j] = act;
            else if (j < 2 * Dk) ks[t * Dk + j - Dk] = act;
            else vs[t * Dv + j - 2 * Dk] = act;
        }
    }
    if (tid < L) {
        uint gi = (row * L + tid) * Hv + hv;
        PT gate = Add()(static_cast<PT>(a[gi]), static_cast<PT>(dt_bias[hv]));
        float softplus = static_cast<float>(static_cast<PT>(LogAddExp()(gate, static_cast<PT>(0))));
        decay[tid] = Exp()(Multiply()(Negative()(Exp()(static_cast<float>(A_log[hv]))), softplus));
        beta[tid] = Sigmoid()(b[gi]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = sg; r < 2 * L; r += TY) {
        threadgroup T* x = r < L ? qs + r * Dk : ks + (r - L) * Dk;
        if (QK_L2) {
            // qwen4_exp's L2 norm in T, its row sum as MLX's: each lane's four squares, then the simdgroup.
            T vals[4];
            T total = static_cast<T>(0);
            for (int i = 0; i < 4; i++) {
                vals[i] = x[lane * 4 + i];
                total = Add()(Square()(vals[i]), total);
            }
            total = simd_sum(total);
            T inv = Rsqrt()(Add()(total, static_cast<T>(qk_eps[0])));
            for (int i = 0; i < 4; i++) {
                T normed = Multiply()(vals[i], inv);
                x[lane * 4 + i] = r < L ? Multiply()(normed, q_scale[0]) : normed;
            }
            continue;
        }
        T scale = r < L ? q_scale[0] : k_scale[0];
        float thread_x[4];
        float acc = 0;
        for (int i = 0; i < 4; i++) {
            thread_x[i] = x[lane * 4 + i];
            acc += thread_x[i] * thread_x[i];
        }
        acc = simd_sum(acc);
        acc = simd_sum(lane == 0 ? acc : 0.0f);
        float inv = metal::precise::rsqrt(acc / Dk + qk_eps[0]);
        for (int i = 0; i < 4; i++) {
            T normed = static_cast<T>(1) * static_cast<T>(thread_x[i] * inv);
            x[lane * 4 + i] = Multiply()(scale, normed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The block's q, k and v, for the commit to replay a retained prefix from.
    for (uint i = tid; i < L * Dv; i += NT) {
        uint t = i / Dv, d = i % Dv;
        v_out[((row * L + t) * Hv + hv) * Dv + d] = vs[i];
        if (hv % (Hv / Hk) == 0 && d < Dk) {
            q_out[((row * L + t) * Hk + hk) * Dk + d] = qs[t * Dk + d];
            k_out[((row * L + t) * Hk + hk) * Dk + d] = ks[t * Dk + d];
        }
    }

    for (uint dv = sg; dv < Dv; dv += TY) {
        float state[4];
        auto i_state = state_in + (n * Dv + dv) * Dk + lane * 4;
        for (int i = 0; i < 4; ++i) {
            state[i] = static_cast<float>(i_state[i]);
        }
        for (uint t = 0; t < L; ++t) {
            float kv_mem = 0.0f;
            for (int i = 0; i < 4; ++i) {
                state[i] = state[i] * decay[t];
                kv_mem += state[i] * ks[t * Dk + lane * 4 + i];
            }
            kv_mem = simd_sum(kv_mem);
            auto delta = (vs[t * Dv + dv] - kv_mem) * beta[t];
            float out = 0.0f;
            for (int i = 0; i < 4; ++i) {
                state[i] = state[i] + ks[t * Dk + lane * 4 + i] * delta;
                out += state[i] * qs[t * Dk + lane * 4 + i];
            }
            out = simd_sum(out);
            if (lane == 0) {
                ys[t * Dv + dv] = static_cast<T>(out);
            }
        }
        auto o_state = state_out + (n * Dv + dv) * Dk + lane * 4;
        for (int i = 0; i < 4; ++i) {
            o_state[i] = state[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = sg; t < L; t += TY) {
        float acc = 0;
        for (int i = 0; i < 4; i++) {
            float xi = ys[t * Dv + lane * 4 + i];
            acc += xi * xi;
        }
        acc = simd_sum(acc);
        acc = simd_sum(lane == 0 ? acc : 0.0f);
        float inv = metal::precise::rsqrt(acc / Dv + norm_eps[0]);
        for (int i = 0; i < 4; i++) {
            uint d = lane * 4 + i, o = ((row * L + t) * Hv + hv) * Dv + d;
            T normed = norm_weight[d] * static_cast<T>(static_cast<float>(ys[t * Dv + d]) * inv);
            float zf = static_cast<float>(z[o]);
            float gate = SIGMOID_GATE ? Sigmoid()(zf) : Multiply()(zf, Sigmoid()(zf));
            y[o] = static_cast<T>(Multiply()(gate, static_cast<float>(normed)));
        }
    }
"""
# The block after a partly retained one: each row first advances the retained block's entry state over its retained
# steps, the replay's recurrence with no outputs, and writes that state for this block's own commit to replay from.
_VERIFY_GDN_PENDING_LOADS = """
    threadgroup T pending_ks[LMAX * Dk];
    threadgroup T pending_vs[LMAX * Dv];
    threadgroup float pending_decay[LMAX];
    threadgroup T pending_beta[LMAX];
    const uint P = retained[row];
    const uint PL = pending_length;
    for (uint i = tid; i < P * Dk; i += NT) {
        pending_ks[i] = pending_k[((row * PL + i / Dk) * Hk + hk) * Dk + i % Dk];
    }
    for (uint i = tid; i < P * Dv; i += NT) {
        pending_vs[i] = pending_v[((row * PL + i / Dv) * Hv + hv) * Dv + i % Dv];
    }
    if (tid < P) {
        uint gi = (row * PL + tid) * Hv + hv;
        PT gate = Add()(static_cast<PT>(pending_a[gi]), static_cast<PT>(dt_bias[hv]));
        float softplus = static_cast<float>(static_cast<PT>(LogAddExp()(gate, static_cast<PT>(0))));
        pending_decay[tid] = Exp()(Multiply()(Negative()(Exp()(static_cast<float>(A_log[hv]))), softplus));
        pending_beta[tid] = Sigmoid()(pending_b[gi]);
    }
"""
_VERIFY_GDN_PENDING_STEPS = """
        for (uint t = 0; t < P; ++t) {
            float kv_mem = 0.0f;
            for (int i = 0; i < 4; ++i) {
                state[i] = state[i] * pending_decay[t];
                kv_mem += state[i] * pending_ks[t * Dk + lane * 4 + i];
            }
            kv_mem = simd_sum(kv_mem);
            auto delta = (pending_vs[t * Dv + dv] - kv_mem) * pending_beta[t];
            for (int i = 0; i < 4; ++i) {
                state[i] = state[i] + pending_ks[t * Dk + lane * 4 + i] * delta;
            }
        }
        auto a_state = advanced + (n * Dv + dv) * Dk + lane * 4;
        for (int i = 0; i < 4; ++i) {
            a_state[i] = state[i];
        }
"""
_VERIFY_GDN_FOLD_SOURCE = (
    _VERIFY_GDN_SOURCE.replace("    threadgroup T beta[LMAX];\n", "    threadgroup T beta[LMAX];" + _VERIFY_GDN_PENDING_LOADS)
    .replace("        for (uint t = 0; t < L; ++t) {\n", _VERIFY_GDN_PENDING_STEPS[1:] + "        for (uint t = 0; t < L; ++t) {\n"))
# A draft tree's block (`TreeBlock`, row 0 the anchor, rows in preorder): each row's taps follow its path through the
# conv window and the block, and the recurrence runs on from its parent's state, kept where a row has several children.
# Which rows keep or restore a state, and in which slot, sit in registers read once: no index load on the serial scan.
_VERIFY_GDN_TREE_SLOTS = """    uint keeps = 0, restores = 0;
    ulong keep_slot = 0, restore_slot = 0;
    for (uint t = 0; t < L; ++t) {
        keeps |= uint(fork[t] >= 0) << t;
        restores |= uint(back[t] >= 0) << t;
        keep_slot |= ulong(max(fork[t], 0)) << (3 * t);
        restore_slot |= ulong(max(back[t], 0)) << (3 * t);
    }
"""
_VERIFY_GDN_TREE_SOURCE = (
    _VERIFY_GDN_SOURCE.replace(
        "conv_input[(row * (K - 1 + L) + t + tap) * C + c]",
        "conv_input[(int(tap) < int(K - 1) - depth[t] ? tap + depth[t] : K - 1 + path[t * path_shape[1] + depth[t] + tap - (K - 1)]) * C + c]")
    .replace("    threadgroup T ys[LMAX * Dv];\n", "    threadgroup T ys[LMAX * Dv];\n" + _VERIFY_GDN_TREE_SLOTS)
    .replace("        for (uint t = 0; t < L; ++t) {\n            float kv_mem = 0.0f;",
             "        float forks[8][4];\n        for (uint t = 0; t < L; ++t) {\n"
             "            if ((restores >> t) & 1u) for (int i = 0; i < 4; ++i) state[i] = forks[(restore_slot >> (3 * t)) & 7][i];\n"
             "            float kv_mem = 0.0f;")
    .replace("                ys[t * Dv + dv] = static_cast<T>(out);\n            }\n",
             "                ys[t * Dv + dv] = static_cast<T>(out);\n            }\n"
             "            if ((keeps >> t) & 1u) for (int i = 0; i < 4; ++i) forks[(keep_slot >> (3 * t)) & 7][i] = state[i];\n"))
_VERIFY_GDN_TREE_FOLD_SOURCE = (
    _VERIFY_GDN_TREE_SOURCE.replace("    threadgroup T beta[LMAX];\n", "    threadgroup T beta[LMAX];" + _VERIFY_GDN_PENDING_LOADS.replace(
        "    const uint PL = pending_length;\n", "").replace("row * PL + i / Dk", "pending_path[i / Dk]").replace(
        "row * PL + i / Dv", "pending_path[i / Dv]").replace("row * PL + tid", "pending_path[tid]"))
    .replace("        float forks[8][4];\n", _VERIFY_GDN_PENDING_STEPS[1:] + "        float forks[8][4];\n"))


# Carry each query back through its ancestors; the entry-state product and the weighted path values give its output.
def _gdn_pathsum_source(source, pending = ""):
    qkv = source.index("    threadgroup T qs[")
    gates = source.index("    threadgroup float decay[")
    scan = source.index("    for (uint dv = sg;")
    norm = source.index("    for (uint t = sg; t < L; t += TY)")
    prepare = source[gates:scan].replace("threadgroup T* x =", "threadgroup float* x =")
    prepare = prepare.replace("vals[i] = x[lane * 4 + i];", "vals[i] = T(x[lane * 4 + i]);")
    for array in ("qs", "ks"):
        prepare = prepare.replace(f"= {array}[t * Dk + d];", f"= T({array}[t * Dk + d]);")
    return source[:qkv] + """
    static_assert(Dk == Dv, "path-sum uses the key buffer for value corrections");
    threadgroup float qs[LMAX * Dk], ks[LMAX * Dk];
    threadgroup T vs[LMAX * Dv];
""" + prepare + """
    threadgroup float* queries = qs;
    threadgroup float* corrections = ks;
    threadgroup T* ys = vs;
    {
        const uint t = sg;
        float w[4], u[4];
        if (t < L) {
            const auto ancestors = path + t * path_shape[1];
            const int d = depth[t];
            float coefficient[LMAX];
            for (int i = 0; i < 4; ++i) {
                w[i] = static_cast<float>(qs[t * Dk + lane * 4 + i]);
                u[i] = 0.0f;
            }
            for (int j = d; j >= 0; --j) {
                const uint p = d == int(t) ? j : ancestors[j];
                float kw = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    kw += static_cast<float>(ks[p * Dk + lane * 4 + i]) * w[i];
                }
                kw = simd_sum(kw);
                coefficient[j] = kw * static_cast<float>(beta[p]);
                for (int i = 0; i < 4; ++i) {
                    w[i] = (w[i] - static_cast<float>(ks[p * Dk + lane * 4 + i]) * coefficient[j]) * decay[p];
                }
            }
            for (int j = 0; j <= d; ++j) {
                const uint p = d == int(t) ? j : ancestors[j];
                for (int i = 0; i < 4; ++i) {
                    u[i] += coefficient[j] * static_cast<float>(vs[p * Dv + lane * 4 + i]);
                }
            }
        }
        // All Q/K/V reads finish before their storage is reused for FP32 path sums.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < L) {
            for (int i = 0; i < 4; ++i) {
                queries[t * Dk + lane * 4 + i] = w[i];
                corrections[t * Dv + lane * 4 + i] = u[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint TILE = 4;
    for (uint base = sg * TILE; base < Dv; base += TY * TILE) {
        float states[TILE][4];
        for (uint v = 0; v < TILE; ++v) {
            uint dv = base + v;
            auto state = states[v];
            for (int i = 0; i < 4; ++i) {
                state[i] = state_in[(n * Dv + dv) * Dk + lane * 4 + i];
            }
""" + pending + """
        }
        for (uint t = 0; t < L; ++t) {
            for (uint v = 0; v < TILE; ++v) {
                float out = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    out += states[v][i] * queries[t * Dk + lane * 4 + i];
                }
                out = simd_sum(out);
                if (lane == 0) {
                    ys[t * Dv + base + v] = static_cast<T>(out + corrections[t * Dv + base + v]);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

""" + source[norm:]


_VERIFY_GDN_PATHSUM_SOURCE = _gdn_pathsum_source(_VERIFY_GDN_TREE_SOURCE)
_VERIFY_GDN_PATHSUM_FOLD_SOURCE = _gdn_pathsum_source(_VERIFY_GDN_TREE_FOLD_SOURCE, _VERIFY_GDN_PENDING_STEPS)
_VERIFY_GDN_ROWS = 16  # simdgroups per value head: 8 and 32, or two state rows in flight each, measured no faster
# Block rows the threadgroup holds; the row count is an input, so every verify width shares one pipeline build.
_VERIFY_GDN_MAX_ROWS = 16
# The rows of one fused SDPA chunk, where a sparse target's sized draft trees end.
_NATIVE_CAUSAL_ROWS = 8
_EXACT_ATTENTION_MAX_ROWS = 32
# The verifier's own q/k normalization keeps 1e-6; the loader's replacement uses the layer's.
_VERIFY_QK_EPS = {"abddec205f64acc5": lambda layer: 1e-6,
                  "4fa05fbe449bee52": lambda layer: _NORMALIZE_QK_EPS.get(
                      _ast_fingerprint(type(layer)._normalize_qk), lambda width: None)(layer.head_k_dim)}
_VERIFY_GDN_CONTRACT = {
    "mlx_vlm.models.qwen3_5.speculative_verifier": {
        "Qwen3_5BatchInvariantForward._normalize_gated_delta_qk": tuple(_VERIFY_QK_EPS)},
    "mlx_vlm.models.qwen3_5.language": {"Qwen3_5RMSNormGated.__call__": "7c0c74be3b59d596",
                                       "_precise_swiglu": "d5cc9afa38657b66"},
    "mlx_vlm.models.qwen3_5.gated_delta": {"_compute_g_beta": "1185629ef7a77fba", "compute_g": "837fdb794c06f7f5",
                                           "_make_gated_delta_with_states_kernel": "95debad27edcc930"},
    "mlx.nn": {"silu": "78867fdb7e42731c", "softplus": "4d48a9bee57aeadd", "Conv1d.__call__": "e6c4e02415104dd1"},
}
# qwen4_exp's L2 q/k norm, epsilon after the sum, and its sigmoid or SiLU gated norm. The normalization is
# compiled, which leaves no globals to pin: the contract pins its name and `_QWEN4_QK_NORM` its body.
_QWEN4_VERIFY_GDN_CONTRACT = {**_VERIFY_GDN_CONTRACT, "mlx_vlm.models.qwen4_exp.language": {
    "Qwen4ExpBatchInvariantForward._normalize_gated_delta_qk": "e6ee65b778220bf3",
    "_qwen4_normalize_gated_delta_qk": None, "Qwen4ExpRMSNormGated.__call__": "46820c5ac7651e4c"}}
_QWEN4_QK_NORM = "405c5c572ed60e76"


def _qwen3_5_qk_eps(normalize):
    return _VERIFY_QK_EPS.get(_ast_fingerprint(normalize))


def _qwen4_qk_eps(normalize):
    compiled = normalize.__globals__.get("_qwen4_normalize_gated_delta_qk")
    return (lambda layer: 1e-6) if _ast_fingerprint(compiled) == _QWEN4_QK_NORM else None


_VERIFY_GDN_VERDICTS = {}
_VERIFY_GDN_FOLDS = {}


class _GDNConvWindow:
    # ArraysCache retains a slice of the concatenated inputs when a token prefix commits.
    def __init__(self, prefix, current):
        self.prefix, self.current = prefix, current
        self.shape = (prefix.shape[0], prefix.shape[1] + current.shape[1], prefix.shape[2])
        self.dtype = current.dtype

    def __getitem__(self, indices):
        batch, steps = indices
        start, stop, _ = steps.indices(self.shape[1])
        width = self.prefix.shape[1]
        if start >= width:
            return self.current[batch, start - width : stop - width]
        if stop <= width:
            return self.prefix[batch, start : stop]
        return mx.concatenate([self.prefix[batch, start:], self.current[batch, : stop - width]], axis = 1)


@functools.cache
def _verify_gdn_kernel(fold = False, split = False):
    try:
        header = mx.metal.is_available() and nax._mlx_kernel_header("unary_ops.h")
        binary = header and nax._mlx_kernel_header("binary_ops.h")
        source = _VERIFY_GDN_FOLD_SOURCE if fold else _VERIFY_GDN_SOURCE
        if split:
            address = "conv_input[(row * (K - 1 + L) + t + tap) * C + c]"
            assert source.count(address) == 1
            source = source.replace(address, "(t + tap < K - 1 ? prefix[(row * (K - 1) + t + tap) * C + c]"
                                             " : conv_input[(row * L + t + tap - (K - 1)) * C + c])")
        return binary and mx.fast.metal_kernel(
            name = "unsloth_gated_delta_verify_block" + "_folded" * fold + "_split" * split,
            input_names = ["conv_input", *(["prefix"] if split else []), "conv_weight", "a", "b", "A_log", "dt_bias", "z", "norm_weight", "q_scale",
                           "k_scale", "qk_eps", "norm_eps", "state_in", "length",
                           *(("pending_k", "pending_v", "pending_a", "pending_b", "retained", "pending_length") if fold else ())],
            output_names = ["y", "state_out", "q_out", "k_out", "v_out", *(("advanced",) if fold else ())],
            header = header + binary,
            compile_options = {"math_mode": "safe"}, source = source,
        ) or None
    except (AttributeError, TypeError):
        return None


@functools.cache
def _verify_gdn_tree_kernel(fold = False, pathsum = False, split = False):
    header = nax._mlx_kernel_header("unary_ops.h") + nax._mlx_kernel_header("binary_ops.h")
    source = ((_VERIFY_GDN_PATHSUM_FOLD_SOURCE if fold else _VERIFY_GDN_PATHSUM_SOURCE) if pathsum else
              (_VERIFY_GDN_TREE_FOLD_SOURCE if fold else _VERIFY_GDN_TREE_SOURCE))
    if split:
        address = ("conv_input[(int(tap) < int(K - 1) - depth[t] ? tap + depth[t] : "
                   "K - 1 + path[t * path_shape[1] + depth[t] + tap - (K - 1)]) * C + c]")
        assert source.count(address) == 1
        # The path width is a template constant here: its shape buffer would take the folded kernel past 31 buffers.
        source = source.replace(address, "(int(tap) < int(K - 1) - depth[t] ? prefix[(tap + depth[t]) * C + c] : "
                                         "conv_input[path[t * PW + depth[t] + tap - (K - 1)] * C + c])")
    return mx.fast.metal_kernel(
        name = "unsloth_gated_delta_verify_tree" + "_pathsum" * pathsum + "_folded" * fold + "_split" * split,
        input_names = ["conv_input", *(["prefix"] if split else []), "conv_weight", "a", "b", "A_log", "dt_bias", "z", "norm_weight", "q_scale",
                       "k_scale", "qk_eps", "norm_eps", "state_in", "length", "depth", "path", *(() if pathsum else ("fork", "back")),
                       *(("pending_k", "pending_v", "pending_a", "pending_b", "retained", "pending_path") if fold else ())],
        output_names = ["y", *(() if pathsum else ("state_out",)), "q_out", "k_out", "v_out", *(("advanced",) if fold else ())], header = header,
        compile_options = {"math_mode": "safe"}, source = source)


@functools.cache
def _gdn_chain_path(length):
    depth = attention._invariant_depths(length)
    path = mx.contiguous(mx.broadcast_to(depth, (length, length)))
    mx.eval(path)
    return depth, path


def _verify_gdn_launch(conv_input, weight, a, b, A_log, dt_bias, z, norm_weight, qk_eps, eps, state, key_heads,
                       pending, l2 = False, sigmoid = False, tree = None, pathsum = False):
    B, L, value_heads, Dv = z.shape
    Dk, dtype = state.shape[-1], conv_input.dtype
    q_scale, k_scale, qk_norm_eps, norm_eps = _decode_step_scalars(Dk, dtype, qk_eps, eps)
    if l2:  # q's one scale is k's RMSNorm one, the head width's -1/2 power in T
        q_scale = k_scale
    extra = [state.shape] if pending else []
    if pathsum:
        kernel = _verify_gdn_tree_kernel(bool(pending), True, split = isinstance(conv_input, _GDNConvWindow))
        rows = _gdn_chain_path(L) if tree is None else (tree.depth, tree.path)
    else:
        kernel = (_verify_gdn_kernel(bool(pending), isinstance(conv_input, _GDNConvWindow))
                  if tree is None else _verify_gdn_tree_kernel(bool(pending), split = isinstance(conv_input, _GDNConvWindow)))
        rows = () if tree is None else tree
    final_shape = [] if pathsum else [state.shape]
    conv_operands = ((conv_input.current, conv_input.prefix) if isinstance(conv_input, _GDNConvWindow)
                     else (conv_input,))
    outputs = kernel(
        inputs = [*conv_operands, weight, a, b, A_log, dt_bias, z, norm_weight, q_scale, k_scale, qk_norm_eps, norm_eps,
                  state, L, *rows, *pending],
        template = [("T", dtype), ("PT", a.dtype if a.dtype == dt_bias.dtype else mx.float32), ("K", weight.shape[1]),
                    ("LMAX", _VERIFY_GDN_MAX_ROWS), ("Hk", key_heads), ("Hv", value_heads), ("Dk", Dk), ("Dv", Dv),
                    ("TY", _VERIFY_GDN_ROWS), ("QK_L2", l2), ("SIGMOID_GATE", sigmoid),
                    *([("PW", tree.path.shape[1])] if tree is not None and len(conv_operands) == 2 else [])],
        grid = (32, _VERIFY_GDN_ROWS, B * value_heads), threadgroup = (32, _VERIFY_GDN_ROWS, 1),
        output_shapes = [z.shape, *final_shape, (B, L, key_heads, Dk), (B, L, key_heads, Dk), z.shape, *extra],
        output_dtypes = [dtype, *(state.dtype for _ in final_shape), dtype, dtype, dtype, *(state.dtype for _ in extra)],
    )
    if pathsum:
        y, q, k, v, *advanced = outputs
        return y, advanced[0] if advanced else state, q, k, v, *advanced
    return outputs


def _verify_gdn_block(*args, l2 = False, sigmoid = False, tree = None, pathsum = False):
    return _verify_gdn_launch(*args, (), l2, sigmoid, tree, pathsum)


def _verify_gdn_folded_block(*args, pending, l2 = False, sigmoid = False, tree = None, pathsum = False):
    """`_verify_gdn_block` from the entry state of a block whose retained prefix was not replayed yet, given that
    block's k, v, a, b and each row's retained count; it also returns the state after that prefix. Below a draft tree,
    `pending` also names the block rows the retained path took."""
    k, v, a, b, rows, *path = pending
    return _verify_gdn_launch(*args, (k, v, a, b, rows, *(path or [k.shape[1]])), l2, sigmoid, tree, pathsum)


_PATHSUM_PROBE_KEY = "gdn_pathsum_fold_v2:" + hashlib.sha256(
    (_VERIFY_GDN_PATHSUM_SOURCE + _VERIFY_GDN_PATHSUM_FOLD_SOURCE).encode()).hexdigest()[:12]


def probe_gdn_pathsum(l2 = False, sigmoid = False):
    D, K, L, Hk = 128, 4, 16, 16
    paths = [[*range(i + 1)] if i < 8 else [0, *range(8, i + 1)] for i in range(L)]
    tree = TreeBlock(mx.array([len(p) - 1 for p in paths], mx.int32),
                     mx.array([p + [0] * (L - len(p)) for p in paths], mx.int32), None, None)
    for dtype, Hv in itertools.product((mx.bfloat16, mx.float16), (32, 48)):
        C = (2 * Hk + Hv) * D
        rand = lambda seed, *shape: mx.random.normal(shape, key = mx.random.key(seed)).astype(dtype)
        conv, weight = rand(0, 1, K - 1 + L, C), rand(1, C, K)
        a, b, z = rand(2, 1, L, Hv), rand(3, 1, L, Hv), rand(4, 1, L, Hv, D)
        state = 0.1 * rand(5, 1, Hv, D, D).astype(mx.float32)
        gates, bias, norm = rand(6, Hv), rand(7, Hv), rand(8, D)

        def block(rows, tree = None, pathsum = True, entry = state, pending = None, window = False):
            taps = conv[:, mx.array([*range(K - 1), *(K - 1 + i for i in rows)])]
            taps = _GDNConvWindow(taps[:, : K - 1], taps[:, K - 1 :]) if window else taps
            args = (taps, weight, a[:, rows], b[:, rows], gates, bias, z[:, rows], norm, 1e-6, 1e-6, entry, Hk)
            if pending is None:
                return _verify_gdn_block(*args, tree = tree, pathsum = pathsum, l2 = l2, sigmoid = sigmoid)
            return _verify_gdn_folded_block(*args, tree = tree, pathsum = pathsum, pending = pending, l2 = l2, sigmoid = sigmoid)

        rows = list(range(L))
        chain, stock = block(rows), block(rows, pathsum = False)
        assert all(mx.array_equal(x.view(mx.uint8), y.view(mx.uint8)).item() for x, y in zip(chain[2:], stock[2:]))
        delta = mx.abs(chain[0].astype(mx.float32) - stock[0].astype(mx.float32))
        assert delta.max().item() <= 0.02 * mx.abs(stock[0]).max().item()
        for width in range(3, L):
            assert mx.array_equal(block(rows[:width])[0].view(mx.uint8), chain[0][:, :width].view(mx.uint8)).item()
        fork = block(rows, tree)[0].view(mx.uint8)
        assert mx.array_equal(fork, block(rows, tree)[0].view(mx.uint8)).item()
        for path in (paths[7], paths[-1]):
            assert mx.array_equal(fork[:, path], block(path)[0].view(mx.uint8)).item()
        pending = (*chain[3:5], a, b)
        retained, path = mx.array([3], mx.uint32), mx.array([0, 8, 9], mx.int32)
        advanced = block(rows, pathsum = False, pending = (*(x[:, path] for x in pending), retained))[-1]
        folded = block(rows, tree, pending = (*pending, retained, path))
        assert mx.array_equal(advanced.view(mx.uint8), folded[-1].view(mx.uint8)).item()
        assert mx.array_equal(block(rows, tree, entry = advanced)[0].view(mx.uint8), folded[0].view(mx.uint8)).item()
        if l2:
            assert mx.array_equal(block(rows, tree, window = True)[0].view(mx.uint8), fork).item()
            assert all(mx.array_equal(x.view(mx.uint8), y.view(mx.uint8)).item() for x, y in zip(
                block(rows, tree, pending = (*pending, retained, path), window = True), folded))


# Under Fast Verify, qwen4_exp's draft trees verify on the path-sum kernel: its chains keep the scan.
_TREE_PATHSUM_PROBE_KEY = "gdn_tree_pathsum_v2:" + _PATHSUM_PROBE_KEY.split(":")[1]


def _probe_tree_pathsum_fp32():
    from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update_with_states
    from mlx_vlm.models.qwen4_exp.language import _qwen4_normalize_gated_delta_qk
    D, K, Hk, f32 = 128, 4, 16, lambda x: x.astype(mx.float32)
    for parents, dtype, Hv in itertools.product(([-1, *range(7), 0, *range(8, 15)], [-1, 0, 0, 1, 1, 2, 3, 3]),
                                                (mx.bfloat16, mx.float16), (32, 48)):
        paths = []
        for row, parent in enumerate(parents):
            paths.append((paths[parent] if parent >= 0 else []) + [row])
        L, C = len(parents), (2 * Hk + Hv) * D
        rand = lambda seed, *shape: mx.random.normal(shape, key = mx.random.key(seed)).astype(dtype)
        conv, weight = rand(0, 1, K - 1 + L, C), rand(1, C, K)
        a, b, z = rand(2, 1, L, Hv), rand(3, 1, L, Hv), rand(4, 1, L, Hv, D)
        state = 0.1 * rand(5, 1, Hv, D, D).astype(mx.float32)
        gates, bias, norm = rand(6, Hv), rand(7, Hv), rand(8, D)

        def taps(rows):
            return conv[:, mx.array([*range(K - 1), *(K - 1 + i for i in rows)])]

        def scan(rows):
            return _verify_gdn_block(taps(rows), weight, a[:, rows], b[:, rows], gates, bias, z[:, rows], norm, 1e-6, 1e-6,
                                     state, Hk, l2 = True, sigmoid = True)[0][:, -1]

        def reference(rows):
            x = nn.silu(mx.conv1d(f32(taps(rows)), f32(weight)[..., None], groups = C))
            q, k, v = [y.reshape(1, len(rows), h, D) for y, h in zip(mx.split(x, [Hk * D, 2 * Hk * D], -1), (Hk, Hk, Hv))]
            q, k = _qwen4_normalize_gated_delta_qk(q, k)
            out = gated_delta_update_with_states(q, k, v, f32(a)[:, rows], f32(b)[:, rows], f32(gates), f32(bias), state,
                                                 use_kernel = False, state_steps = 0)[0]
            return (mx.fast.rms_norm(out, f32(norm), 1e-6) * mx.sigmoid(f32(z)[:, rows]))[:, -1]

        tree = TreeBlock(mx.array([len(p) - 1 for p in paths], mx.int32), mx.array([p + [0] * (L - len(p)) for p in paths], mx.int32), None, None)
        pathsum = _verify_gdn_block(taps(range(L)), weight, a, b, gates, bias, z, norm, 1e-6, 1e-6, state, Hk,
                                    l2 = True, sigmoid = True, tree = tree, pathsum = True)[0]
        ref = mx.stack([reference(p) for p in paths], axis = 1)
        error = lambda y: mx.abs(f32(y) - ref).max().item()
        scale, scanned = mx.abs(ref).max().item(), error(mx.stack([scan(p) for p in paths], axis = 1))
        # A broken kernel lands orders of magnitude off float32 ops, where the scan's own error is its output rounding.
        assert scanned <= scale / 32 and error(pathsum) <= max(4 * scanned, scale / 256)


def probe_gdn_tree_pathsum():
    probe_gdn_pathsum(l2 = True, sigmoid = True)
    _probe_tree_pathsum_fp32()


@functools.cache
def _tree_pathsum_ready():
    return nax.kernel_probe_passed(_TREE_PATHSUM_PROBE_KEY, __name__, "probe_gdn_tree_pathsum", mx.metal.is_available)


def _pathsum_head_layout(key_heads, value_heads):
    return (isinstance(key_heads, int) and isinstance(value_heads, int) and key_heads > 0
            and value_heads in (2 * key_heads, 3 * key_heads)
            and value_heads * 128 * 128 <= 1 << 32
            and (2 * key_heads + value_heads) * 128 * (_VERIFY_GDN_MAX_ROWS + 3) <= 1 << 31)


def _pathsum_verify_supported(language_model):
    # This also admits half-history attention when fused GDN is disabled.
    args = getattr(language_model, "args", None)
    if not _pathsum_head_layout(getattr(args, "linear_num_key_heads", None),
                                getattr(args, "linear_num_value_heads", None)):
        return False
    heads, kv = getattr(args, "num_attention_heads", None), getattr(args, "num_key_value_heads", None)
    if not (isinstance(heads, int) and isinstance(kv, int) and 0 < kv <= heads and heads % kv == 0
            and getattr(args, "head_dim", None) == 256):
        return False
    tensor_units = nax.nax_available()
    if not tensor_units:
        modes = {getattr(p, "mode", None) for p in language_model.model.modules()
                 if isinstance(p, nn.Linear) or hasattr(p, "bits") and not isinstance(p, nn.QuantizedEmbedding)}
        if modes != {"affine"}:
            return False
    return (nax.kernel_probe_passed(_PATHSUM_PROBE_KEY, __name__, "probe_gdn_pathsum", attention.invariant_attention_available)
            and (not tensor_units or nax.kernel_probe_passed(
                attention.INVARIANT_HALF_PROBE_KEY, attention.__name__, "probe_invariant_half_attention")))


def _pathsum_rows(rows):
    return rows > _LANE_LOW_ROWS and getattr(_VERIFY_STATE, "pathsum", False)


def _verify_invariant_attention(rows):
    return attention.invariant_half_attention if _pathsum_rows(rows) and nax._nax_gpu() else attention.invariant_attention


class _TreeRows:
    """A tree block's attention cache, keeping the keys and values the block appends: `tree_commit` writes a path's rows from
    them, as reading them back from the cache would have its write copy the buffers whole."""

    def __init__(self, cache):
        self._cache = cache

    def __getattr__(self, name):
        return getattr(self._cache, name)

    def update_and_fetch(self, keys, values):
        self._cache._unsloth_tree_rows = keys, values
        return self._cache.update_and_fetch(keys, values)


def _path_window(tree, width):
    """Per row, its path's last `width` rows, oldest first, indexed into a `width - 1` row window and the block."""
    back = tree.depth[:, None] - mx.arange(width - 1, -1, -1)[None]
    ancestors = mx.take_along_axis(tree.path, mx.maximum(back, 0), axis = 1)
    return mx.where(back < 0, width - 1 + back, width - 1 + ancestors)


class _PathHistory:
    """A cache holding one row per tree row: that row's path history, for a module that reads its window off slot 3."""
    def __init__(self, history):
        self.history = history

    def __getitem__(self, index):
        return self.history

    def update_window(self, index, source, width):
        pass


def _qwen4_group_norm_fits(norm):
    language, bindings, group = sys.modules.get("mlx_vlm.models.qwen4_exp.language"), _QWEN4_PREFILL_BINDINGS[0], getattr(norm, "group_size", None)
    return (language is not None and bindings is not None and type(norm).__call__ is language.Qwen4ExpRMSNorm.__call__
            and not norm.training and group and 1024 < group <= 4096 and not group % 128 and norm.weight.ndim == 1
            and not norm.weight.size % group and _verify_bindings_intact(bindings))


def _qwen4_group_norm(norm, x):
    """`norm(x)` in one launch, once that shape matched the native norm bit for bit (MLX's reduction varies with rows)."""
    if x.dtype not in _HALF or x.shape[-1] != norm.weight.size:
        return norm(x)
    key = ("group norm", x.shape, x.dtype, norm.weight.dtype, norm.group_size)
    return _qwen4_verified(key, lambda: _qwen4_hc_norm(x, norm.weight, norm.group_size, norm.eps), lambda: norm(x), "group norm")


class _TreePLE:
    def __init__(self, module, tree):
        self._module, self._tree, self._paths = module, tree, None
        self.ple_embedding = functools.partial(self._ngram, module.ple_embedding)
        for name in ("norm_key", "norm_query", "norm_conv"):
            if _qwen4_group_norm_fits(norm := getattr(module, name, None)):
                setattr(self, name, functools.partial(_qwen4_group_norm, norm))

    def __getattr__(self, name):
        return getattr(self._module, name)

    def _window(self, width):
        # The n-gram and conv windows share their path rows: derive both from the wider one.
        widest = max(self._module.short_conv_state_len, self._module.ple_embedding.context_len) + 1
        if self._paths is None:
            self._paths = _path_window(self._tree, widest)
        return self._paths if width == widest else self._paths[:, widest - width :] - (widest - width)

    def _ngram(self, ngram, input_ids, cache):
        ids, context = input_ids.astype(mx.int64), cache[3]
        if context is None:
            context = mx.full((1, ngram.context_len), ngram.eos_token_id, mx.int64)
        history = mx.concatenate([context, ids], axis = 1)
        cache.update_window(3, history, ngram.context_len)
        paths = mx.take(history[0], self._window(ngram.context_len + 1), axis = 0)
        hashed = _tree_ple_hashed(ngram, paths)
        if hashed is not None:
            return hashed
        rows = ngram(paths[:, -1:], _PathHistory(paths[:, :-1]))
        return rows.reshape(1, *rows.shape[::2])

    def _short_conv(self, x, cache):
        module, state = self._module, cache[2]
        width = module.short_conv_state_len
        if state is None:
            state = mx.zeros((1, width, x.shape[-1]), dtype = x.dtype)
        window = mx.concatenate([state, x], axis = 1)
        cache.update_window(2, window, width)
        rows = nn.silu(module.conv1d(mx.take(window[0], self._window(width + 1), axis = 0)))
        return rows.reshape(1, *rows.shape[::2])


def _tree_layer_held(layer, cache, held):
    indexer = getattr(getattr(layer, "self_attn", None), "indexer", None)
    return (id(cache) in held and ("ple" not in layer or (id(cache), "ple") in held)
            and (indexer is None or (id(cache), "index") in held))


def _qsa_tree_sparse(indexer, past):
    return past + 1 >= (indexer.block_topk + 1) * indexer.compress_ratio


def _qsa_tree_fits(attention, cache, rows):
    # Below the indexer's sparse start every row attends its whole prefix, so a tree's rows can each attend their path.
    # Past it, once every row is past it, each row selects and attends along its path where load admitted those kernels.
    indexer, past = attention.indexer, getattr(cache, "index_offset", getattr(cache, "offset", None))
    if type(past) is not int:
        return False
    if past + rows < (indexer.block_topk + 1) * indexer.compress_ratio:
        return True
    language = sys.modules.get(_QSA_LANGUAGE)
    if (not _qsa_tree_sparse(indexer, past) or language is None or type(cache) is not language.QSAKVCache
            or cache.keys is None or _invariant_attention_held(attention) or _qsa_tree_routes() is None):
        return False
    geometry, route = _qsa_tree_geometry(attention, cache.keys.dtype), _qsa_tree_kernel_picks(indexer)
    verdicts = [verdict for (key, width, picks), verdict in _QSA_TREE_VERDICTS.items()
                if key == geometry and picks == route and width <= rows]
    return _QSA_TREE_VERDICTS.get((geometry, rows, route), False) and all(verdicts)


def tree_verify_fits(language_model, cache, rows) -> bool:
    layers = getattr(getattr(language_model, "model", None), "layers", ())
    return all(_qsa_tree_fits(attention, entry, rows) for layer, entry in zip(layers, cache)
               if getattr(attention := getattr(layer, "self_attn", None), "indexer", None) is not None)


def _tree_attention(queries, keys, values, scale, tree, invariant):
    if invariant:
        return _verify_invariant_attention(queries.shape[2])(queries, keys, values, scale, tree.depth, tree.path)
    length, gqa, mask = queries.shape[2], queries.shape[1] // keys.shape[1], _tree_mask(tree, keys.shape[2])
    prefix = keys.shape[2] - length
    # The row chunks `_native_causal_attention` takes where it chunks a chain block; elsewhere launches differ.
    chunks = _causal_chunks(gqa, queries.shape[-1], prefix, length, min(8, 32 // gqa), attention.mlx_setting("MLX_SDPA_BLOCKS", 0))
    return mx.concatenate([mx.fast.scaled_dot_product_attention(
        queries[:, :, start : start + rows], keys[:, :, : prefix + start + rows], values[:, :, : prefix + start + rows],
        scale = scale, mask = mask[start : start + rows, : prefix + start + rows]) for start, rows in chunks], axis = 2)


def _tree_mask(tree, length):
    cached = _VERIFY_STATE.tree_mask
    if cached is not None and cached[0] is tree and cached[1] == length:
        return cached[2]
    rows = tree.depth.size
    taken = mx.arange(tree.path.shape[1])[None] <= tree.depth[:, None]
    ancestors = mx.any((tree.path[..., None] == mx.arange(rows)) & taken[..., None], axis = 1)
    mask = mx.concatenate([mx.ones((rows, length - rows), mx.bool_), ancestors], axis = 1)
    _VERIFY_STATE.tree_mask = (tree, length, mask)
    return mask


def _verify_gdn_fits(layer, inputs, mask, cache):
    """Whether the fused block can take this unmasked block, before its projections run."""
    length = inputs.shape[1]
    return (2 <= length <= _VERIFY_GDN_MAX_ROWS and cache is not None
            and getattr(cache, "history_capacity", 0) == length and _gdn_block_fits(layer, inputs, mask, cache))


def _decode_gdn_fits(layer, inputs, mask, cache):
    """Whether the fused block can take this unmasked one-row step of a plain cache, before its projections run."""
    arrays = sys.modules.get("mlx_vlm.models.cache")
    arrays = getattr(arrays, "ArraysCache", None)
    if (inputs.ndim != 3 or inputs.shape[1] != 1 or arrays is None or not isinstance(cache, arrays)
            or getattr(cache, "history_capacity", 0)
            or any(getattr(arrays, name, None) is None or getattr(type(cache), name, None) is not getattr(arrays, name)
                   or name in vars(cache)
                   for name in ("update_window", "update_recurrent"))
            or not _gdn_block_fits(layer, inputs, mask, cache)):
        return False
    conv_state = cache[0]
    return (conv_state is not None and cache[1] is not None and conv_state.dtype == inputs.dtype
            and conv_state.shape == (inputs.shape[0], layer.conv_kernel_size - 1, layer.conv_dim))


_GDN_PARAM_DTYPES = (mx.float32, mx.bfloat16, mx.float16)


def _gdn_block_fits(layer, inputs, mask, cache):
    if mask is not None or cache is None or layer.training or inputs.dtype not in (mx.bfloat16, mx.float16):
        return False
    checks = getattr(_VERIFY_STATE, "verify_checks", None)
    if checks is not None:
        is_gpu = checks.get("is_gpu")
        if is_gpu is None:
            is_gpu = checks["is_gpu"] = (mx.default_device() == mx.gpu)
        if not is_gpu:
            return False
    elif mx.default_device() != mx.gpu:
        return False
    batch = inputs.shape[0]
    K, Dk, Dv, Hv = layer.conv_kernel_size, layer.head_k_dim, layer.head_v_dim, layer.num_v_heads
    if Dk != 128 or Dv != 128 or not 2 <= K <= 8 or Hv % layer.num_k_heads:
        return False
    state = cache[1]
    if state is not None and (state.shape != (batch, Hv, Dv, Dk) or state.dtype != mx.float32):
        return False
    conv, norm = dict.get(layer, "conv1d"), dict.get(layer, "norm")
    if conv is None:
        conv = layer.conv1d
    if norm is None:
        norm = layer.norm
    if checks is not None:
        norms = checks.get("gdn_norms")
        if norms is None:
            norms = checks["gdn_norms"] = tuple(
                getattr(sys.modules.get(family.language), family.gdn_norm, None)
                for family in SPECULATIVE_FAMILIES.values())
    else:
        norms = tuple(
            getattr(sys.modules.get(family.language), family.gdn_norm, None)
            for family in SPECULATIVE_FAMILIES.values())
    if type(conv) is not nn.Conv1d or "bias" in conv or type(norm) not in norms:
        return False
    conv_w = dict.get(conv, "weight")
    norm_w = dict.get(norm, "weight")
    a_log, dt_bias = dict.get(layer, "A_log"), dict.get(layer, "dt_bias")
    if conv_w is None or norm_w is None or a_log is None or dt_bias is None:
        conv_w, norm_w, a_log, dt_bias = conv.weight, norm.weight, layer.A_log, layer.dt_bias
    cd = layer.conv_dim
    return (conv_w.shape == (cd, K, 1) and conv_w.dtype == inputs.dtype and conv.groups == cd
            and (conv.stride, conv.padding, conv.dilation) == (1, 0, 1)
            and norm_w.shape == (Dv,) and norm_w.dtype == inputs.dtype
            and a_log.shape == (Hv,) and dt_bias.shape == (Hv,)
            and a_log.dtype in _GDN_PARAM_DTYPES and dt_bias.dtype in _GDN_PARAM_DTYPES)


def _verify_gdn_folded(key, folded, fused, entry):
    """`folded()` once `key`'s first fold matched `fused(entry)` and `entry` bit for bit; until then `fused(entry)`
    and `entry`, which a failed key keeps for good."""
    verdict = _VERIFY_GDN_FOLDS.get(key)
    if verdict:
        return folded()
    reference = (*fused(entry), entry)
    if verdict is None:
        _staged_ready()
        try:
            verdict = _settled(all(x.dtype == y.dtype and x.shape == y.shape
                                   and mx.array_equal(x.view(mx.uint8), y.view(mx.uint8)).item()
                                   for x, y in zip(reference, folded())))
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            if str(error).startswith("[metal::Device] Unable to "):
                _VERIFY_GDN_FOLDS[key] = False
        else:
            _VERIFY_GDN_FOLDS[key] = verdict
            if not verdict:
                logger.warning("advancing a fused verify block over the retained prefix of the one before differs "
                               "from replaying that prefix for %s; the replay stays in use there", key)
    return reference


def _verify_gdn(self, layer, inputs, cache, route, with_states, qk_eps, l2 = False, split_window = False):
    """The verifier's `_gated_delta` for a block `_verify_gdn_fits` took, its convolution through gated norm fused
    once a first block matched the stock ops bit for bit; the commit replays the kernel's q/k/v like a taped block's.
    A block on a partly retained one's unevaluated replay starts from that block's entry state instead, once a first
    such block matched."""
    batch, length, _ = inputs.shape
    K, Dv, Hk = layer.conv_kernel_size, layer.head_v_dim, layer.num_k_heads
    mixed_qkv, z, b, a = self._linears((layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a), inputs)
    z = z.reshape(batch, length, -1, Dv)
    conv_state = cache[0]
    if conv_state is None or conv_state.shape[0] != batch:
        conv_state = mx.zeros((batch, K - 1, layer.conv_dim), dtype = inputs.dtype)
    dtype = mixed_qkv.dtype
    if conv_state.dtype != dtype:
        dtype = mx.result_type(conv_state, mixed_qkv)
    tree = getattr(_VERIFY_STATE, "tree", None)
    sigmoid = getattr(layer.norm, "activation", None) == "sigmoid"
    fits = all(t.dtype == dtype for t in (z, a, b)) and a.shape == b.shape == (batch, length, layer.num_v_heads)
    pathsum_fits = (K == 4 and _pathsum_head_layout(Hk, layer.num_v_heads)
                    and layer.A_log.dtype == layer.dt_bias.dtype == dtype == inputs.dtype)
    tree_pathsum = (pathsum_fits and tree is not None and l2 and sigmoid and getattr(_VERIFY_STATE, "lane", False)
                    and not getattr(_VERIFY_STATE, "lane_low", False) and _tree_pathsum_ready())
    pathsum = tree_pathsum or pathsum_fits and _pathsum_rows(length) and not l2 and not sigmoid
    lengths = cache.lengths
    channels = 2 * Hk * layer.head_k_dim + layer.num_v_heads * Dv
    split = (split_window and batch == 1 and length >= K - 1 and (not pathsum or tree_pathsum)
             and lengths is None and conv_state.shape == (batch, K - 1, channels)
             and mixed_qkv.shape == (batch, length, channels) and conv_state.dtype == mixed_qkv.dtype)
    conv_input = (_GDNConvWindow(conv_state, mixed_qkv) if split
                  else mx.concatenate([conv_state, mixed_qkv], axis=1))
    cache.update_window(0, conv_input, K - 1, lengths = lengths)
    deferred_store = getattr(_VERIFY_STATE, "deferred", None)
    deferred = None if deferred_store is None else deferred_store.get(id(cache))
    geometry = (length, Hk, layer.num_v_heads, K, dtype, a.dtype, b.dtype, layer.A_log.dtype, layer.dt_bias.dtype,
                qk_eps, layer.norm.eps, split)
    if deferred is not None:
        _, _, d_replay, d_rows, _, _, d_path = deferred
        initial = cache.cache[1]
        key = (*geometry, getattr(initial, "dtype", None), l2, sigmoid)
        verdict = _VERIFY_GDN_VERDICTS.get(key)
        _, pending_k, pending_v, pending_a, pending_b, A_log, dt_bias, pending_entry = d_replay.args
        can_defer = (fits and verdict and _TAPE_VERDICTS.get(verdict)
                     and (d_path is None or tree is not None or pathsum)
                     and A_log is layer.A_log and dt_bias is layer.dt_bias and pending_k.dtype == dtype
                     and (pending_a.dtype, pending_b.dtype) == (a.dtype, b.dtype))
        if can_defer:
            retained = (pending_k, pending_v, pending_a, pending_b, d_rows)
            if tree is not None or pathsum:
                retained = ((*retained[:4], d_rows, attention._invariant_depths(pending_k.shape[1]))
                            if d_path is None else (*d_path[:4], d_rows, d_path[4]))
            fold_key = (*key, *(("pathsum",) if pathsum else ()), retained[0].shape[1], tree is not None)
            if _VERIFY_GDN_FOLDS.get(fold_key) is True:
                cache.__dict__.pop("_unsloth_pending", None)
                cache.__dict__.pop("_unsloth_pending_path", None)
                block = lambda state: (
                    conv_input, layer.conv1d.weight.reshape(layer.conv_dim, K), a, b, layer.A_log, layer.dt_bias, z,
                    layer.norm.weight, qk_eps, layer.norm.eps, state, Hk)

                def update(entry, steps):
                    y, final, q, k, v, advanced = _verify_gdn_folded_block(
                        *block(pending_entry), pending = retained, l2 = l2, sigmoid = sigmoid, tree = tree, pathsum = pathsum)
                    replay = functools.partial(with_states, q, k, v, a, b, layer.A_log, layer.dt_bias, advanced,
                                               use_kernel = True, state_steps = 0)
                    _VERIFY_STATE.tapes.append(_VerifyTape(cache, 1, replay, None, folds = True, has_final = not pathsum))
                    if tree is not None:
                        _VERIFY_STATE.tree_layers.add(id(cache))
                    return y, final, mx.broadcast_to(final[:, None], (batch, steps, *final.shape[1:]))
                output, _ = cache.update_recurrent(1, length, update)
                if hasattr(cache, "advance"):
                    cache.advance(length)
                    self._helpers()._qwen3_5_advance_lengths_info(cache, length)
                return self._linear(layer.out_proj, output.reshape(batch, length, -1))
        _materialize_deferred(cache, deferred_store)
    initial = cache[1]
    pending = cache.__dict__.pop("_unsloth_pending", None)
    retained_path = cache.__dict__.pop("_unsloth_pending_path", None)
    key = (*geometry, getattr(initial, "dtype", None), l2, sigmoid)
    verdict = _VERIFY_GDN_VERDICTS.get(key)
    block = lambda state: (
        conv_input, layer.conv1d.weight.reshape(layer.conv_dim, K), a, b, layer.A_log, layer.dt_bias, z,
        layer.norm.weight, qk_eps, layer.norm.eps,
        mx.zeros((batch, layer.num_v_heads, Dv, layer.head_k_dim), mx.float32) if state is None else state, Hk)
    fused = lambda state: _verify_gdn_block(*block(state), l2 = l2, sigmoid = sigmoid, tree = tree, pathsum = pathsum)
    # A passed check holds the key of the replay its commit relies on.
    if fits and verdict and _TAPE_VERDICTS.get(verdict):
        fold = None
        if pending is not None:  # still the state the last commit's replay of this layer's fused block left
            state, replay, rows = pending
            _, pending_k, pending_v, pending_a, pending_b, A_log, dt_bias, pending_entry = replay.args
            if (state is initial and A_log is layer.A_log and dt_bias is layer.dt_bias and pending_k.dtype == dtype
                    and (pending_a.dtype, pending_b.dtype) == (a.dtype, b.dtype)):
                retained = (pending_k, pending_v, pending_a, pending_b, rows)
                if tree is not None or pathsum:
                    retained = (*retained[:4], rows, attention._invariant_depths(pending_k.shape[1])) if retained_path is None else (*retained_path[:4], rows, retained_path[4])
                fold = (*key, *(("pathsum",) if pathsum else ()), retained[0].shape[1], tree is not None), lambda: _verify_gdn_folded_block(
                    *block(pending_entry), pending = retained, l2 = l2, sigmoid = sigmoid, tree = tree, pathsum = pathsum)

        def update(entry, steps):
            if fold is not None:
                y, final, q, k, v, entry = _verify_gdn_folded(*fold, fused, entry)
            else:
                y, final, q, k, v = fused(entry)
            replay = functools.partial(with_states, q, k, v, a, b, layer.A_log, layer.dt_bias, entry,
                                       use_kernel = True, state_steps = 0)
            _VERIFY_STATE.tapes.append(_VerifyTape(cache, 1, replay, None, folds = True, has_final = not pathsum))
            if tree is not None:
                _VERIFY_STATE.tree_layers.add(id(cache))
            return y, final, mx.broadcast_to(final[:, None], (batch, steps, *final.shape[1:]))
        output, _ = cache.update_recurrent(1, length, update)
    elif tree is not None:
        raise RuntimeError("a draft tree's block needs its width's fused verify block")
    else:
        conv_output = nn.silu(layer.conv1d(conv_input[:, :] if split else conv_input))
        q, k, v = [value.reshape(batch, length, heads, width) for value, heads, width in zip(
            mx.split(conv_output, [layer.key_dim, 2 * layer.key_dim], -1), [Hk, Hk, layer.num_v_heads],
            [layer.head_k_dim, layer.head_k_dim, Dv])]
        q, k = self._normalize_gated_delta_qk(layer, q, k)
        output, state = route(q, k, v, a, b, layer.A_log, layer.dt_bias, use_kernel = True, cache = cache)
        output = layer.norm(output, z)
        tape_key = _tape_key(q, k, v, a, b, initial, None)
        taped = _TAPE_VERDICTS.get(tape_key)
        if fits and verdict is None and taped is not None:
            _staged_ready()
            try:
                verdict = _settled(taped and all(
                    x.dtype == y.dtype and x.shape == y.shape and mx.array_equal(x.view(mx.uint8), y.view(mx.uint8)).item()
                    for x, y in zip(_verify_gdn_block(*block(initial), l2 = l2, sigmoid = sigmoid), (output, state, q, k, v))))
            except (RuntimeError, ValueError) as error:
                _unless_failed_buffer(error)
                # A build Metal rejects stays rejected; a function transformation or memory pressure is checked later.
                if str(error).startswith("[metal::Device] Unable to "):
                    _VERIFY_GDN_VERDICTS[key] = False
            else:
                _VERIFY_GDN_VERDICTS[key] = verdict and tape_key
                if taped and not verdict:
                    logger.warning("the fused gated-delta verify block differs from the verifier's ops for %d rows, "
                                   "%d key heads, %d value heads, a %d-tap convolution and %s inputs; the verifier's "
                                   "ops stay in use", *key[:5])
    if hasattr(cache, "advance"):
        cache.advance(length)
        self._helpers()._qwen3_5_advance_lengths_info(cache, length)
    return self._linear(layer.out_proj, output.reshape(batch, length, -1))


_DECODE_GDN_VERDICTS = {}
_DECODE_GDN_CONTRACT = {"mlx_vlm.models.cache": {"ArraysCache.update_window": "5580299b90d3a0b1"}}
_GDN_WINDOW_METHODS = {
    "update_window": "5580299b90d3a0b1",
    "record_speculative_window": "5d1e2ca5ac5b2419",
    "_select_speculative_window": "d12ec2f580643a63",
    "commit_speculation": "a36c75395d84c19f",
}
_GDN_WINDOW_NAMES = frozenset(_GDN_WINDOW_METHODS)
_GDN_WINDOW_CONTRACT = {"mlx_vlm.models.cache": {
    f"ArraysCache.{name}": fingerprint for name, fingerprint in _GDN_WINDOW_METHODS.items()
}}
# The qwen4_exp forward body that submits each layer as it builds it, rebound to hold those submissions back.
_STAGED_ROWS_CONTRACT = {"mlx_vlm.models.qwen4_exp.language": {"Qwen4ExpBatchInvariantForward._model": "5148d15462bdbae0"}}
_STAGED_ROWS_OFF = []


def _decode_gdn(self, base, layer, inputs, mask, cache, qk_eps, l2):
    """The forward's `_gated_delta` for a one-row decode step `_decode_gdn_fits` took: its convolution through gated
    norm on the lean single-row decode kernel, once the first step of its layout matched the native method's window,
    output and state bit for bit. Writes the cache as the native method does."""
    batch, K, Dv = inputs.shape[0], layer.conv_kernel_size, layer.head_v_dim
    sigmoid = getattr(layer.norm, "activation", None) == "sigmoid"
    key = (batch, layer.num_k_heads, layer.num_v_heads, K, inputs.dtype, layer.A_log.dtype, layer.dt_bias.dtype,
           qk_eps, layer.norm.eps, l2, sigmoid)
    verdict = _DECODE_GDN_VERDICTS.get(key)
    if verdict is False or _decode_step_kernel() is None:
        return base._gated_delta(self, layer, inputs, mask, cache)
    conv_state, initial = cache[0], cache[1]
    mixed_qkv, z, b, a = self._linears((layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a), inputs)

    def fused():
        if not all(t.dtype == inputs.dtype for t in (mixed_qkv, z, a, b)):
            return None
        raw_w = layer.conv1d.weight
        cached = layer.__dict__.get("_unsloth_decode_gdn_weight")
        if cached is None or cached[0] is not raw_w:
            cached = (raw_w, mx.contiguous(raw_w.reshape(layer.conv_dim, K).T))
            layer.__dict__["_unsloth_decode_gdn_weight"] = cached
        return _decode_step(
            conv_state, mixed_qkv, cached[1], a, b, layer.A_log, layer.dt_bias, z.reshape(batch, 1, -1, Dv),
            layer.norm.weight, qk_eps, layer.norm.eps, initial, layer.num_k_heads, l2 = l2, sigmoid = sigmoid)

    if verdict is None:
        raw_ref, owner = [], self

        class _Tap:
            def __getattr__(_, attr):
                return getattr(owner, attr)

            def _linear(_, linear, x):
                if linear is layer.out_proj:
                    raw_ref.append(x)
                return owner._linear(linear, x)

        output = base._gated_delta(_Tap(), layer, inputs, mask, cache)
        candidate = fused()
        _staged_ready()
        try:
            window_ref = mx.concatenate([conv_state, mixed_qkv], axis = 1)
            verdict = _settled(candidate is not None and len(raw_ref) == 1 and all(
                x.dtype == y.dtype and x.shape == y.shape and mx.array_equal(x.view(mx.uint8), y.view(mx.uint8)).item()
                for x, y in zip((candidate[0], candidate[1].reshape(batch, 1, -1), candidate[2]),
                                (window_ref, raw_ref[0], cache[1]))))
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            return output  # inside a function transformation, which cannot evaluate; checked later
        _DECODE_GDN_VERDICTS[key] = verdict
        if not verdict:
            logger.warning("the fused gated-delta decode step differs from the forward's ops for %d rows, %d key heads, "
                           "%d value heads, a %d-tap convolution and %s inputs; the forward's ops stay in use", *key[:5])
        return output
    served = fused()
    if served is None:
        return base._gated_delta(self, layer, inputs, mask, cache)
    window, y, state = served
    cache.update_window(0, window, K - 1, lengths = cache.lengths)
    cache.update_recurrent(1, 1, lambda entry, steps: (y, state))
    if hasattr(cache, "advance"):
        cache.advance(1)
        self._helpers()._qwen3_5_advance_lengths_info(cache, 1)
    return self._linear(layer.out_proj, y.reshape(batch, 1, -1))


_PREP_QK_SOURCE = """
    const uint lane = thread_index_in_simdgroup;
    const int h = threadgroup_position_in_grid.x;
    const int bl = threadgroup_position_in_grid.y;
    const int b = bl / L;
    const int t = bl % L;
    const bool is_q = h < QH;
    const device T* x = is_q ? q_proj + ((bl * QH + h) * 2) * D : k_proj + (bl * KH + (h - QH)) * D;
    const device WT* w = is_q ? q_w : k_w;
    constexpr int BLOCKS = D / 128;
    float vals[BLOCKS * 4];
    float total = 0.0f;
    for (int bi = 0; bi < BLOCKS; ++bi) {
        int base = bi * 128 + int(lane) * 4;
        for (int i = 0; i < 4; ++i) {
            float v = float(x[base + i]);
            vals[bi * 4 + i] = v;
            total = (v * v) + total;
        }
    }
    total = simd_sum(total);
    const float inv = metal::precise::rsqrt(total * (1.0f / float(D)) + eps[0]);

    constexpr int HALF = ROT / 2;
    threadgroup T rot_buf[ROT];
    device T* out = is_q ? q_out + ((b * QH + h) * L + t) * D : k_out + ((b * KH + (h - QH)) * L + t) * D;
    for (int bi = 0; bi < BLOCKS; ++bi) {
        int base = bi * 128 + int(lane) * 4;
        for (int i = 0; i < 4; ++i) {
            int d = base + i;
            T n = T((vals[bi * 4 + i] * inv) * (1.0f + float(w[d])));
            if (d < ROT) {
                rot_buf[d] = n;
            } else {
                out[d] = n;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int slot = int(lane); slot < HALF; slot += 32) {
        int axis = POS3 ? int(selector[slot]) : 0;
        float p = float(POS3 ? pos[(axis * B + b) * L + t] : pos[b * L + t]);
        float theta = p * float(inv_freq[slot]);
        float c = metal::cos(theta);
        float s = metal::sin(theta);
        float x0 = float(rot_buf[slot]);
        float x1 = float(rot_buf[slot + HALF]);
        out[slot] = T(x0 * c - x1 * s);
        out[slot + HALF] = T(x1 * c + x0 * s);
    }
"""

_PREP_QK_CONTRACT = {
    "mlx_vlm.models.qwen4_exp.language": {
        "Qwen4ExpRMSNorm": None,
        "Qwen4ExpRMSNorm.__call__": "b47a270c1b0eade5",
        "_qwen4_rms_norm": None,
    },
    "mlx_vlm.models.qwen3_5.language": {
        "Qwen3_5Attention._prepare_projected_qkv": "19c238671719839f",
    },
    "mlx_vlm.models.rope_utils": {
        "MRoPERotaryEmbedding.apply_rotary": "490e8870541d8cab",
        "_mrope_apply_kernel": None,
    },
}
_PREP_QK_VERDICTS = {}
_FUSED_LINEARS_CACHE = "_unsloth_fused_decode_linears"
_PREP_QK_VERIFY_MIN_ROWS = 3
_FUSED_LINEARS_VERDICTS = {}


@functools.cache
def _prep_qk_kernel():
    try:
        return mx.metal.is_available() and mx.fast.metal_kernel(
            name = "unsloth_qwen4_prep_qk",
            input_names = ["q_proj", "k_proj", "q_w", "k_w", "eps", "pos", "inv_freq", "selector"],
            output_names = ["q_out", "k_out"],
            compile_options = {"math_mode": "safe"},
            source = _PREP_QK_SOURCE,
        ) or None
    except (AttributeError, TypeError):
        return None


@functools.lru_cache(maxsize = 32)
def _prep_qk_eps(eps):
    arr = mx.array([eps], mx.float32)
    mx.eval(arr)
    return arr


def _fused_decode_linears(linears, x, native_fn = None):
    if (not getattr(_VERIFY_STATE, "serving", False) or x.ndim != 3 or x.shape[:2] != (1, 1)
            or not 2 <= len(linears) <= 3 or os.environ.get("UNSLOTH_MLX_FUSED_QWEN4_ATTN", "1") == "0"):
        return None
    first = linears[0]
    if not all(isinstance(linear, nn.QuantizedLinear)
               and (type(linear).__call__ is nn.QuantizedLinear.__call__ or type(linear).__call__ in _ONE_ROW_STOCK_CALLS)
               and "bias" not in linear and linear.biases is not None
               and linear.bits == first.bits and linear.group_size == first.group_size and linear.mode == first.mode
               and linear.weight.shape[1] == first.weight.shape[1] and linear.weight.shape[0] % 8 == 0
               and linear.scales.dtype == x.dtype and linear.biases.dtype == x.dtype
               and not linear.trainable_parameters() for linear in linears):
        return None
    key = (len(linears), tuple(type(linear) for linear in linears), nn.QuantizedLinear.__call__, x.dtype, x.shape[-1],
           tuple(linear.weight.shape[0] for linear in linears), first.bits, first.group_size, first.mode)
    verdict = _FUSED_LINEARS_VERDICTS.get(key)
    if verdict is False:
        return None

    def run_fused():
        cache_key = tuple((id(linear.weight), id(linear.scales), id(linear.biases)) for linear in linears)
        cached = first.__dict__.get(_FUSED_LINEARS_CACHE)
        if cached is None or cached[0] != cache_key:
            weights = mx.concatenate([linear.weight for linear in linears], axis = 0)
            scales = mx.concatenate([linear.scales for linear in linears], axis = 0)
            biases = mx.concatenate([linear.biases for linear in linears], axis = 0)
            splits, offset = [], 0
            for linear in linears[:-1]:
                offset += linear.weight.shape[0]
                splits.append(offset)
            mx.eval(weights, scales, biases)  # an allocation failure lands here, where the stock projections take over
            cached = (cache_key, weights, scales, biases, splits)
            first.__dict__[_FUSED_LINEARS_CACHE] = cached
        _, weights, scales, biases, splits = cached
        output = mx.quantized_matmul(
            x, weights, scales = scales, biases = biases, transpose = True,
            group_size = first.group_size, bits = first.bits, mode = first.mode)
        return tuple(mx.split(output, splits, axis = -1))

    if verdict is None:
        reference = tuple(linear(x) for linear in linears) if native_fn is None else native_fn()
        try:
            candidate = run_fused()
        except (RuntimeError, ValueError, TypeError) as error:
            _unless_failed_buffer(error)
            _FUSED_LINEARS_VERDICTS[key] = False
            logger.warning("fused decode linears failed for %s (%s); stock projections stay in use", key, error)
            return reference
        _staged_ready()
        try:
            verdict = _settled(
                len(candidate) == len(reference)
                and all(a.dtype == b.dtype and a.shape == b.shape
                        and mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
                        for a, b in zip(candidate, reference)))
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            return reference
        _FUSED_LINEARS_VERDICTS[key] = verdict
        if not verdict:
            logger.warning("fused decode linears differ from stock projections for %s; stock projections stay in use", key)
        return reference
    try:
        return run_fused()
    except (RuntimeError, ValueError, TypeError) as error:
        _unless_failed_buffer(error)
        _FUSED_LINEARS_VERDICTS[key] = False
        logger.warning("fused decode linears failed for %s (%s); stock projections stay in use", key, error)
        return None


@functools.cache
def _class_methods(cls):
    return frozenset(name for klass in cls.__mro__ for name, value in vars(klass).items() if callable(value))


def _prep_qk_fits(attention, rms_norm_cls, x, mask, cache, position_ids, position_embeddings):
    if (rms_norm_cls is None or position_embeddings is not None or cache is None or attention.training
            or not (mask is None or isinstance(mask, str)) or x.ndim != 3 or x.dtype not in (mx.bfloat16, mx.float16)
            or os.environ.get("UNSLOTH_MLX_FUSED_QWEN4_ATTN", "1") == "0" or _prep_qk_kernel() is None
            or "_prepare_projected_qkv" in vars(attention)
            or getattr(type(attention), "_prepare_projected_qkv", None) is not getattr(
                getattr(sys.modules.get("mlx_vlm.models.qwen3_5.language"), "Qwen3_5Attention", None), "_prepare_projected_qkv", None)):
        return False
    checks = getattr(_VERIFY_STATE, "verify_checks", None)
    if checks is not None:
        is_gpu = checks.get("is_gpu")
        if is_gpu is None:
            is_gpu = checks["is_gpu"] = (mx.default_device() == mx.gpu)
        if not is_gpu:
            return False
    elif mx.default_device() != mx.gpu:
        return False
    B, L, _ = x.shape
    D = attention.head_dim
    if not (128 <= D <= 512 and D % 128 == 0):
        return False
    q_norm, k_norm, rotary = attention.q_norm, attention.k_norm, attention.rotary_emb
    if (type(q_norm) is not rms_norm_cls or type(k_norm) is not rms_norm_cls
            or q_norm.group_size is not None or k_norm.group_size is not None or q_norm.eps != k_norm.eps
            or q_norm.weight.shape != (D,) or k_norm.weight.shape != (D,)
            or q_norm.weight.dtype != k_norm.weight.dtype or q_norm.weight.dtype not in _GDN_PARAM_DTYPES):
        return False
    if (type(rotary) is not getattr(sys.modules.get("mlx_vlm.models.qwen3_5.language"), "Qwen3_5RotaryEmbedding", None)
            or not _class_methods(type(rotary)).isdisjoint(vars(rotary))
            or type(rotary).apply_rotary is not getattr(getattr(sys.modules.get("mlx_vlm.models.rope_utils"), "MRoPERotaryEmbedding", None), "apply_rotary", None)
            or not getattr(rotary, "fused_apply", False) or getattr(rotary, "pairing", None) != "half_split"
            or getattr(rotary, "attention_scaling", 1.0) != 1.0 or rotary.position_selector is None
            or not (0 < rotary.dim <= D and rotary.dim % 2 == 0) or rotary.inv_freq.shape != (rotary.dim // 2,)):
        return False
    if position_ids is None:
        return isinstance(cache.offset, (int, mx.array))
    return isinstance(position_ids, mx.array) and position_ids.shape in ((B, L), (3, B, L))


def _prep_qk_positions(cache, position_ids, B, L):
    if position_ids is None:
        cache_offset = cache.offset
        if isinstance(cache_offset, mx.array) and cache_offset.ndim > 0:
            offsets = mx.maximum(cache_offset[:B], 0)
            return offsets[:, None] + mx.arange(L, dtype = offsets.dtype)[None, :], False
        off = int(cache_offset.item()) if isinstance(cache_offset, mx.array) else cache_offset
        if not isinstance(off, int):
            return None
        if B == 1 and L == 1:
            return mx.array([[off]], mx.int32), False
        return mx.broadcast_to(mx.arange(off, off + L, dtype = mx.int32)[None, :], (B, L)), False
    if position_ids.shape == (B, L):
        return position_ids, False
    if position_ids.shape == (3, B, L):
        return position_ids, True
    return None


def _prepare_qkv_fused(attention, q_proj_output, keys, values, cache, position_ids, bindings):
    B, L = q_proj_output.shape[:2]
    QH, KH, D = attention.num_attention_heads, attention.num_key_value_heads, attention.head_dim
    dtype, rotary = q_proj_output.dtype, attention.rotary_emb
    if (q_proj_output.shape != (B, L, QH * 2 * D) or keys.shape != (B, L, KH * D)
            or keys.dtype != dtype or values.shape != (B, L, KH * D)):
        return None
    pos_info = _prep_qk_positions(cache, position_ids, B, L)
    if pos_info is None:
        return None
    pos_arr, pos3 = pos_info
    # `bindings` lives as long as its cached verifier class, so a rebound native gets a verdict of its own.
    key = (id(bindings), B, L, QH, KH, D, rotary.dim, dtype, attention.q_norm.weight.dtype, attention.q_norm.eps, pos3)
    verdict = _PREP_QK_VERDICTS.get(key)
    if verdict is False:
        return None

    def run():
        return _prep_qk_kernel()(
            inputs = [q_proj_output, keys, attention.q_norm.weight, attention.k_norm.weight,
                      _prep_qk_eps(attention.q_norm.eps), pos_arr, rotary.inv_freq, rotary.position_selector],
            template = [("T", dtype), ("WT", attention.q_norm.weight.dtype), ("B", B), ("L", L),
                        ("QH", QH), ("KH", KH), ("D", D), ("ROT", rotary.dim), ("POS3", pos3)],
            grid = (32 * (QH + KH), B * L, 1), threadgroup = (32, 1, 1),
            output_shapes = [(B, QH, L, D), (B, KH, L, D)], output_dtypes = [dtype, dtype])

    values_t = values.reshape(B, L, KH, D).transpose(0, 2, 1, 3)
    if verdict is None:
        q_ref, gate = mx.split(q_proj_output.reshape(B, L, QH, -1), 2, axis = -1)
        gate = gate.reshape(B, L, -1)
        q_ref = attention.q_norm(q_ref).transpose(0, 2, 1, 3)
        k_ref = attention.k_norm(keys.reshape(B, L, KH, -1)).transpose(0, 2, 1, 3)
        pids_ref = position_ids if position_ids is not None else mx.tile(mx.expand_dims(pos_arr, axis = 0), (3, 1, 1))
        q_ref, k_ref = rotary.apply_rotary(q_ref, k_ref, pids_ref, unsqueeze_dim = 1)
        cand_q, cand_k = run()
        _staged_ready()
        try:
            verdict = _settled(all(
                a.dtype == b.dtype and a.shape == b.shape and mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
                for a, b in ((cand_q, q_ref), (cand_k, k_ref))))
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            k_out, v_out = cache.update_and_fetch(k_ref, values_t)
            return q_ref, k_out, v_out, gate
        _PREP_QK_VERDICTS[key] = verdict
        if not verdict:
            logger.warning("the fused Qwen4 QK prep kernel differs from native for %s; native ops stay in use", key)
        k_out, v_out = cache.update_and_fetch(k_ref, values_t)
        return q_ref, k_out, v_out, gate

    queries, keys_rot = run()
    gate = q_proj_output.reshape(B, L, QH, 2, D)[:, :, :, 1, :].reshape(B, L, -1)
    keys_out, values_out = cache.update_and_fetch(keys_rot, values_t)
    return queries, keys_out, values_out, gate
# MLX 0.32.3's sdpa_vector_2pass_1 and _2 over a causal block of rows, each row's arithmetic and
# order the one-row call's: key i goes to block i % BLOCKS, and a row skips the keys past its own.
# Each simdgroup carries two rows, so a K/V load serves both; the row pairs of a threadgroup share it through L1.
_EXACT_ATTENTION_ROWS = """
    constexpr int qk = D / 32;
    const int h = threadgroup_position_in_grid.x;
    const int b = threadgroup_position_in_grid.y;
    const int block = threadgroup_position_in_grid.z % BLOCKS;
    const int r0 = 2 * (threadgroup_position_in_grid.z / BLOCKS * threads_per_threadgroup.z + thread_position_in_threadgroup.z);
    const int g = thread_position_in_threadgroup.y;
    const int lane = thread_index_in_simdgroup;
    const int prefix = N - L;

    float qr[2][qk], o[2][qk], m[2], s[2];
    for (int r = 0; r < 2; r++) {
        const device T* qp = q + b * q_strides[0] + (h * G + g) * q_strides[1] + min(r0 + r, L - 1) * q_strides[2] + lane * qk * q_strides[3];
        for (int j = 0; j < qk; j++) {
            qr[r][j] = static_cast<float>(scale) * qp[j * q_strides[3]];
            o[r][j] = 0;
        }
        m[r] = Limits<float>::finite_min;
        s[r] = 0;
    }

    const device T* kp = k + b * k_strides[0] + h * k_strides[1] + block * k_strides[2] + lane * qk * k_strides[3];
    const device T* vp = v + b * v_strides[0] + h * v_strides[1] + block * v_strides[2] + lane * qk * v_strides[3];
    // The last threadgroup's spare row-pair slots load nothing.
    const int end = r0 < L ? prefix + min(r0 + 2, L) : 0;
    for (int i = block; i < end; i += BLOCKS) {
        float kr[qk], vr[qk];
        for (int j = 0; j < qk; j++) {
            kr[j] = kp[j * k_strides[3]];
            vr[j] = vp[j * v_strides[3]];
        }
        for (int r = 0; r < 2; r++) {
            if (r0 + r < L && i <= prefix + r0 + r) {
                float score = 0;
                for (int j = 0; j < qk; j++) {
                    score += qr[r][j] * kr[j];
                }
                score = simd_sum(score);
                float new_max = max(m[r], score);
                float factor = fast::exp(m[r] - new_max);
                float exp_score = fast::exp(score - new_max);
                m[r] = new_max;
                s[r] = s[r] * factor + exp_score;
                for (int j = 0; j < qk; j++) {
                    o[r][j] = o[r][j] * factor + exp_score * vr[j];
                }
            }
        }
        kp += BLOCKS * k_strides[2];
        vp += BLOCKS * v_strides[2];
    }

    for (int r = 0; r < 2 && r0 + r < L; r++) {
        const int row = ((b * threadgroups_per_grid.x + h) * G + g) * L + r0 + r;
        for (int j = 0; j < qk; j++) {
            partials[(row * BLOCKS + block) * D + lane * qk + j] = static_cast<T>(o[r][j]);
        }
        if (lane == 0) {
            sums[row * BLOCKS + block] = s[r];
            maxs[row * BLOCKS + block] = m[r];
        }
    }
"""
_EXACT_ATTENTION_REDUCE = """
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = D / BD;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;

    float o[elem_per_thread] = {0};
    threadgroup float outputs[BN * BD];

    const int q_offset = threadgroup_position_in_grid.x * threadgroups_per_grid.y + threadgroup_position_in_grid.y;
    partials += q_offset * BLOCKS * D + simd_gid * D + simd_lid * elem_per_thread;
    sums += q_offset * BLOCKS;
    maxs += q_offset * BLOCKS;
    out += q_offset * D + simd_gid * elem_per_thread;

    float sum_exp_score = 0.0;
    float max_score = Limits<float>::finite_min;
    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, maxs[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);
    for (int b = 0; b < BLOCKS / BN; ++b) {
        float factor = fast::exp(maxs[simd_lid + BN * b] - max_score);
        sum_exp_score += factor * sums[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);
    for (int b = 0; b < BLOCKS / BN; ++b) {
        float factor = fast::exp(maxs[simd_gid] - max_score);
        for (int i = 0; i < elem_per_thread; i++) {
            o[i] += factor * static_cast<float>(partials[i]);
        }
        maxs += BN;
        sums += BN;
        partials += BN * D;
    }
    for (int i = 0; i < elem_per_thread; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (simd_lid == 0) {
        for (int i = 0; i < elem_per_thread; i++) {
            out[i] = static_cast<T>(o[i]);
        }
    }
"""
# Shorter prefixes do not amortize the shared KV scan.
_EXACT_ATTENTION_MIN_KEYS = 8192
# Per (dtype, query heads per KV head): the rows kernel's threadgroup limit on this device, once a launch was refused
# (640 on M1-class GPUs). Row pairs per threadgroup only share loads through L1, so fewer leave every row's bits as they are.
_EXACT_ATTENTION_THREADS = {}


_QMV_ROWS_LAYOUTS = {}


@functools.cache
def _stock_linear_pinned(linear):
    """Whether `linear`, the current `QuantizedLinear.__call__`, is the MLX body the multi-row kernel reproduces: a
    rebinding (a patch scaling every projection, say) keeps the native verifier."""
    return linear is nn.QuantizedLinear.__call__ and _resolved_bindings(_DENSE_QMM_CONTRACT) is not None


def _qmv_rows_kernel(p, source = None):
    """The verified QMV kernel for the sampled weights, or None."""
    if source is None:
        source = _read_unrepacked(lambda: _stock_source(p), lambda: repack.capture_source(p))
    arrays, group_size, bits, mode, encoding, dtype = source
    tiled = encoding is not None
    settled = p.__dict__.get("_unsloth_qmv_rows")
    # The kernel bypasses the layer's call, so it must be one whose one-row result is the stock one; zoo's own
    # wrappers count as stock, so a projection settled at load keeps its verdict when generation installs them.
    call, linear = _stock_call(p, 1), nn.QuantizedLinear.__call__
    stock = isinstance(p, nn.QuantizedLinear) and (call is linear or call in _ONE_ROW_STOCK_CALLS)
    quantized = (stock, linear, group_size, bits, mode)
    if (settled is not None and settled[1] == quantized and len(settled[0]) == len(arrays)
            and all((r() if r is not None else None) is a for r, a in zip(settled[0], arrays))
            and (settled[2] is None or _packing_cache(_QMV_ROWS_LAYOUTS).get(settled[3]))):
        return settled[2]
    kernel = layout = None
    if stock and _stock_linear_pinned(linear):
        if tiled:
            n, groups, _, _ = repack._tile_format(arrays[0].shape, group_size, bits)
            K, bias_dtype = groups * group_size, dtype
            shape = n, K * bits // 32
        else:
            dtype, bias_dtype = arrays[1].dtype, getattr(arrays[2], "dtype", None)
            shape, K = arrays[0].shape, arrays[1].shape[-1] * group_size
        if (dtype in (mx.bfloat16, mx.float16) and dtype == bias_dtype
                and matmul.qmv_rows_supported(shape[0], K, group_size, bits, mode)):
            kernel = (dtype, group_size, bits)
    if kernel is not None:
        layout = (*kernel, shape)
        verdicts = _packing_cache(_QMV_ROWS_LAYOUTS)
        verdict = verdicts.get(layout)
        if verdict is None:
            def compare():
                if not matmul.qmv_rows_probe_passed(*kernel):
                    return False
                _staged_ready()
                matmul.compile_qmv_rows(*kernel)
                x = mx.random.normal((matmul.QMV_ROWS_STAGED_MAX, K), key = mx.random.key(K)).astype(kernel[0])
                sizes = {matmul.QMV_ROWS_MAX, matmul.QMV_ROWS_STAGED_MAX}
                kinds = ("inline", "staged")
                if tiled:
                    tile = arrays[0].reshape(shape[0], -1)
                    reference = matmul.packed_native_qmv(x, tile, encoding, bits = bits, group_size = group_size)
                    matches = all(mx.array_equal(reference[:rows].view(mx.uint16), matmul.qmv_rows(
                        x[:rows], tile, None, None, group_size, bits, *matmul.qmv_rows_args(x[:rows], bits, kind),
                        record = False
                    ).view(mx.uint16)).item() for rows in sizes for kind in kinds
                                  if rows <= matmul.qmv_rows_most(kind))
                else:
                    matches = all(matmul.qmv_rows_matches(x[:rows], *arrays, group_size, bits, kinds = kinds) for rows in sizes)
                verdicts[layout] = verdict = _settled(matches)
                if not verdict:
                    logger.warning("verify rows differ from one-row calls for a %s weight of %d-bit groups of %d; "
                                   "the native verifier stays in use there", shape, bits, group_size)
                return verdict

            try:
                verdict = _first_use(compare)
            except (RuntimeError, ValueError) as error:
                _unless_failed_buffer(error)
                return None
            if verdict is None:
                return None
        kernel = kernel if verdict else None
    with repack.publication_lock:
        if repack.same_source(p, arrays):
            p.__dict__["_unsloth_qmv_rows"] = (tuple(ref(a) if a is not None else None for a in arrays), quantized, kernel, layout)
    return kernel


def _verify_qmv_rows_off():
    checks = getattr(_VERIFY_STATE, "verify_checks", None)
    if checks is None:
        return os.environ.get("UNSLOTH_MLX_VERIFY_QMV_ROWS") == "0"
    cached = checks.get("qmv_rows_off")
    if cached is None:
        cached = checks["qmv_rows_off"] = os.environ.get("UNSLOTH_MLX_VERIFY_QMV_ROWS") == "0"
    return cached


def _verify_qmv_rows(native, linears, x):
    """`native()`, with affine projections that `_qmv_rows_kernel` settled run by `matmul.qmv_rows`."""
    if not getattr(_VERIFY_STATE, "serving", False) or x.ndim != 3 or x.shape[0] * x.shape[1] < 2 or _verify_qmv_rows_off():
        return native()
    operands = _read_unrepacked(
        lambda: [(_stock_source(p), _DICT_GET(p, "bias")) for p in linears],
        lambda: None if any(isinstance(p, repack.RepackedRecordLinear) for p in linears)
        else [(repack.capture_source(p), p.get("bias")) for p in linears],
    )
    if operands is None:
        return native()
    kernels = [_qmv_rows_kernel(p, weight) for p, (weight, _) in zip(linears, operands)]
    if not all(kernel is not None and kernel[0] == x.dtype and not p.trainable_parameters()
               for p, kernel in zip(linears, kernels)):
        return native()
    rows, launches, outs = x.reshape(-1, x.shape[-1]), {}, []
    for kernel, (source, bias) in zip(kernels, operands):
        _, group_size, bits = kernel
        weight = source[0]
        if kernel not in launches:
            most, kind = matmul.qmv_rows_plan(rows.shape[0], bits, _verify_nax_gpu())
            if rows.shape[0] <= most:
                launches[kernel] = ((rows, matmul.qmv_rows_args(rows, bits, kind)),)
            else:
                stops = list(itertools.accumulate(matmul.qmv_rows_sizes(rows.shape[0], most)))
                launches[kernel] = [(part, matmul.qmv_rows_args(part, bits, kind))
                                    for part in (rows[a:b] for a, b in zip([0, *stops], stops))]
        if len(weight) == 1:
            tile, = weight
            weight = tile.reshape(tile.shape[0], -1), None, None
        ys = [matmul.qmv_rows(part, *weight, group_size, bits, *args)
              for part, args in launches[kernel]]
        if any(y is None for y in ys):
            return native()
        y = (ys[0] if len(ys) == 1 else mx.concatenate(ys)).reshape(*x.shape[:-1], -1)
        outs.append(y + bias if bias is not None else y)
    return tuple(outs) if len(outs) > 1 else outs[0]



_FP_QMV_FORMATS = {("mxfp4", 32, 4), ("nvfp4", 16, 4), ("mxfp8", 32, 8)}
_FP_QMV_MODES = {mode for mode, _, _ in _FP_QMV_FORMATS}


@functools.cache
def _fp_qmv_header():
    try:
        return _mlx_headers(False) + _QDOT if mx.metal.is_available() else None
    except (OSError, RuntimeError):
        return None


def _fp_qmv_operand(p, K, linear):
    if (not isinstance(p, nn.QuantizedLinear) or p.training or p.mode not in _FP_QMV_MODES
            or (type(p).__call__ is not linear and _stock_call(p, 1) not in _ONE_ROW_STOCK_CALLS)
            or p.get("global_scale") is not None or p.trainable_parameters()):
        return None
    w, scales, biases, bias = (p.get(name) for name in ("weight", "scales", "biases", "bias"))
    fmt = (p.mode, p.group_size, p.bits)
    signature = (K, fmt)
    settled = vars(p).get("_unsloth_fp_qmv")
    if (settled is None or settled[0] != signature
            or any((r() if r is not None else None) is not a for r, a in zip(settled[1], (w, scales, biases, bias)))):
        if (K <= 0 or not all(isinstance(a, mx.array) and a.ndim == 2 for a in (w, scales))
                or w.nbytes >= 1 << 31 or _one_row_kernel(*fmt, mx.bfloat16, K, w.shape[0], w, scales, biases) != 1):
            vars(p).pop("_unsloth_fp_qmv", None)
            return None
        vars(p)["_unsloth_fp_qmv"] = signature, tuple(ref(a) if isinstance(a, mx.array) else None
                                                    for a in (w, scales, biases, bias))
    return (w, scales), fmt, bias


def _verify_fp_qmv_rows(linears, x):
    # Metal defaults to a GPU stream even when the current execution context selects the CPU.
    if mx.default_device() != mx.gpu:
        return None
    if (not getattr(_VERIFY_STATE, "serving", False) or getattr(_VERIFY_STATE, "plain_decode", False)
            or x.dtype != mx.bfloat16 or x.ndim != 3 or not 2 <= x.shape[0] * x.shape[1] <= 8
            or _verify_qmv_rows_off() or mx.quantized_matmul is not repack._native_qmm):
        return None
    linear = nn.QuantizedLinear.__call__
    if not _stock_linear_pinned(linear) or (header := _fp_qmv_header()) is None:
        return None
    operands = _read_unrepacked(
        lambda: [_fp_qmv_operand(p, x.shape[-1], linear) for p in linears],
        lambda: [_fp_qmv_operand(p, x.shape[-1], linear) for p in linears],
    )
    if any(operand is None for operand in operands):
        return None
    weights, formats, biases = zip(*operands)
    code_bytes = sum(w.nbytes for w, _ in weights)
    if code_bytes < 4 << 20:
        return None
    if nax.nax_available():
        ys = [matmul.fp_qmv_rows(x, (weight,), *fmt[1:], header, tiled = False)[0] for weight, fmt in zip(weights, formats)]
    elif len(set(formats)) == 1:
        _, group_size, bits = formats[0]
        ys = matmul.fp_qmv_rows(x, weights, group_size, bits, header, tiled = True)
    else:
        return None
    outs = tuple(y if bias is None else y + bias for y, bias in zip(ys, biases))
    return outs if len(outs) > 1 else outs[0]


def _verify_projection_rows(native, linears, x):
    if linears and getattr(linears[0], "mode", None) in _FP_QMV_MODES:
        output = _verify_fp_qmv_rows(linears, x)
        if output is not None:
            return output
    return _verify_qmv_rows(native, linears, x)


def _exact_attention_rows_source():
    # Unit feature strides take the source as written without them; other views read through their strides.
    contiguous = _EXACT_ATTENTION_ROWS
    for name in ("q", "k", "v"):
        contiguous = contiguous.replace(f" * {name}_strides[3]", "")
    return ("if (q_strides[3] == 1 && k_strides[3] == 1 && v_strides[3] == 1) {\n"
            + contiguous + "\n} else {\n" + _EXACT_ATTENTION_ROWS + "\n}")


@functools.cache
def _exact_attention_kernels():
    try:
        if not mx.metal.is_available():
            return None
        return (mx.fast.metal_kernel(name = "unsloth_exact_attention_rows", input_names = ["q", "k", "v", "N", "L", "scale"],
                                     output_names = ["partials", "sums", "maxs"], source = _exact_attention_rows_source(),
                                     ensure_row_contiguous = False),
                mx.fast.metal_kernel(name = "unsloth_exact_attention_reduce", input_names = ["partials", "sums", "maxs"],
                                     output_names = ["out"], source = _EXACT_ATTENTION_REDUCE))
    except (AttributeError, TypeError):
        return None


def _sdpa_vector_blocks(gqa, keys):
    """The block count of MLX 0.32.3's 2-pass vector SDPA for one head-dim-256 query row over `keys` keys, or None off that kernel."""
    device = nax._gpu_architecture()[-1:]
    if not ((device in ("d", "s") and keys >= 1024) or (gqa > 1 and keys >= 4096)) or attention.mlx_setting("MLX_SDPA_BLOCKS", 0) > 0:
        return None
    return _vector_blocks(gqa, keys)


def _exact_attention_rows(queries, keys, values, scale, blocks):
    batch, heads, length, dim = queries.shape
    kv_heads, gqa = keys.shape[1], heads // keys.shape[1]
    pairs = -(-length // 2)
    per_group = min(pairs, 32 // gqa, max(1, _EXACT_ATTENTION_THREADS.get((queries.dtype, gqa), 1024) // (32 * gqa)))
    groups = -(-pairs // per_group)
    rows = batch * heads * length
    first, second = _exact_attention_kernels()
    partials, sums, maxs = first(
        inputs = [queries, keys, values, keys.shape[2], length, scale],
        template = [("T", queries.dtype), ("D", dim), ("G", gqa), ("BLOCKS", blocks)],
        grid = (32 * kv_heads, gqa * batch, per_group * blocks * groups), threadgroup = (32, gqa, per_group),
        output_shapes = [(rows * blocks * dim,), (rows * blocks,), (rows * blocks,)],
        output_dtypes = [queries.dtype, mx.float32, mx.float32])
    return second(inputs = [partials, sums, maxs], template = [("T", queries.dtype), ("D", dim), ("BLOCKS", blocks)],
                  grid = (1024 * batch * heads, length, 1), threadgroup = (1024, 1, 1),
                  output_shapes = [queries.shape], output_dtypes = [queries.dtype])[0]


def _vector_launch(gqa, rows, keys, dim):
    """MLX's unmasked vector SDPA launch for `rows` query rows per head: passes, key interleave, one-row GQA kernel."""
    if not ((_gpu_class() in ("d", "s") and keys >= 1024) or (gqa > 1 and keys >= 4096)):
        return 1, 0, False
    # MLX gives one-row calls of these shapes a GQA kernel that reduces keys in another order.
    grouped = rows == 1 and keys >= 8192 and (gqa == 8 and dim in (64, 128) or gqa in (12, 16) and dim == 128)
    return 2, _vector_blocks(gqa * rows, keys), grouped


@functools.lru_cache(maxsize = 64)
def _causal_chunks(gqa, dim, prefix, length, size, forced):
    """(start, rows) chunks of at most `size` rows launching their rows' one-row kernel; `forced` only keys the cache."""
    chunks, start = [], 0
    while start < length:
        rows = min(size, length - start)
        launch = lambda rows, keys: _vector_launch(gqa, rows, prefix + start + keys, dim)
        while rows > 1 and any(launch(1, row + 1) != launch(rows, rows) for row in range(rows)):
            rows -= 1
        chunks.append((start, rows))
        start += rows
    return tuple(chunks)


@functools.lru_cache(maxsize = 64)
def _causal_rows_blocks(gqa, dim, prefix, length, forced):
    """The 2-pass key interleave every row's one-row launch shares, or None; `forced` only keys the cache."""
    launches = {_vector_launch(gqa, 1, prefix + row + 1, dim) for row in range(length)}
    (passes, blocks, grouped), = launches if len(launches) == 1 else ((1, 0, False),)
    return blocks if passes == 2 and not grouped else None


def _launched_rows(queries, keys, values, scale, blocks, *, verdict_key = None):
    """`_exact_attention_rows`, evaluated, its threadgroup refitted to any limit MLX quotes; None where it cannot launch."""
    _staged_ready()
    while True:
        try:
            out = _exact_attention_rows(queries, keys, values, scale, blocks)
            mx.eval(out)
            return out
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            if not _fit_threadgroup(error, queries.dtype, queries.shape[1] // keys.shape[1]):
                message = str(error)
                if verdict_key is not None and (message.startswith(_FAILED_BUILD) or "maximum allowed threads per threadgroup (" in message):
                    _packing_cache(_VERIFY_VERDICTS)[verdict_key] = _settled(False)
                return None


def _stores_as_kv_cache(cache):
    native = getattr(sys.modules.get("mlx_vlm.models.cache"), "KVCache", None)
    return native is not None and getattr(type(cache), "update_and_fetch", None) is native.update_and_fetch


def _native_causal_attention(queries, keys, values, scale, cache, mask, per_row):
    """A causal verify block, each row with its one-row call's bits: in one pass over the KV prefix where the rows share
    their one-row launch and MLX's fused SDPA would take several calls, else through those calls; None where the block's
    shape does not apply. Outside Fast Verify a plan serves once it matched `per_row()`."""
    if (not getattr(_VERIFY_STATE, "serving", False) or getattr(_LANE_STATE, "native", False)
            or not (cache is None or _stores_as_kv_cache(cache))
            or not (mask is None or isinstance(mask, str) and mask == "causal")
            or not all(isinstance(x, mx.array) and x.ndim == 4 for x in (queries, keys, values))
            or queries.dtype not in (mx.bfloat16, mx.float16) or not queries.dtype == keys.dtype == values.dtype
            or not queries.shape[0] == keys.shape[0] == values.shape[0] or keys.shape != values.shape
            or queries.shape[-1] != keys.shape[-1] or queries.shape[-1] not in (64, 128, 256)
            or not 2 <= queries.shape[2] <= _EXACT_ATTENTION_MAX_ROWS
            or keys.shape[2] < queries.shape[2] or keys.shape[1] == 0
            or queries.shape[1] % keys.shape[1] or queries.shape[1] // keys.shape[1] > 16):
        return None
    length, gqa, dim = queries.shape[2], queries.shape[1] // keys.shape[1], queries.shape[-1]
    prefix, forced = keys.shape[2] - length, attention.mlx_setting("MLX_SDPA_BLOCKS", 0)
    # The fused kernel serves at most 8 query rows and 32 across a GQA group; each chunk's keys end at its last row,
    # where the lower-right causal mask aligns. A launch other than a row's own reduces it in another order.
    chunks = _causal_chunks(gqa, dim, prefix, length, min(8, 32 // gqa), forced)
    chunked = lambda: mx.concatenate([mx.fast.scaled_dot_product_attention(
        queries[:, :, start : start + rows], keys[:, :, : prefix + start + rows], values[:, :, : prefix + start + rows],
        scale = scale, mask = "causal") for start, rows in chunks], axis = 2)
    blocks = _causal_rows_blocks(gqa, dim, prefix, length, forced) if len(chunks) > 1 else None
    rows_kernel = blocks is not None and _exact_attention_kernels() is not None
    one_pass = lambda: _exact_attention_rows(queries, keys, values, scale, blocks)
    if getattr(_VERIFY_STATE, "lane", False) and not getattr(_VERIFY_STATE, "lane_low", False):
        if not rows_kernel:
            return chunked()
        key = (queries.shape[:3], "causal attention", keys.shape[1], queries.dtype, dim, blocks)
        if key not in _VERIFY_VERDICTS and _launched_rows(queries, keys, values, scale, blocks) is None:
            return chunked()
        return _verify_admitted(key, chunked, one_pass)
    # MLX's dispatch changes at or just past powers of two: a plan is checked again for each such class of key counts its
    # chunks' first and last rows fall in, so a dispatch `_vector_launch` does not model falls back.
    octave = lambda n: (n.bit_length(), (n - 1).bit_length())
    plan = (queries.shape[:3], keys.shape[1], queries.dtype, dim, forced, *(
        (rows, octave(prefix + start + 1), octave(prefix + start + rows)) for start, rows in chunks))
    if rows_kernel and ((key := ("causal attention", blocks, *plan)) in _VERIFY_VERDICTS
                        or _launched_rows(queries, keys, values, scale, blocks) is not None):
        return _verify_admitted(key, per_row, one_pass)
    return _verify_admitted(("causal chunks", *plan), per_row, chunked)


def _exact_attention(queries, keys, values, scale, cache, mask, per_row):
    if (output := _native_causal_attention(queries, keys, values, scale, cache, mask, per_row)) is not None:
        return output
    if (not isinstance(keys, mx.array) or not isinstance(values, mx.array) or isinstance(mask, mx.array)
            or hasattr(cache, "bits") or hasattr(cache, "decode_attention") or queries.ndim != 4
            or queries.dtype not in (mx.bfloat16, mx.float16) or keys.dtype != queries.dtype or values.dtype != queries.dtype
            or queries.shape[-1] != 256 or keys.shape[-1] != 256 or values.shape[-1] != 256
            or keys.shape[0] != queries.shape[0] or queries.shape[1] % keys.shape[1] or queries.shape[1] > 32 * keys.shape[1]
            or _exact_attention_kernels() is None):
        return per_row()
    length, gqa = queries.shape[2], queries.shape[1] // keys.shape[1]
    first = keys.shape[2] - length + 1
    blocks = _sdpa_vector_blocks(gqa, first)
    # On tensor units the shared scan pays from two row pairs onward.
    if ((_verify_nax_gpu() and length < 4) or first < _EXACT_ATTENTION_MIN_KEYS
            or blocks is None or blocks != _sdpa_vector_blocks(gqa, keys.shape[2])):
        return per_row()
    key = ((queries.shape[0], length), "attention", queries.shape[1], keys.shape[1], queries.dtype, blocks)
    if key not in _packing_cache(_VERIFY_VERDICTS):
        candidate = _launched_rows(queries, keys, values, scale, blocks, verdict_key = key)
        if candidate is None:
            return per_row()
        return _verify_admitted(key, per_row, lambda: candidate)
    return _verify_admitted(key, per_row, lambda: _exact_attention_rows(queries, keys, values, scale, blocks))


def _fit_threadgroup(error, dtype, gqa):
    """Whether a rows-kernel launch refused for its threadgroup size now launches within the limit MLX quoted."""
    found = re.search(r"maximum allowed threads per threadgroup \((\d+)\)", str(error))
    limit = int(found.group(1)) if found else 0
    if limit < 32 * gqa or _EXACT_ATTENTION_THREADS.get((dtype, gqa), 1024) <= limit:
        return False
    _EXACT_ATTENTION_THREADS[(dtype, gqa)] = limit
    return True


def _tensor_ffn_residual(verifier, block, norm, hidden, residual, *, layout):
    with _lane_residual_normalized(norm, hidden, residual, *layout) as (merged, normalized):
        return merged + verifier._feed_forward(block, normalized)


_SCOPED_MOE_FFN_GRAPHS = {}
_SCOPED_MOE_FFN_CACHE_LIMIT = 128
_SCOPED_MOE_FFN_LOCK = RLock()


def _scoped_moe_verify():
    return (getattr(_VERIFY_STATE, "serving", False) and getattr(_VERIFY_STATE, "lane", False)
            and not getattr(_VERIFY_STATE, "lane_low", False) and not getattr(_LANE_STATE, "native", False))


def _scoped_moe_dispatch():
    checks = getattr(_VERIFY_STATE, "verify_checks", None)
    dispatch = checks.get("scoped_moe_dispatch") if checks is not None else None
    if dispatch is None:
        dispatch = (_verify_nax_available(), matmul.fast_lane_verify.get(), _lane_norm_launch,
                    os.environ.get("UNSLOTH_MLX_VERIFY_MOE") != "0")
        if checks is not None:
            checks["scoped_moe_dispatch"] = dispatch
    return dispatch


def _shared_linear_types():
    # The dense prefill, lane and singleton wrappers only reroute calls; the plan watches the flags they add.
    stock = nn.QuantizedLinear
    bases = (stock, _dense_qmm_class(stock.__call__))
    return {nn.Linear, repack.RepackedRecordLinear, repack.RepackedLinear, *(cls for base in bases if base is not None for cls in (
        base, _lane_module_class(base),
        _singleton_quantized_class(base, "__call__", base.__call__, stock.__call__, nn.QuantizedEmbedding.as_linear)))}


class _ScopedMoEFFN:
    def __init__(self, verifier, layer, block, norm, projections, *, tensor_norm, nax_gpu):
        self.verifier, self.layer = verifier, layer
        self.block, self.norm = block, norm
        self.projections = projections
        self.tensor_norm = tensor_norm
        self.nax_gpu = nax_gpu
        self._static_key = None
        self._routed_info = None
        self.graphs = {}
        modules = (layer, norm, block, block.shared_expert, block.switch_mlp, block.switch_mlp.activation, *projections)
        identities = {id(m) for m in modules}
        linear_types = _shared_linear_types()
        self._shareable = (len(identities) == len(modules)
                           and all(type(p) in linear_types for p in projections[3:])
                           and all(type(value) is mx.array or value is None or id(value) in identities
                                   for m in modules[1:] for value in m.values()))
        self._mods = modules
        self._mod_types = tuple(map(type, modules))
        self._mod_lens = tuple(map(len, modules))
        self._mod_calls = tuple(dict.fromkeys((cls, cls.__call__) for cls in self._mod_types))
        watch_dicts, watch_keys, watch_vals, arrays = [], [], [], []
        for m in modules[1:]:
            for key, value in m.items():
                watch_dicts.append(m)
                watch_keys.append(key)
                watch_vals.append(value)
                if type(value) is mx.array:
                    arrays.append(value)
        self._bind_count = len(watch_dicts)
        self.arrays = tuple(arrays)
        self.expert_bindings = block._unsloth_moe_routed.bindings
        self.lane_bindings = getattr(verifier, "_unsloth_lane_bindings", ())
        self._frozen_dicts = tuple(vars(p) for p in projections)
        self._frozen_keys = ("_no_grad",) * len(projections)
        self._frozen_sets = tuple(frozenset(p._no_grad) for p in projections)
        self.qmv = os.environ.get("UNSLOTH_MLX_VERIFY_QMV_ROWS") != "0"
        for m in modules:
            ns = vars(m)
            for key in ("_training", "_unsloth_lane_qmm"):
                watch_dicts.append(ns)
                watch_keys.append(key)
                watch_vals.append(ns.get(key))
        quantized = tuple(p for p in projections if not isinstance(p, nn.Linear))
        for m, keys in (
            (norm, ("eps",)), (block, ("top_k", "norm_topk_prob", "_unsloth_moe_routed", "_unsloth_speculative_call")),
            *((p, ("bits", "group_size", "mode", "_repack_profile", "_unsloth_tiled_qmm")) for p in quantized),
        ):
            ns = vars(m)
            for key in keys:
                watch_dicts.append(ns)
                watch_keys.append(key)
                watch_vals.append(ns.get(key))
        if nax_gpu:
            for p in projections[3:]:
                if not isinstance(p, nn.Linear):
                    ns = vars(p)
                    for key in ("_unsloth_lane_verify_scopes", "_repack_small_rows", "_unsloth_repacked_prefill_covered"):
                        watch_dicts.append(ns)
                        watch_keys.append(key)
                        watch_vals.append(ns.get(key))
        self._watch_dicts = tuple(watch_dicts)
        self._watch_keys = tuple(watch_keys)
        self._watch_vals = tuple(watch_vals)
        vtype = type(verifier)
        self.methods = tuple((key, getattr(vtype, key))
                             for key in ("_feed_forward", "_linear", "_linears", "_switch_glu"))

        self.finish = self._finish(verifier, block, norm)

    def _finish(self, verifier, block, norm):
        if self.tensor_norm:
            return functools.partial(_tensor_ffn_residual, verifier, block, norm, layout = self.tensor_norm)

        def finish(hidden, residual):
            hidden = hidden + residual
            return hidden + verifier._feed_forward(block, norm(hidden))

        return finish

    def _verifier_ok(self, verifier):
        checks = getattr(_VERIFY_STATE, "verify_checks", None)
        if checks is not None:
            key = ("moe_v", id(verifier), self.methods, id(self.expert_bindings), id(self.lane_bindings), self.qmv)
            cached = checks.get(key)
            if cached is not None:
                return cached[1]
            vtype, vvars = type(verifier), vars(verifier)
            ok = (all(getattr(vtype, k) is m and k not in vvars for k, m in self.methods)
                  and _verify_bindings_intact(self.expert_bindings)
                  and self.lane_bindings is getattr(verifier, "_unsloth_lane_bindings", ())
                  and _verify_bindings_intact(self.lane_bindings)
                  and (os.environ.get("UNSLOTH_MLX_VERIFY_QMV_ROWS") != "0") == self.qmv)
            checks[key] = ((verifier, self.expert_bindings, self.lane_bindings), ok)
            return ok
        vtype, vvars = type(verifier), vars(verifier)
        return (all(getattr(vtype, k) is m and k not in vvars for k, m in self.methods)
                and _bindings_intact(self.expert_bindings)
                and self.lane_bindings is getattr(verifier, "_unsloth_lane_bindings", ())
                and _bindings_intact(self.lane_bindings)
                and (os.environ.get("UNSLOTH_MLX_VERIFY_QMV_ROWS") != "0") == self.qmv)

    def matches(self, verifier, layer):
        if verifier is not self.verifier or layer is not self.layer or not self._verifier_ok(verifier):
            return False
        if (_DICT_GET(layer, "mlp") is not self.block
                or _DICT_GET(layer, "post_attention_layernorm") is not self.norm
                or not all(map(_OP_IS, map(type, self._mods), self._mod_types))
                or not all(cls.__call__ is call for cls, call in self._mod_calls)
                or not all(map(_OP_EQ, map(len, self._mods), self._mod_lens))):
            return False
        if (not all(map(_OP_IS, map(_DICT_GET, self._watch_dicts, self._watch_keys), self._watch_vals))
                and not _bindings_intact(zip(self._watch_dicts, self._watch_keys, self._watch_vals))):
            return False
        return all(map(_OP_EQ, map(_DICT_GET, self._frozen_dicts, self._frozen_keys), self._frozen_sets))

    def _compile(self, *, shared = False):
        # Trace against private modules so the live model never holds tracers.
        def clone(m):
            if not shared and not isinstance(m, repack.RepackedRecordLinear):
                c = copy.copy(m)
            else:
                c = dict.__new__(type(m))
                state = vars(c)
                state.update((k, v) for k, v in vars(m).items() if type(v) in (int, float, bool, str))
                state["_no_grad"] = set(m._no_grad)
                if isinstance(m, repack.RepackedRecordLinear):
                    state.update(_repack_profile = m._repack_profile, _storage_lock = RLock(), _dtype_lock = RLock())
                elif type(m) is repack.RepackedLinear:
                    state.update(_resident = None, _storage_lock = RLock(), _dtype_lock = RLock())
            if "_unsloth_lane_qmm_ready" in vars(m):
                # A map of its own without the weights an entry names: a trace writes its tracers into the entries.
                vars(c)["_unsloth_lane_qmm_ready"] = {k: v[:2] for k, v in vars(m)["_unsloth_lane_qmm_ready"].items()}
            return c

        copies = {id(m): clone(m) for m in self._mods[1:]}
        slots = []
        for m, key, value in zip(self._watch_dicts[:self._bind_count], self._watch_keys[:self._bind_count],
                                 self._watch_vals[:self._bind_count]):
            module = copies[id(m)]
            if type(value) is mx.array:
                slots.append((module, key))
                if shared:
                    value = None
            dict.__setitem__(module, key, copies.get(id(value), value))
        norm, block = copies[id(self.norm)], copies[id(self.block)]
        experts = self.block._unsloth_moe_routed
        if shared:
            traced_experts = _RoutedExperts(block.switch_mlp, experts.base, experts.projection_type,
                                            experts.activation_type, experts.decode_block, experts.bindings)
            traced_experts.verdicts = dict(experts.verdicts)
            traced_experts.layout = experts.layout
            verifier = object.__new__(type(self.verifier))
            verifier._unsloth_lane_bindings = self.lane_bindings
        else:
            traced_experts = copy.copy(experts)
            traced_experts.mlp = block.switch_mlp
            verifier = self.verifier
        block._unsloth_moe_routed = traced_experts
        projections = (traced_experts.mlp.gate_proj, traced_experts.mlp.up_proj, traced_experts.mlp.down_proj)
        project = self._finish(verifier, block, norm)
        layout = traced_experts if shared else experts
        trace_lock = RLock()

        def finish(hidden, residual, arrays):
            with trace_lock:
                for (module, key), value in zip(slots, arrays):
                    dict.__setitem__(module, key, value)
                traced_experts.layout = (tuple(id(t) for p in projections for t in _projection_tensors(p)), layout.layout[1])
                trace = _SCOPED_MOE_TRACE.set(True)
                try:
                    return project(hidden, residual)
                finally:
                    _SCOPED_MOE_TRACE.reset(trace)
                    if shared:
                        for module, key in slots:
                            dict.__setitem__(module, key, None)
                            vars(module).pop("_unsloth_batched_weights", None)

        return mx.compile(finish)

    def _graph_key(self, hidden):
        if not self._shareable or not _scoped_moe_verify():
            return None
        shape, dtype = hidden.shape, hidden.dtype
        _, rows, k = shape
        experts = self.block._unsloth_moe_routed
        if experts.plain_enabled or experts.verify_enabled:
            return None
        info = self._routed_info
        if info is None:
            routed = self.projections[:3]
            tensors = tuple(map(_projection_tensors, routed))
            layout_key = tuple(id(t) for group in tensors for t in group)
            routed_tail = (self.block.top_k, experts.base) + tuple(
                (p.group_size, p.bits, p.mode, p.weight.shape, p.weight.dtype) for p in routed)
            tensors_key = tuple(tuple(map(_key, t)) for t in tensors)
            quants = _projection_quants(routed)
            proj_info = []
            for p in self.projections[3:]:
                if isinstance(p, repack.RepackedRecordLinear):
                    proj_info.append((True, ("compact", p.logical_shape, p.dtype, p.group_size, p.bits, p._repack_profile)))
                elif type(p) is repack.RepackedLinear:
                    proj_info.append((False, p, p.group_size, p.bits, p.mode, p.logical_shape[1], True))
                elif isinstance(p, nn.Linear):
                    weight = dict.get(p, "weight")
                    proj_info.append((True, ("linear", weight.shape, weight.dtype) if type(weight) is mx.array else None))
                else:
                    scales = dict.get(p, "scales")
                    gs, bits, mode = p.group_size, p.bits, p.mode
                    k_in = scales.shape[-1] * gs if type(scales) is mx.array else None
                    proj_info.append((False, p, gs, bits, mode, k_in, False))
            info = self._routed_info = (tensors, layout_key, routed_tail, tensors_key, quants, tuple(proj_info))
        tensors, layout_key, routed_tail, tensors_key, quants, proj_info = info
        if experts.layout[0] != layout_key:
            experts.layout = (layout_key, all(_expert_rows_packed(t) for group in tensors for t in group))
        if not experts.layout[1]:
            return None
        routed_sig = (dtype, *routed_tail)
        if (verdict := _MOE_ROUTED_VERDICTS.get(routed_sig)) is not None:
            experts.verdicts[dtype] = verdict
        if not verdict:
            return None
        nax_gpu = _verify_nax_gpu()
        dispatch = _scoped_moe_dispatch()
        options = _grouped_selection(rows, quants, "_unsloth_speculative_call" in vars(self.block))
        if options is not None:
            scores = (rows, 1, self.block.top_k)
            values = ((rows, 1, k), dtype)
            operands = (values, (scores, mx.uint32), (scores, dtype), ((rows, 1, 1), dtype), values)
            gkey = _grouped_choice_key(experts.base, operands, tensors_key, quants[0][:2], quants[2][:2], options)
            if not _MOE_GROUPED_CHOICES.get(gkey):
                return None
        verdicts = _packing_cache(_NAX_QMM_VERIFIED)
        proj_meta = []
        for entry in proj_info:
            if entry[0]:
                if entry[1] is None:
                    return None
                proj_meta.append(entry[1])
                continue
            _, p, gs, bits, mode, k_in, tile = entry
            low = _lane_low(p, rows)
            lane = not low and p.__dict__.get("_unsloth_lane_qmm")
            lane_options = dispatch[:2] if lane else None
            if tile:
                # Only calls the lane or small-row reader serves (its launch also checks the stock verdict): a tile's
                # other routes read state the shared clone lacks.
                x, small = _Spec(((1, rows, k_in), dtype)), p._uses_small_rows(rows)
                if (not p.__dict__.get("_unsloth_lane_qmm") or low or not p._direct(x) or not small and (
                        not repack.lane_repacked_ready(p, x, p, verdicts)
                        or verdicts.get(_small_m_runtime_key(_LANE_QMM_ROUTE, rows, p.logical_shape[0], k_in, gs, bits, dtype, False)) is False)):
                    return None
                proj_meta.append(("packed", small, bool(vars(p).get("_unsloth_repacked_prefill_covered")), lane_options))
                continue
            if lane:
                if k_in is None:
                    return None
                if _lane_plain_ready(p, (1, rows, k_in), rows, k_in, dtype, verdicts) is None:
                    return None
            proj_meta.append(("plain", low, gs, bits, mode, lane_options))
        static = self._static_key
        if static is None:
            static = self._static_key = (
                self.tensor_norm, type(self.verifier), self.methods,
                tuple((cls, cls.__call__, tuple(m.keys())) for m, cls in zip(self._mods[1:], self._mod_types[1:])),
                tuple((key, val) for key, val in zip(self._watch_keys[self._bind_count:], self._watch_vals[self._bind_count:])
                      if key != "_unsloth_moe_routed"),
                tuple((a.shape, a.dtype) for a in self.arrays),
                tuple(self._frozen_sets),
                self.qmv,
            )
        route = _packing_cache(_VERIFY_VERDICTS).get(_moe_verify_key(self.block, hidden, self.projections[:3], options))
        if not route:
            return None
        return (
            shape, dtype, static, options,
            dispatch[2] if self.tensor_norm else None, dispatch[3], bool(nax_gpu),
            tuple(proj_meta),
        )

    def __call__(self, hidden, residual):
        shape, dtype = hidden.shape, hidden.dtype
        if residual.dtype != dtype or residual.shape != shape:
            return self.finish(hidden, residual)
        # The live plan checks projection bindings before this lookup.
        local_key = (shape, dtype, _scoped_moe_dispatch()) if self.nax_gpu else (shape, dtype)
        if _PACKING_VERDICTS.get() is None and (graph := self.graphs.get(local_key)) is not None:
            return graph(hidden, residual, self.arrays)
        key = self._graph_key(hidden)
        output = None
        if key is None:
            output = self.finish(hidden, residual)
            key = self._graph_key(hidden)
        graph = self._compile() if key is None else _SCOPED_MOE_FFN_GRAPHS.get(key)
        if graph is None:
            with _SCOPED_MOE_FFN_LOCK:
                graph = _SCOPED_MOE_FFN_GRAPHS.get(key)
                if graph is None:
                    if len(_SCOPED_MOE_FFN_GRAPHS) >= _SCOPED_MOE_FFN_CACHE_LIMIT:
                        _SCOPED_MOE_FFN_GRAPHS.pop(next(iter(_SCOPED_MOE_FFN_GRAPHS)))
                    graph = _SCOPED_MOE_FFN_GRAPHS[key] = self._compile(shared = True)
        if _PACKING_VERDICTS.get() is None:
            with _SCOPED_MOE_FFN_LOCK:
                if len(self.graphs) >= _SCOPED_MOE_FFN_CACHE_LIMIT:
                    self.graphs.pop(next(iter(self.graphs)))
                self.graphs[local_key] = graph
        return graph(hidden, residual, self.arrays) if output is None else output


_MOE_BLOCK_PARTS = ("switch_mlp", "shared_expert", "gate", "shared_expert_gate")


_DENSE_SIMD_BITS = (2, 3, 4, 5, 6, 8)


def _dense_simd_weights(p, shape, dtype, *, bits = (4,)):
    native = vars(type(p)).get("_unsloth_lane_native")
    if (native is None or type(p) is not _lane_module_class(native)
            or (native is not nn.QuantizedLinear and native.__call__ not in _ONE_ROW_STOCK_CALLS)
            or p.training or "bias" in p
            or not vars(p).get("_unsloth_lane_qmm") or _lane_low(p, shape[1])
            or p.group_size not in matmul._LANE_GROUP_SIZES or p.bits not in bits or p.mode != "affine"):
        return None
    ready = vars(p).get("_unsloth_lane_qmm_ready", {}).get(_lane_ready_shape(shape))
    w, scales, biases = p.get("weight"), p.get("scales"), p.get("biases")
    if (ready is not None and type(w) is type(scales) is type(biases) is mx.array
            and matmul._dense_simd_reader(w.shape[0], shape[-1], dtype, p.bits)
            and ready[1] == (dtype, w.dtype, w.shape, scales.dtype, scales.shape, biases.dtype, biases.shape, p.group_size, p.bits, "affine")):
        return w, scales, biases
    return None


_DENSE_BLOCK_PARTS = ("switch_mlp", "gate_proj", "up_proj", "down_proj")


def _reads_stored(module, names):
    """Whether attribute reads of these parts give the stored entries the gate and plan read, however the class resolves them."""
    return all(getattr(module, name, None) is dict.get(module, name) for name in names)


def _scoped_router_supported(p, k):
    if isinstance(p, nn.QuantizedLinear):
        return not p.training
    if isinstance(p, nn.Linear):
        weight = dict.get(p, "weight")
        return not p.training and "bias" not in p and type(weight) is mx.array and weight.ndim == 2 and weight.shape[1] == k
    return False


def _scoped_moe_ffn(verifier, layer, hidden, *, tensor_norm = False):
    nax_gpu = _verify_nax_gpu()
    max_rows = _VERIFY_GDN_MAX_ROWS if nax_gpu else _VERIFY_FUSED_ROWS
    if (hidden.ndim != 3 or hidden.shape[0] != 1
            or not 5 <= hidden.shape[1] <= max_rows or hidden.dtype != mx.bfloat16
            or tensor_norm and not nax_gpu
            or not _scoped_moe_verify()):
        return None
    # The pinned verifier forward reads a layer's parts, not its class: routed experts mark the MoE block.
    if layer.training or not _reads_stored(layer, ("mlp", "post_attention_layernorm")):
        return None
    block, norm = dict.get(layer, "mlp"), dict.get(layer, "post_attention_layernorm")
    if not isinstance(block, nn.Module) or norm is None or not _reads_stored(block, _MOE_BLOCK_PARTS):
        return None
    experts = vars(block).get("_unsloth_moe_routed")
    if type(experts) is not _RoutedExperts:
        return None
    if tensor_norm and (not _lane_kernel_on() or not _lane_norm_fits(layer, hidden)
                        or os.environ.get("UNSLOTH_MLX_VERIFY_MOE") == "0"
                        or os.environ.get("UNSLOTH_MLX_VERIFY_QMV_ROWS") == "0"
                        or _lane_norm_weight(norm, hidden) is None):
        return None
    switch = dict.get(block, "switch_mlp")
    owner = _moe_gate_up_pack(switch)
    if type(owner) is not _PackedMoEGateUp or owner.metadata[2] != "affine":
        return None
    rows, top_k = hidden.shape[1], block.top_k
    if top_k <= 0 or not nax_gpu and not _moe_unsorted_routes(rows * top_k, getattr(block, "num_experts", 0)):
        return None
    if tensor_norm is True:
        tensor_norm = _lane_post_layout(block, hidden)
    slot = "verify_ffn_tensor" if tensor_norm else "verify_ffn"
    plan = vars(owner).get(slot)
    if plan is not None and plan.tensor_norm != tensor_norm:
        plan = None
    if plan is not None and not plan.matches(verifier, layer):
        if tensor_norm:
            vars(owner).pop(slot, None)
        return None
    names = ("gate_proj", "up_proj", "down_proj")
    if plan is None or not tensor_norm and rows == _FOLD_ROWS and owner.metadata == _SHORT_MOE_QUANT:
        common = dict.get(block, "shared_expert")
        if not isinstance(common, nn.Module):
            return None
        shared = tuple(dict.get(common, name) for name in names)
        if any(not isinstance(p, nn.QuantizedLinear) or p.training for p in shared):
            return None
        # The folded reader checks the shared weights' buffers, which tracers cannot expose.
        if (not tensor_norm and rows == _FOLD_ROWS and owner.metadata == _SHORT_MOE_QUANT
                and not any(hasattr(type(p), "_unsloth_lane_native") and not _lane_low(p, rows) for p in shared)):
            return None
    if plan is not None:
        return plan
    if type(norm) is not nn.RMSNorm or block.training or switch.training or switch is not experts.mlp:
        return None
    routed = tuple(dict.get(switch, name) for name in names)
    if any(_native_type(p) is not experts.projection_type or p.training
           or p.mode != "affine" or p.bits not in (2, 3, 4, 5, 6, 8) or p.group_size not in (32, 64, 128)
           for p in routed):
        return None
    if routed[0].weight.ndim != 3:
        return None
    e, width, _ = routed[0].weight.shape
    k = hidden.shape[-1]
    dims = ((width, k), (width, k), (k, width))
    if e != block.num_experts or top_k > min(e, _MAX_SLOTS) or not k or not width:
        return None
    for p, (out_dim, in_dim) in zip(routed, dims):
        vpt = _values_per_thread("affine", p.bits)
        if (in_dim % (32 * vpt) or out_dim % 8 or out_dim < 16 or p.group_size < vpt
                or p.weight.shape != (e, out_dim, in_dim * p.bits // 32)
                or p.scales.dtype != hidden.dtype):
            return None
    router = (dict.get(block, "gate"), dict.get(block, "shared_expert_gate"))
    if any(not _scoped_router_supported(p, k) for p in router):
        return None
    plan = _ScopedMoEFFN(verifier, layer, block, norm, (*routed, *router, *shared), tensor_norm = tensor_norm, nax_gpu = nax_gpu)
    if plan._verifier_ok(verifier):
        setattr(owner, slot, plan)
        return plan
    return None


# The projections of each norm's output in the pinned verifier forward.
_DENSE_NORM_READERS = {"linear_attn": ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"),
                       "self_attn": ("q_proj", "k_proj", "v_proj")}


def _dense_simd_table(ps, x):
    """The layout of the most outputs among lane projections `ps` with calls of x's shape; reads check it again."""
    widths, shape = {}, x.shape
    if shape[-1] % 64:
        return None
    for p in ps:
        if not isinstance(p, nn.Module):
            continue
        md, w = vars(p), dict.get(p, "weight")
        ready, gs, bits = md.get("_unsloth_lane_qmm_ready"), md.get("group_size"), md.get("bits")
        if (ready and shape in ready and md.get("_unsloth_lane_qmm") and bits in _DENSE_SIMD_BITS
                and gs in matmul._LANE_GROUP_SIZES and type(w) is mx.array and not p.training and "bias" not in p
                and (half := _dense_simd_half(gs, bits)) is not None):
            widths[gs, half] = widths.get((gs, half), 0) + w.shape[0]
    return max((t for t in widths if _dense_simd_norm_width(shape[-1], t[0]) and _dense_simd_tables_available(t[0])),
               key = widths.get, default = None)


class _DenseSIMDLayer(NamedTuple):
    input_norm: tuple | None
    post_norm: tuple | None
    down_group: int | None

    def swiglu_down(self, down, gate, up, residual, bindings):
        if (self.down_group is None or getattr(down, "group_size", None) != self.down_group
                or getattr(_LANE_STATE, "native", False) or not _bindings_intact(bindings)):
            return None
        weights = _dense_simd_weights(down, gate.shape, gate.dtype, bits = _DENSE_SIMD_BITS)
        if weights is None:
            return None
        return _dense_simd_down(gate, up, residual, weights, bits = down.bits)


def _dense_simd_fits(layer, x):
    if (x.ndim != 3 or x.shape[0] != 1 or x.dtype != mx.bfloat16
            or not max(4, _LANE_LOW_ROWS) < x.shape[1] <= 8 or not getattr(_VERIFY_STATE, "serving", False)
            or not getattr(_VERIFY_STATE, "lane", False) or getattr(_VERIFY_STATE, "lane_low", False)
            or getattr(_VERIFY_STATE, "plain_decode", False) or getattr(_LANE_STATE, "native", False)):
        return None
    # The pinned verifier forward runs a block of these projections and no experts as SwiGLU, whatever its class.
    block = dict.get(layer, "mlp")
    if (layer.training or not _reads_stored(layer, ("mlp",)) or not isinstance(block, nn.Module) or block.training
            or not _reads_stored(block, _DENSE_BLOCK_PARTS) or "switch_mlp" in block
            or any(not isinstance(dict.get(block, name), nn.Module) for name in ("gate_proj", "up_proj", "down_proj"))):
        return None
    down = block.down_proj
    w, bits = dict.get(down, "weight"), getattr(down, "bits", None)
    nax_on = nax.nax_available()
    fits = (type(w) is mx.array and w.ndim == 2 and w.shape[0] == x.shape[-1] and bits in _DENSE_SIMD_BITS
            and (bits == 4 or not nax_on) and (w.shape[1] * 32) % bits == 0
            and _dense_simd_half(down.group_size, bits) is not None
            and _dense_simd_weights(down, (1, x.shape[1], w.shape[1] * 32 // bits), x.dtype, bits = _DENSE_SIMD_BITS) is not None
            and _dense_simd_tables_available(down.group_size))
    if nax_on:   # projections on the tensor units read no table; the norms follow a 4-bit down projection
        if fits and _dense_simd_norm_width(x.shape[-1], down.group_size):
            layout = (down.group_size, 4)
            return _DenseSIMDLayer(layout, layout, down.group_size)
        return None
    mixer = "linear_attn" if getattr(layer, "is_linear", False) else "self_attn"
    attention = getattr(layer, mixer, None)
    tables = (_dense_simd_table([getattr(attention, name, None) for name in _DENSE_NORM_READERS[mixer]], x),
              _dense_simd_table((block.gate_proj, block.up_proj), x))
    if fits or tables != (None, None):
        return _DenseSIMDLayer(*tables, down.group_size if fits else None)
    return None


class _SameBinding:
    """Compares by identity and holds its value, so an equal stand-in or a reused id never matches."""
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return type(other) is _SameBinding and other.value is self.value

    def __hash__(self):
        return id(self.value)


def _global_reads(function):
    """The globals `function` reads, which a copy made from its globals keeps."""
    names = getattr(getattr(function, "__code__", None), "co_names", ())
    return tuple((name, _SameBinding(function.__globals__.get(name))) for name in names)


def _exact_verify_state_key(base, name):
    family = SPECULATIVE_FAMILIES[name]
    contracts = [
        family.contract,
        _VERIFY_TAPE_CONTRACT if family.entry == "verify" else _CACHE_TAPE_CONTRACT,
        family.gdn_contract,
        family.capabilities.get("verify_norm"),
        family.capabilities.get("verify_ffn"),
        family.capabilities.get("layer_taps"),
        family.capabilities.get("attention"),
        _QWEN4_FORWARD_CONTRACT,
    ]
    if family.entry == "__call__":
        contracts.extend((_DECODE_GDN_CONTRACT, _STAGED_ROWS_CONTRACT))
    if family.language == "mlx_vlm.models.qwen4_exp.language":
        contracts.append(_GDN_WINDOW_CONTRACT)
    if family.capabilities.get("verify_ffn") is not None:
        contracts.extend((_CONV_SILU_CONTRACT, _NAX_QMM_CONTRACT))
    if family.capabilities.get("attention") is not None:
        contracts.append(_PREP_QK_CONTRACT)
    verifier = sys.modules.get("mlx_vlm.models.quantized_verifier")
    sv = sys.modules.get("mlx_vlm.models.qwen3_5.speculative_verifier")
    forward = getattr(sv, "Qwen3_5BatchInvariantForward", None)
    kernels = sys.modules.get("mlx_vlm.models.qwen3_5.gated_delta")
    gated_delta = getattr(base, "_gated_delta", None)
    model_body = getattr(base, "_model", None)
    language = sys.modules.get(family.language)
    state = [
        os.environ.get("UNSLOTH_MLX_FUSED_GDN_VERIFY") != "0",
        os.environ.get("UNSLOTH_MLX_STAGED_PLE_ROWS") != "0",
        verifier,
        _SameBinding(getattr(verifier, "_can_optimized_affine_linear", None)),
        sv,
        _SameBinding(forward),
        _SameBinding(getattr(forward, "_layer", None)),
        _SameBinding(getattr(forward, "_gated_delta", None)),
        kernels,
        _SameBinding(getattr(kernels, "gated_delta_update", None)),
        _SameBinding(getattr(kernels, "gated_delta_update_with_states", None)),
        _SameBinding(gated_delta),
        _global_reads(gated_delta),
        _SameBinding(getattr(base, "_normalize_gated_delta_qk", None)),
        _SameBinding(model_body),
        _global_reads(model_body),
        getattr(base, "_ple", None) is not None,
        language,
        _SameBinding(getattr(language, "Qwen4ExpBatchInvariantForward", None)),
        _SameBinding(getattr(language, "Qwen4ExpRMSNorm", None)),
    ]
    if family.language == "mlx_vlm.models.qwen4_exp.language":
        state.append(_resolve_dotted(sys.modules.get("mlx_vlm.models.cache"), "ArraysCache"))
    seen = set()
    for contract in contracts:
        if not contract:
            continue
        for mod_name, names in contract.items():
            mod = sys.modules.get(mod_name)
            for path in names:
                key = (mod_name, path)
                if key in seen:
                    continue
                seen.add(key)
                if mod is None:
                    state.append(None)
                    continue
                owner, _, attr = path.rpartition(".")
                holder = _resolve_dotted(mod, owner) if owner else mod
                ns = _class_namespace(holder) if isinstance(holder, type) else getattr(holder, "__dict__", None)
                raw = None if ns is None else ns.get(attr)
                # A scope route is rebuilt on each entry, so key on the native it stands for.
                target = raw if isinstance(raw, staticmethod) else _binding_target(ns, attr, getattr(holder, attr, None))
                state.append((mod, _SameBinding(target)))
    return tuple(state)


_QSA_PENDING_MATERIALIZE_LIMIT = 1024


class _PendingQSA(NamedTuple):
    indexer: object
    xs: list
    positions: list
    forward_linear: Callable
    base_len: int
    stream: object


def _qsa_defer_eligible(indexer, x):
    proj = indexer.index_qk_proj
    key_start = indexer.n_heads * indexer.head_dim
    key_width = indexer.kv_heads * indexer.head_dim
    return (x.dtype in (mx.bfloat16, mx.float16)
            and x.shape[-1] % 512 == 0 and key_start % 8 == 0 and key_width % 8 == 0
            and isinstance(proj, nn.QuantizedLinear)
            and (type(proj).__call__ is nn.QuantizedLinear.__call__ or type(proj).__call__ in _ONE_ROW_STOCK_CALLS)
            and not proj.training and not proj.trainable_parameters()
            and "bias" not in proj and "biases" in proj and proj.mode == "affine"
            and proj.bits in (4, 8) and proj.group_size in (32, 64)
            and proj.scales.dtype == x.dtype and proj.biases.dtype == x.dtype
            and "_unsloth_lane_qmm" not in proj.__dict__ and indexer.kv_heads == 1
            and proj.weight.shape[0] == key_start + key_width)


@contextmanager
def _on_stream(stream):
    # mx.stream restores only the entering device's default stream, so a CPU reader would keep the GPU default replaced.
    previous = mx.default_stream(stream.device)
    try:
        with mx.stream(stream):
            yield
    finally:
        mx.set_default_stream(previous)


def _flush_qsa_pending(cache):
    pending = cache.__dict__.pop("_unsloth_qsa_pending", None)
    base = getattr(type(cache), "_unsloth_deferred_qsa_native", None)
    if base is not None:
        cache.__class__ = base
    if not pending:
        return
    indexer, xs, ps, forward_linear, base_len, stream = pending
    # Project on the deferring decode step's stream, whichever stream reads the state.
    with _on_stream(stream):
        key_start = indexer.n_heads * indexer.head_dim
        key_width = indexer.kv_heads * indexer.head_dim
        proj = indexer.index_qk_proj
        xcat = xs[0] if len(xs) == 1 else mx.concatenate(xs, axis = 1)
        if _qsa_defer_eligible(indexer, xcat):
            k_end = key_start + key_width
            # Reshape to (-1, 1, D) so each row runs the same 1-row qmv kernel as eager decode for bitwise parity.
            raw_keys = mx.quantized_matmul(
                xcat.reshape(-1, 1, xcat.shape[-1]),
                proj.weight[key_start:k_end][None],
                proj.scales[key_start:k_end][None],
                proj.biases[key_start:k_end][None],
                transpose = True,
                group_size = proj.group_size,
                bits = proj.bits,
                mode = proj.mode,
            ).reshape(*xcat.shape[:2], key_width)
        else:
            raw_keys = mx.concatenate([forward_linear(proj, xi)[..., key_start:key_start + key_width] for xi in xs], axis = 1)
        if len(ps) == 1:
            pos = ps[0]
        else:
            max_ndim = max(p.ndim for p in ps)
            if any(p.ndim != max_ndim for p in ps):
                planes = next(p.shape[0] for p in ps if p.ndim == max_ndim)
                ps = [mx.broadcast_to(p[None], (planes, *p.shape)) if p.ndim == 2 else p for p in ps]
            pos = mx.concatenate(ps, axis = -1)
        if "index_offset" in cache.__dict__:
            cache.__dict__["index_offset"] = base_len
        cache.update_indexer(raw_keys, pos)


@functools.cache
def _deferred_qsa_cache_class(base):
    def _attr_prop(name):
        def fget(self):
            _flush_qsa_pending(self)
            return getattr(self, name)

        def fset(self, value):
            _flush_qsa_pending(self)
            setattr(self, name, value)

        return property(fget, fset)

    def _method(name):
        def wrapped(self, *args, **kwargs):
            _flush_qsa_pending(self)
            return getattr(self, name)(*args, **kwargs)

        return wrapped

    def __copy__(self):
        _flush_qsa_pending(self)
        return copy.copy(self)

    def __deepcopy__(self, memo):
        _flush_qsa_pending(self)
        return copy.deepcopy(self, memo)

    ns = {
        "_unsloth_deferred_qsa_native": base,
        "index_keys": _attr_prop("index_keys"),
        "index_position_ids": _attr_prop("index_position_ids"),
        "__copy__": __copy__,
        "__deepcopy__": __deepcopy__,
    }
    for name in ("update_indexer", "trim", "extract", "filter", "to_batch", "finalize",
                 "prepare", "prefix_cache_restore", "clear_index_blocks"):
        if hasattr(base, name):
            ns[name] = _method(name)
    if isinstance(getattr(base, "state", None), property):
        def state_get(self):
            _flush_qsa_pending(self)
            return getattr(self, "state")

        def state_set(self, value):
            # Replacing cache state supersedes any unprojected dense-regime inputs.
            self.__dict__.pop("_unsloth_qsa_pending", None)
            self.__class__ = base
            setattr(self, "state", value)

        def materializer_state(self):
            pending = self.__dict__.get("_unsloth_qsa_pending")
            if pending is None or len(pending.xs) >= _QSA_PENDING_MATERIALIZE_LIMIT:
                return self.state
            # Swap to base so base.state bypasses the flushing index_* properties; safe on the generator thread between steps.
            deferred = self.__class__
            self.__class__ = base
            try:
                return self.state
            finally:
                self.__class__ = deferred

        ns["state"] = property(state_get, state_set)
        ns["_unsloth_materializer_state"] = materializer_state
    return type(f"_DeferredQSA{base.__name__}", (base,), ns)


@functools.cache
def _build_exact_verify_class(base, name, *cache_key):
    family = SPECULATIVE_FAMILIES[name]
    entry = family.entry
    bindings = _resolved_bindings(family.contract)
    verifier = sys.modules.get("mlx_vlm.models.quantized_verifier")
    if bindings is None or getattr(verifier, "_can_optimized_affine_linear", None) is None:
        return None
    norm_pins, ffn_pins = family.capabilities.get("verify_norm"), family.capabilities.get("verify_ffn")
    norm_bindings = None if norm_pins is None else _resolved_bindings(norm_pins)
    # Read per call: a packed projection's eligibility is installed after this class can be built.
    eligible = lambda linear, x: verifier._can_optimized_affine_linear(linear, x)
    native_entry = getattr(base, entry)
    tape_bindings = _resolved_bindings(_VERIFY_TAPE_CONTRACT if entry == "verify" else _CACHE_TAPE_CONTRACT)
    # A family's forward may inherit the pinned Qwen3.5 body.
    forward = getattr(sys.modules.get("mlx_vlm.models.qwen3_5.speculative_verifier"), "Qwen3_5BatchInvariantForward", None)
    native_layer = getattr(forward, "_layer", None)
    scoped_moe_ffn = ffn_pins is not None and native_layer is not None
    dense_simd_bindings = _resolved_bindings({**ffn_pins, **_CONV_SILU_CONTRACT, **_NAX_QMM_CONTRACT}) if scoped_moe_ffn else None
    gated_delta, kernels = getattr(base, "_gated_delta", None), sys.modules.get("mlx_vlm.models.qwen3_5.gated_delta")
    taped = None
    if (tape_bindings is not None and gated_delta is not None and kernels is not None
            and gated_delta is getattr(forward, "_gated_delta", None)
            and gated_delta.__globals__.get("gated_delta_update") is kernels.gated_delta_update):
        route = _taped_update(kernels.gated_delta_update, kernels.gated_delta_update_with_states)
        taped = FunctionType(gated_delta.__code__, {**gated_delta.__globals__, "gated_delta_update": route},
                             gated_delta.__name__, gated_delta.__defaults__, gated_delta.__closure__)
    fused_bindings, l2 = None, family.gdn_l2
    if taped is not None and os.environ.get("UNSLOTH_MLX_FUSED_GDN_VERIFY") != "0" and _verify_gdn_kernel():
        fused_bindings = _resolved_bindings(family.gdn_contract)
        normalize = getattr(base, "_normalize_gated_delta_qk", None)
        try:
            qk_eps_of = fused_bindings is not None and normalize is not None and family.gdn_qk_eps(normalize)
        except (OSError, TypeError, SyntaxError, AttributeError):
            qk_eps_of = None
        fused_bindings = fused_bindings if qk_eps_of else None
    # One-row steps only on a forward that also decodes (qwen4_exp); the tape contract pins the `_gated_delta` they mirror.
    decode_bindings = (_resolved_bindings(_DECODE_GDN_CONTRACT)
                       if fused_bindings is not None and entry == "__call__" and tape_bindings is not None else None)
    split_window_bindings = (_resolved_bindings(_GDN_WINDOW_CONTRACT, report = False)
                             if fused_bindings is not None and family.language == "mlx_vlm.models.qwen4_exp.language" else None)
    arrays_cache = _resolve_dotted(sys.modules.get("mlx_vlm.models.cache"), "ArraysCache")
    # A forward reads its disk PLE rows after its prefix is built, so the build overlaps the previous step's GPU
    # work. Only after a step that ran no first-use check: a check evaluates arrays that would read the rows unfilled.
    staged_bindings = (_resolved_bindings(_STAGED_ROWS_CONTRACT)
                       if entry == "__call__" and os.environ.get("UNSLOTH_MLX_STAGED_PLE_ROWS") != "0" else None)
    model_body, held_model, quiet = getattr(base, "_model", None), None, [False]
    if staged_bindings is not None and model_body is not None and model_body.__globals__.get("mx") is mx:
        held_model = FunctionType(model_body.__code__, {**model_body.__globals__, "mx": _HELD_MX}, model_body.__name__,
                                  model_body.__defaults__, model_body.__closure__)

    tree_pins = family.capabilities.get("tree_verify") if entry == "__call__" else None
    tree_bindings = None if tree_pins is None else _resolved_bindings(tree_pins)

    def path_ple(self, module, hidden, tokens, cache, mask):
        tree = getattr(_VERIFY_STATE, "tree", None)
        if tree is None:
            return base._ple(self, module, hidden, tokens, cache, mask)
        if (tree_bindings is None or cache is None or hidden.shape[0] != 1 or isinstance(mask, mx.array)
                or not _verify_bindings_intact(tree_bindings)):
            raise RuntimeError("a draft tree's PLE layer needs its rows' path histories")
        output = base._ple(self, _TreePLE(module, tree), hidden, tokens, cache, mask)
        _VERIFY_STATE.tree_layers.add((id(cache), "ple"))
        return output

    def staged_ple(self, *args, **kwargs):
        output = path_ple(self, *args, **kwargs)
        fills = getattr(offload.STAGED_FILLS, "fills", None)
        if fills and isinstance(output, mx.array):
            fills[-1].ready = output
        return output

    def verify(self, language_model, inputs, *, cache = None, **kwargs):
        outer, outer_tapes = getattr(_VERIFY_STATE, "serving", False), getattr(_VERIFY_STATE, "tapes", None)
        outer_checks, outer_layers = getattr(_VERIFY_STATE, "verify_checks", None), getattr(_VERIFY_STATE, "tree_layers", None)
        _VERIFY_STATE.verify_checks, _VERIFY_STATE.tree_layers = {}, set()
        _VERIFY_STATE.serving = bool(getattr(language_model, "_unsloth_verify_scopes", 0)
                                     and not language_model.training and _verify_bindings_intact(bindings))
        _VERIFY_STATE.tapes = [] if _VERIFY_STATE.serving and taped is not None and _verify_bindings_intact(tape_bindings) else None
        outer_pathsum = getattr(_VERIFY_STATE, "pathsum", False)
        _VERIFY_STATE.pathsum = bool(_VERIFY_STATE.tapes is not None and inputs.shape[0] == 1
                                     and vars(language_model).get("_unsloth_pathsum_verify"))
        try:
            output = base.verify(self, language_model, inputs, cache = cache, **kwargs)
            # Each layer's tree branch records its cache; a layer that took any other path verified the block as a chain.
            if (getattr(_VERIFY_STATE, "tree", None) is not None
                    and any(id(entry) not in _VERIFY_STATE.tree_layers for entry in cache or ())):
                output.gdn_states.abort()
                raise RuntimeError("a layer verified a draft tree's block as a chain")
            if getattr(_VERIFY_STATE, "tree_head", None) is not None and output.hidden_states:
                rows = _VERIFY_STATE.tree.depth.size  # a layer captured before the block narrowed holds every row
                output.hidden_states = [h if h.shape[1] == rows else h[:, :rows] for h in output.hidden_states]
            if _VERIFY_STATE.tapes:
                transaction = output.gdn_states
                transaction.__class__ = _taped_transaction_class(type(transaction))
                transaction._unsloth_tapes = _VERIFY_STATE.tapes
            return output
        finally:
            _VERIFY_STATE.verify_checks, _VERIFY_STATE.tree_layers = outer_checks, outer_layers
            _VERIFY_STATE.pathsum = outer_pathsum
            _VERIFY_STATE.serving, _VERIFY_STATE.tapes = outer, outer_tapes

    def entered(self, language_model, *args, **kwargs):
        outer, outer_tapes = getattr(_VERIFY_STATE, "serving", False), getattr(_VERIFY_STATE, "tapes", None)
        outer_plain = getattr(_VERIFY_STATE, "plain_decode", False)
        outer_checks = getattr(_VERIFY_STATE, "verify_checks", None)
        _VERIFY_STATE.verify_checks = {}
        _VERIFY_STATE.serving = bool(getattr(language_model, "_unsloth_verify_scopes", 0)
                                     and not language_model.training and _verify_bindings_intact(bindings))
        inputs = args[0] if args else kwargs.get("inputs")
        # The entry also runs decode steps: only a block some cache holds a speculative window for is taped.
        windowed = any(getattr(entry, "history_capacity", 0) for entry in kwargs.get("cache") or ())
        # A speculative call's single-token decode step takes the plain decode routes; its verify blocks keep theirs.
        _VERIFY_STATE.plain_decode = ("_unsloth_speculative_call" not in language_model.__dict__
                                      or (getattr(inputs, "ndim", 0) == 2 and inputs.shape[1] == 1 and not windowed))
        _VERIFY_STATE.tapes = ([] if _VERIFY_STATE.serving and taped is not None and windowed
                               and _verify_bindings_intact(tape_bindings) else None)
        outer_fills, outer_held, outer_after, outer_step = (getattr(offload.STAGED_FILLS, name, True if name == "plain_step" else None)
                                                          for name in ("fills", "held", "submit_after", "plain_step"))
        staged_rows = _staged_forward_rows(inputs)
        embeds = args[1] if len(args) > 1 else kwargs.get("inputs_embeds")
        submit_after = _staged_submit_window(_VERIFY_STATE.plain_decode and staged_rows == 1 and embeds is None)
        if _VERIFY_STATE.plain_decode:
            submit_after = submit_after if staged_rows == 1 else 0
        else:
            submit_after = min(1, submit_after)
        staged = (held_model is not None and quiet[0] and not _STAGED_ROWS_OFF and _VERIFY_STATE.serving
                  and staged_rows and (_VERIFY_STATE.plain_decode or submit_after) and _verify_bindings_intact(staged_bindings))
        offload.STAGED_FILLS.fills, offload.STAGED_FILLS.held = ([], []) if staged else (None, None)
        outer_moe = getattr(_VERIFY_STATE, "plain_moe", None)
        outer_verifier = getattr(_VERIFY_STATE, "moe_verifier", None)
        context, valid = (_moe_verifier_matches(self) if _VERIFY_STATE.serving and not _VERIFY_STATE.plain_decode
                          and os.environ.get("UNSLOTH_MLX_VERIFY_MOE", "1") != "0"
                          and getattr(inputs, "ndim", 0) == 2 and inputs.shape[0] == 1
                          and 1 < inputs.shape[1] <= _VERIFY_FUSED_ROWS else (None, False))
        _VERIFY_STATE.moe_verifier = (self, context, valid)
        shared = vars(language_model).get("_unsloth_plain_moe_shared")
        # Shared identities are stable during a forward, and rechecked on every token entry.
        _VERIFY_STATE.plain_moe = ([shared, shared.version, shared.check()]
                                  if shared is not None and _VERIFY_STATE.serving and (
                                      _VERIFY_STATE.plain_decode and getattr(inputs, "shape", None) == (1, 1)
                                      or os.environ.get("UNSLOTH_MLX_VERIFY_MOE", "1") != "0" and getattr(inputs, "ndim", 0) == 2
                                      and inputs.shape[0] == 1 and 1 < inputs.shape[1] <= _VERIFY_FUSED_ROWS) else None)
        # Fill before releasing the prefix; later layers can then build while it runs.
        offload.STAGED_FILLS.submit_after = submit_after if staged else 0
        offload.STAGED_FILLS.plain_step = _VERIFY_STATE.plain_decode and staged_rows == 1
        work = _FIRST_USE_WORK[0]
        tree, outer_layers = getattr(_VERIFY_STATE, "tree", None), getattr(_VERIFY_STATE, "tree_layers", None)
        if tree is not None:
            _VERIFY_STATE.tree_layers = set()
        try:
            output = native_entry(self, language_model, *args, **kwargs)
            if tree is not None and not all(_tree_layer_held(layer, entry, _VERIFY_STATE.tree_layers) for layer, entry
                                            in zip(language_model.model.layers, kwargs.get("cache") or ())):
                raise RuntimeError("a layer verified a draft tree's block as a chain")
            _staged_ready()
            caches = {}
            for tape in _VERIFY_STATE.tapes or ():
                caches.setdefault(id(tape[0]), (tape[0], []))[1].append(tape)
            for cache, tapes in caches.values():
                cache.__class__ = _taped_cache_class(getattr(type(cache), "_unsloth_tape_native", type(cache)))
                cache._unsloth_tapes = (cache._speculation, tapes)
            return output
        finally:
            for fill in getattr(offload.STAGED_FILLS, "fills", None) or ():
                fill.abandon()
            quiet[0] = _FIRST_USE_WORK[0] == work
            if tree is not None:
                _VERIFY_STATE.tree_layers = outer_layers
            offload.STAGED_FILLS.fills, offload.STAGED_FILLS.held = outer_fills, outer_held
            offload.STAGED_FILLS.submit_after = outer_after
            offload.STAGED_FILLS.plain_step = outer_step
            _VERIFY_STATE.verify_checks = outer_checks
            _VERIFY_STATE.serving, _VERIFY_STATE.tapes, _VERIFY_STATE.plain_decode = outer, outer_tapes, outer_plain
            _VERIFY_STATE.plain_moe = outer_moe
            _VERIFY_STATE.moe_verifier = outer_verifier

    def taped_gated_delta(self, layer, inputs, mask, cache):
        if getattr(_VERIFY_STATE, "tapes", None) is None:
            if (store := getattr(_VERIFY_STATE, "deferred", None)) is not None and id(cache) in store:
                _materialize_deferred(cache, store)
            if (decode_bindings is not None and getattr(_VERIFY_STATE, "serving", False)
                    and _decode_gdn_fits(layer, inputs, mask, cache) and _verify_bindings_intact(fused_bindings)
                    and _verify_bindings_intact(decode_bindings) and _verify_bindings_intact(tape_bindings)
                    and (qk_eps := qk_eps_of(layer)) is not None):
                return _decode_gdn(self, base, layer, inputs, mask, cache, qk_eps, l2)
            return base._gated_delta(self, layer, inputs, mask, cache)
        if fused_bindings is not None and _verify_gdn_fits(layer, inputs, mask, cache) and _verify_bindings_intact(fused_bindings):
            qk_eps = qk_eps_of(layer)
            if qk_eps is not None:
                split_window = (split_window_bindings is not None and type(cache) is arrays_cache
                                and _GDN_WINDOW_NAMES.isdisjoint(vars(cache))
                                and _verify_bindings_intact(split_window_bindings))
                return _verify_gdn(self, layer, inputs, cache, route, kernels.gated_delta_update_with_states,
                                   qk_eps, l2, split_window)
        if (store := getattr(_VERIFY_STATE, "deferred", None)) is not None and id(cache) in store:
            _materialize_deferred(cache, store)
        if getattr(_VERIFY_STATE, "tree", None) is not None:
            raise RuntimeError("a draft tree's gated delta layers need the fused verify block")
        return taped(self, layer, inputs, mask, cache)

    def projected(self, linear, x):
        return _verify_rows_alone(linear, x) if _verify_gathers(linear, x, eligible) else base._linear(self, linear, x)

    # A one-row call (a decode step) is the native projection on every route below, so it skips their wrappers.
    def sliced_linear(self, linear, x):
        if x.size == x.shape[-1]:
            return base._linear(self, linear, x)
        project = lambda rows: projected(self, linear, rows)
        return _verify_projection_rows(lambda: _verify_sliced(project, (linear,), x, eligible), (linear,), x)

    def sliced_linears(self, linears, x):
        if x.size == x.shape[-1]:
            fused = _fused_decode_linears(linears, x, lambda: base._linears(self, linears, x))
            if fused is not None:
                return fused
            return base._linears(self, linears, x)
        if (all(isinstance(p, (nn.Linear, nn.QuantizedLinear)) and not isinstance(p, repack.RepackedRecordLinear)
                for p in linears) and any(_verify_gathers(p, x, eligible) for p in linears)):
            project = lambda rows: tuple(projected(self, p, rows) for p in linears)
        else:
            project = lambda rows: base._linears(self, linears, rows)
        return _verify_projection_rows(lambda: _verify_sliced(project, linears, x, eligible), linears, x)

    def submitted_layer(self, layer, hidden, mask, cache, *args):
        hidden = _tree_head_rows(hidden, cache)
        if (norm_bindings and base._layer is native_layer and _lane_norm_fits(layer, hidden)
                and (lane_bindings := getattr(self, "_unsloth_lane_bindings", None)) is not None
                and _verify_bindings_intact(lane_bindings) and _verify_bindings_intact(norm_bindings)):
            mixer = "linear_attn" if layer.is_linear else "self_attn"
            attention = getattr(layer, mixer)
            gs, split = _lane_norm_readers((getattr(attention, name, None) for name in _DENSE_NORM_READERS[mixer]), hidden)
            post = _lane_post_layout(layer.mlp, hidden)
            with _lane_normalized(layer.input_layernorm, hidden, group_size = gs, split = split) as normed:
                residual = (self._gated_delta(layer.linear_attn, normed, mask, cache) if layer.is_linear else
                            self._attention(layer.self_attn, normed, mask, cache, *args))
            ffn = (_scoped_moe_ffn(self, layer, hidden, tensor_norm = post)
                   if scoped_moe_ffn and base._layer is native_layer else None)
            hidden = (ffn(hidden, residual) if ffn is not None else
                      _tensor_ffn_residual(self, layer.mlp, layer.post_attention_layernorm, hidden, residual, layout = post))
        elif (dense_simd_bindings and norm_bindings and base._layer is native_layer
              and (dense := _dense_simd_fits(layer, hidden)) is not None
              and _bindings_intact(norm_bindings) and _bindings_intact(dense_simd_bindings)):
            mlp = layer.mlp
            down = mlp.down_proj
            with _dense_simd_normalized(layer.input_layernorm, hidden, layout = dense.input_norm) as (_, normed):
                residual = (self._gated_delta(layer.linear_attn, normed, mask, cache) if layer.is_linear else
                            self._attention(layer.self_attn, normed, mask, cache, *args))
            with _dense_simd_normalized(layer.post_attention_layernorm, hidden, residual, layout = dense.post_norm) as (merged, normed):
                gate, up = self._linears((mlp.gate_proj, mlp.up_proj), normed)
                answer = dense.swiglu_down(down, gate, up, merged, dense_simd_bindings)
                hidden = (merged + self._linear(down, forward._feed_forward.__globals__["swiglu"](gate, up))
                          if answer is None else answer)
        elif (ffn := (_scoped_moe_ffn(self, layer, hidden)
                      if scoped_moe_ffn and base._layer is native_layer else None)) is not None:
            normed = layer.input_layernorm(hidden)
            residual = (self._gated_delta(layer.linear_attn, normed, mask, cache) if layer.is_linear else
                        self._attention(layer.self_attn, normed, mask, cache, *args))
            hidden = ffn(hidden, residual)
        else:
            hidden = base._layer(self, layer, hidden, mask, cache, *args)
        if getattr(_VERIFY_STATE, "serving", False):
            try:
                mx.async_eval(hidden)
            except ValueError:  # not allowed inside a function transformation
                pass
        return hidden

    def routed_feed_forward(self, feed_forward, x):
        experts, mlp = getattr(feed_forward, "_unsloth_moe_routed", None), getattr(feed_forward, "switch_mlp", None)
        if (experts is not None and experts.plain_enabled and getattr(_VERIFY_STATE, "serving", False)
                and getattr(_VERIFY_STATE, "plain_decode", False)):
            out = (experts.plain if x.shape[0] == 1 else experts.batch)(
                feed_forward, x, lambda: base._feed_forward(self, feed_forward, x))
            if out is not None:
                return out
        if (experts is not None and experts.verify_enabled and getattr(_VERIFY_STATE, "serving", False)
                and not getattr(_VERIFY_STATE, "plain_decode", False)):
            out = experts.verify(feed_forward, x, lambda: base._feed_forward(self, feed_forward, x), self)
            if out is not None:
                return out
        projections = [getattr(mlp, name, None) for name in ("gate_proj", "up_proj", "down_proj")]
        # The routed object refuses projections it was not built for; only quantized, frozen ones reach it.
        if (experts is None or x.ndim != 3 or not getattr(_VERIFY_STATE, "serving", False)
                or not getattr(feed_forward, "norm_topk_prob", True)
                or any(getattr(p, "bits", None) is None or p.trainable_parameters() for p in projections)):
            return base._feed_forward(self, feed_forward, x)

        def routed():
            # The verifier's own routing, shared expert and shared gate; the routed kernels take every row at once.
            logits, gate = self._linear(feed_forward.gate, x), self._linear(feed_forward.shared_expert_gate, x)
            routing = _fused_moe_router_shared(logits, gate, feed_forward.top_k, True)
            if routing is None:
                gates = mx.softmax(logits, axis = -1, precise = True)
                indices = mx.argpartition(gates, kth = -feed_forward.top_k, axis = -1)[..., -feed_forward.top_k:]
                scores = mx.take_along_axis(gates, indices, axis = -1)
                routing = indices, scores / scores.sum(axis = -1, keepdims = True), mx.sigmoid(gate)
            indices, scores, scale = routing
            rows = (x.shape[0] * x.shape[1], 1, -1)
            out = experts.folded(feed_forward, *(a.reshape(rows) for a in (x, indices, scores, scale)))
            if out is not None:
                return out.reshape(*x.shape[:2], -1)
            shared = self._feed_forward(feed_forward.shared_expert, x)
            out = experts(feed_forward, *(a.reshape(rows) for a in (x, indices, scores, scale, shared)))
            return None if out is None else out.reshape(*x.shape[:2], -1)

        options = _grouped_selection(x.shape[0] * x.shape[1], _projection_quants(projections),
                                     "_unsloth_speculative_call" in vars(feed_forward))
        key = _moe_verify_key(feed_forward, x, projections, options)
        return _verify_admitted(key, lambda: base._feed_forward(self, feed_forward, x), routed)

    methods = {entry: verify if entry == "verify" else entered, "_linear": sliced_linear, "_linears": sliced_linears,
               "_feed_forward": routed_feed_forward, "_unsloth_verify_native": base}
    if family.submit_layers:
        methods["_layer"] = submitted_layer
    tap_pins = family.capabilities.get("layer_taps")
    tap_bindings = None if tap_pins is None else _resolved_bindings(tap_pins)
    if tap_bindings is not None:
        layer_body = methods.get("_layer")
        methods["_unsloth_layer_taps"] = tap_bindings

        def tapped_layer(self, layer, hidden, *args):
            hidden = (layer_body or base._layer)(self, layer, hidden, *args)
            taps = getattr(_VERIFY_STATE, "layer_taps", None)
            if taps is not None and (slot := taps.slots.get(id(layer))) is not None:
                read = self._hyper_connection(taps.reads[slot], hidden)
                taps.hidden[slot] = read[0] if isinstance(read, tuple) else read
            return hidden

        def tapped_hyper_connection(self, module, hidden):
            return _record_layer_tap(module, base._hyper_connection(self, module, hidden))

        methods["_layer"] = tapped_layer
        methods["_hyper_connection"] = tapped_hyper_connection
        if entry == "__call__":
            entry_body = methods[entry]

            def tapped_entry(self, language_model, *args, **kwargs):
                request = _live_tap_request()
                if (request is None or getattr(_VERIFY_STATE, "layer_taps", None) is not None
                        or request.language() is not language_model or not _verify_bindings_intact(tap_bindings)):
                    return entry_body(self, language_model, *args, **kwargs)
                with layer_taps(language_model, request.layer_ids, request.read) as taps:
                    output = entry_body(self, language_model, *args, **kwargs)
                if all(tap is not None for tap in taps):
                    output.hidden_states = list(taps)
                return output

            methods[entry] = tapped_entry
    if tree_bindings is not None:
        inner_layer = methods.get("_layer")

        def narrowed_layer(self, layer, hidden, input_ids, *args):
            # `_model` submits each layer as it is built and hands each the whole block's ids and positions: past a sized
            # tree's first layers, which run while its size waits for the lattice, each layer takes the rows it pays for.
            if getattr(_VERIFY_STATE, "tree_head", None) is not None:
                wide, hidden = input_ids.shape[1], _tree_head_rows(hidden, args[1])
                if (rows := hidden.shape[1]) < wide:
                    input_ids = input_ids[:, :rows]
                    args = tuple(a[..., :rows] if isinstance(a, mx.array) and a.shape[-1] == wide else a for a in args)
                    if (taps := getattr(_VERIFY_STATE, "layer_taps", None)) is not None:   # taken before the block narrowed
                        taps.hidden[:] = [h if h is None or h.shape[1] != wide else h[:, :rows] for h in taps.hidden]
            return (inner_layer or base._layer)(self, layer, hidden, input_ids, *args)

        methods["_layer"] = narrowed_layer
    if held_model is not None:
        methods["_model"] = held_model
    if getattr(base, "_ple", None) is not None and (held_model is not None or tree_bindings is not None):
        methods["_ple"] = staged_ple if held_model is not None else path_ple
    if taped is not None:
        methods["_gated_delta"] = taped_gated_delta
    pins = family.capabilities.get("attention")
    attention_bindings = None if pins is None else _resolved_bindings(pins)
    module = sys.modules.get("mlx_vlm.models.qwen3_5.speculative_verifier")
    if attention_bindings is None or module is None:
        return _moe_verifier_class(type(f"_ScopedVerify{base.__name__}", (base,), methods))

    language = sys.modules.get(family.language)
    qwen4_rms_norm = getattr(language, "Qwen4ExpRMSNorm", None)
    prep_qk_bindings = _resolved_bindings(_PREP_QK_CONTRACT) if qwen4_rms_norm is not None else None

    def block_attention(self, attention, x, mask, cache, position_ids, position_embeddings):
        # The native two-row call launches for both rows' keys, so pairs the rows below can mask come here.
        pair = isinstance(mask, str) and mask == "causal" or isinstance(mask, mx.array) and mask.ndim >= 4
        # A layer `row_invariant_attention` holds attends one-row blocks as its decode steps do.
        invariant, tree = _invariant_attention_held(attention), getattr(_VERIFY_STATE, "tree", None)
        wide_lane = getattr(_VERIFY_STATE, "lane", False) and x.ndim == 3 and x.shape[1] >= _PREP_QK_VERIFY_MIN_ROWS
        causal_lane = (wide_lane and tree is None and isinstance(mask, mx.array) and family.causal_mask is not None
                       and family.causal_mask(attention, cache, x.shape[1]))
        tree_lane = (wide_lane and tree is not None and position_embeddings is None
                     and isinstance(getattr(cache, "offset", None), int))
        prep_qk = ((tree is None or tree_lane) and prep_qk_bindings is not None
                   and _prep_qk_fits(attention, qwen4_rms_norm, x, None if tree_lane else "causal" if causal_lane else mask,
                                     cache, _tree_position_ids(tree.depth, cache.offset, position_ids) if tree_lane
                                     else position_ids, position_embeddings)
                   and _verify_bindings_intact(prep_qk_bindings))
        selection = getattr(_VERIFY_STATE, "tree_selection", None) if tree is not None else None
        # A Fast Verify block whose mask the indexer built causal, or a draft tree at its rows' positions, preps its queries
        # and keys as a causal block does.
        if (not getattr(_VERIFY_STATE, "serving", False) or x.ndim != 3
                or selection is None and (x.shape[1] < 2 and not invariant and not prep_qk or x.shape[1] == 2 and not pair)
                or not _verify_bindings_intact(attention_bindings)):
            return base._attention(self, attention, x, mask, cache, position_ids, position_embeddings)
        batch, length, _ = x.shape
        causal = causal_lane or isinstance(mask, mx.array) and family.causal_mask is not None and family.causal_mask(attention, cache, length)
        q_proj_output, keys, values = self._linears((attention.q_proj, attention.k_proj, attention.v_proj), x)
        if tree is not None:
            if position_embeddings is not None or not isinstance(cache.offset, int):
                raise RuntimeError("a draft tree attends with one row's rotary positions")
            # Each row at its one-token decode's position: the block's first, any rope delta in it, plus its depth.
            position_ids = _tree_position_ids(tree.depth, cache.offset, position_ids)
        prepared = _prepare_qkv_fused(attention, q_proj_output, keys, values, cache if tree is None else _TreeRows(cache),
                                      position_ids, prep_qk_bindings) if prep_qk else None
        if prepared is not None:
            queries, keys, values, gate = prepared
        else:
            queries, keys, values, gate, mask = attention._prepare_projected_qkv(
                q_proj_output, keys, values, cache if tree is None else _TreeRows(cache), position_ids, position_embeddings, mask)
        padded = isinstance(mask, str) and mask == "left_padded_decode"
        if padded:
            mask = None
        if tree is not None:
            output = (_tree_attention(queries, keys, values, attention.scale, tree, invariant) if selection is None
                      else _qsa_tree_attention(queries, keys, values, attention.scale, selection))
            _VERIFY_STATE.tree_layers.add(id(cache))
            if prepared is None:
                return self._linear(attention.o_proj, output.transpose(0, 2, 1, 3).reshape(batch, length, -1) * mx.sigmoid(gate))
            gate = q_proj_output.reshape(batch, length, attention.num_attention_heads, 2, -1)[:, :, :, 1]
            return self._linear(attention.o_proj, _gated_rows(output, gate).reshape(batch, length, -1))
        output = _invariant_attention(queries, keys, values, attention.scale, cache, "causal" if causal else mask,
                                      attend = _verify_invariant_attention(length)) if invariant else None
        if output is None and (length > 1 or padded):
            output = self._helpers()._qwen3_5_left_padded_attention(
                queries, keys, values, cache = cache, scale = attention.scale, mask = mask)
        if output is None and length == 1:
            output = module.scaled_dot_product_attention(queries, keys, values, cache = cache, scale = attention.scale, mask = mask)
        if output is None:
            prefix = module.kv_sequence_length(keys) - length

            def per_row():
                return mx.concatenate([module.scaled_dot_product_attention(
                    queries[:, :, i : i + 1, :], module.slice_kv_sequence(keys, prefix + i + 1),
                    module.slice_kv_sequence(values, prefix + i + 1), cache = cache, scale = attention.scale,
                    mask = mask[..., i : i + 1, : prefix + i + 1] if isinstance(mask, mx.array) and mask.ndim >= 4 else None,
                ) for i in range(length)], axis = 2)
            output = _exact_attention(queries, keys, values, attention.scale, cache, "causal" if causal else mask, per_row)
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self._linear(attention.o_proj, output * mx.sigmoid(gate))

    if f"{family.forward}._qsa_attention" not in pins.get(family.language, {}) or language is None:
        return type(f"_ScopedVerify{base.__name__}", (base,), {**methods, "_attention": block_attention})

    def block_qsa_attention(self, attention, x, cache, position_ids, mask):
        # mlx-vlm verifies a sparse-regime block wider than two rows as ordered pairs. Its own selection branch takes the
        # whole block, each row scored, selected and attended as its decode step (one geometry for any row count).
        indexer, length = attention.indexer, x.shape[1] if x.ndim == 3 else 0
        if (tree := getattr(_VERIFY_STATE, "tree", None)) is not None:
            if "_unsloth_qsa_pending" in getattr(cache, "__dict__", ()):
                _flush_qsa_pending(cache)
            sparse = type(getattr(cache, "offset", None)) is int and _qsa_tree_sparse(indexer, cache.offset)
            if (type(cache) is not language.QSAKVCache or x.shape[0] != 1 or tree_bindings is None
                    or not _qsa_tree_fits(attention, cache, length) or not _verify_bindings_intact(tree_bindings)
                    or sparse and not (getattr(_VERIFY_STATE, "serving", False) and _verify_bindings_intact(attention_bindings))):
                raise RuntimeError("a draft tree's QSA block needs the indexer's dense regime or admitted sparse trees")
            start = 0 if cache.index_keys is None else cache.index_keys.shape[1]
            if sparse:
                at = (mx.full((1, 1), cache.offset, mx.int32) + tree.depth if position_ids is None
                      else _tree_position_ids(tree.depth, cache.offset, position_ids))
                selection = _qsa_tree_select(indexer, self._linear(indexer.index_qk_proj, x), cache, at, tree)
                selection.split = _QSA_TREE_SPLIT.get((_qsa_tree_geometry(attention, cache.keys.dtype), length), False)
                _VERIFY_STATE.tree_selection = selection
                try:
                    output = self._attention(attention, x, None, cache, position_ids, None)
                finally:
                    _VERIFY_STATE.tree_selection = None
            else:
                output = base._qsa_attention(self, attention, x, cache, position_ids, mask)
            # The commit appends its path's index keys again, at their decode steps' positions (a sparse select's, anchor at 0).
            positions = cache.index_position_ids[..., start:]
            cache._unsloth_tree_index = cache.index_keys[:, start:], positions if sparse else positions[..., :1] + tree.depth
            _VERIFY_STATE.tree_layers.add((id(cache), "index"))
            return output
        cache_base = getattr(type(cache), "_unsloth_deferred_qsa_native", type(cache))
        if (length == 1 and getattr(_VERIFY_STATE, "serving", False)
                and cache_base in (language.QSAKVCache, language.QSAQuantizedKVCache, language.BatchQSAKVCache)
                and not (isinstance(mask, str) and mask == "left_padded_decode")
                and not indexer.training and _verify_bindings_intact(attention_bindings)
                and _qsa_defer_eligible(indexer, x)
                and _stock_linear_pinned(nn.QuantizedLinear.__call__)
                and os.environ.get("UNSLOTH_MLX_DEFERRED_QSA_INDEXER", "1") != "0"):
            pending = cache.__dict__.get("_unsloth_qsa_pending")
            stream = mx.default_stream(mx.default_device())
            if pending is not None and (pending.indexer is not indexer or pending.stream != stream):
                _flush_qsa_pending(cache)
                pending = None
            if pending is None:
                cur_k = cache.__dict__.get("index_keys")
                base_len = (int(cache.__dict__["index_offset"]) if "index_offset" in cache.__dict__
                            else (0 if cur_k is None else int(cur_k.shape[1])))
                cur_len = base_len
            else:
                base_len, cur_len = pending.base_len, pending.base_len + len(pending.xs)
            if (cur_len + 1) // indexer.compress_ratio <= indexer.block_topk:
                pos = position_ids if position_ids is not None else indexer._default_position_ids(x.shape[0], cache.offset, 1)
                if pending is None:
                    cache.__dict__["_unsloth_qsa_pending"] = _PendingQSA(indexer, [x], [pos], self._linear, base_len, stream)
                    cache.__class__ = _deferred_qsa_cache_class(cache_base)
                else:
                    pending.xs.append(x)
                    pending.positions.append(pos)
                # Advance index_offset eagerly for length queries; _flush_qsa_pending rewinds to base_len before update_indexer.
                if "index_offset" in cache.__dict__:
                    cache.__dict__["index_offset"] = cur_len + 1
                return self._attention(attention, x, mask, cache, position_ids, None)
        if "_unsloth_qsa_pending" in getattr(cache, "__dict__", ()):
            _flush_qsa_pending(cache)
        past = getattr(cache, "index_offset", getattr(cache, "offset", 0))
        native = lambda c: base._qsa_attention(self, attention, x, c, position_ids, mask)
        # A single unquantized cache only: the twin below copies its own state, and a quantized one attends densely.
        if (length < 3 or not getattr(_VERIFY_STATE, "serving", False) or type(cache) is not language.QSAKVCache
                or type(past) is not int or past + 1 < (indexer.block_topk + 1) * indexer.compress_ratio
                or not _verify_bindings_intact(attention_bindings)
                or getattr(type(indexer).select_from_projected, "_unsloth_exact_route_of", None) is None
                or not _QSA_VERDICTS.get((indexer.n_heads, indexer.head_dim, indexer.block_topk, False))):
            return native(cache)

        def block(c):
            selection = indexer.select_from_projected(self._linear(indexer.index_qk_proj, x), c, position_ids)
            if selection is None or selection.key_len // indexer.compress_ratio <= indexer.block_topk:
                return self._attention(attention, x, mask, c, position_ids, None)
            q_proj, keys, values = self._linears((attention.q_proj, attention.k_proj, attention.v_proj), x)
            queries, keys, values, gate, _ = attention._prepare_projected_qkv(q_proj, keys, values, c, position_ids,
                                                                              None, None)
            output = language.dispatch_qsa_attention(
                queries, keys, values, selection.selected_blocks, selection.query_ends, cache = c, scale = attention.scale,
                block_size = indexer.compress_ratio, causal = True, mask = mask,
                mask_factory = lambda: indexer.build_mask(selection), allow_sparse_decode = True)
            output = output.transpose(0, 2, 1, 3).reshape(*x.shape[:2], -1)
            return self._linear(attention.o_proj, output * mx.sigmoid(gate))

        projections = (indexer.index_qk_proj, attention.q_proj, attention.k_proj, attention.v_proj, attention.o_proj)
        lanes = _lanes_project(projections, length)
        key = ("qsa_block", x.shape[:2], x.dtype, lanes)
        verdict = _VERIFY_VERDICTS.get(key)
        if verdict:
            return block(cache)
        if verdict is False:
            return native(cache)
        # First use: the block on a twin of the cache, then the native pairs on the cache itself (both write the
        # same key slots, the pairs last), compared bit for bit.
        twin = copy.copy(cache)
        for name, value in list(vars(cache).items()):
            if isinstance(value, (list, dict)):
                setattr(twin, name, copy.copy(value))
        # The twin projects as the pairs do; Fast Verify's lanes then serve the block as every block this wide.
        with native_lane_projections() if lanes and not _lanes_project(projections, 2) else nullcontext():
            candidate = block(twin)
        reference = native(cache)
        _staged_ready()
        try:
            verdict = _settled(candidate.dtype == reference.dtype and candidate.shape == reference.shape
                               and mx.array_equal(candidate.view(mx.uint16), reference.view(mx.uint16)).item())
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            return reference  # inside a function transformation, which cannot evaluate; checked later
        _VERIFY_VERDICTS[key] = verdict
        if not verdict:
            logger.warning("a QSA verify block differs from mlx-vlm's paired verify for %s; the pairs stay in use", key)
        return reference

    return _moe_verifier_class(type(f"_ScopedVerify{base.__name__}", (base,),
                {**methods, "_attention": block_attention, "_qsa_attention": block_qsa_attention}))


def _exact_verify_class(base, name, *cache_key):
    return _build_exact_verify_class(base, name, *cache_key, *_exact_verify_state_key(base, name))


_exact_verify_class.__wrapped__ = _build_exact_verify_class.__wrapped__
_exact_verify_class.cache_info = _build_exact_verify_class.cache_info
_exact_verify_class.cache_clear = _build_exact_verify_class.cache_clear


@contextmanager
def _exact_forwards(model, forwards, modules):
    """Serve each family of `forwards` (names in `SPECULATIVE_FAMILIES`) for the language models of `model` it belongs to."""
    owners, verifiers = [], []
    try:
        with _VERIFY_LOCK:
            usable = not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None) and mx.metal.is_available()
            for name in forwards if usable else ():
                family = SPECULATIVE_FAMILIES[name]
                language = sys.modules.get(family.language)
                native = getattr(sys.modules.get(family.module), family.forward, None)
                call = getattr(getattr(language, "LanguageModel", None), "__call__", None)
                target = getattr(language, family.target, None)
                if call is None or native is None or _verifier_native(type(target)) is not native:
                    continue
                # qwen3_5_moe inherits the call; a shared module is yielded once per path.
                walked = tuple(_fusion_modules(model, modules))
                found = {id(module): (path, module) for path, module in walked
                         if getattr(type(module), "__call__", None) is call}
                methods = [getattr(native, method, None) for method in _VERIFY_METHODS]
                patched = _exact_verify_class(native, name, *methods) if found else None
                if patched is not None:
                    target._unsloth_verify_scopes = getattr(target, "_unsloth_verify_scopes", 0) + 1
                    target.__dict__.setdefault("_unsloth_verify_layer", patched)
                    _layer_verifier(target, native)
                    verifiers.append(target)
                    for path, module in found.values():
                        module._unsloth_verify_scopes = getattr(module, "_unsloth_verify_scopes", 0) + 1
                        if family.entry == "__call__":
                            shared = vars(module).setdefault("_unsloth_plain_moe_shared", _PlainMoEShared())
                            # Its subtree, off the walk this scope was given rather than another one.
                            for child_path, child in walked:
                                if path and child_path != path and not child_path.startswith(path + "."):
                                    continue
                                experts = vars(child).get("_unsloth_moe_routed")
                                if experts is not None:
                                    experts.shared = shared
                                    for plan in experts.plans():
                                        if not plan.stale:   # kept plans join when rechecked
                                            plan.share(shared)
                        owners.append(module)
        # The scopes bound a generation: a prefill that raised before its finish leaves no tap request past them.
        # Kept scopes outlive their generations, which inference_scopes bounds instead.
        with nullcontext() if _KEPT_ENTRY.get() else layer_tap_requests():
            yield model
    finally:
        with _VERIFY_LOCK:
            for owner in owners + verifiers:
                owner._unsloth_verify_scopes -= 1
                if not owner._unsloth_verify_scopes:
                    owner.__dict__.pop("_unsloth_verify_scopes", None)
                    owner.__dict__.pop("_unsloth_plain_moe_shared", None)
                    if any(owner is verifier for verifier in verifiers):
                        owner.__dict__.pop("_unsloth_moe_verify_context", None)
                        owner.__dict__.pop("_unsloth_verify_layer", None)
                        _layer_verifier(owner, _verifier_native(type(owner)))


def _verifier_native(cls):
    """The mlx-vlm class under the verify scopes' layers."""
    for name in ("_unsloth_lane_verify_native", "_unsloth_verify_native"):
        cls = vars(cls).get(name, cls)
    return cls


def _layer_verifier(target, native):
    """The verifier's class from the scopes holding it, so either scope can nest in the other: the exact layer its
    first scope installed over the native class, then the lane layer on top. Held layers are never re-resolved."""
    cls = native
    if getattr(target, "_unsloth_verify_scopes", 0):
        cls = target._unsloth_verify_layer
    if getattr(target, "_unsloth_lane_verify_scopes", 0):
        cls = _lane_verify_class(cls)
    target.__class__ = cls


@contextmanager
def exact_speculative_verify(model, *, _modules = None):
    """Speed up mlx-vlm's exact speculative verifier for Qwen3.5 language models during serialized inference.

    Each layer of a verify block is submitted for evaluation as it is built, so the GPU runs while the host builds on.
    A verify block wider than the eight rows mlx-vlm's fused verify kernels serve runs each frozen
    quantized projection over balanced row slices, once its first block of that shape matched the
    native call bit for bit. A sparse block's routed experts run on the decode kernels on the same condition, and
    over a long KV cache a block wider than two rows reads each full-attention layer's keys and values once per
    pair of rows instead of once per row, where that measured faster on this device. A block's gated-delta layers
    write only their final state, and the commit replays each layer over the retained prefix with the same kernel
    instead of keeping every step's state, once replays of a key's first block matched every per-step state bit
    for bit. 4-, 5-, 6- and 8-bit affine projections run every row of a block in one call per eight rows, each row
    with its one-row decode arithmetic, on the same condition; `UNSLOTH_MLX_VERIFY_QMV_ROWS=0` keeps them native.
    Quantized projections mlx-vlm's exact affine kernel refuses (N % 8 or K % 512 off, as a MoE shared-expert gate's)
    run each row as the one-row call does, which mlx-vlm's gather does not. Only verify calls of the
    language models found here are served; other, training and distributed models, and an mlx-vlm whose verifier
    drifted, keep the native methods.
    """
    with _exact_forwards(model, [n for n, f in SPECULATIVE_FAMILIES.items() if f.entry == "verify"], _modules):
        yield model


@contextmanager
def exact_batch_invariant_decode(model, *, _modules = None):
    """Speed up the batch-invariant forward qwen4_exp runs its one-token decode steps and its speculative verify blocks
    on, during serialized inference.

    As `exact_speculative_verify` does for the Qwen3.5 verifier, frozen quantized projections in blocks wider than
    eight rows run over balanced row slices and sparse blocks' routed experts run on the decode kernels, each once its
    first call of that shape matched the native call bit for bit; affine projections of multi-row blocks run their
    rows together as there. A speculative block's gated-delta layers are taped and fused as the Qwen3.5 verifier's
    are, each cache replaying its retained prefix on its own commit. A one-token step's gated-delta layers run their
    convolution through gated norm in that fused launch, once a first step of each layout matched the native method
    bit for bit (`UNSLOTH_MLX_FUSED_GDN_VERIFY=0` keeps both native). A one-token step's disk PLE rows are read once
    its forward is built, so the build overlaps the previous step (`UNSLOTH_MLX_STAGED_PLE_ROWS=0` reads them inside
    the forward). The forward already submits each layer. Only calls
    of the language models found here are served; other, training and distributed models, and an mlx-vlm whose
    forward drifted, keep the native methods.
    """
    with _exact_forwards(model, [n for n, f in SPECULATIVE_FAMILIES.items() if f.entry != "verify"], _modules):
        yield model


_DFLASH2 = "mlx_vlm.speculative.drafters.dflash2.dflash2"
_DFLASH2_CONTRACT = {_DFLASH2: {
    "_grouped_dynamic_convolve": "5ab4bc6fa008dbf5",
    "GroupedDynamicCausalConv.prepare": "ac69137fe6f70673",
    "GroupedDynamicCausalConv.finish": "9c486c6f81e51dcb",
    "CandidateSelector.select": "3b72a48573b5e422",
}}


@functools.cache
def _dynamic_convolve(group_size):
    # `_grouped_dynamic_convolve`'s arithmetic in one compiled kernel instead of a handful per tap.
    def convolve(hidden, dynamic, base):
        batch, length, size = hidden.shape
        groups = size // group_size
        blocks = hidden.reshape(batch, length, groups, group_size)
        dynamic = dynamic.reshape(batch, length, base.shape[0], groups, 1)
        output = mx.zeros_like(blocks)
        for offset in range(base.shape[0]):
            values = blocks if offset == 0 else mx.pad(blocks, [(0, 0), (offset, 0), (0, 0), (0, 0)])[:, :length]
            kernel = base[offset].reshape(1, 1, groups, group_size).astype(hidden.dtype)
            output = output + (kernel + dynamic[:, :, offset]) * values
        return output.reshape(hidden.shape)
    return mx.compile(convolve)


@functools.cache
def _draft_convolution_kernel(residual):
    return mx.fast.metal_kernel(
        name = "unsloth_draft_convolution" + "_residual" * residual,
        input_names = ["hidden", "dynamic", "base", *(["residual"] if residual else [])], output_names = ["out"],
        ensure_row_contiguous = False, compile_options = {"math_mode": "safe"},
        source = r"""
            uint i = thread_position_in_grid.x;
            uint C = hidden_shape[2], L = hidden_shape[1];
            if (i >= hidden_shape[0] * L * C) return;
            uint c = i % C, r = (i / C) % L, b = i / (C * L);
            T sum = T(0);
            for (uint t = 0; t < base_shape[0]; ++t) {
                T v = r < t ? T(0) : hidden[b * hidden_strides[0] + (r - t) * hidden_strides[1] + c * hidden_strides[2]];
                T k = T(float(base[t * base_strides[0] + c * base_strides[1]])
                      + float(dynamic[b * dynamic_strides[0] + r * dynamic_strides[1]
                                    + t * dynamic_strides[2] + (c / GROUP) * dynamic_strides[3]]));
                T product = T(float(k) * float(v));
                sum = T(float(sum) + float(product));
            }
        """ + ("out[i] = T(float(residual[b * residual_strides[0] + r * residual_strides[1] + c * residual_strides[2]]) + float(sum));"
                 if residual else "out[i] = sum;"))


def _draft_convolution(hidden, dynamic, base, group_size, residual = None):
    if (mx.default_device() != mx.gpu
            or hidden.dtype not in _HALF or hidden.ndim != 3 or not hidden.size
            or group_size <= 0 or hidden.shape[-1] % group_size
            or dynamic.shape != (*hidden.shape[:2], base.shape[0], hidden.shape[-1] // group_size)
            or base.shape != (base.shape[0], hidden.shape[-1]) or dynamic.dtype != hidden.dtype or base.dtype != hidden.dtype
            or residual is not None and (residual.shape != hidden.shape or residual.dtype != hidden.dtype)):
        return None
    return _draft_convolution_kernel(residual is not None)(
        inputs = [hidden, dynamic, base, *([] if residual is None else [residual])],
        template = [("T", hidden.dtype), ("GROUP", group_size)], grid = (hidden.size, 1, 1),
        threadgroup = (256, 1, 1), output_shapes = [hidden.shape], output_dtypes = [hidden.dtype])[0]


@functools.cache
def _draft_selector_kernel():
    return mx.fast.metal_kernel(
        name = "unsloth_draft_candidate_walk", input_names = ["pred", "hidden", "succ", "unary", "ids", "anchor"],
        output_names = ["path", "confidence"], compile_options = {"math_mode": "safe"}, source = r"""
            uint b = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup;
            uint candidate = simdgroup_index_in_threadgroup;
            threadgroup float scores[TOP];
            threadgroup uint previous;
            if (thread_index_in_threadgroup == 0) previous = anchor[b];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint p = 0; p < LENGTH; ++p) {
                uint token = ids[(b * LENGTH + p) * TOP + candidate];
                float total = 0.0f;
                for (uint r = lane; r < RANK; r += 32) {
                    T a = T(float(pred[previous * RANK + r]) * float(hidden[(b * LENGTH + p) * RANK + r]));
                    T product = T(float(a) * float(succ[token * RANK + r]));
                    total += float(product);
                }
                total = simd_sum(total);
                if (lane == 0) scores[candidate] = float(T(float(unary[(b * LENGTH + p) * TOP + candidate]) + float(T(total))));
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (thread_index_in_threadgroup == 0) {
                    uint best = 0;
                    for (uint j = 1; j < TOP; ++j) if (scores[j] > scores[best]) best = j;
                    previous = ids[(b * LENGTH + p) * TOP + best];
                    path[b * LENGTH + p] = previous;
                    float denominator = 0.0f;
                    for (uint j = 0; j < TOP; ++j) denominator += exp(scores[j] - scores[best]);
                    confidence[b * LENGTH + p] = 1.0f / denominator;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        """)


def _draft_selector(selector, previous, hidden, candidates, unary):
    pred, succ = selector.predecessor_codebook, selector.successor_codebook
    if (mx.default_device() != mx.gpu or selector.training or hidden.dtype not in _HALF
            or hidden.ndim != 3 or candidates.ndim != 3 or candidates.shape[:2] != hidden.shape[:2]
            or unary.shape != candidates.shape or previous.shape != candidates.shape
            or not 0 < candidates.shape[-1] <= 32 or not 0 < hidden.shape[1] <= matmul.LANE_QMM_MAX_ROWS
            or type(pred) is not nn.Embedding or type(succ) is not nn.Embedding
            or pred.weight.dtype != hidden.dtype or succ.weight.dtype != hidden.dtype
            or unary.dtype != hidden.dtype or candidates.dtype not in (mx.int32, mx.uint32, mx.int64, mx.uint64)
            or pred.weight.shape != succ.weight.shape or not 0 < pred.weight.shape[1] <= 1024):
        return None
    projected = selector.hidden_projection(hidden)
    if projected.dtype != hidden.dtype or projected.shape != (*hidden.shape[:2], pred.weight.shape[1]):
        return None
    path, confidence = _draft_selector_kernel()(
        inputs = [pred.weight, projected, succ.weight, unary, candidates, previous[:, 0, 0]],
        template = [("T", hidden.dtype), ("TOP", candidates.shape[-1]), ("LENGTH", hidden.shape[1]), ("RANK", projected.shape[-1])],
        grid = (32 * candidates.shape[-1] * hidden.shape[0], 1, 1), threadgroup = (32 * candidates.shape[-1], 1, 1),
        output_shapes = [hidden.shape[:2], hidden.shape[:2]], output_dtypes = [candidates.dtype, mx.float32])
    if selector.__dict__.get("_unsloth_wants_confidence"):
        selector.__dict__["_unsloth_confidence"] = confidence
    return path


def _top_candidates(logits, k):
    # Metal's argpartition sorts the whole vocabulary; each chunk's top k, then theirs, select the same entries in the
    # same order, as its sort is stable. A vocabulary no chunk divides keeps the one call, which padding could change.
    chunk = next((c for c in (512, 256) if logits.shape[-1] % c == 0 and logits.shape[-1] > 2 * c and k <= c), None)
    if chunk is None:
        return mx.argpartition(logits, -k, axis = -1)[..., -k:]
    blocks = logits.reshape(*logits.shape[:-1], -1, chunk)
    local = mx.argpartition(blocks, -k, axis = -1)[..., -k:]
    offsets = (mx.arange(blocks.shape[-2]) * chunk).astype(local.dtype)
    index = (local + offsets[:, None]).reshape(*logits.shape[:-1], -1)
    pick = mx.argpartition(mx.take_along_axis(blocks, local, axis = -1).reshape(index.shape), -k, axis = -1)[..., -k:]
    return mx.take_along_axis(index, pick, axis = -1)


def _candidate_scores(predecessors, hidden, successors, unary):
    # Adjacent-position edges use CandidateSelector.select's own bf16 product and sum.
    edges = mx.sum((predecessors * hidden[:, :, None])[:, :, :, None] * successors[:, :, None], axis = -1)
    return unary[:, :, None] + edges


@mx.compile
def _candidate_walk(predecessors, hidden, successors, unary, candidates, with_confidence = False):
    # The greedy walk over the edge tables.
    scores = _candidate_scores(predecessors, hidden, successors, unary)
    choice, path, confidence = mx.zeros((candidates.shape[0],), mx.int32), [], []
    for position in range(candidates.shape[1]):
        row = mx.take_along_axis(scores[:, position], choice[:, None, None], axis = 1)[:, 0]
        selected = mx.argmax(row, axis = -1)
        path.append(mx.take_along_axis(candidates[:, position], selected[:, None], axis = -1)[:, 0])
        if with_confidence:
            confidence.append(mx.take_along_axis(mx.softmax(row.astype(mx.float32), axis = -1), selected[:, None], axis = -1)[:, 0])
        choice = selected.astype(mx.int32)
    path = mx.stack(path, axis = 1)
    return (path, mx.stack(confidence, axis = 1)) if with_confidence else path


def _selector_walk(selector, previous, hidden, candidates, unary):
    """The selector's greedy walk; a selector asked for confidences also leaves each drafted position's probability."""
    if (path := _draft_selector(selector, previous, hidden, candidates, unary)) is not None:
        return path
    tables = (selector.predecessor_codebook(previous), selector.hidden_projection(hidden),
              selector.successor_codebook(candidates), unary)
    if selector.__dict__.get("_unsloth_wants_confidence"):
        path, selector.__dict__["_unsloth_confidence"] = _candidate_walk(*tables, candidates, True)
        return path
    return _candidate_walk(*tables, candidates)


def _fused_dflash2_serves(module):
    # Checked against the native methods on Metal; the CPU's argpartition does not sort.
    checks = getattr(_VERIFY_STATE, "verify_checks", None)
    if checks is not None:
        is_gpu = checks.get("is_gpu")
        if is_gpu is None:
            is_gpu = checks["is_gpu"] = (mx.default_device() == mx.gpu)
        return is_gpu and _verify_bindings_intact(module._unsloth_fused_bindings)
    return mx.default_device() == mx.gpu and _bindings_intact(module._unsloth_fused_bindings)


@functools.cache
def _fused_dflash2_class(base):
    if hasattr(base, "select"):
        def select(self, hidden, logits, anchor_ids, sampler):
            if callable(getattr(sampler, "sample_proposal", None)) or not _fused_dflash2_serves(self):
                return base.select(self, hidden, logits, anchor_ids, sampler)
            candidates = _top_candidates(logits, self.top_k)
            # Position 0 follows the anchor, each later one every candidate before it.
            previous = mx.concatenate([mx.broadcast_to(anchor_ids.reshape(-1, 1, 1), (candidates.shape[0], 1, self.top_k)),
                                       candidates[:, :-1]], axis = 1)
            return _selector_walk(self, previous, hidden, candidates, mx.take_along_axis(logits, candidates, axis = -1))
        return type(f"_Fused{base.__name__}", (base,), {"select": select, "_unsloth_fused_native": base})

    def prepare(self, hidden):
        if not _fused_dflash2_serves(self):
            return base.prepare(self, hidden)
        groups = hidden.shape[-1] // self.group_size
        dynamic = self.kernel_projection(hidden).reshape(*hidden.shape[:-1], 2, self.kernel_size, groups)
        prepared = None if self.training else _draft_convolution(hidden, dynamic[..., 0, :, :], self.base_kernel[0], self.group_size)
        if prepared is None:
            prepared = _dynamic_convolve(self.group_size)(hidden, dynamic[..., 0, :, :], self.base_kernel[0])
        return prepared, dynamic[..., 1, :, :]

    def finish(self, hidden, dynamic):
        if not _fused_dflash2_serves(self):
            return base.finish(self, hidden, dynamic)
        result = None if self.training else _draft_convolution(hidden, dynamic, self.base_kernel[1], self.group_size)
        return _dynamic_convolve(self.group_size)(hidden, dynamic, self.base_kernel[1]) if result is None else result

    return type(f"_Fused{base.__name__}", (base,), {"prepare": prepare, "finish": finish, "_unsloth_fused_native": base})


def fused_drafter_ops(model) -> int:
    """Run a DFlash2 drafter's grouped dynamic convolutions and greedy candidate selection in a few kernels instead of
    hundreds; returns how many modules now do. Each produces the drafts mlx-vlm's methods do, bit for bit."""
    module = sys.modules.get(_DFLASH2)
    bindings = _resolved_bindings(_DFLASH2_CONTRACT) if module is not None else None
    if bindings is None:
        return 0
    fused = [child for _, child in model.named_modules()
             if type(child) in (module.GroupedDynamicCausalConv, module.CandidateSelector)]
    for child in fused:
        child.__dict__["_unsloth_fused_bindings"] = bindings
        child.__class__ = _fused_dflash2_class(type(child))
    return len(fused)


class TreeBlock(NamedTuple):
    """A draft tree's rows, parents first, row 0 the anchor: each row's `depth`, its `path` from the anchor (block rows [n, A],
    itself last, zero padded), the stack slot it keeps its state in for later children (`fork`) and the one it restores its
    parent's state from (`back`), -1 for none."""
    depth: mx.array
    path: mx.array
    fork: mx.array
    back: mx.array

    def first(self, rows):
        return TreeBlock(self.depth[:rows], self.path[:rows], self.fork[:rows], self.back[:rows])


# One threadgroup grows the tree best first over the selector's lattice: a node's score is the sum of log p along its
# path, p = sigmoid(alpha + beta * logit q) by `calibration`'s [alpha, beta] rows at the node's depth (the last one's past
# them), q the softmax over the TOP candidates of (unary + edge from its parent). A child never scores above its
# parent, so the first n nodes taken are a tree for every n. They go out in preorder, siblings best first, with the order
# each was taken in (`tree_rank`): a row's first child is the row after it. With TAKEN they go out as taken: m rows' tree first.
_DRAFT_TREE_KERNEL = r"""
    constexpr uint CAP = FRONTIER;
    uint candidate = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    threadgroup float scores[TOP];
    threadgroup float frontier[CAP * TOP];
    threadgroup uint entries[CAP * TOP];
    threadgroup int parents[CAP], tokens[CAP], depths[CAP];
    threadgroup float totals[CAP], logqs[CAP], frontier_logq[CAP * TOP];
    threadgroup uint frontier_size, taken, expand;
    if (thread_index_in_threadgroup == 0) {
        frontier_size = 0;
        taken = 1;
        expand = 0;
        parents[0] = -1;
        tokens[0] = anchor[0];
        depths[0] = 0;
        totals[0] = 0.0f;
        logqs[0] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 0; step + 1 < CAP; ++step) {
        const uint node = expand;
        const int position = depths[node];
        const bool grows = position < int(LENGTH) && node < CAP;
        if (grows) {
            const uint previous = uint(tokens[node]);
            const uint token = ids[position * TOP + candidate];
            float total = 0.0f;
            for (uint r = lane; r < RANK; r += 32) {
                total += float(pred[previous * RANK + r]) * float(hidden[position * RANK + r]) * float(succ[token * RANK + r]);
            }
            total = simd_sum(total);
            if (lane == 0) scores[candidate] = float(unary[position * TOP + candidate]) + total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thread_index_in_threadgroup == 0) {
            if (grows) {
                float top = scores[0];
                for (uint j = 1; j < TOP; ++j) top = max(top, scores[j]);
                float denominator = 0.0f;
                for (uint j = 0; j < TOP; ++j) denominator += exp(scores[j] - top);
                const float log_denominator = log(denominator);
                const uint depth = min(uint(position), uint(DEPTHS) - 1u);
                const uint base = frontier_size;
                float prob_sum = 0.0f;
                for (uint j = 0; j < TOP; ++j) {
                    const float logq = scores[j] - top - log_denominator;
                    const float q = clamp(exp(logq), 1e-6f, 1.0f - 1e-6f);
                    const float z = calibration[depth] + calibration[DEPTHS + depth] * log(q / (1.0f - q));
                    const float neg_logp = log(1.0f + exp(-z));
                    prob_sum += exp(-neg_logp);
                    frontier[frontier_size] = totals[node] - neg_logp;
                    frontier_logq[frontier_size] = logq;
                    entries[frontier_size] = node | (j << 8) | (uint(position) << 16);
                    ++frontier_size;
                }
                if (prob_sum > 1.0f) {
                    const float log_norm = log(prob_sum);
                    for (uint j = 0; j < TOP; ++j) frontier[base + j] -= log_norm;
                }
            }
            float best = -INFINITY;
            uint at = 0;
            for (uint i = 0; i < frontier_size; ++i) if (frontier[i] > best) { best = frontier[i]; at = i; }
            const uint entry = entries[at], from = entry & 255u, j = (entry >> 8) & 255u, p = entry >> 16;
            frontier[at] = -INFINITY;
            const uint row = taken++;
            parents[row] = int(from);
            tokens[row] = int(ids[p * TOP + j]);
            depths[row] = depths[from] + 1;
            totals[row] = best;
            logqs[row] = frontier_logq[at];
            expand = row;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (TAKEN && thread_index_in_threadgroup == 0) {
        // A row whose children are not all the row after it keeps its state for them, in a slot of its own.
        int slots[CAP], kept = 0;
        for (uint at = 0; at < CAP; ++at) {
            const int up = parents[at];
            tree_tokens[at] = tokens[at];
            tree_rank[at] = int(at);
            tree_score[at] = totals[at];
            tree_logq[at] = logqs[at];
            tree_depth[at] = depths[at];
            tree_parent[at] = up;
            for (int d = 0; d < int(A); ++d) tree_path[at * A + d] = d < depths[at] ? tree_path[uint(up) * A + d] : 0;
            tree_path[at * A + depths[at]] = int(at);
            slots[at] = -1;
            for (uint child = at + 2; child < CAP; ++child) if (uint(parents[child]) == at) slots[at] = kept;
            kept += slots[at] >= 0;
            tree_fork[at] = slots[at];
            tree_back[at] = at != 0 && up != int(at) - 1 ? slots[up] : -1;
        }
    } else if (thread_index_in_threadgroup == 0) {
        // Preorder; a node's children are those with its index as parent, in taking order.
        const uint n = CAP;
        int stack[CAP], rank[CAP], slots[CAP];
        uint top = 0, out = 0;
        stack[top++] = 0;
        int open_forks = 0;
        for (uint i = 0; i < n; ++i) slots[i] = -1;
        while (top > 0) {
            const uint at = uint(stack[--top]);
            rank[at] = int(out);
            tree_tokens[out] = tokens[at];
            tree_rank[out] = int(at);
            tree_score[out] = totals[at];
            tree_logq[out] = logqs[at];
            tree_depth[out] = depths[at];
            tree_parent[out] = at == 0 ? -1 : rank[parents[at]];
            for (uint d = 0; d < A; ++d) tree_path[out * A + d] = 0;
            if (at != 0) {
                const int up = rank[parents[at]];
                for (int d = 0; d < depths[at]; ++d) tree_path[out * A + d] = tree_path[up * A + d];
            }
            tree_path[out * A + depths[at]] = int(out);
            uint children = 0;
            for (int child = int(n) - 1; child > int(at); --child) {
                if (uint(parents[child]) == at) {
                    stack[top++] = child;
                    ++children;
                }
            }
            tree_fork[out] = -1;
            tree_back[out] = -1;
            if (children > 1) {
                // The slot stays this node's while its children run, so nested forks stack up.
                slots[at] = open_forks++;
                tree_fork[out] = slots[at];
            }
            if (at != 0 && out > 0 && tree_parent[out] != int(out) - 1) {
                tree_back[out] = slots[parents[at]];
            }
            ++out;
        }
    }
"""
_DRAFT_TREE_ACCEPT = r"""
    // From the anchor into the child whose token is the target's own after its parent, for as long as there is one.
    uint at = 0, count = 0;
    for (uint i = 0; i < L; ++i) path[i] = 0;
    for (uint row = 1; row < L; ++row) {
        if (parent[row] == int(at) && tokens[row] == target[at]) {
            path[++count] = int(row);
            at = row;
        }
    }
    accepted[0] = int(count);
    accepted[1] = int(at);
"""

@functools.cache
def _draft_tree_kernels():
    return (mx.fast.metal_kernel(
        name = "unsloth_draft_tree", input_names = ["pred", "hidden", "succ", "unary", "ids", "anchor", "calibration"],
        output_names = ["tree_tokens", "tree_depth", "tree_parent", "tree_path", "tree_fork", "tree_back", "tree_rank", "tree_score",
                        "tree_logq"],
        compile_options = {"math_mode": "safe"}, source = _DRAFT_TREE_KERNEL),
        mx.fast.metal_kernel(name = "unsloth_draft_tree_accept", input_names = ["tokens", "parent", "target", "L"],
                             output_names = ["path", "accepted"], source = _DRAFT_TREE_ACCEPT))


class DraftTree(NamedTuple):
    """A drafter's best-first tree: `tokens` [n], row 0 the anchor, `parent` [n], the verify's `block`, and the order each
    row's node was taken in (`rank`): the rows of rank below m are this lattice's tree of m rows. `score` is each row's
    log probability along its path, `logq` the selector's for its last edge, `first(m)` that tree of m rows in taking order."""
    tokens: mx.array
    parent: mx.array
    block: TreeBlock
    rank: mx.array
    score: mx.array = None
    logq: mx.array = None

    def first(self, rows):
        return DraftTree(self.tokens[:rows], self.parent[:rows], self.block.first(rows), self.rank[:rows], self.score[:rows],
                         self.logq[:rows])


_TAKEN_TREE_ROWS = 10  # a gated delta layer keeps eight forked states, and the last two rows fork none


def draft_tree(selector, hidden, anchor, candidates, unary, rows, taken = False, calibration = None):
    """The first `rows` nodes of the best-first tree over a block's candidate lattice, for one drafting row: best by the
    selector's own probabilities, or by those `calibration`'s float32 [2, depths] rows of alpha and beta map them to."""
    return _lattice_tree(selector.predecessor_codebook.weight, selector.hidden_projection(hidden), selector.successor_codebook.weight,
                         anchor, candidates, unary, rows, taken, calibration)


def _lattice_tree(pred, projected, succ, anchor, candidates, unary, rows, taken = False, calibration = None):
    """`draft_tree` over edges `sum_r pred[parent][r] * projected[position][r] * succ[token][r]`, tables indexed by `candidates`' ids."""
    if taken and rows > _TAKEN_TREE_ROWS:
        raise RuntimeError(f"a draft tree in taking order holds at most {_TAKEN_TREE_ROWS} rows")
    top = candidates.shape[-1]
    length, depth = projected.shape[1], min(rows - 1, candidates.shape[1])
    if calibration is None:
        calibration = mx.array([[0.0], [1.0]])
    outputs = _draft_tree_kernels()[0](
        inputs = [pred, projected, succ, unary, candidates, anchor, calibration],
        template = [("TOP", top), ("LENGTH", length), ("RANK", projected.shape[-1]), ("FRONTIER", rows), ("A", depth + 1),
                    ("TAKEN", taken), ("DEPTHS", calibration.shape[1])],
        grid = (32 * top, 1, 1), threadgroup = (32 * top, 1, 1),
        output_shapes = [(rows,), (rows,), (rows,), (rows, depth + 1), (rows,), (rows,), (rows,), (rows,), (rows,)],
        output_dtypes = [mx.int32] * 7 + [mx.float32] * 2)
    tokens, depths, parents, path, fork, back, rank, score, logq = outputs
    return DraftTree(tokens, parents, TreeBlock(depths, path, fork, back), rank, score, logq)


def draft_tree_accept(tree, target):
    """(path, accepted): the rows the target's own tokens walk from the anchor, zero padded, and [count, last row]."""
    return tuple(_draft_tree_kernels()[1](
        inputs = [tree.tokens, tree.parent, target.astype(mx.int32), tree.tokens.size], grid = (1, 1, 1), threadgroup = (1, 1, 1),
        output_shapes = [tree.tokens.shape, (2,)], output_dtypes = [mx.int32, mx.int32]))


@functools.cache
def _draft_chain_accept_kernel():
    return mx.fast.metal_kernel(
        name = "unsloth_draft_chain_accept",
        input_names = ["drafts", "target", "length", "nonce"],
        output_names = ["retained", "anchor", "echo"],
        source = """
            uint n = 0;
            while (n < length && uint(drafts[n]) == target[n]) ++n;
            retained[0] = n + 1;
            anchor[0] = target[n];
            threadgroup_barrier(mem_flags::mem_device);
            echo[0] = nonce;
        """)


def _draft_chain_accept(drafts, target, length, nonce = 0):
    return _draft_chain_accept_kernel()(
        inputs = [drafts, target, length, mx.array(nonce, mx.uint32)], grid = (1, 1, 1), threadgroup = (1, 1, 1),
        output_shapes = [(1,), (1,), (1,)], output_dtypes = [mx.uint32, target.dtype, mx.uint32])


_DRAFT_CHAIN_VERDICTS = {}
_DRAFT_CHAIN_OFF = False


def _checked_draft_chain_accept(drafts, target, length, score = None, predraft = None):
    global _DRAFT_CHAIN_OFF
    if _DRAFT_CHAIN_OFF or mx.default_device() != mx.gpu:
        return None
    # MLX binds kernel inputs under eight elements as `constant`, which compiles a separate kernel
    key = drafts.dtype, target.dtype, drafts.size < 8, target.size < 8
    first = key not in _DRAFT_CHAIN_VERDICTS
    if first:
        mx.eval(drafts, target, *([] if score is None else [score]))
        chosen = target.tolist()
        count = next((i for i, (a, b) in enumerate(zip(drafts.tolist()[0][:length], chosen)) if a != b), length)
    else:
        mx.async_eval(target, *([] if score is None else [score]))
    try:
        nonce = int.from_bytes(os.urandom(4), "little")
        retained, anchor, echo = _draft_chain_accept(drafts, target, length, nonce)
        if first:
            mx.eval(retained, anchor, echo)
            if not _settled((retained.item(), anchor.item()) == (count + 1, chosen[count])):
                raise ValueError("accepted prefix or anchor differs from the host result")
        if predraft is not None:
            mx.async_eval(retained, anchor)
            predraft(retained, anchor)
        if not first:
            mx.eval(retained, anchor, echo)
        # MLX can report a failed buffer's outputs as available; a stale echo exposes it and synchronize raises its error
        if echo.item() != nonce:
            mx.synchronize()
            raise ValueError("the acceptance kernel did not complete")
    except (RuntimeError, ValueError) as error:
        _unless_failed_buffer(error)
        _DRAFT_CHAIN_OFF = True
        logger.warning("the device draft-chain acceptance failed (%s); using host acceptance", error)
        return None
    if first:
        _DRAFT_CHAIN_VERDICTS[key] = True
    return retained, anchor


# mlx-vlm 0.8.0 moved the layer body into `_forward` and skips rotary on `no_rope_layers`.
_DRAFT_LAYER_CONTRACTS = (
    {_DFLASH2: {"DFlash2DecoderLayer.__call__": "c1adba4d305aaa16"}},
    {_DFLASH2: {"DFlash2DecoderLayer.__call__": "a4bee3318356a55e", "DFlash2DecoderLayer._forward": "8f2e068c3f777518",
                "_no_rope": "54053377ce5c2a92"}},
)


@functools.cache
def _draft_layer_class(base):
    def call(self, x, x_ctx, rope, cache, projected_context = None):
        if self.training or not _verify_bindings_intact(self._unsloth_draft_layer_bindings):
            return base.__call__(self, x, x_ctx, rope, cache, projected_context)
        if not getattr(self, "use_rope", True):
            rope = sys.modules[_DFLASH2]._no_rope
        def finish(conv, hidden, dynamic, residual):
            if (not conv.training and type(conv) is _fused_dflash2_class(sys.modules[_DFLASH2].GroupedDynamicCausalConv)
                    and _fused_dflash2_serves(conv)):
                out = _draft_convolution(hidden, dynamic, conv.base_kernel[1], conv.group_size, residual)
                if out is not None:
                    return out
            return residual + conv.finish(hidden, dynamic)
        residual = x
        x, dynamic = self.attention_conv.prepare(self.input_layernorm(x))
        x = finish(self.attention_conv, self.self_attn(x, x_ctx, rope, cache, projected_context), dynamic, residual)
        residual = x
        x, dynamic = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        return finish(self.mlp_conv, self.mlp(x), dynamic, residual)
    return type(f"_FusedDraft{base.__name__}", (base,), {"__call__": call})


def fused_drafter_layers(model) -> int:
    """Fold covered DFlash2 convolution residuals into their layer's kernels; returns covered layers."""
    module = sys.modules.get(_DFLASH2)
    bindings = _first_resolved(_DRAFT_LAYER_CONTRACTS) if module else None
    if bindings is None:
        return 0
    layers = [layer for layer in model.get("layers", []) if type(layer) is module.DFlash2DecoderLayer]
    for layer in layers:
        layer.__dict__["_unsloth_draft_layer_bindings"] = bindings
        layer.__class__ = _draft_layer_class(type(layer))
    return len(layers)


@functools.cache
def _submitted_drafter_layer_class(base):
    def call(self, *args, **kwargs):
        hidden = base.__call__(self, *args, **kwargs)
        if not self.training and not getattr(_LANE_STATE, "native", False):
            try:
                mx.async_eval(hidden)
            except ValueError:  # not allowed inside a function transformation
                pass
        return hidden

    return type(f"_SubmittedDraft{base.__name__}", (base,), {"__call__": call})


def submitted_drafter_layers(model) -> int:
    """Have each of `model.layers` with attention and an MLP submit its output when built in eval mode, so the GPU
    starts on a draft while the host still builds its later layers; returns how many layers do."""
    layers = [layer for layer in model.get("layers", []) if hasattr(layer, "self_attn") and hasattr(layer, "mlp")]
    for layer in layers:
        layer.__class__ = _submitted_drafter_layer_class(type(layer))
    return len(layers)


_LANE_STATE = local()


@contextmanager
def native_lane_projections():
    """Keep lane-held projections native for a forward that must evaluate nothing, since the kernel's first call of a
    shape evaluates it to check it against stock."""
    outer = getattr(_LANE_STATE, "native", False)
    _LANE_STATE.native = True
    try:
        yield
    finally:
        _LANE_STATE.native = outer


# Fast Verify leaves small affine projections on the exact routes; its fused family kernels have their own bounds.
_LANE_LOW_ROWS = int(os.environ.get("UNSLOTH_MLX_FAST_VERIFY_LOW_ROWS", "4"))


def _lane_exact_width(rows):
    low = getattr(_LANE_STATE, "low_rows", None)
    return rows <= (_LANE_LOW_ROWS if low is None else low)


def _lane_low(module, rows):
    return _lane_exact_width(rows) and bool(module.__dict__.get("_unsloth_lane_verify_scopes"))


def _lanes_project(modules, rows):
    return any(module.__dict__.get("_unsloth_lane_qmm") and not _lane_low(module, rows) for module in modules)


def _lane_chunked(x):
    return (isinstance(x, mx.array) and x.ndim > 2 and x.shape[-1]
            and x.size // x.shape[-1] > matmul.LANE_QMM_MAX_ROWS >= x.shape[-2])


def _stock_call(p, rows):
    """`type(p).__call__`, or the stock call Fast Verify's lane wrapper keeps for calls of `rows` rows."""
    native = vars(type(p)).get("_unsloth_lane_native")
    if repack._live and type(p) is repack.RepackedLinear and (not vars(p).get("_unsloth_lane_qmm") or _lane_low(p, rows)):
        return nn.QuantizedLinear.__call__
    return native.__call__ if native is not None and _lane_low(p, rows) else type(p).__call__


def _lane_rows(module, x, bindings, *, packed = False, prepared = None, draft_head = False):
    """`module`'s projection of x on the lane kernel where `row_invariant_lane_projections` covers it, or None."""
    if (packed and module.__dict__.get("_repack_small_rows") and isinstance(x, mx.array)
            and x.ndim > 1 and x.shape[-1] and x.shape[-2] <= 8
            and module._uses_small_rows(rows := x.size // x.shape[-1])
            # Small-row readers match one-row calls only within tolerance: not under native or singleton scopes.
            and not getattr(_LANE_STATE, "native", False)
            and (rows == 1 or not module.__dict__.get("_unsloth_singleton_scopes"))):
        return module._small_row_forward(x, rows)
    if (getattr(_LANE_STATE, "native", False) or not draft_head and (
            not module.__dict__.get("_unsloth_lane_qmm") or
            isinstance(x, mx.array) and x.ndim and x.shape[-1] and _lane_low(module, x.size // x.shape[-1]))):
        return None
    most = matmul.LANE_QMM_MAX_ROWS
    tile = module.repacked.reshape(module.repacked.shape[0], -1) if packed else None

    def product(v, prepared = None):
        v = mx.stop_gradient(v) if packed else v
        if prepared is None:
            return _nax_small_m_qmm(module, v, bindings, _LANE_QMM_ROUTE, (1, most), tile)
        return _nax_small_m_qmm(module, v, bindings, _LANE_QMM_ROUTE, (1, most), tile, prepared = prepared)

    def with_bias(y):
        return y + module["bias"] if "bias" in module else y

    if _lane_chunked(x):
        # Every block is gated and launched, so each still gets verified when an earlier one falls back.
        flat = x.reshape(-1, x.shape[-1])
        parts = [product(block) if not getattr(_LANE_STATE, "native", False)
                 and (draft_head or module.__dict__.get("_unsloth_lane_qmm") and not _lane_low(module, block.shape[0])) else None
                 for block in (flat[start:start + most] for start in range(0, flat.shape[0], most))]
        if any(part is None for part in parts):
            return None
        if packed:
            parts = repack.repacked_input_derivative(module.group_size, split = True, bits = module.bits)(x, tuple(parts), tile)
        return mx.concatenate([with_bias(y) for y in parts]).reshape(*x.shape[:-1], -1)
    y = product(x, prepared)
    if y is None:
        return None
    if packed:
        y = repack.repacked_input_derivative(module.group_size, bits = module.bits)(x, y, tile)
    return with_bias(y)


def _lane_linear(module, x, bindings, native, *, packed = False):
    y = _lane_rows(module, x, bindings, packed = packed)
    return native(module, x) if y is None else y


def _verify_lane(p, x, bindings):
    if getattr(_VERIFY_STATE, "lane", False) and x.ndim == 3:
        has_repacked = bool(repack._live)
        if not has_repacked and x.shape[-1] and _lane_low(p, x.size // x.shape[-1]):
            return None
        if has_repacked and (record := repack.read_record(p)) is not None:
            prepared = _lane_norm_operands(x, 64) if record.group_size == 64 else None
            return record.project(x, verify = not getattr(_LANE_STATE, "native", False),
                                  prepared = None if prepared is None else prepared[0])
        dense = getattr(_VERIFY_STATE, "dense_simd_norm", None)
        if (dense is not None and x.shape[0] == 1
                and x.dtype == mx.bfloat16 and 5 <= x.shape[1] <= 8
                and not getattr(_LANE_STATE, "native", False) and _bindings_intact(bindings)):
            gs, bits = getattr(p, "group_size", None), getattr(p, "bits", None)
            table = (dense[0] is x and gs == dense[2][0] and bits in _DENSE_SIMD_BITS
                     and _dense_simd_half(gs, bits) == dense[2][1])
            # Without a table, only 4-bit codes read faster here.
            weights = _dense_simd_weights(p, x.shape, x.dtype, bits = _DENSE_SIMD_BITS) if table or bits == 4 else None
            if weights is not None:
                ys = matmul._lane_simd_dense(x.reshape(x.shape[1:]), [weights], bits = bits,
                                             operands = dense[1] if table else None)
                if ys is not None:
                    return ys[0].reshape(1, x.shape[1], -1)
        prepared = _lane_norm_operands(x, getattr(p, "group_size", None))
        if has_repacked and isinstance(p, repack.RepackedLinear):
            with repack.read_repacked(p) as owner:
                return _lane_rows(p, x, bindings, packed = owner is not None and owner._lane_direct(x),
                                  prepared = prepared)
        return _lane_rows(p, x, bindings, packed = False, prepared = prepared)
    return None


def _verify_lanes(ps, x, bindings):
    if (not getattr(_VERIFY_STATE, "lane", False) or (not repack._live and type(x) is mx.array and x.ndim == 3 and x.shape[-1]
            and _lane_exact_width(x.size // x.shape[-1]) and all(p.__dict__.get("_unsloth_lane_verify_scopes") for p in ps))):
        return {}
    return _lane_projections(ps, x, bindings)


@functools.cache
def _lane_group_fields(verifier):
    groups = set()
    for name in _VERIFY_METHODS:
        method = getattr(verifier, name, None)
        if not isinstance(method, FunctionType):
            continue
        try:
            tree = _function_ast(method)
        except (OSError, TypeError, SyntaxError):
            continue
        args = [arg.arg for arg in tree.args.args]
        for call in ast.walk(tree):
            if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute)
                    or call.func.attr != "_linears" or not isinstance(call.func.value, ast.Name)
                    or not args or call.func.value.id != args[0] or not call.args
                    or not isinstance(call.args[0], ast.Tuple)):
                continue
            fields = call.args[0].elts
            if len(fields) > 1 and all(isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name)
                                       and v.value.id == fields[0].value.id and v.value.id in args[1:]
                                       for v in fields):
                groups.add(tuple(v.attr for v in fields))
    return tuple(sorted(groups))


def _lane_projections(ps, x, bindings):
    """By index, the projections of `ps` that `matmul.lane_qmms` launches serve, one per reader two or more of them take:
    covered weights whose calls of x's shape are verified; each output's bits are its own call's."""
    if (type(x) is not mx.array or x.ndim != 3 or not x.shape[-1] or getattr(_LANE_STATE, "native", False)
            or not _verify_bindings_intact(bindings) or x.size // x.shape[-1] > matmul.LANE_QMM_MAX_ROWS):
        return {}
    K = x.shape[-1]
    M = x.size // K
    groups, compact = {}, {}
    verdicts = _packing_cache(_NAX_QMM_VERIFIED)
    has_repacked = bool(repack._live)
    if not has_repacked and _lane_exact_width(M) and all(p.__dict__.get("_unsloth_lane_verify_scopes") for p in ps):
        return {}
    checks = getattr(_VERIFY_STATE, "verify_checks", None)
    nax_on = _verify_nax_available()
    x_shape, x_dtype = x.shape, x.dtype
    dense = getattr(_VERIFY_STATE, "dense_simd_norm", None)
    table = dense[2] if dense is not None and dense[0] is x else None
    for i, p in enumerate(ps):
        if has_repacked and (record := repack.read_record(p)) is not None:
            if 2 <= M <= 16 and record.bias is None and record.accepts(K, x_dtype):
                route = record.profile.route(M)
                if len(route) >= 4 or repack.record_exact_rows_route(record.shape[0], K, record.bits, route, M, record.group_size):
                    launch = route
                    if route[2:3] == ("half",):
                        launch = (*route[:2], "spread", *route[3:])
                    compact.setdefault((record.group_size, record.bits, launch), []).append(
                        (i, record.weight, record.shape[0], route))
            continue
        md = p.__dict__
        if not md.get("_unsloth_lane_qmm") or p.training or "bias" in p:
            continue
        if has_repacked and isinstance(p, repack.RepackedLinear):
            with repack.read_repacked(p) as owner:
                if owner is not None and owner._lane_direct(x):
                    if owner._uses_small_rows(M) or vars(owner).get("_unsloth_repacked_target") and _lane_low(owner, M):
                        continue
                    if repack.lane_repacked_ready(p, x, owner, verdicts):
                        groups.setdefault((owner.group_size, owner.bits, "packed"), []).append((i, owner.repacked))
                    continue
        weights = _lane_plain_ready(p, x_shape, M, K, x_dtype, verdicts)
        if weights is None:
            continue
        gs, bits = md.get("group_size"), md.get("bits")
        if gs is None or bits is None:
            gs, bits = p.group_size, p.bits
        n_out = weights[0].shape[0]
        if checks is not None:
            rkey = ("lane_reader", M, n_out, K, gs, bits, x_dtype)
            reader = checks.get(rkey, _MISSING)
            if reader is _MISSING:
                reader = checks[rkey] = matmul.lane_qmms_reader(n_out, K, gs, bits, x_dtype, rows = M, nax_on = nax_on)
        else:
            reader = matmul.lane_qmms_reader(n_out, K, gs, bits, x_dtype, rows = M, nax_on = nax_on)
        if reader is not None:
            if (table == (gs, _dense_simd_half(gs, bits)) and isinstance(reader, tuple)
                    and matmul._dense_simd_reader(weights[0].shape[0], K, x_dtype, bits)):
                reader = ("simd_table", reader.simdgroups)
            groups.setdefault((gs, bits, reader), []).append((i, weights))
    if not groups and not compact:
        return {}

    def admission(indices):
        if matmul.packed_launches.get() is not None:
            return None
        required = [vars(ps[i]).get("_unsloth_lane_groups", ()) for i in indices
                    if vars(ps[i]).get("_unsloth_repacked_prefill_covered")]
        return (lambda key: all(key in keys for keys in required)) if required else None

    served = {}
    prepared = _lane_norm_operands(x)
    options = {} if prepared is None else {"prepared": prepared}
    prepared64 = _lane_norm_operands(x, 64)
    for (group_size, bits, route), entries in compact.items():
        if len(entries) >= 2:
            indices, weights, widths, routes = zip(*entries)
            if all(member == routes[0] for member in routes):
                route = routes[0]
            flat = mx.stop_gradient(x).reshape(M, K)
            if len(route) < 4:
                out = repack.record_exact_rows(flat, weights, bits, route, group_size=group_size)
            else:
                out = repack.record_lane_many(
                    flat, weights, widths, bits, *route, group_size=group_size,
                    prepared = None if prepared64 is None or group_size != 64 else mx.stop_gradient(prepared64[0]),
                )
            attach = repack.repacked_input_derivative(group_size, bits=bits)
            served.update({i: attach(x, y.reshape(*x.shape[:-1], -1), weight)
                           for i, y, weight in zip(indices, out, weights)})
    # The mixed launch was faster for a full tensor tile; short tiles keep the separate readers.
    if has_repacked and M == matmul._LANE_TENSOR_ROWS and len(ps) == 4 and len(groups) == 2 and x.dtype == mx.bfloat16:
        members = {i: a for key, group in groups.items() if key[:2] == (64, 4) for i, a in group}
        if len(members) == 4:
            qkv, z, b, a = (members[i] for i in range(4))
            if isinstance(qkv, mx.array) and isinstance(z, mx.array) and isinstance(b, tuple) and isinstance(a, tuple):
                admit = admission((0, 1))
                out = matmul.joint_gdn_inputs(x.reshape(M, K), (qkv, z), (b, a), prepared,
                                              **({} if admit is None else {"admit": admit}))
                if out is not None:
                    return {i: y.reshape(*x.shape[:-1], -1) for i, y in enumerate(out)}
    for (group_size, bits, reader), group in groups.items():
        if len(group) < 2:
            if not has_repacked:
                continue
            tiled = reader == "packed"
            if not any(g == group_size and b == bits and (r == "packed") != tiled for g, b, r in groups):
                continue
        indices, weights = zip(*group)
        flat = x.reshape(M, K)
        if isinstance(reader, tuple) and reader[0] == "simd_table":
            ys = matmul._lane_simd_dense(flat, weights, bits = bits, operands = dense[1])
        elif reader == "packed":
            admit = admission(indices)
            ys = matmul.lane_packed_qmms(flat, weights, group_size, bits = bits, **options,
                                         **({} if admit is None else {"admit": admit}))
        else:
            ys = matmul.lane_qmms(flat, list(weights), group_size, bits, **options)
        if ys is not None:
            served.update({i: y.reshape(*x.shape[:-1], -1) for i, y in zip(indices, ys)})
    return served


@functools.cache
def _lane_module_class(base):
    """`base` with its covered calls of 1 to `LANE_QMM_MAX_ROWS` rows on the lane kernel, or None."""
    bindings = _resolved_bindings(_NAX_QMM_CONTRACT)
    if bindings is None:
        return None
    if issubclass(base, nn.QuantizedEmbedding):
        def as_linear(self, x):
            y = _lane_rows(self, x, bindings)
            return base.as_linear(self, x) if y is None else y
        methods = {"as_linear": as_linear}
    else:
        def call(self, x):
            return _lane_linear(self, x, bindings, base.__call__)
        methods = {"__call__": call}
    return type(f"_Lane{base.__name__}", (base,), {**methods, "_unsloth_lane_native": base})


@functools.cache
def _lane_verify_class(base):
    native = _verifier_native(base)
    qwen4 = native.__module__ == "mlx_vlm.models.qwen4_exp.language"
    entry = next(family.entry for family in SPECULATIVE_FAMILIES.values()
                 if getattr(sys.modules.get(family.module), family.forward, None) is native)

    def verify(self, language_model, *args, **kwargs):
        outer = getattr(_VERIFY_STATE, "lane", False)
        inputs, outer_low = args[0] if args else kwargs.get("inputs"), getattr(_VERIFY_STATE, "lane_low", False)
        _VERIFY_STATE.lane = bool(getattr(language_model, "_unsloth_lane_verify_scopes", 0)) and not language_model.training
        _VERIFY_STATE.lane_low = (_VERIFY_STATE.lane and isinstance(inputs, mx.array) and inputs.ndim == 2
                                  and _lane_low(language_model, inputs.size))
        operands = matmul.qwen4_verify_operands.set(
            qwen4 and _VERIFY_STATE.lane and isinstance(inputs, mx.array) and inputs.ndim == 2
            and inputs.shape[0] == 1 and 5 <= inputs.shape[1] <= 8)
        try:
            return getattr(base, entry)(self, language_model, *args, **kwargs)
        finally:
            matmul.qwen4_verify_operands.reset(operands)
            _VERIFY_STATE.lane, _VERIFY_STATE.lane_low = outer, outer_low

    def linear(self, p, x):
        if isinstance(p, _TargetHeadFP32) and (y := p.verify_rows(x)) is not None:
            return y
        y = _verify_lane(p, x, self._unsloth_lane_bindings)
        if y is None and isinstance(p, _TargetHeadFP32) and _lane_low(p.base_head, x.size // x.shape[-1]):
            p = p.base_head
        return base._linear(self, p, x) if y is None else y

    def linears(self, ps, x):
        shared = _verify_lanes(ps, x, self._unsloth_lane_bindings)
        if len(shared) == len(ps):
            return tuple(shared[i] for i in range(len(ps)))
        ys = [shared[i] if i in shared else _verify_lane(p, x, self._unsloth_lane_bindings) for i, p in enumerate(ps)]
        if all(y is None for y in ys):
            return base._linears(self, ps, x)
        rest = [i for i, y in enumerate(ys) if y is None]
        # At exact widths each stock row is its one-row call however grouped, so the rest still share launches.
        if len(rest) > 1 and x.ndim == 3 and _lane_exact_width(x.size // x.shape[-1]):
            ys = dict(enumerate(ys))
            ys.update(zip(rest, base._linears(self, tuple(ps[i] for i in rest), x)))
            return tuple(ys[i] for i in range(len(ps)))
        return tuple(base._linear(self, p, x) if y is None else y for p, y in zip(ps, ys))

    def embedding_as_linear(self, embedding, x):
        y = _verify_lane(embedding, x, self._unsloth_lane_bindings)
        return base._embedding_as_linear(self, embedding, x) if y is None else y

    # mlx-vlm's fused heads read a covered head's codes themselves; declining them leaves its call to the module.
    def lane_head(linear):
        return (repack._live and isinstance(linear, repack.RepackedRecordLinear)) or (
            linear.__dict__.get("_unsloth_lane_qmm") and not getattr(_VERIFY_STATE, "lane_low", False))

    def quantized_linear(self, linear, x):
        return None if lane_head(linear) else base.quantized_linear(self, linear, x)

    def quantized_argmax(self, linear, x, token_mask = None):
        if lane_head(linear):
            return None
        return base.quantized_argmax(self, linear, x, token_mask = token_mask)

    def can_quantized_head(self, linear):
        return not lane_head(linear) and base.can_quantized_head(self, linear)

    return _moe_verifier_class(type(f"_LaneVerify{base.__name__}", (base,), {
        entry: verify, "_linear": linear, "_linears": linears, "_embedding_as_linear": embedding_as_linear,
        "quantized_linear": quantized_linear, "quantized_argmax": quantized_argmax,
        "can_quantized_head": can_quantized_head, "_unsloth_lane_verify_native": base}))


_FAST_VERIFY_ENV = "UNSLOTH_MLX_FAST_VERIFY"
_FAST_VERIFY_PIN = "_unsloth_fast_verify_pin"       # what the model's drafter was built for
_FAST_VERIFY_SCOPE = "_unsloth_fast_verify_scope"   # (depth, the outermost scope's decision)
_FAST_VERIFY_RETIRED = "_unsloth_fast_verify_retired"
_FAST_VERIFY_CALLER = "_unsloth_fast_verify_caller_pin"  # a direct call's pin lasts until reload, past any drafter
_DRAFTER_PINNING = ContextVar("drafter_pinning", default = False)


def _lane_kernel_on():
    return matmul.lane_qmm_available() and os.environ.get(_LANE_QMM_ROUTE.switch, "1") != "0"


def _fast_verify_state(model):
    return getattr(getattr(model, "language_model", model), "__dict__", {})


def pin_fast_verify(model, fast_verify = None) -> bool:
    """Pin the target's existing drafter or scope decision, else `fast_verify` or `UNSLOTH_MLX_FAST_VERIFY`.
    All live drafters for the target share the decision used to build their selector and verify costs."""
    with repack.conversion_lock:
        pinned = _fast_verify_decision(model, fast_verify)
        if fast_verify is not None and bool(fast_verify) != pinned:
            raise ValueError(f"an open scope decided fast_verify = {pinned}; build the drafter outside it")
        invalidate_inference_scopes(model)
        if pinned:
            _hold_fast_verify(model, True)
            try:
                repack.repack_target(model)
            finally:
                _release_fast_verify(model)
        else:
            repack.restore_model(model)
        with repack.publication_lock:
            state = _fast_verify_state(model)
            state[_FAST_VERIFY_PIN] = pinned
            if not pinned and fast_verify is not None:
                state[_FAST_VERIFY_RETIRED] = True
            if not _DRAFTER_PINNING.get():
                state[_FAST_VERIFY_CALLER] = True
        return pinned


def _fast_verify_decision(model, fast_verify = None) -> bool:
    state = _fast_verify_state(model)
    pinned = state.get(_FAST_VERIFY_PIN)
    if pinned is not None:
        if fast_verify is not None and bool(fast_verify) != pinned:
            raise ValueError(f"this model's drafter was built with fast_verify = {pinned}. Release it or reload the model to change that")
        return pinned
    outer = state.get(_FAST_VERIFY_SCOPE, (0, None))[1]
    if outer is not None:
        return outer
    if fast_verify is not None:
        return bool(fast_verify)
    # Packed layouts may screen multi-row calls, so a model holding one keeps Fast Verify whichever path packed it.
    return repack.holds_repacked(model) or (not state.get(_FAST_VERIFY_RETIRED) and os.environ.get(_FAST_VERIFY_ENV) == "1")


def _hold_fast_verify(model, decided):
    state = _fast_verify_state(model)
    with _VERIFY_LOCK:
        state[_FAST_VERIFY_SCOPE] = (state.get(_FAST_VERIFY_SCOPE, (0, None))[0] + 1, decided)


def _release_fast_verify(model):
    state = _fast_verify_state(model)
    with _VERIFY_LOCK:
        depth, decided = state.pop(_FAST_VERIFY_SCOPE, (1, None))
        if depth > 1:
            state[_FAST_VERIFY_SCOPE] = (depth - 1, decided)


def _fast_verify_held(model):
    return _fast_verify_state(model).get(_FAST_VERIFY_SCOPE, (0, False))[1]


def fast_verify_requested(model) -> bool:
    """Whether `model`'s speculative generations decode under Fast Verify where it covers it and the GPU has its kernel,
    readable before any generation. A failed kernel probe still keeps the default path."""
    return _fast_verify_decision(model) and _lane_kernel_on()


def fast_verify_enabled(model) -> bool:
    """`fast_verify_requested`, and Fast Verify covers `model`."""
    return fast_verify_requested(model) and fast_verify_covers(model)


def fast_verify_covers(model) -> bool:
    """Whether Fast Verify covers `model`, whether or not it is asked for."""
    return bool(_lane_coverage(model, None)[3])


class FastVerifyStatus(NamedTuple):
    available: bool
    # "", no_lane_kernel, distributed, not_downloaded, no_eligible_projections or probe_failed
    reason: str
    projections: int   # quantized projections the lane kernel takes; approximate before load

    def __bool__(self):
        return self.available


def _fast_verify_status(projections):
    if not projections:
        return FastVerifyStatus(False, "no_eligible_projections", 0)
    if _resolved_bindings(_NAX_QMM_CONTRACT) is None or not nax.kernel_probe_passed(
            matmul.LANE_QMM_PROBE_KEY, matmul.__name__, "probe_lane_qmm", matmul.lane_qmm_available):
        return FastVerifyStatus(False, "probe_failed", projections)
    return FastVerifyStatus(True, "", projections)


def fast_verify_available(model):
    """Whether `fast_verify=True` moves any of `model`'s projections to the lane kernel in a speculative generation here. It ignores the decision and
    `UNSLOTH_MLX_FAST_VERIFY`, and leaves the model unchanged."""
    if not _lane_kernel_on():
        return FastVerifyStatus(False, "no_lane_kernel", 0)
    if getattr(model, "_unsloth_mlx_distributed_parallel_mode", None):
        return FastVerifyStatus(False, "distributed", 0)
    return _fast_verify_status(len(_lane_coverage(model, None)[3]))


# Found on disk: importing mlx_vlm has side effects.
_QWEN4_EXP_LANGUAGE_TYPES = ("qwen4", "qwen4_text", "qwen4_moe_text")


def _mlx_vlm_ships(model_type) -> bool:
    spec = importlib.util.find_spec("mlx_vlm")
    roots = (spec.submodule_search_locations or ()) if spec is not None else ()
    return any(Path(root, "models", model_type, "__init__.py").is_file() for root in roots)


def fast_verify_checkpoint_available(model_dir):
    """`fast_verify_available` for the directory of a downloaded MLX checkpoint, judged from its config.json and
    safetensors headers without loading it: reason "not_downloaded" when either is missing."""
    if not _lane_kernel_on():
        return FastVerifyStatus(False, "no_lane_kernel", 0)
    model_dir = Path(model_dir)
    shards = list(model_dir.glob("*.safetensors"))
    if not (model_dir / "config.json").is_file() or not shards:
        return FastVerifyStatus(False, "not_downloaded", 0)
    config = json.loads((model_dir / "config.json").read_text())
    from .utils import MLX_VLM_FAMILY_ALIASES

    model_type = str(config.get("model_type")).lower()
    family = SPECULATIVE_FAMILIES.get(MLX_VLM_FAMILY_ALIASES.get(model_type, model_type).removesuffix("_moe"))
    if model_type in _QWEN4_EXP_LANGUAGE_TYPES and _mlx_vlm_ships(model_type):
        family = SPECULATIVE_FAMILIES.get("qwen4_exp")
    if (family is None or "lanes" not in family.capabilities) and model_type not in LANE_FAMILIES:
        return FastVerifyStatus(False, "no_eligible_projections", 0)
    quantization = config.get("quantization") or {}
    layer_quantization = _layer_quantization(quantization)
    tensors = {}
    for shard in shards:
        with open(shard, "rb") as file:
            tensors.update(json.loads(file.read(struct.unpack("<Q", file.read(8))[0])))
    projections = 0
    for name in tensors:
        prefix = name.removesuffix(".scales")
        weight = tensors.get(f"{prefix}.weight")
        if prefix == name or weight is None or f"{prefix}.biases" not in tensors or len(weight["shape"]) != 2:
            continue
        layer = layer_quantization(prefix)
        if isinstance(layer, dict):
            bits = layer.get("bits", 4)
            projections += matmul.lane_qmm_supported(weight["shape"][0], weight["shape"][1] * 32 // bits,
                                                     layer.get("group_size", 64), bits, layer.get("mode", "affine"))
    return _fast_verify_status(projections)


def lane_tile_rows(model) -> int:
    """The row tile (8 or 16) of the covered quantized weights that hold most of the weight bits; 0 if none."""
    weight_bits = {8: 0, 16: 0}
    fast = _fast_verify_decision(model) and _LANE_LOW_ROWS < matmul._LANE_TENSOR_ROWS
    wide_records = fast and nax.nax_available()
    scope = matmul.fast_lane_verify.set(fast)
    try:
        _, native, languages, covered = _lane_coverage(model, None)
        inputs = {}
        if wide_records and native is not None and any(isinstance(module, repack.RepackedRecordLinear) for module in covered):
            inputs = repack.record_input_signatures(native, languages)
        for module in covered:
            if isinstance(module, nn.QuantizedEmbedding):
                continue
            if (record := repack.read_record(module)) is not None:
                N, K, _ = record.shape
                bits = record.bits
                signatures = inputs.get(id(module), ())
                wide = bool(signatures) and all(record.accepts(*signature) for signature in signatures)
            else:
                N, K = _nax_qmm_shape(module, _LANE_QMM_ROUTE)
                bits, group_size = module.bits, module.group_size
                wide = matmul._lane_tensor_units(N, bits) or (
                    fast and matmul._lane_code_reader(16, N, K, group_size, bits, module.scales.dtype) is not None
                )
            weight_bits[16 if wide else 8] += N * K * bits
    finally:
        matmul.fast_lane_verify.reset(scope)
    return 0 if not any(weight_bits.values()) else 16 if weight_bits[16] > weight_bits[8] else 8


def _lane_coverage(model, modules):
    if not _lane_kernel_on() or getattr(model, "_unsloth_mlx_distributed_parallel_mode", None):
        return None, None, [], []
    modules = {id(module): module for _, module in _fusion_modules(model, modules)}
    calls = []
    for family in SPECULATIVE_FAMILIES.values():
        language = sys.modules.get(family.language)
        native = getattr(sys.modules.get(family.module), family.forward, None)
        call = getattr(getattr(language, "LanguageModel", None), "__call__", None)
        target = getattr(language, family.target, None)
        if "lanes" in family.capabilities and call is not None and native is not None and _verifier_native(type(target)) is native:
            calls.append((target, native, call))
    calls += [(None, None, getattr(getattr(sys.modules.get(name), "LanguageModel", None), "__call__", None))
              for name in LANE_FAMILIES.values()]
    for target, native, call in calls:
        found = [module for module in modules.values() if call is not None and getattr(type(module), "__call__", None) is call]
        if found:
            covered = [module for module in modules.values() if isinstance(module, repack.RepackedRecordLinear)
                       or isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding)) and _nax_qmm_shape(module, _LANE_QMM_ROUTE)]
            return target, native, found, covered
    return None, None, [], []


@contextmanager
def row_invariant_lane_projections(model, *, _modules = None):
    """Fast Verify, in speculative calls: every affine 2- to 8-bit projection called with more than `_LANE_LOW_ROWS`
    and up to 32 rows runs on `matmul.lane_qmm`; larger verify blocks may pick another reader. Each shape is checked against stock on first use and a subprocess probe
    gates the kernel; `UNSLOTH_MLX_LANE_QMM=0` turns the mode off with it, `UNSLOTH_MLX_FAST_VERIFY_LOW_ROWS=0` puts
    every row count on the kernel, and other, training and distributed models keep their methods.
    """
    owners, verifier = [], None
    try:
        with _VERIFY_LOCK, repack.publication_lock:
            target, native, found, covered = _lane_coverage(model, _modules)
            if covered:
                bindings = _resolved_bindings(_NAX_QMM_CONTRACT)
                if bindings is not None and nax.kernel_probe_passed(
                        matmul.LANE_QMM_PROBE_KEY, matmul.__name__, "probe_lane_qmm", matmul.lane_qmm_available):
                    verifiers = [] if target is None else [target]
                    for owner in verifiers:
                        owner.__dict__.setdefault("_unsloth_lane_bindings", bindings)
                    for owner in [*verifiers, *found, *covered]:
                        owner._unsloth_lane_verify_scopes = getattr(owner, "_unsloth_lane_verify_scopes", 0) + 1
                        owners.append(owner)
                    for owner in verifiers:
                        _layer_verifier(owner, native)
                        verifier = owner
                    for module in covered:
                        module._unsloth_lane_qmm = True
                        if isinstance(module, (repack.RepackedLinear, repack.RepackedRecordLinear)):
                            continue
                        swapped = _lane_module_class(type(module))
                        if "_unsloth_lane_native" not in vars(type(module)) and swapped is not None:
                            module.__class__ = swapped
        yield model
    finally:
        with _VERIFY_LOCK, repack.publication_lock:
            for owner in owners:
                owner._unsloth_lane_verify_scopes -= 1
                if not owner._unsloth_lane_verify_scopes:
                    for name in ("_unsloth_lane_verify_scopes", "_unsloth_lane_qmm", "_unsloth_lane_qmm_ready",
                                 "_unsloth_lane_bindings"):
                        owner.__dict__.pop(name, None)
                    if "_unsloth_lane_native" in vars(type(owner)):
                        owner.__class__ = type(owner)._unsloth_lane_native
                    if owner is verifier:
                        _layer_verifier(verifier, _verifier_native(type(verifier)))


# The one-token decode body whose attention `row_invariant_attention` reroutes (verify blocks reach it through the
# family's "attention" capability), and the batch cache whose rows it attends as the row-wise forward extracts them.
_INVARIANT_ATTENTION_CONTRACT = {
    "mlx_vlm.models.qwen3_5.language": {"Qwen3_5Attention.__call__": "f90d80c414d62ac1",
                                        "_qwen3_5_left_padding_info": "ef87537a11cd4671",
                                        "_qwen3_5_left_padded_attention": "df12e7fbee9adf0e"},
    # 0.7.12's extract adds a bounds check and an empty-cache early return; rows slice alike.
    "mlx_vlm.models.cache": {"BatchKVCache.update_and_fetch": "73901e5b680dfb41",
                             "BatchKVCache.extract": ("ff095c4fa939e86a", "e98951dd52b8f67c"),
                             "BatchKVCache.make_mask": "5a43f29692bfa568"},
}


def _invariant_attention(queries, keys, values, scale, cache, mask, *, attend = None):
    """`attention.invariant_attention` for a KV-cache layer's causal block or lone query row, else None. A batch
    cache's rows each attend their keys past their left padding: the keys a row's extracted cache holds."""
    attend = attend or attention.invariant_attention
    if not attention.invariant_attention_supported(queries, keys, values):
        return None
    if _stores_as_kv_cache(cache):
        causal = isinstance(mask, str) and mask == "causal" or mask is None and queries.shape[2] == 1
        return attend(queries, keys, values, scale) if causal else None
    batch = getattr(sys.modules.get("mlx_vlm.models.cache"), "BatchKVCache", None)
    if batch is None or any(getattr(type(cache), name, None) is not getattr(batch, name)
                            for name in ("update_and_fetch", "extract", "make_mask")):
        return None
    pads = getattr(cache, "_qwen3_5_decode_left_padding", None)
    pads = pads or (sys.modules["mlx_vlm.models.qwen3_5.language"]._qwen3_5_left_padding_info(cache) or ((),))[0]
    if len(pads) != queries.shape[0] or not 0 <= min(pads) <= max(pads) <= keys.shape[2] - queries.shape[2]:
        return None
    if len(set(pads)) == 1:
        return attend(queries, keys[:, :, pads[0]:], values[:, :, pads[0]:], scale)
    return mx.concatenate([attention.invariant_attention(queries[i:i + 1], keys[i:i + 1, :, pad:], values[i:i + 1, :, pad:], scale)
                           for i, pad in enumerate(pads)], axis = 0)


def _invariant_attention_held(module):
    return module.__dict__.get("_unsloth_invariant_attention", 0) > 0 and _verify_bindings_intact(module._unsloth_invariant_bindings)


@functools.cache
def _invariant_attention_class(base):
    call = base.__call__
    helper, padded = call.__globals__["scaled_dot_product_attention"], call.__globals__["_qwen3_5_left_padded_attention"]

    def attend(queries, keys, values, cache, scale, mask, sinks = None, **kwargs):
        out = None
        if sinks is None and not kwargs and queries.shape[2] == 1:   # prefill stays stock
            out = _invariant_attention(queries, keys, values, scale, cache, mask)
        return helper(queries, keys, values, cache, scale, mask, sinks = sinks, **kwargs) if out is None else out

    def attend_padded(queries, keys, values, *, cache, scale, mask):
        out = _invariant_attention(queries, keys, values, scale, cache, mask) if queries.shape[2] == 1 else None
        return padded(queries, keys, values, cache = cache, scale = scale, mask = mask) if out is None else out

    def decode_call(self, *args, **kwargs):
        if _invariant_attention_held(self) and not self.training:
            routed = FunctionType(call.__code__, {**call.__globals__, "scaled_dot_product_attention": attend,
                                                  "_qwen3_5_left_padded_attention": attend_padded},
                                  call.__name__, call.__defaults__, call.__closure__)
            routed.__kwdefaults__ = call.__kwdefaults__
            return routed(self, *args, **kwargs)
        return call(self, *args, **kwargs)

    return type(f"_InvariantAttention{base.__name__}", (base,), {"__call__": decode_call, "_unsloth_invariant_native": base})


@contextmanager
def row_invariant_attention(model, *, _modules = None):
    """Fast Verify, on Apple GPUs: the KV-cache attention of one-token
    decode steps and of the exact verifier's blocks runs on `attention.invariant_attention`, whose rows do not depend
    on other rows at the same precision. FP32 sums reorder stock attention. Above the low-row cutoff, tensor-unit verifiers
    can round history weights to FP16 for the value product and differ from one-token decode. A subprocess probe gates
    the kernel; other, training and distributed models keep their methods.
    """
    changed, pathsum_models = [], []
    try:
        with _VERIFY_LOCK:
            calls = {}
            for family in SPECULATIVE_FAMILIES.values():
                pins = family.capabilities.get("invariant_attention")
                # Decode and verify switch together: both need every body either side pins.
                parts = [] if pins is None else [_resolved_bindings(c) for c in (pins, family.contract, family.capabilities["attention"])]
                if parts and None not in parts:
                    calls.update((target, sum(parts, [])) for _, name, target in parts[0] if name == "__call__")
            # Off where the lane projections are (`fast_verify_enabled`).
            _, _, languages, covered = _lane_coverage(model, _modules) if calls else (None, None, [], [])
            if (covered and _resolved_bindings(_NAX_QMM_CONTRACT) is not None
                    and nax.kernel_probe_passed(matmul.LANE_QMM_PROBE_KEY, matmul.__name__, "probe_lane_qmm", matmul.lane_qmm_available)
                    and nax.kernel_probe_passed(attention.INVARIANT_PROBE_KEY, attention.__name__, "probe_invariant_attention",
                                                attention.invariant_attention_available)):
                for _, module in _fusion_modules(model, _modules):
                    if not isinstance(module, nn.Module) or module.training:
                        continue
                    if "_unsloth_invariant_native" not in vars(type(module)):
                        if getattr(type(module), "__call__", None) not in calls:
                            continue
                        module.__dict__["_unsloth_invariant_bindings"] = calls[type(module).__call__]
                        module.__class__ = _invariant_attention_class(type(module))
                    module._unsloth_invariant_attention = module.__dict__.get("_unsloth_invariant_attention", 0) + 1
                    changed.append(module)
                if changed and _fast_verify_held(model):
                    for language in languages:
                        if _pathsum_verify_supported(language):
                            language._unsloth_pathsum_verify = vars(language).get("_unsloth_pathsum_verify", 0) + 1
                            pathsum_models.append(language)
        yield model
    finally:
        with _VERIFY_LOCK:
            for language in pathsum_models:
                language._unsloth_pathsum_verify -= 1
                if not language._unsloth_pathsum_verify:
                    del language._unsloth_pathsum_verify
            for module in reversed(changed):
                module._unsloth_invariant_attention -= 1
                if not module._unsloth_invariant_attention:
                    for name in ("_unsloth_invariant_attention", "_unsloth_invariant_bindings"):
                        module.__dict__.pop(name)
                    module.__class__ = type(module)._unsloth_invariant_native


# What a tree verify reproduces of the verifier's one-token positions and the caches' speculation records.
_TREE_VERIFY_CONTRACT = {
    "mlx_vlm.models.qwen3_5.language": {"Qwen3_5Attention._prepare_projected_qkv": "19c238671719839f"},
    "mlx_vlm.models.cache": {"ArraysCache.record_speculative_window": "5d1e2ca5ac5b2419",
                             "ArraysCache.abort_speculation": "b029b95363a7f3ff", "KVCache.trim": "8c4d89141d5ceded"},
}
_QWEN4_TREE_VERIFY_CONTRACT = {
    "mlx_vlm.models.cache": {**_TREE_VERIFY_CONTRACT["mlx_vlm.models.cache"], "ArraysCache.update_window": "5580299b90d3a0b1"},
    "mlx_vlm.models.qwen3_5.language": _TREE_VERIFY_CONTRACT["mlx_vlm.models.qwen3_5.language"],
    "mlx_vlm.models.qwen4_exp.language": {
        "Qwen4ExpBatchInvariantForward._ple": "6052befee9fd3189", "Qwen4ExpPLELayer._short_conv": "46e7f19e4673fb9e",
        "Qwen4ExpNGramEmbedding.__call__": "9abc42a47687e91f", "QSAKVCache.update_indexer": "58105eff796345be"},
}


@contextmanager
def row_invariant_tree_verify(model, *, _modules = None):
    """Enable draft-tree verification, its widths admitted at warm-up by `tree_verify_matches`."""
    changed = []
    try:
        with _VERIFY_LOCK:
            for family in SPECULATIVE_FAMILIES.values():
                # Trees stay off where the verifier's attention their branch runs in does not resolve.
                parts = (family.capabilities.get("tree_verify"), family.capabilities.get("attention"), family.contract)
                call = getattr(getattr(sys.modules.get(family.language), "LanguageModel", None), "__call__", None)
                if call is None or None in parts or any(_resolved_bindings(p) is None for p in parts):
                    continue
                modules = list(_fusion_modules(model, _modules))
                for module in {id(module): module for _, module in modules if getattr(type(module), "__call__", None) is call}.values():
                    module.__dict__["_unsloth_tree_verify"] = module.__dict__.get("_unsloth_tree_verify", 0) + 1
                    changed.append(module)
        yield model
    finally:
        with _VERIFY_LOCK:
            for module in changed:
                module.__dict__["_unsloth_tree_verify"] -= 1
                if not module.__dict__["_unsloth_tree_verify"]:
                    del module.__dict__["_unsloth_tree_verify"]


class _TargetHeadFP32(nn.Module):
    def __init__(self, head, bindings):
        super().__init__()
        self.base_head = head
        self._training = head.training
        self._bindings = bindings
        self._head_type, self._head_call = type(head), type(head).__call__
        self._stock_call = nn.QuantizedLinear.__call__ if type(head) is repack.RepackedLinear else None
        self._layout = (head.group_size, head.bits, head.mode)
        self._scopes = 0

    def _declined(self, p, x):
        restored = type(p) is nn.QuantizedLinear and type(p).__call__ is self._stock_call
        return (os.environ.get(_LANE_QMM_ROUTE.switch, "1") == "0"
                or p.training or getattr(_LANE_STATE, "native", False) or "bias" in p
                or not restored and (type(p) is not self._head_type or type(p).__call__ is not self._head_call)
                or not _bindings_intact(self._bindings) or not isinstance(x, mx.array) or x.ndim < 2
                or not x.shape[-1] or not x.size or x.dtype not in (mx.bfloat16, mx.float16)
                or self._layout != (p.group_size, p.bits, p.mode) or not p.__dict__.get("_unsloth_lane_qmm"))

    def verify_rows(self, x):
        p, greedy = self.base_head, getattr(_VERIFY_STATE, "greedy_rows", ())
        if (os.environ.get("UNSLOTH_MLX_VERIFY_HEAD_SHORTLIST", "1") == "0" or not getattr(_VERIFY_STATE, "lane", False)
                or self._declined(p, x) or p.bits != 8 or x.ndim != 3 or len(greedy) != x.shape[0] or not all(greedy)
                or x.size // x.shape[-1] > matmul.LANE_QMM_MAX_ROWS):
            return None
        shape = _stock_sparse_head_shape(p)
        if shape is None or shape[2] != x.dtype or (scan := _verify_head_scan(p, *shape[:2])) is None:
            return None
        flat = x.reshape(-1, shape[1])
        ids = matmul.radix_shortlist(matmul.lane_qmm(flat[:, : scan[1].shape[1] * p.group_size], *scan, p.group_size, 4))
        values = matmul._lane_indexed(flat.astype(mx.float32), p["weight"], p["scales"], p["biases"], ids, p.group_size, p.bits)
        logits = mx.put_along_axis(mx.full((flat.shape[0], shape[0]), -mx.inf, mx.float32), ids.astype(mx.int32), values, axis = -1)
        return logits.reshape(*x.shape[:-1], shape[0])

    def __call__(self, x):
        p = self.base_head
        if self._declined(p, x) or _lane_low(p, x.size // x.shape[-1]):
            return p(x)
        most = matmul.LANE_QMM_MAX_ROWS
        if x.size // x.shape[-1] <= most:
            return self._served(p, x)[0]
        if not _lane_chunked(x):
            return p(x)
        flat = x.reshape(1, -1, x.shape[-1])
        parts = [self._served(p, flat[:, i : i + most]) for i in range(0, flat.shape[1], most)]
        if all(served for _, served in parts):
            return mx.concatenate([y for y, _ in parts], axis = 1).reshape(*x.shape[:-1], -1)
        return p(x)

    def _served(self, p, x):
        """(output, whether the lane kernel produced it): the stock head's until x's shape is admitted."""
        with repack.read_repacked(p) as owner:
            if owner is not None and owner._lane_direct(x):
                flat = x.reshape(-1, x.shape[-1])
                N, K = owner.logical_shape
                ys = matmul.lane_packed_qmms(flat, [owner.repacked], owner.group_size, bits = owner.bits,
                                             output_dtype = mx.float32)
                if ys is None:
                    stock = _small_m_runtime_key(_LANE_QMM_ROUTE, flat.shape[0], N, K, owner.group_size, owner.bits,
                                                 x.dtype, False)
                    if _packing_cache(_NAX_QMM_VERIFIED).get(stock) is not True:
                        return p(x), False
                    ys = [matmul.lane_qmm(flat, *owner.borrow(), owner.group_size, owner.bits, output_dtype = mx.float32)]
                return ys[0].reshape(*x.shape[:-1], N), True
        shape = _lane_ready_shape(x.shape)
        ready = p.__dict__.get("_unsloth_lane_qmm_ready", {}).get(shape)
        if ready is None:
            original = _lane_rows(p, x, self._bindings) if type(p).__call__ is self._stock_call else None
            if original is None:
                original = p(x)
            ready = p.__dict__.get("_unsloth_lane_qmm_ready", {}).get(shape)
            if ready is None:
                return original, False
        w, scales, biases = p.get("weight"), p.get("scales"), p.get("biases")
        if (not all(isinstance(a, mx.array) for a in (w, scales, biases)) or x.dtype != scales.dtype or x.dtype != biases.dtype
                or ready[1] != (
                x.dtype, w.dtype, w.shape, scales.dtype, scales.shape, biases.dtype, biases.shape,
                p.group_size, p.bits, p.mode)):
            return p(x), False
        y = matmul.lane_qmm(x.reshape(-1, x.shape[-1]), w, scales, biases, p.group_size, p.bits, output_dtype = mx.float32)
        return y.reshape(*x.shape[:-1], w.shape[0]), True


def _verify_head_scan(head, N, K):
    """4-bit copy of an 8-bit head's first half of input columns, picking greedy verify candidates; built once per weight array in row chunks, so the head is never held dequantized whole."""
    source, held = tuple(head[name] for name in ("weight", "scales", "biases")), head.__dict__.get("_unsloth_verify_head_scan")
    if held is not None and all(a is b for a, b in zip(held[0], source)):
        return held[1]
    weight = source[0]
    scan, columns = None, K // 2
    if columns % head.group_size == 0 and matmul.lane_qmm_supported(N, columns, head.group_size, 4, "affine"):
        parts = []
        for start in range(0, N, 1 << 14):
            rows = slice(start, start + (1 << 14))
            codes = mx.dequantize(weight[rows], source[1][rows], source[2][rows], head.group_size, head.bits)
            parts.append(mx.quantize(codes[:, :columns], head.group_size, 4))
            mx.eval(parts[-1])
        scan = tuple(mx.concatenate(part) for part in zip(*parts))
        del parts
        mx.eval(scan)
        _FIRST_USE_WORK[0] += 1
    head.__dict__["_unsloth_verify_head_scan"] = (source, scan)
    return scan


def _fp32_target_head(head, bindings):
    if (isinstance(head, nn.Module) and not head.training and "bias" not in head
            and getattr(head, "bits", None) in (4, 8) and vars(head).get("_unsloth_lane_qmm")):
        return _TargetHeadFP32(head, bindings)


@contextmanager
def target_head_precision(model, *, _modules = None):
    """Keep small-row target logits in fp32 under Fast Verify; the drafter retains its original head."""
    owners = []
    try:
        with _VERIFY_LOCK:
            bindings = _resolved_bindings(_NAX_QMM_CONTRACT)
            for _, owner in tuple(_fusion_modules(model, _modules)) if bindings is not None else ():
                head = owner.get("lm_head") if isinstance(owner, nn.Module) else None
                if isinstance(head, _TargetHeadFP32):
                    replacement = head
                elif (replacement := _fp32_target_head(head, bindings)) is not None:
                    owner.lm_head = replacement
                else:
                    continue
                replacement._scopes += 1
                owners.append((owner, replacement))
        yield model
    finally:
        with _VERIFY_LOCK:
            for owner, replacement in reversed(owners):
                replacement._scopes -= 1
                if not replacement._scopes and owner.get("lm_head") is replacement:
                    owner.lm_head = replacement.base_head


def lane_drafter_projections(model) -> int:
    """Run a speculative drafter's covered projections on the `matmul.lane_qmm` kernel from now on; returns how many.

    A drafter only proposes tokens, which verification accepts or rejects, so its rows' fp32 reordering cannot change
    the output. `UNSLOTH_MLX_LANE_QMM=0` keeps the native calls.
    """
    if not _lane_kernel_on():
        return 0
    covered = [module for _, module in model.named_modules()
               if isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding)) and _nax_qmm_shape(module, _LANE_QMM_ROUTE)
               and "_unsloth_lane_native" not in vars(type(module))]
    if (not covered or _resolved_bindings(_NAX_QMM_CONTRACT) is None or not nax.kernel_probe_passed(
            matmul.LANE_QMM_PROBE_KEY, matmul.__name__, "probe_lane_qmm", matmul.lane_qmm_available)):
        return 0
    for module in covered:
        module._unsloth_lane_qmm = True
        if isinstance(module, repack.RepackedLinear):
            vars(module)["_unsloth_draft_stock_class"] = _lane_module_class(nn.QuantizedLinear)
        else:
            module.__class__ = _lane_module_class(type(module))
    return len(covered)


def lane_drafter_head(model, head) -> bool:
    """Give a drafter holding `head`, its target's quantized head, its own module over the same arrays on the lane
    kernel, as its projections are; the target's module keeps its path. Whether it did."""
    if model.get("lm_head") is head and isinstance(head, _TargetHeadFP32):
        model.lm_head = head = head.base_head
    if (model.get("lm_head") is not head or not isinstance(head, nn.QuantizedLinear)
            or isinstance(head, repack.RepackedRecordLinear)):
        return False
    own = copy.copy(head)
    own.__dict__.pop("_unsloth_lane_verify_scopes", None)   # the target's Fast Verify scope, which a drafter's head is not in
    if "_unsloth_lane_native" in vars(type(own)):
        own.__class__ = type(own)._unsloth_lane_native
    if not lane_drafter_projections(own):
        return False
    model.lm_head = own
    return True


_SPARSE_DFLASH2_CONTRACT = {_DFLASH2: {
    "DFlash2DraftModel.draft_block": "412f77b881193fc9",
    "DFlash2DraftModel._logits": "bb52b6838eb6afe7",
}}


def _shared_vocabulary_class(base, bindings):
    native = base._logits
    tree = copy.deepcopy(_function_ast(native))
    project = tree.body[0].value.left
    project.func = ast.parse("self._unsloth_vocabulary_project", mode = "eval").body
    routed = _function_from_ast(native, tree)

    def logits(self, hidden):
        return routed(self, hidden) if _bindings_intact(bindings) else base._logits(self, hidden)

    def project(self, x):
        head = self.lm_head
        if isinstance(head, repack.RepackedRecordLinear):
            return head(x)
        with repack.read_repacked(head) as owner:
            output = None
            if owner is None or owner._lane_direct(x):
                output = _lane_rows(head, x, bindings, packed = owner is not None, draft_head = True)
        return head(x) if output is None else output

    return type(f"_SharedVocabulary{base.__name__}", (base,), {
        "_logits": logits, "_unsloth_vocabulary_project": project, "_unsloth_vocabulary_native": base,
    })


def share_drafter_vocabulary(model, target):
    language = getattr(target, "language_model", target)
    head = language.get("lm_head")
    module = sys.modules.get(_DFLASH2)
    bindings = _resolved_bindings({**_SPARSE_DFLASH2_CONTRACT, **_NAX_QMM_CONTRACT}, report = False)
    if (module is None or type(model) is not module.DFlash2DraftModel or model.get("lm_head") is not head
            or not bindings or not nax.nax_available() or not fast_verify_requested(target)
            or getattr(target, "_unsloth_mlx_distributed_parallel_mode", None)
            or getattr(type(model), "_logits") is not getattr(model._logits, "__func__", None)):
        return False
    if not isinstance(head, (repack.RepackedLinear, repack.RepackedRecordLinear)) or not repack.install_verify_argmax():
        return False
    with repack.conversion_lock:
        if not isinstance(head, (repack.RepackedLinear, repack.RepackedRecordLinear)) or _sparse_head_shape(head) is None:
            return False
        shared = _shared_vocabulary_class(type(model), bindings)
        model.lm_head = head
        model.__class__ = shared
        return True


def _sparse_head_shape(head):
    if (record := repack.read_record(head)) is not None:
        return repack.record_head_shape(head, record)
    with repack.read_repacked(head) as owner:
        if owner is not None:
            n, k = owner.logical_shape
            dtype = owner.dtype
            if (not owner.training and "bias" not in owner and dtype == mx.bfloat16
                    and matmul._SHORTLIST_K < n < (1 << 31) // matmul.LANE_QMM_MAX_ROWS
                    and matmul.lane_packable(n, k, owner.group_size, owner.bits, owner.mode, dtype)):
                return n, k, dtype
            return None
    return _stock_sparse_head_shape(head)


def _stock_sparse_head_shape(head, source = None):
    if (not repack._stock_linear(head)
            or head.training or "bias" in head or head.bits not in matmul._LANE_BITS or head.mode != "affine"
            or head.group_size not in matmul._LANE_GROUP_SIZES):
        return None
    w, scales, biases = source if source is not None else (head.get(name) for name in ("weight", "scales", "biases"))
    if not all(isinstance(a, mx.array) and a.ndim == 2 for a in (w, scales, biases)):
        return None
    N, K, dtype = w.shape[0], w.shape[1] * 32 // head.bits, scales.dtype
    if (w.dtype != mx.uint32 or biases.dtype != dtype or scales.shape != (N, K // head.group_size)
            or biases.shape != scales.shape):
        return None
    return (N, K, dtype) if _sparse_head_supported(head, N, K, dtype) else None


def _sparse_head_supported(head, n, k, dtype):
    return (dtype in (mx.float16, mx.bfloat16)
            and matmul._SHORTLIST_K < n < (1 << 31) // matmul.LANE_QMM_MAX_ROWS
            and k % (2 * head.group_size) == 0
            and matmul.lane_qmm_supported(n, k, head.group_size, head.bits, head.mode))


_HEAD_SCAN_BLOCK, _HEAD_SCAN_BASE = 2048, 98304


class _HeadScan:
    """The ids one reply's coarse shortlist reads: those below `_HEAD_SCAN_BASE`, the last block, and each block of
    `_HEAD_SCAN_BLOCK` ids holding a token the reply has seen. A token of another block is drafted only once the reply
    holds one of that block: a round's drafts lost once per block, for most of the head spared in most replies."""

    def __init__(self, N, tokens = ()):
        self.N, self.blocks, self._runs, self._packed_spans = N, {(N - 1) // _HEAD_SCAN_BLOCK}, None, None
        self.note(tokens)

    def note(self, tokens):
        seen = {int(token) // _HEAD_SCAN_BLOCK for token in tokens if _HEAD_SCAN_BASE <= token < self.N} - self.blocks
        if seen:
            self.blocks |= seen
            self._runs = self._packed_spans = None

    def runs(self, head, source = None):
        """(each scanned position's id, each scanned span's (weight, scales, biases)); None to read the whole head,
        as past three quarters of it the spans' launches cost what the skipped rows save."""
        if 4 * (_HEAD_SCAN_BASE + len(self.blocks) * _HEAD_SCAN_BLOCK) >= 3 * self.N:
            return None
        if source is None:
            source = head.weight, head.scales, head.biases
        if self._runs is None or any(a is not b for a, b in zip(self._runs[0], source)):
            spans = self.spans()
            ids = mx.concatenate([mx.arange(lo, hi, dtype = mx.uint32) for lo, hi in spans])
            self._runs = source, ids, [tuple(a[lo:hi] for a in source) for lo, hi in spans]
        return self._runs[1:]

    def spans(self):
        return [(0, _HEAD_SCAN_BASE), *((block * _HEAD_SCAN_BLOCK, min(self.N, (block + 1) * _HEAD_SCAN_BLOCK))
                                       for block in sorted(self.blocks))]

    def packed_spans(self):
        if 4 * (_HEAD_SCAN_BASE + len(self.blocks) * _HEAD_SCAN_BLOCK) >= 3 * self.N:
            return None
        if self._packed_spans is None:
            spans = self.spans()
            self._packed_spans = spans, mx.concatenate([mx.arange(lo, hi, dtype = mx.uint32) for lo, hi in spans])
        return self._packed_spans


def _sparse_head_candidates(head, hidden, shape, scan = None):
    N, K, dtype = shape
    if hidden.dtype != dtype or hidden.shape[-1] != K or hidden.size > K * matmul.LANE_QMM_MAX_ROWS:
        return None
    flat = hidden.reshape(-1, K)
    if (record := repack.read_record(head)) is not None:
        if repack.record_head_shape(head, record) != shape:
            return None
        spans = scan.packed_spans() if scan is not None and scan.N == N else None
        return repack.record_shortlist(flat, record.weight, N, record.bits, spans, group_size=record.group_size)
    with repack.read_repacked(head) as owner:
        if owner is not None:
            if not owner._lane_direct(flat) or owner.logical_shape != (N, K) or not nax.nax_available():
                return None
            tile = owner.repacked
            spans = scan.packed_spans() if scan is not None and scan.N == N else None
            ids = matmul.packed_head_candidates(flat, tile, [(0, N)] if spans is None else spans[0], owner.bits, group_size=owner.group_size)
            if spans is not None:
                ids = mx.take(spans[1], ids)
            return ids, matmul.packed_head_scores(flat, tile, ids, owner.bits, group_size=owner.group_size)
    w, scales, biases = source = tuple(head.get(name) for name in ("weight", "scales", "biases"))
    if _stock_sparse_head_shape(head, source) != shape:
        return None
    M = flat.shape[0]
    coarse = functools.partial(matmul.lane_qmm, flat, group_size = head.group_size, bits = head.bits,
                               groups = K // (2 * head.group_size), reader = matmul.lane_shortlist_reader(M, head.bits))
    runs = scan.runs(head, source) if scan is not None and scan.N == N else None
    if runs is None:
        ids = matmul.radix_shortlist(coarse(w, scales, biases))
    else:
        ids = mx.take(runs[0], matmul.radix_shortlist(mx.concatenate([coarse(*run) for run in runs[1]], axis = 1)))
    values = matmul._lane_indexed(flat, w, scales, biases, ids, head.group_size, head.bits)
    return ids, values


def _sparse_candidate_walk(selector, hidden, anchor, ids, values, multiplier, ascending = False):
    if ascending:
        values = values * multiplier
    else:
        order = mx.argsort(ids, axis = -1)
        ids, values = mx.take_along_axis(ids, order, axis = -1), mx.take_along_axis(values, order, axis = -1) * multiplier
    chosen = mx.argpartition(values, -selector.top_k, axis = -1)[:, -selector.top_k:]
    candidates = mx.take_along_axis(ids, chosen, axis = -1).reshape(*hidden.shape[:-1], selector.top_k)
    unary = mx.take_along_axis(values, chosen, axis = -1).reshape(candidates.shape)
    previous = mx.concatenate([mx.broadcast_to(anchor.reshape(-1, 1, 1), (candidates.shape[0], 1, selector.top_k)),
                               candidates[:, :-1]], axis = 1)
    return _selector_walk(selector, previous, hidden, candidates, unary)


def _shortlist_widths():
    return range(1, matmul.LANE_QMM_MAX_ROWS + 1)


class _SparseDrafter:
    """A proposal owns its shortlist until the selector consumes it; the head keeps only its weights."""

    def __init__(self, model, target, original, bindings):
        self.model, self.target, self.original, self.bindings = model, target, original, bindings
        self.head, self.selector = model.lm_head, model.candidate_selector
        self.hidden, self.logits, self.select = model._hidden, model._logits, self.selector.select

    def _eligible(self, batch, length, sampler, hidden):
        model, head, selector = self.model, self.head, self.selector
        multiplier = model.config.output_multiplier
        return not (model.draft_block != self.original or not _lane_kernel_on() or getattr(_LANE_STATE, "native", False)
                or model.training or model.lm_head is not head or model.candidate_selector is not selector
                or selector.training or model._hidden != self.hidden or model._logits != self.logits or selector.select != self.select
                or not _bindings_intact(self.bindings) or not _fused_dflash2_serves(selector)
                or getattr(self.target, "_unsloth_mlx_distributed_parallel_mode", None)
                or getattr(model, "_unsloth_mlx_distributed_parallel_mode", None)
                or callable(getattr(sampler, "sample_proposal", None)) or model.config.final_logit_softcapping is not None
                or not isinstance(multiplier, (float, int)) or not math.isfinite(multiplier) or multiplier <= 0
                or not 1 <= selector.top_k <= 512 or batch * length not in _shortlist_widths()
                or not isinstance(hidden, mx.array) or hidden.ndim != 3 or hidden.shape[0] != batch)

    def head_shape(self, batch, length, sampler, hidden):
        if not self._eligible(batch, length, sampler, hidden):
            return None
        shape = _sparse_head_shape(self.head)
        if shape is None or hidden.dtype != shape[2] or self.model.config.hidden_size != shape[1]:
            return None
        return shape

    def head_scan(self, tokens):
        """A reply's `_HeadScan`, started from its prompt; None when the head is not the sparse one."""
        shape = _sparse_head_shape(self.head)
        return None if shape is None else _HeadScan(shape[0], tokens)

    def __call__(self, last_bonus, hidden, cache, block_size, sampler, token_dtype = mx.int32, scan = None):
        model, selector, original = self.model, self.selector, self.model.draft_block
        length = int(block_size) - 1
        batch = 1 if isinstance(last_bonus, int) else int(last_bonus.shape[0])
        shape = self.head_shape(batch, length, sampler, hidden)
        if shape is None:
            return original(last_bonus, hidden, cache, block_size, sampler, token_dtype)
        head, multiplier = self.head, model.config.output_multiplier
        anchor = (mx.array([last_bonus], dtype = token_dtype) if isinstance(last_bonus, int)
                  else last_bonus.reshape(-1).astype(token_dtype))
        masks = mx.full((batch, length), int(model.config.mask_token_id), dtype = token_dtype)
        proposed = model._hidden(mx.concatenate([anchor[:, None], masks], axis = 1), hidden, cache)[:, 1:]
        shortlist = _sparse_head_candidates(head, proposed, shape, scan) if proposed.shape == (batch, length, shape[1]) else None
        if shortlist is None:
            return selector.select(proposed, model._logits(proposed), anchor, sampler).astype(token_dtype)
        ids, values = shortlist
        return _sparse_candidate_walk(selector, proposed, anchor, ids, values, multiplier, ascending = True).astype(token_dtype)

    def tree(self, last_bonus, hidden, cache, block_size, rows, scan = None, taken = False, calibration = None):
        """This block's best-first `DraftTree` of `rows` rows, in taking order with `taken`."""
        outer_checks = getattr(_VERIFY_STATE, "verify_checks", None)
        _VERIFY_STATE.verify_checks = {}
        try:
            model, selector = self.model, self.selector
            length = int(block_size) - 1
            shape = self.head_shape(1, length, None, hidden)
            if shape is None and ("_unsloth_vocabulary_native" not in vars(type(model)) or not self._eligible(1, length, None, hidden)):
                raise RuntimeError("a draft tree needs the sparse head's lane kernel")
            anchor = mx.array([last_bonus], mx.int32) if isinstance(last_bonus, int) else last_bonus.reshape(-1).astype(mx.int32)
            masks = mx.full((1, length), int(model.config.mask_token_id), dtype = mx.int32)
            proposed = model._hidden(mx.concatenate([anchor[:, None], masks], axis = 1), hidden, cache)[:, 1:]
            shortlist = None if shape is None else _sparse_head_candidates(self.head, proposed, shape, scan)
            if shortlist is None:
                values = model._logits(proposed)
                candidates = mx.argpartition(values, -selector.top_k, axis = -1)[..., -selector.top_k:]
                unary = mx.take_along_axis(values, candidates, axis = -1)
            else:
                ids, values = shortlist
                values = values * model.config.output_multiplier
                chosen = mx.argpartition(values, -selector.top_k, axis = -1)[:, -selector.top_k:]
                candidates = mx.take_along_axis(ids, chosen, axis = -1).reshape(*proposed.shape[:-1], selector.top_k)
                unary = mx.take_along_axis(values, chosen, axis = -1).reshape(candidates.shape)
            return draft_tree(selector, proposed, anchor, candidates, unary, rows, taken, calibration)
        finally:
            _VERIFY_STATE.verify_checks = outer_checks


def sparse_drafter(model, target, original):
    module = sys.modules.get(_DFLASH2)
    base = vars(type(model)).get("_unsloth_vocabulary_native", type(model))
    if (not _lane_kernel_on() or module is None or base is not module.DFlash2DraftModel
            or type(model.candidate_selector) is not _fused_dflash2_class(module.CandidateSelector)):
        return original
    bindings = _resolved_bindings({**_SPARSE_DFLASH2_CONTRACT, **_NAX_QMM_CONTRACT})
    if bindings is None or not nax.kernel_probe_passed(
            matmul.LANE_QMM_PROBE_KEY, matmul.__name__, "probe_lane_qmm", matmul.lane_qmm_available):
        return original
    return _SparseDrafter(model, target, original, bindings)


_DSPARK = "mlx_vlm.speculative.drafters.dspark.dspark"
_MARKOV_TREE_CONTRACT = {_DSPARK: {"DSparkDraftModel.draft_block": "ff3e98d8725850f5",
                                   "VanillaMarkov.sample_block": "201eaf9e1605bdc9",
                                   "VanillaMarkov.apply_step_logits": "2d752529859cf498",
                                   "VanillaMarkov.get_prev_embeddings": "741dd8523946500e"},
                         "mlx_vlm.speculative.drafters.qwen3_dflash.dflash": {"DFlashDraftModel._logits": "17df2a902489e60a"}}
_MARKOV_TREE_TOP = 8   # candidates per position


def _table_rows(module, ids):
    if "scales" in module:
        return mx.dequantize(module["weight"][ids], module["scales"][ids], module["biases"][ids] if "biases" in module else None,
                             module.group_size, module.bits, mode = module.mode)
    return module["weight"][ids]


class _MarkovTreeDrafter:
    """DSpark's blocks, and best-first trees over a block's logits plus its Markov transition `w1[parent] . w2[token]`."""

    def __init__(self, model, original, bindings):
        self.model, self.original, self.bindings = model, original, bindings

    def __call__(self, *args, **kwargs):
        return self.original(*args, **kwargs)

    def tree(self, last_bonus, hidden, cache, block_size, rows, scan = None, taken = False, calibration = None):
        model = self.model
        markov, length, own = model.markov_head, int(block_size) - 1, bool(model.config.sample_from_anchor)
        if model.draft_block != self.original or model.training or not _bindings_intact(self.bindings):
            raise RuntimeError("a DSpark draft tree needs the block drafting it was built for")
        anchor = mx.array([last_bonus], mx.int32) if isinstance(last_bonus, int) else last_bonus.reshape(-1).astype(mx.int32)
        masks = mx.full((1, length - own), int(model.config.mask_token_id), dtype = mx.int32)
        proposed = model._hidden(mx.concatenate([anchor[:, None], masks], axis = 1), hidden, cache)
        block = model._logits(proposed if own else proposed[:, 1:])
        steps = []
        chain = markov.sample_block(block, first_prev_tokens = anchor,
                                    sampler = lambda x: (steps.append(x), mx.argmax(x, axis = -1))[1])[0]
        logits, top = block[0].astype(mx.float32), _MARKOV_TREE_TOP
        partition = mx.argpartition(logits, -top, axis = -1)[:, -top:].astype(mx.int32)
        chain = chain.astype(mx.int32)[:, None]
        # Chain token in slot 0 at every depth: the kernel breaks ties by slot.
        pool = mx.concatenate([chain, partition], axis = -1)
        key = mx.concatenate([mx.full(chain.shape, mx.inf), mx.where(partition == chain, -mx.inf,
                                                                       mx.take_along_axis(logits, partition, axis = -1))], axis = -1)
        candidates = mx.take_along_axis(pool, mx.argsort(-key, axis = -1)[:, :top], axis = -1)
        unary = mx.take_along_axis(logits, candidates, axis = -1)
        # Tables indexed by candidate slot, anchor last.
        tokens = mx.concatenate([candidates.reshape(-1), anchor])
        pred, succ = (_table_rows(table, tokens).astype(mx.float32) for table in (markov.markov_w1, markov.markov_w2))
        # Under a chain parent the score is DSpark's own bf16 step logit (one rank, rest zero), so the first children are
        # `draft_block`'s chain, ties included; float32 sums would round differently.
        native = mx.take_along_axis(mx.concatenate(steps).astype(mx.float32), candidates, axis = -1)
        chained = ((mx.arange(tokens.size) % top == 0) | (mx.arange(tokens.size) == tokens.size - 1))[:, None]
        pred = mx.concatenate([mx.where(chained, 0.0, pred), chained.astype(mx.float32), 1.0 - chained], axis = -1)
        extra = lambda a: mx.concatenate([a.reshape(-1), mx.zeros((1,))])[:, None]
        succ = mx.concatenate([succ, extra(native), extra(unary)], axis = -1)
        slots = mx.arange(length * top, dtype = mx.int32).reshape(1, length, top)
        tree = _lattice_tree(pred, mx.ones((1, length, pred.shape[-1]), mx.float32), succ, mx.array([length * top], mx.int32),
                             slots, mx.zeros((1, length, top), mx.float32), rows, taken, calibration)
        return tree._replace(tokens = tokens[tree.tokens])


def markov_tree_drafter(model, original):
    """`original` able to draft trees too, for a DSpark drafter with the pairwise Markov head in the target's vocabulary."""
    module = sys.modules.get(_DSPARK)
    if (module is None or not mx.metal.is_available() or type(model) is not module.DSparkDraftModel
            or type(model.markov_head) is not module.VanillaMarkov or model.d2t is not None or original != model.draft_block
            or model.config.vocab_size < _MARKOV_TREE_TOP):
        return original
    bindings = _resolved_bindings(_MARKOV_TREE_CONTRACT)
    return original if bindings is None else _MarkovTreeDrafter(model, original, bindings)

_DFLASH = "mlx_vlm.speculative.drafters.qwen3_dflash.dflash"
_PREDRAFT_CONTRACT = {_DFLASH: {"DFlashAttention.__call__": "38d25e361a41e018"}, "mlx_vlm.models.cache": {
    "KVCache.update_and_fetch": "c169611f253ecb9b",
    "RotatingKVCache._update_concat": "fa642883e696d809",
    "RotatingKVCache._update_in_place": "6f3e71619a2f37a3",
    "RotatingKVCache._temporal_order": "a83d18372d17df76",
    "RotatingKVCache._trim": "d7e33b6fefc66bde",
}}


class PredraftCache:
    """Stands in for a DFlash drafter layer's cache while the drafter drafts ahead of its round's acceptance. The
    layer attends over ``cache``'s context and the round's verified rows, those not ``valid`` (a device mask) left
    out, with its queries at ``position`` (a device scalar); ``cache`` stays untouched until ``append``."""

    def __init__(self, cache, valid: mx.array, position: mx.array):
        self.cache, self.valid, self.position, self.rows = cache, valid, position, None

    def history(self):
        # Every context row the cache holds, in buffer order: the layer attends without a causal mask.
        cache = self.cache
        if cache.keys is None:
            return None, None
        held = min(cache.offset, cache.keys.shape[2])
        return cache.keys[..., :held, :], cache.values[..., :held, :]

    def positions(self, held: int) -> mx.array:
        written, slots = getattr(self.cache, "_idx", held), mx.arange(held)
        return self.cache.offset - written + slots - held * (slots >= written)

    def append(self, rows: int):
        """Write the first ``rows`` verified rows' keys and values, as the block drafted from them would have."""
        keys, values = self.rows
        keys, values = keys[:, :, :rows], values[:, :, :rows]
        if not _append_in_place(self.cache, keys, values):
            self.cache.update_and_fetch(keys, values)


def _append_in_place(cache, keys, values) -> bool:
    """A multi-row rotating-cache update written in place, grown a step at a time as the single-row update grows it and
    then wrapping as its ring does, instead of copying the whole window each round; False where the native update runs."""
    size, rows = getattr(cache, "max_size", None), keys.shape[2]
    if (size is None or cache.keys is None or cache.keep or rows > size
            or keys.dtype != cache.keys.dtype or values.dtype != cache.values.dtype):
        return False
    held = cache.keys.shape[2]
    if held > size:
        if cache._idx != held:
            return False
        # A native multi-row update's buffer, in temporal order: its newest `size` rows become the ring.
        cache.keys, cache.values = cache.keys[..., held - size :, :], cache.values[..., held - size :, :]
        cache._idx = held = size
    start = cache._idx % size
    end = start + rows
    if end > held and held < size:
        grown = min(size, max(end, start + cache.step))
        cache.keys, cache.values = (mx.concatenate([b[..., :start, :], mx.zeros((*b.shape[:2], grown - start, b.shape[3]), b.dtype)], axis = 2)
                                    for b in (cache.keys, cache.values))
        held = grown
    first = min(end, held) - start
    cache.keys[..., start : start + first, :] = keys[..., :first, :]
    cache.values[..., start : start + first, :] = values[..., :first, :]
    if first < rows:
        cache.keys[..., : rows - first, :] = keys[..., first:, :]
        cache.values[..., : rows - first, :] = values[..., first:, :]
    cache._idx = start + first if first == rows else rows - first
    cache.offset += rows
    return True


def _draft_attention_on():
    return nax.kernel_probe_passed(attention.DRAFT_PROBE_KEY, attention.__name__, "probe_draft_attention",
                                   attention.invariant_attention_available)


def _draft_causal_attention_on():
    return nax.kernel_probe_passed(attention.DRAFT_CAUSAL_PROBE_KEY, attention.__name__, "probe_draft_causal_attention",
                                   attention.invariant_attention_available)


@functools.cache
def _predraft_class(base):
    def __call__(self, x, x_ctx, rope, cache, projected_context = None):
        B, L, _ = x.shape
        S, commit = x_ctx.shape[1], 0
        if not isinstance(cache, PredraftCache):
            # The first context, or one past the window, keeps the native trim; later ones append as a predraft's would.
            if cache.keys is None or S >= (self.sliding_window if self.is_sliding else 1 << 30):
                return base.__call__(self, x, x_ctx, rope, cache, projected_context)
            cache, commit = PredraftCache(cache, mx.ones((S,), mx.bool_), mx.array(cache.offset + S, mx.int32)), S
        # `DFlashAttention.__call__` with the context's keys appended to the cache's only in `PredraftCache.append`.
        bindings = self.__dict__.get("_unsloth_lane_bindings")
        shared = {}
        if bindings is not None and projected_context is None and type(self)._project_kv is base._project_kv and _lane_kernel_on():
            # The context's keys and values in one launch, the block's queries, keys and values in another.
            shared = {**{i + 3: y for i, y in _lane_projections((self.k_proj, self.v_proj), x_ctx, bindings).items()},
                      **_lane_projections((self.q_proj, self.k_proj, self.v_proj), x, bindings)}
        if len(shared) == 5:
            queries, prop_keys, prop_values, ctx_keys, ctx_values = (shared[i] for i in range(5))
        else:
            queries = self.q_proj(x)
            ctx_keys, ctx_values = self._project_kv(x_ctx) if projected_context is None else projected_context
            prop_keys, prop_values = self._project_kv(x)
        queries = self.q_norm(queries.reshape(B, L, self.n_heads, -1)).transpose(0, 2, 1, 3)
        ctx_keys = self.k_norm(ctx_keys.reshape(B, S, self.n_kv_heads, ctx_keys.shape[-1] // self.n_kv_heads)).transpose(0, 2, 1, 3)
        ctx_values = ctx_values.reshape(B, S, self.n_kv_heads, ctx_values.shape[-1] // self.n_kv_heads).transpose(0, 2, 1, 3)
        prop_keys = self.k_norm(prop_keys.reshape(B, L, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        prop_values = prop_values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        queries = rope(queries, offset = cache.position)
        ctx_keys = rope(ctx_keys, offset = cache.cache.offset)
        prop_keys = rope(prop_keys, offset = cache.position)
        cache.rows = ctx_keys, ctx_values
        old_keys, old_values = cache.history()
        held = 0 if old_keys is None else old_keys.shape[2]
        # Block rows first, so verified rows keep their places whether the block drafts before or after acceptance.
        keys = mx.concatenate([prop_keys, ctx_keys], axis = 2)
        values = mx.concatenate([prop_values, ctx_values], axis = 2)
        mask = mx.concatenate([mx.ones((L,), mx.bool_), cache.valid])
        if (self.is_causal and held and _draft_causal_attention_on()
                and attention.draft_attention_supported(queries, old_keys, old_values, keys, values)):
            o = attention.draft_causal_attention(
                queries, old_keys, old_values, getattr(cache.cache, "_idx", held), cache.cache.offset - held, keys, values, mask,
                mx.concatenate([cache.position + mx.arange(L), cache.cache.offset + mx.arange(S)]), cache.position,
                self.sliding_window if self.is_sliding else 1 << 30, self.attention_sink_bias, self.scale)
        elif self.is_causal:
            # By position, as the native mask reads a cache in temporal order: each query sees the window up to itself.
            at = mx.concatenate([cache.position + mx.arange(L), cache.cache.offset + mx.arange(S)])
            if held:
                keys, values = mx.concatenate([old_keys, keys], axis = 2), mx.concatenate([old_values, values], axis = 2)
                at = mx.concatenate([cache.positions(held), at])
            behind = cache.position + mx.arange(L)[:, None] - at[None]
            mask = (behind >= 0) & mx.concatenate([mx.ones((held + L,), mx.bool_), cache.valid])[None]
            if self.is_sliding:
                mask = mask & (behind < self.sliding_window)
            o = mx.fast.scaled_dot_product_attention(queries, keys, values, scale = self.scale, mask = mask[None, None],
                                                     sinks = self.attention_sink_bias)
        elif held and _draft_attention_on() and attention.draft_attention_supported(queries, old_keys, old_values, keys, values):
            o = attention.draft_attention(queries, old_keys, old_values, keys, values, mask, self.attention_sink_bias, self.scale)
        else:
            if held:
                keys = mx.concatenate([old_keys, keys], axis = 2)
                values = mx.concatenate([old_values, values], axis = 2)
                mask = mx.concatenate([mx.ones((held,), mx.bool_), mask])
            o = mx.fast.scaled_dot_product_attention(queries, keys, values, scale = self.scale, mask = mask[None, None, None],
                                                     sinks = self.attention_sink_bias)
        if commit:
            cache.append(commit)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(B, L, -1))

    return type(f"_Predraft{base.__name__}", (base,), {"__call__": __call__, "_unsloth_predraft_native": base})


def predraft_attention(model) -> int:
    """Let a DFlash-family drafter draft a block through `PredraftCache`s; returns how many verified rows a block may
    then read (0 when an attention or cache is not one the predraft reproduces, or upstream changed)."""
    module = sys.modules.get(_DFLASH)
    if module is None or _resolved_bindings(_PREDRAFT_CONTRACT) is None:
        return 0
    from mlx_vlm.models.cache import KVCache, RotatingKVCache

    attentions = [getattr(layer, "self_attn", None) for layer in getattr(model, "layers", ())]
    native = [getattr(type(a), "_unsloth_predraft_native", type(a)) for a in attentions]
    if not attentions or any(base is not module.DFlashAttention for base in native):
        return 0
    if any(type(cache) not in (KVCache, RotatingKVCache) for cache in model.make_cache()):
        return 0
    from mlx_vlm.models.rope_utils import SuScaledRoPE
    if isinstance(getattr(model, "rope", None), SuScaledRoPE):   # its frequencies follow the rows rotated, rejected ones included
        return 0
    bindings = _resolved_bindings(_NAX_QMM_CONTRACT)
    for attention in attentions:
        attention.__class__ = _predraft_class(module.DFlashAttention)
        attention.__dict__["_unsloth_lane_bindings"] = bindings
    # The layers' kernel probe at load, not in a reply's first round.
    any(a.is_causal for a in attentions) and _draft_causal_attention_on()
    all(a.is_causal for a in attentions) or _draft_attention_on()
    # Past a sliding layer's window, the native call would trim the rows the predraft masks.
    return min([a.sliding_window - 1 for a in attentions if a.is_sliding] or [1 << 30])


# MLX's sdpa_vector_2pass_1/2 (mlx/backend/metal/kernels/sdpa_vector.h, Copyright © 2024 Apple Inc., MIT),
# reading strided keys and values in place. Rows attend end-aligned causally, as MLX's kernel does for a block.
_VECTOR_ATTENTION_PASS1 = """
    constexpr int BD = 32;
    constexpr int per_thread = D / BD;
    typedef float U;
    thread U q[per_thread];
    thread U o[per_thread] = {0};

    const int kv_head = threadgroup_position_in_grid.x;
    const int batch = threadgroup_position_in_grid.y;
    const int block = threadgroup_position_in_grid.z;
    const int gqa = threads_per_threadgroup.y;
    const int rows = threads_per_threadgroup.z;
    const int row = thread_position_in_threadgroup.z;
    const int head = gqa * kv_head + thread_position_in_threadgroup.y;
    const int out_row = (batch * threadgroups_per_grid.x * gqa + head) * rows + row;
    const uint lane = thread_index_in_simdgroup;
    const int N = keys_shape[2];

    const device T* qp = queries + batch * queries_strides[0] + head * queries_strides[1]
        + row * queries_strides[2] + lane * per_thread * queries_strides[3];
    const device T* kp = keys + batch * keys_strides[0] + kv_head * keys_strides[1]
        + block * keys_strides[2] + lane * per_thread * keys_strides[3];
    const device T* vp = values + batch * values_strides[0] + kv_head * values_strides[1]
        + block * values_strides[2] + lane * per_thread * values_strides[3];
    for (int i = 0; i < per_thread; i++) {
        q[i] = static_cast<U>(scale) * qp[i * queries_strides[3]];
    }

    U max_score = -metal::numeric_limits<U>::max();
    U sum_exp_score = 0;
    const int horizon = N - rows + row;
    for (int i = block; i < N; i += BLOCKS) {
        if (i <= horizon) {
            U score = 0;
            for (int j = 0; j < per_thread; j++) {
                score += q[j] * kp[j * keys_strides[3]];
            }
            score = simd_sum(score);
            U new_max = max(max_score, score);
            U factor = metal::fast::exp(max_score - new_max);
            U exp_score = metal::fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;
            for (int j = 0; j < per_thread; j++) {
                o[j] = o[j] * factor + exp_score * vp[j * values_strides[3]];
            }
        }
        kp += BLOCKS * keys_strides[2];
        vp += BLOCKS * values_strides[2];
    }

    if (lane == 0) {
        sums[out_row * BLOCKS + block] = sum_exp_score;
        maxs[out_row * BLOCKS + block] = max_score;
    }
    device T* op = partials + (out_row * BLOCKS + block) * D + lane * per_thread;
    for (int i = 0; i < per_thread; i++) {
        op[i] = static_cast<T>(o[i]);
    }
"""

_VECTOR_ATTENTION_PASS2 = """
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int per_thread = D / BD;
    typedef float U;
    thread U o[per_thread] = {0};
    threadgroup U outputs[BN * BD];

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int out_row = threadgroup_position_in_grid.x * threadgroups_per_grid.y + threadgroup_position_in_grid.y;
    const device T* pp = partials + out_row * BLOCKS * D + simd_gid * D + lane * per_thread;
    const device float* sp = sums + out_row * BLOCKS;
    const device float* mp = maxs + out_row * BLOCKS;

    U sum_exp_score = 0.0;
    U max_score = -metal::numeric_limits<U>::max();
    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, mp[lane + BN * b]);
    }
    max_score = simd_max(max_score);
    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = metal::fast::exp(mp[lane + BN * b] - max_score);
        sum_exp_score += factor * sp[lane + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);
    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = metal::fast::exp(mp[simd_gid] - max_score);
        for (int i = 0; i < per_thread; i++) {
            o[i] += factor * static_cast<U>(pp[i]);
        }
        mp += BN;
        sp += BN;
        pp += BN * D;
    }
    for (int i = 0; i < per_thread; i++) {
        outputs[lane * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + lane]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        device T* op = out + out_row * D + simd_gid * per_thread;
        for (int i = 0; i < per_thread; i++) {
            op[i] = static_cast<T>(o[i]);
        }
    }
"""


@functools.cache
def _vector_attention_kernels():
    try:
        if not mx.metal.is_available():
            return None
        return (
            mx.fast.metal_kernel(name = "unsloth_vector_attention_pass1",
                                 input_names = ["queries", "keys", "values", "scale"],
                                 output_names = ["partials", "sums", "maxs"],
                                 source = _vector_attention_source(), ensure_row_contiguous = False),
            mx.fast.metal_kernel(name = "unsloth_vector_attention_pass2",
                                 input_names = ["partials", "sums", "maxs"], output_names = ["out"],
                                 source = _VECTOR_ATTENTION_PASS2),
        )
    except (AttributeError, TypeError):
        return None


def _vector_attention_source():
    # Specialize unit feature strides while keeping row/head pitches dynamic.
    contiguous = _VECTOR_ATTENTION_PASS1
    for name in ("queries", "keys", "values"):
        contiguous = contiguous.replace(f" * {name}_strides[3]", "")
    return ("if (queries_strides[3] == 1 && keys_strides[3] == 1 && values_strides[3] == 1) {\n"
            + contiguous + "\n} else {\n" + _VECTOR_ATTENTION_PASS1 + "\n}")


@functools.cache
def _gpu_class():
    info = mx.device_info()
    return str(info.get("architecture", ""))[-1:]


@functools.cache
def _gpu_generation():
    info = mx.device_info()
    match = re.match(r"applegpu_g(\d+)", str(info.get("architecture", "")))
    return int(match.group(1)) if match else 0


def _launch_simds(dtype = mx.bfloat16):
    # Before M3 (no dynamic caching), this kernel's pipeline allows 768 threads per threadgroup in BF16 and 576 in F16.
    if _gpu_generation() >= 15:
        return 32
    return 24 if dtype == mx.bfloat16 else 18


def _vector_blocks(simds, keys):
    """The key-interleave count MLX 0.32.3's sdpa_vector_2pass picks for this launch."""
    forced = attention.mlx_setting("MLX_SDPA_BLOCKS", 0)
    if forced > 0:
        return (forced + 31) // 32 * 32
    gpu = _gpu_class()
    if gpu == "s":
        if keys > 1024 and simds > 4:
            return 128 if keys <= 8192 else 256 if keys <= 32768 else 512 if keys <= 65536 else 1024
        return 64
    if gpu == "d":
        if simds <= 2 and keys > 8192:
            return 256
        if simds >= 6 and keys >= 16384:
            return 512 if keys < 65536 else 1024
        return 128
    return 64 if simds >= 4 else 32


def _vector_attention(queries, keys, values, scale, blocks):
    pass1, pass2 = _vector_attention_kernels()
    batch, heads, rows, dim = queries.shape
    kv_heads = keys.shape[1]
    gqa, partial_rows = heads // kv_heads, batch * heads * rows * blocks
    partials, sums, maxs = pass1(
        inputs = [queries, keys, values, mx.array(scale, mx.float32)],
        template = [("T", queries.dtype), ("D", dim), ("BLOCKS", blocks)],
        grid = (32 * kv_heads, gqa * batch, rows * blocks), threadgroup = (32, gqa, rows),
        output_shapes = [(partial_rows, dim), (partial_rows,), (partial_rows,)],
        output_dtypes = [queries.dtype, mx.float32, mx.float32])
    return pass2(inputs = [partials, sums, maxs], template = [("T", queries.dtype), ("D", dim), ("BLOCKS", blocks)],
                 grid = (1024 * batch * heads, rows, 1), threadgroup = (1024, 1, 1),
                 output_shapes = [queries.shape], output_dtypes = [queries.dtype])[0]


def _decode_attention(queries, keys, values, scale):
    """Each row as a decode step attends it; at head dim 512 MLX puts a lone query on its vector kernel for
    GQA 8 only, so GQA-4 heads are paired up first and that row is MLX's vector kernel rather than decode."""
    _, heads, rows, dim = queries.shape
    kv_heads = keys.shape[1]
    repeat = 8 // (heads // kv_heads)
    outs = []
    for row in range(rows):
        query = queries[:, :, row : row + 1].reshape(1, kv_heads, -1, 1, dim)
        query = mx.concatenate([query] * repeat, axis = 2).reshape(1, -1, 1, dim)
        end = keys.shape[2] - rows + row + 1
        out = mx.fast.scaled_dot_product_attention(query, keys[..., :end, :], values[..., :end, :], scale = scale)
        outs.append(out.reshape(1, kv_heads, repeat, -1, 1, dim)[:, :, 0].reshape(1, heads, 1, dim))
    return mx.concatenate(outs, axis = 2)


# Query heads per KV head served by default: at 8 (E2B, 26B-A4B, 31B) MLX decodes a lone query on the same
# vector kernel, so each verify row is the attention a decode step computes. At 4 (E4B) decode stays unfused
# and the kernel only changes rounding, so it waits for Fast Verify. At 16 (12B) the
# unfused attention is already as fast.
_VERIFY_ATTENTION_GQA = (8,)
_VERIFY_ATTENTION_OPT_IN_GQA = (4,)
_VERIFY_ATTENTION_DIM = 512
_VERIFY_ATTENTION_ROWS = 8
_VERIFY_ATTENTION_LOCK = RLock()
_VERIFY_ATTENTION_VERDICTS = {}


def _verify_attention_serves(gqa, fast_verify):
    return gqa in _VERIFY_ATTENTION_GQA or (gqa in _VERIFY_ATTENTION_OPT_IN_GQA and fast_verify)


def _two_pass_keys(keys):
    # MLX's single-pass vector kernel serves fewer keys and computes them in another order.
    return keys >= (1024 if _gpu_class() in ("s", "d") else 4096)


_WIDE_ATTENTION_LOCK = RLock()
_WIDE_ATTENTION_VERDICTS = {}
_WIDE_ATTENTION_CONTRACT = {
    "mlx_lm.models.base": {"scaled_dot_product_attention": "9b23a7140848b172"},
    "mlx_vlm.models.base": {"scaled_dot_product_attention": ("9b23a7140848b172", "2bc5644af48b66c9",
                                                             "e60b7b1fe5f73af8")},
}


def _wide_head_decode_attention(queries, keys, values, scale, mask):
    # MLX 0.32.5 prefetches four D512 BF16 keys per thread; do not shadow a later tuned dispatch.
    if mx.__version__ != "0.32.5":
        return None
    if not (mask is None or isinstance(mask, str) and mask == "causal"):
        return None
    if not (all(isinstance(x, mx.array) and x.ndim == 4 for x in (queries, keys, values))
            and queries.shape[0] == keys.shape[0] == 1 and keys.shape == values.shape
            and queries.shape[2:] == (1, 512) and keys.shape[3] == 512
            and queries.dtype == keys.dtype == values.dtype == mx.bfloat16
            and keys.shape[1] > 0 and queries.shape[1] == 8 * keys.shape[1]
            and keys.shape[2] >= attention.mlx_setting("MLX_SDPA_D512_MIN_KL", 1024)
            and _two_pass_keys(keys.shape[2]) and _vector_attention_kernels() is not None):
        return None
    blocks = _vector_blocks(8, keys.shape[2])
    key = (queries.shape[1], blocks, mx.fast.scaled_dot_product_attention)
    verdict = _WIDE_ATTENTION_VERDICTS.get(key)
    if verdict is False:
        return None
    out = _vector_attention(queries, keys, values, scale, blocks)
    if verdict is None:
        with _WIDE_ATTENTION_LOCK:
            _staged_ready()
            try:
                native = mx.fast.scaled_dot_product_attention(queries, keys, values, scale = scale, mask = mask)
                verdict = _settled(mx.array_equal(out.view(mx.uint16), native.view(mx.uint16)).item())
            except (RuntimeError, ValueError) as error:
                _unless_failed_buffer(error)
                return None
            _WIDE_ATTENTION_VERDICTS[key] = verdict
        if not verdict:
            logger.warning("wide-head decode attention differs from MLX for %s; keeping native attention", key)
            return None
    return out


@functools.cache
def _wide_attention_class(base, helper, cache_type):
    # A speculative scope may already own this instance's class.
    original = getattr(base, "_unsloth_verify_attention_native", base)
    call = vars(original).get("__call__")
    if not isinstance(call, FunctionType) or call.__globals__.get("scaled_dot_product_attention") is not helper:
        return None
    namespace = call.__globals__
    path = helper.__module__
    bindings = _resolved_bindings({path: _WIDE_ATTENTION_CONTRACT[path]})
    sdpa = mx.fast.scaled_dot_product_attention

    def attend(queries, keys, values, cache, scale, mask, sinks = None, **kwargs):
        out = None
        if not kwargs and sinks is None and (cache is None or type(cache) is cache_type):
            out = _wide_head_decode_attention(queries, keys, values, scale, mask)
        return helper(queries, keys, values, cache, scale, mask, sinks = sinks, **kwargs) if out is None else out

    native = base.__call__

    def decode_call(self, *args, **kwargs):
        if (not self.training and not getattr(_VERIFY_STATE, "attention", False)
                and namespace.get("scaled_dot_product_attention") is helper and _bindings_intact(bindings)
                and mx.fast.scaled_dot_product_attention is sdpa):
            routed = FunctionType(call.__code__, {**namespace, "scaled_dot_product_attention": attend},
                                  call.__name__, call.__defaults__, call.__closure__)
            routed.__kwdefaults__ = call.__kwdefaults__
            return routed(self, *args, **kwargs)
        return native(self, *args, **kwargs)

    return type(f"_WideAttention{base.__name__}", (base,),
                {"__call__": decode_call, "_unsloth_wide_attention_native": base})


@contextmanager
def fused_decode_attention(model, *, _modules = None):
    """Route MLX 0.32.5's wide BF16 single-token decode attention through the vector kernel after bitwise agreement;
    everything else, training and distributed models stay native."""
    changed = []
    try:
        with _WIDE_ATTENTION_LOCK:
            if mx.__version__ == "0.32.5" and not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None):
                specs = {}
                for path, contract in _WIDE_ATTENTION_CONTRACT.items():
                    bindings = _resolved_bindings({path: contract})
                    cache_type = getattr(sys.modules.get(path.rsplit(".", 1)[0] + ".cache"), "KVCache", None)
                    if bindings and cache_type is not None:
                        specs[bindings[0][2]] = cache_type
                for _, module in _fusion_modules(model, _modules):
                    if not isinstance(module, nn.Module) or module.training:
                        continue
                    base = type(module)
                    if getattr(base, "_unsloth_wide_attention_native", None) is not None:
                        module._unsloth_wide_attention_scopes += 1
                        changed.append(module)
                        continue
                    if getattr(module, "head_dim", None) != 512:
                        continue
                    original = getattr(base, "_unsloth_verify_attention_native", base)
                    call = vars(original).get("__call__")
                    helper = call.__globals__.get("scaled_dot_product_attention") if isinstance(call, FunctionType) else None
                    if not isinstance(helper, FunctionType) or helper not in specs or "scaled_dot_product_attention" not in call.__code__.co_names:
                        continue
                    patched = _wide_attention_class(base, helper, specs[helper])
                    if patched is not None:
                        module.__class__ = patched
                        module._unsloth_wide_attention_scopes = 1
                        changed.append(module)
        yield model
    finally:
        with _WIDE_ATTENTION_LOCK:
            for module in reversed(changed):
                scopes = module.__dict__.get("_unsloth_wide_attention_scopes", 0)
                if scopes > 1:
                    module._unsloth_wide_attention_scopes = scopes - 1
                    continue
                module.__dict__.pop("_unsloth_wide_attention_scopes", None)
                module.__class__ = type(module)._unsloth_wide_attention_native


def _verify_attention(queries, keys, values, cache, scale, mask, kv_cache, fast_verify = False):
    """A verify block's head-dim-512 causal attention on MLX's vector kernel, or None for the native call."""
    if not (isinstance(mask, str) and mask == "causal" and (cache is None or type(cache) is kv_cache)
            and queries.ndim == 4 and queries.shape[0] == 1 and keys.shape == values.shape
            and queries.shape[-1] == keys.shape[-1] == _VERIFY_ATTENTION_DIM
            and queries.dtype in (mx.bfloat16, mx.float16) and queries.dtype == keys.dtype == values.dtype
            and 2 <= queries.shape[2] <= min(_VERIFY_ATTENTION_ROWS, keys.shape[2])
            and keys.shape[1] and queries.shape[1] % keys.shape[1] == 0
            and _verify_attention_serves(queries.shape[1] // keys.shape[1], fast_verify)
            and _two_pass_keys(keys.shape[2] - queries.shape[2] + 1)
            and _vector_attention_kernels() is not None):
        return None
    rows, gqa = queries.shape[2], queries.shape[1] // keys.shape[1]
    step = _launch_simds(queries.dtype) // gqa   # a launch holds gqa * rows simdgroups
    outs = []
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        horizon = keys.shape[2] - rows + stop
        chunk = (queries[:, :, start:stop], keys[..., :horizon, :], values[..., :horizon, :])
        blocks = _vector_blocks(gqa * (stop - start), horizon)
        if _vector_blocks(8, horizon - (stop - start) + 1) != blocks:
            return None   # decode steps on either side of this context interleave their keys differently
        key = (queries.dtype, gqa, stop - start, blocks)
        verdict = _VERIFY_ATTENTION_VERDICTS.get(key)
        if verdict is False:
            return None
        out = _vector_attention(*chunk, scale, blocks)
        if verdict is None:
            with _VERIFY_ATTENTION_LOCK:
                _staged_ready()
                try:
                    verdict = _settled(mx.array_equal(out.view(mx.uint16),
                                                      _decode_attention(*chunk, scale).view(mx.uint16)).item())
                except (RuntimeError, ValueError) as error:
                    _unless_failed_buffer(error)
                    return None   # inside a function transformation, which cannot evaluate; checked later
                _VERIFY_ATTENTION_VERDICTS[key] = verdict
            if not verdict:
                logger.warning("verify attention differs from MLX's decode attention for %s; the native attention "
                               "stays in use there", key)
                return None
        outs.append(out)
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis = 2)


# The gemma4 attention body whose call into mlx-vlm's attention helper the scope reroutes for verify blocks.
_VERIFY_ATTENTION_CONTRACT = {"mlx_vlm.models.gemma4.language": {"Attention.__call__": "7a040b99424f57fd"}}


@functools.cache
def _verify_attention_class(base):
    bindings = _resolved_bindings(_VERIFY_ATTENTION_CONTRACT)
    call = vars(base).get("__call__")
    if bindings is None or not any(target is call for _, _, target in bindings):
        return None
    namespace = call.__globals__
    native, kv_cache = namespace.get("scaled_dot_product_attention"), namespace.get("KVCache")
    if native is None or kv_cache is None:
        return None

    def attention(queries, keys, values, cache, scale, mask, sinks = None):
        out = None if sinks is not None else _verify_attention(queries, keys, values, cache, scale, mask, kv_cache,
                                                               _VERIFY_STATE.attention_fast_verify)
        return native(queries, keys, values, cache = cache, scale = scale, mask = mask) if out is None else out

    routed = FunctionType(call.__code__, {**namespace, "scaled_dot_product_attention": attention},
                          call.__name__, call.__defaults__, call.__closure__)
    routed.__kwdefaults__ = call.__kwdefaults__

    def verify_call(self, *args, **kwargs):
        if (getattr(_VERIFY_STATE, "attention", False) and not self.training
                and namespace.get("scaled_dot_product_attention") is native and _bindings_intact(bindings)):
            _VERIFY_STATE.attention_fast_verify = self.__dict__.get("_unsloth_verify_attention_fast_verify", False)
            return routed(self, *args, **kwargs)
        return call(self, *args, **kwargs)

    return type(f"_VerifyAttention{base.__name__}", (base,),
                {"__call__": verify_call, "_unsloth_verify_attention_native": base})


@contextmanager
def verify_block_attention():
    """Mark the forwards built inside as a speculative verify block for `fused_verify_attention`."""
    outer = getattr(_VERIFY_STATE, "attention", False)
    _VERIFY_STATE.attention = True
    try:
        yield
    finally:
        _VERIFY_STATE.attention = outer


_TREE_HEAD_LAYERS = 1  # layers a sized tree's verify runs over every drafted row while its lattice is read


def _tree_position_ids(depth, offset, positions):
    cached = _VERIFY_STATE.tree_positions
    if cached is not None:
        old_depth, old_offset, old_positions, ids = cached
        if old_depth is depth and old_offset == offset and old_positions is positions:
            return ids
    if positions is None:
        first = mx.full((3, 1, 1), offset, mx.int32)
    else:
        first = positions[..., :1]
    ids = mx.contiguous(first + depth)
    _VERIFY_STATE.tree_positions = (depth, offset, positions, ids)
    return ids


@mx.compile
def _gated_rows(output, gate):
    return output.transpose(0, 2, 1, 3) * mx.sigmoid(gate)


@contextmanager
def tree_verify(block, size = None):
    """While open, the forward built verifies its block as `block`'s tree: each row is its path's one-token decode, or
    to rounding its path's chain verify where no attention holds `row_invariant_attention`.
    Given `size`, of rows in taking order it verifies the first `size()`, asked once its first `_TREE_HEAD_LAYERS` layers
    are submitted over the whole block: the GPU runs those while `size` waits for the lattice instead of idling."""
    outer = getattr(_VERIFY_STATE, "tree", None), getattr(_VERIFY_STATE, "tree_head", None)
    outer_cached = tuple(getattr(_VERIFY_STATE, name, None) for name in ("tree_positions", "tree_mask", "tree_layers"))
    _VERIFY_STATE.tree, _VERIFY_STATE.tree_head = block, None if size is None else [_TREE_HEAD_LAYERS, size]
    _VERIFY_STATE.tree_positions, _VERIFY_STATE.tree_mask, _VERIFY_STATE.tree_layers = None, None, set()
    try:
        yield
    finally:
        _VERIFY_STATE.tree, _VERIFY_STATE.tree_head = outer
        _VERIFY_STATE.tree_positions, _VERIFY_STATE.tree_mask, _VERIFY_STATE.tree_layers = outer_cached


def _tree_head_rows(hidden, cache):
    """`hidden` as a verify layer on `cache` takes it: past a sized tree's first layers, the rows its lattice pays for."""
    head = getattr(_VERIFY_STATE, "tree_head", None)
    if head is None:
        return hidden
    head[0] -= 1
    if head[0] >= 0:
        return hidden
    if head[1] is not None:
        size, head[1] = head[1], None
        _VERIFY_STATE.tree = _VERIFY_STATE.tree.first(size())
    rows = _VERIFY_STATE.tree.depth.size
    speculation = getattr(cache, "_speculation", None)
    if speculation is not None:
        speculation["length"] = rows  # nothing is recorded yet: the cache's window is the narrowed block's
    return hidden if hidden.shape[1] == rows else hidden[:, :rows]


def tree_index_rows(caches) -> list:
    return [x for entry in caches for x in (vars(entry).get("_unsloth_tree_index") or ())]


def tree_commit(transaction, caches, path):
    """Commit block rows `path` (from the anchor) of a tree verify: a prefix as any block's, else their keys and values at the block's front, and each gated delta layer left the path's replay, which the next tree block folds in, reading the rows where they are."""
    blocks = [vars(entry).pop("_unsloth_tree_rows", None) for entry in caches]
    indexed = [vars(entry).pop("_unsloth_tree_index", None) for entry in caches]
    if path == list(range(len(path))):
        transaction.commit([len(path)])
        return
    rows, tapes = mx.array(path, mx.int32), transaction.__dict__.pop("_unsloth_tapes", ())
    windows = [(entry, slot, record[1], record[2]) for entry in caches if getattr(entry, "_speculation", None)
               for slot, record in entry._speculation["records"].items() if record[0] == "window"]
    transaction.abort()
    store = getattr(_VERIFY_STATE, "deferred", None)
    retained, taps = mx.array([len(path)], mx.uint32), {}
    for cache, index, replay, mask, folds, _ in tapes:
        q, k, v, a, b, A_log, dt_bias, entry = replay.args
        path_info = (k, v, a, b, rows)
        if not (folds and _install_deferred_replay(cache, index, replay, retained, mask, None, path_info)):
            if store is not None:
                store.pop(id(cache), None)
            gather = lambda x: mx.take(x, rows, axis = 1)
            path_replay = functools.partial(replay.func, gather(q), gather(k), gather(v), gather(a), gather(b), A_log, dt_bias, entry,
                                            **replay.keywords)
            cache[index] = path_replay(mask = mask)[1]
            cache._unsloth_pending = (cache[index], path_replay, retained)
            cache._unsloth_pending_path = path_info
    for cache, slot, source, width in windows:
        if width not in taps:   # built on the host, once: as arrays per layer they were most of the commit's GPU ops
            order = [*range(width), *(row + width for row in path)][-width:]
            taps[width] = (mx.array(order, mx.int32), [i for i in order if i < width], mx.array([i - width for i in order if i >= width], mx.int32))
        whole, early, late = taps[width]
        if isinstance(source, _GDNConvWindow):   # a path shorter than the window keeps the prefix's last rows
            tail = mx.take(source.current, late, axis = 1)
            cache[slot] = mx.concatenate([source.prefix[:, early[0]:], tail], axis = 1) if early else tail
        else:
            cache[slot] = mx.take(source, whole, axis = 1)
    for entry, block, index in zip(caches, blocks, indexed):
        if block is not None:
            prefix, length = entry.offset, len(path)
            entry.keys[..., prefix : prefix + length, :] = mx.take(block[0], rows, axis = 2)
            entry.values[..., prefix : prefix + length, :] = mx.take(block[1], rows, axis = 2)
            entry.offset = prefix + length
        if index is not None:
            entry.update_indexer(mx.take(index[0], rows, axis = 1), mx.take(index[1], rows, axis = -1))


def _tree_rows_exact(language_model):
    return any(_invariant_attention_held(module) for _, module in language_model.named_modules())


def tree_verify_matches(engine, width = 4) -> bool:
    """Whether, on `engine`'s live caches, a chain-shaped tree verifies as the chain does and a forked tree's rows as their
    paths' chains do: bit for bit under `row_invariant_attention`, else by each row's argmax. Fast Verify's kernels may
    round a row by its place in the block, so there a forked tree's rows are checked on the tree kernels alone, bit for
    bit: its spine as a chain-shaped tree's, and each path's rows unchanged by new tokens off that path. Every verify here
    is undone. Fast Verify also takes the verdict on trees this wide past the QSA indexer's sparse start."""
    pending = engine._rows[0].pending
    tokens = [pending, *((pending + i) % 1000 for i in range(1, width))]
    exact = _tree_rows_exact(engine.lm)
    lanes = not exact and bool(getattr(engine.lm, "_unsloth_lane_verify_scopes", 0)) and not engine.lm.training
    if not exact:
        _qsa_tree_admit(engine.lm, getattr(engine, "_cache", ()), width)

    def verify(rows, block = None):
        with mx.stream(engine._stream), tree_verify(block) if block is not None else nullcontext():
            logits, _, transaction = engine._verify(mx.array([rows], mx.int32))
        try:
            mx.eval(logits)
        finally:
            transaction.abort()
        return logits[0]

    def same(x, y):
        if x.shape != y.shape or x.dtype != y.dtype:
            return False
        if exact or lanes:
            return mx.array_equal(x.view(mx.uint8), y.view(mx.uint8)).item()
        return mx.array_equal(mx.argmax(x, axis = -1), mx.argmax(y, axis = -1)).item()
    rows, path = _gdn_chain_path(width)
    none = mx.full((width,), -1, mx.int32)
    chain = TreeBlock(rows, path, none, none)
    split = width // 2 + 1
    paths = [list(range(i + 1)) if i < split else [0, *range(split, i + 1)] for i in range(width)]
    forked = TreeBlock(mx.array([len(p) - 1 for p in paths], mx.int32), mx.array([p + [0] * (width - len(p)) for p in paths], mx.int32),
                       mx.where(rows == 0, 0, none), mx.where(rows == split, 0, none))
    try:
        if lanes:
            spine, branch = mx.array(paths[split - 1]), mx.array(paths[-1])
            off = lambda kept: [t if i in kept else (t + 1) % 1000 for i, t in enumerate(tokens)]

            def blocks():
                return (verify(tokens, chain), verify(tokens, forked), verify(off(paths[split - 1]), forked),
                        verify(off(paths[-1]), forked))
            verify(tokens)   # settles the fused block a tree's rows take
            work = first_use_work()
            chained, tree, on_spine, on_branch = blocks()
            if first_use_work() != work:
                chained, tree, on_spine, on_branch = blocks()
            return (same(tree[:split], chained[:split]) and same(tree[spine], on_spine[spine])
                    and same(tree[branch], on_branch[branch]))
        work = first_use_work()
        straight = verify(tokens)
        if first_use_work() != work:
            straight = verify(tokens)
        if not same(straight, verify(tokens, chain)):
            return False
        tree = verify(tokens, forked)
        if not same(tree[:split], straight[:split]):
            return False
        branch = [pending, *tokens[split:], *tokens[1:split]]
        if width == 4 and width <= _LANE_LOW_ROWS:
            branch.pop()  # Preserve the short fork's three-row reference.
        return same(tree[split:], verify(branch)[1:1 + width - split])
    except (RuntimeError, ValueError) as error:
        _unless_failed_buffer(error)
        return False


@contextmanager
def fused_verify_attention(model, *, _modules = None):
    """Run Gemma 4's head-dim-512 attention for a speculative verify block on MLX's vector kernel.

    MLX 0.32.3 sends 2 to 8 query rows at head dim 512 to an unfused attention whose cost dwarfs a decode
    step's at long context. Inside `verify_block_attention`, an eligible single-sequence causal block with 8
    query heads per KV head runs on a copy of MLX's own two-pass vector kernel instead, once its first launch
    of that shape matched, row by row and bit for bit, the attention a decode step computes; 4 query heads per
    KV head join under Fast Verify. Other calls, training and distributed models keep the
    native attention. Instance classes are restored when the context exits.
    """
    changed = []
    try:
        with _VERIFY_ATTENTION_LOCK:
            if (not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None)
                    and _vector_attention_kernels() is not None):
                for _, module in _fusion_modules(model, _modules):
                    # Type before `training`: named_modules() may yield plain stand-ins.
                    if not isinstance(module, dict) or module.training:
                        continue
                    base = type(module)
                    if getattr(base, "_unsloth_verify_attention_native", None) is not None:
                        if module.__dict__.get("_unsloth_verify_attention_scopes", 0):
                            module._unsloth_verify_attention_scopes += 1
                            changed.append(module)
                        continue
                    if getattr(module, "head_dim", None) != _VERIFY_ATTENTION_DIM:
                        continue
                    patched = _verify_attention_class(base)
                    if patched is not None:
                        module.__class__ = patched
                        module._unsloth_verify_attention_scopes = 1
                        module._unsloth_verify_attention_fast_verify = _fast_verify_held(model)
                        changed.append(module)
        yield model
    finally:
        with _VERIFY_ATTENTION_LOCK:
            for module in reversed(changed):
                scopes = module.__dict__.get("_unsloth_verify_attention_scopes", 0)
                if scopes > 1:
                    module._unsloth_verify_attention_scopes = scopes - 1
                    continue
                module.__dict__.pop("_unsloth_verify_attention_scopes", None)
                module.__dict__.pop("_unsloth_verify_attention_fast_verify", None)
                native = getattr(type(module), "_unsloth_verify_attention_native", None)
                if native is not None:
                    module.__class__ = native


# Admitted selection layouts reuse this pinned body's query, pooling and float32 scores.
_QSA_SELECT_CONTRACT = {
    "mlx_vlm.models.qwen4_exp.language": {"Qwen4ExpQSAIndexer.select_from_projected": "379bb821075d65a8"},
}
_QSA_LOCK = RLock()
_QSA_SCOPES = {}
_QSA_VERDICTS = {}


@functools.cache
def _qsa_direct_selection(native):
    tree = copy.deepcopy(_function_ast(native))
    scores = [i for i, node in enumerate(tree.body) if isinstance(node, ast.Assign)
              and isinstance(node.value, ast.BinOp) and isinstance(node.value.op, ast.MatMult)]
    counts = [copy.deepcopy(node) for node in tree.body if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Name) and target.id in ("query_ends", "visible_counts", "complete_counts")
                      for target in node.targets)]
    if len(scores) != 1 or len(counts) != 3 or not isinstance(tree.body[-1], ast.Return):
        return None
    branch = ast.parse("if zero_padding and cache is not None and self.block_topk > 0 "
                       "and pooled_keys.shape[2] > self.block_topk: pass").body[0]
    branch.body = [*counts, *ast.parse("selected_blocks = _unsloth_qsa_attention.select_blocks("
                                     "scores, complete_counts, self.block_topk, self.head_dim)").body,
                   copy.deepcopy(tree.body[-1])]
    tree.body.insert(scores[0] + 1, branch)
    function = _function_from_ast(native, tree)
    namespace = {**native.__globals__, "_unsloth_qsa_attention": attention}
    routed = FunctionType(function.__code__, namespace, function.__name__, native.__defaults__, native.__closure__)
    routed.__kwdefaults__ = native.__kwdefaults__
    bindings = [(native.__globals__, name, native.__globals__[name])
                for name in native.__code__.co_names if name in native.__globals__]
    return routed, bindings


def _qsa_select_route(native, bindings):
    plan = _qsa_direct_selection(native)
    direct_bindings = [*bindings, *plan[1]] if plan is not None else None

    def select_from_projected(self, qk, cache, position_ids):
        if cache is None or qk.shape[1] == 1:  # a rollback trims only a multi-row block
            return select(self, qk, cache, position_ids)
        blocks, ratio = getattr(cache, "index_block_keys", None), getattr(cache, "index_block_ratio", None)
        selection = select(self, qk, cache, position_ids)
        _note_pooled_prefix(self, cache, qk.shape[0], blocks, ratio)
        return selection

    def select(self, qk, cache, position_ids):
        if plan is not None:
            if self.training or not _bindings_intact(direct_bindings):
                return native(self, qk, cache, position_ids)
            verdict = _QSA_VERDICTS.get((self.n_heads, self.head_dim, self.block_topk, qk.shape[1] == 1))
            if verdict is not None:
                return plan[0](self, qk, cache, position_ids) if verdict else native(self, qk, cache, position_ids)
        past = cache.offset if cache is not None else 0
        selection = native(self, qk, cache, position_ids)
        pooled = getattr(cache, "index_block_keys", None)
        # The native top-k is still lazy; once the picks replace it, it is never evaluated.
        # The kernel needs a positive budget: a config whose indexer budget is under one block leaves it at 0.
        if (selection is None or not selection.zero_padding or not isinstance(pooled, mx.array) or self.block_topk < 1
                or pooled.shape[2] <= self.block_topk or self.training or not _bindings_intact(bindings)):
            return selection
        batch, rows, _ = qk.shape
        if position_ids is None:
            position_ids = self._default_position_ids(batch, past, rows)
        query = qk.reshape(batch, rows, self.n_heads + self.kv_heads, self.head_dim)[:, :, : self.n_heads]
        query = self._apply_rope(self.q_layernorm(query).transpose(0, 2, 1, 3), position_ids)
        scores = query.astype(mx.float32) @ pooled.astype(mx.float32).transpose(0, 1, 3, 2)
        picks = attention.select_blocks(scores, selection.complete_counts, self.block_topk, self.head_dim)
        key = (self.n_heads, self.head_dim, self.block_topk, rows == 1)
        verdict = _QSA_VERDICTS.get(key)
        if verdict is None:
            _staged_ready()
            try:
                verdict = _settled(bool(mx.array_equal(mx.sort(selection.selected_blocks, axis = -1), picks).item()))
            except (RuntimeError, ValueError) as error:
                _unless_failed_buffer(error)
                return selection  # inside a function transformation, which cannot evaluate; checked later
            _QSA_VERDICTS[key] = verdict
            if not verdict:
                logger.warning("the QSA block selection kernel picked other blocks than argpartition for %d "
                               "indexer heads of width %d and top-%d; the native selection stays in use", *key[:3])
        if verdict:
            selection.selected_blocks = picks
        return selection

    select_from_projected._unsloth_exact_route_of = native
    return select_from_projected


_QSA_DECODE_CONTRACT = {
    "mlx_vlm.models.qwen4_exp.qsa_kernel": {
        "qsa_sparse_attention": "fba8493893421648",
        "select_qsa_execution_plan": "73a34b78cc396c32",
        "_qsa_sparse_attention_kernel": None,
        "_qsa_sparse_attention_kernel.__wrapped__": "52e130d59444ce3e",
        "_qsa_sparse_attention_scalars": None,
        "_qsa_sparse_attention_scalars.__wrapped__": "ea56a58fb11effad",
        "_QSA_SPARSE_ATTENTION_SOURCE": None,
    },
}
_QSA_DECODE_SOURCE = "15388c560af7468e7c3c9641bdb454ec4991167b94496fec24a7d0685e3292aa"


def _qsa_strided_source(source):
    if (mx.__version__ != "0.32.5" or not mx.metal.is_available()
            or hashlib.sha256(source.encode()).hexdigest() != _QSA_DECODE_SOURCE):
        return None
    # Keep native arithmetic and geometry; only K/V integer addresses change. Feature views read their strides too.
    for name, pointer in (("keys", "kptr"), ("values", "vptr")):
        pattern = (rf"{name} \+ \(\(\(batch_idx \* NUM_KV_HEADS \+ kv_head_idx\) \* key_length \+"
                   rf"\s*(key_pos|tail_pos)\) \* D_SIZE\) \+\s*int\(simd_lid\) \* (qk_per_thread|v_per_thread)")
        source, count = re.subn(pattern, rf"{name} + (batch_idx * {name}_strides[0] + kv_head_idx * {name}_strides[1]"
                               rf" + \1 * {name}_strides[2]) + int(simd_lid) * \2 * {name}_strides[3]", source)
        if count != 2:
            return None
        source = source.replace(f"{pointer}[j]", f"{pointer}[j * {name}_strides[3]]")
    contiguous = source
    for name in ("keys", "values"):
        contiguous = contiguous.replace(f" * {name}_strides[3]", "")
    return "if (keys_strides[3] == 1 && values_strides[3] == 1) {\n" + contiguous + "\n} else {\n" + source + "\n}"


_QSA_KERNEL_INPUTS = ["queries", "keys", "values", "block_indices", "query_ends", "scale", "k_size"]


def _qsa_metal_kernel(name, source, inputs):
    try:
        return mx.fast.metal_kernel(
            name = name, input_names = inputs, output_names = ["out"],
            header = "#include <metal_simdgroup>\nusing namespace metal;\n", source = source, ensure_row_contiguous = False)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None


@functools.cache
def _qsa_decode_kernel(source):
    source = _qsa_strided_source(source)
    return None if source is None else _qsa_metal_kernel("unsloth_qsa_decode_strides", source, _QSA_KERNEL_INPUTS)


@functools.cache
def _qsa_tree_kernel(source):
    """The strided kernel reading each tree row's keys at or past `tree_past` from its path's block rows (`tree_rows`, one
    row of `Q_LEN` per query row)."""
    source = _qsa_strided_source(source)
    if source is None:
        return None
    source, count = re.subn(r"\b(key_pos|tail_pos) \* (keys|values)_strides\[2\]",
                            r"(\1 < past ? \1 : past + tree_rows[query_idx * Q_LEN + \1 - past]) * \2_strides[2]", source)
    if count != 8:
        return None
    return _qsa_metal_kernel("unsloth_qsa_tree", "int past = tree_past[0];\n" + source,
                             [*_QSA_KERNEL_INPUTS, "tree_rows", "tree_past"])


_QSA_KERNELS = "mlx_vlm.models.qwen4_exp.qsa_kernel"
_QSA_TREE_VERDICTS = {}   # (geometry, rows, kernel picks) -> whether sparse tree rows select and attend as their paths' chains
_QSA_TREE_SPLIT = {}   # (geometry, rows) -> whether they attend on `attention.split_attention`


@functools.cache
def _qsa_tree_bindings():
    return _resolved_bindings({**_QSA_SELECT_CONTRACT, **_QSA_DECODE_CONTRACT}, report = False)


def _qsa_tree_routes():
    # The tree kernel is the indexed decode kernel's, so `UNSLOTH_MLX_QSA_DECODE=0` leaves sparse trees to chains too.
    kernels, bindings = sys.modules.get(_QSA_KERNELS), _qsa_tree_bindings()
    if (os.environ.get("UNSLOTH_MLX_QSA_DECODE", "1") == "0" or kernels is None or bindings is None
            or not _bindings_intact(bindings)):
        return None
    return _qsa_tree_kernel(kernels._QSA_SPARSE_ATTENTION_SOURCE)


def _qsa_tree_geometry(attention, dtype):
    indexer = attention.indexer
    return (indexer.n_heads, indexer.kv_heads, indexer.head_dim, indexer.block_topk, indexer.compress_ratio,
            attention.num_attention_heads, attention.num_key_value_heads, attention.head_dim, dtype)


def _qsa_tree_kernel_picks(indexer):
    # The chain's route: the selection kernel only where `fused_qsa_attention` serves it and it matched argpartition.
    return bool(getattr(type(indexer).select_from_projected, "_unsloth_exact_route_of", None) is not None
                and attention._select_kernel() is not None
                and _QSA_VERDICTS.get((indexer.n_heads, indexer.head_dim, indexer.block_topk, False)))


def _qsa_tree_pick_routes():
    return ((False, True) if os.environ.get("UNSLOTH_MLX_QSA_SELECT", "1") != "0" and attention._select_kernel() is not None
            else (False,))


def _qsa_pool(indexer, raw, positions, dtype):
    # The pinned select's block summary: fp32 mean of the block's raw keys, normed, rotated at its first token.
    pooled = indexer.k_layernorm(mx.mean(raw.astype(mx.float32), axis = 2).astype(dtype))
    return indexer._apply_rope(mx.expand_dims(pooled, axis = 1), positions)


# `_qsa_tree_select`'s query heads and path blocks, a simdgroup per (row, head or block). Bitwise only where the sums take
# MLX's order: a norm's as one simdgroup's row reduce (width <= 512; a power of two, so contracting `* (1/W) + eps` into
# an fma cannot round), a mean's as the small column reduce (MEAN_Y = min(8, ratio) strided partials folded in order).
_QSA_INDEX_PREP_SOURCE = """
    const uint lane = thread_index_in_simdgroup;
    const int s = threadgroup_position_in_grid.x;
    const int r = threadgroup_position_in_grid.y;
    const int N = keys_shape[1];
    const bool is_q = s < H;
    const int e = s - H;
    constexpr int BLOCKS = W / 128;
    float vals[BLOCKS * 4];
    float total = 0.0f;
    for (int bi = 0; bi < BLOCKS; ++bi) {
        for (int i = 0; i < 4; ++i) {
            const int d = bi * 128 + int(lane) * 4 + i;
            float v;
            if (is_q) {
                v = float(qk[(r * (H + 1) + s) * W + d]);
            } else {
                const int block = (r * EXTRA + e) * RATIO;
                float sum = 0.0f;
                for (int y = 0; y < MEAN_Y; ++y) {
                    float part = 0.0f;
                    for (int j = y; j < RATIO; j += MEAN_Y) part = float(keys[gather[block + j] * W + d]) + part;
                    sum = y == 0 ? part : part + sum;
                }
                v = float(T(sum * (1.0f / float(RATIO))));
            }
            vals[bi * 4 + i] = v;
            total = (v * v) + total;
        }
    }
    total = simd_sum(total);
    const float inv = metal::precise::rsqrt(total * (1.0f / float(W)) + eps[0]);
    const device WT* w = is_q ? q_w : k_w;
    constexpr int HALF = ROT / 2;
    threadgroup T rot_buf[ROT];
    device float* out = is_q ? query + (s * ROWS + r) * W : path + (r * EXTRA + e) * W;
    for (int bi = 0; bi < BLOCKS; ++bi) {
        for (int i = 0; i < 4; ++i) {
            const int d = bi * 128 + int(lane) * 4 + i;
            const T n = T((vals[bi * 4 + i] * inv) * (1.0f + float(w[d])));
            if (d < ROT) rot_buf[d] = n;
            else out[d] = float(n);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const int token = is_q ? 0 : gather[(r * EXTRA + e) * RATIO];
    for (int slot = int(lane); slot < HALF; slot += 32) {
        const int axis = POS3 ? int(selector[slot]) : 0;
        const float p = is_q ? float(qpos[axis * ROWS + r]) : float(kpos[axis * N + token]);
        const float theta = p * float(inv_freq[slot]);
        const float c = metal::cos(theta);
        const float sn = metal::sin(theta);
        const float x0 = float(rot_buf[slot]);
        const float x1 = float(rot_buf[slot + HALF]);
        out[slot] = float(T(x0 * c - x1 * sn));
        out[slot + HALF] = float(T(x1 * c + x0 * sn));
    }
"""
_QSA_INDEX_PREP_VERDICTS = {}
_QSA_NO_GATHER = mx.zeros((1, 1), mx.int32)


def _qsa_tree_fused():
    return os.environ.get("UNSLOTH_MLX_QSA_TREE_FUSED", "1") != "0"


@functools.cache
def _qsa_index_prep_kernel():
    try:
        return mx.metal.is_available() and mx.fast.metal_kernel(
            name = "unsloth_qsa_index_prep",
            input_names = ["qk", "keys", "gather", "q_w", "k_w", "eps", "qpos", "kpos", "inv_freq", "selector"],
            output_names = ["query", "path"], compile_options = {"math_mode": "safe"},
            source = _QSA_INDEX_PREP_SOURCE) or None
    except (AttributeError, TypeError):
        return None


def _qsa_index_prep(indexer, qk, keys, ids, positions, gather, extra):
    """`_qsa_tree_select`'s fp32 query heads and path blocks from one launch, where their first use matched its ops
    bit for bit; None where it does not serve."""
    ratio, heads, width, rows = indexer.compress_ratio, indexer.n_heads, indexer.head_dim, qk.shape[1]
    rotary, q_norm, k_norm = indexer.rotary_emb, indexer.q_layernorm, indexer.k_layernorm
    language = sys.modules.get(_QSA_LANGUAGE)
    pos3 = positions.ndim == 3
    if (_qsa_index_prep_kernel() is None or mx.default_device() != mx.gpu or language is None or indexer.kv_heads != 1
            or width not in (128, 256, 512) or not 1 < ratio < 32 or qk.dtype not in (mx.bfloat16, mx.float16)
            or keys.dtype != qk.dtype or keys.ndim != 3 or keys.shape[0] != 1 or qk.shape[0] != 1
            or any(type(norm) is not language.Qwen4ExpRMSNorm or "__call__" in vars(norm) or norm.group_size is not None
                   or norm.weight.shape != (width,) for norm in (q_norm, k_norm)) or q_norm.eps != k_norm.eps
            or q_norm.weight.dtype != k_norm.weight.dtype or "_apply_rope" in vars(indexer)
            or type(indexer)._apply_rope is not language.Qwen4ExpQSAIndexer._apply_rope
            or type(rotary).apply_rotary is not getattr(sys.modules.get("mlx_vlm.models.rope_utils"), "MRoPERotaryEmbedding", None).apply_rotary
            or not _class_methods(type(rotary)).isdisjoint(vars(rotary))
            or not getattr(rotary, "fused_apply", False) or getattr(rotary, "pairing", None) != "half_split"
            or getattr(rotary, "attention_scaling", 1.0) != 1.0 or rotary.position_selector is None
            or not (0 < rotary.dim <= width and rotary.dim % 2 == 0) or rotary.inv_freq.shape != (rotary.dim // 2,)
            or positions.shape != ((3, 1, rows) if pos3 else (1, rows)) or ids.ndim != positions.ndim):
        return None
    key = (heads, width, ratio, extra > 0, rotary.dim, qk.dtype, q_norm.weight.dtype, q_norm.eps, pos3, ids.dtype,
           positions.dtype, gather is None or gather.dtype)
    verdict = _QSA_INDEX_PREP_VERDICTS.get(key)
    if verdict is False:
        return None
    query, path = _qsa_index_prep_kernel()(
        inputs = [qk.reshape(rows, (heads + 1) * width), keys, _QSA_NO_GATHER if gather is None else gather,
                  q_norm.weight, k_norm.weight, _prep_qk_eps(q_norm.eps), positions, ids, rotary.inv_freq,
                  rotary.position_selector],
        template = [("T", qk.dtype), ("WT", q_norm.weight.dtype), ("H", heads), ("W", width), ("RATIO", ratio),
                    ("MEAN_Y", min(8, ratio)), ("EXTRA", extra), ("ROWS", rows), ("ROT", rotary.dim), ("POS3", pos3)],
        grid = (32 * (heads + extra), rows, 1), threadgroup = (32, 1, 1),
        output_shapes = [(1, heads, rows, width), (rows, 1, max(extra, 1), width)], output_dtypes = [mx.float32] * 2)
    path = path if extra else None
    if verdict is None:
        q_ref = indexer._apply_rope(q_norm(qk.reshape(1, rows, heads + 1, width)[:, :, :heads]).transpose(0, 2, 1, 3),
                                    positions).astype(mx.float32)
        refs = [(q_ref, query)]
        if extra:
            starts = mx.take(ids, gather[:, ::ratio], axis = -1)
            p_ref = _qsa_pool(indexer, mx.take(keys[0], gather.reshape(-1), axis = 0).reshape(rows, extra, ratio, width),
                              starts[0] if ids.ndim == 2 else starts[:, 0], keys.dtype).astype(mx.float32)
            refs.append((p_ref, path))
        _staged_ready()
        try:
            verdict = _settled(all(a.shape == b.shape and mx.array_equal(a.view(mx.uint32), b.view(mx.uint32)).item()
                                   for a, b in refs))
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            return None
        _QSA_INDEX_PREP_VERDICTS[key] = verdict
        if not verdict:
            logger.warning("the fused QSA indexer prep differs from its ops for %s; its ops stay in use", key)
            return None
    return query, path


def _qsa_tree_select(indexer, qk, cache, positions, tree, kernel = None):
    """Each tree row's QSA picks over the committed prefix's pooled blocks, which the cache keeps as the pinned select
    keeps them, and the blocks its own path completes from committed and path keys, which it never keeps."""
    ratio, heads, width, past, rows = indexer.compress_ratio, indexer.n_heads, indexer.head_dim, cache.offset, qk.shape[1]
    projected, qk = qk, qk.reshape(1, rows, heads + indexer.kv_heads, width)
    keys, ids = cache.update_indexer(qk[:, :, heads:].squeeze(2), positions)
    shared, blocks, kept = past // ratio, cache.index_block_keys, cache.index_block_ratio
    first = (blocks.shape[2] if isinstance(blocks, mx.array) and blocks.ndim == 4 and blocks.shape[:2] == (1, 1)
             and blocks.shape[-1] == width and blocks.shape[2] <= shared and kept == ratio else 0)
    if shared > first:   # complete prefix blocks no select pooled yet, as after a commit completed one
        fresh = _qsa_pool(indexer, keys[:, first * ratio : shared * ratio].reshape(1, shared - first, ratio, width),
                          ids[..., mx.arange(first, shared) * ratio], keys.dtype)
        blocks = mx.concatenate([blocks, fresh], axis = 2) if first else fresh
    cache.index_block_keys, cache.index_block_ratio = blocks, ratio
    fused = _qsa_tree_fused()
    meta = _qsa_tree_meta(tree, past, rows, ratio)
    extra = 0 if meta.gather is None else meta.gather.shape[1] // ratio
    prepared = _qsa_index_prep(indexer, projected, keys, ids, positions, meta.gather, extra) if fused else None
    if prepared is None:
        query = indexer._apply_rope(indexer.q_layernorm(qk[:, :, :heads]).transpose(0, 2, 1, 3), positions).astype(mx.float32)
        if extra:
            starts = mx.take(ids, meta.gather[:, ::ratio], axis = -1)
            path = _qsa_pool(indexer, mx.take(keys[0], meta.gather.reshape(-1), axis = 0).reshape(rows, extra, ratio, width),
                             starts[0] if ids.ndim == 2 else starts[:, 0], keys.dtype).astype(mx.float32)
    else:
        query, path = prepared
    scores, own = query @ blocks.astype(mx.float32).transpose(0, 1, 3, 2), None
    if extra:
        own = query.transpose(2, 1, 0, 3) @ path.transpose(0, 1, 3, 2)
    complete, topk = meta.complete, indexer.block_topk
    kernel = _qsa_tree_kernel_picks(indexer) if kernel is None else kernel
    if extra and not (fused and kernel):
        scores, own = mx.concatenate([scores, own.transpose(2, 1, 0, 3)], axis = -1), None
    if kernel:
        picks = attention.select_blocks(scores, complete, topk, width, own)   # ascending
    else:
        scores = mx.sum(mx.maximum(scores, 0), axis = 1) / math.sqrt(width)
        scores = mx.where(mx.arange(scores.shape[-1])[None, None] < complete[..., None], scores, -mx.inf)
        picks = mx.argpartition(scores, kth = -topk, axis = -1)[..., -topk:].astype(mx.int32)
        picks = mx.sort(mx.where(picks < complete[..., None], picks, -1), axis = -1)
    return SimpleNamespace(selected_blocks = picks, query_ends = meta.ends, rows = meta.table, past = meta.past, block_size = ratio)


def _qsa_tree_meta(tree, past, rows, ratio):
    """A tree's path metadata at `past`, built once for the QSA layers of one verify."""
    held = getattr(_VERIFY_STATE, "qsa_tree_meta", None)
    if held is not None and held[0] is tree and held[1] == (past, rows, ratio):
        return held[2]
    shared = past // ratio
    extra = (past + rows) // ratio - shared   # blocks a path of up to `rows` tokens completes; `complete` masks each row's
    gather = None
    if extra:
        # Each such block's tokens: committed below `past`, past it the row's own path row at that depth.
        tokens = shared * ratio + mx.arange(extra * ratio)
        depth = mx.minimum(mx.maximum(tokens - past, 0)[None], tree.depth[:, None])
        gather = mx.where(tokens[None] < past, tokens[None], past + mx.take_along_axis(tree.path, depth, axis = 1))
    ends = (past + tree.depth + 1)[None]
    # One specialization per width: a narrowed tree keeps its offered tree's path columns, none past its own depth.
    table = tree.path[:, :rows].astype(mx.int32)
    if table.shape[1] < rows:
        table = mx.pad(table, [(0, 0), (0, rows - table.shape[1])])
    meta = SimpleNamespace(gather = gather, ends = ends, complete = ends // ratio, table = mx.contiguous(table),
                           past = mx.array([past], mx.int32))
    _VERIFY_STATE.qsa_tree_meta = (tree, (past, rows, ratio), meta)   # holding `tree` keeps its identity unique
    return meta


def _qsa_tree_attention(queries, keys, values, scale, selection):
    """Each tree row's indexed QSA attention, as its path's chain row attends with the same picks: bit for bit on mlx-vlm's
    kernel, or to rounding on the split kernel where admitted."""
    kernels, ratio = sys.modules[_QSA_KERNELS], selection.block_size
    batch, heads, rows, dim = queries.shape
    topk = selection.selected_blocks.shape[-1]
    if getattr(selection, "split", False):
        return attention.split_attention(queries, keys, values, selection.selected_blocks, selection.query_ends, scale,
                                         selection.rows, selection.past, ascending = True)
    return _qsa_tree_kernel(kernels._QSA_SPARSE_ATTENTION_SOURCE)(
        inputs = [mx.contiguous(queries), keys, values, mx.contiguous(selection.selected_blocks),
                  mx.contiguous(selection.query_ends.astype(mx.int32)),
                  *kernels._qsa_sparse_attention_scalars(float(scale), int(keys.shape[2])), selection.rows, selection.past],
        template = [("T", queries.dtype), ("D_SIZE", dim), ("Q_LEN", rows), ("NUM_Q_HEADS", heads),
                    ("NUM_KV_HEADS", keys.shape[1]), ("GQA_FACTOR", heads // keys.shape[1]), ("BLOCK_SIZE", ratio),
                    ("TOPK_BLOCKS", topk), ("SELECTED_LENGTH", topk * ratio)],
        grid = (1024, batch * heads * rows, 1), threadgroup = (1024, 1, 1),
        output_shapes = [queries.shape], output_dtypes = [queries.dtype])[0]


def _qsa_tree_checked(attention, dtype, rows, routes):
    # A forked tree on synthetic keys past the sparse start, its prefix ending inside a block so path blocks mix both:
    # each row's picks on each pick route (ascending, as the kernels read them), and its output, must be its path's chain
    # row's, bit for bit, through mlx-vlm's own select and kernel (not the routes, whose first-use verdicts belong to live
    # inputs). The split kernel's rows must be its own rows on their paths laid out as chains, bit for bit, and fp32
    # attention's to rounding.
    from .attention import _fp32_prefill, rounding_close, split_attention, split_attention_supported
    indexer, language, kernels = attention.indexer, sys.modules[_QSA_LANGUAGE], sys.modules[_QSA_KERNELS]
    select, attend = (_exact_route_native(f) or f for f in (type(indexer).select_from_projected, kernels.qsa_sparse_attention))
    ratio, topk, width = indexer.compress_ratio, indexer.block_topk, indexer.head_dim
    split = rows // 2 + 1
    paths = [list(range(i + 1)) if i < split else [0, *range(split, i + 1)] for i in range(rows)]
    depths = np.array([len(path) - 1 for path in paths])
    zeros = mx.zeros((rows,), mx.int32)
    tree = TreeBlock(mx.array(depths, mx.int32), mx.array([p + [0] * (rows - len(p)) for p in paths], mx.int32), zeros, zeros)
    rng, key = np.random.default_rng(rows), mx.random.key(rows)
    same = lambda x, y: x.shape == y.shape and mx.array_equal(x.view(mx.uint16), y.view(mx.uint16)).item()
    start, passed, native, split_ok = (topk + 1) * ratio, dict.fromkeys(routes, True), True, None
    # Just past the start a missing path block changes the picks; at twice it about half the blocks lose.
    for past in (start + 2, 2 * start + 1):
        key, *parts = mx.random.split(key, 5)
        prefix = mx.random.normal((1, past, width), key = parts[0]).astype(dtype)
        qk = mx.random.normal((1, rows, (indexer.n_heads + indexer.kv_heads) * width), key = parts[1]).astype(dtype)

        def scratch():
            cache = language.QSAKVCache()
            cache.index_keys, cache.index_position_ids, cache.offset = prefix, mx.arange(past, dtype = mx.int32)[None], past
            return cache
        chains = [select(indexer, qk[:, path], scratch(), (past + mx.arange(len(path), dtype = mx.int32))[None]) for path in paths]
        for route in routes:
            try:
                picked = _qsa_tree_select(indexer, qk, scratch(), past + tree.depth[None], tree, route).selected_blocks
                passed[route] = passed[route] and all(mx.array_equal(mx.sort(chain.selected_blocks[0, -1]), picked[0, row]).item()
                                                      for row, chain in enumerate(chains))
            except (RuntimeError, ValueError) as error:
                _unless_failed_buffer(error)
                passed[route] = False
        heads, kv, dim = attention.num_attention_heads, attention.num_key_value_heads, attention.head_dim
        # The second prefix's scores are peaked, so few keys carry each row.
        queries = mx.random.normal((1, heads, rows, dim), key = parts[2]).astype(dtype) * (1 if past == start + 2 else 8)
        held = mx.random.normal((2, 1, kv, past + rows + ratio, dim), key = parts[3]).astype(dtype)
        keys, values = held[0, :, :, : past + rows], held[1, :, :, : past + rows]   # strided, as a cache's buffer
        # Every block a row's path completes, and prefix blocks to fill the budget.
        complete = (past + depths + 1) // ratio
        picks = np.stack([np.sort(np.concatenate([rng.choice(past // ratio, topk - (n - past // ratio), replace = False),
                                                  np.arange(past // ratio, n)])) for n in complete]).astype(np.int32)
        ends = (past + depths + 1)[None].astype(np.int32)
        selection = SimpleNamespace(selected_blocks = mx.array(picks[None]), query_ends = mx.array(ends), rows = tree.path,
                                    past = mx.array([past], mx.int32), block_size = ratio)
        out, chains = _qsa_tree_attention(queries, keys, values, attention.scale, selection), []
        for row, path in enumerate(paths):
            chain = [mx.concatenate([x[:, :, :past], mx.take(x, past + mx.array(path), axis = 2)], axis = 2) for x in (keys, values)]
            chains.append((queries[:, :, path], *chain, mx.array(picks[path][None]), mx.array(ends[:, path])))
            reference = attend(*chains[-1], scale = attention.scale, block_size = ratio, allow_sparse_decode = True)
            native = native and same(reference[:, :, -1], out[:, :, row])
        split_ok = split_ok is not False and split_attention_supported(queries, keys, values, ratio)
        if split_ok:
            selection.split = True
            try:
                fast = _qsa_tree_attention(queries, keys, values, attention.scale, selection)
                split_ok = all(same(split_attention(*inputs, attention.scale)[:, :, -1], fast[:, :, row])
                               and rounding_close(fast[:, :, row], _fp32_prefill(*inputs, attention.scale)[:, :, -1])
                               for row, inputs in enumerate(chains))
            except (RuntimeError, ValueError) as error:   # a failing split kernel refuses that kernel only
                _unless_failed_buffer(error)
                split_ok = False
    return passed, native, split_ok


def _qsa_tree_admit(language_model, cache, rows):
    """Take the verdict on `rows`-row draft trees past the QSA indexer's sparse start, once per geometry."""
    layers = getattr(getattr(language_model, "model", None), "layers", ())
    for layer, entry in zip(layers, cache):
        attention = getattr(layer, "self_attn", None)
        if getattr(attention, "indexer", None) is None or getattr(entry, "keys", None) is None:
            continue
        geometry = _qsa_tree_geometry(attention, entry.keys.dtype)
        routes = [route for route in _qsa_tree_pick_routes() if (geometry, rows, route) not in _QSA_TREE_VERDICTS]
        if not routes or _qsa_tree_routes() is None:
            continue
        _staged_ready()
        try:
            picks, native, split = _qsa_tree_checked(attention, entry.keys.dtype, rows, routes)
            # Settled once, so a route admitted on the split kernel never serves on a native kernel that failed.
            split = _QSA_TREE_SPLIT.setdefault((geometry, rows), _settled(split))
            verdicts = {route: _settled(verdict and (native or split)) for route, verdict in picks.items()}
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            verdicts = dict.fromkeys(routes, False)
        for route, verdict in verdicts.items():
            _QSA_TREE_VERDICTS[geometry, rows, route] = verdict
            if not verdict:
                logger.warning("QSA draft tree rows past the sparse start differ from their paths' chains for %s; such trees "
                               "verify as chains", (geometry, rows, route))


@functools.cache
def _qsa_decode_compiled(native):
    tree = copy.deepcopy(_function_ast(native))
    tree.body = [statement for statement in tree.body if not (
        isinstance(statement, ast.Assign) and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name) and statement.targets[0].id in ("keys", "values")
        and _source_expression(statement.value) == f"mx.contiguous({statement.targets[0].id})")]
    return _function_from_ast(native, tree)


def _qsa_decode_route(native, bindings, kernel):
    fused = _qsa_decode_compiled(native)   # once: a scope reopens per reply; globals are read at each entry
    fused = FunctionType(fused.__code__, {**native.__globals__, "_qsa_sparse_attention_kernel": lambda *args: kernel},
                         fused.__name__, native.__defaults__)
    fused.__kwdefaults__ = native.__kwdefaults__

    def qsa_sparse_attention(queries, keys, values, block_indices, query_ends, *, scale, block_size,
                             allow_sparse_decode = False, _plan = None):
        from .utils import mlx_training_patches_active
        args = queries, keys, values, block_indices, query_ends
        kwargs = dict(scale = scale, block_size = block_size, allow_sparse_decode = allow_sparse_decode, _plan = _plan)
        reference = lambda: native(*args, **kwargs)
        if (mlx_training_patches_active() or not _bindings_intact(bindings) or not isinstance(queries, mx.array)
                or queries.ndim != 4 or not 1 <= queries.shape[2] <= 8):
            return reference()
        key = ("indexed decode strides", queries.dtype, queries.shape, keys.shape[:2], keys.shape[3], block_size, block_indices.shape)
        return _qwen4_verified(key, lambda: fused(*args, **kwargs), reference, "indexed decode strides")

    qsa_sparse_attention._unsloth_exact_route_of = native
    return qsa_sparse_attention


_QSA_PREFILL_CONTRACT = {
    "mlx_vlm.models.qwen4_exp.language": {"dispatch_qsa_attention": "03585a97b388a06f"},
    "mlx_vlm.models.qwen4_exp.qsa_kernel": {"select_qsa_execution_plan": "73a34b78cc396c32"},
}


def _qsa_prefill_route(native, bindings, plan_of, indexed, supported, attend):
    def dispatch_qsa_attention(queries, keys, values, block_indices, query_ends, *, cache, scale, block_size,
                               causal, mask, mask_factory, allow_sparse_decode = False):
        from .utils import mlx_training_patches_active  # training takes native, the training wrapper once installed
        if (not mlx_training_patches_active() and _bindings_intact(bindings)
                and plan_of(queries, keys, values, block_indices, query_ends, block_size = block_size, causal = causal,
                            allow_sparse_decode = allow_sparse_decode) is indexed
                and supported(queries, keys, block_indices, block_size)):
            return attend(queries, keys, values, block_indices, query_ends, scale)
        return native(queries, keys, values, block_indices, query_ends, cache = cache, scale = scale,
                      block_size = block_size, causal = causal, mask = mask, mask_factory = mask_factory,
                      allow_sparse_decode = allow_sparse_decode)

    return dispatch_qsa_attention


def _qsa_enter(entered, key, contract, owner, name, make_route):
    held = _QSA_SCOPES.get(key)
    if held is None and (bindings := _resolved_bindings(contract)) is not None:
        native = vars(owner)[name]
        route = make_route(native, [b for b in bindings if b[2] is not native])
        setattr(owner, name, route)
        held = _QSA_SCOPES[key] = [0, owner, name, native, route]
    if held is not None:
        held[0] += 1
        entered.append((key, held))


@contextmanager
def _qsa_routes(model, modules, enter):
    entered = []
    try:
        with _QSA_LOCK:
            language = sys.modules.get("mlx_vlm.models.qwen4_exp.language")
            indexer = getattr(language, "Qwen4ExpQSAIndexer", None)
            if (indexer is not None and not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None)
                    and any(isinstance(module, indexer) and not module.training
                            for _, module in _fusion_modules(model, modules))):
                enter(entered, language, indexer)
        yield model
    finally:
        with _QSA_LOCK:
            for key, held in entered:
                held[0] -= 1
                if not held[0]:
                    _, owner, name, native, route = held
                    del _QSA_SCOPES[key]
                    if vars(owner).get(name) is route:
                        setattr(owner, name, native)


def fused_qsa_attention(model, *, _modules = None):
    """Speed up Qwen sparse block selection and exact small-block indexed attention during serialized inference.

    Block selection picks exactly `argpartition`'s blocks from native float32 scores. Indexed attention retains
    native arithmetic while reading K/V cache strides directly. Both routes compare bits at first use per layout.
    Their upstream methods are rebound process-wide while any scope is open. `UNSLOTH_MLX_QSA_SELECT=0` and
    `UNSLOTH_MLX_QSA_DECODE=0` independently disable selection and indexed decode.
    """
    def enter(entered, language, indexer):
        if os.environ.get("UNSLOTH_MLX_QSA_SELECT", "1") != "0" and attention._select_kernel() is not None:
            _qsa_enter(entered, "select", _QSA_SELECT_CONTRACT, indexer, "select_from_projected", _qsa_select_route)
        kernels = sys.modules.get("mlx_vlm.models.qwen4_exp.qsa_kernel")
        source = getattr(kernels, "_QSA_SPARSE_ATTENTION_SOURCE", "")
        if (os.environ.get("UNSLOTH_MLX_QSA_DECODE", "1") != "0" and kernels is not None
                and (kernel := _qsa_decode_kernel(source)) is not None):
            _qsa_enter(entered, "decode", _QSA_DECODE_CONTRACT, kernels, "qsa_sparse_attention",
                       lambda native, bindings: _qsa_decode_route(native, bindings, kernel))

    return _qsa_routes(model, _modules, enter)


def fast_qsa_prefill(model, *, _modules = None):
    """Run mlx-vlm's indexed QSA prefill on the neural accelerators (Qwen3.8 layout), or on GPUs without
    them on simdgroup matrices, once the kernel passes a probe. Not bitwise, as its fp32 sums run in another
    order, but measured no less accurate than stock against fp32 attention. Other calls keep the native
    kernel. `dispatch_qsa_attention` is rebound process-wide while any scope is open.
    `UNSLOTH_MLX_FAST_QSA=0` turns the route off."""
    def enter(entered, language, indexer):
        kernels = sys.modules.get("mlx_vlm.models.qwen4_exp.qsa_kernel")
        if kernels is None or os.environ.get("UNSLOTH_MLX_FAST_QSA", "1") == "0":
            return
        if nax.kernel_probe_passed(attention.PREFILL_PROBE_KEY, attention.__name__, "probe_fast_prefill"):
            supported, attend = attention.fast_prefill_supported, attention.fast_prefill_attention
        elif nax.kernel_probe_passed(attention.SIMD_PREFILL_PROBE_KEY, attention.__name__, "probe_simd_prefill",
                                     mx.metal.is_available):
            supported, attend = attention.simd_prefill_supported, attention.simd_prefill_attention
        else:
            return
        _qsa_enter(entered, "prefill", _QSA_PREFILL_CONTRACT, language, "dispatch_qsa_attention",
                   lambda native, bindings: _qsa_prefill_route(
                       native, bindings, kernels.select_qsa_execution_plan,
                       kernels.QSAExecutionPlan.INDEXED_SPARSE_PREFILL, supported, attend))

    return _qsa_routes(model, _modules, enter)

# mlx-vlm gathers SSD-backed Qwen4-Exp PLE rows by fancy-indexing memory maps: a row on a page that is not in
# core is a serial page fault taken with the GIL held, and even a cached page costs a fault to map. Cold rows are
# read with concurrent preads instead, which release the GIL, and handed to the unchanged gather in place of the
# memory map reads it would make.
_PLE_STORAGE = "mlx_vlm.models.qwen4_exp.ple_storage"
_PLE_READ_CONTRACT = {_PLE_STORAGE: {"QuantizedMMapNGramEmbedding._read_rows": ("4a31310895b56550", "41bd6ac6c98520c9")}}
_PLE_READ_LOCK = RLock()
_PLE_READ_CLASSES = {}
_PLE_PENDING = local()  # this thread's reads for the gather it is running
_PLE_READ_WORKERS = 32
# A pread costs a few microseconds of Python per row, more than a gather from mapped resident pages, so a gather
# whose sampled new rows are all in core keeps the memory map read; one cold page in a hundred already costs more.
_PLE_RESIDENT_SAMPLE = 256
_PLE_RESIDENT = 0.99


@functools.cache
def _ple_read_pool():
    from concurrent.futures import ThreadPoolExecutor
    return ThreadPoolExecutor(_PLE_READ_WORKERS, thread_name_prefix = "unsloth-ple-read")


@functools.cache
def _mincore():
    import ctypes
    import ctypes.util
    try:
        function = ctypes.CDLL(ctypes.util.find_library("c"), use_errno = True).mincore
    except (OSError, AttributeError, TypeError):
        return None
    function.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    function.restype = ctypes.c_int
    return function


def _ple_resident(reads):
    """Fraction of a fixed-stride sample of these (memmap, rows) reads' pages in core; 0 when it cannot tell."""
    import ctypes
    mincore, page = _mincore(), os.sysconf("SC_PAGESIZE")
    step = max(1, sum(len(rows) for _, rows in reads) // _PLE_RESIDENT_SAMPLE)
    taken, probed, resident = 0, 0, 0
    vector = ctypes.create_string_buffer(2)
    for memmap, rows in reads:
        stride = memmap.strides[0]
        for row in rows[(-taken) % step::step].tolist():
            address = memmap.ctypes.data + row * stride
            start = address - address % page
            pages = -(-(address + stride - start) // page)
            if pages > len(vector) or mincore(start, pages * page, vector) != 0:
                return 0.0
            probed += pages
            resident += sum(byte & 1 for byte in vector.raw[:pages])
        taken += len(rows)
    return resident / probed if probed else 1.0


class _PreadMap:
    """A row-major memory map; a gather of the rows this thread already read returns those reads."""

    def __init__(self, memmap):
        self.memmap = memmap

    def __getitem__(self, index):
        read = (getattr(_PLE_PENDING, "reads", None) or {}).get(id(self))
        if read is not None and np.array_equal(index, read[0]):
            return read[1]
        return self.memmap[index]

    def __getattr__(self, name):
        return getattr(self.memmap, name)


def _ple_read(chunk):
    for descriptor, offset, view in chunk:
        while view:  # a regular file reads short only at its end, which the manifest's ranges never pass
            count = os.preadv(descriptor, [view], offset)
            if count <= 0:
                raise OSError("short PLE read")
            view, offset = view[count:], offset + count


def _ple_pread_rows(table, row_ids):
    """{id(map): (rows, values)} for each map of a gather whose new rows are cold, those rows read concurrently."""
    ids = np.asarray(row_ids, dtype = np.int64)
    cache = table._cache
    missing = ids if not cache else ids[np.fromiter((row not in cache for row in ids.tolist()), bool, len(ids))]
    # Rows this table already read are taken as resident, so a gather of only those skips the residency probe.
    seen = table.__dict__.get("_unsloth_ple_seen")
    if seen is None:
        seen = table._unsloth_ple_seen = np.zeros(-(-table.row_count // 8), np.uint8)
    byte, bit = missing >> 3, np.left_shift(1, missing & 7).astype(np.uint8)
    new = (seen[byte] & bit) == 0
    if not new.any():
        return None
    np.bitwise_or.at(seen, byte[new], bit[new])
    if table._interleaved is not None:
        parts = [([table._interleaved], missing, new)]
    else:
        # The gather slices each shard's rows in the order it meets them, and a read must match that slice.
        shard = np.searchsorted(np.array([end for _, end, _ in table._shards]), missing, side = "right")
        parts = []
        for index in np.unique(shard[new]).tolist():
            start, _, arrays = table._shards[index]
            part = np.flatnonzero(shard == index)
            parts.append((list(arrays.values()), missing[part] - start, new[part]))
    # A row's scales and biases are read with its weights, so the first map's pages stand for all of them.
    if _ple_resident([(maps[0].memmap, rows[fresh]) for maps, rows, fresh in parts]) >= _PLE_RESIDENT:
        return None
    files, work, pending = {}, [], {}
    try:
        for maps, rows, fresh in parts:
            for wrapped in maps:
                memmap = wrapped.memmap
                if memmap.filename not in files:
                    files[memmap.filename] = os.open(memmap.filename, os.O_RDONLY)
                values = np.empty((len(rows), *memmap.shape[1:]), memmap.dtype)
                if not fresh.all():
                    values[~fresh] = memmap[rows[~fresh]]
                pending[id(wrapped)] = rows, values
                views, stride = memoryview(values.reshape(-1).view(np.uint8)), memmap.strides[0]
                work += [(files[memmap.filename], memmap.offset + row * stride, views[i * stride:(i + 1) * stride])
                         for i, row in zip(np.flatnonzero(fresh).tolist(), rows[fresh].tolist())]
        step = -(-len(work) // _PLE_READ_WORKERS)
        list(_ple_read_pool().map(_ple_read, [work[i:i + step] for i in range(0, len(work), step)]))
    finally:
        for descriptor in files.values():
            os.close(descriptor)
    return pending


def _ple_read_class(base, bindings, prepare):
    if base not in _PLE_READ_CLASSES:  # built on the first resolution, whose bindings it rechecks

        def _read_rows(self, row_ids):
            pending = None
            if _bindings_intact(bindings):
                try:
                    pending = prepare(self, row_ids)
                except OSError:
                    pass  # the gather reads the memory maps itself
            _PLE_PENDING.reads = pending
            try:
                return base._read_rows(self, row_ids)
            finally:
                _PLE_PENDING.reads = None

        _PLE_READ_CLASSES[base] = type(f"_Pread{base.__name__}", (base,), {"_read_rows": _read_rows})
    return _PLE_READ_CLASSES[base]


# DeepSeek V4.1 Engram rows: their pages are read in concurrently and the stock gather maps them, since pages only a
# pread holds leave core under the expert reads. macOS only: Linux's readahead faults beat the reads.
_ENGRAM = "mlx_vlm.models.deepseek_v41.engram"
_ENGRAM_READ_CONTRACT = {_ENGRAM: {"OffloadedEngramEmbedding._read_rows": "ac9bcec7d02ec47f"}}
_ENGRAM_RUN_PAGES = 64


def _engram_read(chunk):
    buffer = memoryview(bytearray(max(length for _, _, length in chunk)))
    for descriptor, offset, length in chunk:
        os.preadv(descriptor, [buffer[:length]], offset)


def _engram_pread_rows(table, indices):
    if isinstance(indices, slice):
        return
    rows = np.unique(np.asarray(indices, dtype = np.int64))
    maps = list(table._arrays.values())
    if _ple_resident([(maps[0], rows)]) >= _PLE_RESIDENT:
        return
    page, files, work = os.sysconf("SC_PAGESIZE"), {}, []
    for memmap in maps:
        stride = memmap.strides[0]
        first = (memmap.offset + rows * stride) // page
        count = (memmap.offset + (rows + 1) * stride - 1) // page - first + 1
        files.setdefault(memmap.filename, []).append(np.repeat(first - np.cumsum(count) + count, count) + np.arange(count.sum()))
    try:
        for name, pages in files.items():
            files[name] = descriptor = os.open(name, os.O_RDONLY)
            pages = np.unique(np.concatenate(pages))  # tensors of one file can share a page
            run = np.cumsum(np.r_[True, np.diff(pages) != 1])
            starts = np.flatnonzero(np.r_[True, run[1:] != run[:-1]])
            split = np.flatnonzero((np.arange(pages.size) - starts[run - 1]) % _ENGRAM_RUN_PAGES == 0)
            end = os.fstat(descriptor).st_size
            work += [(descriptor, offset, min(length, end - offset)) for offset, length in
                     zip((pages[split] * page).tolist(), (np.diff(np.r_[split, pages.size]) * page).tolist())]
        step = -(-len(work) // _PLE_READ_WORKERS)
        list(_ple_read_pool().map(_engram_read, [work[i:i + step] for i in range(0, len(work), step)]))
    finally:
        for descriptor in files.values():
            if isinstance(descriptor, int):
                os.close(descriptor)


def _ple_wrap_maps(table):
    if not hasattr(table, "_shards"):  # Engram's gather is stock
        return
    table._shards = [(start, end, {name: _PreadMap(memmap) for name, memmap in arrays.items()})
                     for start, end, arrays in table._shards]
    if table._interleaved is not None:
        table._interleaved = _PreadMap(table._interleaved)


def _ple_unwrap_maps(table):
    if not hasattr(table, "_shards"):
        return
    table._shards = [(start, end, {name: getattr(wrapped, "memmap", wrapped) for name, wrapped in arrays.items()})
                     for start, end, arrays in table._shards]
    table._interleaved = getattr(table._interleaved, "memmap", table._interleaved)


def _ple_read_sites():
    """(module, class, attribute, contract, row reads) per table kind; reads resolve per call, the class is built once."""
    sites = [(_PLE_STORAGE, "QuantizedMMapNGramEmbedding", "ngram_embedding", _PLE_READ_CONTRACT,
              lambda table, rows: _ple_pread_rows(table, rows))]
    if sys.platform == "darwin":
        sites.append((_ENGRAM, "OffloadedEngramEmbedding", "embed", _ENGRAM_READ_CONTRACT,
                      lambda table, rows: _engram_pread_rows(table, rows)))
    return sites


@contextmanager
def exact_ple_row_reads(model, *, _modules = None):
    """Read cold SSD-backed Qwen4-Exp PLE rows and DeepSeek V4.1 Engram rows with concurrent preads, byte for byte the
    memory map's rows.

    mlx-vlm's own gather still assembles every row. Tables return to their own class and memory maps when the
    last scope holding them exits.
    """
    changed = []
    try:
        with _PLE_READ_LOCK:
            if hasattr(os, "preadv") and _mincore() is not None:
                for module_name, class_name, attribute, contract, prepare in _ple_read_sites():
                    base = getattr(sys.modules.get(module_name), class_name, None)
                    if base is None:
                        continue
                    bindings = None
                    for _, module in _fusion_modules(model, _modules):
                        table = getattr(module, attribute, None)
                        if not isinstance(table, base):
                            continue
                        if table.__dict__.get("_unsloth_ple_scopes"):
                            table._unsloth_ple_scopes += 1
                            changed.append(table)
                            continue
                        if type(table) is not base:
                            continue
                        if bindings is None:
                            bindings = _resolved_bindings(contract) or ()
                        if not bindings:
                            break
                        _ple_wrap_maps(table)
                        table.__class__ = _ple_read_class(base, bindings, prepare)
                        table._unsloth_ple_scopes = 1
                        changed.append(table)
        yield model
    finally:
        with _PLE_READ_LOCK:
            for table in reversed(changed):
                table._unsloth_ple_scopes -= 1
                if not table._unsloth_ple_scopes:
                    del table._unsloth_ple_scopes
                    _ple_unwrap_maps(table)
                    if type(table) in _PLE_READ_CLASSES.values():
                        table.__class__ = type(table).__base__


# mlx-vlm's resident sharded n-gram table reads its ids on the host at every lookup to pick shards, and a gather from a
# whole shard ends the command buffer at MLX's per-buffer input cap. The shards are packed into runs a kernel can bind
# at once, which picks each row's run on the GPU through views of the runs' first rows, which alias their buffers.
_PLE_LANGUAGE = "mlx_vlm.models.qwen4_exp.language"
_PLE_LOOKUP_CONTRACT = {_PLE_LANGUAGE: {"ShardedEmbedding.__call__": "da51d8f347b76e88",
                                        # Each head's ids are its offset plus a remainder of its size.
                                        "Qwen4ExpNGramEmbedding.__call__": "9abc42a47687e91f"}}
_PLE_LOOKUP_TRAINING_CONTRACT = {_PLE_LANGUAGE: {
    **_PLE_LOOKUP_CONTRACT[_PLE_LANGUAGE],
    "ShardedEmbedding.__call__": "c8c9453d1604423c",
    "ShardedEmbedding.__call__._unsloth_native": _PLE_LOOKUP_CONTRACT[_PLE_LANGUAGE]["ShardedEmbedding.__call__"],
}}
_PLE_WINDOW = (31 - 4) // 3  # Metal's 31 buffer slots: three per run of shards, the ids and the three outputs
_PLE_LOOKUP_LOCK = RLock()
_PLE_LOOKUP_CLASSES = {}
_PLE_LOOKUP_VERDICTS = {}
_PLE_FIELDS = ("weight", "scales", "biases")


@functools.cache
def _ple_lookup_kernel(window, decoded = False):
    pick = "\n".join(f"else if (row < O{k + 1}) {{ w = w{k}; s = s{k}; b = b{k}; local = row - O{k}; }}"
                     for k in range(window - 1))
    last = window - 1
    # Every head in one launch: rows are (row, head) pairs, in the ids' order.
    row_axis, head_axis = ("y", "z") if decoded else ("x", "y")
    if decoded:
        outputs = ["values"]
        store = """
            const uint col = thread_position_in_grid.x;
            const uint word = w[local * WORDS + col * BITS / 32];
            const uint q = (word >> ((col * BITS) % 32)) & ((1u << BITS) - 1);
            const int64_t group = local * GROUPS + col / GS;
            const T v = q * s[group] + b[group];
            values[at * DIMS + col] = T(0) + v;
        """
    else:
        outputs = ["packed", "scales", "biases"]
        store = """
            for (int j = 0; j < WORDS; ++j) packed[at * WORDS + j] = w[local * WORDS + j];
            for (int g = 0; g < GROUPS; ++g) {
                scales[at * GROUPS + g] = s[local * GROUPS + g];
                biases[at * GROUPS + g] = b[local * GROUPS + g];
            }
        """
    return mx.fast.metal_kernel(
        name = f"unsloth_ple_lookup_{window}{'_decoded' if decoded else ''}",
        input_names = ["idx", *(f"{name[0]}{k}" for name in _PLE_FIELDS for k in range(window))],
        output_names = outputs,
        source = f"""
            const int64_t at = int64_t(thread_position_in_grid.{row_axis}) * HEADS + thread_position_in_grid.{head_axis};
            int64_t row = idx[at];
            const device uint32_t* w = w{last}; const device T* s = s{last}; const device T* b = b{last};
            int64_t local = row - O{last};
            if (false) {{}}
            {pick}
            {store}
        """)


def _ple_address(x):
    return np.frombuffer(memoryview(x), np.uint8).ctypes.data  # refuses a strided array


def _ple_bound_rows(a):
    # MLX counts an input's own bytes toward its per-buffer cap, and binds one under eight elements as `constant`,
    # which the kernel's `device` pointers cannot take. The kernel reads the run past the view.
    view = a[: max(1, -(-8 // a.shape[-1]))]
    mx.eval(view)
    return view if _ple_address(a) == _ple_address(view) else a


def _ple_packed(arrays):
    try:
        start = _ple_address(arrays[0])
        return all(_ple_address(a) == start + offset for a, offset in zip(arrays, np.cumsum([0] + [a.nbytes for a in arrays[:-1]])))
    except (BufferError, ValueError):
        return False


def _ple_runs(shards):
    """The first shard of each run of `shards` packed into at most `_PLE_WINDOW` runs, each field of a run one array its
    shards view, or None if a run outgrows a Metal buffer. Packing a run at a time holds at most one run's fields twice."""
    per, limit = -(-len(shards) // _PLE_WINDOW), mx.device_info().get("max_buffer_length", 0)
    firsts = range(0, len(shards), per)
    runs = [shards[first : first + per] for first in firsts]
    if any(sum(shard[name].nbytes for shard in run) > limit for run in runs for name in _PLE_FIELDS):
        return None
    for run in runs:
        for name in _PLE_FIELDS:
            arrays = [shard[name] for shard in run]
            if len(run) == 1 or _ple_packed(arrays):
                continue
            whole, ends = mx.concatenate(arrays), np.cumsum([0] + [a.shape[0] for a in arrays]).tolist()
            del arrays
            views = [whole[start:end] for start, end in zip(ends, ends[1:])]
            mx.eval(views)  # an allocation failure here leaves the shards' own arrays in place
            for shard, view in zip(run, views):
                shard[name] = view
            del whole, views
            mx.clear_cache()
    return list(firsts)


def _ple_lookup_plan(ngram, table, bindings):
    shards, offsets = table.shards, np.asarray(table.shard_offsets)
    # Speculative decode swaps shards to a subclass that keeps the stock lookup.
    stock = lambda shard: isinstance(shard, nn.QuantizedEmbedding) and type(shard).__call__ is nn.QuantizedEmbedding.__call__
    layout = lambda shard: stock(shard) and (shard.mode, shard.bits, shard.group_size,
                                             *(shard.get(name) is not None and (shard[name].dtype, shard[name].shape[1:]) for name in _PLE_FIELDS))
    if offsets[-1] > np.iinfo(np.int32).max or not stock(shards[0]) or shards[0].mode != "affine" or shards[0].get("biases") is None or any(
            layout(shard) != layout(shards[0]) for shard in shards):
        return None
    # Binding the views evaluates every shard, so the plan is kept while the table holds the same shards and arrays.
    cached = table.__dict__.get("_unsloth_ple_plan")
    if cached and len(cached[0]) == len(shards) and all(map(operator.is_, cached[0], shards)) and _bindings_intact(cached[1][1]):
        return cached[1]
    firsts = _ple_runs(shards)
    if firsts is None:
        return None
    runs = ([(f"O{k}", offset) for k, offset in enumerate(offsets[[*firsts, -1]].tolist())],
            [_ple_bound_rows(shards[first][name]) for name in _PLE_FIELDS for first in firsts])
    heads = [runs] * len(ngram.ngram_heads_offsets)
    # A shard or routing array replaced after this plan was built would leave the views reading the old one.
    plan = heads, [*bindings, *((ngram, name, ngram[name]) for name in ("ngram_heads_offsets", "ngram_heads_vocab_sizes")),
                   *((shard, name, shard[name]) for shard in shards for name in _PLE_FIELDS)], (
        layout(shards[0]), *((tuple(offset for _, offset in names), tuple(view.shape for view in views)) for names, views in heads))
    table.__dict__["_unsloth_ple_plan"] = tuple(shards), plan
    return plan


def _ple_lookup_decoded(table, heads, indices):
    shard, flat, (offsets, views) = table.shards[0], indices.reshape(-1, indices.shape[-1]), heads[0]
    words, groups, dtype = shard.weight.shape[-1], shard.scales.shape[-1], shard.scales.dtype
    n, h = flat.shape
    dims = table.dims
    rows = _ple_lookup_kernel(len(views) // 3, True)(
        inputs = [flat, *views], template = [("T", dtype), ("WORDS", words), ("GROUPS", groups), ("BITS", shard.bits),
                    ("GS", shard.group_size), ("DIMS", dims), ("HEADS", h), *offsets],
        grid = (dims, n, h), threadgroup = (min(128, dims), 1, 1),
        output_shapes = [(n * h, dims)], output_dtypes = [dtype])[0]
    return rows.reshape(*indices.shape, dims)


def _ple_lookup(table, heads, indices):
    shard, flat, (offsets, views) = table.shards[0], indices.reshape(-1, indices.shape[-1]), heads[0]
    words, groups, dtype = shard["weight"].shape[-1], shard["scales"].shape[-1], shard["scales"].dtype
    n, h = flat.shape
    packed, scales, biases = _ple_lookup_kernel(len(views) // 3)(
        inputs = [flat, *views], template = [("T", dtype), ("WORDS", words), ("GROUPS", groups), ("HEADS", h), *offsets],
        grid = (n, h, 1), threadgroup = (min(n, 32), 1, 1),
        output_shapes = [(n * h, words), (n * h, groups), (n * h, groups)], output_dtypes = [mx.uint32, dtype, dtype])
    values = mx.dequantize(packed, scales = scales, biases = biases, group_size = shard.group_size, bits = shard.bits, mode = shard.mode)
    # The stock lookup scatter-adds rows into zeros, which turns -0.0 into +0.0.
    return (mx.zeros(values.shape, values.dtype) + values).reshape(*indices.shape, table.dims)


def _ple_lookup_class(base):
    from .utils import mlx_training_patches_active

    if base not in _PLE_LOOKUP_CLASSES:

        def __call__(self, indices):
            heads, bindings, layout = self.__dict__["_unsloth_ple_lookup"]
            # The lookup is a Metal kernel; a CPU stream keeps the stock gather and leaves the verdict open.
            if (self.training or mlx_training_patches_active() or getattr(self, "fused", None) is not None
                    or not indices.size or indices.shape[-1] != len(heads) or mx.default_device() != mx.gpu
                    or not _bindings_intact(bindings)):
                return base.__call__(self, indices)
            shard = self.shards[0]
            decoded = (getattr(_VERIFY_STATE, "lane", False) and indices.ndim == 3 and indices.shape[0] == 1
                       and 2 <= indices.shape[1] <= _VERIFY_FUSED_ROWS and shard.bits in (4, 8)
                       and shard.scales.dtype == shard.biases.dtype == mx.bfloat16)
            key = (layout, decoded)
            verdict = _PLE_LOOKUP_VERDICTS.get(key)
            if decoded and verdict is False:
                decoded, key = False, (layout, False)
                verdict = _PLE_LOOKUP_VERDICTS.get(key)
            lookup = _ple_lookup_decoded if decoded else _ple_lookup
            if verdict is False:
                return base.__call__(self, indices)
            if verdict:
                return lookup(self, heads, indices)
            # A specialization's first lookup checks the stock rows bit for bit.
            reference = base.__call__(self, indices)
            _staged_ready()
            mx.eval(reference)
            try:
                candidate = lookup(self, heads, indices)
                verdict = _settled(candidate.dtype == reference.dtype and candidate.shape == reference.shape
                                   and mx.array_equal(candidate.view(mx.uint8), reference.view(mx.uint8)).item())
            except Exception as error:  # a layout the kernel cannot compile for
                _unless_failed_buffer(error)
                verdict = False
            _PLE_LOOKUP_VERDICTS[key] = verdict
            if not verdict:
                logger.warning("the GPU n-gram row lookup fails or differs from mlx-vlm's for a %s table", layout[0])
            return reference

        _PLE_LOOKUP_CLASSES[base] = type(f"_GpuLookup{base.__name__}", (base,), {"__call__": __call__})
    return _PLE_LOOKUP_CLASSES[base]


_PLE_HASH_CONTRACT = {_PLE_LANGUAGE: {
    "Qwen4ExpNGramEmbedding.__call__": _PLE_LOOKUP_CONTRACT[_PLE_LANGUAGE]["Qwen4ExpNGramEmbedding.__call__"],
    "Qwen4ExpNGramEmbedding._shift_right_ignore_eos": "a2b28afa27124109",
}}
_PLE_HASH_VERDICTS = {}
_PLE_HASH_SOURCE = """
    const uint i = thread_position_in_grid.x;
    const uint batch = thread_position_in_grid.y;
    auto token = [&](uint pos) -> long {
        return pos < CTX ? prefix[batch * CTX + pos] : long(ids[batch * ROWS + pos - CTX]);
    };
    if (i < CTX + ROWS)
        history[batch * (CTX + ROWS) + i] = token(i);
    constexpr uint HEADS = CTX * PER;
    if (i >= ROWS * HEADS) return;
    const uint head = i % HEADS;
    const uint at = CTX + i / HEADS;
    ulong hash = ulong(token(at)) * ulong(multipliers[0]);
    bool legal = true;
    for (uint shift = 1; shift <= head / PER + 1; ++shift) {
        const long previous = token(at - shift);
        legal = legal && previous != EOS;
        hash ^= ulong(legal ? previous : EOS) * ulong(multipliers[shift]);
    }
    const long size = sizes[head];
    const long mod = as_type<long>(hash) % size;
    indices[batch * ROWS * HEADS + i] = offsets[head] + mod + (mod < 0 ? size : 0);
"""


@functools.cache
def _ple_hash_kernel():
    return mx.fast.metal_kernel(
        name = "unsloth_ple_history_hash", input_names = ["ids", "prefix", "multipliers", "sizes", "offsets"],
        output_names = ["history", "indices"], source = _PLE_HASH_SOURCE)


def _ple_hash_rows(module, ids, prefix):
    batch, rows = ids.shape
    ctx, per = module.context_len, module.heads_per_ngram
    slots = max(rows * ctx * per, rows + ctx)
    return _ple_hash_kernel()(
        inputs = [ids, prefix, module.layer_multipliers, module.ngram_heads_vocab_sizes, module.ngram_heads_offsets],
        template = [("CTX", ctx), ("PER", per), ("ROWS", rows), ("EOS", module.eos_token_id)],
        grid = (-(-slots // 32) * 32, batch, 1), threadgroup = (32, 1, 1),
        output_shapes = [(batch, rows + ctx), (batch, rows, ctx * per)],
        output_dtypes = [mx.int64, mx.int64])


class _PLEHashProbe:
    def __init__(self, module, prefix):
        self.module, self.prefix = module, prefix

    def __getattr__(self, name):
        return getattr(self.module, name)

    def __getitem__(self, index):
        return self.prefix

    def update_window(self, index, history, width):
        self.history = history

    def ngram_embedding(self, indices):
        self.indices = indices
        return indices


def _checked_ple_hash(base, module, ids, prefix):
    key = (ids.shape, ids.dtype, module.context_len, module.heads_per_ngram, module.eos_token_id,
           module.layer_multipliers.dtype, module.ngram_heads_vocab_sizes.dtype, module.ngram_heads_offsets.dtype)
    verdict = _PLE_HASH_VERDICTS.get(key)
    if verdict is False:
        return None
    first = verdict is None
    if first:
        if _SCOPED_MOE_TRACE.get():
            return None
        probe = _PLEHashProbe(module, prefix)
        base.__call__(probe, ids, probe)
        _staged_ready()
        mx.eval(probe.history, probe.indices)
    try:
        history, indices = _ple_hash_rows(module, ids, prefix)
        if not first or _settled(mx.array_equal(history, probe.history).item()
                                 and mx.array_equal(indices, probe.indices).item()):
            if first:
                _PLE_HASH_VERDICTS[key] = True
            return history, indices
    except (RuntimeError, ValueError) as error:
        _unless_failed_buffer(error)
    _PLE_HASH_VERDICTS[key] = False
    logger.warning("the GPU PLE history or hash does not match the stock n-gram path; using the stock path")
    return None


def _ple_hash_ready(module):
    from .utils import mlx_training_patches_active

    active = vars(module).get("_unsloth_ple_hash")
    return (active is not None and not module.training and not mlx_training_patches_active() and module.ngram_embedding is active[0]
            and getattr(_VERIFY_STATE, "serving", False) and mx.default_device() == mx.gpu and _bindings_intact(active[1]))


@functools.cache
def _ple_hash_class(base):
    def __call__(self, input_ids, cache):
        if (cache is None or input_ids.ndim != 2 or input_ids.shape[0] != 1 or not 4 <= input_ids.shape[1] <= 8
                or not _ple_hash_ready(self)):
            return base.__call__(self, input_ids, cache)
        ctx = self.context_len
        prefix = cache[3]
        if prefix is None:
            prefix = mx.full((1, ctx), self.eos_token_id, mx.int64)
        if prefix.shape != (1, ctx) or prefix.dtype != mx.int64:
            return base.__call__(self, input_ids, cache)
        result = _checked_ple_hash(base, self, input_ids, prefix)
        if result is None:
            return base.__call__(self, input_ids, cache)
        history, indices = result
        cache.update_window(3, history, ctx)
        embeddings = self.ngram_embedding(indices)
        return embeddings.reshape(*embeddings.shape[:-2], -1)

    return type(f"_GpuHash{base.__name__}", (base,), {"__call__": __call__})


def _tree_ple_hashed(ngram, paths):
    result = _checked_ple_hash(type(ngram).__base__, ngram, paths[:, -1:], paths[:, :-1]) if _ple_hash_ready(ngram) else None
    if result is None:
        return None
    return ngram.ngram_embedding(result[1].reshape(1, paths.shape[0], -1)).reshape(1, paths.shape[0], -1)


@contextmanager
def resident_ple_lookup(model, *, _modules = None):
    """Look Qwen4-Exp's resident sharded n-gram rows up on the GPU, without the stock lookup's host read of the ids.
    The same bytes are dequantized, so rows match the stock lookup bit for bit."""
    changed = []
    try:
        with _PLE_LOOKUP_LOCK:
            language = sys.modules.get(_PLE_LANGUAGE)
            base, ngram_type = getattr(language, "ShardedEmbedding", None), getattr(language, "Qwen4ExpNGramEmbedding", None)
            bindings, hashes = None, ()
            for _, ngram in _fusion_modules(model, _modules) if base is not None and mx.metal.is_available() else ():
                table = getattr(ngram, "ngram_embedding", None) if isinstance(ngram, ngram_type) else None
                if not isinstance(table, base):
                    continue
                if table.__dict__.get("_unsloth_ple_lookups"):
                    table._unsloth_ple_lookups += 1
                    changed.append(table)
                    continue
                if type(table) is not base:
                    continue
                if bindings is None:
                    bindings = _first_resolved((_PLE_LOOKUP_CONTRACT, _PLE_LOOKUP_TRAINING_CONTRACT)) or ()
                    hashes = _resolved_bindings(_PLE_HASH_CONTRACT) or ()
                try:
                    plan = bindings and _ple_lookup_plan(ngram, table, bindings)
                except Exception as error:  # a layout the plan cannot bind, such as row-strided shards
                    _unless_failed_buffer(error)
                    plan = None
                    if (key := ("plan", repr(error))) not in _PLE_LOOKUP_VERDICTS:
                        _PLE_LOOKUP_VERDICTS[key] = False
                        logger.warning("the GPU n-gram row lookup cannot bind a table (%s); the stock lookup stays in use", error)
                if not plan:
                    continue
                table.__dict__["_unsloth_ple_lookup"] = plan
                table.__class__ = _ple_lookup_class(base)
                table._unsloth_ple_lookups = 1
                changed.append(table)
                if (hashes and type(ngram) is ngram_type and "_shift_right_ignore_eos" not in vars(ngram)
                        and ngram.context_len > 0 and ngram.ngram_size == ngram.context_len + 1
                        and ngram.heads_per_ngram > 0):
                    cls = _ple_hash_class(ngram_type)
                    vars(table)["_unsloth_ple_hash_owner"] = ngram, cls
                    vars(ngram)["_unsloth_ple_hash"] = table, hashes
                    ngram.__class__ = cls
        yield model
    finally:
        with _PLE_LOOKUP_LOCK:
            for table in reversed(changed):
                table._unsloth_ple_lookups -= 1
                if not table._unsloth_ple_lookups:
                    if (owner := vars(table).pop("_unsloth_ple_hash_owner", None)) is not None:
                        ngram, cls = owner
                        if type(ngram) is cls:
                            ngram.__class__ = cls.__base__
                        vars(ngram).pop("_unsloth_ple_hash", None)
                    del table._unsloth_ple_lookups, table.__dict__["_unsloth_ple_lookup"]
                    table.__class__ = type(table).__base__


# mlx-vlm's QSA caches drop every pooled indexer block on trim, so the indexer call after a speculative
# rollback re-pools the whole context on each QSA layer.
_QSA_LANGUAGE = "mlx_vlm.models.qwen4_exp.language"
_QSA_TRIM_CACHES = ("QSAKVCache", "QSAQuantizedKVCache", "BatchQSAKVCache")
_QSA_TRIM_CONTRACT = {_QSA_LANGUAGE: {
    "QSAKVCache.trim": "408373696f053090",
    "QSAQuantizedKVCache.trim": "408373696f053090",
    "BatchQSAKVCache.trim": "c26b5cd8d0d2cc19",
    # Extends a cached prefix of pooled blocks, pooling only the blocks after it.
    "Qwen4ExpQSAIndexer.select_from_projected": "379bb821075d65a8",
}}
_QSA_TRIM_LOCK = RLock()
_QSA_TRIM_HELD = []  # [open scopes, [(cache class, native trim, route)]]


def _note_pooled_prefix(indexer, cache, batch, blocks, ratio):
    """Record the cached blocks a multi-row select extended, so a trim back inside them keeps them instead of
    slicing the select's lazy concatenation."""
    pooled = getattr(cache, "index_block_keys", None)
    # The pinned select reuses cached blocks as a prefix under exactly these conditions (and drops them under left padding).
    if (isinstance(blocks, mx.array) and isinstance(pooled, mx.array) and blocks.ndim == pooled.ndim == 4
            and blocks.dtype == pooled.dtype and blocks.shape[0] == batch and blocks.shape[1] == 1
            and blocks.shape[-1] == indexer.head_dim and blocks.shape[2] <= pooled.shape[2] and ratio == indexer.compress_ratio):
        cache.__dict__["_unsloth_pooled_prefix"] = (pooled, blocks)
    else:
        cache.__dict__.pop("_unsloth_pooled_prefix", None)


def _qsa_trim_route(native, bindings):
    def trim(self, n):
        blocks, ratio, noted = self.index_block_keys, self.index_block_ratio, self.__dict__.pop("_unsloth_pooled_prefix", None)
        trimmed = native(self, n)
        if blocks is not None and ratio and self.index_keys is not None and _bindings_intact(bindings):
            # A block below the kept complete-block count pools only keys the trim left in place.
            kept = getattr(self, "index_offset", self.index_keys.shape[1]) // ratio
            if noted is not None and noted[0] is blocks and kept <= noted[1].shape[2]:
                blocks = noted[1]
            self.index_block_keys, self.index_block_ratio = blocks if blocks.shape[2] == kept else blocks[:, :, :kept], ratio
        return trimmed

    return trim


@contextmanager
def exact_qsa_trim(model, *, _modules = None):
    """Keep the pooled QSA indexer blocks a cache trim leaves complete; the indexer re-pools only the tail.

    The kept blocks are the ones a re-pool would rebuild bit for bit. The QSA caches' `trim` is rebound
    process-wide while any scope is open. `UNSLOTH_MLX_QSA_TRIM_KEEPS_BLOCKS=0` turns this off.
    """
    entered = False
    try:
        with _QSA_TRIM_LOCK:
            language = sys.modules.get(_QSA_LANGUAGE)
            indexer = getattr(language, "Qwen4ExpQSAIndexer", None)
            if (os.environ.get("UNSLOTH_MLX_QSA_TRIM_KEEPS_BLOCKS", "1") != "0" and indexer is not None
                    and any(isinstance(module, indexer) for _, module in _fusion_modules(model, _modules))):
                if not _QSA_TRIM_HELD:
                    bindings = _resolved_bindings(_QSA_TRIM_CONTRACT)
                    if bindings is not None:
                        classes = [getattr(language, name) for name in _QSA_TRIM_CACHES]
                        natives = [vars(cls)["trim"] for cls in classes]
                        kept = [binding for binding in bindings if binding[2] not in natives]
                        routes = [(cls, native, _qsa_trim_route(native, kept)) for cls, native in zip(classes, natives)]
                        for cls, _, route in routes:
                            cls.trim = route
                        _QSA_TRIM_HELD[:] = [0, routes]
                if _QSA_TRIM_HELD:
                    _QSA_TRIM_HELD[0] += 1
                    entered = True
        yield model
    finally:
        with _QSA_TRIM_LOCK:
            if entered:
                _QSA_TRIM_HELD[0] -= 1
                if not _QSA_TRIM_HELD[0]:
                    for cls, native, route in _QSA_TRIM_HELD[1]:
                        if vars(cls).get("trim") is route:
                            cls.trim = native
                    _QSA_TRIM_HELD.clear()


# The ragged kernel refuses rows whose vector-attention plans differ; the fallback then gathers each pad group's K/V.
_PADDED_ROW_LANGUAGE = "mlx_vlm.models.qwen3_5.language"
_PADDED_ROW_CONTRACT = {_PADDED_ROW_LANGUAGE: {"_qwen3_5_left_padded_attention": "df12e7fbee9adf0e",
                                               "_qwen3_5_ragged_decode_attention": "994d122636b02f49"}}
_PADDED_ROW_LOCK = RLock()
_PADDED_ROW_HELD = []  # [open scopes, language module, native, route]
# Metal GPU shapes verified bitwise per row (CPU attention is unfused): past 32 query heads per KV head MLX may decode on its split kernel, whose
# key blocks depend on the batch size, and head dims like 192 run unfused, batch-folded matmuls.
_PADDED_ROW_MAX_GQA = 32
_PADDED_ROW_HEAD_DIMS = (64, 96, 128, 256)
# Per-row stock attention beats the ragged kernel only once the shared two-pass plan splits keys this finely.
_PADDED_ROW_SHARED_BLOCKS = 256
_PADDED_ROW_VERDICTS = {}


def _stock_follows_ragged_plan(queries, keys, values):
    # Measured at head dim 256 up to GQA 8, where MLX 0.32.5 decodes on its generic vector kernel (never the
    # GQA-specialised one) with the planner's blocks, unless MLX_SDPA_BLOCKS forces them.
    return (keys.shape[3] == values.shape[3] == 256 and queries.shape[1] <= 8 * keys.shape[1]
            and attention.mlx_setting("MLX_SDPA_BLOCKS", 0) <= 0)


def _padded_row_route(language, native, bindings):
    def _qwen3_5_left_padded_attention(queries, keys, values, *, cache, scale, mask):
        pads = getattr(cache, "_qwen3_5_decode_left_padding", None)
        if (pads and mx.default_device() == mx.gpu and _bindings_intact(bindings) and not hasattr(cache, "bits")
                and queries.ndim == keys.ndim == values.ndim == 4 and queries.shape[2] == 1
                and len(pads) == queries.shape[0] and 0 <= min(pads) and 0 < max(pads) < keys.shape[2]
                and keys.shape[1] and queries.shape[1] % keys.shape[1] == 0
                and queries.shape[1] // keys.shape[1] <= _PADDED_ROW_MAX_GQA
                and queries.shape[3] == keys.shape[3] == values.shape[3] in _PADDED_ROW_HEAD_DIMS):
            plans = {language._qwen3_5_sdpa_vector_plan(keys.shape[2] - pad, queries.shape[1], keys.shape[1])
                     for pad in pads}
            (_, blocks), *rest = plans
            # The ragged kernel serves a shared plan natively; it is a separate kernel, so check bits once per shape.
            key = (queries.dtype, keys.dtype, values.dtype, float(scale), queries.shape[1], keys.shape[1],
                   keys.shape[3], values.shape[3], blocks)
            if rest or (blocks >= _PADDED_ROW_SHARED_BLOCKS and _PADDED_ROW_VERDICTS.get(key) is not False
                        and _stock_follows_ragged_plan(queries, keys, values)):
                # The fallback's per-group call, one row at a time on a view of that row's keys.
                sdpa = language.scaled_dot_product_attention
                out = mx.concatenate([sdpa(queries[i : i + 1], keys[i : i + 1, :, pad:], values[i : i + 1, :, pad:],
                                           cache = None, scale = scale, mask = None)
                                      for i, pad in enumerate(pads)], axis = 0)
                if rest or _PADDED_ROW_VERDICTS.get(key):
                    return out
                stock = native(queries, keys, values, cache = cache, scale = scale, mask = mask)
                with _PADDED_ROW_LOCK:
                    _staged_ready()
                    try:
                        verdict = _settled(stock is not None and mx.array_equal(
                            out.view(mx.uint8), stock.view(mx.uint8)).item())
                    except (RuntimeError, ValueError) as error:
                        # Deferred evaluation (e.g. under mx.compile) compared nothing: leave the key unchecked.
                        _unless_failed_buffer(error)
                        return stock
                    # A concurrent first use may have found a mismatch already; never let a match undo it.
                    _PADDED_ROW_VERDICTS[key] = verdict and _PADDED_ROW_VERDICTS.get(key, True)
                if verdict:
                    return out
                logger.warning("per-row Qwen3.5 decode attention differs from mlx-vlm's ragged kernel for %s; "
                               "keeping the ragged kernel", key)
                return stock
        return native(queries, keys, values, cache = cache, scale = scale, mask = mask)

    _qwen3_5_left_padded_attention._unsloth_exact_route_of = native
    return _qwen3_5_left_padded_attention


@contextmanager
def exact_padded_row_decode(model, *, _modules = None):
    """Decode left-padded Qwen3.5 batches whose rows mlx-vlm's ragged kernel refuses one row at a time on a view of its
    own keys, instead of gathering every pad group's K/V in each layer. Attention is per row, so each row's bits are
    the fallback's. Long-context batches the ragged kernel serves go per row too, once a first-use check per shape and
    plan finds the bits equal. `_qwen3_5_left_padded_attention` is rebound process-wide while any scope is open.
    `UNSLOTH_MLX_PADDED_ROW_DECODE=0` turns this off."""
    entered = False
    try:
        with _PADDED_ROW_LOCK:
            language = sys.modules.get(_PADDED_ROW_LANGUAGE)
            layer = getattr(language, "Qwen3_5Attention", None)
            if (os.environ.get("UNSLOTH_MLX_PADDED_ROW_DECODE", "1") != "0" and layer is not None
                    and mx.metal.is_available()
                    and any(isinstance(module, layer) for _, module in _fusion_modules(model, _modules))):
                if not _PADDED_ROW_HELD and (bindings := _resolved_bindings(_PADDED_ROW_CONTRACT)) is not None:
                    native = language._qwen3_5_left_padded_attention
                    route = _padded_row_route(language, native, [b for b in bindings if b[2] is not native])
                    language._qwen3_5_left_padded_attention = route
                    _PADDED_ROW_HELD[:] = [0, language, native, route]
                if _PADDED_ROW_HELD:
                    _PADDED_ROW_HELD[0] += 1
                    entered = True
        yield model
    finally:
        with _PADDED_ROW_LOCK:
            if entered:
                _PADDED_ROW_HELD[0] -= 1
                if not _PADDED_ROW_HELD[0]:
                    _, language, native, route = _PADDED_ROW_HELD
                    if vars(language).get("_qwen3_5_left_padded_attention") is route:
                        language._qwen3_5_left_padded_attention = native
                    _PADDED_ROW_HELD.clear()


# MLX takes its depthwise kernel only without dilation, so a dilated depthwise convolution (the Qwen4-Exp
# PLE short conv) runs as a grouped implicit GEMM with one group per channel.
_DEPTHWISE_CONV_CONTRACT = {"mlx.nn.layers.convolution": {"Conv1d.__call__": "e6c4e02415104dd1"}}
_DEPTHWISE_CONV_DTYPES = (mx.bfloat16, mx.float16, mx.float32)
_DEPTHWISE_CONV_LOCK = RLock()
_DEPTHWISE_CONV_CLASS = []
_DEPTHWISE_CONV_SOURCE = """
    uint c = thread_position_in_grid.x;
    uint t = thread_position_in_grid.y;
    uint b = thread_position_in_grid.z;
    size_t rows = threads_per_grid.y;
    const device T* src = x + ((size_t)b * (rows + (K - 1) * DIL) + t) * C + c;
    float acc = 0.0f;
    for (int i = 0; i < K; ++i) {
        acc += static_cast<float>(src[(size_t)i * DIL * C]) * static_cast<float>(w[c * K + i]);
    }
    y[((size_t)b * rows + t) * C + c] = static_cast<T>(acc);
"""


@functools.cache
def _depthwise_conv_kernel():
    return mx.fast.metal_kernel(name = "unsloth_depthwise_conv1d", input_names = ["x", "w"],
                                output_names = ["y"], source = _DEPTHWISE_CONV_SOURCE)


def _depthwise_conv(x, weight, dilation):
    batch, rows, channels = x.shape
    taps = weight.shape[1]
    rows -= (taps - 1) * dilation
    return _depthwise_conv_kernel()(
        inputs = [x, weight], template = [("T", x.dtype), ("C", channels), ("K", taps), ("DIL", dilation)],
        grid = (channels, rows, batch), threadgroup = (min(channels, 256), 1, 1),
        output_shapes = [(batch, rows, channels)], output_dtypes = [x.dtype],
    )[0]


@functools.cache
def _depthwise_conv_verified(dtype, channels, taps, dilation):
    _staged_ready()
    keys = mx.random.split(mx.random.key(channels), 3)
    weight = mx.random.normal((channels, taps, 1), key = keys[0]).astype(dtype)
    for rows, scale, key in ((1, 1, keys[1]), (67, 64, keys[2])):
        x = (mx.random.normal((2, rows + (taps - 1) * dilation, channels), key = key) * scale).astype(dtype)
        native, fused = mx.conv1d(x, weight, dilation = dilation, groups = channels), _depthwise_conv(x, weight, dilation)
        if not _settled(mx.array_equal(fused.view(mx.uint8), native.view(mx.uint8)).item()):
            logger.warning("the depthwise convolution kernel differs from mx.conv1d for %s, %d channels, %d taps "
                           "and dilation %d; the native convolution stays in use", dtype, channels, taps, dilation)
            return False
    return True


def _depthwise_conv_class(bindings):
    if not _DEPTHWISE_CONV_CLASS:  # built on the first resolution, whose bindings it rechecks
        native = nn.Conv1d.__call__

        def __call__(self, x):
            weight = self.weight
            # The scope verified this weight's dtype and geometry before switching the layer.
            if (self.training or not _bindings_intact(bindings) or x.ndim != 3 or x.dtype != weight.dtype
                    or x.shape[2] != weight.shape[0] or x.shape[1] <= (weight.shape[1] - 1) * self.dilation
                    or mx.default_device() != mx.gpu):
                return native(self, x)
            y = _depthwise_conv(x, weight, self.dilation)
            if "bias" in self:
                y = y + self.bias
            return y

        _DEPTHWISE_CONV_CLASS.append(type("_DepthwiseConv1d", (nn.Conv1d,), {"__call__": __call__}))
    return _DEPTHWISE_CONV_CLASS[0]


def _depthwise_conv_eligible(module):
    if type(module) is not nn.Conv1d:   # before reading a weight: a packed projection's is a reconstruction
        return False
    weight = module.get("weight")
    return (not module.training and isinstance(weight, mx.array)
            and weight.ndim == 3 and weight.shape[2] == 1 and weight.dtype in _DEPTHWISE_CONV_DTYPES
            and module.groups == weight.shape[0] and module.stride == 1 and module.padding == 0
            and module.dilation > 1)


_CONV_TAIL_CALLS = {
    # Shared fixed-window cache helper (static and dynamic convolution).
    "ecc3b07b348927fc": True,
    "a8dcaa8e79bb6664": True,
    # Projected B*x written directly to slot zero.
    "985417297261ab58": False,
}
_CONV_TAIL_LOCK = RLock()
_CONV_TAIL_OWNERS = {}


class _ConvTailOwner:
    __slots__ = ("module", "patched", "count")

    def __init__(self, module, patched):
        self.module = module
        self.patched = patched
        self.count = 0


@functools.cache
def _conv_tail_writer(original, shared):
    tree = copy.deepcopy(_function_ast(original))
    tree.args.args.insert(0, ast.arg(arg = "write_tail"))
    if shared:
        # Only the wide path calls the updater at the top level.
        call = next(stmt.value for stmt in tree.body if isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Call) and _source_expression(stmt.value.func) == "_update_conv_cache")
        call.args[:0] = [call.func, ast.Name(id = "self", ctx = ast.Load())]
        call.func = ast.Name(id = "write_tail", ctx = ast.Load())
    else:
        lengths = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                       and _source_expression(node.test) == "cache.lengths is not None")
        store = lengths.orelse[0]
        compact = ast.parse("write_tail(self, tail, x)", mode = "eval").body
        compact.args[1] = store.value
        store.value = compact
    return _function_from_ast(original, tree)


@functools.cache
def _conv_tail_update(original):
    tree = copy.deepcopy(_function_ast(original))
    tree.args.args[:0] = [ast.arg(arg = "compact"), ast.arg(arg = "layer")]
    tree.body[-1].value = ast.parse("final if speculating or mask is not None else compact(layer, final, inputs)",
                                    mode = "eval").body
    return _function_from_ast(original, tree)


def _conv_tail_class(base):
    call = base.__call__
    if not isinstance(call, FunctionType) or hasattr(call, "__wrapped__"):
        return None
    try:
        shared = _CONV_TAIL_CALLS.get(_ast_fingerprint(call))
    except (OSError, TypeError, SyntaxError):
        return None
    if shared is None:
        return None
    namespace = call.__globals__
    cache_type = namespace.get("ArraysCache")
    if not isinstance(cache_type, type):
        return None
    name = base.__name__ + ".__call__"
    functions = {name: _ast_fingerprint(call), base.__name__: None, "ArraysCache": None}
    if shared:
        functions.update(_update_conv_cache = "211b874807bacf2b", _next_conv_state = "74c90e905196ad79")
    else:
        functions[base.__name__ + "._convolve_projected"] = "01cc6077d4f8c6e9"
    contract = {
        call.__module__: functions,
        cache_type.__module__: {
            cache_type.__name__ + ".__getitem__": "9a891bb550d96dd2",
            cache_type.__name__ + ".__setitem__": "b78c7b6d0b6aa031",
        },
    }
    if not shared:
        contract[cache_type.__module__][cache_type.__name__ + ".advance"] = "f636f00bee827a1f"
    bindings = _resolved_bindings(contract, report = False)
    if (not bindings or namespace.get("mx") is not mx
            or getattr(sys.modules.get(call.__module__), base.__name__, None) is not base
            or (shared and namespace["_update_conv_cache"].__globals__ is not namespace)):
        return None
    method = "__call__" if shared else "_convolve_projected"
    original = getattr(base, method)
    adapted = _conv_tail_writer(original, shared)
    params = tuple(inspect.signature(original).parameters)[1:]
    cache_arg, mask_arg = params.index("cache"), params.index("mask")

    if shared:
        update = namespace["_update_conv_cache"]
        adapted_update = _conv_tail_update(update)

    def owns(self):
        owner = _CONV_TAIL_OWNERS.get(id(self))
        return (owner is not None and owner.module is self and type(self) is patched and owner.patched is patched
                and os.environ.get("UNSLOTH_MLX_COMPACT_CONV_STATE", "1") != "0")

    def dispatch(self, native, *args, **kwargs):
        if not owns(self):
            return native(*args, **kwargs)
        x = args[0] if args else kwargs[params[0]]
        if x.ndim != 3 or x.shape[1] <= 8 or self.training or not _bindings_intact(bindings):
            return native(*args, **kwargs)
        cache = args[cache_arg] if len(args) > cache_arg else kwargs.get("cache")
        mask = args[mask_arg] if len(args) > mask_arg else kwargs.get("mask")
        if (type(cache) is not cache_type or mask is not None or cache.lengths is not None
                or getattr(cache, "is_speculating", False)):
            return native(*args, **kwargs)
        if not shared and (args[3] is not None or "advance" in vars(cache)):
            return native(*args, **kwargs)
        return adapted(write_tail, self, *args, **kwargs)

    def compact(self, tail, inputs):
        if type(tail) is not mx.array or tail.ndim != 3:
            return tail
        width = tail.shape[1]
        if (0 < width < inputs.shape[1] and tail.shape == (inputs.shape[0], width, inputs.shape[2])
                and tail.dtype == (mx.float32 if shared else mx.bfloat16)
                and inputs.size * tail.itemsize > 16384):
            with _CONV_TAIL_LOCK:
                if owns(self) and _bindings_intact(bindings):
                    return mx.take(tail, mx.arange(width), axis = 1)
        return tail

    def write_shared(native, self, cache, index, state, inputs, mask):
        if native is not update:
            return native(cache, index, state, inputs, mask)
        return adapted_update(compact, self, cache, index, state, inputs, mask)

    write_tail = write_shared if shared else compact

    def select(self, native):
        if (type(native) is MethodType and native.__func__ is original and native.__self__ is self
                and owns(self)):
            return functools.partial(dispatch, self, native)
        return native

    def projected_call(self, native, x, mask = None, cache = None, gdn_sink = None):
        if not owns(self):
            return native(x, mask, cache, gdn_sink)
        projected = self.in_proj(x)
        return self.out_proj(select(self, self._convolve_projected)(projected, mask, cache, gdn_sink))

    class BoundWrapper:
        def __get__(self, instance, owner):
            if instance is None:
                return super(patched, owner).__call__
            native = super(patched, instance).__call__
            if shared:
                return select(instance, native)
            if (type(native) is MethodType and native.__func__ is call and native.__self__ is instance
                    and owns(instance)):
                return functools.partial(projected_call, instance, native)
            return native

    patched = type("_CompactConvState", (base,), {"__call__": BoundWrapper()})
    return patched


@contextmanager
def compact_conv_state(model, *, _modules = None):
    """Give oversized causal-convolution tails their own storage during inference."""
    if (os.environ.get("UNSLOTH_MLX_COMPACT_CONV_STATE", "1") == "0" or not mx.metal.is_available()
            or mx.default_device() != mx.gpu or getattr(model, "_unsloth_mlx_distributed_parallel_mode", None)):
        yield model
        return
    changed, classes = [], {}
    try:
        with _CONV_TAIL_LOCK:
            for _, module in _fusion_modules(model, _modules):
                if not isinstance(module, nn.Module) or module.training:
                    continue
                owner = _CONV_TAIL_OWNERS.get(id(module))
                if owner is None:
                    if not (hasattr(module, "conv_idx") or hasattr(module, "L_cache")):
                        continue
                    base = type(module)
                    if base not in classes:
                        classes[base] = _conv_tail_class(base)
                    patched = classes[base]
                    if patched is None:
                        continue
                    owner = _ConvTailOwner(module, patched)
                    module.__class__ = patched
                    _CONV_TAIL_OWNERS[id(module)] = owner
                if type(module) is owner.patched:
                    owner.count += 1
                    changed.append((module, owner))
        yield model
    finally:
        with _CONV_TAIL_LOCK:
            for module, owner in reversed(changed):
                owner.count -= 1
                if owner.count == 0:
                    if type(module) is owner.patched:
                        module.__class__ = owner.patched.__base__
                    del _CONV_TAIL_OWNERS[id(module)]


@contextmanager
def exact_dilated_depthwise_conv(model, *, _modules = None):
    """Run dilated depthwise `nn.Conv1d` layers on a depthwise kernel, bit-identical to `mx.conv1d`.

    Each dtype and geometry is compared bit for bit against `mx.conv1d` before a layer is switched,
    and layers return to `nn.Conv1d` when the last scope holding them exits.
    """
    changed = []
    try:
        with _DEPTHWISE_CONV_LOCK:
            if mx.metal.is_available() and not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None):
                bindings = None
                for _, module in _fusion_modules(model, _modules):
                    if not isinstance(module, nn.Module):
                        continue
                    if module.__dict__.get("_unsloth_depthwise_scopes"):
                        module._unsloth_depthwise_scopes += 1
                        changed.append(module)
                        continue
                    if not _depthwise_conv_eligible(module):
                        continue
                    if bindings is None:
                        bindings = _resolved_bindings(_DEPTHWISE_CONV_CONTRACT) or ()
                    try:
                        if not bindings or not _depthwise_conv_verified(module.weight.dtype, *module.weight.shape[:2],
                                                                        module.dilation):
                            continue
                    except RuntimeError as error:  # nothing was cached, so a later scope retries
                        _unless_failed_buffer(error)
                        continue
                    module.__class__ = _depthwise_conv_class(bindings)
                    module._unsloth_depthwise_scopes = 1
                    changed.append(module)
        yield model
    finally:
        with _DEPTHWISE_CONV_LOCK:
            for module in reversed(changed):
                module._unsloth_depthwise_scopes -= 1
                if not module._unsloth_depthwise_scopes:
                    del module._unsloth_depthwise_scopes
                    if _DEPTHWISE_CONV_CLASS and type(module) is _DEPTHWISE_CONV_CLASS[0]:
                        module.__class__ = nn.Conv1d


@contextmanager
def speculative_call(model, *, _modules = None):
    """Mark the language models and routed-expert blocks of a call that verifies drafts. What pays only there checks the
    mark, each path bitwise equal to the one it replaces, so a plain generation keeps its own route and cost."""
    marked = []
    try:
        with _VERIFY_LOCK:
            for _, module in _fusion_modules(model, _modules):
                state = getattr(module, "__dict__", {})
                if "_unsloth_moe_routed" in state or "_unsloth_verify_scopes" in state:
                    state["_unsloth_speculative_call"] = state.get("_unsloth_speculative_call", 0) + 1
                    marked.append(state)
        yield model
    finally:
        with _VERIFY_LOCK:
            for state in marked:
                state["_unsloth_speculative_call"] -= 1
                if not state["_unsloth_speculative_call"]:
                    del state["_unsloth_speculative_call"]


class InferenceScope(NamedTuple):
    """`serves`: call traits that admit it (empty admits all). `opt_in`: env switch that must be "1".
    `int8_prefill` / `ane_prefill`: pass the generation's Int8 / Neural Engine Prefill decision as the second argument.
    `speculative`: entered only by a call naming that trait, which None does not. `fast_verify`: entered only under the
    generation's Fast Verify decision. `per_generation`: entered around each generation even on an inference-only
    model, as it swaps modules the idle model must hold stock. New fields go last: callers build these positionally."""
    enter: Callable
    serves: frozenset = frozenset()
    opt_in: str = None
    int8_prefill: bool = False
    ane_prefill: bool = False
    speculative: bool = False
    fast_verify: bool = False
    per_generation: bool = False

    @property
    def name(self):
        return self.enter.__name__

    def admits(self, call):
        if self.opt_in is not None and os.environ.get(self.opt_in) != "1":
            return False
        if self.speculative:
            return call is not None and "speculative" in call
        return call is None or not self.serves or not self.serves.isdisjoint(call)


# The model families the exact speculative scopes serve.
SPECULATIVE_FAMILIES = {
    "qwen3_5": SpeculativeFamily(
        language = "mlx_vlm.models.qwen3_5.language", target = "_EXACT_SPECULATIVE_VERIFIER",
        module = "mlx_vlm.models.qwen3_5.speculative_verifier", forward = "Qwen3_5BatchInvariantForward",
        entry = "verify", submit_layers = True, contract = _EXACT_VERIFY_CONTRACT,
        gdn_layer = "Qwen3_5GatedDeltaNet", gdn_norm = "Qwen3_5RMSNormGated", gdn_contract = _VERIFY_GDN_CONTRACT,
        gdn_qk_eps = _qwen3_5_qk_eps, capabilities = {"attention": _EXACT_ATTENTION_CONTRACT, "lanes": {},
                                                       "invariant_attention": _INVARIANT_ATTENTION_CONTRACT,
                                                       "tree_verify": _TREE_VERIFY_CONTRACT,
                                                       "verify_norm": _VERIFY_NORM_CONTRACT, "verify_ffn": _VERIFY_FFN_CONTRACT}),
    "qwen4_exp": SpeculativeFamily(
        language = "mlx_vlm.models.qwen4_exp.language", target = "_QWEN4_BATCH_INVARIANT_FORWARD",
        module = "mlx_vlm.models.qwen4_exp.language", forward = "Qwen4ExpBatchInvariantForward",
        entry = "__call__", submit_layers = False, contract = _QWEN4_FORWARD_CONTRACT,
        gdn_layer = "Qwen4ExpGatedDeltaNet", gdn_norm = "Qwen4ExpRMSNormGated", gdn_contract = _QWEN4_VERIFY_GDN_CONTRACT,
        gdn_qk_eps = _qwen4_qk_eps, gdn_l2 = True, capabilities = {"attention": _QWEN4_ATTENTION_CONTRACT, "lanes": {},
                                                                   "layer_taps": _QWEN4_TAPS_CONTRACT,
                                                                   "tree_verify": _QWEN4_TREE_VERIFY_CONTRACT},
        causal_mask = _qwen4_causal_mask),
}
# Model type -> language module whose speculative calls take lane projections with no exact verifier (Gemma 4 measured slower).
LANE_FAMILIES = {"inkling2": "mlx_vlm.models.inkling2.language", "inkling2_loop": "mlx_vlm.models.inkling2.language"}


# Outermost first; every generation path (Studio included) enters these. A scope that is not bitwise stock
# and not measured at least as accurate as stock against an fp32 reference (max and mean error) sets `opt_in`, or takes
# a decision that defaults off.
# Call traits: "batch", "speculative" (drafts verified in blocks), "vision" (mlx-vlm), "audio".
INFERENCE_SCOPES = [
    InferenceScope(fused_moe_gate_up),
    InferenceScope(fused_decode_conv_silu),
    InferenceScope(fused_residual_norm),
    InferenceScope(fused_moe_router),
    InferenceScope(fused_moe_routed_experts),
    InferenceScope(nax_quantized_linear, int8_prefill = True),
    InferenceScope(dense_prefill_linear),
    InferenceScope(native_window_attention),
    InferenceScope(singleton_quantized_decode, speculative = True),
    InferenceScope(ane_prefill_mlp, ane_prefill = True),
    InferenceScope(fused_packed_gated_delta),
    InferenceScope(fused_qsa_attention),
    InferenceScope(fast_qsa_prefill),
    InferenceScope(fused_qwen4_prefill),
    InferenceScope(fused_qwen4_decode),
    InferenceScope(fused_residual_norm_handoff),
    # qwen4_exp decodes on the forward its verify blocks run on, so every generation holds this one.
    InferenceScope(exact_batch_invariant_decode),
    InferenceScope(exact_speculative_verify, serves = frozenset({"speculative"})),
    InferenceScope(speculative_call, speculative = True),
    InferenceScope(row_invariant_lane_projections, speculative = True, fast_verify = True),
    InferenceScope(row_invariant_attention, speculative = True, fast_verify = True),
    InferenceScope(row_invariant_tree_verify, speculative = True, fast_verify = True),
    InferenceScope(target_head_precision, speculative = True, fast_verify = True, per_generation = True),
    InferenceScope(fast_qwen4_hc, speculative = True, fast_verify = True),
    InferenceScope(fused_verify_attention, serves = frozenset({"speculative"})),
    InferenceScope(fused_decode_attention),
    InferenceScope(exact_ple_row_reads),
    InferenceScope(resident_ple_lookup),
    InferenceScope(exact_qsa_trim),
    InferenceScope(exact_padded_row_decode),
    InferenceScope(exact_dilated_depthwise_conv),
    InferenceScope(compact_conv_state),
]


@contextmanager
def inference_scopes(model, call = None, *, int8_prefill = None, ane_prefill = None, fast_verify = None, on_error = None,
                     _modules = None):
    """Hold the registered scopes that serve `call`, an iterable of call traits; None serves any generation, short of
    the scopes only a call naming "speculative" enters.

    Traits this zoo does not know are ignored. A scope that raises on entry propagates unless `on_error` is
    given: then `on_error(name, error)` runs and, if it returns, the generation continues without that scope.

    `fast_verify=True`, or `UNSLOTH_MLX_FAST_VERIFY=1` when it is None, runs every speculative speedup that changes
    decode bits, in a call naming "speculative": projections and reductions may round differently from stock.
    A plain generation otherwise stays stock, except on a model packed for Fast Verify, whose multi-row
    projections are accuracy-screened rather than bitwise in every call. The outermost scope decides; a model with
    a drafter keeps what `companion_drafter(fast_verify = ...)` pinned and a model holding packed layouts keeps Fast Verify
    while it holds them, each refusing the opposite request; an explicit `pin_fast_verify(model, False)` retires the
    `UNSLOTH_MLX_FAST_VERIFY` default for that model.
    `fast_verify_available(model)` says whether it takes effect here.

    A model marked by `serve_inference_only` keeps the scopes entered between calls (see there).
    """
    if call is not None:
        call = frozenset((call,) if isinstance(call, str) else call)
    decided = _fast_verify_decision(model, fast_verify)
    if fast_verify is not None and not fast_verify and not decided and repack.holds_repacked(model, _modules):
        raise ValueError("this model was packed for fast_verify = True. "
                         "Call pin_fast_verify(model, False) or reload the model to change that")
    resident = getattr(model, "__dict__", {}).get(_RESIDENT_SCOPES)
    if resident is None:
        with ExitStack() as stack:
            _enter_scopes(stack, model, call, int8_prefill, ane_prefill, decided, on_error, _modules)
            yield model
        return
    with resident.lock:
        if resident.evaluated != resident.version() and not getattr(model, "training", True) and callable(getattr(model, "eval", None)):
            # Modules installed since the last change may be training: eval again, as serve_inference_only did.
            model.eval()
            resident.evaluated = resident.version()
        if _modules is None:
            if resident.modules is None or resident.modules[0] != resident.version():
                resident.modules = (resident.version(), tuple(_fusion_modules(model, None)))
            _modules = resident.modules[1]
    int8_prefill = resident.int8_prefill if int8_prefill is None else int8_prefill
    ane_prefill = resident.ane_prefill if ane_prefill is None else ane_prefill
    # A refusal kept for one `on_error` handler is not reused by another handler or by a caller that raises.
    key = (tuple(_admitted(call, decided)), int8_prefill, ane_prefill, decided, on_error, str(mx.default_device()),
           tuple(sorted(item for item in os.environ.items() if item[0].startswith("UNSLOTH_MLX"))))
    # Held per generation, not by the kept scopes: between generations the next one decides afresh.
    _hold_fast_verify(model, decided)
    enter = functools.partial(_enter_scopes, model = model, call = call, int8_prefill = int8_prefill,
                              ane_prefill = ane_prefill, decided = decided, on_error = on_error, modules = _modules)
    try:
        with layer_tap_requests(), resident.serving(key, functools.partial(enter, kept = True)), ExitStack() as stack:
            enter(stack, kept = False)
            yield model
    finally:
        _release_fast_verify(model)


def _admitted(call, decided):
    return (scope for scope in INFERENCE_SCOPES if scope.admits(call) and not (scope.fast_verify and not decided))


def _enter_scopes(stack, model, call, int8_prefill, ane_prefill, decided, on_error, modules, kept = None):
    """`kept`: None enters every scope; True those an inference-only model keeps entered, False the rest."""
    modules = tuple(_fusion_modules(model, modules))
    if kept is None:
        # Held before any scope enters, so a scope that steps aside for it sees it.
        _hold_fast_verify(model, decided)
        stack.callback(_release_fast_verify, model)
    token = _KEPT_ENTRY.set(True) if kept else None
    try:
        for scope in _admitted(call, decided):
            if kept is not None and kept == scope.per_generation:
                continue
            args = (int8_prefill,) if scope.int8_prefill else (ane_prefill,) if scope.ane_prefill else ()
            try:
                stack.enter_context(scope.enter(model, *args, _modules = modules))
            except Exception as error:
                if on_error is None:
                    raise
                on_error(scope.name, error)
    finally:
        if token is not None:
            _KEPT_ENTRY.reset(token)


_RESIDENT_SCOPES = "_unsloth_resident_scopes"
# Set while kept scopes enter, so per-generation guards step aside: kept settings must last across generations.
_KEPT_ENTRY = contextvars.ContextVar("unsloth_kept_scope_entry", default = False)


class _ResidentScopes:
    def __init__(self, int8_prefill, ane_prefill):
        self.lock = RLock()
        self.int8_prefill, self.ane_prefill = int8_prefill, ane_prefill
        self.stamp, self.depth, self.key, self.stack, self.context, self.held = 0, 0, None, None, None, ()
        self.model_bytes = None
        self.modules = None
        self.evaluated = self.version()

    def version(self):
        # Repack bumps its epoch on any change to a repacked projection.
        return self.stamp, repack._live_epoch[0]

    def _leave(self):
        stack, self.stack, self.key = self.stack, None, None
        if stack is not None:
            self.context.run(stack.close)

    def invalidate(self):
        with self.lock:
            self.stamp += 1
            self.modules = None
            if not self.depth:
                self._leave()

    @contextmanager
    def serving(self, key, enter):
        with self.lock:
            resident = self.stack is not None and self.key == (key, self.version())
            if not resident and not self.depth:
                self._leave()
                # Entered in an empty context: any thread may leave them, and no caller's values are inherited.
                stack, context = ExitStack(), contextvars.Context()
                try:
                    context.run(enter, stack)
                except BaseException:
                    context.run(stack.close)
                    raise
                self.stack, self.context, self.key, resident = stack, context, (key, self.version()), True
                self.held = tuple(context.items())
            self.depth += resident
            held = self.held if resident else ()
        tokens = [var.set(value) for var, value in held]
        if not resident:
            with ExitStack() as stack:
                enter(stack)
                yield
            return
        try:
            yield
        except BaseException:
            with self.lock:
                self.stamp += 1
            raise
        finally:
            try:
                for (var, _), token in reversed(tuple(zip(held, tokens))):
                    var.reset(token)
            finally:
                with self.lock:
                    self.depth -= 1
                    if not self.depth and self.key is not None and self.key[1] != self.version():
                        self._leave()


_WIRED_LIMIT_BODY = "1ee89cc349d103a9"   # mlx_vlm.generate.common.wired_limit


def _sized_wired_limit(wired_limit, model, streams):
    """mlx-vlm's `wired_limit` sizing an inference-only model once per change, not per call; else None."""
    resident = getattr(model, "__dict__", {}).get(_RESIDENT_SCOPES)
    try:
        if resident is None or _ast_fingerprint(wired_limit.__wrapped__) != _WIRED_LIMIT_BODY:
            return None
    except (AttributeError, OSError, TypeError, SyntaxError):
        return None
    with resident.lock:
        if resident.model_bytes is None or resident.model_bytes[0] != resident.version():
            from mlx.utils import tree_reduce

            resident.model_bytes = (resident.version(), tree_reduce(
                lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc, model, 0))
        model_bytes = resident.model_bytes[1]
    return _wired_limit_of(model_bytes, streams)


@contextmanager
def _wired_limit_of(model_bytes, streams):
    if not mx.metal.is_available():
        yield
        return
    max_rec_size = mx.device_info()["max_recommended_working_set_size"]
    if model_bytes > 0.9 * max_rec_size:
        print(f"[WARNING] Generating with a model that requires {model_bytes // 2**20} MB "
              f"which is close to the maximum recommended size of {max_rec_size // 2**20} "
              "MB. This can be slow. See the documentation for possible work-arounds: "
              "https://github.com/ml-explore/mlx-lm/tree/main#large-models")
    old_limit = mx.set_wired_limit(max_rec_size)
    try:
        yield
    finally:
        if streams is not None:
            for stream in streams:
                mx.synchronize(stream)
        else:
            mx.synchronize()
        mx.set_wired_limit(old_limit)


def serve_inference_only(model, *, int8_prefill = None, ane_prefill = None):
    """Put `model` in eval mode and mark it as serving generations only, until `release_inference_only(model)`;
    marking it again replaces the earlier mark. Nothing may change its weights, modules, training mode or routing
    decisions between generations except after `invalidate_inference_scopes(model)` (zoo's repacking, restores,
    `pin_fast_verify` and `release_ane_prefill` do so themselves). Generations then keep their scopes entered, and the
    next one entering the same scopes reuses them; fusions keep their call-time checks. A first generation entered inside
    a scope held directly on the model (such as `nax_quantized_linear`) keeps that scope's decisions.
    `int8_prefill` / `ane_prefill` decide Int8 and Neural Engine Prefill for generations that leave them None."""
    if not hasattr(model, "__dict__"):
        raise TypeError("serve_inference_only needs a module")
    release_inference_only(model)
    model.eval()
    model.__dict__[_RESIDENT_SCOPES] = _ResidentScopes(int8_prefill, ane_prefill)


def invalidate_inference_scopes(model):
    """Exit the scopes an inference-only model keeps entered (at once, or as the generation holding them ends),
    so the next generation enters afresh. Call before changing the model outside a generation."""
    resident = getattr(model, "__dict__", {}).get(_RESIDENT_SCOPES)
    if resident is not None:
        resident.invalidate()


def release_inference_only(model):
    """Undo `serve_inference_only`: exit the kept scopes and enter them per generation again."""
    resident = getattr(model, "__dict__", {}).get(_RESIDENT_SCOPES)
    if resident is not None:
        resident.invalidate()
        model.__dict__.pop(_RESIDENT_SCOPES, None)


_WARM_PROMPT = 64  # reaches MoE's sorted route (64 routes) and Int8 Prefill (17 rows)


def _warm_verify_moe(model, **scopes):
    """Settle each MoE layer geometry's verify-width checks, so none lands in a speculative reply."""
    if (os.environ.get("UNSLOTH_MLX_VERIFY_MOE", "1") == "0"
            or not getattr(model, "_unsloth_speculates", False)):
        return
    language = sys.modules.get("mlx_vlm.models.qwen4_exp.language")
    target = getattr(language, "_QWEN4_BATCH_INVARIANT_FORWARD", None)
    if target is None:
        return
    from .generate import generation_mode

    with generation_mode(model, call = ("batch", "speculative"), **scopes):
        base = getattr(type(target), "_unsloth_verify_native", None)
        if base is None:
            return
        outer = (getattr(_VERIFY_STATE, "serving", False),
                 getattr(_VERIFY_STATE, "plain_decode", False))
        try:
            _VERIFY_STATE.serving, _VERIFY_STATE.plain_decode = True, False
            settled = set()
            for _, block in model.named_modules():
                experts = vars(block).get("_unsloth_moe_routed")
                if experts is None or not experts.verify_enabled:
                    continue
                try:
                    with _plain_moe_verify_rows():
                        plan = _plain_moe_plan(block, experts, 2)
                except (RuntimeError, ValueError, TypeError) as error:
                    _unless_failed_buffer(error)
                    continue
                if plan is None or plan.geometry in settled:
                    continue
                device, widths = mx.default_device().type, range(2, _VERIFY_FUSED_ROWS + 1)
                for rows in widths:
                    if ((plan.geometry, rows), device) in _PLAIN_MOE_VERDICTS:
                        continue
                    x = mx.random.normal((1, rows, plan.hidden), key = mx.random.key(rows)).astype(plan.dtype)
                    try:
                        mx.eval(experts.verify(block, x, lambda: base._feed_forward(target, block, x), target))
                    except (RuntimeError, ValueError, TypeError) as error:
                        _unless_failed_buffer(error)
                if all(experts.verify_plans.get(rows) is None or ((plan.geometry, rows), device) in _PLAIN_MOE_VERDICTS
                       for rows in widths):
                    settled.add(plan.geometry)
        finally:
            _VERIFY_STATE.serving, _VERIFY_STATE.plain_decode = outer


def warm_inference(model, int8_prefill = None, ane_prefill = None, fast_verify = None, *,
                   verify_batch_size = 1, verify_max_width = None):
    """Prepare the target's packed readers and generate two greedy tokens to warm the inference scopes.
    Partial occupancy can still run first-use checks."""
    # Warmed without the kept scopes, so the checks see the modules' own classes.
    resident = getattr(model, "__dict__", {}).pop(_RESIDENT_SCOPES, None)
    if resident is not None:
        int8_prefill = resident.int8_prefill if int8_prefill is None else int8_prefill
        ane_prefill = resident.ane_prefill if ane_prefill is None else ane_prefill
        resident.invalidate()
    try:
        _warm_inference(model, int8_prefill, ane_prefill, fast_verify, verify_batch_size, verify_max_width)
    finally:
        if resident is not None:
            model.__dict__[_RESIDENT_SCOPES] = resident


def _warm_inference(model, int8_prefill, ane_prefill, fast_verify, verify_batch_size, verify_max_width):
    speculates = getattr(model, "_unsloth_speculates", False)   # set by building a drafter for it
    if _fast_verify_decision(model, fast_verify):
        _hold_fast_verify(model, True)
        try:
            repack.repack_target(model)
        finally:
            _release_fast_verify(model)
    scopes = dict(int8_prefill = int8_prefill, ane_prefill = ane_prefill, fast_verify = fast_verify)
    with inference_scopes(model, ("speculative",), **scopes) if speculates else nullcontext():
        model.generate(mx.arange(1, _WARM_PROMPT + 1)[None], max_tokens = 2, do_sample = False, **scopes)
    _warm_qmv_rows(model)
    _warm_verify_moe(model, **scopes)
    _warm_verify_gdn(model)
    if speculates:
        from .speculative import warm_speculative_rounds

        warm_speculative_rounds(model)
    if verify_batch_size > 1 and (speculates or verify_max_width is not None):
        from .speculative import _warm_batched_verify

        _warm_batched_verify(model, verify_batch_size, verify_max_width, fast_verify)
    gc.collect()


def _warm_verify_gdn(model):
    """Build the fused verify block's pipeline for each linear-attention layer shape, and settle each block width's
    and each pair of widths' bitwise checks through the verifier for a model a drafter was built for: either would
    otherwise land in the first speculative replies."""
    # Whether a layer class takes the L2 q/k norm.
    speculates = getattr(model, "_unsloth_speculates", False)
    # A family decoding on its verify forward launches the block only in speculative calls.
    l2_of = {getattr(sys.modules.get(family.language), family.gdn_layer, None): family.gdn_l2
             for family in SPECULATIVE_FAMILIES.values() if speculates or family.entry == "verify"}
    l2_of.pop(None, None)
    if (not l2_of or os.environ.get("UNSLOTH_MLX_FUSED_GDN_VERIFY") == "0" or not hasattr(model, "named_modules")
            or mx.default_device() != mx.gpu or not _verify_gdn_kernel()):
        return
    shapes = {}
    for _, layer in model.named_modules():
        l2 = l2_of.get(type(layer))
        if (l2 is not None and layer.head_k_dim == layer.head_v_dim == 128
                and not layer.num_v_heads % layer.num_k_heads and layer.conv1d.weight.dtype in (mx.bfloat16, mx.float16)):
            shapes.setdefault((layer.conv1d.weight.dtype, layer.A_log.dtype, layer.dt_bias.dtype, layer.conv_kernel_size,
                               layer.num_k_heads, layer.num_v_heads, l2,
                               getattr(layer.norm, "activation", None) == "sigmoid"), layer)
    for shape, layer in list(shapes.items()):
        dtype, K, Hv, D, length = shape[0], layer.conv_kernel_size, layer.num_v_heads, layer.head_v_dim, 3
        gates = mx.zeros((1, length, Hv), dtype)
        try:
            mx.eval(_verify_gdn_block(
                mx.zeros((1, K - 1 + length, layer.conv_dim), dtype), layer.conv1d.weight.reshape(layer.conv_dim, K),
                gates, gates, layer.A_log, layer.dt_bias, mx.zeros((1, length, Hv, D), dtype), layer.norm.weight, 1e-6,
                layer.norm.eps, mx.zeros((1, Hv, D, D), mx.float32), layer.num_k_heads, l2 = shape[-2],
                sigmoid = shape[-1]))
        except (RuntimeError, ValueError) as error:
            _unless_failed_buffer(error)
            del shapes[shape]  # its blocks keep the verifier's ops
    if speculates:
        for name, family in SPECULATIVE_FAMILIES.items():
            with _exact_forwards(model, (name,), None):
                _settle_verify_gdn(model, getattr(sys.modules.get(family.language), family.target, None), shapes)


def _settle_verify_gdn(model, verifier, shapes):
    caches = sys.modules.get("mlx_vlm.models.cache")
    served = {id(layer) for _, owner in model.named_modules() if vars(owner).get("_unsloth_verify_scopes")
              for _, layer in owner.named_modules()}
    transactions, widths = sys.modules.get("mlx_vlm.speculative.cache_state"), range(2, _VERIFY_GDN_MAX_ROWS + 1)
    if caches is None or transactions is None or not hasattr(type(verifier), "_unsloth_verify_native"):
        return
    outer = getattr(_VERIFY_STATE, "serving", False), getattr(_VERIFY_STATE, "tapes", None)

    def fresh(layer, dtype, seed):
        cache, key = caches.ArraysCache(2), mx.random.key(seed)
        cache[0] = mx.random.normal((1, layer.conv_kernel_size - 1, layer.conv_dim), key = key).astype(dtype)
        cache[1] = mx.random.normal((1, layer.num_v_heads, layer.head_v_dim, layer.head_k_dim), key = key) * 0.1
        return cache

    def verified(layer, dtype, cache, length, keep):
        transaction, key = transactions.start_speculative_cache([cache], length), mx.random.key(length)
        _VERIFY_STATE.tapes = []
        mx.eval(verifier._gated_delta(layer, mx.random.normal((1, length, layer.hidden_size), key = key)
                                      .astype(dtype), None, cache))
        if keep and _VERIFY_STATE.tapes:
            transaction.__class__ = _taped_transaction_class(type(transaction))
            transaction._unsloth_tapes = _VERIFY_STATE.tapes
        transaction.commit(keep) if keep else transaction.abort()
    try:
        _VERIFY_STATE.serving = True
        for (dtype, *_), layer in shapes.items():
            if id(layer) not in served:
                continue
            for length in widths:
                verified(layer, dtype, fresh(layer, dtype, length), length, 0)
            # Then a block after each partly retained width, which folds that width's replay.
            for first, length in itertools.product(widths, widths):
                cache = fresh(layer, dtype, first)
                verified(layer, dtype, cache, first, 1)
                verified(layer, dtype, cache, length, 0)
    finally:
        _VERIFY_STATE.serving, _VERIFY_STATE.tapes = outer


def _warm_qmv_rows(model):
    """Settle `_qmv_rows_kernel` for the projections of every language model the multi-row scopes serve, for a model a
    drafter was built for."""
    if not getattr(model, "_unsloth_speculates", False) or os.environ.get("UNSLOTH_MLX_VERIFY_QMV_ROWS") == "0":
        return
    with exact_speculative_verify(model), exact_batch_invariant_decode(model):
        served = [language for _, language in model.named_modules() if vars(language).get("_unsloth_verify_scopes")]
        fp_formats = set()
        for p in {id(p): p for language in served for _, p in language.named_modules()
                  if isinstance(p, nn.QuantizedLinear) and not isinstance(p, repack.RepackedRecordLinear)}.values():
            if p.mode in _FP_QMV_MODES:
                w, fmt = p.get("weight"), (p.mode, p.group_size, p.bits)
                if fmt in _FP_QMV_FORMATS and isinstance(w, mx.array) and w.ndim == 2:
                    fp_formats.add((p.group_size, p.bits))
            else:
                _qmv_rows_kernel(p)
    if fp_formats and mx.default_device() == mx.gpu and (header := _fp_qmv_header()) is not None:
        tiled = not nax.nax_available()
        for group_size, bits in sorted(fp_formats):
            matmul.compile_fp_qmv_rows(header, group_size, bits, tiled)


_MOE_PACK_MRO = _PackedMoEGateUp.__mro__
_MOE_PACK_METHODS = {name: fn for name, fn in vars(_PackedMoEGateUp).items() if isinstance(fn, FunctionType)}
_MOE_PACK_BINDINGS = _moe_dispatch_bindings((_PackedMoEGateUp,),
    (*_moe_dispatch_bindings.__defaults__[0], *_MOE_PACK_METHODS,
     *(name for fn in _MOE_PACK_METHODS.values() for name in fn.__code__.co_names)))
_MOE_PACK_BINDINGS += tuple({(id(fn.__globals__), name): (fn.__globals__, name, fn.__globals__[name])
                            for fn in _MOE_PACK_METHODS.values() for name in fn.__code__.co_names
                            if name in fn.__globals__}.values())
