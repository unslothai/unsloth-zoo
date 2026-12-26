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

"""Head-aware multi-GPU device map planner.

Why this exists
---------------
When a quantised causal LM or vision-LM is split over several GPUs, the tail of
the model (final norm + output head) lands on the *last* card that the layout
walk touches. Anything that materialises a full-vocabulary logit tensor then has
to allocate `rows x vocab` on that same card:

* TRL / Unsloth GRPO calls
  `unsloth_zoo.rl_replacements.chunked_hidden_states_selective_log_softmax`,
  which builds `chunk_rows x vocab` logits in the compute dtype and then a
  float32 copy of them.
* On a 200k-token vocabulary that is hundreds of MB per chunk, on top of the
  weights already resident on that card.

`device_map="auto"` / `"balanced"` splits the weights *evenly*, so the head's
card ends up with the same weight load as every other card and no room for the
logits. `device_map="sequential"` fills greedily, but accelerate only reserves
`max_layer_size` on GPU 0 (`main_devices = [gpus[0], "cpu"]`), never on the card
that actually holds the head.

Capping the head's card with `max_memory` does not work either: accelerate's
allocator never backtracks to an earlier device, so once the capped card is
full the remaining modules (the head itself, typically) are pushed to `"cpu"` /
`"disk"`, and bitsandbytes then refuses to load with

    ValueError: Some modules are dispatched on the CPU or the disk.

This module therefore builds an **explicit** `device_map` dict: every split unit
of the model is named and pinned to a GPU, so accelerate has no freedom to spill.

Core idea
---------
Reserve headroom on whichever device holds the output head, sized from the real
vocabulary width and the real per-chunk row count, and hand out the rest of the
slack as an activation budget for every device (``free_space_policy="balanced"``,
the default). ``free_space_policy="head_max"`` instead fills the non-head cards as
far as they go, which maximises head free space but can starve GPU 0.

Caveat, measured: activations follow layers. Moving decoder layers off the head's
card raises the other card's peak by more than the weight it gained (about
0.55 GiB per layer for a 4 x 640-token GRPO step on a 30B 4-bit model, against
about 0.27 GiB saved
on the head card). On a vision-LM whose GPU 0 also holds the vision tower, the input
embedding and the generation KV cache, pass ``activation_reserve_bytes`` as a
per-device mapping built from measurements instead of trusting the equal split.

Formula (see :func:`logit_headroom_bytes`), with ``s = logit dtype itemsize``::

    per_chunk = rows_per_chunk * vocab * (s + 4)          # logits + float32 copy
              + rows_per_chunk * vocab * s   if logit_scaled      # scaled copy
              + rows_per_chunk * vocab * s   if softcapped        # tanh temporary
              + rows_per_chunk * vocab * 4   if temperature != 1  # 2nd fp32 buffer
              + rows_per_chunk * vocab * 4   if retained_rows      # backward grad buffer
    retained  = retained_rows  * vocab * (4 + (s if softcapped else 0))
    headroom  = per_chunk + retained + safety_bytes

* ``rows_per_chunk * vocab * s`` is ``chunk_hidden @ lm_head.T``.
* ``+ 4`` bytes/element is the ``chunk_logits.to(torch.float32)`` copy, which is
  live at the same time as the low-precision tensor it was copied from.
* the scaling term is the out-of-place ``chunk_logits * logit_scale_multiply``
  (or ``/ logit_scale_divide``), which is live alongside the tensor it reads.
* the softcap term is the ``logit_softcapping * tanh(x / logit_softcapping)``
  temporary, which is also the tensor autograd saves for the tanh backward.
* ``retained_rows`` is the autograd case: when the log-softmax is
  differentiated, the float32 logits of *every* chunk (plus the saved tanh
  output when softcapping is on) stay alive until backward, so the retained
  term scales with ``total_rows``, not with ``rows_per_chunk``. Chunking does
  not help there. Pass ``retained_rows=0`` for a ``torch.no_grad()`` /
  reference-model pass.

Usage
-----
    from unsloth_zoo.device_map_planner import plan_device_map_for_pretrained

    plan = plan_device_map_for_pretrained(
        "unsloth/Qwen3-14B-unsloth-bnb-4bit",
        max_memory     = {0: "14GiB", 1: "14GiB"},
        vocab_size     = None,          # read from the config
        rows_per_chunk = 128,
        retained_rows  = 0,
    )
    if plan is None:                    # single GPU, nothing to plan
        device_map = "sequential"
    else:
        device_map = plan.device_map
        print(plan.describe())

    model, tok = FastModel.from_pretrained(..., device_map = device_map)

Degradation contract
--------------------
* 0 or 1 usable GPU  -> returns ``None``; the caller keeps its current
  behaviour (``"auto"`` / ``"sequential"`` / single device).
* enough memory      -> a plan that is a strict superset of what
  ``"sequential"`` would have done, with the head's card deliberately
  under-filled.
* not enough memory  -> raises :class:`DeviceMapInfeasible` with the exact
  numbers. It never silently offloads to CPU or disk.

Model agnostic
--------------
Nothing here is specific to one architecture:

* split granularity comes from ``model._no_split_modules`` (falling back to a
  scan of ``nn.ModuleList`` children),
* the head comes from ``model.get_output_embeddings()`` resolved back to its
  module name by identity,
* tied embeddings are detected from the config *and* by parameter identity, and
  the tied input embedding is pinned to the head's device; any other group of
  modules sharing a parameter is placed as one unit, since the size table counts
  a shared tensor once,
* multimodal projectors / final norms are just ordinary split units and are
  placed by the same greedy walk; non-text sub-model towers stay on one device
  (see :func:`_sub_model_towers`).
"""

from __future__ import annotations

import inspect
import logging
import os
import re
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

__all__ = [
    "DeviceMapInfeasible",
    "DeviceMapPlan",
    "detect_logit_transforms",
    "logit_headroom_bytes",
    "plan_device_map",
    "plan_device_map_for_pretrained",
    "build_meta_model",
    "BlockSwapPlan",
    "plan_block_swap",
]

_GiB = 1024 ** 3


class DeviceMapInfeasible(RuntimeError):
    """The model plus the requested head headroom does not fit on the GPUs."""


class _SearchExhausted(Exception):
    """Internal: the bounded exact-packing search hit its node budget."""


# --------------------------------------------------------------------------- #
# logit transform detection
# --------------------------------------------------------------------------- #
def _config_attr(holder, name, default = None):
    """``getattr`` that a hostile config cannot break out of.

    ``getattr``'s default only swallows ``AttributeError``, but a remote-code
    config can raise anything. Sub-configs left as plain dicts are read as dicts.
    """
    try:
        if isinstance(holder, Mapping):
            return holder.get(name, default)
        return getattr(holder, name, default)
    except Exception:
        return default


# On transformers 4.56.x get_text_config() returns self for T5Gemma, hiding decoder's cap.
_TEXT_CONFIG_ATTRS = ("text_config", "decoder", "text_encoder")


def _model_config(model_or_config):
    """The config, through the wrappers a training model arrives in.

    ``nn.Module.__getattr__`` resolves submodules, not plain attributes, so DDP
    and ``torch.compile`` wrappers have no ``.config``; unwrap those two. PEFT
    already forwards ``config``, and a config itself falls straight through.
    """
    obj = model_or_config
    for _ in range(4):
        config = _config_attr(obj, "config")
        if config is not None:
            return config
        inner = _config_attr(obj, "module")
        if inner is None:
            inner = _config_attr(obj, "_orig_mod")
        if inner is None or inner is obj:
            break
        obj = inner
    return model_or_config


# Own-head composites over a bare AutoModel tower never apply its logit_scale (absent in aya_vision,
# cohere2_vision), so none is credited; Granite Speech divides, Gemma 3n re-applies its cap.
_OWN_UNTRANSFORMED_HEAD = frozenset({"aya_vision", "cohere2_vision"})

# Config field -> which magnitude it contributes, by default.
_TRANSFORM_FIELDS = (
    ("logit_softcapping",
     ("final_logit_softcapping", "logits_soft_cap", "output_logit_soft_cap")),
    ("logit_scale_multiply",
     ("logit_scale", "lm_head_multiplier", "output_multiplier")),
    ("logit_scale_divide", ("logits_scaling",)),
)

# logits_scaling differs: Granite divides, HyperCLOVA X multiplies, MiniCPM3 scales pre-head.
_BUCKET_OVERRIDES = {
    ("logits_scaling", "hyperclovax"): "logit_scale_multiply",
    ("logits_scaling", "minicpm3"): None,
}


def _text_configs(config):
    """``config`` and every text sub-config it exposes, outermost first.

    Composites put the head's settings on a sub-config (Gemma 3 on
    ``text_config``, T5Gemma on ``decoder``). First holder to report a transform
    wins, so this order is the precedence order.
    """
    seen = [config]
    candidates = [_config_attr(config, name) for name in _TEXT_CONFIG_ATTRS]
    get_text_config = _config_attr(config, "get_text_config")
    if callable(get_text_config):
        try:
            candidates.append(get_text_config())
        except Exception:
            pass
    for candidate in candidates:
        # Identity, not equality: two sub-configs can compare equal.
        if candidate is None or any(candidate is s for s in seen):
            continue
        seen.append(candidate)
    return seen


def detect_logit_transforms(model_or_config) -> dict:
    """What the loss will do to the logits, read off the model config.

    The planner sizes a temporary for each of these and the GRPO loss applies
    them; both derive from here, or the reserve stops matching the allocation.

    Returns ``logit_softcapping``, ``logit_scale_multiply`` and
    ``logit_scale_divide``, ``0.0`` when the architecture does not use one:

    * ``final_logit_softcapping`` (Gemma 2/3/3n, T5Gemma, VaultGemma), its
      RecurrentGemma spelling ``logits_soft_cap`` and its xLSTM spelling
      ``output_logit_soft_cap``.
    * ``logit_scale`` multiplies (Cohere, Cohere 2), as do ``lm_head_multiplier``
      (Falcon-H1, on the ``lm_head`` call itself) and ``output_multiplier``
      (Muse Glimmer, which then soft caps as well).
    * ``logits_scaling`` divides (Granite and its MoE variants), except in
      HyperCLOVA X where it multiplies and MiniCPM3 where it scales the hidden
      states before the head and so is not a logit transform.

    Every scale field is applied unguarded in its ``forward``, so a no-op value
    like ``1.0`` still allocates the buffer and still owes the reserve.

    CLIP-style models also carry a ``logit_scale``, but it scales image-text
    similarity, not an output head, and is never what the planner is asked about.

    Never raises, short of ``KeyboardInterrupt`` and friends: an unreadable
    config or field is skipped on its own and reported as zero, leaving the
    caller on the behaviour it had before this existed.
    """
    zero = {
        "logit_softcapping": 0.0,
        "logit_scale_multiply": 0.0,
        "logit_scale_divide": 0.0,
    }
    try:
        config = _model_config(model_or_config)
        if config is None:
            return zero
        found = dict(zero)
        # A re-heading wrapper carries the tower's transforms without applying them, so only its own top-level config counts.
        own_head = _config_attr(config, "model_type") in _OWN_UNTRANSFORMED_HEAD
        for holder in _text_configs(config):
            if own_head and holder is not config:
                continue
            model_type = _config_attr(holder, "model_type")
            for key, names in _TRANSFORM_FIELDS:
                for name in names:
                    # Same spelling, different meaning in some families.
                    bucket = _BUCKET_OVERRIDES.get((name, model_type), key)
                    if bucket is None or found[bucket]:
                        continue
                    value = _config_attr(holder, name)
                    if value is None:
                        continue
                    try:
                        found[bucket] = float(value)
                    except Exception:
                        # Huge int: float() raises OverflowError, outer handler drops fields.
                        continue
                    break
        return found
    except Exception:
        return zero


# --------------------------------------------------------------------------- #
# headroom formula
# --------------------------------------------------------------------------- #
def logit_headroom_bytes(
    vocab_size: int,
    rows_per_chunk: int,
    *,
    logit_dtype: torch.dtype = torch.bfloat16,
    retained_rows: int = 0,
    softcapped: bool = True,
    logit_scaled: bool = False,
    temperature_scaled: bool = False,
    safety_bytes: int = 256 * 1024 ** 2,
) -> int:
    """Bytes that must stay free on the device holding the output head.

    Args:
        vocab_size: width of the output head (``lm_head.out_features``).
        rows_per_chunk: number of token rows the log-softmax materialises at
            once. For ``chunked_hidden_states_selective_log_softmax`` this is
            ``ceil(total_rows / chunks)``, or the ``TOKENS_PER_CHUNK`` cap if
            the caller enforces one.
        logit_dtype: dtype of the matmul output, i.e. the lm_head dtype.
        retained_rows: total rows whose logits stay alive until backward. ``0``
            under ``torch.no_grad()``; ``total_rows`` when the log-softmax is
            differentiated, because autograd keeps every chunk's saved tensors.
        softcapped: the caller passes a non-zero ``logit_softcapping``, adding a
            ``tanh`` temporary of the chunk shape (also saved for backward).
        logit_scaled: the caller passes a non-zero ``logit_scale_multiply`` or
            ``logit_scale_divide``. Both are out-of-place, so one more buffer of
            the chunk shape in the logit dtype is live before the float32 copy.
        temperature_scaled: the caller passes ``temperature != 1``, adding one
            more float32 buffer of the chunk shape.
        safety_bytes: allocator fragmentation / cuBLAS workspace slack. The
            default 256 MiB was chosen from measurements: the modelled terms
            below land within ~0.25 GiB of the observed allocator peak.

    Returns:
        Headroom in bytes.
    """
    if vocab_size <= 0 or rows_per_chunk <= 0:
        return int(safety_bytes)
    s = torch.empty((), dtype=logit_dtype).element_size()
    per_chunk = rows_per_chunk * vocab_size * (s + 4)
    if logit_scaled:
        per_chunk += rows_per_chunk * vocab_size * s
    if softcapped:
        per_chunk += rows_per_chunk * vocab_size * s
    if temperature_scaled:
        per_chunk += rows_per_chunk * vocab_size * 4
    if retained_rows:
        # Backward allocates one float32 gradient buffer of the chunk shape while every chunk's saved forward tensors are still resident.
        per_chunk += rows_per_chunk * vocab_size * 4
    retained = int(retained_rows) * vocab_size * (4 + (s if softcapped else 0))
    return int(per_chunk + retained + safety_bytes)


# --------------------------------------------------------------------------- #
# plan object
# --------------------------------------------------------------------------- #
# Plan notes warning that the load may still fail; DeviceMapPlan.summary keeps them visible.
_PLAN_RISK_NOTES = ("run out of memory", "device mismatch")


@dataclass
class DeviceMapPlan:
    """Result of :func:`plan_device_map`."""

    device_map: dict[str, int]
    head_module: str | None
    head_device: int
    headroom_bytes: int
    budgets: dict[int, int]
    """Per-device budget actually available to weights (after every reserve)."""
    raw_budgets: dict[int, int]
    """Per-device budget before any reserve, after the quantiser's own haircut."""
    weight_bytes: dict[int, int]
    activation_reserve_bytes: int
    """Largest reserve asked for. See ``activation_reserve_by_device`` for what
    the accepted packing actually kept, which is smaller wherever a per-device
    mapping was passed or an auto-derived reserve had to be relaxed."""
    total_weight_bytes: int
    no_split_module_classes: list[str]
    activation_reserve_by_device: dict[int, int] = field(default_factory=dict)
    """Reserve the accepted packing really kept free, per device."""
    tied_to_head: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    load_transient_by_device: dict[int, int] = field(default_factory=dict)
    """Room kept free per device for tensors merged while the checkpoint loads."""

    @property
    def free_bytes(self) -> dict[int, int]:
        """Budget minus placed weights, per device (what activations may use)."""
        return {d: self.raw_budgets[d] - self.weight_bytes.get(d, 0) for d in self.raw_budgets}

    def summary(self) -> str:
        """One line for the default load log; :meth:`describe` is the full table.

        Notes that warn the load itself may still fail (run out of memory, hit a device
        mismatch) follow on their own lines; the rest of the planner's working (budgets,
        reserves, headroom, quantizer haircuts) is only in :meth:`describe`.
        """
        placed = {d: w for d, w in sorted(self.weight_bytes.items()) if w > 0}
        where = ", ".join(f"cuda:{d} {w / _GiB:.2f} GiB" for d, w in placed.items())
        if not placed:
            line = "Unsloth: placed no weights on a GPU"
        elif len(placed) == 1:
            line = f"Unsloth: placed the model on 1 GPU: {where}"
        else:
            line = f"Unsloth: placed the model over {len(placed)} GPUs: {where}"
        if self.head_module and placed:
            line += f" ({self.head_module} on cuda:{self.head_device})"
        line += ". UNSLOTH_ENABLE_LOGGING=1 shows the full placement."
        risks = [f"Unsloth: note: {n}" for n in self.notes if any(m in n for m in _PLAN_RISK_NOTES)]
        return "\n".join([line] + risks)

    def describe(self) -> str:
        lines = [
            f"total weights      : {self.total_weight_bytes / _GiB:.3f} GiB",
            f"no_split classes   : {sorted(self.no_split_module_classes)}",
            f"output head        : {self.head_module} -> cuda:{self.head_device}",
            f"head headroom      : {self.headroom_bytes / _GiB:.3f} GiB",
            f"activation reserve : {self.activation_reserve_bytes / _GiB:.3f} GiB requested",
        ]
        if self.tied_to_head:
            lines.append(f"tied to head       : {self.tied_to_head}")
        for d in sorted(self.raw_budgets):
            w = self.weight_bytes.get(d, 0)
            kept = self.activation_reserve_by_device.get(d)
            lines.append(
                f"  cuda:{d}  budget {self.raw_budgets[d] / _GiB:6.2f} GiB"
                f"  weights {w / _GiB:6.3f} GiB"
                f"  free {(self.raw_budgets[d] - w) / _GiB:6.3f} GiB"
                + (f"  reserve {kept / _GiB:6.3f} GiB" if kept is not None else "")
                + ("   <- output head" if d == self.head_device else "")
            )
        lines.extend(f"note: {n}" for n in self.notes)
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# introspection helpers (all generic)
# --------------------------------------------------------------------------- #
def _parse_size(value: Any) -> int:
    """Accept 12345, "14GiB", "14GB", "500MiB"."""
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return int(value)
    s = str(value).strip()
    units = (("GIB", _GiB), ("MIB", 1024 ** 2), ("KIB", 1024),
             ("GB", 10 ** 9), ("MB", 10 ** 6), ("KB", 10 ** 3),
             ("B", 1))
    up = s.upper().replace(" ", "")
    for suffix, mult in units:
        if up.endswith(suffix):
            return int(float(up[: -len(suffix)]) * mult)
    return int(float(s))


def _module_by_name(model: nn.Module, name: str) -> nn.Module:
    mod = model
    if name:
        for part in name.split("."):
            mod = getattr(mod, part)
    return mod


def _name_of_module(model: nn.Module, target: nn.Module) -> str | None:
    for name, mod in model.named_modules():
        if mod is target:
            return name
    return None


def _undeclared_sibling_blocks(model: nn.Module, declared: set[str]) -> set[str]:
    """Undeclared classes sharing a ModuleList with a declared block, e.g. an appended MTP layer."""
    found: set[str] = set()
    if not declared:
        return found
    for _, mod in model.named_modules():
        if not isinstance(mod, nn.ModuleList):
            continue
        names = [type(child).__name__ for child in mod]
        if not any(name in declared for name in names):
            continue
        for child, name in zip(mod, names):
            if name in declared:
                continue
            # A container class name would make every such container atomic model-wide.
            if type(child) in (nn.ModuleList, nn.ModuleDict, nn.Sequential):
                continue
            if any(True for _ in child.parameters(recurse=True)):
                found.add(name)
    return found


def resolve_no_split_classes(model: nn.Module) -> list[str]:
    """Decoder / encoder block classes that must not be split across devices."""
    classes = getattr(model, "_no_split_modules", None)
    # [] declares nothing atomic (camembert, fuyu do it); only None triggers detection.
    if classes is not None:
        declared = {str(c) for c in classes}
        # transformers 4.x declares a composite's blocks on its sub-models, not the root (unsloth#2864).
        for _, module in model.named_modules():
            if module is not model:
                declared |= {str(c) for c in (getattr(module, "_no_split_modules", None) or ())}
        return sorted(declared | _undeclared_sibling_blocks(model, declared))
    # Fallback: every distinct child class of each nn.ModuleList holding more than one entry, which is where repeated transformer blocks live.
    found: set[str] = set()
    for _, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 1:
            for child in mod:
                if any(True for _ in child.parameters(recurse=True)):
                    found.add(type(child).__name__)
    return sorted(found)


def resolve_output_head(model: nn.Module) -> tuple[str | None, nn.Module | None]:
    """Locate the output head generically.

    Prefers ``get_output_embeddings()``. Falls back to a name scan for the
    usual head attribute names, then to the widest ``nn.Linear`` in the model.
    """
    head = None
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        try:
            head = getter()
        except Exception:
            head = None
    if head is not None:
        name = _name_of_module(model, head)
        if name is not None:
            return name, head
    for candidate in ("lm_head", "output", "embed_out", "score",
                      "language_model.lm_head", "model.lm_head"):
        try:
            mod = _module_by_name(model, candidate)
        except AttributeError:
            continue
        if isinstance(mod, nn.Module):
            return candidate, mod
    widest_name, widest_mod, widest = None, None, -1
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and mod.out_features > widest:
            widest_name, widest_mod, widest = name, mod, mod.out_features
    return widest_name, widest_mod


def resolve_head_width(model: nn.Module, head: nn.Module | None) -> int:
    """Vocabulary width of the output head."""
    if head is not None:
        w = getattr(head, "out_features", None)
        if isinstance(w, int) and w > 0:
            return w
        weight = getattr(head, "weight", None)
        if weight is not None and weight.dim() >= 1:
            return int(weight.shape[0])
    cfg = _config_attr(model, "config")
    for holder in (_config_attr(cfg, "text_config"), cfg):
        v = _config_attr(holder, "vocab_size")
        if isinstance(v, int) and v > 0:
            return v
    return 0


def head_is_tied(model: nn.Module, head: nn.Module | None) -> bool:
    """True when the output head shares storage with the input embedding."""
    cfg = _config_attr(model, "config")
    for holder in (cfg, _config_attr(cfg, "text_config")):
        flag = _config_attr(holder, "tie_word_embeddings")
        if flag is True:
            return True
    if head is None:
        return False
    getter = getattr(model, "get_input_embeddings", None)
    if not callable(getter):
        return False
    try:
        inp = getter()
    except Exception:
        return False
    hw, iw = getattr(head, "weight", None), getattr(inp, "weight", None)
    return hw is not None and iw is not None and hw is iw


def _model_dtype(model: nn.Module) -> Any:
    """The dtype the checkpoint will be loaded in, as the config declares it."""
    cfg = _config_attr(model, "config")
    for holder in (cfg, _config_attr(cfg, "text_config")):
        for attr in ("dtype", "torch_dtype"):
            d = _config_attr(holder, attr)
            if isinstance(d, torch.dtype):
                return d
    for t in model.parameters():
        if t.dtype.is_floating_point:
            return t.dtype
    return None


def _keep_in_fp32_modules(model: nn.Module, hf_quantizer: Any = None) -> list[str]:
    """Modules the loader will leave in float32, mirroring transformers.

    ``from_pretrained`` hands this list to ``preprocess_model`` so the quantiser
    skips those modules and they keep the load dtype. Passing ``[]`` instead
    sizes them at the quantised width while the loader keeps them wide, which
    undercounts the weights of a tight plan and OOMs during loading. Both
    bitsandbytes quantisers set ``use_keep_in_fp32_modules``, and real
    checkpoints do declare the list (gpt-oss keeps its layer norms, the T5
    family keeps `wo`), so this is not a rare path.

    The gate is the same as ``modeling_utils``: the plain list applies under
    float16 or when the quantiser asks for it, the strict list under float16 or
    bfloat16, both against the dtype the quantiser resolved.
    """
    dtype = _model_dtype(model)
    update = getattr(hf_quantizer, "update_dtype", None)
    if callable(update):
        try:
            dtype = update(dtype)
        except Exception:
            pass
    keep: list[str] = []
    plain = getattr(model, "_keep_in_fp32_modules", None)
    if plain and (dtype == torch.float16 or
                  getattr(hf_quantizer, "use_keep_in_fp32_modules", False)):
        keep.extend(plain)
    strict = getattr(model, "_keep_in_fp32_modules_strict", None)
    if strict and dtype in (torch.float16, torch.bfloat16):
        keep.extend(strict)
    return list(dict.fromkeys(keep))


def _quantized_size_kwargs(model: nn.Module, hf_quantizer: Any) -> dict[str, Any]:
    """`dtype` / `special_dtypes` for `compute_module_sizes`, quantiser-aware.

    Mirrors what ``transformers.modeling_utils._get_device_map`` does before it
    calls ``infer_auto_device_map``: the quantiser turns the load dtype into the
    storage dtype it will really allocate (``CustomDtype.INT4`` for bnb-4bit,
    half a byte per element), and names the modules it will NOT convert so those
    keep the load dtype.

    This matters a lot. ``preprocess_model`` leaves a meta ``Params4bit`` at the
    full unpacked shape in float32, so measuring the modules directly reports a
    4-bit checkpoint at roughly four times its real size, and the planner then
    refuses or badly partitions exactly the quantised models it exists for.

    The fp32 exceptions apply with no quantiser at all: an fp16 checkpoint whose
    class declares ``_keep_in_fp32_modules`` (the T5 family keeps ``wo`` that
    way) has those tensors loaded as float32 while the meta model still holds
    them in the config dtype, so without this the planner charges half.
    """
    dtype = _model_dtype(model)
    if dtype is None:
        return {}
    fp32_modules = _keep_in_fp32_modules(model, hf_quantizer)
    fp32_dtypes = {
        name: torch.float32
        for name, _ in model.named_parameters()
        if any(m in name for m in fp32_modules)
    } if fp32_modules else {}
    if hf_quantizer is None:
        return {"dtype": dtype, "special_dtypes": fp32_dtypes} if fp32_dtypes else {}
    kwargs: dict[str, Any] = {}
    adjust = getattr(hf_quantizer, "adjust_target_dtype", None)
    if callable(adjust):
        try:
            target = adjust(dtype)
        except Exception:
            target = None
        if target is not None:
            kwargs["dtype"] = target
    special = getattr(hf_quantizer, "get_special_dtypes_update", None)
    if callable(special) and getattr(hf_quantizer, "modules_to_not_convert", None):
        try:
            kwargs["special_dtypes"] = dict(special(model, dtype))
        except Exception:
            pass
    return kwargs


def _compute_module_sizes(model: nn.Module, hf_quantizer: Any = None) -> dict[str, int]:
    """Bytes per module subtree. Uses transformers'/accelerate's version when
    available so quantised (bnb / Params4bit) sizes match what the loader will
    actually allocate; otherwise falls back to a plain walk.

    The two available implementations take the quantiser differently and neither
    tolerates the other's arguments, so dispatch on the signature:

    * ``transformers.integrations.accelerate.compute_module_sizes(model,
      hf_quantizer=...)`` asks the quantiser for the element size of each
      parameter, which is exact. It returns a 2-tuple.
    * ``accelerate.utils.modeling.compute_module_sizes(model, dtype=...,
      special_dtypes=...)`` has no quantiser argument, so it gets the storage
      dtype and the not-converted modules instead (see
      :func:`_quantized_size_kwargs`).

    Passing the wrong pair is not a near miss. ``hf_quantizer`` in accelerate's
    second positional slot is read as a dtype and raises, and a ``dtype`` keyword
    on the transformers version is unexpected, so either mistake ends in the
    plain walk below -- which measures a preprocessed meta ``Params4bit`` at the
    full unpacked shape in float32, several times the real size of a 4-bit
    checkpoint.

    Signature support decides the ORDER, not just the arguments. The transformers
    implementation is preferred, but it takes only ``hf_quantizer``, so on an
    unquantised model with fp32 loader exceptions it cannot express them at all:
    picking it there silently dropped the exceptions and charged an fp16 T5's
    ``wo`` half. An implementation that cannot carry everything
    :func:`_quantized_size_kwargs` asked for is therefore kept only as a
    fallback, and the walk continues to one that can.
    """
    size_kwargs = _quantized_size_kwargs(model, hf_quantizer)
    fallback: dict[str, int] | None = None
    for mod_path in ("transformers.integrations.accelerate", "accelerate.utils.modeling"):
        try:
            module = __import__(mod_path, fromlist=["compute_module_sizes"])
            fn = getattr(module, "compute_module_sizes")
            accepted = inspect.signature(fn).parameters
        except Exception:
            continue
        # (kwargs, carries everything we needed to say)
        attempts: list[tuple[dict[str, Any], bool]] = []
        if hf_quantizer is not None and "hf_quantizer" in accepted:
            attempts.append(({"hf_quantizer": hf_quantizer}, True))
        elif size_kwargs:
            supported = {k: v for k, v in size_kwargs.items() if k in accepted}
            # Older accelerate lacks special_dtypes; storage dtype is what moves the number.
            if supported:
                attempts.append((supported, supported.keys() >= size_kwargs.keys()))
            if "dtype" in supported and len(supported) > 1:
                attempts.append(({"dtype": supported["dtype"]}, False))
        # Last resort: correct for an unquantised model with nothing to say, an over-estimate for a quantised one, which
        # refuses rather than OOMs, so it is the safe way to be wrong.
        attempts.append(({}, hf_quantizer is None and not size_kwargs))
        for kwargs, complete in attempts:
            try:
                out = fn(model, **kwargs)
            except Exception:
                continue
            if isinstance(out, tuple):
                out = out[0]
            if isinstance(out, Mapping) and "" in out:
                sizes = {k: int(v) for k, v in out.items()}
                if complete:
                    return _finish_sizes(model, hf_quantizer, sizes)
                if fallback is None:
                    fallback = sizes
                break
    if fallback is not None:
        return _finish_sizes(model, hf_quantizer, fallback)
    sizes: dict[str, int] = {}
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        nbytes = tensor.numel() * tensor.element_size()
        parts = name.split(".")
        for i in range(len(parts) + 1):
            sizes[".".join(parts[:i])] = sizes.get(".".join(parts[:i]), 0) + nbytes
    sizes.setdefault("", 0)
    return _finish_sizes(model, hf_quantizer, sizes)


def _mxfp4_scale_bytes(model: nn.Module, hf_quantizer: Any = None) -> tuple[dict[str, int], dict[str, int]]:
    """MXFP4 expert stack scales as ``(counted, missing)`` ``{param name: bytes}``; they stay on the card when the
    layer is swapped (``block_swap._place_companions``). transformers 4: ``*_scales`` params already in the sizes;
    transformers 5 attaches them at load, so the 3D / 4D uint8 codes stand in (numel / 16 bytes)."""
    if hf_quantizer is None or "mxfp4" not in type(hf_quantizer).__name__.lower():
        return {}, {}
    if getattr(getattr(hf_quantizer, "quantization_config", None), "dequantize", False):
        return {}, {}
    counted, missing = {}, {}
    for mname, module in model.named_modules():
        params = module._parameters
        prefix = f"{mname}." if mname else ""
        for name, p in params.items():
            if p is None or p.dtype != torch.uint8:
                continue
            if name.endswith("_scales") and isinstance(params.get(name[:-len("_scales")] + "_blocks"), torch.Tensor):
                counted[prefix + name] = p.numel() * p.element_size()
            elif name in _EXPERT_STACK_NAMES and p.dim() in (3, 4) and f"{name}_scales" not in params:
                missing[prefix + name] = p.numel() // 16
    return counted, missing


def _finish_sizes(model: nn.Module, hf_quantizer: Any, sizes: dict[str, int]) -> dict[str, int]:
    """Tied head charged once, load-time MXFP4 scales charged to their module, packed expert stacks at their bytes."""
    sizes = _drop_tied_head_bytes(model, sizes)
    _, missing = _mxfp4_scale_bytes(model, hf_quantizer)
    packed = _packed_stack_bytes(model)
    if missing or packed:
        sizes = dict(sizes)
        changes = dict(missing)
        params = dict(model.named_parameters())
        for name, (nbytes, _) in packed.items():
            p = params.get(name)
            before = sizes.get(name, p.numel() * p.element_size() if p is not None else nbytes)
            changes[name] = changes.get(name, 0) + nbytes - before
        for name, nbytes in changes.items():
            parts = name.split(".")[:-1]
            for i in range(len(parts) + 1):
                key = ".".join(parts[:i])
                sizes[key] = max(0, sizes.get(key, 0) + nbytes)
            if name in sizes:
                sizes[name] = max(0, sizes[name] + nbytes)
    return sizes


# Unsloth's packed expert loader (unsloth/models/packed_expert_loader.py) keeps per-expert NVFP4 / MXFP8 codes and
# scales where the transformers 5 meta model holds 16-bit 3-D stacks; these mirror its checks so the plan charges
# what the load allocates.
_PACKED_STACKS_ATTR = "_unsloth_packed_stack_bytes"
_PACKED_EXPERT_KEY = re.compile(
    r"^(?P<prefix>.+)\.experts\.(?P<idx>\d+)\.(?P<proj>[A-Za-z0-9_]+)\."
    r"(?P<suffix>weight_packed|weight_scale_2|weight_scale|weight_global_scale|weight)$"
)
_SAFETENSORS_BYTES = {
    "U8": 1, "I8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "F32": 4, "I32": 4, "U32": 4, "F64": 8, "I64": 8, "U64": 8,
}


def _packed_stack_bytes(model: nn.Module) -> dict[str, tuple[int, int]]:
    """``{stack param name: (bytes, bytes kept on the card when its layer swaps)}`` set by
    :func:`attach_packed_expert_sizes`, else empty."""
    return getattr(model, "__dict__", {}).get(_PACKED_STACKS_ATTR) or {}


def _packed_experts_enabled() -> bool:
    """unsloth's ``packed_experts_enabled``."""
    if os.environ.get("UNSLOTH_ENABLE_FULL_FINETUNING", "0") == "1":
        return False
    return os.environ.get("UNSLOTH_PACKED_EXPERTS", "1").strip().lower() not in ("0", "false", "off", "no")


def _packed_loader_installed() -> bool:
    """Whether unsloth's packed expert loader patched the quantizer; without it (planner used alone, or an unsloth
    that predates the loader) the experts load in 16 bit."""
    try:
        from transformers.quantizers.quantizer_compressed_tensors import CompressedTensorsHfQuantizer
    except Exception:
        return False
    hook = getattr(CompressedTensorsHfQuantizer, "_process_model_before_weight_loading", None)
    return bool(getattr(hook, "_unsloth_packed_experts", False))


def _keeps_ungated_experts(module) -> bool:
    """The experts have no gate (NemotronH) and this unsloth's loader keeps them packed."""
    loader = sys.modules.get("unsloth.models.packed_expert_loader")
    if not hasattr(loader, "_runs_packed"):
        return False
    from .temporary_patches.moe_experts_interface import runs_packed_ungated_experts
    return runs_packed_ungated_experts(module)


def _fused_expert_stacks(model: nn.Module) -> list:
    out = []
    for name, module in model.named_modules():
        up, dn = module._parameters.get("gate_up_proj"), module._parameters.get("down_proj")
        if up is None and _keeps_ungated_experts(module):
            up = module._parameters.get("up_proj")
        if up is not None and dn is not None and up.dim() == 3 and dn.dim() == 3:
            out.append((name, module, up, dn))
    return out


def _safetensors_header_entries(model_name_or_path: str, hub_kwargs: Mapping[str, Any]) -> list[tuple[str, str, tuple]]:
    """``[(key, dtype, shape)]`` from the safetensors headers only: a local folder, the hub cache when offline, else
    ranged Hub reads."""
    import glob
    import json
    import struct

    subfolder = hub_kwargs.get("subfolder") or ""

    def read(paths):
        out = []
        for path in paths:
            with open(path, "rb") as f:
                header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            out.extend((k, v["dtype"], tuple(v["shape"])) for k, v in header.items() if k != "__metadata__")
        return out

    if os.path.isdir(model_name_or_path):
        return read(sorted(glob.glob(os.path.join(model_name_or_path, subfolder, "*.safetensors"))))
    from huggingface_hub import constants
    offline = bool(hub_kwargs.get("local_files_only")) or bool(getattr(constants, "HF_HUB_OFFLINE", False))
    if offline or subfolder:
        from huggingface_hub import snapshot_download
        root = snapshot_download(
            model_name_or_path, revision = hub_kwargs.get("revision"), cache_dir = hub_kwargs.get("cache_dir"),
            token = hub_kwargs.get("token"), allow_patterns = [os.path.join(subfolder, "*.safetensors")],
            local_files_only = True,
        )
        return read(sorted(glob.glob(os.path.join(root, subfolder, "*.safetensors"))))
    from huggingface_hub import get_safetensors_metadata
    meta = get_safetensors_metadata(model_name_or_path, revision = hub_kwargs.get("revision"),
                                    token = hub_kwargs.get("token"))
    return [(k, str(info.dtype).upper(), tuple(info.shape))
            for file_meta in meta.files_metadata.values() for k, info in file_meta.tensors.items()]


def _packed_expert_format(entries: Mapping[tuple, tuple]) -> str | None:
    """unsloth packed_expert_loader._format_of: nvfp4, nvfp4_modelopt, mxfp8 or fp8_row when every projection agrees."""
    by_proj: dict = {}
    for (idx, proj, suffix), (dtype, shape) in entries.items():
        by_proj.setdefault((idx, proj), {})[suffix] = (dtype, shape)
    kinds = set()
    for parts in by_proj.values():
        dt = {k: v[0] for k, v in parts.items()}
        if dt.get("weight_packed") == "U8" and dt.get("weight_scale") == "F8_E4M3" and "weight_global_scale" in dt:
            kinds.add("nvfp4")
        elif dt.get("weight") == "U8" and "weight_scale_2" in dt and dt.get("weight_scale") == "F8_E4M3":
            kinds.add("nvfp4_modelopt")
        elif dt.get("weight") == "F8_E4M3" and dt.get("weight_scale") == "U8":
            shape, sshape = parts["weight"][1], parts["weight_scale"][1]
            ok = len(shape) == 2 and tuple(sshape) == (shape[0], shape[1] // 32)
            kinds.add("mxfp8" if ok else "other")
        elif dt.get("weight") == "F8_E4M3" and dt.get("weight_scale") in ("BF16", "F16", "F32"):
            shape, sshape = parts["weight"][1], parts["weight_scale"][1]
            kinds.add("fp8_row" if len(shape) == 2 and tuple(sshape) == (shape[0], 1) else "other")
        else:
            kinds.add("other")
    return kinds.pop() if len(kinds) == 1 and "other" not in kinds else None


def _match_expert_prefix(module_name: str, prefixes: Sequence[str]) -> str | None:
    """unsloth packed_expert_loader._match_prefix."""
    if not module_name.endswith(".experts"):
        return None
    parts = module_name[: -len(".experts")].split(".")
    if "mtp" not in parts:
        prefixes = [p for p in prefixes if "mtp" not in p.split(".")]   # they count their layers from 0 again
    for i in range(len(parts)):
        tail = ".".join(parts[i:])
        hits = [p for p in prefixes if p == tail or p.endswith("." + tail)]
        if len(hits) == 1:
            return hits[0]
        if hits:
            return None
    return None


def packed_expert_stack_bytes(
    model: nn.Module, hf_quantizer: Any, entries: Sequence[tuple[str, str, tuple]]
) -> dict[str, tuple[int, int]]:
    """``{stack param name: (bytes, bytes kept on the card when its layer swaps)}`` for the stacks the packed expert
    loader keeps packed, from the checkpoint's ``(key, dtype, shape)`` headers. All or nothing, as the loader."""
    if hf_quantizer is None or type(hf_quantizer).__name__ != "CompressedTensorsHfQuantizer":
        return {}
    if getattr(getattr(hf_quantizer, "quantization_config", None), "dequantize", False) or not _packed_experts_enabled():
        return {}
    try:
        import transformers.core_model_loading  # noqa: F401
        from .packed_experts import stack_rows_are_transposed
    except Exception:
        return {}
    fused = _fused_expert_stacks(model)
    if not fused:
        return {}
    found: dict = {}
    for key, dtype, shape in entries:
        m = _PACKED_EXPERT_KEY.match(key)
        if m is not None:
            found.setdefault(m["prefix"], {})[(int(m["idx"]), m["proj"], m["suffix"])] = (dtype, tuple(shape))
    out, formats, prefixes = {}, set(), set()
    for name, module, gu, dn in fused:
        gated = "gate_up_proj" in module._parameters
        prefix = _match_expert_prefix(name, list(found))
        if prefix is None or prefix in prefixes:
            return {}
        prefixes.add(prefix)
        fmt = _packed_expert_format(found[prefix])
        try:
            orient = (stack_rows_are_transposed(module, "gate_up_proj", "gate_up"),
                      stack_rows_are_transposed(module, "down_proj", "down")) if gated else (False, False)
        except Exception:
            return {}
        if fmt is None or not isinstance(orient[0], bool) or orient[0] is not orient[1]:
            return {}
        E, two_i, H = (gu.shape[0], gu.shape[2], gu.shape[1]) if orient[0] else tuple(gu.shape)
        inner = two_i // 2 if gated else two_i
        want_down = (E, inner, H) if orient[0] else (E, H, inner)
        if tuple(dn.shape) != want_down or {idx for idx, _, _ in found[prefix]} != set(range(E)):
            return {}
        formats.add(fmt)
        code = "weight_packed" if fmt == "nvfp4" else "weight"
        glob_key = {"nvfp4": "weight_global_scale", "nvfp4_modelopt": "weight_scale_2"}.get(fmt)
        codes = kept = 0
        for (_, _, suffix), (dtype, shape) in found[prefix].items():
            nbytes = _SAFETENSORS_BYTES.get(dtype, 1)
            for d in shape:
                nbytes *= d
            if suffix == code:
                codes += nbytes
            elif suffix == "weight_scale" or suffix == glob_key:
                kept += nbytes  # block_swap._STACK_COMPANIONS stay resident
        total = gu.numel() + dn.numel()
        # The codes must cover both stacks exactly: a missing projection or a reshaped one is not what the loader fills.
        if codes * (1 if fmt in ("mxfp8", "fp8_row") else 2) != total:
            return {}
        for leaf, p in (("gate_up_proj" if gated else "up_proj", gu), ("down_proj", dn)):
            share = p.numel() / total
            out[f"{name}.{leaf}" if name else leaf] = (int((codes + kept) * share), int(kept * share))
    return out if len(formats) == 1 or formats == {"nvfp4", "fp8_row"} else {}


def attach_packed_expert_sizes(
    model: nn.Module, hf_quantizer: Any, model_name_or_path: str | None, hub_kwargs: Mapping[str, Any] | None = None
) -> dict[str, tuple[int, int]]:
    """Record the packed expert stacks on the meta model so every size taken from it charges their packed bytes.
    Any failure leaves them at 16 bit, an over-estimate."""
    if model_name_or_path is None or hf_quantizer is None:
        return {}
    if type(hf_quantizer).__name__ != "CompressedTensorsHfQuantizer" or not _packed_experts_enabled():
        return {}
    # Before any header read: a dense model or a missing loader would only pay a Hub round trip for nothing.
    if not _fused_expert_stacks(model) or not _packed_loader_installed():
        return {}
    try:
        out = packed_expert_stack_bytes(
            model, hf_quantizer, _safetensors_header_entries(str(model_name_or_path), hub_kwargs or {}),
        )
    except Exception as exc:
        logging.getLogger(__name__).debug("packed expert sizing skipped: %s", exc)
        out = {}
    if out:
        model.__dict__[_PACKED_STACKS_ATTR] = out
    return out


def _drop_tied_head_bytes(model: nn.Module, sizes: dict[str, int]) -> dict[str, int]:
    """Charge a tied output head's weight once.

    On transformers 4 the head is counted twice: init_empty_weights re-wraps the
    tied embedding in a fresh meta Parameter, so the head is not the same object.
    """
    head_name, head = resolve_output_head(model)
    if not head_name or head is None:
        return sizes
    # Any explicit False wins: a composite outer config can untie (Qwen2.5-Omni Thinker).
    cfg = _config_attr(model, "config")
    flags = [_config_attr(h, "tie_word_embeddings") for h in (cfg, _config_attr(cfg, "text_config"))]
    if any(f is False for f in flags) or not any(f is True for f in flags):
        return sizes
    # torchscript clones instead of tying on transformers 4, so the head stays charged.
    if any(_config_attr(h, "torchscript") is True for h in (cfg, _config_attr(cfg, "text_config"))):
        return sizes
    getter = getattr(model, "get_input_embeddings", None)
    try:
        inp = getter() if callable(getter) else None
    except Exception:
        inp = None
    hw, iw = getattr(head, "weight", None), getattr(inp, "weight", None)
    if not isinstance(hw, torch.Tensor) or not isinstance(iw, torch.Tensor) or hw is iw:
        return sizes
    if tuple(hw.shape) != tuple(iw.shape):
        return sizes
    tied_keys = getattr(model, "all_tied_weights_keys", None)
    if isinstance(tied_keys, Mapping) and f"{head_name}.weight" not in tied_keys:
        return sizes
    other = sum(
        t.numel() * t.element_size()
        for t in list(head.parameters()) + list(head.buffers()) if t is not hw
    )
    drop = min(sizes.get(head_name, 0) - other, hw.numel() * hw.element_size())
    if drop <= 0:
        return sizes
    sizes = dict(sizes)
    parts = head_name.split(".")
    for i in range(len(parts) + 1):
        key = ".".join(parts[:i])
        if key in sizes:
            sizes[key] = max(0, sizes[key] - drop)
    return sizes


def _adjust_budgets_for_quantizer(
    raw_budgets: Mapping[int, int], hf_quantizer: Any
) -> tuple[dict[int, int], str | None]:
    """Apply the quantiser's own budget haircut, exactly as transformers does.

    ``transformers.modeling_utils._get_device_map`` runs
    ``hf_quantizer.adjust_max_memory(max_memory)`` before it infers a device map,
    and the bitsandbytes quantisers hold back 10% of every budget for the buffers
    they allocate while quantising. An explicit device map skips that whole path,
    so without this the planner hands out memory the loader still needs and a plan
    that measured as feasible OOMs while the checkpoint loads.

    Only ever lowers a budget: a quantiser that hands back more than was asked for
    cannot talk the planner into overcommitting a card.
    """
    budgets = dict(raw_budgets)
    adjust = getattr(hf_quantizer, "adjust_max_memory", None)
    if not callable(adjust):
        return budgets, None
    try:
        adjusted = adjust(dict(raw_budgets))
    except Exception:
        return budgets, None
    if not isinstance(adjusted, Mapping):
        return budgets, None
    lowered: list[int] = []
    for d in raw_budgets:
        if d not in adjusted:
            continue
        try:
            value = _parse_size(adjusted[d])
        except (TypeError, ValueError):
            continue
        value = min(int(value), raw_budgets[d])
        if value < budgets[d]:
            budgets[d] = value
            lowered.append(d)
    if not lowered:
        return budgets, None
    note = (
        f"{type(hf_quantizer).__name__}.adjust_max_memory lowered the budget on "
        + ", ".join(
            f"cuda:{d} {raw_budgets[d] / _GiB:.3f} -> {budgets[d] / _GiB:.3f} GiB"
            for d in sorted(lowered)
        )
        + " (memory the quantiser keeps for its own load-time buffers)"
    )
    return budgets, note


# transformers 5 builds merged tensors beside their sources on the card; the holes are not reusable.
_LOAD_TRANSIENT_MULTIPLE = 3
_LOAD_TRANSIENT_MULTIPLE_EXPANDABLE = 5
_MERGING_OPS = ("MergeModulelist", "Concatenate", "ErnieFuseAndSplitTextVisionExperts")


def _is_merging_op(op, depth: int = 1) -> bool:
    """A merging op itself, or one built around one (a fuse op holding a ``Concatenate``)."""
    if any(base.__name__ in _MERGING_OPS for base in type(op).__mro__):
        return True
    if depth <= 0:
        return False
    try:
        members = list(vars(op).values())
    except TypeError:
        return False
    return any(
        _is_merging_op(member, depth - 1)
        for member in members
        if not isinstance(member, (str, bytes, int, float, bool, type(None), torch.Tensor))
    )


def _expandable_segments_enabled() -> bool:
    for var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        value = os.environ.get(var, "").replace(" ", "").lower()
        if "expandable_segments:true" in value:
            return True
    return False


def _merged_parameter_patterns(model: nn.Module, hf_quantizer: Any = None) -> list:
    """Targets of converters merging several checkpoint tensors on the card; ``force_cpu`` ones cost it nothing."""
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
    except Exception:
        return []
    try:
        accepted = inspect.signature(get_model_conversion_mapping).parameters
    except Exception:
        return []
    conversions = None
    if hf_quantizer is not None and "hf_quantizer" in accepted:
        try:
            conversions = get_model_conversion_mapping(model, hf_quantizer = hf_quantizer) or []
        except Exception:
            # Unvalidated compressed-tensors raises here; quantizer hooks only prepend ops to the model's merges.
            conversions = None
    if conversions is None:
        try:
            conversions = get_model_conversion_mapping(model) or []
        except Exception:
            return []
    patterns = _merging_target_patterns(conversions)
    if not patterns:
        # text_only VLM decoder: no conversions of its own, unsloth carries the parent's in at load.
        try:
            from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        except Exception:
            return patterns
        for parent_type in _text_only_parent_model_types(model):
            try:
                parent = get_checkpoint_conversion_mapping(parent_type) or []
            except Exception:
                continue
            patterns = _merging_target_patterns(parent, unanchored_only = True)
            if patterns:
                break
    return patterns


def _merging_target_patterns(conversions, unanchored_only: bool = False) -> list:
    patterns = []
    for conversion in conversions:
        if getattr(conversion, "force_cpu", False):
            continue
        operations = getattr(conversion, "operations", None) or []
        if not any(_is_merging_op(op) for op in operations):
            continue
        for target in getattr(conversion, "target_patterns", None) or []:
            # A parent's prefix-anchored target names the VLM layout, not the bare decoder's keys.
            if unanchored_only and str(target).startswith("^"):
                continue
            try:
                # A backreference to a source capture group matches any text here.
                patterns.append(re.compile(re.sub(r"\\\d", ".*", str(target))))
            except re.error:
                continue
    return patterns


def _text_only_parent_model_types(model: nn.Module) -> list[str]:
    """Model types of the composite configs that declare this decoder's config as their ``text_config``."""
    config = getattr(model, "config", None)
    if config is None or getattr(config, "base_config_key", None) != "text_config":
        return []
    import importlib
    try:
        module = importlib.import_module(type(config).__module__)
    except Exception:
        return []
    own = getattr(config, "model_type", None)
    parents = []
    for value in vars(module).values():
        if not isinstance(value, type) or value is type(config):
            continue
        sub_configs = getattr(value, "sub_configs", None)
        parent_type = getattr(value, "model_type", None)
        if isinstance(sub_configs, Mapping) and "text_config" in sub_configs and parent_type and parent_type != own:
            parents.append(parent_type)
    return parents


def _storage_bytes_per_element(model: nn.Module, hf_quantizer: Any):
    """Storage bytes per element of each parameter, or ``None`` to keep the tensor's own size."""
    per_param = getattr(hf_quantizer, "param_element_size", None)
    if callable(per_param):
        def size_of(name: str, tensor: torch.Tensor) -> float:
            try:
                return float(per_param(model, name, tensor))
            except Exception:
                return tensor.element_size()
        return size_of
    size_kwargs = _quantized_size_kwargs(model, hf_quantizer)
    if not size_kwargs:
        return None
    try:
        from accelerate.utils.modeling import dtype_byte_size, _get_proper_dtype
    except Exception:
        return None
    try:
        target = size_kwargs.get("dtype")
        target_size = dtype_byte_size(_get_proper_dtype(target)) if target is not None else None
        special = {
            key: dtype_byte_size(_get_proper_dtype(value))
            for key, value in (size_kwargs.get("special_dtypes") or {}).items()
        }
    except Exception:
        return None

    def size(name: str, tensor: torch.Tensor) -> float:
        own = dtype_byte_size(tensor.dtype)
        if name in special:
            return special[name]
        if target_size is None or not (tensor.dtype.is_floating_point or tensor.dtype.is_complex):
            return own
        return min(target_size, own)

    return size


def _load_transient_by_unit(
    model: nn.Module,
    units: Sequence[tuple[str, int]],
    hf_quantizer: Any = None,
) -> dict[str, int]:
    """Bytes each unit needs free beyond its weights while its largest parameter is merged."""
    patterns = _merged_parameter_patterns(model, hf_quantizer)
    if not patterns:
        return {}
    load_dtype = _model_dtype(model)
    # Pre-quantized loads merge in the storage dtype; otherwise sources are cast to the load dtype first.
    as_stored = bool(getattr(hf_quantizer, "pre_quantized", False))
    load_itemsize = (
        torch.empty((), dtype=load_dtype).element_size()
        if isinstance(load_dtype, torch.dtype) else None
    )
    # A meta Params4bit is left unpacked in float32, so size it via the quantiser's storage dtype.
    stored_size = _storage_bytes_per_element(model, hf_quantizer) if as_stored else None
    unit_names = sorted((u for u, _ in units), key=len, reverse=True)
    out: dict[str, int] = {}
    for name, tensor in model.named_parameters():
        if not any(p.search(name) for p in patterns):
            continue
        if stored_size is not None:
            itemsize = stored_size(name, tensor)
        elif as_stored or load_itemsize is None or not tensor.dtype.is_floating_point:
            itemsize = tensor.element_size()
        else:
            itemsize = load_itemsize
        owner = next(
            (u for u in unit_names if u == "" or name == u or name.startswith(u + ".")),
            None,
        )
        if owner is None:
            continue
        out[owner] = max(out.get(owner, 0), int(tensor.numel() * itemsize))
    return out


# The only stacks `forward_moe_backend_fp8` dequantizes whole; ungated (`up_proj`) experts keep transformers' kernels.
_EXPERT_STACK_NAMES = ("gate_up_proj", "down_proj")
_SCALE_SUFFIXES = ("_weight_scale_inv", "_weight_scale", "_scale_inv", "_scale")
_FP8_DTYPES = tuple(
    getattr(torch, name) for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if hasattr(torch, name)
)


def _dequant_peak(module: nn.Module | None, leaf: str, weight: torch.Tensor, size: int) -> int:
    """Bytes live while one stack of `size` dequantized bytes converts: the Triton block kernel writes it
    once (plus one expert when a partial block forces its per-expert loop), the vectorized fallback holds
    `weight.to(dtype)` and `* scale` (2x), and a non-square block grid also expands the scale (3x)."""
    scale = None
    for suffix in _SCALE_SUFFIXES:
        scale = getattr(module, leaf + suffix, None)
        if isinstance(scale, torch.Tensor):
            break
    if not isinstance(scale, torch.Tensor):
        return size
    if weight.dtype != torch.float8_e4m3fn or scale.dim() != 3 or scale.shape[0] != weight.shape[0]:
        return 2 * size
    p, q = scale.shape[1], scale.shape[2]
    if p == 0 or q == 0:
        return 2 * size
    bm, bn = -(-weight.shape[1] // p), -(-weight.shape[2] // q)
    try:
        from unsloth_zoo.temporary_patches.moe_utils_fp8 import _triton_max_tensor_numel
        cap = _triton_max_tensor_numel()
    except Exception:
        cap = 1 << 20
    if bm == bn and bm * bn <= cap:
        return size if weight.shape[1] == p * bm else size + size // weight.shape[0]
    return (2 if p == q == 1 else 3) * size


def _moe_dequant_transient_by_unit(
    model: nn.Module,
    units: Sequence[tuple[str, int]],
) -> dict[str, int]:
    """Bytes each unit must keep free for its FP8 fused experts, dequantized whole to bf16 on every forward
    by `moe_utils_fp8.forward_moe_backend_fp8` (14 + 7 GiB per layer on Mistral-Large-3)."""
    unit_names = sorted((u for u, _ in units), key=len, reverse=True)
    modules = dict(model.named_modules())
    # Stacks dequantize to the hidden states' dtype, which is the load dtype (float32 loads need 4 bytes).
    compute = _model_dtype(model)
    itemsize = (
        compute.itemsize
        if isinstance(compute, torch.dtype) and compute.is_floating_point and compute not in _FP8_DTYPES
        else 2
    )
    stacks: dict[str, dict[str, tuple[int, int]]] = {}
    for name, tensor in model.named_parameters():
        if tensor.dim() != 3 or tensor.dtype not in _FP8_DTYPES:
            continue
        module, _, leaf = name.rpartition(".")
        if leaf not in _EXPERT_STACK_NAMES:
            continue
        size = tensor.numel() * itemsize
        stacks.setdefault(module, {})[leaf] = (size, _dequant_peak(modules.get(module), leaf, tensor, size))
    per_module: dict[str, int] = {}
    for module, parts in stacks.items():
        if "gate_up_proj" not in parts:
            continue
        # gate_up then down, the first staying live while the second converts.
        done = peak = 0
        for leaf in _EXPERT_STACK_NAMES:
            size, need = parts.get(leaf, (0, 0))
            peak = max(peak, done + need)
            done += size
        per_module[module] = peak
    out: dict[str, int] = {}
    for module, need in per_module.items():
        owner = next(
            (u for u in unit_names if u == "" or module == u or module.startswith(u + ".")),
            None,
        )
        if owner is not None:
            out[owner] = max(out.get(owner, 0), int(need))
    return out


def _tied_parameter_groups(model: nn.Module) -> list[list[str]]:
    """Names of every tensor that is one shared object under several names.

    ``compute_module_sizes`` counts a shared tensor once, so two modules that
    share a parameter are only correctly sized when they land on the same device.
    Grouping by object identity (rather than ``data_ptr``) is what makes this work
    on a meta model, where every tensor reports the same null pointer.
    """
    by_object: dict[int, list[str]] = {}
    for name, tensor in list(model.named_parameters(remove_duplicate=False)) + \
                        list(model.named_buffers(remove_duplicate=False)):
        by_object.setdefault(id(tensor), []).append(name)
    return [names for names in by_object.values() if len(names) > 1]


def _split_units(
    model: nn.Module,
    no_split_classes: Sequence[str],
    sizes: Mapping[str, int],
) -> list[tuple[str, int]]:
    """Ordered, non-overlapping list of (module name, bytes) placement units.

    Descends the module tree in definition order and stops at (a) modules whose
    class is in ``no_split_classes``, (b) modules with no child modules, and
    (c) modules with no parameters or buffers at all (they still get an entry so
    the map covers the whole model).
    """
    no_split = set(no_split_classes)
    units: list[tuple[str, int]] = []

    def walk(prefix: str, module: nn.Module) -> None:
        # Use _modules, not named_children(), which drops repeated registrations; aliases are zero
        # bytes beside the weight's name, else the remove_duplicate=False coverage check fails.
        children = [(n, m) for n, m in module._modules.items() if m is not None]
        size = sizes.get(prefix, 0)
        if prefix and (type(module).__name__ in no_split or not children or size == 0):
            units.append((prefix, size))
            return
        if not children:
            units.append((prefix, size))
            return
        # Direct parameters and buffers owned by this module (not a child) travel with it, so they are kept as their own unit.
        own_tensors = list(module.named_parameters(recurse=False)) + \
                      list(module.named_buffers(recurse=False))
        # Direct state: quantiser-aware table minus children, not element_size(): meta Params4bit is
        # unpacked float32, so units miss total_weight_bytes and a fitting model is refused.
        child_bytes = sum(
            sizes.get(f"{prefix}.{child_name}" if prefix else child_name, 0)
            for child_name, _ in children
        )
        # Emit even at zero bytes: a tensor tied elsewhere weighs nothing, and dropping it fails
        # coverage.
        own = max(0, size - child_bytes) if own_tensors else 0
        if own_tensors and prefix:
            units.append((prefix, own))
        elif own_tensors:
            # Root tensors are named: empty prefix is the accelerate catch-all that would fight
            # explicit entries; lookup tries the full name first; unnamed, coverage raises on root
            # scale or bias.
            for tensor_name, tensor in own_tensors:
                units.append((tensor_name, sizes.get(
                    tensor_name, tensor.numel() * tensor.element_size()
                )))
        for child_name, child in children:
            walk(f"{prefix}.{child_name}" if prefix else child_name, child)

    walk("", model)
    return units


def _sub_model_towers(model: nn.Module) -> list[str]:
    """Names of the non-text sub-model towers (vision, audio, ...), outermost first.

    Their forward reads child weights directly (Qwen-VL ``pos_embed.weight``,
    SigLIP ``position_embedding.weight``), bypassing accelerate hooks, so a split
    tower hits a device mismatch. Config compared by class: ``_from_config``
    deep-copies it. Never raises; unreadable -> ``[]``.
    """
    try:
        from transformers import PreTrainedModel, PretrainedConfig
    except Exception:
        return []
    try:
        config = _config_attr(model, "config")
        if not isinstance(config, PretrainedConfig):
            return []
        text_types = {type(c) for c in _text_configs(config)}
        tower_types: set[type] = set()
        stack, seen = [config], set()
        while stack:
            holder = stack.pop()
            if id(holder) in seen:
                continue
            seen.add(id(holder))
            for key, value in vars(holder).items():
                if not isinstance(value, PretrainedConfig):
                    continue
                if key in _TEXT_CONFIG_ATTRS:
                    text_types.add(type(value))
                else:
                    tower_types.add(type(value))
                stack.append(value)
        tower_types -= text_types | {type(config)}
        if not tower_types:
            return []
        text_modules = []
        for getter_name in ("get_output_embeddings", "get_input_embeddings"):
            getter = getattr(model, getter_name, None)
            if callable(getter):
                try:
                    found = getter()
                except Exception:
                    found = None
                if isinstance(found, nn.Module):
                    text_modules.append(found)
        towers: list[str] = []
        for name, module in model.named_modules():
            if not name or any(name.startswith(t + ".") for t in towers):
                continue
            if not isinstance(module, PreTrainedModel):
                continue
            if type(_config_attr(module, "config")) not in tower_types:
                continue
            # Wraps a language model (Qwen Omni thinker): not a tower, recurse.
            if any(
                any(m is t for t in text_modules)
                or (isinstance(m, PreTrainedModel)
                    and type(_config_attr(m, "config")) in text_types)
                for m in module.modules()
            ):
                continue
            towers.append(name)
        return towers
    except Exception:
        return []


def _collapse_towers(device_map: dict[str, Any], towers: Sequence[str]) -> dict[str, Any]:
    """One key per whole tower, so accelerate hooks its root and moves its inputs to it."""
    out: dict[str, Any] = {}
    for key, device in device_map.items():
        tower = next((t for t in towers if key == t or key.startswith(t + ".")), None)
        out[tower or key] = device
    return out


def _tower_blocks(model: nn.Module, tower: str, no_split_classes: Sequence[str]) -> list[str]:
    no_split = set(no_split_classes)
    blocks: list[str] = []
    for name, module in _module_by_name(model, tower).named_modules(prefix = tower):
        if name == tower or any(name.startswith(b + ".") for b in blocks):
            continue
        if type(module).__name__ in no_split:
            blocks.append(name)
    return blocks


def _anchor_excluded(model: nn.Module, tower: str, no_split_classes: Sequence[str]) -> tuple[str, ...]:
    """Everything a split tower may spread: blocks after the first and the children defined after them (mergers)."""
    blocks = _tower_blocks(model, tower, no_split_classes)
    if not blocks:
        return ()
    children = [f"{tower}.{n}" for n, _ in _module_by_name(model, tower).named_children()]
    first = next((i for i, c in enumerate(children) if blocks[0] == c or blocks[0].startswith(c + ".")), None)
    after = children[first + 1:] if first is not None else []
    return tuple(blocks[1:]) + tuple(c for c in after if not any(b.startswith(c + ".") or b == c for b in blocks))


def _first_execution_device(tower: nn.Module):
    """Where the tower's first weight runs: its accelerate hook's device, since an offloaded weight is ``meta``."""
    for module in tower.modules():
        hook = getattr(module, "_hf_hook", None)
        for h in getattr(hook, "hooks", None) or ([hook] if hook is not None else []):
            device = getattr(h, "execution_device", None)
            if device is not None:
                return device
        param = next(module.parameters(recurse = False), None)
        if param is not None:
            return None if param.device.type == "meta" else param.device
    return None


def attach_tower_input_hooks(model: nn.Module) -> list[str]:
    """Move each split tower's inputs to its first parameter's device (Qwen3-VL builds
    interpolation weights on ``grid_thw``'s device before any child hook runs). Never raises."""
    try:
        device_map = getattr(model, "hf_device_map", None)
        if not isinstance(device_map, dict) or len(set(map(str, device_map.values()))) < 2:
            return []
        from accelerate.hooks import ModelHook, add_hook_to_module
        from accelerate.utils import send_to_device

        class _MoveTowerInputs(ModelHook):
            def __init__(self, device):
                self.device = device

            def pre_forward(self, module, *args, **kwargs):
                return send_to_device(args, self.device), send_to_device(kwargs, self.device)

        hooked = []
        for name in _sub_model_towers(model):
            tower = _module_by_name(model, name)
            if hasattr(tower, "_hf_hook"):
                continue
            devices = {p.device for p in tower.parameters()}
            target = _first_execution_device(tower)
            if len(devices) < 2 or target is None:
                continue
            add_hook_to_module(tower, _MoveTowerInputs(target))
            hooked.append(name)
        return hooked
    except Exception:
        return []


def _offload_refusal(hf_quantizer: Any) -> str:
    """Why the plan refuses to spill: the bitsandbytes reason only for a bitsandbytes load (a packed GGUF or 16-bit
    model was told it was a 4-bit one)."""
    config = getattr(hf_quantizer, "quantization_config", None)
    method = getattr(config, "quant_method", None)
    method = str(getattr(method, "value", method) or "")
    name = type(hf_quantizer).__name__.lower()
    offload = getattr(config, "llm_int8_enable_fp32_cpu_offload", False) is True
    if (method == "bitsandbytes" or name.startswith("bnb")) and not offload:
        bits = "8-bit" if "8bit" in name or getattr(config, "load_in_8bit", False) is True else "4-bit"
        return f"Refusing to offload to CPU/disk: bitsandbytes cannot load a partially offloaded {bits} model."
    return "Refusing to offload to CPU/disk: this map keeps every weight on a GPU."


def _usable_devices(max_memory: Mapping[Any, Any] | None) -> list[int]:
    if max_memory is not None:
        devs = sorted(int(k) for k in max_memory if isinstance(k, int) or str(k).isdigit())
        return [d for d in devs if _parse_size(max_memory[d] if d in max_memory else max_memory[str(d)]) > 0]
    if not torch.cuda.is_available():
        return []
    return list(range(torch.cuda.device_count()))


# --------------------------------------------------------------------------- #
# the planner
# --------------------------------------------------------------------------- #
def plan_device_map(
    model: nn.Module,
    *,
    max_memory: Mapping[Any, Any] | None = None,
    rows_per_chunk: int = 128,
    retained_rows: int = 0,
    vocab_size: int | None = None,
    logit_dtype: torch.dtype | None = None,
    softcapped: bool | None = None,
    logit_scaled: bool | None = None,
    temperature_scaled: bool = False,
    headroom_bytes: int | None = None,
    safety_bytes: int = 256 * 1024 ** 2,
    activation_reserve_bytes: int | Mapping[int, Any] | None = None,
    free_space_policy: str = "balanced",
    hf_quantizer: Any = None,
    no_split_module_classes: Sequence[str] | None = None,
    prefer_head_device: int | None = None,
    exclude_modules: Sequence[str] = (),
    reserve_load_transient: bool = True,
    _colocate: Sequence[tuple[str, Sequence[str]]] | None = None,
) -> DeviceMapPlan | None:
    """Build an explicit device map that reserves logit headroom on the head's card.

    Args:
        model: the model, real or on the meta device (see :func:`build_meta_model`).
        max_memory: ``{device_index: bytes or "14GiB"}``. Defaults to the free
            memory reported by every visible CUDA device.
        rows_per_chunk: rows the log-softmax materialises at once.
        retained_rows: rows whose float32 logits survive to backward
            (``total_rows`` with autograd, ``0`` under ``no_grad``).
        vocab_size: override the detected head width.
        logit_dtype: dtype of the logits; defaults to the head's dtype.
        softcapped: whether a non-zero ``logit_softcapping`` is in play.
            ``None`` (default) detects it from the config, aliases and text
            sub-configs included.
        logit_scaled: whether the logits are multiplied or divided before the
            loss. ``None`` (default) detects it. See ``detect_logit_transforms``.
        temperature_scaled: whether the caller divides by a temperature != 1.
        headroom_bytes: bypass the formula entirely.
        safety_bytes: slack added to the headroom.
        activation_reserve_bytes: bytes kept free for ordinary activations. An
            int applies to every device; a ``{device: bytes_or_str}`` mapping
            sets it per device, which is what you want when one card also holds
            a vision tower or the generation KV cache. Kept free on *every* device for ordinary
            activations, on top of the head headroom on the head's device.
            Defaults follow ``free_space_policy``. A value you pass is a **hard
            constraint**: if the model cannot be placed while keeping it free,
            :class:`DeviceMapInfeasible` is raised rather than a plan that
            quietly leaves less room than you asked for. Only the default,
            auto-derived reserve is relaxed to make a placement fit.
        free_space_policy: how the leftover memory is shared.
            ``"balanced"`` (default) gives every device an equal activation
            budget ``(total_slack - headroom) / n_devices`` and hands the head's
            device the logit headroom on top. ``"head_max"`` reserves only the
            largest split unit per device (accelerate's rule) and lets the
            greedy fill push as much weight as possible off the head's card,
            which maximises head free space but can starve GPU 0.
        hf_quantizer: pass the model's ``HfQuantizer`` so quantised sizes are
            exact.
        no_split_module_classes: override the detected block classes. ``[]``
            removes every no-split constraint, so blocks may be split at their
            children; ``None`` (default) detects the classes from the model and
            keeps sub-model towers on one card when a plan fits.
        prefer_head_device: force the head onto this device index.
        exclude_modules: modules left out of the plan and the map, e.g. decoder
            layers that block swap keeps in host RAM and the load never builds.
        reserve_load_transient: keep room on each card for tensors transformers 5
            merges while loading (expert stacks). When no placement keeps it the
            plan is returned without it and says so in ``notes``.

    Returns:
        A :class:`DeviceMapPlan`, or ``None`` when there are fewer than two
        usable GPUs (the caller should keep its existing behaviour).

    Raises:
        DeviceMapInfeasible: when no assignment fits without CPU/disk offload.
    """
    # Must stay the first statement: locals() is only the arguments here.
    call = {k: v for k, v in locals().items() if k not in ("model", "_colocate")}
    devices = _usable_devices(max_memory)
    if len(devices) < 2:
        return None

    # None tries whole, anchored, then old split, so previously plannable models still plan.
    if _colocate is None:
        towers = [] if no_split_module_classes is not None else _sub_model_towers(model)
        if not towers:
            return plan_device_map(model, **call, _colocate = ())
        whole = [(t, ()) for t in towers]
        no_split = resolve_no_split_classes(model)
        anchored = [(t, _anchor_excluded(model, t, no_split)) for t in towers]
        steps = [
            (whole, "placed whole on one device"),
            (anchored, "split at its blocks; the parts outside them stay with its first block"),
        ]
        for spec, how in steps[: 1 if anchored == whole else 2]:
            try:
                plan = plan_device_map(model, **call, _colocate = spec)
            except DeviceMapInfeasible:
                continue
            if spec is whole:
                plan.device_map = _collapse_towers(plan.device_map, towers)
            plan.notes.append(f"sub-model towers {towers}: {how}")
            return plan
        plan = plan_device_map(model, **call, _colocate = ())
        plan.notes.append(
            f"sub-model towers {towers}: no plan keeps their embeddings together, so they are "
            "split per unit; a tower whose forward reads a child's weight directly may hit a "
            "device mismatch"
        )
        return plan

    notes: list[str] = []

    raw_budgets: dict[int, int] = {}
    for d in devices:
        if max_memory is not None:
            raw = max_memory[d] if d in max_memory else max_memory[str(d)]
            raw_budgets[d] = _parse_size(raw)
        else:
            free, _total = torch.cuda.mem_get_info(d)
            raw_budgets[d] = int(free)
    raw_budgets, quantizer_note = _adjust_budgets_for_quantizer(raw_budgets, hf_quantizer)
    if quantizer_note is not None:
        notes.append(quantizer_note)

    # [] is a real override meaning split anywhere with no atomic block; it is not the same request as None, which means detect the block classes.
    no_split = (
        list(no_split_module_classes) if no_split_module_classes is not None
        else resolve_no_split_classes(model)
    )
    sizes = _compute_module_sizes(model, hf_quantizer)
    units = _split_units(model, no_split, sizes)
    # Floor on what a card holding FP8 fused experts keeps free; an explicit reserve is the caller's to size.
    runtime_of: dict[str, int] = (
        {} if activation_reserve_bytes is not None else _moe_dequant_transient_by_unit(model, units)
    )
    total = sizes.get("", sum(s for _, s in units))
    left_out = tuple(exclude_modules)
    def _left_out(name):
        return any(name == e or name.startswith(e + ".") for e in left_out)
    if left_out:
        for e in left_out:
            if any(e.startswith(u + ".") for u, _ in units):
                raise ValueError(f"cannot exclude {e}: it is part of a larger placement unit")
        total -= sum(size for u, size in units if _left_out(u))
        units = [(u, size) for u, size in units if not _left_out(u)]

    head_name, head_mod = resolve_output_head(model)
    width = int(vocab_size) if vocab_size else resolve_head_width(model, head_mod)
    if logit_dtype is None:
        w = getattr(head_mod, "weight", None)
        logit_dtype = w.dtype if w is not None and w.dtype.is_floating_point else torch.bfloat16

    if softcapped is None or logit_scaled is None:
        # A missing transform drops its temporary from the headroom and under-reserves the head's card.
        transforms = detect_logit_transforms(model)
        if softcapped is None:
            softcapped = bool(transforms["logit_softcapping"])
        if logit_scaled is None:
            logit_scaled = bool(
                transforms["logit_scale_multiply"] or transforms["logit_scale_divide"]
            )

    if headroom_bytes is None:
        headroom = logit_headroom_bytes(
            width, rows_per_chunk,
            logit_dtype=logit_dtype,
            retained_rows=retained_rows,
            softcapped=softcapped,
            logit_scaled=logit_scaled,
            temperature_scaled=temperature_scaled,
            safety_bytes=safety_bytes,
        )
    else:
        headroom = int(headroom_bytes)

    if free_space_policy not in ("balanced", "head_max"):
        raise ValueError(f"free_space_policy must be 'balanced' or 'head_max', got {free_space_policy!r}")

    # Units that must travel with the head are resolved before the reserve is derived, since the head's device pays for them on top of the headroom.
    pinned: list[str] = []
    if head_name is not None:
        pinned.append(head_name)
    tied_to_head: list[str] = []
    if head_is_tied(model, head_mod):
        getter = getattr(model, "get_input_embeddings", None)
        inp = getter() if callable(getter) else None
        inp_name = _name_of_module(model, inp) if inp is not None else None
        if inp_name is not None and inp_name != head_name:
            pinned.append(inp_name)
            tied_to_head.append(inp_name)
            notes.append(
                f"tied embeddings: {inp_name} pinned with the head so accelerate "
                "does not have to mirror the weight across devices"
            )

    unit_size = dict(units)
    # Pin by prefix: exact names miss split heads or atomic ancestors, misplacing headroom.
    pinned = list(dict.fromkeys(
        u for p in pinned for u, _ in units
        if u == p or u.startswith(p + ".") or p.startswith(u + ".")
    ))

    # Co-locate every group sharing a tensor; sizes count it once, but split copies would OOM.
    unit_names = [u for u, _ in units]
    parent = {u: u for u in unit_names}

    def _root(u: str) -> str:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def _owning_unit(param_name: str) -> str | None:
        best = None
        for u in unit_names:
            if (param_name == u or param_name.startswith(u + ".")) and \
               (best is None or len(u) > len(best)):
                best = u
        return best

    for shared_names in _tied_parameter_groups(model):
        owners = list(dict.fromkeys(
            u for u in (_owning_unit(n) for n in shared_names) if u is not None
        ))
        for other in owners[1:]:
            a, b = _root(owners[0]), _root(other)
            if a != b:
                parent[a] = b

    def _under(u: str, p: str) -> bool:
        return u == p or u.startswith(p + ".")

    for tower, excluded in _colocate:
        members = [u for u in unit_names
                   if _under(u, tower) and not any(_under(u, e) for e in excluded)]
        for other in members[1:]:
            a, b = _root(members[0]), _root(other)
            if a != b:
                parent[a] = b

    # A tied group touching the head is pinned with the head; the other tied groups only have to stay together.
    pinned_roots = {_root(p) for p in pinned}
    tied_with_head = [u for u in unit_names if u not in pinned and _root(u) in pinned_roots]
    if tied_with_head:
        pinned.extend(tied_with_head)
        tied_to_head.extend(u for u in tied_with_head if u not in tied_to_head)
        notes.append(
            "tied parameters: " + ", ".join(tied_with_head) +
            " share storage with the head's group and are pinned to its device"
        )
    pinned_bytes = sum(unit_size[p] for p in pinned)

    # Placement items are one per co-location group in first-appearance order, so the walks cannot split units that share a tensor.
    free_groups: list[tuple[tuple[str, ...], int]] = []
    _group_index: dict[str, int] = {}
    for name, size in units:
        if name in pinned:
            continue
        root = _root(name)
        if root in _group_index:
            at = _group_index[root]
            names, total_size = free_groups[at]
            free_groups[at] = (names + (name,), total_size + size)
        else:
            _group_index[root] = len(free_groups)
            free_groups.append(((name,), size))

    # Measured reserve is a constraint (relaxing it can OOM); only guessed reserves relax.
    reserve_is_explicit = activation_reserve_bytes is not None
    requested_reserve = activation_reserve_bytes

    # Per head candidate, the reserve the flat-average planner asked for; `attempt` relaxes from it as well as from the prorated one.
    flat_reserve: dict[int, dict[int, int]] = {}

    def reserve_for(head_device: int) -> dict[int, int]:
        """The per-device reserve to try for this head candidate.

        Derived PER CANDIDATE, because the cap below depends on which card pays
        the headroom. Computing it once against the smallest budget clamped the
        reserve using a card that will not hold the head: with 8 and 16 GiB
        budgets, 10 GiB of weights and 2 GiB of headroom the equal share is
        6 GiB but the shared cap cut it to 1 GiB, so the balanced policy stopped
        balancing and the packing could fill the small card to within 1 GiB.
        """
        value = requested_reserve
        if value is None:
            if free_space_policy == "balanced":
                # An equal split plus head headroom assumes symmetric demand; a vision-LM with its
                # tower, embedding and KV cache on GPU 0 can OOM, so pass a per-device mapping.
                slack = sum(raw_budgets.values()) - total
                value = max(0, (slack - headroom) // len(devices))
                # Card cap = budget less weight (head also pays headroom), floored at 0; smaller of
                # flat/prorated share keeps reserve >= flat; pinned floor zeroes small cards.
                capacity = sum(raw_budgets.values()) or 1
                flat = -(-total // len(devices))
                share = {
                    d: max(
                        min(flat, -(-total * raw_budgets[d] // capacity)),
                        pinned_bytes if d == head_device else 0,
                    )
                    for d in devices
                }
                per_device = {
                    d: int(max(0, min(
                        value,
                        raw_budgets[d] - share[d]
                        - (headroom if d == head_device else 0),
                    )))
                    for d in devices
                }
                # Flat planner's reserve with pinned floor reproduces the old planner exactly.
                flat_reserve[head_device] = {
                    d: int(max(0, min(
                        value,
                        raw_budgets[d] - max(flat, pinned_bytes)
                        - (headroom if d == head_device else 0),
                    )))
                    for d in devices
                }
                return per_device
            else:
                # Mirror accelerate: reserve the largest single placement unit.
                value = max((s for _, s in units), default=0)
        if isinstance(value, Mapping):
            return {d: _parse_size(value.get(d, 0)) for d in devices}
        return dict.fromkeys(devices, int(value))

    reserve_floor: dict[int, int] = {}

    def _below_floor(kept) -> bool:
        return bool(reserve_floor) and any(kept[d] < reserve_floor.get(d, 0) for d in devices)

    def attempt(head_device: int):
        """Try progressively smaller activation reserves on the non-head devices.

        The head device always keeps ``activation_reserve + headroom`` free; when
        block granularity makes the ideal split infeasible we take the slack out
        of the *other* cards, never out of the head's logit headroom.

        Only an auto-derived reserve is relaxed. A caller-supplied one is a hard
        constraint, so an explicit reserve either fits or the plan is refused.
        """
        reserve = reserve_for(head_device)
        if reserve_is_explicit:
            return _fill(head_device, reserve, max(reserve.values()))

        # Try every rung either planner tried, down from the per-device range and floor; head
        # reserve relaxes too, as other cards alone may refuse a fit; logit headroom never moves.
        def ladder(base: dict[int, int]) -> list[dict[int, int]]:
            top, floor = max(base.values()), min(base.values())
            rungs = sorted(
                {top * (20 - step) // 20 for step in range(21)} |
                {floor * (20 - step) // 20 for step in range(21)},
                reverse = True,
            )
            out = []
            for other in rungs:
                out.append({d: base[d] if d == head_device else min(base[d], other)
                            for d in devices})
                out.append({d: floor if d == head_device else min(floor, other)
                            for d in devices})
            for step in range(1, 21):
                out.append({d: v * (20 - step) // 20 for d, v in base.items()})
                out.append(dict.fromkeys(devices, floor * (20 - step) // 20))
            return out

        # Both ladders: rungs step 5% of base; coarser can skip a fitting flat-average rung.
        candidates = ladder(reserve)
        flat = flat_reserve.get(head_device)
        legacy = ladder(flat) if flat is not None and flat != reserve else []
        candidates += legacy

        def _ordered(cands):
            # Most-kept first; passing `max(kept.values())` as the non-head cap makes `_fill` keep exactly this mapping.
            seen = set()
            out = []
            for kept in cands:
                key = tuple(kept[d] for d in devices)
                if key in seen:
                    continue
                seen.add(key)
                out.append(kept)
            out.sort(key = lambda k: (min(k.values()), k[head_device], sum(k.values())),
                     reverse = True)
            return out

        filled = {}
        def _try(kept):
            key = tuple(kept[d] for d in devices)
            if key not in filled:
                filled[key] = _fill(head_device, kept, max(kept.values()))
            return filled[key]

        # Legacy rungs must meet the reserve on each card; min-reserve order isn't monotone.
        legacy_kept = None
        for kept in _ordered(legacy):
            if _below_floor(kept):
                continue
            if _try(kept) is not None:
                legacy_kept = kept
                break

        for kept in _ordered(candidates):
            if legacy_kept is not None and any(kept[d] < legacy_kept[d] for d in devices):
                continue
            if _below_floor(kept):
                continue
            r = _try(kept)
            if r is not None:
                return r
        return None

    def _fill(head_device: int, reserve: dict[int, int], other_reserve: int):
        # Per-device reserve: attempt relaxes non-head cards, so a scalar overstates headroom.
        kept = {d: reserve[d] if d == head_device else min(reserve[d], other_reserve)
                for d in devices}
        budget = {
            d: raw_budgets[d] - (kept[d] + headroom if d == head_device else kept[d])
            for d in devices
        }
        budget[head_device] -= pinned_bytes
        if any(b < 0 for b in budget.values()):
            return None
        if _group_transient(pinned) > _transient_cap(head_device)[head_device]:
            return None
        if _group_runtime(pinned) > _runtime_cap(head_device)[head_device]:
            return None
        used, assign = _walk_in_order(free_groups, budget, head_device)
        if used is None:
            # No backtracking: best-fit runs after it fails. In-order keeps layers together.
            used, assign = _best_fit(free_groups, budget, head_device)
        if used is None:
            # Best-fit can miss packings (caps 10,10; units 6,5,3,2,2,2); exact fit runs last.
            used, assign = _exact_fit(free_groups, budget, head_device)
        if used is None:
            return None
        for p in pinned:
            assign[p] = head_device
            used[head_device] += unit_size[p]
        weight_bytes = {d: used[d] for d in devices}
        # Budget is the remaining capacity after the head paid for pinned units; public budgets add `pinned_bytes` back since `weight_bytes` counts them too.
        public_budgets = {d: budget[d] for d in devices}
        public_budgets[head_device] += pinned_bytes
        return assign, weight_bytes, public_budgets, kept

    def _transient_cap(head_device: int) -> dict[int, int]:
        # Nothing else is resident while loading, so the transient need not fit on top of the reserve.
        return {d: raw_budgets[d] - (pinned_bytes if d == head_device else 0) for d in devices}

    def _group_transient(names) -> int:
        return max((transient_of.get(n, 0) for n in names), default = 0)

    def _runtime_cap(head_device: int) -> dict[int, int]:
        # The FP8 dequant floor is kept beside the weights and the head's logit headroom, not the reserve.
        return {d: raw_budgets[d] - (pinned_bytes + headroom if d == head_device else 0) for d in devices}

    def _group_runtime(names) -> int:
        return max((runtime_of.get(n, 0) for n in names), default = 0)

    def _start_runtime(head_device: int) -> dict[int, int]:
        rt = dict.fromkeys(devices, 0)
        rt[head_device] = _group_runtime(pinned)
        return rt

    def _start_peak(head_device: int) -> dict[int, int]:
        # Pinned units skip the packers but can still be merged into (a concatenated lm_head).
        peak = dict.fromkeys(devices, 0)
        peak[head_device] = _group_transient(pinned)
        return peak

    def _walk_in_order(free, budget, head_device: int):
        # head_max walks head last; plain order fills non-last head, leaving later GPUs empty.
        order = devices
        if free_space_policy == "head_max":
            order = [d for d in devices if d != head_device] + [head_device]
        used = dict.fromkeys(devices, 0)
        peak = _start_peak(head_device)
        cap = _transient_cap(head_device)
        rt, rt_cap = _start_runtime(head_device), _runtime_cap(head_device)
        assign: dict[str, int] = {}
        cursor = 0

        def fits(d, size, t, r):
            return (used[d] + size <= budget[d] and used[d] + size + max(peak[d], t) <= cap[d]
                    and used[d] + size + max(rt[d], r) <= rt_cap[d])

        for names, size in free:
            t, r = _group_transient(names), _group_runtime(names)
            placed = False
            while cursor < len(order):
                d = order[cursor]
                if fits(d, size, t, r):
                    assign.update(dict.fromkeys(names, d))
                    used[d] += size
                    peak[d] = max(peak[d], t)
                    rt[d] = max(rt[d], r)
                    placed = True
                    break
                cursor += 1
            if not placed:
                # When the sequential cursor is exhausted, try any earlier device with room rather than falling back to CPU.
                for d in order:
                    if fits(d, size, t, r):
                        assign.update(dict.fromkeys(names, d))
                        used[d] += size
                        peak[d] = max(peak[d], t)
                        rt[d] = max(rt[d], r)
                        placed = True
                        break
            if not placed:
                return None, None
        return used, assign

    def _best_fit(free, budget, head_device: int):
        """Largest unit first into the device it leaves least room on."""
        used = dict.fromkeys(devices, 0)
        peak = _start_peak(head_device)
        cap = _transient_cap(head_device)
        rt, rt_cap = _start_runtime(head_device), _runtime_cap(head_device)
        assign: dict[str, int] = {}
        for names, size in sorted(free, key=lambda item: -item[1]):
            t, r = _group_transient(names), _group_runtime(names)
            room = [(budget[d] - used[d] - size, d) for d in devices
                    if used[d] + size <= budget[d]
                    and used[d] + size + max(peak[d], t) <= cap[d]
                    and used[d] + size + max(rt[d], r) <= rt_cap[d]]
            if not room:
                return None, None
            _, d = min(room)
            assign.update(dict.fromkeys(names, d))
            used[d] += size
            peak[d] = max(peak[d], t)
            rt[d] = max(rt[d], r)
        return used, assign

    def _exact_fit(free, budget, head_device: int, node_budget=20000, max_units=512):
        """Bounded depth-first packing, largest unit first.

        Runs only after both heuristics have failed, so it can turn a refusal
        into a plan and can never rewrite one that already worked. Two prunes
        keep it cheap: at each depth a device whose remaining capacity was
        already tried is skipped (interchangeable), and the whole search gives up
        after ``node_budget`` placements rather than exploring an exponential
        tree. Deep unit lists (a fine-grained ``no_split_module_classes = []``)
        are left to the heuristics, which handle uniform units well.
        """
        order = sorted(free, key=lambda item: -item[1])
        if not order or len(order) > max_units:
            return None, None
        if sum(size for _, size in order) > sum(budget[d] for d in devices):
            return None, None
        remaining = {d: budget[d] for d in devices}
        peak = _start_peak(head_device)
        cap = _transient_cap(head_device)
        rt, rt_cap = _start_runtime(head_device), _runtime_cap(head_device)
        assign: dict[str, int] = {}
        visited = 0

        def place(i: int) -> bool:
            nonlocal visited
            if i == len(order):
                return True
            visited += 1
            if visited > node_budget:
                raise _SearchExhausted
            names, size = order[i]
            t, r = _group_transient(names), _group_runtime(names)
            tried: set[tuple[int, int, int, int, int]] = set()
            for d in devices:
                room = remaining[d]
                used_d = budget[d] - room
                state = (room, cap[d] - used_d, peak[d], rt_cap[d] - used_d, rt[d])
                if (size > room or used_d + size + max(peak[d], t) > cap[d]
                        or used_d + size + max(rt[d], r) > rt_cap[d] or state in tried):
                    continue
                tried.add(state)
                previous, previous_rt = peak[d], rt[d]
                remaining[d] -= size
                peak[d] = max(previous, t)
                rt[d] = max(previous_rt, r)
                assign.update(dict.fromkeys(names, d))
                if place(i + 1):
                    return True
                remaining[d] += size
                peak[d], rt[d] = previous, previous_rt
                for n in names:
                    assign.pop(n, None)
            return False

        def place_plain(i: int) -> bool:
            nonlocal visited
            if i == len(order):
                return True
            visited += 1
            if visited > node_budget:
                raise _SearchExhausted
            names, size = order[i]
            tried: set[int] = set()
            for d in devices:
                room = remaining[d]
                if size > room or room in tried:
                    continue
                tried.add(room)
                remaining[d] -= size
                assign.update(dict.fromkeys(names, d))
                if place_plain(i + 1):
                    return True
                remaining[d] += size
                for n in names:
                    assign.pop(n, None)
            return False

        try:
            fitted = place(0) if transient_of or runtime_of else place_plain(0)
        except (_SearchExhausted, RecursionError):
            return None, None
        if not fitted:
            return None, None
        return {d: budget[d] - remaining[d] for d in devices}, assign

    if prefer_head_device is not None and prefer_head_device not in devices:
        # Raise here for an unknown `prefer_head_device`; otherwise the candidate loop skips every option and reports a memory shortfall instead.
        raise ValueError(
            f"prefer_head_device={prefer_head_device} is not one of the usable "
            f"devices {devices}"
        )
    order = [prefer_head_device] if prefer_head_device is not None else list(reversed(devices))

    def _search():
        for cand in order:
            if cand not in devices:
                continue
            found = attempt(cand)
            if found is not None:
                return found, cand
        return None, None

    unit_transient: dict[str, int] = (
        _load_transient_by_unit(model, units, hf_quantizer) if reserve_load_transient else {}
    )
    transient_of: dict[str, int] = {}
    load_transient: dict[int, int] = {}
    result, chosen = None, None
    if unit_transient:
        # A transient plan must keep the baseline's head and per-card reserve: never trade training room.
        baseline, base_head = _search()
        multiples = (
            (_LOAD_TRANSIENT_MULTIPLE_EXPANDABLE,) if _expandable_segments_enabled() else ()
        ) + (_LOAD_TRANSIENT_MULTIPLE, 1)
        if baseline is not None:
            reserve_floor.update(baseline[3])
        for multiple in multiples if baseline is not None else ():
            transient_of = {u: n * multiple for u, n in unit_transient.items()}
            found = attempt(base_head)
            result, chosen = (found, base_head) if found is not None else (None, None)
            if result is not None:
                for unit, device in result[0].items():
                    if transient_of.get(unit, 0):
                        load_transient[device] = max(load_transient.get(device, 0), transient_of[unit])
                notes.append(
                    f"load transient: {multiple}x the largest merged tensor kept free per card "
                    "while loading ("
                    + ", ".join(f"cuda:{d}={n / _GiB:.2f} GiB" for d, n in sorted(load_transient.items()))
                    + ")"
                    + (
                        "; the allocator reserves 2x to 3x one merged tensor while merging,"
                        " so loading may still run out of memory"
                        if multiple < _LOAD_TRANSIENT_MULTIPLE else ""
                    )
                )
                break
        reserve_floor.clear()
        transient_of = {} if result is None else transient_of
    fell_back = result is None
    if result is None and unit_transient:
        transient_of = {}
        result, chosen = baseline, base_head
    elif result is None:
        transient_of = {}
        result, chosen = _search()
    if result is not None and unit_transient and fell_back:
        need = dict.fromkeys(devices, 0)
        for unit, device in result[0].items():
            need[device] = max(need[device], unit_transient.get(unit, 0))
        notes.append(
            "load transient: no placement keeps "
            + ", ".join(f"cuda:{d}={n / _GiB:.2f} GiB" for d, n in need.items() if n)
            + " free for merging checkpoint tensors without lowering the activation reserve;"
            " loading may run out of memory"
        )
    if result is None:
        # Report the reserve of the first candidate actually tried, since that is what the failing arithmetic used.
        reserve = reserve_for(next((c for c in order if c in devices), devices[0]))
        reserved_total = sum(reserve.values())
        slack = sum(raw_budgets.values()) - total - reserved_total
        raise DeviceMapInfeasible(
            "Cannot place the model and keep "
            f"{headroom / _GiB:.3f} GiB free on the output head's device.\n"
            f"  weights                 : {total / _GiB:.3f} GiB\n"
            f"  budgets                 : "
            + ", ".join(f"cuda:{d}={raw_budgets[d] / _GiB:.2f} GiB" for d in devices)
            + "\n"
            "  per-device act. reserve : "
            + ", ".join(f"cuda:{d}={reserve[d] / _GiB:.3f} GiB" for d in devices)
            + f" ({reserved_total / _GiB:.3f} GiB total)\n"
            f"  slack after weights     : {slack / _GiB:.3f} GiB\n"
            f"  head headroom needed    : {headroom / _GiB:.3f} GiB\n"
            + (
                f"  FP8 expert dequant      : {max(runtime_of.values()) / _GiB:.3f} GiB kept free on every "
                "card holding an FP8 MoE layer (its gate_up/down stacks are dequantized whole to bf16 "
                "on each forward)\n"
                if runtime_of else ""
            )
            + "Reduce rows_per_chunk, reduce retained_rows (run the log-softmax under "
            "no_grad), use a smaller quantisation, or add a GPU. "
            + _offload_refusal(hf_quantizer)
        )

    assign, weight_bytes, budgets, reserve_kept = result
    activation_reserve_bytes = max(reserve_kept.values()) if reserve_kept else 0
    # Cover all params/buffers: remove_duplicate=False, as check_device_map walks state_dict().
    uncovered = []
    for pname, _ in list(model.named_parameters(remove_duplicate=False)) + \
                    list(model.named_buffers(remove_duplicate=False)):
        if left_out and _left_out(pname):
            continue
        if not any(pname == k or pname.startswith(k + ".") for k in assign):
            uncovered.append(pname)
    if uncovered:
        raise DeviceMapInfeasible(
            f"internal error: {len(uncovered)} parameters are not covered by the "
            f"device map, e.g. {uncovered[:5]}"
        )

    return DeviceMapPlan(
        device_map=assign,
        head_module=head_name,
        head_device=chosen,
        headroom_bytes=headroom,
        budgets=budgets,
        raw_budgets=raw_budgets,
        weight_bytes=weight_bytes,
        activation_reserve_bytes=activation_reserve_bytes,
        total_weight_bytes=total,
        no_split_module_classes=no_split,
        activation_reserve_by_device=reserve_kept,
        tied_to_head=tied_to_head,
        notes=notes,
        load_transient_by_device=load_transient,
    )


# --------------------------------------------------------------------------- #
# pre-load convenience
# --------------------------------------------------------------------------- #
def _runtime_quantization_config(kwargs: dict[str, Any]) -> Any:
    """The quantisation the CALLER asked for, popped out of the loader kwargs.

    A full-precision checkpoint loaded with ``load_in_4bit=True`` has no
    serialized ``config.quantization_config``, so inspecting the config alone
    left the quantiser as ``None``: the planner then sized the checkpoint at
    full precision and skipped the quantiser's budget adjustment, refusing
    models the matching ``from_pretrained`` loads happily.

    Built the way the loader builds it, through
    ``BitsAndBytesConfig.from_dict(..., return_unused_kwargs=True)`` over the
    remaining kwargs. The two booleans alone are not enough: the loader also
    consumes options like ``llm_int8_skip_modules``, which becomes
    ``modules_to_not_convert`` and keeps whole modules at full precision, so
    ignoring them sizes those modules small and the map OOMs on load.

    Pops rather than reads: these are loader options, not config options, and
    ``AutoConfig`` would otherwise set them as stray config attributes.
    """
    explicit = kwargs.pop("quantization_config", None)
    load_in_4bit = kwargs.pop("load_in_4bit", False)
    load_in_8bit = kwargs.pop("load_in_8bit", False)
    if not (load_in_4bit or load_in_8bit):
        return explicit
    if explicit is not None:
        # Same contradiction `from_pretrained` refuses, raised here rather than
        # silently planning for one of the two.
        raise ValueError(
            "Pass either `quantization_config` or `load_in_4bit` / `load_in_8bit`, "
            "not both."
        )
    from transformers import BitsAndBytesConfig

    accepted = inspect.signature(BitsAndBytesConfig).parameters
    config_dict = {k: v for k, v in kwargs.items() if k in accepted}
    config_dict.update(load_in_4bit=bool(load_in_4bit), load_in_8bit=bool(load_in_8bit))
    quantization_config, unused = BitsAndBytesConfig.from_dict(
        config_dict=config_dict, return_unused_kwargs=True, **kwargs
    )
    kwargs.clear()
    kwargs.update(unused)
    return quantization_config


class _DropUnknownQuantizationWarning(logging.Filter):
    """Drops "Unknown quantization type" only when the probing thread itself logged it.

    The quantizer logger is shared, so a filter that dropped every match would also hide
    that warning from a ``from_pretrained`` running in another thread meanwhile.
    """

    def __init__(self) -> None:
        super().__init__()
        self.thread = threading.get_ident()

    def filter(self, record: logging.LogRecord) -> bool:
        if record.thread != self.thread:
            return True
        return not str(record.getMessage()).startswith("Unknown quantization type")


def _quantization_method_is_known(quantization_config: Any) -> bool:
    """``get_hf_quantizer``'s own check; anything it cannot judge is left to transformers.

    Asked quietly: this is a sizing probe, and the real ``from_pretrained`` that
    follows runs the same check and prints transformers' "Unknown quantization type"
    warning itself when it still applies. Asking loudly printed it a second time, and
    for a config the loader had already cleaned (Inkling 2 drops its ModelOpt block
    before loading, but the planner reads the repo's config) it printed it for a
    quantization_config the load never sees.
    """
    from transformers.quantizers import AutoHfQuantizer

    quiet = _DropUnknownQuantizationWarning()
    auto_logger = logging.getLogger("transformers.quantizers.auto")
    auto_logger.addFilter(quiet)
    try:
        return bool(AutoHfQuantizer.supports_quant_method(quantization_config))
    except Exception:
        return True
    finally:
        auto_logger.removeFilter(quiet)


def _apply_config_overrides(config: Any, overrides: Mapping[str, Any]) -> Any:
    """Copy of ``config`` with overrides applied as ``PretrainedConfig.from_dict`` does."""
    import copy

    config = copy.deepcopy(config)
    # from_pretrained gives a non-None `dtype` precedence over the older `torch_dtype`.
    dtype = overrides.get("dtype", None)
    if dtype is None:
        dtype = overrides.get("torch_dtype", None)
    if isinstance(dtype, Mapping):
        # Per-module form: from_pretrained uses the "" entry's dtype
        import torch

        dtype = dtype.get("", torch.get_default_dtype())
        if isinstance(dtype, str) and dtype != "auto":
            dtype = getattr(torch, dtype)
    if dtype is not None and dtype != "auto":
        # 5.x keeps `torch_dtype` as an alias of `dtype`; 4.x stores `torch_dtype` only.
        for name in ("torch_dtype", "dtype"):
            try:
                setattr(config, name, dtype)
            except Exception:
                pass
    for key, value in overrides.items():
        if key in _HUB_KWARGS or key in ("trust_remote_code", "dtype", "torch_dtype"):
            continue
        if not hasattr(config, key):
            continue
        current = getattr(config, key)
        if isinstance(value, Mapping) and hasattr(current, "to_dict") and not isinstance(current, Mapping):
            setattr(config, key, _merge_sub_config(current, value))
            continue
        setattr(config, key, value)
    return config


def _merge_sub_config(current: Any, override: Mapping[str, Any]) -> Any:
    """Deep-merge ``override``; rebuilt as the same class so derived fields regenerate."""
    merged = current.to_dict()
    for key, value in override.items():
        child = getattr(current, key, None)
        if isinstance(value, Mapping) and hasattr(child, "to_dict") and not isinstance(child, Mapping):
            value = _merge_sub_config(child, value)
        merged[key] = value
    try:
        return current.__class__(**merged)
    except Exception:
        for key, value in override.items():
            child = getattr(current, key, None)
            if isinstance(value, Mapping) and hasattr(child, "to_dict") and not isinstance(child, Mapping):
                value = _merge_sub_config(child, value)
            try:
                setattr(current, key, value)
            except Exception:
                pass
        return current


def build_meta_model(
    model_name_or_path: str,
    *,
    config: Any = None,
    **from_pretrained_kwargs: Any,
):
    """Instantiate the model on the meta device, quantiser included.

    Returns ``(model, hf_quantizer, config)``. Costs no GPU memory and no weight
    IO, so the plan can be computed before ``from_pretrained``.

    ``quantization_config`` / ``load_in_4bit`` / ``load_in_8bit`` are honoured
    the way the loader honours them, so runtime quantisation of a full-precision
    checkpoint is sized as it will really be loaded.

    ``config`` overrides the repo's config (eg a VLM's ``text_config``).
    ``rewritten_quantization_config`` replaces the serialized block (ModelOpt FP8 ->
    ``fp8``), sized as pre-quantized.
    """
    from transformers import AutoConfig

    from .meta_init import init_empty_weights_no_alloc

    rewritten_qcfg = from_pretrained_kwargs.pop("rewritten_quantization_config", None)
    runtime_qcfg = _runtime_quantization_config(from_pretrained_kwargs)
    if config is not None:
        config = _apply_config_overrides(config, from_pretrained_kwargs)
    else:
        config = AutoConfig.from_pretrained(model_name_or_path, **from_pretrained_kwargs)
    if rewritten_qcfg is not None:
        config.quantization_config = rewritten_qcfg
    trust_remote_code = bool(from_pretrained_kwargs.get("trust_remote_code", False))
    auto_cls = _auto_class_for(config, trust_remote_code=trust_remote_code)
    hf_quantizer = None
    serialized_qcfg = getattr(config, "quantization_config", None)
    if runtime_qcfg is not None or serialized_qcfg is not None:
        from transformers.quantizers import AutoHfQuantizer

        # `pre_quantized` says whether the weights on disk are ALREADY quantised:
        # false for runtime quantisation of a full-precision checkpoint, which is
        # also what stops a calibration-free quantiser taking the wrong path.
        if serialized_qcfg is None:
            hf_quantizer = AutoHfQuantizer.from_config(runtime_qcfg, pre_quantized=False)
        elif runtime_qcfg is not None and not _quantization_method_is_known(serialized_qcfg):
            # Like get_hf_quantizer: an unloadable serialized method is ignored.
            hf_quantizer = AutoHfQuantizer.from_config(runtime_qcfg, pre_quantized=False)
            config.quantization_config = runtime_qcfg
        else:
            # The checkpoint's own method wins and the runtime config only
            # overlays its loading attributes -- an 8-bit checkpoint handed a
            # 4-bit runtime config still loads as 8-bit, so sizing it as 4-bit
            # would underestimate it. `merge_quantization_configs` is the
            # loader's own rule, including the mismatched-class error.
            merge = getattr(AutoHfQuantizer, "merge_quantization_configs", None)
            qcfg = merge(serialized_qcfg, runtime_qcfg) if callable(merge) else serialized_qcfg
            hf_quantizer = AutoHfQuantizer.from_config(qcfg)
    with init_empty_weights_no_alloc():
        # `trust_remote_code` has to travel to `from_config` too. AutoConfig can
        # resolve a dynamic config on its own, but the model class then lives in
        # the same Hub repo and `from_config` only fetches it when it is allowed
        # to, so without this a remote-code checkpoint raises instead of
        # honouring the option the caller already passed.
        model = _from_config_remote_aware(auto_cls, config, from_pretrained_kwargs) \
            if trust_remote_code else auto_cls.from_config(config)
    model.eval()
    if hf_quantizer is not None:
        # Loader order: compressed-tensors sets `use_fp8_kernel` here, else preprocess raises and Linears stay bf16.
        try:
            hf_quantizer.validate_environment(device_map=None)
        except Exception:
            pass
        # Swap in the quantised Linear classes so the size table matches the
        # bytes the loader will really allocate.
        try:
            hf_quantizer.preprocess_model(
                model=model, device_map=None,
                keep_in_fp32_modules=_keep_in_fp32_modules(model, hf_quantizer),
            )
        except Exception:
            pass
        attach_packed_expert_sizes(
            model, hf_quantizer, model_name_or_path,
            {k: from_pretrained_kwargs[k] for k in _HUB_KWARGS + ("subfolder",) if k in from_pretrained_kwargs},
        )
    return model, hf_quantizer, config


_HUB_KWARGS = (
    "cache_dir", "force_download", "proxies", "token", "revision",
    "local_files_only", "code_revision", "repo_type",
)


def _from_config_remote_aware(auto_cls: Any, config: Any, from_pretrained_kwargs: Mapping[str, Any]):
    """``from_config`` for a remote-code checkpoint, with the Hub options applied.

    Resolving a dynamic model class is a second Hub lookup, and the config's own
    options do not travel with it: a private repo then fails to authenticate,
    ``code_revision`` is ignored and ``local_files_only`` is violated.

    They cannot simply be handed to ``from_config``. It forwards its leftover
    kwargs to ``_from_config``, which passes them straight to ``cls(config,
    **kwargs)``, and a model ``__init__`` takes the config alone -- so
    ``token=...`` there is a ``TypeError`` on every ordinary checkpoint. Resolve
    the class explicitly instead, and fall back to plain ``from_config`` for
    anything that is not a dynamic class.

    The fallback is chosen before the lookup, never after it: retrying a *failed*
    resolution without the options would go to the network under
    ``local_files_only``, drop the token, or take a different ``code_revision``
    than the caller asked for, so a genuine Hub failure is raised as is.
    """
    hub_kwargs = {k: from_pretrained_kwargs[k] for k in _HUB_KWARGS
                  if k in from_pretrained_kwargs}
    auto_map = getattr(config, "auto_map", None)
    class_ref = auto_map.get(auto_cls.__name__) if isinstance(auto_map, Mapping) else None
    if class_ref and hub_kwargs:
        try:
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
        except ImportError:
            get_class_from_dynamic_module = None
        # Hand over the reference UNSPLIT, with the model's own path. The
        # `repo--module.Class` form names a separate code repository, and
        # `get_class_from_dynamic_module` compares the two before deciding
        # anything: `if code_revision is None and pretrained_model_name_or_path
        # == repo_id: code_revision = revision`. Splitting it here and passing
        # the code repo as the path makes those two always equal, so a model
        # `revision` would be looked for as a branch of the unrelated code repo.
        model_path = getattr(config, "_name_or_path", None) \
            or getattr(config, "name_or_path", None) or ""
        if get_class_from_dynamic_module is not None and (model_path or "--" in class_ref):
            model_cls = get_class_from_dynamic_module(class_ref, model_path, **hub_kwargs)
            return model_cls._from_config(config)
    return auto_cls.from_config(config, trust_remote_code=True)


def _auto_class_for(config: Any, trust_remote_code: bool = False):
    """Pick the right Auto* class without hardcoding an architecture."""
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoModelForSeq2SeqLM,
        AutoModel,
    )

    archs = list(getattr(config, "architectures", None) or [])
    # A dynamic (remote-code) config is not in any `_model_mapping`, so the
    # mapping walk below always falls through to AutoModel and construction
    # fails. The repo says which Auto class it registered for; `from_config`
    # looks the model class up under exactly that name, so pick the matching one.
    auto_map = getattr(config, "auto_map", None)
    if trust_remote_code and isinstance(auto_map, Mapping):
        for auto_cls in (AutoModelForImageTextToText, AutoModelForCausalLM,
                         AutoModelForSeq2SeqLM, AutoModel):
            if auto_cls.__name__ in auto_map:
                return auto_cls
    # Seq2Seq is in the walk because an encoder-decoder checkpoint (T5, mT5) is
    # registered ONLY under `AutoModelForSeq2SeqLM`; without it the walk fell
    # through to the bare `AutoModel`, whose meta model has no output head at
    # all, so the plan reserved the logit headroom around some unrelated linear
    # and undercounted the weights the loader would really place.
    first_hit = None
    for auto_cls in (AutoModelForImageTextToText, AutoModelForCausalLM,
                     AutoModelForSeq2SeqLM):
        mapping = getattr(auto_cls, "_model_mapping", None)
        if mapping is None:
            continue
        try:
            model_cls = mapping[type(config)]
        except (KeyError, TypeError):
            continue
        names = {model_cls.__name__} if not isinstance(model_cls, (list, tuple)) else {
            c.__name__ for c in model_cls
        }
        # A config can appear in two mappings -- BART is both `BartForCausalLM`
        # and `BartForConditionalGeneration` -- so let the checkpoint's own
        # `architectures` break the tie, and keep the first hit otherwise.
        if archs and names & set(archs):
            return auto_cls
        if first_hit is None:
            first_hit = auto_cls
    return first_hit if first_hit is not None else AutoModel


def no_placement_matcher(model: nn.Module, names = None):
    """Predicate: is this tensor name one of ``model._no_placement_params``? transformers reads the names relative to a
    ``_no_split_modules`` module: a bare name ("weight", DeepSeek-V4.1's engram table) matches only a direct tensor of
    such a module (a suffix match would take every weight in the model); a dotted one (Qwen4Exp's
    "ple.ple_embedding.ngram_embedding.weight") keeps the suffix match."""
    names = list(getattr(model, "_no_placement_params", None) or [] if names is None else names)
    dotted = [n for n in names if "." in n]
    bare = {n for n in names if "." not in n}
    roots = set()
    if bare:
        no_split = set(getattr(model, "_no_split_modules", None) or [])
        roots = {path for path, module in model.named_modules() if type(module).__name__ in no_split}

    def match(name):
        if any(name == n or name.endswith("." + n) for n in dotted):
            return True
        owner, _, leaf = name.rpartition(".")
        return leaf in bare and owner in roots

    return match


def drop_no_placement_modules(model: nn.Module) -> list[str]:
    """Drop ``model._no_placement_params`` owners from a META model so the load keeps them on
    CPU (e.g. Qwen4Exp's ~102 GB n-gram table). ``UNSLOTH_PLACE_NO_PLACEMENT_PARAMS=1`` opts out."""
    names = getattr(model, "_no_placement_params", None)
    if not names or os.environ.get("UNSLOTH_PLACE_NO_PLACEMENT_PARAMS", "0") == "1":
        return []
    match = no_placement_matcher(model, names)
    owners = sorted({
        name.rsplit(".", 1)[0]
        for name, _ in list(model.named_parameters()) + list(model.named_buffers())
        if match(name)
    })
    dropped = []
    for path in owners:
        parent_path, _, child = path.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, child, nn.Module())
        dropped.append(path)
    return dropped


def unmap_dropped_modules(device_map: dict, model: nn.Module, dropped: Sequence[str]) -> dict:
    """Split map entries that are ancestors of ``dropped`` paths into their other children:
    transformers expands keys by prefix, so ``model.layers.0: 0`` would still place the table."""
    out = dict(device_map)
    for path in dropped:
        key = max(
            (k for k in out if k == "" or path == k or path.startswith(k + ".")),
            key=len, default=None,
        )
        if key is None:
            continue
        device = out.pop(key)
        if key == path:
            continue
        module = model.get_submodule(key) if key else model
        prefix = key
        for part in (path[len(key) + 1:] if key else path).split("."):
            for name, _ in list(module.named_children()) + list(
                module.named_parameters(recurse=False)
            ) + list(module.named_buffers(recurse=False)):
                if name != part:
                    out[f"{prefix}.{name}" if prefix else name] = device
            module = getattr(module, part)
            prefix = f"{prefix}.{part}" if prefix else part
    return out


def plan_device_map_for_pretrained(
    model_name_or_path: str,
    *,
    max_memory: Mapping[Any, Any] | None = None,
    rows_per_chunk: int = 128,
    retained_rows: int = 0,
    vocab_size: int | None = None,
    softcapped: bool | None = None,
    logit_scaled: bool | None = None,
    temperature_scaled: bool = False,
    headroom_bytes: int | None = None,
    safety_bytes: int = 256 * 1024 ** 2,
    activation_reserve_bytes: int | Mapping[int, Any] | None = None,
    free_space_policy: str = "balanced",
    no_split_module_classes: Sequence[str] | None = None,
    prefer_head_device: int | None = None,
    reserve_load_transient: bool = True,
    trust_remote_code: bool = False,
    config: Any = None,
    **config_kwargs: Any,
) -> DeviceMapPlan | None:
    """Plan a device map straight from a checkpoint id or path.

    Builds the model on the meta device, so this is cheap and touches no GPU.
    Returns ``None`` when fewer than two GPUs are usable.

    Takes the same ``no_split_module_classes`` override and ``reserve_load_transient``
    switch as :func:`plan_device_map` (``[]`` to allow splitting inside a block that
    fits on no single card). Both have to be declared here: routed through
    ``**config_kwargs`` they would go to ``AutoConfig`` instead, and the plan would
    silently use the detected classes and reserve the load transient anyway.

    ``quantization_config`` / ``load_in_4bit`` / ``load_in_8bit`` pass through to
    :func:`build_meta_model`, so a full-precision checkpoint you intend to load
    quantised is sized as it will really be loaded.

    ``config`` plans from an already resolved config; see :func:`build_meta_model`.
    """
    if len(_usable_devices(max_memory)) < 2:
        return None
    model, hf_quantizer, _config = build_meta_model(
        model_name_or_path, config=config,
        trust_remote_code=trust_remote_code, **config_kwargs
    )
    dropped = drop_no_placement_modules(model)
    plan = plan_device_map(
        model,
        max_memory=max_memory,
        rows_per_chunk=rows_per_chunk,
        retained_rows=retained_rows,
        vocab_size=vocab_size,
        softcapped=softcapped,
        logit_scaled=logit_scaled,
        temperature_scaled=temperature_scaled,
        headroom_bytes=headroom_bytes,
        safety_bytes=safety_bytes,
        activation_reserve_bytes=activation_reserve_bytes,
        free_space_policy=free_space_policy,
        hf_quantizer=hf_quantizer,
        no_split_module_classes=no_split_module_classes,
        prefer_head_device=prefer_head_device,
        reserve_load_transient=reserve_load_transient,
    )
    if plan is not None and dropped:
        plan.device_map = unmap_dropped_modules(plan.device_map, model, dropped)
    return plan


# Lowest LoRA rank the auto plan tries on the expert stacks before it plans for the attention / dense linears only.
_MIN_EXPERT_LORA_RANK = 4
# Opt-in: when rank `lora_rank` on the expert stacks fits no layer count, plan them at the highest lower rank that fits
# instead of planning for the attention / dense linears only. Off by default: on Qwen4-35B-A3B on a 15 GiB T4, rank 8
# on the expert stacks lowered eval loss by 0.006 after 200 steps but each step took about 20% longer.
EXPERT_LORA_LOWER_RANK_ENV = "UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK"


def _expert_lora_lower_rank_enabled():
    return os.environ.get(EXPERT_LORA_LOWER_RANK_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _lora_training_bytes(params: int) -> int:
    """Card bytes a LoRA step holds per trainable param under adamw_8bit, the optimizer Unsloth's trainers default
    to: the fp32 weight and its fp32 grad (4 + 4) plus two 8-bit moments with one fp32 absmax per 256-value block each
    (2 + 8 / 256). The 32-bit AdamW this used to assume (two fp32 moments and the foreach step's temporary, 20 in
    all) charged a 128-expert MoE twice what its adapters take: Inkling-2-Mini at rank 16 is 427M LoRA params, 7.95
    GiB at 20 bytes against 3.98 GiB at this rate, which alone refused every count on a 15 GiB T4."""
    return int(params) * 10 + int(params) // 32


@dataclass
class BlockSwapPlan:
    """Result of :func:`plan_block_swap`."""

    layers: int
    """Decoder layers to keep in host RAM, the last ones; 0 = everything fits."""
    total_layers: int
    swapped_bytes: int
    reserve_bytes: int
    """VRAM kept free per device for training (activations, logits, LoRA state)."""
    budgets: dict[int, int]
    device_plan: DeviceMapPlan | None = None
    """Multi-GPU placement of the resident layers; None on one device."""
    offload_embedding: bool = False
    """Move the input embedding to host RAM after the load (tried before any layer)."""
    embedding_bytes: int = 0
    notes: list[str] = field(default_factory=list)
    reserve_basis: str = ""
    """What an estimated ``reserve_bytes`` was sized for (empty when the caller passed it)."""
    expert_lora_rank: int | None = None
    """Lower LoRA rank the reserve allows on the expert stacks when ``lora_rank`` on them fits no layer count; None
    when the plan covers ``lora_rank`` there (or plans for the attention / dense linears only)."""

    def describe(self) -> str:
        moved = []
        if self.offload_embedding:
            moved.append(f"the input embedding ({self.embedding_bytes / _GiB:.2f} GiB)")
        if self.layers:
            moved.append(f"{self.layers} of {self.total_layers} decoder layers ({self.swapped_bytes / _GiB:.2f} GiB)")
        if not moved:
            head = f"block swap: not needed, the model fits keeping {self.reserve_bytes / _GiB:.2f} GiB free for training"
        else:
            head = (f"block swap: {' and '.join(moved)} stay in host RAM so "
                    f"{self.reserve_bytes / _GiB:.2f} GiB stays free for training")
        if self.reserve_basis:
            head += f" ({self.reserve_basis})"
        lines = [head]
        if self.device_plan is not None:
            lines.append(self.device_plan.describe())
        lines.extend(f"note: {n}" for n in self.notes)
        return "\n".join(lines)


def _uncounted_embedding_bytes(model: nn.Module, hf_quantizer: Any, sizes: Mapping[str, int]) -> int:
    """What ``sizes`` misses of the input embedding: transformers 4 charges it as quantised, bitsandbytes keeps it 16-bit."""
    if not type(hf_quantizer).__name__.startswith("Bnb"):
        return 0
    try:
        module = model.get_input_embeddings()
        weight = module.weight
        return max(0, weight.numel() * weight.element_size() - sizes[_name_of_module(model, module)])
    except (AttributeError, KeyError, NotImplementedError):
        return 0


# training_step_bytes came out up to 14% above a measured step; unsloth refuses a trainer's batch at the same share.
_STEP_SURELY_TAKES = 0.85


def plan_block_swap(
    model_name_or_path: str | None = None,
    *,
    model: nn.Module | None = None,
    hf_quantizer: Any = None,
    max_memory: Mapping[Any, Any] | None = None,
    seq_len: int = 2048,
    batch_size: int = 1,
    lora_rank: int = 16,
    reserve_bytes: int | None = None,
    prefetch_depth: int = 2,
    rows_per_chunk: int = 128,
    retained_rows: int = 0,
    headroom_bytes: int | None = None,
    safety_bytes: int = 256 * 1024 ** 2,
    free_space_policy: str = "balanced",
    no_split_module_classes: Sequence[str] | None = None,
    offload_embedding: bool = False,
    placement: str = "tail",
    trust_remote_code: bool = False,
    max_host_bytes: int | None = None,
    **config_kwargs: Any,
) -> BlockSwapPlan:
    """How many trailing decoder layers to keep in host RAM so training fits.

    Sized on the meta device, before anything loads. One GPU: the resident
    weights, the slot pool and ``reserve_bytes`` must fit its free memory. Two
    or more: :func:`plan_device_map` must place the resident model keeping
    ``reserve_bytes`` free on every card (the swapped tail fetches onto one card,
    so its slot pool is charged to each). ``reserve_bytes`` defaults to
    :func:`unsloth_zoo.block_swap.estimate_training_reserve_bytes` for
    ``seq_len * batch_size`` tokens and rank ``lora_rank`` LoRA on every linear;
    where no count keeps that, the logits the fused loss really builds are charged.

    ``offload_embedding`` (one GPU, untied embeddings): the input embedding may
    move to host RAM after the load, tried before any layer since only the looked
    up rows cross PCIe. The load itself still holds it on the card, so the
    resident weights alone must fit the budget too. Other large token tables
    (``extra_input_embeddings``) move with it, streamed to host during the load.

    ``placement``: which layers the count names (``block_swap.swap_indices``).

    ``max_host_bytes``: host RAM the swapped layers may take when no disk tier backs them (packed GGUF loads); a
    count over it is refused here, before any weight loads.

    Raises :class:`DeviceMapInfeasible` when even one resident layer does not fit.
    """
    from .block_swap import (
        find_decoder_layers, estimate_training_reserve_bytes, lora_param_count, _pool_bytes, _layer_signature,
        extra_input_embeddings, swap_indices, tables_load_straight_to_host, remember_small_logits, training_step_bytes,
    )

    config = None
    dropped = []
    if model is None:
        model, hf_quantizer, config = build_meta_model(
            model_name_or_path, trust_remote_code=trust_remote_code, **config_kwargs
        )
        # The loader keeps the table in host RAM: neither resident nor swapped.
        dropped = drop_no_placement_modules(model)
    config = config if config is not None else getattr(model, "config", None)

    devices = _usable_devices(max_memory)
    if not devices:
        raise DeviceMapInfeasible("block swap needs at least one usable CUDA device")
    budgets = {}
    for d in devices:
        if max_memory is not None:
            budgets[d] = _parse_size(max_memory[d] if d in max_memory else max_memory[str(d)])
        else:
            budgets[d] = int(torch.cuda.mem_get_info(d)[0])
    raw_budgets = dict(budgets)
    budgets, quantizer_note = _adjust_budgets_for_quantizer(budgets, hf_quantizer)
    notes = [quantizer_note] if quantizer_note else []

    layers = find_decoder_layers(model)
    names = [_name_of_module(model, layer) for layer in layers]
    sizes = _compute_module_sizes(model, hf_quantizer)
    # BlockSwap moves unshared parameters only: buffers and tensors shared across layers stay on the card.
    owners = {}
    for i, layer in enumerate(layers):
        for p in layer.parameters():
            owners.setdefault(id(p), set()).add(i)
    # Module sizes count each shared tensor once, under its first name: take it off only where it was counted.
    first_name = {}
    for k, p in model.named_parameters():
        first_name.setdefault(id(p), k)
    # MXFP4 and packed expert scales stay resident when their layer swaps: neither freed nor held in a slot.
    counted, missing = _mxfp4_scale_bytes(model, hf_quantizer)
    scales = {**counted, **missing}
    for name, (_, kept_on_card) in _packed_stack_bytes(model).items():
        scales[name] = scales.get(name, 0) + kept_on_card
    layer_scales = [sum(v for k, v in scales.items() if k.startswith(n + ".")) for n in names]
    layer_bytes = [
        max(0, sizes.get(n, 0)
            - sum(b.numel() * b.element_size() for b in layer.buffers())
            - sum(p.numel() * p.element_size() for p in layer.parameters()
                  if len(owners[id(p)]) > 1 and first_name.get(id(p), "").startswith(n + "."))
            - kept)
        for n, layer, kept in zip(names, layers, layer_scales)
    ]
    total = sizes.get("", sum(layer_bytes))
    L = len(layers)

    reserve_basis = ""
    dense_reserve = small_reserve = None
    small_logits = False
    expert_reserves = []
    estimated = reserve_bytes is None
    if estimated:
        lora_params = lora_param_count(layers, lora_rank)
        reserve_bytes, small_reserve = (estimate_training_reserve_bytes(
            config, seq_len, batch_size, extra_bytes = _lora_training_bytes(lora_params), device = devices[0],
            small_logits = small,
        ) for small in (False, True))
        reserve_basis = f"LoRA rank {lora_rank} with adamw_8bit"
        # MoE fallback when LoRA on every expert stack fits no count: dense-linear adapters (low-VRAM MoE recipe).
        dense_params = lora_param_count(layers, lora_rank, expert_stacks = False)
        if dense_params < lora_params:
            small_reserve = None   # the full logits charge is also the room expert stacks are decoded in
            dense_reserve = estimate_training_reserve_bytes(
                config, seq_len, batch_size, extra_bytes = _lora_training_bytes(dense_params), device = devices[0]
            )
            # Before dropping the expert stacks: the same adapters at a lower rank there (expert LoRA is linear in r).
            expert_rank = lora_rank // 2
            while expert_rank >= _MIN_EXPERT_LORA_RANK:
                params = dense_params + (lora_params - dense_params) * expert_rank // lora_rank
                expert_reserves.append((expert_rank, estimate_training_reserve_bytes(
                    config, seq_len, batch_size, extra_bytes = _lora_training_bytes(params), device = devices[0]
                )))
                expert_rank //= 2
        reserve_note = len(notes)
        notes.append(
            f"the reserve assumes LoRA rank {lora_rank} on every linear and expert stack, trained with adamw_8bit "
            f"(Unsloth's default optimizer); a 32-bit AdamW needs {lora_params * 10 / _GiB:.2f} GiB more: "
            "pass reserve_bytes or a fixed layer count"
        )
    reserve_bytes = int(reserve_bytes)

    # Every non-LoRA weight: nothing is frozen yet on the meta model.
    layer_sigs = [
        _layer_signature([(k, p) for k, p in layer.named_parameters() if "lora_" not in k])
        for layer in layers
    ]

    def swapped(n):
        return [layer_bytes[i] for i in swap_indices(L, n, placement)]

    # `embedding` sits on the card during the load and moves after it; `streamed` tables move as they load.
    embedding = streamed = largest_table = 0
    if offload_embedding and len(devices) == 1:
        head_name, head_mod = resolve_output_head(model)
        getter = getattr(model, "get_input_embeddings", None)
        inp = getter() if callable(getter) else None
        name = _name_of_module(model, inp) if inp is not None else None
        if name is not None and not head_is_tied(model, head_mod):
            embedding = sizes.get(name, 0)
        tables = [sizes.get(n, 0) for n, _ in extra_input_embeddings(model)]
        streamed, largest_table = sum(tables), max(tables, default = 0)
        if tables_load_straight_to_host():
            largest_table = 0
    use_embedding = False

    def fits(n):
        out = swapped(n)
        pool = _pool_bytes(out, prefetch_depth, [layer_sigs[i] for i in swap_indices(L, n, placement)]) if n else 0
        if len(devices) == 1:
            resident = total - sum(out) - (streamed if use_embedding else 0)
            off = embedding if use_embedding else 0
            # Load peak: on transformers 4 a whole streamed table passes through the card.
            in_flight = largest_table if use_embedding else 0
            ok = (
                resident - off + pool + reserve_bytes <= budgets[devices[0]]
                and resident + max(pool, in_flight) <= budgets[devices[0]]
            )
            return ok, None
        excluded = [names[i] for i in swap_indices(L, n, placement)]
        # Excluded layers' MXFP4 scales still land on the card, beside the slot pool.
        pool += sum(layer_scales[i] for i in swap_indices(L, n, placement))
        # The slot pool lives on the head's card: accept a plan only if the head landed on the card charged.
        for pool_device in (reversed(devices) if n else devices[:1]):
            # plan_device_map applies the quantizer's haircut itself: hand it the raw budgets, the pool scaled to survive it.
            max_memory = {
                d: raw_budgets[d] - (pool * raw_budgets[d] // max(budgets[d], 1) if d == pool_device else 0)
                for d in devices
            }
            if max_memory[pool_device] <= 0:
                continue  # this card cannot hold the pool; try the next
            try:
                plan = plan_device_map(
                    model,
                    max_memory = max_memory,
                    rows_per_chunk = rows_per_chunk,
                    retained_rows = retained_rows,
                    headroom_bytes = headroom_bytes,
                    safety_bytes = safety_bytes,
                    activation_reserve_bytes = reserve_bytes,
                    free_space_policy = free_space_policy,
                    hf_quantizer = hf_quantizer,
                    no_split_module_classes = no_split_module_classes,
                    prefer_head_device = pool_device if n else None,
                    exclude_modules = excluded,
                )
            except DeviceMapInfeasible:
                continue
            if plan is not None:
                return True, plan
        return False, None

    def search(allow_embedding = True):
        nonlocal use_embedding
        use_embedding = False
        ok, plan = fits(0)
        if not ok and allow_embedding and (embedding or streamed):
            use_embedding = True
            ok, plan = fits(0)
        if ok:
            return 0, plan
        # Identical layers: feasibility only improves as more leave the cards, so bisect on the count.
        lo, hi = 1, L - 1
        ok_hi, plan_hi = fits(hi)
        if not ok_hi:
            raise DeviceMapInfeasible(
                f"Even with {hi} of {L} decoder layers in host RAM the model does not fit while "
                f"keeping {reserve_bytes / _GiB:.2f} GiB free for training"
                + (f" ({reserve_basis})" if reserve_basis else "")
                + " on "
                + ", ".join(f"cuda:{d} ({budgets[d] / _GiB:.2f} GiB free)" for d in devices)
                + ". Lower max_seq_length or the batch size, or add a GPU."
            )
        n, plan = hi, plan_hi
        if len(set(layer_sigs)) == 1:
            while lo < n:
                mid = (lo + n) // 2
                ok_mid, plan_mid = fits(mid)
                if ok_mid:
                    n, plan = mid, plan_mid
                else:
                    lo = mid + 1
        else:
            # Spread picks for n and n + 1 are not nested: mixed layers can fit at n but not at n + 1.
            # Under a host cap the first card fit may hold more host RAM than a later count: take the first under it.
            first = None
            for m in range(lo, hi):
                ok_m, plan_m = fits(m)
                if not ok_m:
                    continue
                first = first or (m, plan_m)
                if not over_host(m):
                    return m, plan_m
            if first is not None and over_host(n):
                n, plan = first
        return n, plan

    def host_bytes(n):
        return sum(swapped(n)) + (embedding + streamed if use_embedding else 0)

    def over_host(n):
        return max_host_bytes is not None and host_bytes(n) > max_host_bytes

    def capped_search():
        # The embedding is tried first; under a host cap it may need to stay on the card while layers move instead.
        nonlocal use_embedding
        n, plan = search()
        if use_embedding and over_host(n):
            try:
                n2, plan2 = search(allow_embedding = False)
                if not over_host(n2):
                    return n2, plan2
            except DeviceMapInfeasible:
                pass
            use_embedding = True
        return n, plan

    def attempt():
        try:
            return (*capped_search(), None)
        except DeviceMapInfeasible as error:
            return 0, None, error

    def tight(error):
        # The reserve estimate runs high: refuse only a step that surely does not fit.
        nonlocal use_embedding, reserve_bytes
        # A dense model was already planned with the smaller logits charge.
        if (not estimated or dense_reserve is None or len(devices) != 1 or L < 2
                or os.environ.get("UNSLOTH_OFFLOAD_AUTO_TIGHT", "1").strip().lower() in ("0", "false", "no", "off")):
            raise error
        use_embedding = bool(embedding or streamed)
        out = swapped(L - 1)
        pool = _pool_bytes(out, prefetch_depth, [layer_sigs[i] for i in swap_indices(L, L - 1, placement)])
        resident = total - sum(out) - (streamed if use_embedding else 0)
        off = embedding if use_embedding else 0
        left = budgets[devices[0]] - (resident - off + pool)
        try:
            step = training_step_bytes(
                config, seq_len, batch_size, device = devices[0],
                extra_bytes = _lora_training_bytes(dense_params),
                logit_rows = 2048,   # also the room expert stacks are decoded in
            )
        except Exception:
            raise error
        if (left < _STEP_SURELY_TAKES * step or over_host(L - 1)
                or resident + max(pool, largest_table if use_embedding else 0) > budgets[devices[0]]):
            raise error
        notes.append(
            f"a training step of {seq_len * batch_size} tokens may take up to {reserve_bytes / _GiB:.2f} GiB, and "
            f"{left / _GiB:.2f} GiB stays free with {L - 1} of {L} decoder layers in host RAM: lower max_seq_length "
            "or the batch size if training runs out of memory"
        )
        reserve_bytes = left
        return L - 1, None

    n, plan, full_error = attempt()
    if (full_error is not None or over_host(n)) and small_reserve is not None and small_reserve < reserve_bytes:
        # Any other load keeps the full charge: larger batches rely on that room.
        reserve_bytes, small_logits = small_reserve, True
        uncounted = _uncounted_embedding_bytes(model, hf_quantizer, sizes)
        total += uncounted
        embedding += uncounted if embedding else 0
        reserve_basis += f", batches of {max(2, batch_size)} x {seq_len} tokens"
        n, plan, full_error = attempt()
    expert_lora_rank = fitting_rank = None
    if full_error is not None or over_host(n):
        # Each search may move the embedding decision: the fallbacks below read the full plan's.
        full_reserve, full_embedding = reserve_bytes, use_embedding
        for rank, reserve in expert_reserves:
            reserve_bytes = reserve
            try:
                n_r, plan_r = capped_search()
            except DeviceMapInfeasible:
                continue
            if over_host(n_r):
                continue
            fitting_rank = rank
            if _expert_lora_lower_rank_enabled():
                n, plan, expert_lora_rank = n_r, plan_r, rank
            break
        if expert_lora_rank is None:
            reserve_bytes, use_embedding = full_reserve, full_embedding
    if expert_lora_rank is not None:
        reserve_basis = f"LoRA rank {lora_rank} with adamw_8bit, rank {expert_lora_rank} on the expert stacks"
        notes[reserve_note] = (
            f"the reserve assumes LoRA rank {lora_rank} on the attention / dense linears and rank {expert_lora_rank} "
            f"on the expert stacks, trained with adamw_8bit (Unsloth's default optimizer): pass reserve_bytes or a "
            "fixed layer count"
        )
        notes.append(
            f"LoRA rank {lora_rank} on every expert stack would need {(full_reserve - reserve_bytes) / _GiB:.2f} GiB "
            "more, which no layer count frees "
            + ("on this card" if full_error is not None else "within the host RAM the offload may use")
            + f": planned for rank {expert_lora_rank} on the expert stacks instead."
        )
    elif (full_error is not None or over_host(n)) and dense_reserve is not None and dense_reserve < reserve_bytes:
        expert_bytes = reserve_bytes - dense_reserve
        reserve_bytes = dense_reserve
        reserve_basis = f"LoRA rank {lora_rank} with adamw_8bit on the dense linears"
        notes[reserve_note] = (
            f"the reserve assumes LoRA rank {lora_rank} on the attention / dense linears, trained with adamw_8bit "
            f"(Unsloth's default optimizer); a 32-bit AdamW needs {dense_params * 10 / _GiB:.2f} GiB more: "
            "pass reserve_bytes or a fixed layer count"
        )
        notes.append(
            f"LoRA on every expert stack would need {expert_bytes / _GiB:.2f} GiB more, which no layer count frees "
            + ("on this card" if full_error is not None else "within the host RAM the offload may use")
            + ": planned for adapters on the attention / dense linears only. Adapters on the expert stacks as well "
            "will not fit at this sequence length."
            + (
                f" To train the expert stacks too at rank {fitting_rank}, which fits (slower steps, more trainable "
                f"parameters), set {EXPERT_LORA_LOWER_RANK_ENV}=1 before loading."
                if fitting_rank is not None
                else ""
            )
        )
        try:
            n, plan = capped_search()
        except DeviceMapInfeasible as error:
            n, plan = tight(error)
    elif full_error is not None:
        n, plan = tight(full_error)
    if over_host(n):
        moved = f"{n} of {L} decoder layers" + (" and the input embedding" if use_embedding else "")
        raise DeviceMapInfeasible(
            f"offload_layers = 'auto' needs {moved} ({host_bytes(n) / _GiB:.2f} GiB) in host RAM "
            f"to keep {reserve_bytes / _GiB:.2f} GiB free for training"
            + (f" ({reserve_basis})" if reserve_basis else "")
            + f", but only {max_host_bytes / _GiB:.2f} GiB of host RAM is available for them. Lower max_seq_length "
            "or the batch size, or free host RAM."
        )
    if plan is not None and dropped:
        plan.device_map = unmap_dropped_modules(plan.device_map, model, dropped)
    if small_reserve is not None:
        remember_small_logits(config, small_logits)
    return BlockSwapPlan(
        layers = n,
        total_layers = L,
        swapped_bytes = sum(swapped(n)),
        reserve_bytes = reserve_bytes,
        budgets = budgets,
        device_plan = plan,
        offload_embedding = use_embedding,
        embedding_bytes = embedding + streamed if use_embedding else 0,
        notes = notes,
        reserve_basis = reserve_basis,
        expert_lora_rank = expert_lora_rank,
    )
