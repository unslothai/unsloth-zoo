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

"""Rollout routing replay (R3) for MoE GRPO with a colocated vLLM engine.

Opt-in with UNSLOTH_GRPO_ROUTING_REPLAY=1. vLLM (>= 0.14, `enable_return_routed_experts`)
returns the experts it routed every prompt and generated token to. The trainer then forces
those expert ids in its own forwards (old / ref / new logprobs, the loss forward and the
gradient checkpointing recompute), while the routing weights are still recomputed from the
trainer's router logits over the forced ids, so the router keeps its gradient.

Rows are matched by content: the key is the row's attended token ids (the training attention
mask, else the token ids with pad ids dropped on both sides), so any reordering, chunking, left
packing or sequence packing of the batch still finds its rollout. Every `llm.generate` call
between two training forwards belongs to one rollout, so a rollout split into sub-batches is
kept whole. A row or token with no match keeps its natural routing.

Multi-turn rollouts: vLLM re-prefills earlier turns and returns prefill routes for them, but those tokens were
sampled with their own turn's routes and weights, so those are kept (UNSLOTH_GRPO_ROUTING_REPLAY_TURNS=0 turns this off).

Routing weights (UNSLOTH_GRPO_ROUTING_REPLAY_WEIGHTS, on by default with R3, vLLM >= 0.28): the
colocated engine is patched to return the router's fp32 top-k weights next to the ids, and the
trainer forward uses those values. The gradient still goes through the trainer's own weights over
the forced ids (straight-through), so a trainable router and the hidden states feeding a frozen
one keep their gradient. Older vLLM returns ids only and the weights are recomputed as before.

Old-policy replay (R2, UNSLOTH_GRPO_ROUTING_REPLAY_R2=1, no vLLM needed): after each rollout (a
vLLM `generate` call, or a forward with a KV cache, i.e. HF generation), the first trainer forward of
a row records the experts it was routed to. That forward is the one pi_old comes from (TRL's
no-grad old logprob forward, or the first policy forward when pi_old is taken from it), so the later
forwards of that row (num_iterations > 1, later minibatches) replay them. Rows R3 has rollout routes
for keep those.

Looped models (Inkling-2 style, `loop_num_passes` > 1, the same decoder layers and routers run once per
pass): R2 records and replays each visit of a looped layer on its own (visit v of layer i is row
v * num_layers + i), counting the visits of every decoder forward; a checkpoint recompute finds its visit by the
router input it reproduces. R3 needs a vLLM that captures one row per layer visit (vLLM >= 0.35); otherwise R3 stays off.
"""

__all__ = [
    "ROUTING_REPLAY_ENV",
    "ROUTING_REPLAY_WEIGHTS_ENV",
    "ROUTING_REPLAY_R2_ENV",
    "ROUTING_REPLAY_TURNS_ENV",
    "routing_replay_requested",
    "routing_weights_requested",
    "old_policy_replay_requested",
    "vllm_supports_routed_experts",
    "routing_replay_engine_args",
    "record_routed_experts",
    "wrap_vllm_generate",
    "install_routing_replay",
    "routing_replay_stats",
    "reset_routing_replay",
]

import functools
import inspect
import math
import os
import re
import sys
import typing
import warnings
from collections import OrderedDict
from collections.abc import Sequence
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROUTING_REPLAY_ENV = "UNSLOTH_GRPO_ROUTING_REPLAY"
ROUTING_REPLAY_WEIGHTS_ENV = "UNSLOTH_GRPO_ROUTING_REPLAY_WEIGHTS"
ROUTING_REPLAY_R2_ENV = "UNSLOTH_GRPO_ROUTING_REPLAY_R2"
ROUTING_REPLAY_TURNS_ENV = "UNSLOTH_GRPO_ROUTING_REPLAY_TURNS"
# Opt-in: later tool turns set vLLM's routed_experts_prompt_start (>= 0.22) to skip the prefix an earlier turn recorded.
ROUTING_REPLAY_PROMPT_START_ENV = "UNSLOTH_GRPO_ROUTING_REPLAY_PROMPT_START"
_LAYER_INDEX_RE = re.compile(r"\.layers\.(\d+)\.")
_MAX_ROLLOUTS = 2
_MAX_CALLS_PER_ROLLOUT = 64
# Leak guard only: evicting a forward awaiting its recompute makes that recompute route naturally.
_MAX_PENDING = 1024
# R2 rows kept (old-policy routes of the latest no-grad forwards); older ones route naturally.
_MAX_R2_ROWS = 8192


def routing_replay_requested():
    return os.environ.get(ROUTING_REPLAY_ENV, "0") == "1"


def routing_weights_requested():
    return routing_replay_requested() and os.environ.get(ROUTING_REPLAY_WEIGHTS_ENV, "1") == "1"


def old_policy_replay_requested():
    return os.environ.get(ROUTING_REPLAY_R2_ENV, "0") == "1"


# Set once the colocated vLLM is patched to return weights: (ids | fp32 low 16 bits | high 16 bits).
_VLLM_WEIGHTS_PACKED = False
# The top-k of the engine this process built with the patch; routes from any other engine (an
# out-of-process server) keep their plain k columns and are read as ids only.
_PACKED_TOP_K = None


# Rollout weights further than this from the trainer's own weights over the same experts are not
# this router's (a scaled or differently normalised vLLM router): those rows keep the trainer's.
def _weight_tolerance():
    # A literal: a float global traced with dynamic shapes is a graph input, which a checkpointed body (a tiled
    # MoE block) cannot lift.
    return 0.1


def _pack_routed_weights(topk_ids, topk_weights):
    # GPU ops only: runs inside vLLM's CUDA graph capture, replayed every decode step.
    bits = topk_weights.float().contiguous().view(torch.int32)
    return torch.cat([topk_ids.to(torch.int32), bits & 0xFFFF, (bits >> 16) & 0xFFFF], dim = -1)


def _host_tensor(x):
    # vLLM captures are numpy: as_tensor would place them on a non-CPU default device (torch.set_default_device).
    return x if torch.is_tensor(x) else torch.as_tensor(x, device = "cpu")


def _unpack_routed_weights(routed, top_k):
    """vLLM's widened capture [..., 3k] -> (ids [..., k], fp32 weights [..., k])."""
    routed = _host_tensor(routed).to(torch.int64)
    ids = routed[..., :top_k]
    bits = (routed[..., top_k : 2 * top_k] & 0xFFFF) | ((routed[..., 2 * top_k :] & 0xFFFF) << 16)
    # int64 -> int32 keeps the low 32 bits, i.e. the fp32 pattern.
    weights = bits.to(torch.int32).view(torch.float32)
    return ids, weights


def _select_reads_capture_fn(select):
    """True when vLLM's BaseRouter._select_experts reads self.capture_fn itself, as 0.28 - 0.34 do to capture the
    logical ids before the EPLB map; the wrapper below swaps that attribute for the call. A probe of the attribute
    names the compiled function loads, not of its source text, so a reformat or a renamed local keeps it."""
    if select is None:
        return False
    code = getattr(inspect.unwrap(select), "__code__", None)
    return code is not None and "capture_fn" in code.co_names


def _patch_vllm_routed_weights():
    """Make the in-process vLLM return fp32 top-k weights beside the expert ids. Every transport
    (0.28 - 0.30 slot buffer, 0.31+ aux output connector) sizes itself from
    _get_routed_experts_shape, so widening its top-k to 3k columns (ids, low and high halves of the
    fp32 bits; 257 experts selects uint16) carries the weights end to end. True when patched."""
    global _VLLM_WEIGHTS_PACKED
    if _VLLM_WEIGHTS_PACKED:
        return True
    try:
        from vllm.model_executor.layers.fused_moe import routed_experts_capturer as capturer_module
        from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
    except Exception:
        return False
    shape_fn = getattr(capturer_module, "_get_routed_experts_shape", None)
    capturer_cls = getattr(capturer_module, "RoutedExpertsCapturer", None)
    select = getattr(BaseRouter, "_select_experts", None)
    capture = getattr(capturer_cls, "capture", None)
    if shape_fn is None or capture is None or not _select_reads_capture_fn(select):
        return False
    if getattr(shape_fn, "_unsloth_routed_weights", False):
        _VLLM_WEIGHTS_PACKED = True
        return True

    @functools.wraps(shape_fn)
    def routed_experts_shape(*args, **kwargs):
        global _PACKED_TOP_K
        num_layers, num_experts, top_k = shape_fn(*args, **kwargs)
        _PACKED_TOP_K = top_k
        return num_layers, max(num_experts, 257), 3 * top_k

    @functools.wraps(capture)
    def capture_with_weights(self, layer_id, topk_ids, *args, **kwargs):
        width = self.device_buffer.shape[-1]
        if topk_ids.dim() == 2 and 3 * topk_ids.shape[-1] == width:
            # Ids only (a monolithic kernel, a model's own capture source): zero weights = none.
            topk_ids = torch.cat([topk_ids.to(torch.int32), topk_ids.new_zeros(
                (topk_ids.shape[0], 2 * topk_ids.shape[-1]), dtype = torch.int32,
            )], dim = -1)
        return capture(self, layer_id, topk_ids, *args, **kwargs)

    @functools.wraps(select)
    def select_experts_with_weights(self, *args, **kwargs):
        capture_fn = self.capture_fn
        if capture_fn is None:
            return select(self, *args, **kwargs)
        logical = []
        # The original captures the logical ids before EPLB mapping: take them from its call.
        self.capture_fn = logical.append
        try:
            topk_weights, topk_ids = select(self, *args, **kwargs)
        finally:
            self.capture_fn = capture_fn
        capture_fn(_pack_routed_weights(logical[0] if logical else topk_ids, topk_weights))
        return topk_weights, topk_ids

    routed_experts_shape._unsloth_routed_weights = True
    capturer_module._get_routed_experts_shape = routed_experts_shape
    capturer_cls.capture = capture_with_weights
    BaseRouter._select_experts = select_experts_with_weights
    _VLLM_WEIGHTS_PACKED = True
    return True


def _engine_arg_names():
    try:
        from vllm import EngineArgs
        return set(inspect.signature(EngineArgs).parameters)
    except Exception:
        return set()


def vllm_supports_routed_experts():
    return "enable_return_routed_experts" in _engine_arg_names()


def _config_is_moe(config):
    for sub in (config, getattr(config, "text_config", None)):
        if sub is None:
            continue
        for name in ("num_experts", "num_local_experts", "n_routed_experts"):
            value = getattr(sub, name, None)
            if isinstance(value, int) and value > 1:
                return True
    return False


def _config_is_hybrid_attention(config):
    # Mixed layer kinds (sliding + full, linear / mamba + full) give vLLM several KV cache groups.
    for sub in (config, getattr(config, "text_config", None)):
        if sub is None:
            continue
        for name in ("layer_types", "layers_block_type", "hybrid_override_pattern"):
            value = getattr(sub, name, None)
            if isinstance(value, (list, tuple, str)) and len(set(value)) > 1:
                return True
    return False


def _loop_passes(config):
    """Passes over the same decoder layers (Inkling-2 style looped models), 1 when not looped."""
    for sub in (config, getattr(config, "text_config", None)):
        if sub is None:
            continue
        loop = getattr(sub, "loop_config", None)
        for value in (
            getattr(sub, "loop_num_passes", None),
            getattr(sub, "num_loop_passes", None),
            loop.get("num_passes", None) if isinstance(loop, dict) else None,
        ):
            # First set value wins: a serving override of 1 pass must not fall through to loop_config.
            if isinstance(value, int) and not isinstance(value, bool):
                return value if value > 1 else 1
    return 1


def _loop_core(config):
    for sub in (config, getattr(config, "text_config", None)):
        if sub is None:
            continue
        start, end = getattr(sub, "loop_layer_index_start", None), getattr(sub, "loop_layer_index_end", None)
        loop = getattr(sub, "loop_config", None)
        if (start is None or end is None) and isinstance(loop, dict):
            start, end = loop.get("core_start", None), loop.get("core_end", None)
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end:
            return range(start, end)
    return None


def _visit_map(config, num_layers = None):
    """(trainer rows, vLLM rows, vLLM width) per layer visit of a looped model; None unless looped with known layers."""
    passes, core = _loop_passes(config), _loop_core(config)
    if passes <= 1 or core is None:
        return None
    if num_layers is None:
        for sub in (getattr(config, "text_config", None), config):
            num_layers = getattr(sub, "num_hidden_layers", None) if sub is not None else None
            if isinstance(num_layers, int):
                break
    if not isinstance(num_layers, int) or core.stop > num_layers:
        return None
    keys, rows = [], []
    for i in range(num_layers):
        if i < core.start:
            visits = [i]
        elif i >= core.stop:
            visits = [i + (passes - 1) * len(core)]
        else:
            visits = [i + v * len(core) for v in range(passes)]
        for v, row in enumerate(visits):
            keys.append(v * num_layers + i)
            rows.append(row)
    return torch.tensor(keys, device = "cpu"), torch.tensor(rows, device = "cpu"), num_layers + (passes - 1) * len(core)


def _vllm_captures_layer_visits():
    """True when vLLM sizes its routed-experts capture by num_layer_visits; probes past Unsloth's routing-weights wrapper."""
    try:
        from vllm.model_executor.layers.fused_moe import routed_experts_capturer as capturer_module
        shape_fn = inspect.unwrap(capturer_module._get_routed_experts_shape)
        model_config = SimpleNamespace(
            hf_text_config = SimpleNamespace(num_layer_visits = 5),
            get_total_num_hidden_layers = lambda: 3,
            get_num_experts = lambda: 4,
            get_num_experts_per_tok = lambda: 2,
        )
        return shape_fn(SimpleNamespace(model_config = model_config))[0] == 5
    except Exception:
        return False


def _looped_r3_supported(config):
    return _visit_map(config) is not None and _vllm_captures_layer_visits()


def _warn_looped(passes):
    warnings.warn(
        f"Unsloth: rollout routing replay ({ROUTING_REPLAY_ENV}) is off for this looped model (loop_num_passes = "
        f"{passes}): this vLLM's routed experts capture keeps one row per layer (vLLM >= 0.35 keeps one per layer "
        f"visit), and every pass reuses the same layers and routers, so the passes' routes would overwrite each other. "
        f"Old-policy replay ({ROUTING_REPLAY_R2_ENV}=1) records every pass on its own and stays available.",
        stacklevel = 3,
    )


def _vllm_at_least(major, minor):
    try:
        from importlib.metadata import version
        release = version("vllm").split("+")[0].split(".")
        return (int(release[0]), int(re.match(r"\d+", release[1]).group(0))) >= (major, minor)
    except Exception:
        # Unknown version: trust the engine arg check above.
        return True


def routing_replay_engine_args(config):
    """Extra vLLM engine args, empty unless requested, supported and the model is MoE."""
    if not routing_replay_requested() or not _config_is_moe(config):
        return {}
    if _loop_passes(config) > 1 and not _looped_r3_supported(config):
        _warn_looped(_loop_passes(config))
        return {}
    if not vllm_supports_routed_experts():
        warnings.warn(
            f"Unsloth: {ROUTING_REPLAY_ENV}=1 needs a vLLM with enable_return_routed_experts "
            "(0.14 or newer, 0.21 or newer for hybrid attention MoE). "
            "Routing replay is off.",
            stacklevel = 2,
        )
        return {}
    if _config_is_hybrid_attention(config) and not _vllm_at_least(0, 21):
        # vLLM 0.14-0.20 IndexError on hybrid models' first generate; 0.21 indexes by position.
        warnings.warn(
            f"Unsloth: {ROUTING_REPLAY_ENV}=1 needs vLLM 0.21 or newer for hybrid attention MoE "
            "models. Routing replay is off.",
            stacklevel = 2,
        )
        return {}
    args = {"enable_return_routed_experts": True}
    if "async_scheduling" in _engine_arg_names() and (
        (_vllm_at_least(0, 21) and not _vllm_at_least(0, 22)) or _vllm_at_least(0, 31)
    ):
        # vLLM 0.21 refuses routed experts capture with (default-on) async scheduling. From 0.31 the capture
        # goes through the aux output connector, and with async scheduling a prefix cache reset between two
        # generate calls (merged rollouts, weight syncs) fails the next step with "auxiliary output
        # generation changed with output in flight" (Qwen3-30B-A3B GRPO, vLLM 0.34, rollout 4).
        args["async_scheduling"] = False
    # Fused FlashInfer MoE kernels (auto on Blackwell) pick experts internally and leave the
    # capture all zeros (vllm-project/vllm#44116); the Triton backend goes through the hook.
    if "moe_backend" in _engine_arg_names():
        args["moe_backend"] = "triton"
    if routing_weights_requested() and not _patch_vllm_routed_weights():
        warnings.warn(
            f"Unsloth: {ROUTING_REPLAY_WEIGHTS_ENV}=1 needs vLLM 0.28 or newer to return routing weights; "
            "routing replay forces the rollout's expert ids and recomputes their weights.",
            stacklevel = 2,
        )
    return args


class _ReplayState:
    def __init__(self):
        # rollout id -> [(store, unpadded)], one entry per llm.generate call of that rollout.
        self.generations = OrderedDict()
        self.generation_id = 0
        self.forwarded_since_record = True
        self.pad_token_id = None
        self.current = None
        # Checkpoint recompute replays its own forward after later forwards (chunked GRPO).
        self.in_forward = False
        self.record = None
        self.pending = []
        # Read in compiled regions instead of the list, whose length would become a Dynamo guard.
        self.has_pending = False
        self.recomputed = False
        # Input addresses of the layer running now. One slot, not a dict keyed by layer: a Dynamo guard per layer.
        self.layer_input = None
        self.stats = dict(
            recorded = 0,
            forwards = 0,
            replayed_tokens = 0,
            unmatched_tokens = 0,
            router_calls_replayed = 0,
            router_calls_natural = 0,
            router_calls_recomputed = 0,
            r2_recorded = 0,
            r2_replayed_tokens = 0,
        )
        self.changed = None
        self.warned_invalid = False
        self.warned_evicted = False
        self.warned_visits = False
        # Rollout fp32 routing weights [tokens, layers, k] beside `current` (NaN: none for that row).
        self.current_weights = None
        # R2: old-policy routes recorded by forwards without grad, attended tokens -> int16 rows.
        self.r2_on = False
        self.r2_exact = OrderedDict()
        self.r2_unpadded = OrderedDict()
        self.r2_capture = None
        self.r2_meta = None
        # Rollouts seen: R2 records nothing before the first, and each one starts a fresh table.
        self.r2_rollout = 0
        self.r2_generating = False
        self.num_layers = None
        self.moe_layers = ()
        # Looped models: loop passes, and router calls per layer in the current forward.
        self.passes = 1
        self.visits = {}
        self.r3_off = False
        self.visit_map = None


_STATE = _ReplayState()


def reset_routing_replay():
    global _STATE
    _STATE = _ReplayState()


def routing_replay_stats():
    out = dict(_STATE.stats)
    changed = [0, 0] if _STATE.changed is None else _STATE.changed.reshape(-1).tolist()
    out["changed_selections"] = int(changed[0])
    out["replayed_weight_rows"] = int(changed[1]) if len(changed) > 1 else 0
    return out


def _make_key(token_ids, pad_token_id):
    if pad_token_id is None:
        return tuple(token_ids)
    return tuple(t for t in token_ids if t != pad_token_id)


# A row two captures disagreed on: natural like -1, but known, so prefix reuse must not fill it.
_DISPUTED = -2


def _agreed(a, b):
    """Disagreeing rows: _DISPUTED (not -1) if both routed or either disputed, else natural."""
    if a.shape != b.shape:
        return a
    same = (a.sort(dim = -1).values == b.sort(dim = -1).values).all(dim = -1, keepdim = True)
    routed = lambda x: ~(x < 0).all(dim = -1, keepdim = True) | (x == _DISPUTED).all(dim = -1, keepdim = True)
    natural = torch.where(routed(a) & routed(b), _DISPUTED, -1).to(a.dtype).expand_as(a)
    return torch.where(same, a, natural)


def _count_conflicts(a, b):
    if a.shape != b.shape:
        return
    merged = _agreed(a, b)
    natural = lambda x: (x < 0).all(dim = -1)
    conflicts = int((natural(merged) & ~natural(a) & ~natural(b)).sum())
    if conflicts:
        _STATE.stats["conflicting_routes"] = _STATE.stats.get("conflicting_routes", 0) + conflicts


def _fill_prefix(rows, full, start, store, weights = None):
    """Fill rows [0, start) from this rollout's captures sharing that prefix; disagreeing captures leave -1.
    `weights`: this capture's weight rows, filled from the same captures as the ids (so their order matches)."""
    prefix = tuple(full[:start])
    stores = [store]
    if not _STATE.forwarded_since_record and _STATE.generations:
        # Earlier rollouts ran on older weights: their routes are not this policy's.
        stores += [call[0] for call in reversed(next(reversed(_STATE.generations.values())))]
    merged = rows[:start].clone()
    merged_weights = None if weights is None else weights[:start].clone()
    seen = torch.zeros(rows.shape[:-1], dtype = torch.bool, device = rows.device)[:start]
    conflict = seen.clone()
    for candidate in stores:
        for key, earlier in candidate.items():
            m = min(start, len(key))
            if m == 0 or earlier.shape[1:] != rows.shape[1:] or key[:m] != prefix[:m]:
                continue
            part = earlier[:m]
            routed = ~(part < 0).all(dim = -1)
            same = (part.sort(dim = -1).values == merged[:m].sort(dim = -1).values).all(dim = -1)
            conflict[:m] |= routed & seen[:m] & ~same
            conflict[:m] |= (part == _DISPUTED).all(dim = -1)
            new = routed & ~seen[:m]
            if bool(new.any()):
                merged[:m] = torch.where(new.unsqueeze(-1), part, merged[:m])
                if merged_weights is not None:
                    earlier_weights = getattr(candidate, "weights", {}).get(key, None)
                    part_weights = torch.full(part.shape, float("nan"), device = part.device) if earlier_weights is None \
                        or earlier_weights.shape[1:] != part.shape[1:] else earlier_weights[:m]
                    merged_weights[:m] = torch.where(new.unsqueeze(-1), part_weights, merged_weights[:m])
                seen[:m] |= new
    keep = seen & ~conflict
    rows[:start] = torch.where(keep.unsqueeze(-1), merged, rows[:start])
    if weights is not None:
        weights[:start] = torch.where(keep.unsqueeze(-1), merged_weights, weights[:start])


def _earlier_turns(prompt_ids, width):
    """(expert rows, weight rows or None) of the longest earlier call that is a proper prefix of `prompt_ids`; (None, None) if none."""
    if os.environ.get(ROUTING_REPLAY_TURNS_ENV, "1") == "0":
        return None, None
    if _STATE.forwarded_since_record or not _STATE.generations:
        # Earlier rollouts ran on older weights: their routes are not this policy's.
        return None, None
    prompt = tuple(prompt_ids)
    best = best_weights = None
    length = 0
    for store, _, _ in next(reversed(_STATE.generations.values())):
        for key, earlier in store.items():
            n = len(key)
            if n < length or n >= len(prompt) or n == 0 or earlier.shape[1:] != width or prompt[:n] != key:
                continue
            weights = getattr(store, "weights", {}).get(key, None)
            if n > length or best is None:
                best, best_weights, length = earlier, weights, n
            else:
                best = _agreed(best, earlier)
    return best, best_weights


def _keep_earlier_turns(rows, wrows, prompt_ids):
    earlier, earlier_weights = _earlier_turns(prompt_ids, tuple(rows.shape[1:]))
    if earlier is None:
        return wrows
    n = earlier.shape[0]
    # Rows the earlier turn never forwarded (its last sampled token) keep this capture's.
    known = ~(earlier < 0).all(dim = -1) | (earlier == _DISPUTED).all(dim = -1)
    rows[:n] = torch.where(known.unsqueeze(-1), earlier, rows[:n])
    if earlier_weights is not None and earlier_weights.shape == earlier.shape and wrows is None:
        wrows = torch.full(rows.shape, float("nan"), dtype = torch.float32, device = rows.device)
    if wrows is not None:
        taken = torch.full(earlier.shape, float("nan"), dtype = torch.float32, device = earlier.device) \
            if earlier_weights is None or earlier_weights.shape != earlier.shape else earlier_weights.float()
        wrows[:n] = torch.where(known.unsqueeze(-1), taken, wrows[:n])
    _STATE.stats["earlier_turn_rows"] = _STATE.stats.get("earlier_turn_rows", 0) + int(known.reshape(n, -1).any(-1).sum())
    return wrows


class _Store(dict):
    """token ids -> expert id rows of one generate call; `weights` holds their fp32 routing weights
    (NaN where vLLM returned none) for the keys it has them for."""

    def __init__(self):
        super().__init__()
        self.weights = {}
        # Keys vLLM returned no routes for: an older rollout's capture must not stand in.
        self.missing = set()


def _narrow_ids(ids):
    # Checked while still wide: an id past int16 would wrap onto a real expert. Negative ids stay sentinels.
    ids = _host_tensor(ids).long()
    ids = torch.where((ids < 0) | (ids > torch.iinfo(torch.int16).max), torch.full_like(ids, -1), ids)
    return ids.to(torch.int16)


def _as_routes(routed):
    """(ids int16, weights fp32 or None) from one vLLM capture."""
    routed = _host_tensor(routed)
    if _PACKED_TOP_K and routed.dim() >= 1 and routed.shape[-1] == 3 * _PACKED_TOP_K:
        ids, weights = _unpack_routed_weights(routed, _PACKED_TOP_K)
        return _narrow_ids(ids), weights
    return _narrow_ids(routed), None


def _clean_weights(rows, weights):
    # Usable top-k weights are finite and non-negative; an all zero row is an ids-only capture. Their scale is
    # the router's (DeepSeek-V3 multiplies by routed_scaling_factor, so rows may sum past 1): whether a row
    # matches this router's normalisation and values is checked per router where it is used
    # (_apply_rollout_weights).
    w = weights.float()
    ok = torch.isfinite(w).all(-1) & (w >= 0).all(-1)
    ok &= (w > 0).any(-1) & ~(rows < 0).any(-1)
    return torch.where(ok.unsqueeze(-1), w, torch.full_like(w, float("nan")))


def record_routed_experts(request_outputs, pad_token_id = None, prompt_starts = None):
    """Store vLLM's per-token expert ids (and routing weights, when the engine returns them) per
    finished completion. prompt_starts: per-request `SamplingParams.routed_experts_prompt_start`
    (prompt position of the first returned row)."""
    if pad_token_id is None:
        pad_token_id = _STATE.pad_token_id
    store = _Store()
    unpadded = {}
    for index, request_output in enumerate(request_outputs):
        prompt_ids = list(getattr(request_output, "prompt_token_ids", None) or [])
        start = int(prompt_starts[index] or 0) if prompt_starts is not None else 0
        # vLLM 0.21 returns prompt routes on the request, generated-token routes on the completion.
        split = hasattr(request_output, "prompt_routed_experts")
        prompt_routed = getattr(request_output, "prompt_routed_experts", None)
        prompt_weights = None
        if prompt_routed is not None:
            prompt_routed, prompt_weights = _as_routes(prompt_routed)
        for completion in getattr(request_output, "outputs", None) or []:
            routed = getattr(completion, "routed_experts", None)
            weights = None
            if routed is None and split and prompt_routed is not None:
                # vLLM 0.21 returns None for an empty generation part; the prompt part stays on the request.
                routed = prompt_routed[:0]
                weights = None if prompt_weights is None else prompt_weights[:0]
            elif routed is not None:
                routed, weights = _as_routes(routed)
            if routed is None:
                key = tuple(prompt_ids + list(completion.token_ids or ()))
                store.missing.add(key)
                if pad_token_id is not None:
                    unpadded.setdefault(_make_key(key, pad_token_id), key)
                _STATE.stats["missing_captures"] = _STATE.stats.get("missing_captures", 0) + 1
                continue
            full = prompt_ids + list(completion.token_ids)
            # vLLM never forwards the last sampled token, so it has no routing.
            rows = torch.full((len(full),) + tuple(routed.shape[1:]), -1, dtype = torch.int16, device = "cpu")
            wrows = None
            if weights is not None or prompt_weights is not None:
                wrows = torch.full(rows.shape, float("nan"), dtype = torch.float32, device = "cpu")
            if split:
                parts = [(len(prompt_ids), routed, weights)]
                if prompt_routed is not None and prompt_routed.shape[1:] == routed.shape[1:]:
                    parts.append((0, prompt_routed[: len(prompt_ids)], prompt_weights))
            else:
                parts = [(start, routed, weights)]
            for offset, part, part_weights in parts:
                n = max(0, min(len(full) - offset, part.shape[0]))
                rows[offset : offset + n] = part[:n]
                if wrows is not None and part_weights is not None and part_weights.shape[1:] == wrows.shape[1:]:
                    wrows[offset : offset + n] = part_weights[:n]
            if start > 0 and not split:
                _fill_prefix(rows, full, start, store, wrows)
            wrows = _keep_earlier_turns(rows, wrows, prompt_ids)
            if rows.shape[-1] > 1:
                # A real top-k picks distinct experts; repeats (an all-zero capture) are not routing.
                ordered = rows.sort(dim = -1).values
                bad = (ordered[..., 1:] == ordered[..., :-1]).any(dim = -1) & (ordered[..., :1] >= 0).squeeze(-1)
                if bool(bad.any()):
                    rows[bad] = -1
                    _STATE.stats["invalid_rows"] = _STATE.stats.get("invalid_rows", 0) + int(bad.sum())
                    if not _STATE.warned_invalid:
                        _STATE.warned_invalid = True
                        warnings.warn(
                            "Unsloth: vLLM returned routed experts with repeated ids; those tokens keep "
                            "the trainer's own routing."
                        )
            if wrows is not None:
                wrows = _clean_weights(rows, wrows)
            # Keyed by every token: a pad id inside the sequence (pad == eos) can be real.
            key = tuple(full)
            if key in store:
                _count_conflicts(store[key], rows)
                rows = _agreed(store[key], rows)
                # _agreed keeps the earlier capture's expert order: only its weights stay aligned.
                wrows = store.weights.get(key, None)
            store[key] = rows
            if wrows is not None:
                store.weights[key] = wrows
                _STATE.stats["recorded_weights"] = _STATE.stats.get("recorded_weights", 0) + 1
            if pad_token_id is not None:
                unpadded[_make_key(full, pad_token_id)] = key
            _STATE.stats["recorded"] += 1
    if store or store.missing:
        # A training forward closes the rollout; generate calls before the next one join it.
        if _STATE.forwarded_since_record or not _STATE.generations:
            _STATE.generation_id += 1
            _STATE.generations[_STATE.generation_id] = []
            _STATE.forwarded_since_record = False
        calls = next(reversed(_STATE.generations.values()))
        for key, rows in store.items():
            earlier = None
            for previous, _, _ in calls:
                if key in previous:
                    earlier = previous[key] if earlier is None else _agreed(earlier, previous[key])
            if earlier is not None:
                _count_conflicts(earlier, rows)
        calls.append((store, unpadded, pad_token_id))
        # generate without training forwards in between (evaluation) would otherwise grow forever.
        del calls[:-_MAX_CALLS_PER_ROLLOUT]
        while len(_STATE.generations) > _MAX_ROLLOUTS:
            _STATE.generations.popitem(last = False)
    return len(store)


def _lookup(key, exact = False):
    """Rows for `key`: all attended tokens when `exact`, else the tokens with pad ids dropped."""
    return _lookup_routes(key, exact)[0]


def _interior_pad(full, pad):
    """True when a pad id sits between real tokens of `full` (pad == eos: an attended separator)."""
    real = [i for i, t in enumerate(full) if t != pad]
    return bool(real) and any(t == pad for t in full[real[0] : real[-1] + 1])


def _pad_before_last_real(full, pad):
    """A pad id before the last real token: captures hold no padding, so it was an attended eos."""
    real = [i for i, t in enumerate(full) if t != pad]
    return bool(real) and any(t == pad for t in full[: real[-1]])


def _lookup_routes(key, exact = False, edge_pads_only = False):
    """(expert id rows, fp32 weight rows or None) for `key`; (None, None) when unrecorded.
    edge_pads_only: the pad-stripped match may only have dropped trailing pad ids of the capture."""
    for rollout in reversed(_STATE.generations.values()):
        found = found_weights = None
        missing = False
        for store, unpadded, pad in reversed(rollout):
            weights = None
            if exact or pad is None:
                missing |= key in getattr(store, "missing", ())
                rows = store.get(key, None)
                if rows is not None:
                    weights = getattr(store, "weights", {}).get(key, None)
            else:
                full = unpadded.get(key, None)
                rows = None
                if full is not None and edge_pads_only and _pad_before_last_real(full, pad):
                    # The capture attended a leading or interior eos this row lacks: another causal prefix.
                    full = None
                if full is not None and full not in store:
                    missing |= full in getattr(store, "missing", ())
                    full = None
                if full is not None:
                    keep = torch.tensor([t != pad for t in full], dtype = torch.bool, device = "cpu")
                    rows = store[full][keep]
                    weights = getattr(store, "weights", {}).get(full, None)
                    weights = None if weights is None else weights[keep]
            if rows is not None:
                if found is None:
                    found, found_weights = rows, weights
                else:
                    # The first (latest) capture's expert order is kept: only its weights stay aligned.
                    found = _agreed(found, rows)
        if found is not None:
            return found.clamp_min(-1), found_weights
        if missing:
            # Older captures of these tokens came from another policy.
            return None, None
    return None, None


def _core_index(store, pad):
    """Captures (recorded or missing) of `store` by their key without edge pad ids, built once per store."""
    missing = getattr(store, "missing", ())
    stamp = (len(store), len(missing), pad)
    cached = getattr(store, "core_index", None)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    index = {}
    for full in (*store.keys(), *missing):
        real = [i for i, t in enumerate(full) if t != pad]
        if real:
            index.setdefault(full[real[0] : real[-1] + 1], []).append((full, real[0], real[-1] + 1))
    if isinstance(store, _Store):
        store.core_index = (stamp, index)
    return index


def _lookup_core_routes(core, pad):
    """Newest rollout first: a capture of `core` with or without trailing pad ids; interior pad ids (eos) must match.
    A capture's leading pad id is an attended eos (another causal prefix), so it only blocks like a missing one.
    Returns (rows, weights, blocked): blocked when the newest such capture is unusable (no fallback may replace it)."""
    for rollout in reversed(_STATE.generations.values()):
        found = found_weights = None
        missing = False
        for store, _, _ in reversed(rollout):
            for full, lo, hi in _core_index(store, pad).get(core, ()):
                if lo or full not in store:
                    missing = True
                    continue
                rows = store[full][lo:hi]
                weights = getattr(store, "weights", {}).get(full, None)
                weights = None if weights is None else weights[lo:hi]
                if found is None:
                    found, found_weights = rows, weights
                else:
                    found = _agreed(found, rows)
        if found is not None:
            return found.clamp_min(-1), found_weights, False
        if missing:
            return None, None, True
    return None, None, False


def _prefix_routes(key, exact, edge_pads_only):
    """Routes for a row vLLM generated only part of (TRL trimmed it) or more than (it ends on an unforwarded tool
    observation). Routes are causal, so the longest captures sharing the row's start replay the shared rows and
    the rest stay natural (-1). UNSLOTH_GRPO_ROUTING_REPLAY_PREFIX=0 turns it off."""
    if not key or os.environ.get("UNSLOTH_GRPO_ROUTING_REPLAY_PREFIX", "1") == "0":
        return None, None
    n = len(key)
    for rollout in reversed(_STATE.generations.values()):
        best, best_len = {}, 0
        for store, unpadded, pad in reversed(rollout):
            # Missing captures count: an unavailable current-policy capture must not fall through to older rollouts.
            keys = (*store.keys(), *getattr(store, "missing", ())) if (exact or pad is None) else unpadded.keys()
            for candidate in keys:
                if candidate == key:
                    # The exact lookup saw this key and kept it natural (missing or another causal prefix).
                    return None, None
                shared = min(len(candidate), n)
                if shared == 0 or shared < best_len or candidate[:shared] != key[:shared]:
                    continue
                if shared > best_len:
                    best, best_len = {}, shared
                best[candidate] = None
        if not best:
            continue
        # Siblings sharing the whole row are reconciled like duplicate captures: disagreeing rows stay natural.
        found = found_weights = None
        for candidate in best:
            rows, weights = _lookup_routes(candidate, exact, edge_pads_only)
            if rows is None or rows.shape[0] != len(candidate):
                continue
            rows = rows[:best_len]
            if found is None:
                found, found_weights = rows, None if weights is None else weights[:best_len]
            else:
                found = _agreed(found, rows)
        if found is None:
            return None, None
        found = found.clamp_min(-1)
        if best_len < n:
            tail = (n - best_len,) + tuple(found.shape[1:])
            found = torch.cat([found, found.new_full(tail, -1)])
            if found_weights is not None:
                tail = (n - best_len,) + tuple(found_weights.shape[1:])
                found_weights = torch.cat([found_weights, found_weights.new_full(tail, float("nan"))])
        if not torch.compiler.is_compiling():
            _STATE.stats["prefix_rows"] = _STATE.stats.get("prefix_rows", 0) + best_len
        return found, found_weights
    return None, None


def _prompt_starts(args, kwargs, count):
    params = kwargs.get("sampling_params", args[1] if len(args) > 1 else None)
    # Same per-prompt test as vLLM's offline _params_to_seq; a SamplingParams is no Sequence.
    if isinstance(params, Sequence):
        starts = [getattr(p, "routed_experts_prompt_start", 0) or 0 for p in params]
        if len(starts) != count:
            if any(starts):
                raise ValueError("cannot align routed_experts_prompt_start with the outputs")
            return None
        return starts if any(starts) else None
    start = getattr(params, "routed_experts_prompt_start", 0) or 0
    return [start] * count if start else None


def _known_prefix(prompt_ids):
    """Leading prompt rows an earlier turn of this rollout already holds: the rows _keep_earlier_turns would put over
    this call's capture, so vLLM need not return them. 0 when there is no earlier turn or its first row is unknown."""
    if len(prompt_ids) < 2 or not _STATE.generations or _STATE.forwarded_since_record:
        return 0
    calls = next(reversed(_STATE.generations.values()))
    if not calls:
        return 0
    width = None
    for store, _, _ in calls:
        for rows in store.values():
            width = tuple(rows.shape[1:])
            break
        if width is not None:
            break
    if width is None:
        return 0
    earlier, _ = _earlier_turns(prompt_ids, width)
    if earlier is None:
        return 0
    known = ~(earlier < 0).all(dim = -1) | (earlier == _DISPUTED).all(dim = -1)
    known = known.reshape(known.shape[0], -1)
    # A layer no earlier row routed is dense (vLLM leaves its column zero): it does not stop the prefix.
    known = (known | ~known.any(0, keepdim = True)).all(-1) & known.any(-1)
    unknown = (~known).nonzero()
    n = int(unknown[0, 0]) if unknown.numel() else int(known.shape[0])
    # vLLM asserts the start lies inside the prompt.
    return min(n, len(prompt_ids) - 1)


def _with_prompt_starts(args, kwargs):
    """(args, kwargs, starts): per-prompt routed_experts_prompt_start for token-id prompts; starts None if unchanged."""
    if os.environ.get(ROUTING_REPLAY_PROMPT_START_ENV, "0") != "1" or not _STATE.generations:
        return args, kwargs, None
    prompts = kwargs.get("prompts", args[0] if args else None)
    in_kwargs = "sampling_params" in kwargs
    params = kwargs.get("sampling_params", args[1] if len(args) > 1 else None)
    if not isinstance(prompts, Sequence) or isinstance(prompts, (str, bytes)) or not prompts or params is None:
        return args, kwargs, None
    per_prompt = isinstance(params, Sequence)
    if per_prompt and (len(params) != len(prompts) or any(getattr(p, "routed_experts_prompt_start", 0) for p in params)):
        return args, kwargs, None
    sample = params[0] if per_prompt else params
    if not hasattr(sample, "routed_experts_prompt_start") or getattr(sample, "routed_experts_prompt_start", 0):
        return args, kwargs, None
    # Truncation / padding move the prompt vLLM runs away from the given ids.
    if kwargs.get("tokenization_kwargs") or any(
        getattr(p, "truncate_prompt_tokens", None) is not None for p in (params if per_prompt else [params])
    ):
        return args, kwargs, None
    starts = []
    for prompt in prompts:
        ids = prompt.get("prompt_token_ids", None) if isinstance(prompt, dict) else None
        # Multimodal prompts are expanded by vLLM: their returned positions are not the given ids'.
        if ids is None or prompt.get("multi_modal_data", None) or prompt.get("prompt_embeds", None) is not None:
            starts.append(0)
            continue
        starts.append(_known_prefix(list(ids)))
    if not any(starts):
        return args, kwargs, None
    new_params = []
    for i, start in enumerate(starts):
        p = params[i] if per_prompt else params
        if start:
            p = p.clone()
            p.routed_experts_prompt_start = start
        new_params.append(p)
    if in_kwargs or len(args) < 2:
        kwargs = dict(kwargs, sampling_params = new_params)
    else:
        args = (args[0], new_params) + tuple(args[2:])
    _STATE.stats["prompt_start_rows"] = _STATE.stats.get("prompt_start_rows", 0) + sum(starts)
    return args, kwargs, starts


def wrap_vllm_generate(llm):
    """Record routed experts from every `llm.generate` call. Idempotent."""
    generate = getattr(llm, "generate", None)
    if generate is None or getattr(generate, "_unsloth_routing_replay", False):
        return llm

    @functools.wraps(generate)
    def generate_with_routing_record(*args, **kwargs):
        _r2_new_rollout()
        try:
            args, kwargs, _ = _with_prompt_starts(args, kwargs)
        except Exception as error:
            warnings.warn(f"Unsloth: routing replay could not set routed_experts_prompt_start: {error}")
        outputs = generate(*args, **kwargs)
        if _STATE.r3_off:
            return outputs
        try:
            outputs_list = outputs if isinstance(outputs, (list, tuple)) else [outputs]
            record_routed_experts(outputs_list, prompt_starts = _prompt_starts(args, kwargs, len(outputs_list)))
        except Exception as error:
            warnings.warn(f"Unsloth: routing replay could not record routed experts: {error}")
        return outputs

    generate_with_routing_record._unsloth_routing_replay = True
    llm.generate = generate_with_routing_record
    return llm


def _segments(input_ids, position_ids):
    """(row, start, end) spans: rows, or position_ids resets inside a packed [1, T] row."""
    rows, T = input_ids.shape
    if rows == 1 and position_ids is not None and position_ids.dim() >= 2 and position_ids.shape[-1] == T:
        pos = position_ids.reshape(-1, T)[0].tolist()
        starts = [i for i, p in enumerate(pos) if p == 0] or [0]
        if starts[0] != 0:
            starts = [0] + starts
        return [(0, s, e) for s, e in zip(starts, starts[1:] + [T])]
    return [(r, 0, T) for r in range(rows)]


def _fit_layers(rows, width, fill):
    """Rows in another layer numbering: vLLM 0.21+ numbers MoE layers only, R2 every decoder layer."""
    if rows.shape[1] == width:
        return rows
    moe = list(_STATE.moe_layers)
    if not moe or _STATE.num_layers is None:
        return None
    if rows.shape[1] == len(moe) and width == _STATE.num_layers:
        out = torch.full((rows.shape[0], width) + tuple(rows.shape[2:]), fill, dtype = rows.dtype, device = rows.device)
        out[:, moe] = rows
        return out
    if rows.shape[1] == _STATE.num_layers and width == len(moe):
        return rows[:, moe]
    return None


def _fit_visits(rows, fill):
    """vLLM per-visit rows -> visit-major trainer rows; None for another visit count."""
    if _STATE.visit_map is None or rows.dim() != 3:
        return rows
    keys, vllm_rows, width = _STATE.visit_map
    if rows.shape[1] != width:
        if not _STATE.warned_visits:
            _STATE.warned_visits = True
            warnings.warn(
                f"Unsloth: routing replay got rollout routes with {rows.shape[1]} layer rows, but this looped model "
                f"has {width} layer visits; those rows keep the trainer's own routing."
            )
        return None
    out = torch.full(
        (rows.shape[0], _STATE.num_layers * _STATE.passes) + tuple(rows.shape[2:]), fill,
        dtype = rows.dtype, device = rows.device,
    )
    out[:, keys.to(rows.device)] = rows[:, vllm_rows.to(rows.device)]
    return out


def _r2_new_rollout():
    if _STATE.r2_on:
        _STATE.r2_exact.clear()
        _STATE.r2_unpadded.clear()
        _STATE.r2_rollout += 1


def _r2_lookup(key, exact):
    if not _STATE.r2_on:
        return None
    rows = (_STATE.r2_exact if exact else _STATE.r2_unpadded).get(key, None)
    return None if rows is None else torch.from_numpy(rows)


def _r3_routes(found):
    routed, weights = found
    routed = None if routed is None else _fit_visits(routed, -1)
    if routed is None:
        return None, None
    return routed, None if weights is None else _fit_visits(weights, float("nan"))


def _build_replay(input_ids, position_ids, attention_mask = None, use_r2 = False, r2_new = None):
    """Replay rows for this forward. r2_new: a list that receives the (row, start, end) segments
    neither R3 nor R2 has routes for, for R2 to record."""
    _STATE.current_weights = None
    if not _STATE.generations and not use_r2:
        return None
    pad = _STATE.pad_token_id
    ids = input_ids.detach().to("cpu")
    rows, T = ids.shape
    out = out_weights = None
    replayed = unmatched = r2_replayed = 0
    ids_list = ids.tolist()
    mask_list = None
    if torch.is_tensor(attention_mask) and tuple(attention_mask.shape) == (rows, T):
        mask_list = attention_mask.detach().to("cpu").bool().tolist()
    for row, start, end in _segments(ids, position_ids):
        tokens = ids_list[row][start:end]
        routed = weights = None
        from_r2 = skip_stripped = False
        # (key, exact, edge_pads_only, cols) of each R3 miss, for the prefix fallback.
        tried = []
        # A trustworthy mask names every attended token, so the pad-stripped key may only drop edge pads.
        edge_pads_only = False
        if mask_list is not None:
            # Padding is what the mask leaves out, so real pad id tokens keep their routing.
            cols = [start + i for i in range(end - start) if mask_list[row][start + i]]
            if cols:
                attended = tuple(ids_list[row][c] for c in cols)
                routed, weights = _r3_routes(_lookup_routes(attended, exact = True))
                if routed is None:
                    tried.append((attended, True, False, cols))
                if routed is None and use_r2:
                    routed = _r2_lookup(attended, exact = True)
                    from_r2 = routed is not None
                edge_pads_only = True
                # An attended pad id is a real token (pad == eos): dropping it would match another history.
                skip_stripped = routed is None and pad is not None and pad in attended
        elif pad is not None and pad in tokens:
            # Packed segments hold only attended tokens: try the whole history first.
            cols = list(range(start, end))
            routed, weights = _r3_routes(_lookup_routes(tuple(tokens), exact = True))
            if routed is None:
                tried.append((tuple(tokens), True, False, cols))
            if routed is None and use_r2:
                routed = _r2_lookup(tuple(tokens), exact = True)
                from_r2 = routed is not None
            # An interior pad id is an attended eos: only edge pads (unmasked padding) may be dropped.
            skip_stripped = routed is None and _interior_pad(tokens, pad)
            real = [i for i, t in enumerate(tokens) if t != pad] if skip_stripped else ()
            if real and (real[0], real[-1] + 1) != (0, len(tokens)):
                trimmed = tuple(tokens[real[0] : real[-1] + 1])
                trimmed_cols = cols[real[0] : real[-1] + 1]
                routed, weights, blocked = _lookup_core_routes(trimmed, pad)
                routed, weights = _r3_routes((routed, weights))
                if routed is None and not blocked:
                    tried.append((trimmed, True, False, trimmed_cols))
                if routed is None and use_r2:
                    routed = _r2_lookup(trimmed, exact = True)
                    from_r2 = routed is not None
                if routed is not None:
                    cols = trimmed_cols
        if routed is None and not skip_stripped:
            cols = [start + i for i, t in enumerate(tokens) if pad is None or t != pad]
            if not cols:
                continue
            routed, weights = _r3_routes(_lookup_routes(_make_key(tokens, pad), edge_pads_only = edge_pads_only))
            if routed is None:
                tried.append((_make_key(tokens, pad), False, edge_pads_only, cols))
            if routed is None and use_r2:
                routed = _r2_lookup(_make_key(tokens, pad), exact = False)
                from_r2 = routed is not None
        if routed is None:
            # R2 records this row even on a prefix match: its tail rows are this forward's own routing.
            if r2_new is not None:
                r2_new.append((row, start, end))
            for key, exact, edge, key_cols in tried:
                routed, weights = _r3_routes(_prefix_routes(key, exact, edge))
                if routed is not None:
                    cols = key_cols
                    break
        if routed is None or routed.shape[0] != len(cols):
            unmatched += len(cols)
            continue
        if out is None:
            out = torch.full((rows * T,) + tuple(routed.shape[1:]), -1, dtype = torch.int16, device = "cpu")
            if _VLLM_WEIGHTS_PACKED:
                out_weights = torch.full(out.shape, float("nan"), dtype = torch.float32, device = "cpu")
        routed = _fit_layers(routed, out.shape[1], -1) if routed.dim() == 3 and out.dim() == 3 else routed
        if routed is None or routed.shape[1:] != out.shape[1:]:
            unmatched += len(cols)
            continue
        index = torch.tensor(cols, device = "cpu") + row * T
        out[index] = routed.to(torch.int16)
        if out_weights is not None and weights is not None:
            weights = _fit_layers(weights, out.shape[1], float("nan")) if weights.dim() == 3 else None
            if weights is not None and weights.shape[1:] == out_weights.shape[1:]:
                out_weights[index] = weights
        replayed += len(cols)
        r2_replayed += len(cols) if from_r2 else 0
    _count("replayed_tokens", replayed)
    _count("unmatched_tokens", unmatched)
    if r2_replayed:
        _count("r2_replayed_tokens", r2_replayed)
    if out is None:
        return None
    if out_weights is not None:
        _STATE.current_weights = out_weights.to(input_ids.device, non_blocking = True)
    # Kept int16: each router widens only its own layer (_router_hook).
    return out.to(input_ids.device, non_blocking = True)


def _r2_store_forward():
    """Store the routes a forward without grad used, per row, as the old policy's (R2)."""
    capture, meta = _STATE.r2_capture, _STATE.r2_meta
    _STATE.r2_capture = _STATE.r2_meta = None
    if not capture or meta is None or _STATE.num_layers is None:
        return
    ids, position_ids, attention_mask, segments = meta
    rows, T = ids.shape
    k = next(iter(capture.values())).shape[-1]
    width = _STATE.num_layers * _STATE.passes
    full = torch.full((rows * T, width, k), -1, dtype = torch.int16, device = "cpu")
    for layer_index, routed in capture.items():
        if layer_index < width and routed.shape == (rows * T, k):
            full[:, layer_index] = routed.to("cpu", torch.int16)
    # numpy: inference_mode makes inference tensors. No copy needed: fancy indexing below copies per row.
    full = full.numpy()
    pad = _STATE.pad_token_id
    ids_list = ids.tolist()
    mask_list = None
    if torch.is_tensor(attention_mask) and tuple(attention_mask.shape) == (rows, T):
        mask_list = attention_mask.detach().to("cpu").bool().tolist()
    stored = 0
    for row, start, end in segments:
        if mask_list is not None:
            cols = [start + i for i in range(end - start) if mask_list[row][start + i]]
        else:
            cols = list(range(start, end))
        if not cols:
            continue
        tokens = [ids_list[row][c] for c in cols]
        exact = tuple(tokens)
        # The first forward of a row after the rollout is pi_old's: later ones never overwrite it.
        exact_rows = _STATE.r2_exact.get(exact, None)
        new_exact = exact_rows is None
        if new_exact:
            exact_rows = _STATE.r2_exact[exact] = full[[c + row * T for c in cols]]
        # An interior pad id is an attended eos: its stripped key ([7, eos, 9] -> [7, 9]) names another sequence.
        if pad is None or not _interior_pad(tokens, pad):
            key = _make_key(tokens, pad)
            if key not in _STATE.r2_unpadded:
                if new_exact:
                    # Only edge pads remain here: share a slice of the exact rows (lookups only read).
                    real = [i for i, t in enumerate(tokens) if pad is None or t != pad]
                    rows_kept = exact_rows[real[0] : real[-1] + 1] if real else exact_rows[:0]
                else:
                    kept = [c for c, t in zip(cols, tokens) if pad is None or t != pad]
                    rows_kept = full[[c + row * T for c in kept]]
                _STATE.r2_unpadded[key] = rows_kept
        stored += 1
    for table in (_STATE.r2_exact, _STATE.r2_unpadded):
        while len(table) > _MAX_R2_ROWS:
            table.popitem(last = False)
    _count("r2_recorded", stored)


_MEDIA_KWARGS = ("pixel_values", "pixel_values_videos", "input_features")


def _input_ids(args, kwargs):
    input_ids = kwargs.get("input_ids", None)
    if input_ids is None and len(args) > 0 and torch.is_tensor(args[0]) and not args[0].is_floating_point():
        input_ids = args[0]
    return input_ids


def _decoder_pre_hook(module, args, kwargs, parent_input_ids = (), moe_layers = ()):
    if moe_layers and not torch.compiler.is_compiling():
        _wrap_checkpoint_funcs(moe_layers)
    input_ids = _input_ids(args, kwargs)
    if input_ids is None and parent_input_ids:
        parent_ids, embeds = parent_input_ids[-1], kwargs.get("inputs_embeds")
        if torch.is_tensor(parent_ids) and torch.is_tensor(embeds) and embeds.shape[:2] == parent_ids.shape:
            input_ids = parent_ids
    _count("forwards")
    _STATE.forwarded_since_record = True
    _STATE.in_forward = True
    if _STATE.passes > 1:
        _STATE.visits = {}
    _STATE.record = None
    if torch.is_grad_enabled() and _uses_checkpointing(module):
        _open_record()
    _STATE.r2_capture = _STATE.r2_meta = None
    use_r2 = False
    if _STATE.r2_on:
        # Generation hands the decoder a KV cache; scoring forwards build none before the call.
        # transformers 5.24 renamed past_key_values to cache.
        generating = any(kwargs.get(name, None) is not None for name in _CACHE_KWARGS)
        if generating and not _STATE.r2_generating:
            _r2_new_rollout()
        _STATE.r2_generating = generating
        use_r2 = not generating and _STATE.r2_rollout > 0
    if input_ids is None or input_ids.dim() != 2:
        _STATE.current = None
        _STATE.current_weights = None
        return None
    r2_new = [] if use_r2 else None
    position_ids, attention_mask = kwargs.get("position_ids", None), kwargs.get("attention_mask", None)
    # Left set after the forward on purpose: the gradient checkpointing recompute in
    # backward must see the same routing as the forward it replays.
    _STATE.current = _build_replay(input_ids, position_ids, attention_mask, use_r2 = use_r2, r2_new = r2_new)
    if r2_new:
        # R2: rows seen for the first time since the rollout record the routes this forward uses.
        _STATE.r2_capture = {}
        _STATE.r2_meta = (input_ids.detach().to("cpu"), position_ids, attention_mask, r2_new)
    return None


def _open_record():
    if _STATE.recomputed:
        _STATE.pending.clear()
        _STATE.recomputed = False
    _STATE.record = {}
    _STATE.pending.append(_STATE.record)
    _STATE.has_pending = True
    if len(_STATE.pending) > _MAX_PENDING:
        del _STATE.pending[:-_MAX_PENDING]
        if not _STATE.warned_evicted:
            _STATE.warned_evicted = True
            warnings.warn(
                f"Unsloth: routing replay kept {_MAX_PENDING} checkpointed forwards without a backward; "
                "the oldest ones recompute with the trainer's own routing, so their gradients no longer "
                "match their forward. Run backward more often (fewer chunks per backward)."
            )


def _open_tile_record():
    # Tiles are checkpointed without decoder checkpointing too: their recompute needs this forward's routes.
    if _STATE.record is None and _STATE.in_forward and torch.is_grad_enabled() and _current_tile() is not None:
        _open_record()


def _decoder_post_hook(module, args, output):
    _STATE.in_forward = False
    _STATE.record = None
    if _STATE.r2_capture is not None:
        _r2_store_forward()
    return None


_CACHE_KWARGS = ("cache", "past_key_values", "past_key_value", "cache_params")


def _uses_checkpointing(decoder):
    if getattr(decoder, "gradient_checkpointing", False):
        return True
    return any(getattr(layer, "gradient_checkpointing", False) for layer in getattr(decoder, "layers", None) or ())


def _fingerprint(ids):
    # Sorted natural top-k ids, kept whole, not hashed: hash collisions would swap replays.
    return ids.sort(-1).values.to(torch.int16)


_NATURAL = object()


_SIGNATURE_PROJECTIONS = {}
_SIGNATURE_CHUNK = 4096


def _signature_projection(width, device):
    key = (width, str(device))
    projection = _SIGNATURE_PROJECTIONS.get(key)
    if projection is None:
        generator = torch.Generator().manual_seed(0x5EED)
        projection = torch.randn(width, 2, generator = generator, dtype = torch.float32, device = "cpu").to(device)
        _SIGNATURE_PROJECTIONS[key] = projection
    return projection


def _project(x):
    # Chunked to bound the fp32 upcast.
    projection = _signature_projection(x.shape[-1], x.device)
    return torch.cat([
        x[a : a + _SIGNATURE_CHUNK].float() @ projection
        for a in range(0, x.shape[0], _SIGNATURE_CHUNK)
    ])


def _signature_impl(x: torch.Tensor) -> torch.Tensor:
    # Opaque: the seeded Generator is untraceable and the chunk loop would specialise on token count.
    return _project(x)


def _signature_fake(x):
    return x.new_empty((x.shape[0], 2), dtype = torch.float32)


def _input_signature(args, tokens):
    # Per-token fp32 random projections, not a plain sum: LayerNorm inputs sum to ~0.
    x = args[0] if args and torch.is_tensor(args[0]) else None
    if x is None or not x.is_floating_point() or tokens == 0 or x.numel() % tokens != 0:
        return None
    # Autocast would run the projection in bf16 / fp16 and merge nearby inputs.
    with torch.no_grad(), torch.autocast(device_type = x.device.type, enabled = False):
        x = x.detach().reshape(tokens, -1)
        return _SIGNATURE_OP(x) if torch.compiler.is_compiling() else _project(x)


def _recomputed_routes(layer_index, ids2, signature = None, layer_input = None):
    # A router call outside a decoder forward is a checkpoint recompute: pick the recorded forward
    # whose natural routing it reproduces, without a host sync. None when no forward was recorded.
    # Compiled routers pick at run time, inside the opaque route op (_route_impl).
    if torch.compiler.is_compiling() or not _STATE.pending:
        return None
    _STATE.recomputed = True
    return _pick_recorded(layer_index, ids2, signature, layer_input)


def _no_weights(ids2):
    return torch.full(ids2.shape, float("nan"), dtype = torch.float32, device = ids2.device)


def _natural_impl(ids2: torch.Tensor) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    return ids2.long().clone(), torch.zeros(ids2.shape[0], 1, dtype = torch.bool, device = ids2.device)


def _natural_fake(ids2):
    return (
        ids2.new_empty(ids2.shape, dtype = torch.int64),
        ids2.new_empty((ids2.shape[0], 1), dtype = torch.bool),
    )


def _pick_recorded(layer_index, ids2, signature, layer_input):
    # A recompute does not know its loop visit: every visit is a candidate, matched like separate forwards.
    keys = tuple(_record_key(key) for key in _visit_keys(layer_index))
    candidates = [r[key] for r in _STATE.pending for key in keys if key in r and r[key][1].shape == ids2.shape]
    if not candidates:
        # No replay: recompute as it ran; non-reentrant checkpoint rejects extra saved tensors.
        return _NATURAL
    fp = _fingerprint(ids2)
    if len(candidates) == 1:
        return _pick_only(candidates[0], fp)
    match = (torch.stack([c[0] for c in candidates]) == fp).flatten(1).all(-1)
    if torch.is_tensor(layer_input):
        # Most-shared-address forward wins; mask, as compiled addresses are known at run time.
        recorded = [c[4] if len(c) > 4 and torch.is_tensor(c[4]) else layer_input[:0] for c in candidates]
        mask = _IDENTITY_MASK_OP(layer_input, recorded) if torch.compiler.is_compiling() \
            else _identity_mask(layer_input, recorded)
        match = match & mask.to(match.device, non_blocking = True)
    if signature is not None:
        # Narrow natural matches to same router input; if none match exactly, keep them all.
        has = [len(c) > 3 and c[3] is not None and c[3].shape == signature.shape for c in candidates]
        if all(has):
            same = (torch.stack([c[3] for c in candidates]) == signature).flatten(1).all(-1)
        else:
            same = torch.stack([
                (c[3] == signature).all() if h else torch.zeros((), dtype = torch.bool, device = match.device)
                for c, h in zip(candidates, has)
            ])
        exact = match & same.to(match.device)
        match = torch.where(exact.any(), exact, match)
    # index_select, not forced_all[pick]: a 0-dim CUDA index is read back to the host.
    pick = match.to(torch.int32).argmax().reshape(1)
    forced_all = torch.stack([c[1] for c in candidates])
    forced = forced_all.index_select(0, pick)[0]
    # Forwards with the same natural routing but different replays cannot be told apart, so keep the
    # natural routing; only the expert set counts, not its order.
    agree = ((forced_all.sort(-1).values == forced.sort(-1).values).flatten(1).all(-1) | ~match).all()
    valid = torch.stack([c[2] for c in candidates]).index_select(0, pick)[0] & match.any() & agree
    if not any(len(c) > 5 and c[5] is not None for c in candidates):
        return forced, valid
    # Rollout weights the picked forward replayed, so its recompute uses the same values.
    weights = torch.stack([
        c[5].to(forced.device, torch.float32) if len(c) > 5 and c[5] is not None and c[5].shape == forced.shape
        else torch.full(forced.shape, float("nan"), dtype = torch.float32, device = forced.device)
        for c in candidates
    ]).index_select(0, pick.to(forced.device))[0]
    return forced, valid, weights


def _pick_only(record, fp):
    # Sole candidate: address mask, signature tie-break and agreement are no-ops, so only its natural routing decides.
    match = (record[0] == fp).all()
    forced = record[1].clone()
    valid = record[2] & match
    if len(record) <= 5 or record[5] is None:
        return forced, valid
    weights = record[5]
    if weights.shape == forced.shape:
        weights = weights.to(forced.device, torch.float32, copy = True)
    else:
        weights = torch.full(forced.shape, float("nan"), dtype = torch.float32, device = forced.device)
    return forced, valid, weights


def _softmax_gather(logits, ids, renorm):
    if renorm:
        # Softmax over all experts, gathered then renormalised; avoids 0/0 NaN on underflow.
        return F.softmax(logits.float().gather(-1, ids), dim = -1)
    return F.softmax(logits.float(), dim = -1).gather(-1, ids)


# Below this the forced experts' mass is gone: 1 / total would reach 1e20 in backward.
_MIN_RENORM_TOTAL = 1e-20


def _probs_gather(probs, ids, renorm):
    w = probs.float().gather(-1, ids)
    if not renorm:
        return w
    # Forced experts (nearly) underflowed: 0/0 and subnormal totals overflow backward (~1/total), so
    # return zeros (natural routing kept); divide by 1 keeps masked branch's gradient finite.
    total = w.sum(dim = -1, keepdim = True)
    ok = total > _MIN_RENORM_TOTAL
    out = w / torch.where(ok, total, torch.ones_like(total))
    return torch.where(ok, out, torch.zeros_like(out))


_DEFAULT_RENORM_EPS = 1e-20
# The constant a sigmoid router adds to its top-k sum before dividing, by model family where it is not 1e-20
# (DeepSeek-V3, GLM-4 MoE, HY-V3, dots). Matched on the router's class (its module path or name), never on the text
# of its forward, which a compiled, wrapped or patched forward changes.
_RENORM_EPS_BY_FAMILY = {"lfm2_moe": 1e-6}


def _sigmoid_gather(logits, ids, renorm, eps = _DEFAULT_RENORM_EPS):
    # DeepSeek-V3 / GLM-4 MoE style: the score correction bias only picks the experts; the weights are the
    # unbiased sigmoid scores over the picked ones, renormalised with the router's own floor (1e-20 there).
    w = logits.float().sigmoid().gather(-1, ids)
    if not renorm:
        return w
    return w / (w.sum(dim = -1, keepdim = True) + eps)


def _sqrtsoftplus_gather(logits, ids, renorm, eps = _DEFAULT_RENORM_EPS):
    # Clamped as in Unsloth's DeepSeek-V4.1 router: softplus underflows to 0 far below zero, where sqrt's grad is inf.
    w = F.softplus(logits.float().gather(-1, ids)).clamp_min(torch.finfo(torch.float32).tiny).sqrt()
    if not renorm:
        return w
    return w / (w.sum(dim = -1, keepdim = True) + eps)


def _renorm_eps(module):
    """The constant the router adds to the top-k sum before dividing (LFM2-MoE: 1e-6, DeepSeek-V3 / HY-V3:
    1e-20), by the router's model family (_RENORM_EPS_BY_FAMILY); a router may also state it as
    `_unsloth_replay_eps`. On natural selections it is negligible, so detection cannot tell it apart; on forced
    low-score experts it decides the weights. 1e-20 for every other family."""
    eps = getattr(module, "_unsloth_replay_eps", None)
    if eps is not None:
        return eps
    eps = _DEFAULT_RENORM_EPS
    for cls in type(module).__mro__:
        path = str(getattr(cls, "__module__", "") or "").lower().split(".")
        name = str(getattr(cls, "__name__", "") or "").lower()
        hits = [f for f in _RENORM_EPS_BY_FAMILY if f in path or name.startswith(f.replace("_", ""))]
        if hits:
            eps = _RENORM_EPS_BY_FAMILY[hits[0]]
            break
    module._unsloth_replay_eps = eps
    return eps


def _reweight(formula, module, logits, ids):
    if formula == "sigmoid_renorm":
        return _sigmoid_gather(logits, ids, True, _renorm_eps(module))
    if formula == "sqrtsoftplus_renorm":
        return _sqrtsoftplus_gather(logits, ids, True, _renorm_eps(module))
    return _formulas()[formula](logits, ids)


def _expert_scale(module, num_experts):
    scale = getattr(module, "per_expert_scale", None)
    if torch.is_tensor(scale) and scale.dim() == 1 and scale.shape[0] == num_experts:
        return scale
    return None


def _replay_scale(module):
    """The factor the router multiplies its top-k weights by (routed_scaling_factor), 1.0 when it has none."""
    if torch.compiler.is_compiling():
        # From its text: a float attribute traced with dynamic shapes is a graph input, which a checkpointed
        # body (a tiled MoE block) cannot lift; a string is a guarded constant.
        text = getattr(module, "_unsloth_replay_scale_text", None)
        if text is not None:
            return float(text)
    return float(getattr(module, "_unsloth_replay_scale", 1.0))


def _scale_candidates(module):
    # The router may apply its scaling factor itself or leave it to its MoE block: try both.
    for name in ("routed_scaling_factor", "router_scaling_factor", "route_scale"):
        scale = getattr(module, name, None)
        try:
            scale = float(scale)
        except (TypeError, ValueError):
            continue
        if math.isfinite(scale) and scale > 0 and scale != 1.0:
            return (scale, 1.0)
    return (1.0,)


_BIAS_ARGS = ("e_score_correction_bias", "expert_bias")


def _bias_routed(module):
    """True for a router that picks experts by biased scores: it holds the bias, or its forward takes it."""
    if any(hasattr(module, name) for name in _BIAS_ARGS):
        return True
    try:
        params = inspect.signature(type(module).forward).parameters
    except (TypeError, ValueError):
        return False
    return any(name in params for name in _BIAS_ARGS)


def _apply_rollout_weights(weights, rollout, valid, renorm, total = 1.0, expert_factor = None):
    """Straight-through: the rollout's weight values, the gradient of the trainer's `weights`.
    Rows whose rollout weights are missing, not normalised like this router's (to `total`, its
    routed_scaling_factor, once `expert_factor` (Gemma 4's per_expert_scale[ids]) is divided out), or far from the
    trainer's keep the trainer's. The delta is built without grad, so autograd saves nothing new
    (a non-reentrant checkpoint compares what its recompute saves)."""
    with torch.no_grad():
        trainer = weights.detach().float()
        rollout = rollout.to(trainer.device, torch.float32)
        diff = rollout - trainer
        ok = valid & torch.isfinite(rollout).all(-1, keepdim = True)
        ok = ok & (diff.abs() <= _weight_tolerance()).all(-1, keepdim = True)
        if renorm:
            normed = rollout if expert_factor is None else rollout / expert_factor.detach().to(rollout)
            ok = ok & ((normed.sum(-1, keepdim = True) - total).abs() <= 1e-2 * max(1.0, total))
        delta = torch.where(ok, diff, torch.zeros_like(diff)).to(weights.dtype)
    return weights + delta, ok.sum()


def _formulas():
    # gpt-oss = softmax_renorm; transformers 5.2-5.7 Qwen MoE routers return probs as logits.
    return OrderedDict(
        softmax_renorm = lambda logits, ids: _softmax_gather(logits, ids, True),
        softmax = lambda logits, ids: _softmax_gather(logits, ids, False),
        probs_renorm = lambda probs, ids: _probs_gather(probs, ids, True),
        probs = lambda probs, ids: _probs_gather(probs, ids, False),
        sigmoid_renorm = lambda logits, ids: _sigmoid_gather(logits, ids, True),
        sigmoid = lambda logits, ids: _sigmoid_gather(logits, ids, False),
        sqrtsoftplus_renorm = lambda logits, ids: _sqrtsoftplus_gather(logits, ids, True),
        sqrtsoftplus = lambda logits, ids: _sqrtsoftplus_gather(logits, ids, False),
    )


def _declared_score_family(module):
    for value in (
        getattr(module, "score_func", None),
        getattr(module, "scoring_func", None),
        getattr(getattr(module, "config", None), "scoring_func", None),
        type(getattr(module, "score_fn", None)).__name__,
    ):
        value = str(value or "").lower().replace("_", "")
        for family in ("sqrtsoftplus", "sigmoid", "softmax"):
            if value.startswith(family):
                return family
    return None


def _formula_order(module):
    names = list(_formulas())
    family = _declared_score_family(module)
    if family is None and _bias_routed(module):
        family = "sigmoid"
    if family is not None:
        names = [n for n in names if n.startswith(family)] + [n for n in names if not n.startswith(family)]
    return names


def _looks_like_probs(logits2):
    with torch.no_grad():
        return bool(((logits2 >= 0).all() & ((logits2.float().sum(-1) - 1).abs() < 1e-3).all()).item())


def _split_router_output(output):
    """Positions of (logits, weights, ids); dense: weights [tokens, experts], zero off top-k."""
    if not isinstance(output, tuple) or len(output) != 3:
        return None
    ids_pos = [i for i, x in enumerate(output) if torch.is_tensor(x) and not x.is_floating_point()]
    float_pos = [i for i, x in enumerate(output) if torch.is_tensor(x) and x.is_floating_point()]
    if len(ids_pos) != 1 or len(float_pos) != 2:
        return None
    ids = output[ids_pos[0]]
    k = ids.shape[-1]
    weights_pos = [i for i in float_pos if output[i].shape[-1] == k and output[i].shape[:-1] == ids.shape[:-1]]
    logits_pos = [i for i in float_pos if output[i].shape[-1] > k]
    if len(weights_pos) == 1 and len(logits_pos) == 1:
        return logits_pos[0], weights_pos[0], ids_pos[0], False
    a, b = (output[i] for i in float_pos)
    if not weights_pos and a.shape == b.shape and a.shape[:-1] == ids.shape[:-1]:
        # (router_logits, router_scores, router_indices), both [tokens, experts].
        return float_pos[0], float_pos[1], ids_pos[0], True
    return None


def _count(name, amount = 1):
    # Python counters read in compiled code become Dynamo guards that recompile each step;
    # diagnostics only, so skip.
    if not torch.compiler.is_compiling():
        _STATE.stats[name] += amount


# The tile span a routing op got as arguments (a traced tile sets no Python global at run time).
_OP_TILE = [None]
# Set once a model has replay hooks: only then do unrolled tiles publish their traced span.
_READS_TRACED_TILE = False


def _current_tile():
    # Looked up, never imported: routing replay must not pull in the tiling engine.
    if torch.compiler.is_compiling():
        return None
    if _OP_TILE[0] is not None:
        return _OP_TILE[0]
    tiling = sys.modules.get("unsloth_zoo.sequence_tiling")
    return None if tiling is None else tiling.current_tile()


def _traced_tile_args():
    """(start, rows) of the tile being traced, as graph values for the routing ops; (-1, -1) outside one."""
    tiling = sys.modules.get("unsloth_zoo.sequence_tiling")
    span = None if tiling is None else getattr(tiling, "traced_tile", lambda: None)()
    return (-1, -1) if span is None else span


class _op_tile:
    __slots__ = ("span", "previous")

    def __init__(self, start, rows):
        self.span = (int(start), int(rows)) if start >= 0 else None

    def __enter__(self):
        self.previous = _OP_TILE[0]
        if self.span is not None:
            _OP_TILE[0] = self.span
        return self

    def __exit__(self, *exc):
        _OP_TILE[0] = self.previous
        return False


def _tile_rows(replay, weights, n):
    """The running tile's rows of the replay (a tiled MoE block calls its router once per tile)."""
    span = _current_tile()
    if replay is None or span is None or n == replay.shape[0] \
            or span[1] != replay.shape[0] or span[0] + n > replay.shape[0]:
        return replay, weights
    if weights is not None and weights.shape == replay.shape:
        weights = weights[span[0] : span[0] + n]
    return replay[span[0] : span[0] + n], weights


def _record_key(key):
    # One record per tile: a recompute runs inside the same tile, so it looks up the same key.
    span = _current_tile()
    return key if span is None else (key, span[0])


def _r2_put(key, routed):
    routed = routed.detach().reshape(-1, routed.shape[-1])
    span = _current_tile()
    meta = _STATE.r2_meta
    total = None if meta is None else meta[0].numel()
    if span is None or total is None or span[1] != total or routed.shape[0] == total \
            or span[0] + routed.shape[0] > total:
        _STATE.r2_capture[key] = routed.clone()
        return
    full = _STATE.r2_capture.get(key, None)
    if full is None or full.shape != (total, routed.shape[-1]):
        full = torch.full((total, routed.shape[-1]), -1, dtype = routed.dtype, device = routed.device)
        _STATE.r2_capture[key] = full
    full[span[0] : span[0] + routed.shape[0]] = routed


def _compact_ids(forced):
    # A fresh tensor, never a view of the router's output.
    return forced.to(torch.int16) if forced.dtype != torch.int16 else forced.clone()


def _router_hook(layer_index, compact = None):
    # compact: (MoE index, MoE layer count) for mixed dense/MoE; vLLM 0.21 skips dense layers.
    # Compiled, the layer is read from this graph input, never from the ints above. Pinned to the CPU: on meta
    # the fake op would run instead of the real one, on a GPU every router call syncs.
    where = torch.tensor(
        [layer_index, -1 if compact is None else compact[0], -1 if compact is None else compact[1]],
        dtype = torch.int64, device = "cpu",
    )
    # The compiled hook calls the routing ops: register them now, eagerly, for every caller of this factory.
    _layer_inputs_op()

    def hook(module, args, output, key = layer_index):
        replay = _STATE.current
        row = key
        if compact is not None and replay is not None and replay.dim() == 3 and replay.shape[1] == compact[1]:
            row = compact[0]
        positions = _split_router_output(output)
        if positions is None:
            if not getattr(module, "_unsloth_replay_warned", False):
                module._unsloth_replay_warned = True
                warnings.warn(
                    f"Unsloth: routing replay does not recognise the outputs of "
                    f"{type(module).__name__} (it routes inside the MoE block); this layer keeps "
                    f"its natural routing."
                )
            _count("router_calls_natural")
            return None
        li, wi, ii, dense = positions
        logits, weights, ids = output[li], output[wi], output[ii]
        num_experts = logits.shape[-1]
        logits2 = logits.reshape(-1, num_experts)
        ids2 = ids.reshape(-1, ids.shape[-1])
        if dense:
            scores2 = weights.reshape(logits2.shape)
            weights2 = scores2.gather(-1, ids2.long())
        else:
            weights2 = weights.reshape(ids2.shape)
        _open_tile_record()
        replay, current_weights = _tile_rows(replay, _STATE.current_weights, ids2.shape[0])
        record_key = _record_key(key)
        signature = None
        if torch.compiler.is_compiling():
            # The flag, not the list: its length would become a guard. An open record is pending.
            wants_signature = _STATE.record is not None or (not _STATE.in_forward and _STATE.has_pending)
        else:
            wants_signature = _STATE.pending and (_STATE.record is not None or not _STATE.in_forward)
        if wants_signature:
            signature = _input_signature(args, ids2.shape[0])
        # Read once and clear; traced with the pre hook, this is the op's runtime output.
        layer_input = _STATE.layer_input
        _STATE.layer_input = None
        if _STATE.in_forward:
            recomputed = None
        elif torch.compiler.is_compiling() and _STATE.has_pending \
                and getattr(module, "_unsloth_replay_formula", None) is None:
            # No forward replayed this layer: recompute as it ran, without tracing the formula probe.
            _STATE.recomputed = True
            recomputed = _NATURAL
        else:
            recomputed = _recomputed_routes(layer_index, ids2, signature, layer_input)
        if recomputed is not None:
            _count("router_calls_recomputed")
        if recomputed is _NATURAL:
            _count("router_calls_natural")
            return None
        natural = recomputed is None and (
            replay is None
            or replay.shape[0] != ids2.shape[0]
            or row >= replay.shape[1]
            or replay.shape[2] != ids2.shape[-1]
        )
        # The recompute reweights whenever another pending forward replayed this layer (compiled:
        # always, via the opaque pick); reweight here too (all rows invalid) so the non-reentrant
        # checkpoint sees identical saved tensors. Eager too: a replayed and a natural forward of the
        # same length before one backward (rows without rollout routes) hit it there as well.
        # Eager, a router without a formula yet picks it here (below), so the first checkpointed forward
        # mirrors too: with R2 that forward is natural and the later ones of the same rows are replayed.
        known = getattr(module, "_unsloth_replay_formula", None)
        mirror = natural and _STATE.record is not None and (
            isinstance(known, str) or (known is None and not torch.compiler.is_compiling())
        )
        if natural and not mirror:
            _count("router_calls_natural")
            return None

        formula = getattr(module, "_unsloth_replay_formula", None)
        expert_scale = _expert_scale(module, num_experts)
        if formula is None:
            # Formula reproduces natural weights; never softmax probs (near ties would pass).
            probs = _looks_like_probs(logits2)
            # norm_topk_prob decides renormalising; top-k mass near one would fool the check.
            renorm = getattr(module, "norm_topk_prob", None)
            for name in _formula_order(module):
                if name.startswith("probs") != probs:
                    continue
                if isinstance(renorm, bool) and name.endswith("_renorm") != renorm:
                    continue
                with torch.no_grad():
                    candidate = _reweight(name, module, logits2, ids2).float()
                    if expert_scale is not None:
                        candidate = candidate * expert_scale.float()[ids2.long()]
                for scale in _scale_candidates(module):
                    scaled = (candidate * scale).to(weights2.dtype).float()
                    if torch.allclose(scaled, weights2.float(), rtol = 2e-2, atol = 2e-3):
                        formula = name
                        module._unsloth_replay_scale = scale
                        module._unsloth_replay_scale_text = repr(float(scale))
                        break
                if formula is not None:
                    break
            else:
                formula = False
                warnings.warn(
                    f"Unsloth: routing replay does not recognise the routing weights of "
                    f"{type(module).__name__}; this layer keeps its natural routing."
                )
            module._unsloth_replay_formula = formula
        if formula is False:
            _count("router_calls_natural")
            return None

        if mirror:
            # Opaque: in-graph constants are rematerialised in backward, so saved tensors would differ.
            recomputed = _NATURAL_OP(ids2)
        rollout_weights = None
        if recomputed is None:
            # Replay rows live on the input ids' device; a device map can put this layer elsewhere.
            forced = replay[:, row, :].to(ids2.device, non_blocking = True)
            # Any id outside this layer's experts keeps the row natural; clamping would force a real expert.
            valid = ((forced >= 0) & (forced < num_experts)).all(dim = -1, keepdim = True)
            forced = torch.where(valid, forced, ids2.long())
            if current_weights is not None and current_weights.shape == replay.shape:
                rollout_weights = current_weights[:, row, :].to(ids2.device, non_blocking = True)
            if _STATE.record is not None:
                _STATE.has_pending = True
                # A copy: the output ids may alias forced, and MoE blocks can reuse them in place.
                _STATE.record[record_key] = (
                    _fingerprint(ids2), _compact_ids(forced), valid, signature, layer_input, rollout_weights,
                )
        else:
            forced, valid = recomputed[0], recomputed[1]
            rollout_weights = recomputed[2] if len(recomputed) > 2 and _VLLM_WEIGHTS_PACKED else None
            forced = torch.where(valid, forced, ids2.long())
            if mirror:
                # Recorded too, else an identical replayed forward would donate its forced experts.
                _STATE.record[record_key] = (
                    _fingerprint(ids2), _compact_ids(forced), valid, signature, layer_input, None,
                )
        new_weights = _reweight(formula, module, logits2, forced)
        scale = _replay_scale(module)
        if scale != 1.0:
            new_weights = new_weights * scale
        expert_factor = None
        if expert_scale is not None:
            expert_factor = expert_scale[forced.clamp(0, num_experts - 1)]
            new_weights = new_weights * expert_factor
        if formula in ("probs_renorm", "sigmoid_renorm", "sqrtsoftplus_renorm"):
            # The forced probabilities (nearly) all underflowed: nothing to replay with, so keep the
            # natural routing (_probs_gather returns zeros there).
            valid = valid & (new_weights.sum(dim = -1, keepdim = True) > 0)
            forced = torch.where(valid, forced, ids2.long())
        weight_rows = None
        if rollout_weights is not None:
            new_weights, weight_rows = _apply_rollout_weights(
                new_weights, rollout_weights, valid, formula.endswith("_renorm"), scale, expert_factor,
            )
        new_weights = new_weights.to(weights2.dtype)
        new_weights = torch.where(valid, new_weights, weights2)
        with torch.no_grad():
            changed = (forced.sort(-1).values != ids2.long().sort(-1).values).any(-1).sum()
            # One counter tensor (changed selections, rows on rollout weights): a second one would add a
            # recompile when it first turns from None into a tensor.
            changed = torch.stack([changed, torch.zeros_like(changed) if weight_rows is None else weight_rows.to(changed)])
            _STATE.changed = changed if _STATE.changed is None else _STATE.changed + changed.to(_STATE.changed.device)
        # A mirrored call keeps every row natural.
        _count("router_calls_natural" if mirror else "router_calls_replayed")

        if dense:
            new_weights = torch.zeros_like(scores2).scatter(-1, forced, new_weights)
            new_weights = torch.where(valid, new_weights, scores2)

        output = list(output)
        output[ii] = forced.to(ids.dtype).reshape(ids.shape)
        output[wi] = new_weights.reshape(weights.shape)
        return tuple(output)

    def hook_with_r2(module, args, output):
        if torch.compiler.is_compiling() and getattr(module, "_unsloth_replay_formula", None) is not None:
            return _compiled_router_hook(module, args, output, where)
        key = layer_index
        if _STATE.passes > 1:
            # Outside a forward (a checkpoint recompute) the visit is unknown: no row, the recompute picks it.
            key = _visit_key(layer_index) if _STATE.in_forward else (_STATE.num_layers or 0) * _STATE.passes
        result = hook(module, args, output, key)
        if _STATE.r2_capture is not None and _STATE.in_forward:
            # R2: the experts this forward without grad routed to (forced or natural).
            routed = output if result is None else result
            positions = _split_router_output(routed)
            if positions is not None:
                _r2_put(key, routed[positions[2]])
        return result

    return hook_with_r2


_SUM_RENORM = ("probs_renorm", "sigmoid_renorm", "sqrtsoftplus_renorm")


def _compiled_router_hook(module, args, output, where):
    """One graph per grad mode across layers, loop passes and recomputes; per-call state stays in the opaque ops,
    never a guard. Traced apart, forward and recompute save different tensors, which non-reentrant checkpoint rejects."""
    positions = _split_router_output(output)
    if positions is None:
        return None
    li, wi, ii, dense = positions
    logits, weights, ids = output[li], output[wi], output[ii]
    num_experts = logits.shape[-1]
    logits2 = logits.reshape(-1, num_experts)
    ids2 = ids.reshape(-1, ids.shape[-1])
    if dense:
        scores2 = weights.reshape(logits2.shape)
        weights2 = scores2.gather(-1, ids2.long())
    else:
        weights2 = weights.reshape(ids2.shape)
    formula = module._unsloth_replay_formula
    x = args[0] if args and torch.is_tensor(args[0]) and args[0].is_floating_point() else None
    tile_start, tile_rows = _traced_tile_args()
    layer_input = _STATE.layer_input
    if tile_start == -1:
        # A traced tile keeps it for the next tiles; a checkpointed tile body must not mutate globals.
        _STATE.layer_input = None
    replays = isinstance(formula, str)
    forced, valid, rollout_weights, key = _ROUTE_OP(
        ids2, None if x is None else x.detach(), layer_input, where, num_experts, replays, tile_start, tile_rows,
    )
    if not replays:
        # No formula for this router: natural routing, still counted as a loop visit and captured for R2.
        output = list(output)
        output[ii] = _FINISH_OP(ids2, ids2, None, key, False, tile_start, tile_rows).reshape(ids.shape)
        return tuple(output)
    new_weights = _reweight(formula, module, logits2, forced)
    scale = _replay_scale(module)
    if scale != 1.0:
        new_weights = new_weights * scale
    expert_scale = _expert_scale(module, num_experts)
    expert_factor = None
    if expert_scale is not None:
        expert_factor = expert_scale[forced.clamp(0, num_experts - 1)]
        new_weights = new_weights * expert_factor
    if formula in _SUM_RENORM:
        valid = valid & (new_weights.sum(dim = -1, keepdim = True) > 0)
        forced = torch.where(valid, forced, ids2.long())
    weight_rows = None
    if _VLLM_WEIGHTS_PACKED:
        # Rollout weights are NaN for rows without them, so those keep the trainer's.
        new_weights, weight_rows = _apply_rollout_weights(
            new_weights, rollout_weights, valid, formula.endswith("_renorm"), scale, expert_factor,
        )
    new_weights = new_weights.to(weights2.dtype)
    new_weights = torch.where(valid, new_weights, weights2)
    # Use the op's output (the routed ids), so a graph never drops the op.
    routed = _FINISH_OP(forced.to(ids.dtype), ids2, weight_rows, key, True, tile_start, tile_rows)
    if dense:
        new_weights = torch.zeros_like(scores2).scatter(-1, routed.long(), new_weights)
        new_weights = torch.where(valid, new_weights, scores2)
    output = list(output)
    output[ii] = routed.reshape(ids.shape)
    output[wi] = new_weights.reshape(weights.shape)
    return tuple(output)


def _route_impl(
    ids2: torch.Tensor, x: typing.Optional[torch.Tensor], layer_input: typing.Optional[torch.Tensor],
    where: torch.Tensor, num_experts: int, replays: bool, tile_start: int = -1, tile_rows: int = -1,
) -> typing.Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with _op_tile(tile_start, tile_rows):
        return _route_in_tile(ids2, x, layer_input, where, num_experts, replays)


def _route_in_tile(ids2, x, layer_input, where, num_experts, replays):
    layer_index, compact_index, compact_layers = where.tolist()
    key = layer_index
    if _STATE.passes > 1:
        # Outside a forward (a checkpoint recompute) the visit is unknown: no row, the recompute picks it.
        key = _visit_key(layer_index) if _STATE.in_forward else (_STATE.num_layers or 0) * _STATE.passes
    picked = _replayed_routes(ids2, x, layer_input, layer_index, key, compact_index, compact_layers, num_experts) \
        if replays else None
    if picked is None:
        forced, valid = _natural_impl(ids2)
        weights = _no_weights(ids2)
    else:
        forced, valid, weights = picked
        weights = _no_weights(ids2) if weights is None else weights.to(ids2.device, torch.float32)
    # Fresh tensors: none may alias an input or a record, which Inductor could then reuse in place.
    return (
        forced.long().clone(), valid.reshape(ids2.shape[0], 1).to(ids2.device).clone(), weights.clone(),
        torch.tensor(key, dtype = torch.int64, device = "cpu"),
    )


def _route_fake(ids2, x, layer_input, where, num_experts, replays, tile_start = -1, tile_rows = -1):
    return (
        *_natural_fake(ids2), ids2.new_empty(ids2.shape, dtype = torch.float32),
        torch.empty((), dtype = torch.int64, device = "cpu"),
    )


def _replayed_routes(ids2, x, layer_input, layer_index, key, compact_index, compact_layers, num_experts):
    _open_tile_record()
    replay, current_weights = _tile_rows(_STATE.current, _STATE.current_weights, ids2.shape[0])
    record_key = _record_key(key)
    row = key
    if compact_index >= 0 and replay is not None and replay.dim() == 3 and replay.shape[1] == compact_layers:
        row = compact_index
    signature = None
    if _STATE.pending and (_STATE.record is not None or not _STATE.in_forward) and x is not None:
        signature = _input_signature((x,), ids2.shape[0])
    recomputed = None if _STATE.in_forward else _recomputed_routes(layer_index, ids2, signature, layer_input)
    if recomputed is _NATURAL:
        return None
    if recomputed is not None:
        forced, valid = recomputed[0], recomputed[1]
        weights = recomputed[2] if len(recomputed) > 2 and _VLLM_WEIGHTS_PACKED else None
        return torch.where(valid, forced, ids2.long()), valid, weights
    natural = (
        replay is None or replay.shape[0] != ids2.shape[0] or row >= replay.shape[1]
        or replay.shape[2] != ids2.shape[-1]
    )
    if natural:
        if _STATE.record is not None:
            # Recorded too, else an identical replayed forward would donate its forced experts.
            forced, valid = _natural_impl(ids2)
            _STATE.record[record_key] = (_fingerprint(ids2), _compact_ids(forced), valid, signature, layer_input, None)
        return None
    forced = replay[:, row, :].to(ids2.device, non_blocking = True)
    valid = ((forced >= 0) & (forced < num_experts)).all(dim = -1, keepdim = True)
    forced = torch.where(valid, forced, ids2.long())
    weights = None
    if current_weights is not None and current_weights.shape == replay.shape:
        weights = current_weights[:, row, :].to(ids2.device, non_blocking = True)
    if _STATE.record is not None:
        _STATE.has_pending = True
        _STATE.record[record_key] = (_fingerprint(ids2), _compact_ids(forced), valid, signature, layer_input, weights)
    return forced, valid, weights


def _finish_impl(
    routed: torch.Tensor, natural: torch.Tensor, weight_rows: typing.Optional[torch.Tensor],
    key: torch.Tensor, count: bool, tile_start: int = -1, tile_rows: int = -1,
) -> torch.Tensor:
    with _op_tile(tile_start, tile_rows):
        return _finish_in_tile(routed, natural, weight_rows, key, count)


def _finish_in_tile(routed, natural, weight_rows, key, count):
    if count:
        changed = (routed.long().sort(-1).values != natural.long().sort(-1).values).any(-1).sum()
        changed = torch.stack([changed, torch.zeros_like(changed) if weight_rows is None else weight_rows.to(changed)])
        _STATE.changed = changed if _STATE.changed is None else _STATE.changed + changed.to(_STATE.changed.device)
    if _STATE.r2_capture is not None and _STATE.in_forward:
        _r2_put(int(key), routed)
    return routed.clone()


def _finish_fake(routed, natural, weight_rows, key, count, tile_start = -1, tile_rows = -1):
    return torch.empty_like(routed)


def _visit_key(layer_index):
    # A call past the last pass gets an out of range row: natural routing, never replayed.
    visit = _STATE.visits.get(layer_index, 0)
    span = _current_tile()
    if span is not None and span[0] > 0 and visit > 0:
        # A later tile of the same visit.
        return (visit - 1) * (_STATE.num_layers or 0) + layer_index
    _STATE.visits[layer_index] = visit + 1
    return visit * (_STATE.num_layers or 0) + layer_index


def _visit_keys(layer_index):
    if _STATE.passes <= 1 or not _STATE.num_layers:
        return (layer_index,)
    return tuple(v * _STATE.num_layers + layer_index for v in range(_STATE.passes))


def _input_addresses(tensors):
    # Zero padded to one slot per tensor (static shape); a tensor, not a set, to flow through a graph.
    out = sorted({x.data_ptr() for x in tensors if x.numel() > 0})
    # Host metadata read back with tolist(): pin to CPU so a default device cannot move it.
    return torch.tensor(out + [0] * (len(tensors) - len(out)), dtype = torch.int64, device = "cpu")


def _identity_mask(layer_input, recorded):
    # Forwards sharing the most addresses, or all when not exactly one. Zero is padding.
    now = set(layer_input.tolist()) - {0}
    shared = [len(now.intersection(r.tolist())) for r in recorded]
    best = max(shared, default = 0)
    unique = best > 0 and shared.count(best) == 1
    return torch.tensor([not unique or n == best for n in shared], dtype = torch.bool, device = "cpu")


_CUSTOM_OP_PARAMS = frozenset(inspect.signature(torch.library.custom_op).parameters)


def _register_op(name, impl, fake):
    for i in range(64):
        full = name + (f"_{i}" if i else "")
        # A reloaded module copy may own the name; custom_op silently re-registers (torch 2.10 segfaults).
        if hasattr(torch.ops.unsloth_zoo, full):
            continue
        # Opaque host ops: CUDA graph replay reuses captured CPU output; tag cudagraph_unsafe.
        tag = getattr(torch.Tag, "cudagraph_unsafe", None)
        kwargs = dict(tags = (tag,)) if tag is not None and "tags" in _CUSTOM_OP_PARAMS else {}
        try:
            op = torch.library.custom_op(f"unsloth_zoo::{full}", mutates_args = (), **kwargs)(impl)
        except RuntimeError:
            continue
        op.register_fake(fake)
        return getattr(torch.ops.unsloth_zoo, full).default
    raise RuntimeError(f"Unsloth: could not register the routing replay op {name}.")


_LAYER_INPUTS_OP = None
_IDENTITY_MASK_OP = None
_SIGNATURE_OP = None
_NATURAL_OP = None
_ROUTE_OP = None
_FINISH_OP = None


def _layer_inputs_op():
    # data_ptr() is untraceable and fullgraph forbids breaks: opaque ops, registered eagerly. Returning
    # the addresses lets the router hook read them in-graph (not frozen at trace time) and keeps the op
    # alive. Matching is a second op: no CPU kernels for Inductor to compile inside a GPU graph.
    global _LAYER_INPUTS_OP, _IDENTITY_MASK_OP, _SIGNATURE_OP, _NATURAL_OP, _ROUTE_OP, _FINISH_OP
    if _LAYER_INPUTS_OP is None:
        _LAYER_INPUTS_OP = _register_op("routing_replay_input_addresses", _layer_inputs_impl, _layer_inputs_fake)
    if _IDENTITY_MASK_OP is None:
        _IDENTITY_MASK_OP = _register_op("routing_replay_identity_mask", _identity_mask_impl, _identity_mask_fake)
    if _SIGNATURE_OP is None:
        _SIGNATURE_OP = _register_op("routing_replay_input_signature", _signature_impl, _signature_fake)
    if _NATURAL_OP is None:
        _NATURAL_OP = _register_op("routing_replay_natural_routes", _natural_impl, _natural_fake)
    if _ROUTE_OP is None:
        _ROUTE_OP = _register_op("routing_replay_route", _route_impl, _route_fake)
    if _FINISH_OP is None:
        _FINISH_OP = _register_op("routing_replay_finish", _finish_impl, _finish_fake)
    return _LAYER_INPUTS_OP


# typing.List, not list[...]: torch < 2.7 infer_schema rejects the builtin generic.
def _layer_inputs_impl(tensors: typing.List[torch.Tensor]) -> torch.Tensor:
    return _input_addresses(tensors)


def _layer_inputs_fake(tensors):
    return torch.empty(len(tensors), dtype = torch.int64, device = "cpu")


def _identity_mask_impl(layer_input: torch.Tensor, recorded: typing.List[torch.Tensor]) -> torch.Tensor:
    return _identity_mask(layer_input, recorded)


def _identity_mask_fake(layer_input, recorded):
    return torch.empty(len(recorded), dtype = torch.bool, device = "cpu")


def _record_layer_inputs(layer_index, args, kwargs):
    # Read in compiled layers too: dropping these leaves identical forwards ambiguous.
    tensors = [
        x for value in list(args) + list(kwargs.values())
        for x in (value if isinstance(value, (tuple, list)) else (value,))
        if torch.is_tensor(x)
    ]
    if not tensors:
        addresses = None
    elif torch.compiler.is_compiling():
        addresses = _LAYER_INPUTS_OP(tensors)
    else:
        addresses = _input_addresses(tensors)
    _STATE.layer_input = addresses


def _layer_pre_hook(layer_index):
    def hook(module, args, kwargs):
        _record_layer_inputs(layer_index, args, kwargs)
        return None

    return hook


class _RecordingCall(functools.partial):
    # transformers>=5.23 calls forward, not __call__; the partial keeps checkpoint unwrapping.
    def __call__(self, *args, **kwargs):
        # Python may flatten a wrapped partial into this one: its bound keywords are ours then.
        inner = getattr(self.func, "keywords", None)
        bound = {**(inner if isinstance(inner, dict) else {}), **self.keywords, **kwargs}
        _record_layer_inputs(self.layer_index, args, bound)
        return super().__call__(*args, **kwargs)


class _RecordingCheckpoint:
    # A class, not a closure: transformers stores it on the layer, which must still pickle.
    def __init__(self, checkpoint, layer_index):
        self._unsloth_replay_checkpoint = checkpoint
        self.layer_index = layer_index

    def __call__(self, function, *args, **kwargs):
        call = _RecordingCall(function)
        call.layer_index = self.layer_index
        return self._unsloth_replay_checkpoint(call, *args, **kwargs)


def _wrap_checkpoint_funcs(layers):
    # Per call: gradient_checkpointing_enable or Unsloth's offload may set it after replay.
    for layer_index, layer in layers:
        checkpoint = layer.__dict__.get("_gradient_checkpointing_func")
        if callable(checkpoint) and not hasattr(checkpoint, "_unsloth_replay_checkpoint"):
            layer._gradient_checkpointing_func = _RecordingCheckpoint(checkpoint, layer_index)


# Routers named otherwise that return (scores, top-k weights, top-k ids) like a TopKRouter.
_ROUTER_CLASS_NAMES = ("Gemma4TextRouter",)


def _is_router(module):
    name = type(module).__name__
    return "TopKRouter" in name or "TopkRouter" in name or name in _ROUTER_CLASS_NAMES


def install_routing_replay(model, llm = None, tokenizer = None):
    """Hook every router of `model` and the decoder's forward. Returns the number of routers."""
    if not (routing_replay_requested() or old_policy_replay_requested()) \
            or getattr(model, "_unsloth_routing_replay_installed", False):
        return 0
    configs = [getattr(m, "config", None) for m in (model, getattr(model, "get_base_model", lambda: None)())]
    passes = max(_loop_passes(c) for c in configs)
    looped_r3 = passes > 1 and any(_loop_passes(c) == passes and _looped_r3_supported(c) for c in configs)
    if passes > 1 and not looped_r3:
        if routing_replay_requested():
            _warn_looped(passes)
        if not old_policy_replay_requested():
            return 0
    if llm is not None:
        wrap_vllm_generate(llm)
    if tokenizer is not None:
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(getattr(tokenizer, "tokenizer", None), "pad_token_id", None)
        _STATE.pad_token_id = pad_token_id

    routers = []
    decoder = None
    for name, module in model.named_modules():
        if _is_router(module):
            match = _LAYER_INDEX_RE.search(f"{name}.")
            if match is not None:
                routers.append((int(match.group(1)), module))
        elif decoder is None and isinstance(getattr(module, "layers", None), torch.nn.ModuleList) \
                and hasattr(module, "embed_tokens"):
            decoder = module
            decoder_name = name
    if not routers or decoder is None:
        warnings.warn(
            "Unsloth: routing replay found no transformers >= 5 TopKRouter modules on this "
            "model (older transformers route inside the MoE block); routing replay is off."
        )
        return 0
    moe_layers = sorted({layer_index for layer_index, _ in routers})
    dense = len(moe_layers) < len(decoder.layers)
    _STATE.num_layers = len(decoder.layers)
    _STATE.moe_layers = tuple(moe_layers)
    _STATE.passes = passes
    _STATE.visits = {}
    _STATE.r3_off = passes > 1 and not looped_r3
    _STATE.visit_map = None
    if looped_r3:
        config = next(c for c in configs if _loop_passes(c) == passes and _visit_map(c) is not None)
        _STATE.visit_map = _visit_map(config, len(decoder.layers))
        _STATE.r3_off = _STATE.visit_map is None
    _STATE.r2_on = old_policy_replay_requested()
    for layer_index, module in routers:
        compact = (moe_layers.index(layer_index), len(moe_layers)) if dense else None
        module.register_forward_hook(_router_hook(layer_index, compact))
        # Cached now: set lazily inside a compiled hook, the attribute would be a guard (a second graph).
        _renorm_eps(module)
    _layer_inputs_op()
    for layer_index in moe_layers:
        if layer_index < len(decoder.layers):
            decoder.layers[layer_index].register_forward_pre_hook(_layer_pre_hook(layer_index), with_kwargs = True)
    parent_input_ids = []
    if decoder_name:
        # Qwen3.5 embeds tokens in the parent. Keep its IDs only until that forward exits.
        parent = model.get_submodule(decoder_name.rpartition(".")[0])

        def parent_pre_hook(module, args, kwargs):
            # Token-keyed routes: same-token images would swap; media keeps natural routing.
            media = any(kwargs.get(k) is not None for k in _MEDIA_KWARGS)
            parent_input_ids.append(None if media else _input_ids(args, kwargs))

        def parent_post_hook(module, args, output):
            if parent_input_ids:
                parent_input_ids.pop()

        parent.register_forward_pre_hook(parent_pre_hook, with_kwargs = True)
        parent.register_forward_hook(parent_post_hook, always_call = True)
    checkpointed = tuple(
        (layer_index, decoder.layers[layer_index]) for layer_index in moe_layers if layer_index < len(decoder.layers)
    )
    decoder.register_forward_pre_hook(
        functools.partial(_decoder_pre_hook, parent_input_ids = parent_input_ids, moe_layers = checkpointed),
        with_kwargs = True,
    )
    decoder.register_forward_hook(_decoder_post_hook, always_call = True)
    model._unsloth_routing_replay_installed = True
    global _READS_TRACED_TILE
    _READS_TRACED_TILE = True
    kinds = []
    if routing_replay_requested() and not _STATE.r3_off:
        kinds.append("rollout ids and weights" if _VLLM_WEIGHTS_PACKED else "rollout ids")
    if _STATE.r2_on:
        kinds.append("old-policy routes (R2)")
    looped = f", each of {passes} loop passes on its own" if passes > 1 else ""
    print(f"Unsloth: MoE routing replay is on for {len(routers)} routers ({', '.join(kinds)}{looped}).")
    return len(routers)
