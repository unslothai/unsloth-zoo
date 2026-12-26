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
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Selective gradient checkpointing: with UNSLOTH_GC_SAVE_ATTENTION=1 (GPU) or =offload (pinned
host), the first pass keeps each attention kernel's outputs (output, logsumexp, rng state) and the
backward replay of the same checkpointed call reuses them instead of recomputing attention. Kernels
the dispatcher cannot see, mismatched replays and random (dropout) calls are recomputed as before.

Unset (or =auto): Unsloth's attention dispatch routes long training calls here on measured GPUs only
(save_attention_auto_min_seq; other GPUs opt in with UNSLOTH_GC_SAVE_ATTENTION_MIN_SEQ), and each
output is kept only while the device memory budget allows it. =0 turns everything off."""

import collections
import os
import sys
import threading
import weakref
from contextlib import contextmanager

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map_only, tree_unflatten

from .rocm_build import is_rocm_torch

__all__ = [
    "SAVED_ATTENTION_STATS",
    "SavedAttentionFrame",
    "save_attention_enabled",
    "save_attention_requested",
    "register_rocm_saved_attention_selector",
    "save_attention_offload",
    "save_attention_auto_min_seq",
    "new_saved_attention_frame",
    "saved_attention_scope",
    "saved_attention_active",
    "saved_attention_call",
    "saved_function_call",
    "patch_transformers_saved_attention",
    "release_saved_attention_host_pool",
]

SAVED_ATTENTION_STATS = collections.Counter()

_TLS = threading.local()


def _save_attention_setting():
    return os.environ.get("UNSLOTH_GC_SAVE_ATTENTION", "auto").strip().lower() or "auto"


_EXPLICIT_SETTINGS = ("1", "true", "yes", "on", "offload")
_WARNED_HIP = set()
_ROCM_PROBE_DTYPE = {}


def save_attention_requested():
    """UNSLOTH_GC_SAVE_ATTENTION=1 / offload: configuration only, no device is touched. Whether a
    checkpoint on a given device keeps anything is save_attention_enabled(device), asked per frame."""
    return _save_attention_setting() in _EXPLICIT_SETTINGS


def _default_rocm_sdpa_selector(q):
    return torch._fused_sdp_choice(q, q, q, is_causal = True)


# Unsloth registers its own selector, which applies the backend filter its training SDPA calls run under
# (AOTriton kernels refused by rocm_sdpa_check) and declines a refused choice.
_ROCM_SDPA_SELECT = _default_rocm_sdpa_selector


def register_rocm_saved_attention_selector(selector):
    """selector(q) -> int SDPBackend that a causal training SDPA call on q's device would run."""
    global _ROCM_SDPA_SELECT
    _ROCM_SDPA_SELECT = selector if selector is not None else _default_rocm_sdpa_selector


def _rocm_kept_backends():
    from torch.nn.attention import SDPBackend
    names = ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "OVERRIDEABLE")
    return {int(getattr(SDPBackend, name)) for name in names if hasattr(SDPBackend, name)}


def _rocm_probe_dtype(device):
    """The training dtype of the selection sample: bf16, fp16 on gfx10 (no bf16 SDPA) or without bf16."""
    dtype = _ROCM_PROBE_DTYPE.get(device.index)
    if dtype is None:
        arch = str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", "") or "")
        arch = arch.split(":", 1)[0].strip().lower()
        with torch.cuda.device(device):
            bf16 = torch.cuda.is_bf16_supported()
        dtype = torch.float16 if arch.startswith("gfx10") or not bf16 else torch.bfloat16
        _ROCM_PROBE_DTYPE[device.index] = dtype
    return dtype


def _select_rocm_sdpa(device):
    # No launch: rocm_sdpa_check validates kernels in isolated processes; flags read live.
    with torch.cuda.device(device), torch.inference_mode(False), torch.enable_grad():
        q = torch.empty((1, 2, 16, 64), device = device, dtype = _rocm_probe_dtype(device), requires_grad = True)
        choice = int(_ROCM_SDPA_SELECT(q))
    return choice in _rocm_kept_backends()


def _rocm_sdpa_is_kept(device = None):
    """ROCm: True when a training SDPA call on ``device`` runs an attention kernel this module keeps,
    False when it decomposes into matmul + softmax (nothing kept, only graph breaks added), None when
    the answer is unknown (traced code, allocation failure): that frame keeps nothing, the next asks again.
    torch 2.11 + ROCm 7.13 on gfx1151 selects _scaled_dot_product_flash_attention. CPU tensors run the
    CPU kernel, which is kept."""
    if torch.compiler.is_compiling():
        return None
    try:
        if device is not None:
            device = torch.device(device)
            if device.type != "cuda":
                return device.type == "cpu"
        elif not torch.cuda.is_available():
            return True
        if device is None or device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        return _select_rocm_sdpa(device)
    except (AttributeError, RuntimeError, MemoryError):
        return None


def save_attention_enabled(device = None):
    """Whether a checkpoint on ``device`` (default: the current GPU, or CPU without one) keeps attention."""
    if not save_attention_requested():
        return False
    if not is_rocm_torch(torch):
        return True
    kept = _rocm_sdpa_is_kept(device)
    if kept is False:
        key = str(device) if device is not None else "current"
        if key not in _WARNED_HIP:
            _WARNED_HIP.add(key)
            print(
                f"Unsloth: UNSLOTH_GC_SAVE_ATTENTION keeps nothing on ROCm device {key}: its SDPA "
                "calls select no attention kernel this mode intercepts, so they are recomputed as before."
            )
    return kept is True


def save_attention_offload():
    return _save_attention_setting() == "offload"


# Automatic mode: compute capability -> the shortest query length where Colab measured it faster
# than the A/A noise (Qwen3-4B LoRA): T4, A100 and sm120 from 8K, L4 from 16K (noisy and +1.6% at 8K).
_AUTO_MIN_SEQ = {(7, 5): 8192, (8, 0): 8192, (8, 9): 16384, (12, 0): 8192}
# ROCm gcnArchName -> same; gfx1151 measured on AMD CI (-5.6% to -14.2%/step). Others off until measured.
_AUTO_MIN_SEQ_ROCM = {"gfx1151": 8192}
_AUTO_ACTIVE = [False]


def _explicit_min_seq():
    """UNSLOTH_GC_SAVE_ATTENTION_MIN_SEQ as a length, or None (unset or not an integer)."""
    value = os.environ.get("UNSLOTH_GC_SAVE_ATTENTION_MIN_SEQ", "").strip()
    try:
        return max(int(value), 1) if value else None
    except ValueError:
        return None


def _auto_device_min_seq(index):
    """Measured auto-mode query length for one GPU, else UNSLOTH_GC_SAVE_ATTENTION_MIN_SEQ, else None."""
    try:
        if is_rocm_torch(torch):
            arch = str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", "") or "")
            measured = _AUTO_MIN_SEQ_ROCM.get(arch.split(":", 1)[0].strip().lower())
        else:
            measured = _AUTO_MIN_SEQ.get(tuple(torch.cuda.get_device_capability(index)))
    except Exception:
        return None
    return measured if measured is not None else _explicit_min_seq()


def _auto_min_seq_override(min_seq):
    try:
        min_seq = int(os.environ.get("UNSLOTH_GC_SAVE_ATTENTION_MIN_SEQ", min_seq))
    except ValueError:
        pass
    return max(min_seq, 1)


def save_attention_auto_min_seq(device = None):
    """Auto mode: query length from which attention routes through saved_attention_call, or None (off).
    No ``device``: the shortest over visible GPUs (and marks the mode active); checkpoints apply their own."""
    if _save_attention_setting() != "auto":
        return None
    try:
        if not torch.cuda.is_available():
            return None
        if device is None:
            indices = range(max(torch.cuda.device_count(), 1))
        else:
            device = torch.device(device)
            if device.type != "cuda":
                return None
            indices = [device.index if device.index is not None else torch.cuda.current_device()]
    except Exception:
        return None
    measured = [m for m in (_auto_device_min_seq(i) for i in indices) if m is not None]
    if not measured:
        return None
    if device is None:
        _AUTO_ACTIVE[0] = True
    return _auto_min_seq_override(min(measured))


class _Budget:
    """Kept bytes on one device against the headroom left by the run's own peak.

    The peak without kept outputs is learnt from the allocator's running peak (never reset): every
    change of the kept bytes is preceded by a reading, so a new peak is charged with exactly the
    bytes kept at that time. Nothing is kept for a call larger than any call already seen through a
    whole step (its peak is not known yet).

    The floor (allocated bytes at the start of a step, read with the capacity) is remembered with the
    learnt peak: state allocated after that peak was reached (AdamW moments created by the first
    optimizer step, gradients kept across accumulation steps) raises the floor and lifts the expected
    peak by the same amount until a step with that state has been measured."""
    __slots__ = ("live", "seen_peak", "base_peak", "measured", "capacity", "floor", "peak_floor", "reserve", "host_refused")

    def __init__(self):
        self.reserve = 0          # bytes left free for the host reload prefetched a frame ahead
        self.host_refused = False  # the pinned cap refused a host copy: GPU only, as without the fallback
        self.live = 0
        self.seen_peak = None
        self.base_peak = None
        self.measured = 0
        self.capacity = None
        self.floor = None
        self.peak_floor = None


_BUDGETS = {}
_AUTO_MARGIN_BYTES = 1 << 30
_AUTO_MARGIN_FRACTION = 0.06


def _device_peak(device):
    if device.type != "cuda":
        return None
    try:
        return torch.cuda.memory_stats_as_nested_dict(device)["allocated_bytes"]["all"]["peak"]
    except Exception:
        # No allocator stats (global CUDAPluggableAllocator): keep none, recompute as if off.
        return None


def _device_capacity(device):
    if device.type != "cuda":
        return None
    try:
        free, total = torch.cuda.mem_get_info(device)
        capacity = free + torch.cuda.memory_reserved(device)
    except Exception:
        return None
    get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if get_fraction is not None:
        try:
            capacity = min(capacity, int(total * get_fraction(device)))
        except Exception:
            pass
    return capacity


def _device_allocated(device):
    if device.type != "cuda":
        return None
    try:
        return torch.cuda.memory_allocated(device)
    except Exception:
        return None


def _observe(budget, device):
    peak = _device_peak(device)
    if peak is None:
        return False
    if peak != budget.seen_peak:
        # Also after a reset of the peak stats: the new peak is still charged with today's kept bytes.
        without = peak - budget.live
        if budget.base_peak is None or without > budget.base_peak:
            budget.base_peak = without
            budget.peak_floor = budget.floor  # the last floor read before this peak was seen
        budget.seen_peak = peak
    return True


def _expected_peak(budget):
    """The learnt peak, lifted by whatever the floor gained since that peak was reached."""
    if budget.floor is None or budget.peak_floor is None:
        return budget.base_peak
    return budget.base_peak + max(budget.floor - budget.peak_floor, 0)


def _auto_admit(frame, tensors):
    query = tensors[0] if tensors else None
    if not isinstance(query, torch.Tensor) or query.dim() < 2:
        return False
    # Output like Q plus a float32 logsumexp per query row.
    estimate = _bytes(query) + (query.numel() // max(query.shape[-1], 1)) * 4
    frame.estimate[query.device] = max(frame.estimate.get(query.device, 0), estimate)
    budget = _BUDGETS.get(query.device)
    if budget is None:
        budget = _BUDGETS[query.device] = _Budget()
    if not _observe(budget, query.device):
        return False
    if budget.live == 0 or budget.capacity is None:
        budget.capacity = _device_capacity(query.device)
        allocated = _device_allocated(query.device)
        if allocated is not None:
            budget.floor = allocated - budget.live
            if budget.peak_floor is None:
                budget.peak_floor = budget.floor  # a peak seen before any floor reading
    if query.shape[-2] < frame.min_seq.get(query.device, 0):
        # Shorter than this device's measured length (a mixed-GPU host routes from the shortest).
        SAVED_ATTENTION_STATS["declined_short"] += 1
        return False
    if estimate > budget.measured:
        SAVED_ATTENTION_STATS["declined_unmeasured"] += 1
        return False
    capacity = budget.capacity
    if capacity is None:
        SAVED_ATTENTION_STATS["declined_budget"] += 1
        return False
    margin = max(_AUTO_MARGIN_BYTES, int(capacity * _AUTO_MARGIN_FRACTION))
    room = capacity - margin - _expected_peak(budget)
    host = not budget.host_refused and _auto_host_allowed(query)
    # While this device offloads, the frame reloaded ahead of the replay is left free.
    if budget.live + estimate + (budget.reserve if host else 0) <= room:
        return True
    if host:
        # This frame's host outputs come back together, a frame ahead: they must fit beside what is kept.
        prefetch = frame.host_bytes + estimate
        budget.reserve = max(budget.reserve, prefetch)
        if budget.live + prefetch <= room + margin // 2:
            return _HOST
        SAVED_ATTENTION_STATS["declined_prefetch"] += 1
        return False
    SAVED_ATTENTION_STATS["declined_budget"] += 1
    return False


_HOST = "host"


# Automatic host fallback: compute capability -> shortest query length measured faster than main by
# more than A/A + 5% (Colab, Qwen3-8B bf16 LoRA). It only moves layers the device budget already
# declined. sm80: A100-40GB 64K +12.5% (A/A 0.9%), A100-80GB 128K +14.4% (A/A 0.2%); 32K stays under the bar
# (+2.3% to +5.0%). L4 (sm89) 32K +3.4%, 64K does not fit. Elsewhere: UNSLOTH_GC_SAVE_ATTENTION_AUTO_OFFLOAD=1.
_AUTO_HOST_MIN_SEQ = {(8, 0): 65536}


def _auto_host_setting():
    return os.environ.get("UNSLOTH_GC_SAVE_ATTENTION_AUTO_OFFLOAD", "auto").strip().lower() or "auto"


def _auto_host_measured(query):
    try:
        min_seq = _AUTO_HOST_MIN_SEQ.get(tuple(torch.cuda.get_device_capability(query.device)))
    except Exception:
        return False
    return min_seq is not None and query.shape[-2] >= min_seq


def _auto_host_allowed(query):
    """Automatic mode: may a call the device budget declined go to pinned host memory instead."""
    setting = _auto_host_setting()
    if setting in ("0", "false", "no", "off"):
        return False
    if not _offloadable(query):
        return False
    if setting not in ("1", "true", "yes", "on") and (is_rocm_torch(torch) or not _auto_host_measured(query)):
        return False
    try:
        if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
            return False  # host copies and cross-capture events cannot join a CUDA graph
    except Exception:
        return False
    gc = _gc()
    if gc is None or getattr(gc, "_pinned_memory_disabled", lambda: False)() or \
            not getattr(gc, "PINNED_MEMORY_AVAILABLE", True):
        return False
    keep = getattr(gc, "_keep_on_device_indices", None)
    try:
        # Unified memory (gfx1151, GB10): host memory is the same memory, nothing to gain.
        if keep is not None and query.device.index in keep():
            return False
    except Exception:
        return False
    return True


def _host_refused(device):
    """The pinned cap refused a host copy on this device: back to GPU-only keeping, no reserve."""
    budget = _BUDGETS.get(device)
    if budget is not None:
        budget.host_refused = True
        budget.reserve = 0


def _auto_keep(frame, entry):
    device = None
    kept = 0
    for _, _, out in entry:
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor):
                device = t.device if device is None else device
                kept += _bytes(t)
    budget = _BUDGETS.get(device) if device is not None else None
    if budget is None:
        return
    # The kernel may have raised the peak: charge it before the kept bytes grow.
    _observe(budget, device)
    budget.live += kept
    frame.kept.append((device, kept))
    SAVED_ATTENTION_STATS["kept_bytes"] += kept


def _auto_release(frame, measured):
    # Reading first keeps the peak exact; without it, the peak is only overstated (safe).
    for device, kept in frame.kept:
        budget = _BUDGETS[device]
        if measured:
            _observe(budget, device)
        budget.live = max(budget.live - kept, 0)
    frame.kept.clear()
    # Per device: a replay only measures the peaks of the devices its calls ran on.
    if measured:
        for device, estimate in frame.estimate.items():
            budget = _BUDGETS.get(device)
            if budget is not None:
                budget.measured = max(budget.measured, estimate)


class SavedAttentionFrame:
    __slots__ = ("entries", "cursor", "replaying", "offload", "loaded", "auto", "kept", "estimate", "min_seq",
                 "host_bytes", "__weakref__")

    def __init__(self, auto = False, min_seq = None):
        self.host_bytes = 0
        self.entries = []
        self.cursor = 0
        self.replaying = False
        self.offload = save_attention_offload()
        self.loaded = False
        self.auto = auto
        self.kept = []
        self.estimate = {}
        self.min_seq = dict(min_seq or {})

    def __del__(self):
        try:
            if self.kept:
                _auto_release(self, False)
        except Exception:
            pass


def _auto_frame_min_seq(device):
    """Auto mode: min query length for a checkpoint on ``device``; None = no frame (unmeasured GPU, or
    ROCm SDPA not kept). CPU / meta: 0 (no budget reading, nothing kept anyway)."""
    if device.type != "cuda":
        return 0
    min_seq = save_attention_auto_min_seq(device)
    if min_seq is None:
        return None
    if is_rocm_torch(torch) and _rocm_sdpa_is_kept(device) is not True:
        return None
    return min_seq


def new_saved_attention_frame(tensors):
    if save_attention_requested():
        auto = False
    elif _AUTO_ACTIVE[0] and _save_attention_setting() == "auto":
        auto = True
    else:
        return None
    asked = set()
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.requires_grad and t.device not in asked:
            # Eligibility of the device the checkpoint runs on (ROCm reads it per device).
            if not auto:
                if save_attention_enabled(t.device):
                    return SavedAttentionFrame()
            else:
                min_seq = _auto_frame_min_seq(t.device)
                if min_seq is not None:
                    return SavedAttentionFrame(True, {t.device: min_seq})
            asked.add(t.device)
    return None


@contextmanager
def saved_attention_scope(frame, replay):
    previous = getattr(_TLS, "frame", None)
    if frame is not None:
        frame.replaying = replay
        frame.cursor = 0
        if replay and frame.auto:
            # From here the kept outputs stand in for the ones the replay would allocate anyway.
            _auto_release(frame, True)
        if frame.offload:
            if replay:
                try:
                    _reload_frame(frame)
                except RuntimeError as exception:
                    # Kept outputs are optional: on OOM, drop them (and any partial reload) and recompute attention.
                    if not _is_oom(exception):
                        raise
                    frame.entries.clear()
                    SAVED_ATTENTION_STATS["reload_oom"] += 1
                else:
                    _prefetch_before(frame)
            else:
                _register_offloaded(frame)
    _TLS.frame = frame
    try:
        yield
    finally:
        _TLS.frame = previous
        if frame is not None and replay:
            left = sum(1 for entry in frame.entries if entry)
            if left:
                SAVED_ATTENTION_STATS["unmatched"] += left
            # A second backward over a retained graph finds no entries and recomputes.
            frame.entries.clear()
            if frame.offload:
                _forget_frame(frame)


def saved_attention_active():
    """Runtime state. Traced code may read it only to choose between a frame and none (Dynamo guards
    on the thread-local, one graph each); never to branch on a frame's contents."""
    return getattr(_TLS, "frame", None) is not None


_ATEN_ATTENTION_NAMES = (
    "_scaled_dot_product_flash_attention",
    "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_cudnn_attention",
    "_scaled_dot_product_flash_attention_for_cpu",
    "_scaled_dot_product_fused_attention_overrideable",
    "_flash_attention_forward",
    "_efficient_attention_forward",
)
_OTHER_NAMESPACES = ("flash_attn", "torch_attn")
_IS_ATTENTION = {}


def _aten_attention_ops():
    ops = set()
    for name in _ATEN_ATTENTION_NAMES:
        packet = getattr(torch.ops.aten, name, None)
        if packet is not None and hasattr(packet, "default"):
            ops.add(packet.default)
    return ops


_ATEN_ATTENTION_OPS = _aten_attention_ops()


def _is_attention_forward(func):
    found = _IS_ATTENTION.get(func)
    if found is not None:
        return found
    found = func in _ATEN_ATTENTION_OPS
    if not found:
        namespace = str(getattr(func, "namespace", ""))
        name = str(getattr(func, "__name__", func)).lower()
        found = any(ns in namespace for ns in _OTHER_NAMESPACES) and (
            "fwd" in name or "forward" in name or "varlen_attn" in name
        ) and not ("bwd" in name or "backward" in name)
    if found:
        schema = getattr(func, "_schema", None)
        # Out= / in-place variants write into a caller's buffer.
        if schema is not None and getattr(schema, "is_mutable", False):
            found = False
    _IS_ATTENTION[func] = found
    return found


def _signature(args, kwargs):
    leaves, _ = tree_flatten((args, kwargs))
    key = []
    for leaf in leaves:
        if isinstance(leaf, torch.Tensor):
            key.append((tuple(leaf.shape), leaf.dtype, leaf.device))
        elif leaf is None or isinstance(leaf, (bool, int, float, str)):
            key.append(leaf)
        else:
            key.append(type(leaf).__name__)
    return tuple(key)


def _detach(t):
    return t.detach()


def _rng_state(tensors):
    devices = sorted({t.device.index for t in tensors if isinstance(t, torch.Tensor) and t.is_cuda})
    return [torch.get_rng_state()] + [torch.cuda.get_rng_state(index) for index in devices]


def _rng_advanced(before, tensors):
    # A kept output skips this call's draws in the replay, shifting every later random op of the layer.
    return any(not torch.equal(a, b) for a, b in zip(before, _rng_state(tensors)))


_OFFLOAD_MIN_BYTES = 1 << 20
_OFFLOADED_FRAMES = []  # weakrefs, first-pass order
_SIDE_STREAMS = {}

# Host blocks per device: idle (block, event of its last copy). Blocks come from the GC's pinned
# allocator (counted against its host RAM cap) and stay pooled across steps, like the GC's own slots.
_HOST_POOL = {}
_HOST_USE = {}           # device index -> [bytes held by entries, most ever held, bytes idle in the pool]
_HOST_REFUSED = set()    # (device index, bucket) the pinned cap refused: not asked again until a reset
_HOST_RETURNS = collections.deque()  # blocks of entries freed by the garbage collector (no lock taken there)
_HOST_POOL_LOCK = threading.Lock()
_HOST_POOL_EPOCH = [0]
_EXACT_BUCKET_BYTES = 4 << 20
_POOL_SLACK = 1.25       # idle bytes beyond this x the most ever held at once are freed, not pooled


def _gc():
    return sys.modules.get("unsloth_zoo.gradient_checkpointing")


def _bucket_bytes(nbytes):
    # 1/8 power-of-two steps above 4 MiB: lengths that move a little reuse a block, under 12.5% slack.
    if nbytes <= _EXACT_BUCKET_BYTES:
        return nbytes
    step = 1 << (nbytes.bit_length() - 4)
    return -(-nbytes // step) * step


def _block_pinned(block):
    gc = _gc()
    attr = getattr(gc, "HOST_PINNED_ATTR", None) if gc is not None else None
    if attr is not None and hasattr(block, attr):
        return bool(getattr(block, attr))
    try:
        return block.is_pinned()
    except Exception:
        return False


def _new_block(nbytes):
    gc = _gc()
    if gc is not None and hasattr(gc, "_new_host_buffer"):
        with gc._no_inference_mode():
            return gc._new_host_buffer(nbytes, torch.uint8)
    try:
        return torch.empty(nbytes, dtype = torch.uint8, pin_memory = True)
    except RuntimeError:
        return torch.empty(nbytes, dtype = torch.uint8)


def _drop_block(block):
    """Frees a block this module will not reuse, returning its charge to the GC's pinned cap. Its pending
    copies stay ordered: torch's host allocator keeps a pinned block until the copies recorded on it end."""
    gc = _gc()
    if gc is not None and _block_pinned(block) and hasattr(gc, "_release_pinned"):
        gc._release_pinned(block.numel())


def _use(device_index):
    use = _HOST_USE.get(device_index)
    if use is None:
        use = _HOST_USE[device_index] = [0, 0, 0]
    return use


def _return_locked(device_index, block, event, epoch, drops):
    if epoch != _HOST_POOL_EPOCH[0]:
        drops.append(block)  # taken before a pool reset, which already let go of its charge
        return
    use = _use(device_index)
    n = block.numel()
    use[0] = max(use[0] - n, 0)
    if not _block_pinned(block):
        drops.append(block)  # pageable (pinned cap full): never pooled, so automatic mode never takes one
        return
    free = _HOST_POOL.setdefault(device_index, [])
    limit = _POOL_SLACK * use[1]
    if use[2] + n > limit:
        # Over the bound: free idle blocks of other sizes first (the largest first), not the one in use.
        keep = []
        for b, e in sorted(free, key = lambda x: -x[0].numel()):
            if use[2] + n > limit and b.numel() != n:
                use[2] -= b.numel()
                drops.append(b)
            else:
                keep.append((b, e))
        free[:] = keep
        if use[2] + n > limit:
            drops.append(block)
            return
    use[2] += n
    free.append((block, event))


def _drain_returns_locked(drops):
    while _HOST_RETURNS:
        try:
            item = _HOST_RETURNS.popleft()
        except IndexError:
            break
        _return_locked(*item, drops)


def _take_block(device_index, nbytes, require_pinned = False):
    """(block, event to wait for before writing it, epoch), the block holding at least nbytes; block is
    None when ``require_pinned`` and the pinned cap refused this size."""
    bucket = _bucket_bytes(nbytes)
    drops = []
    found = None
    with _HOST_POOL_LOCK:
        _drain_returns_locked(drops)
        epoch = _HOST_POOL_EPOCH[0]
        free = _HOST_POOL.get(device_index) or []
        best = None
        # Smallest idle block that fits, at most twice the request (a logsumexp never takes an output's).
        for i, (b, _) in enumerate(free):
            n = b.numel()
            if nbytes <= n <= 2 * bucket and (best is None or n < free[best][0].numel()):
                best = i
        if best is not None:
            b, event = free.pop(best)
            use = _use(device_index)
            use[2] -= b.numel()
            use[0] += b.numel()
            use[1] = max(use[1], use[0])
            found = (b, event, epoch)
        elif require_pinned and (device_index, bucket) in _HOST_REFUSED:
            SAVED_ATTENTION_STATS["declined_host_ram"] += 1
            found = (None, None, epoch)
        else:
            # A miss means longer calls than the idle blocks were made for: those smaller blocks can
            # never serve this length again before a shorter one comes back, so free them now.
            stale = [b for b, _ in free if b.numel() < nbytes]
            if stale:
                free[:] = [(b, e) for b, e in free if b.numel() >= nbytes]
                _use(device_index)[2] -= sum(b.numel() for b in stale)
                drops.extend(stale)
            stale = None
        free = b = None
    for block in drops:
        _drop_block(block)
    # Hold no reference to dropped blocks while a replacement is pinned, or the allocator still counts them.
    drops = block = None
    if found is not None:
        return found

    def refuse():
        with _HOST_POOL_LOCK:
            if epoch == _HOST_POOL_EPOCH[0]:
                _HOST_REFUSED.add((device_index, bucket))
        SAVED_ATTENTION_STATS["declined_host_ram"] += 1
        return None, None, epoch

    try:
        block = _new_block(bucket)
    except (RuntimeError, MemoryError):
        if require_pinned:
            return refuse()
        raise
    if require_pinned and not _block_pinned(block):
        return refuse()
    with _HOST_POOL_LOCK:
        if epoch == _HOST_POOL_EPOCH[0]:
            use = _use(device_index)
            use[0] += block.numel()
            use[1] = max(use[1], use[0])
    return block, None, epoch


def _give_block(device_index, block, event, epoch):
    drops = []
    with _HOST_POOL_LOCK:
        _drain_returns_locked(drops)
        _return_locked(device_index, block, event, epoch, drops)
    for b in drops:
        _drop_block(b)


def release_saved_attention_host_pool():
    """Frees every pooled host block (GC buffer reset / re-initialise / unpatch); blocks still held by a
    pending entry are freed when that entry is, without returning to the pool."""
    drops = []
    with _HOST_POOL_LOCK:
        _drain_returns_locked(drops)
        _HOST_POOL_EPOCH[0] += 1
        drops += [block for free in _HOST_POOL.values() for block, _ in free]
        _HOST_POOL.clear()
        _HOST_USE.clear()
        _HOST_REFUSED.clear()
    for budget in list(_BUDGETS.values()):
        budget.reserve = 0
        budget.host_refused = False
    for block in drops:
        _drop_block(block)


def host_pool_bytes():
    """Idle bytes in the host pool."""
    drops = []
    with _HOST_POOL_LOCK:
        _drain_returns_locked(drops)
        idle = sum(block.numel() for free in _HOST_POOL.values() for block, _ in free)
    for block in drops:
        _drop_block(block)
    return idle


class _OnHost:
    __slots__ = ("host", "device", "block", "event", "epoch", "pinned")

    def __init__(self, host, device, block, event, epoch, pinned):
        self.host = host
        self.device = device
        self.block = block
        self.event = event   # the last copy using the block (the offload, then the reload)
        self.epoch = epoch
        self.pinned = pinned

    def give_back(self):
        block, self.block, self.host = self.block, None, None
        if block is not None:
            _give_block(self.device.index, block, self.event, self.epoch)

    def __del__(self):
        # Never replayed (retained graph, mismatch, exception). The garbage collector can run this while
        # the pool lock is held, so only queue the block; the next pool call takes it back.
        block, self.block = self.block, None
        if block is not None:
            _HOST_RETURNS.append((self.device.index, block, self.event, self.epoch))


class _Reloading:
    __slots__ = ("tensor", "event", "owner", "charged")

    def __init__(self, tensor, event, owner, charged):
        self.tensor = tensor
        self.event = event
        self.owner = owner
        self.charged = charged

    def consume(self):
        owner, self.owner = self.owner, None
        if owner is not None:
            owner.give_back()
        _uncharge_reload(self)

    def __del__(self):
        # Reloaded but never consumed: the block goes back through its owner's finalizer.
        try:
            _uncharge_reload(self)
        except Exception:
            pass


def _charge_reload(device, nbytes):
    """Automatic mode: a reload is charged to the device budget until the replay takes it, so the learnt
    peak never counts it (a consumed reload stands in for the output the replay would allocate)."""
    budget = _BUDGETS.get(device)
    if budget is None:
        return None
    _observe(budget, device)
    budget.live += nbytes
    return (budget, nbytes)


def _uncharge_reload(reloading):
    charged, reloading.charged = reloading.charged, None
    if charged is not None:
        budget, nbytes = charged
        budget.live = max(budget.live - nbytes, 0)


def _side_stream(device):
    """The GC's side stream for this device (one queue for both offloads), else this module's own."""
    gc = _gc()
    streams = getattr(gc, "EXTRA_STREAMS", None) if gc is not None else None
    if streams is not None and getattr(gc, "DEVICE_TYPE", None) in ("cuda", "hip"):
        try:
            stream = streams[device.index]
            if isinstance(stream, torch.cuda.Stream):
                return stream
        except Exception:
            pass
    stream = _SIDE_STREAMS.get(device.index)
    if stream is None:
        stream = torch.cuda.Stream(device = device)
        _SIDE_STREAMS[device.index] = stream
    return stream


def _dense(t):
    """Its elements fill [storage_offset, storage_offset + numel) exactly once (any dim order), so a
    flat block can hold it with the same strides (flash attention outputs are (B, S, H, D) memory)."""
    expected = 1
    for stride, size in sorted((st, n) for st, n in zip(t.stride(), t.shape) if n != 1):
        if stride != expected:
            return False
        expected *= size
    return True


def _offloadable(t):
    return isinstance(t, torch.Tensor) and t.is_cuda and t.numel() > 0 and _bytes(t) >= _OFFLOAD_MIN_BYTES


_PRIVATE = object()


def _plan_host(t, require_pinned):
    """Where t's host copy goes: a pooled (block, ready event, epoch), _PRIVATE, or None (refused)."""
    if not _dense(t):
        if require_pinned:
            SAVED_ATTENTION_STATS["declined_host_layout"] += 1
            return None
        return _PRIVATE  # a layout the block cannot hold: a private pinned copy, as before
    block, ready, epoch = _take_block(t.device.index, _bytes(t), require_pinned)
    return None if block is None else (block, ready, epoch)


def _copy_to_host(t, plan):
    device = t.device
    nbytes = _bytes(t)
    block, epoch = (None, _HOST_POOL_EPOCH[0]) if plan is _PRIVATE else (plan[0], plan[2])
    try:
        stream = _side_stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        if plan is _PRIVATE:
            host = torch.empty_like(t, device = "cpu", pin_memory = True)
            pinned = True
        else:
            ready = plan[1]
            pinned = _block_pinned(block)
            host = block[:nbytes].view(t.dtype).as_strided(t.shape, t.stride())
            if ready is not None:
                stream.wait_event(ready)  # the block's last reload, if on another stream
        with torch.cuda.stream(stream):
            host.copy_(t, non_blocking = pinned)
            event = torch.cuda.Event()
            event.record(stream)
    except BaseException:
        if block is not None:
            _give_block(device.index, block, plan[1], epoch)
        raise
    t.record_stream(stream)
    SAVED_ATTENTION_STATS["offloaded_bytes"] += nbytes
    return _OnHost(host, device, block, event, epoch, pinned)


def _to_device(item):
    if not isinstance(item, _OnHost) or item.host is None:
        return item
    host = item.host
    stream = _side_stream(item.device)
    current = torch.cuda.current_stream(item.device)
    # Allocated on the compute stream (no side-stream pool to grow reserved memory); the side stream
    # waits for the compute queued so far, so the copy never writes memory still in use there.
    gpu = torch.empty_strided(host.shape, host.stride(), dtype = host.dtype, device = item.device)
    charged = _charge_reload(item.device, _bytes(gpu))
    stream.wait_stream(current)
    if item.event is not None:
        stream.wait_event(item.event)  # the offload copy, even if the side stream changed since
    with torch.cuda.stream(stream):
        gpu.copy_(host, non_blocking = item.pinned)
        event = torch.cuda.Event()
        event.record(stream)
    gpu.record_stream(stream)
    item.event = event
    return _Reloading(gpu, event, item, charged)


def _ready(item):
    if isinstance(item, _OnHost):
        item = _to_device(item)
    if isinstance(item, _Reloading):
        current = torch.cuda.current_stream(item.tensor.device)
        current.wait_event(item.event)
        item.tensor.record_stream(current)
        item.consume()
        return item.tensor
    return item


def _map_outputs(fn, out):
    if isinstance(out, (tuple, list)):
        return type(out)(_map_outputs(fn, o) for o in out)
    return fn(out)


def _leaves(out, found):
    if isinstance(out, (tuple, list)):
        for o in out:
            _leaves(o, found)
    elif _offloadable(out):
        found.append(out)
    return found


def _offload_entry(entry, require_pinned = False):
    """Moves an entry's outputs to the host pool, returning the bytes moved. With ``require_pinned``
    (automatic mode) every block is taken before any copy starts, and either every large output gets
    a pinned block or nothing is copied and 0 is returned."""
    tensors = []
    for _, _, out in entry:
        _leaves(out, tensors)
    plans = []
    try:
        for t in tensors:
            plan = _plan_host(t, require_pinned)
            if plan is None:
                _give_plans(tensors, plans)
                return 0
            plans.append(plan)
    except BaseException:
        _give_plans(tensors, plans)
        raise
    if not plans:
        return 0
    plans = iter(plans)

    def move(t):
        return _copy_to_host(t, next(plans)) if _offloadable(t) else t

    try:
        entry[:] = [(func, sig, _map_outputs(move, out)) for func, sig, out in entry]
    except BaseException:
        # Started copies return their own blocks on failure; give back only the unstarted ones.
        rest = list(plans)
        _give_plans(tensors[len(tensors) - len(rest):], rest)
        raise
    return sum(_bytes(t) for t in tensors)


def _give_plans(tensors, plans):
    for t, plan in zip(tensors, plans):
        if plan is not _PRIVATE:
            _give_block(t.device.index, plan[0], plan[1], plan[2])


def _register_offloaded(frame):
    if len(_OFFLOADED_FRAMES) > 4096:
        _OFFLOADED_FRAMES[:] = [ref for ref in _OFFLOADED_FRAMES if ref() is not None]
    _OFFLOADED_FRAMES.append(weakref.ref(frame))


def _reload_frame(frame):
    if frame.loaded:
        return
    for found in frame.entries:
        if found and found[0] == "kernel":
            entry = found[1]
            for i, item in enumerate(entry):
                if item is not None:
                    func, sig, out = item
                    # Committed per output tuple: a failed allocation leaves the rest on the host.
                    entry[i] = (func, sig, _map_outputs(_to_device, out))
    frame.loaded = True


def _is_oom(exception):
    return isinstance(exception, getattr(torch, "OutOfMemoryError", ())) or "out of memory" in str(exception).lower()


def _prefetch_before(frame):
    previous = None
    for ref in _OFFLOADED_FRAMES:
        other = ref()
        if other is frame:
            break
        if other is not None and other.entries:
            previous = other
    if previous is not None and not previous.replaying:
        try:
            _reload_frame(previous)
        except RuntimeError as exception:
            # Speculative: without room now, that layer reloads when its own replay asks for it.
            if not _is_oom(exception):
                raise
            SAVED_ATTENTION_STATS["prefetch_oom"] += 1
            return
        SAVED_ATTENTION_STATS["prefetched"] += 1


def _forget_frame(frame):
    _OFFLOADED_FRAMES[:] = [ref for ref in _OFFLOADED_FRAMES if ref() is not None and ref() is not frame]


class _StoreMode(TorchDispatchMode):
    def __init__(self, entry):
        super().__init__()
        self.entry = entry
        self.random = False

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        kwargs = kwargs or {}
        if not _is_attention_forward(func):
            return func(*args, **kwargs)
        flat = tree_flatten((args, kwargs))[0]
        before = _rng_state(flat)
        out = func(*args, **kwargs)
        if _rng_advanced(before, flat):
            self.random = True
        else:
            self.entry.append((func, _signature(args, kwargs), tree_map_only(torch.Tensor, _detach, out)))
        return out


class _ReplayMode(TorchDispatchMode):
    def __init__(self, entry):
        super().__init__()
        self.entry = entry
        self.cursor = 0
        self.failed = False

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        kwargs = kwargs or {}
        if not self.failed and _is_attention_forward(func):
            entry = self.entry
            if self.cursor < len(entry) and entry[self.cursor][0] is func \
                    and entry[self.cursor][1] == _signature(args, kwargs):
                cached = _map_outputs(_ready, entry[self.cursor][2])
                entry[self.cursor] = None
                self.cursor += 1
                SAVED_ATTENTION_STATS["reused"] += 1
                return tree_map_only(torch.Tensor, _detach, cached)
            self.failed = True
            SAVED_ATTENTION_STATS["mismatch"] += 1
        return func(*args, **kwargs)


def _first_pass_leaves(tensors):
    # Match the replay's grad branches (memory-efficient attention only returns lse when grad is needed).
    leaves = []
    for t in tensors:
        if isinstance(t, torch.Tensor) and (t.is_floating_point() or t.is_complex()):
            t = t.detach().requires_grad_(True)
        leaves.append(t)
    return leaves


def _take_entry(frame):
    if frame.cursor >= len(frame.entries):
        return None
    entry = frame.entries[frame.cursor]
    frame.entries[frame.cursor] = None
    frame.cursor += 1
    return entry


@torch.compiler.disable
def saved_attention_call(function, *tensors):
    """``function(*tensors)``, keeping its attention kernel outputs for the checkpoint replay."""
    frame = getattr(_TLS, "frame", None)
    if frame is None:
        return function(*tensors)
    if not frame.replaying:
        # Grad mode here is not the loss forward (block compile's trial run, nested regions).
        if torch.is_grad_enabled():
            return function(*tensors)
        admitted = _auto_admit(frame, tensors) if frame.auto else True
        if not admitted:
            frame.entries.append(None)
            return function(*tensors)
        entry = []
        mode = _StoreMode(entry)
        with torch.enable_grad(), mode:
            out = function(*_first_pass_leaves(tensors))
        out = tree_map_only(torch.Tensor, _detach, out)
        if mode.random:
            # Dropout: recompute so the replay draws the same.
            frame.entries.append(None)
            SAVED_ATTENTION_STATS["random"] += 1
        elif entry:
            if admitted is _HOST:
                # The device budget declined it: kept in pinned host memory if the GC's host cap fits it.
                moved = _offload_entry(entry, require_pinned = True)
                if not moved:
                    frame.entries.append(None)
                    SAVED_ATTENTION_STATS["declined_host"] += 1
                    _host_refused(tensors[0].device)
                    return out
                frame.host_bytes += moved
                if not frame.offload:
                    frame.offload = True
                    _register_offloaded(frame)
                SAVED_ATTENTION_STATS["stored_host"] += len(entry)
            elif frame.offload and not frame.auto:
                _offload_entry(entry)
            frame.entries.append(("kernel", entry))
            if frame.auto:
                _auto_keep(frame, entry)
            SAVED_ATTENTION_STATS["stored"] += len(entry)
        else:
            frame.entries.append(None)
            SAVED_ATTENTION_STATS["no_kernel"] += 1
        return out
    if not torch.is_grad_enabled():
        return function(*tensors)
    entry = _take_entry(frame)
    if not entry or entry[0] != "kernel":
        return function(*tensors)
    mode = _ReplayMode(entry[1])
    with mode:
        out = function(*tensors)
    left = sum(1 for e in entry[1] if e is not None)
    if left:
        SAVED_ATTENTION_STATS["unmatched"] += left
    return out


def _extent(t):
    lo = t.storage_offset()
    return lo, lo + 1 + sum((n - 1) * st for n, st in zip(t.shape, t.stride()) if n > 0)


def _same_view_of(t, leaf):
    if t.device != leaf.device or t.dtype != leaf.dtype or t.numel() == 0 or leaf.numel() == 0:
        return False
    if t.untyped_storage().data_ptr() != leaf.untyped_storage().data_ptr():
        return False
    lo, hi = _extent(t)
    leaf_lo, leaf_hi = _extent(leaf)
    return leaf_lo <= lo and hi <= leaf_hi


class _FunctionEntry:
    __slots__ = ("outputs", "leaves", "layouts", "replay", "spec", "kept_bytes")

    def __init__(self):
        self.outputs = None
        self.leaves = None
        self.layouts = None
        self.replay = None
        self.spec = None
        self.kept_bytes = 0


_TENSOR_SLOT = object()
_FUNCTION_SLACK_BYTES = 4 << 20


def _bytes(t):
    return t.numel() * t.element_size()


class _ReplayFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, entry, *inputs):
        ctx.set_materialize_grads(False)
        ctx.entry = entry
        ctx.save_for_backward(*inputs)
        # Detached: the kept graph must not join the outer graph.
        return tuple(o.detach() for o in entry.outputs)

    @staticmethod
    def backward(ctx, *grads):
        entry = ctx.entry
        ctx.entry = None
        replay_inputs = ctx.saved_tensors
        replay = []
        for (shape, stride, _, _), x in zip(entry.layouts, replay_inputs):
            if x.stride() != stride:
                # The kept graph addresses Q / K / V through the first pass's strides.
                y = torch.empty_strided(shape, stride, dtype = x.dtype, device = x.device)
                y.copy_(x)
                x = y
            replay.append(x.detach())
        entry.replay = replay
        differentiable = [leaf is not None and x.requires_grad for leaf, x in zip(entry.leaves, replay_inputs)]
        pairs = [(o, g) for o, g in zip(entry.outputs, grads) if g is not None and o.requires_grad]
        wanted = [leaf for leaf, d in zip(entry.leaves, differentiable) if d]
        if not pairs or not wanted:
            entry.replay = None
            entry.outputs = None
            return (None,) + tuple(None for _ in replay_inputs)
        found = torch.autograd.grad(
            [o for o, _ in pairs], wanted, [g for _, g in pairs], allow_unused = True,
        )
        entry.replay = None
        entry.outputs = None
        entry.leaves = None
        found = iter(found)
        input_grads = tuple(next(found) if d else None for d in differentiable)
        return (None,) + input_grads


@torch.compiler.disable
def saved_function_call(function, n_inputs, *args, **kwargs):
    """Keeps the first pass's autograd graph with Q / K / V (``args[:n_inputs]``) as placeholders;
    backward runs it on the replay's Q / K / V. For kernels the dispatcher cannot see (FlexAttention)."""
    frame = getattr(_TLS, "frame", None)
    if frame is None:
        return function(*args, **kwargs)
    inputs = args[:n_inputs]
    if not frame.replaying:
        if torch.is_grad_enabled() or not all(isinstance(x, torch.Tensor) for x in inputs):
            return function(*args, **kwargs)
        if frame.offload:
            # A kept graph cannot move to the host; keeping it would pin every layer's output on the device.
            frame.entries.append(None)
            SAVED_ATTENTION_STATS["not_offloaded"] += 1
            return function(*args, **kwargs)
        entry = _FunctionEntry()
        leaves = _first_pass_leaves(inputs)
        kept = []

        def pack(t):
            for i, leaf in enumerate(leaves):
                if _same_view_of(t, leaf):
                    return ("leaf", i, t.shape, t.stride(), t.storage_offset() - leaf.storage_offset())
            # Rejected graphs never backprop; self-saved output would hold itself via grad_fn.
            t = t.detach()
            kept.append(t)
            return t

        def unpack(p):
            if isinstance(p, tuple) and len(p) == 5 and p[0] == "leaf":
                _, i, shape, stride, offset = p
                base = entry.replay[i]
                return base.as_strided(shape, stride, base.storage_offset() + offset)
            return p

        flat_args = tree_flatten((args, kwargs))[0]
        before = _rng_state(flat_args)
        with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            out = function(*leaves, *args[n_inputs:], **kwargs)
        random = _rng_advanced(before, flat_args)
        flat, spec = tree_flatten(out)
        outputs = [o for o in flat if isinstance(o, torch.Tensor)]
        template = [_TENSOR_SLOT if isinstance(o, torch.Tensor) else o for o in flat]
        out_bytes = sum(_bytes(o) for o in outputs)
        seen = set()
        kept_bytes = 0
        for t in kept:
            key = (t.untyped_storage().data_ptr(), t.dtype)
            if key not in seen:
                seen.add(key)
                kept_bytes += t.untyped_storage().nbytes()
        detached = tree_map_only(torch.Tensor, _detach, out)
        if random:
            frame.entries.append(None)
            SAVED_ATTENTION_STATS["random"] += 1
            return detached
        # A graph holding expanded K / V or score matrices is not worth keeping.
        if not outputs or not any(o.requires_grad for o in outputs) or \
                kept_bytes > out_bytes + out_bytes // 4 + _FUNCTION_SLACK_BYTES:
            frame.entries.append(None)
            SAVED_ATTENTION_STATS["too_big" if outputs else "no_kernel"] += 1
            return detached
        entry.outputs = outputs
        entry.layouts = [(x.shape, x.stride(), x.dtype, x.device) for x in inputs]
        for i, (leaf, x) in enumerate(zip(leaves, inputs)):
            if leaf is x:
                leaves[i] = None
            else:
                # Leaf shares Q/K/V storage: a stand-in keeps autograd identity, not storage.
                leaf.data = torch.empty((), dtype = leaf.dtype, device = leaf.device).expand(leaf.shape)
        kept.clear()
        entry.leaves = leaves
        entry.spec = (template, spec)
        entry.kept_bytes = kept_bytes
        frame.entries.append(("function", entry))
        SAVED_ATTENTION_STATS["stored"] += 1
        return detached
    if not torch.is_grad_enabled():
        return function(*args, **kwargs)
    found = _take_entry(frame)
    if not found or found[0] != "function":
        return function(*args, **kwargs)
    entry = found[1]
    if len(inputs) != len(entry.layouts) or any(
        not isinstance(x, torch.Tensor) or x.shape != shape or x.dtype != dtype or x.device != device
        for x, (shape, _, dtype, device) in zip(inputs, entry.layouts)
    ):
        SAVED_ATTENTION_STATS["mismatch"] += 1
        return function(*args, **kwargs)
    SAVED_ATTENTION_STATS["reused"] += 1
    outputs = iter(_ReplayFunction.apply(entry, *inputs))
    flat = [next(outputs) if leaf is _TENSOR_SLOT else leaf for leaf in entry.spec[0]]
    return tree_unflatten(flat, entry.spec[1])


_PATCHED_MARK = "_unsloth_saved_attention"


def _in_unsloth_compiled_block():
    # Set in Unsloth's fullgraph=False compile; not in a user's compile (maybe fullgraph=True).
    flag = getattr(sys.modules.get("unsloth.models._block_compile"), "_IN_COMPILED_REGION", None)
    return bool(flag) and bool(flag[0])


def _strict_trace():
    # At trace time: strict (fullgraph=True, error_on_graph_break)? Unknown answers yes.
    try:
        from torch._dynamo.symbolic_convert import InstructionTranslator
        tx = InstructionTranslator.current_tx()
        return bool(getattr(tx, "one_graph", True) or getattr(tx, "error_on_graph_break", False))
    except Exception:
        return True


try:
    # Dynamo calls it while tracing and keeps the answer as a constant, so it costs no graph break.
    _strict_trace = torch._dynamo.assume_constant_result(_strict_trace)
except Exception:
    pass


def _strict_slot_impl(token, grad):
    # Adds an entry in the first pass and takes one in replay; entries match by call order.
    frame = getattr(_TLS, "frame", None)
    if frame is None:
        return
    if not frame.replaying:
        if not grad:
            frame.entries.append(None)
    elif grad:
        _take_entry(frame)


_SLOT_TOKEN = torch.zeros(())
try:
    # Opaque op kept by a declared mutation; orders one graph's slots; grad mode read at trace.
    @torch.library.custom_op("unsloth_zoo::saved_attention_strict_slot", mutates_args = ("token",))
    def _strict_slot(token: torch.Tensor, grad: bool) -> None:
        _strict_slot_impl(token, grad)
except Exception:
    _strict_slot = None


def saved_attention_skip_slot():
    """For a caller that keeps an attention call in a strict compile's graph inside a frame (no saving
    helper): accounts for the call's entry so the other pass lines up even if it runs eagerly."""
    if _strict_slot is not None and getattr(_TLS, "frame", None) is not None:
        _strict_slot(_SLOT_TOKEN, torch.is_grad_enabled())


def _stay_in_caller_graph():
    # Outside any frame stays in caller's graph (helpers are compiler-disabled); inside a frame only
    # a compile that may not graph break stays; other compiles break; both passes must take the same
    # route.
    if getattr(_TLS, "frame", None) is None:
        return True
    if not torch.compiler.is_compiling() or _in_unsloth_compiled_block():
        return False
    if not _strict_trace():
        return False
    saved_attention_skip_slot()
    return True


def _wrap_attention_interface(fn):
    if getattr(fn, _PATCHED_MARK, False):
        return fn
    import functools

    @functools.wraps(fn)
    def attention_forward(module, query, key, value, *args, **kwargs):
        if not getattr(module, "training", False) or _stay_in_caller_graph():
            return fn(module, query, key, value, *args, **kwargs)
        return saved_attention_call(
            lambda q, k, v: fn(module, q, k, v, *args, **kwargs), query, key, value,
        )

    setattr(attention_forward, _PATCHED_MARK, True)
    return attention_forward


def _wrap_flex_kernel(fn):
    if getattr(fn, _PATCHED_MARK, False):
        return fn
    import functools

    @functools.wraps(fn)
    def flex_kernel(query, key, value, *args, **kwargs):
        if not kwargs.get("training", True) or _stay_in_caller_graph():
            return fn(query, key, value, *args, **kwargs)
        return saved_function_call(fn, 3, query, key, value, *args, **kwargs)

    setattr(flex_kernel, _PATCHED_MARK, True)
    return flex_kernel


def patch_transformers_saved_attention():
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except Exception:
        return False
    for name in ("sdpa", "flash_attention_2", "flash_attention_3"):
        fn = ALL_ATTENTION_FUNCTIONS.get(name)
        if fn is not None:
            ALL_ATTENTION_FUNCTIONS[name] = _wrap_attention_interface(fn)
    try:
        import transformers.integrations.flex_attention as hf_flex
    except Exception:
        return True
    fn = getattr(hf_flex, "compile_friendly_flex_attention", None)
    if fn is not None:
        hf_flex.compile_friendly_flex_attention = _wrap_flex_kernel(fn)
    return True
