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

"""Layer-major gradient accumulation for block swap (offload_layers).

With gradient accumulation every micro-batch streams every swapped layer in again, once for the forward and once for
the backward recompute, so a GA = 4 step copies (or reads from disk) every layer 8 times. A layer-major window runs
all micro-batches of one optimizer step through a layer while it is on the card instead:

* forward: each micro-batch's own training step runs in a worker thread; the threads take turns (one runs at a time,
  in a fixed order), so every micro-batch passes decoder layer l before any passes layer l + 1. A layer runs without
  gradients there, and its input is kept, as gradient checkpointing keeps it.
* every layer output the model sees is a leaf; the loss part (final norm, head, loss, the trainer's own scaling and
  backward) runs per micro-batch, in order, and leaves its gradient on the last one (a loss on an intermediate
  hidden state on that one).
* backward: the layers are recomputed and backpropagated last to first, every micro-batch per layer, from the kept
  inputs and the gradients the loss part left on the leaves.

Each micro-batch keeps its own shapes, kernels and loss normalisation, and every weight gradient accumulates
micro-batch 0 first, as plain accumulation does, so losses and gradients are bitwise those of standard gradient
accumulation with per-layer checkpointing. Random draws (dropout, embedding noise) follow standard accumulation's
order too: each micro-batch runs on its own generator cursor, started where the previous micro-batch's standard step
ends (`rng_plan`, checked after the forward), and the recompute replays each layer's masks. The price is memory: every
micro-batch's layer inputs are held at once (gradient checkpointing holds one micro-batch's), see `boundary_bytes`.

Mixture-of-experts layers: the router logits transformers records for the load-balancing loss (5.x: into the
calling thread's output collector; 4.x: through capture wrappers assigned to `module.forward` per model call, kept
per thread for the length of a window) and tensors a layer returns after its hidden states become leaves of their
own where standard accumulation differentiates them, and each layer's recompute backpropagates them together with
its hidden states. Layers that carry several tensors from one layer to the next (DeepSeek-V4.1's hyper-connection
mix, returned beside the hidden states and passed to the next layer) or write tensors into a per-call state object
later layers read (its compressed KV) work the same way: each such tensor becomes a leaf where it leaves its layer,
later layers' recomputes accumulate its gradient, and its own layer's recompute backpropagates it with the hidden
states. Unsloth's MoE routing frames are replayed in the recompute as its checkpoint does. A decoder
buffer written in the forward (an expert bias updated from the routed load) is refused.

Anything outside the protocol (a layer called out of order or twice, hidden states changed or written in place between
layers, a layer input other than the hidden states that needs gradients (other than a tensor an earlier layer of the
window returned or wrote into per-call state), a mapping passed between layers (shared KV states), a checkpoint
around the layer call, forward hooks or wrappers added to a layer during the window, saved-tensor
hooks, a loss part writing a decoder weight's gradient) aborts the window before any decoder-layer gradient exists;
layers that share key / value states are refused up front. Where standard training runs a layer's forward under grad
mode (no reentrant checkpoint), a recompute whose hidden states differ in any bit from the window's forward rolls the
window back too. Every abort, and every error a window raises, puts back the gradients and RNG state it found and
releases the block swap's held blocks; after an abort the caller runs the step the standard way.
UNSLOTH_OFFLOAD_LAYER_MAJOR = 0 turns it off.

Data parallel: the caller passes `agree` (a MIN all-reduce over the ranks), runs the micro-batches on the module
inside DDP (no reduction in their backwards) and reduces the gradients once after a window. The ranks vote before the
first loss part and after the decoder backward, so they all keep their windows or all roll back.
"""

import functools
import os
from collections.abc import Mapping
import sys
import threading
import traceback
from contextlib import ExitStack, contextmanager, nullcontext

import torch
import torch.utils.checkpoint

__all__ = [
    "LayerMajorAbort",
    "LayerMajorProvider",
    "layer_major_mode",
    "layer_major_stats",
    "rng_advance",
    "rng_consumption",
    "rng_load",
    "rng_same",
    "rng_snapshot",
    "boundary_bytes",
    "run_layer_major",
    "stall_fraction",
    "swap_totals",
    "compile_epoch",
    "COMPILED_IN_WINDOW",
]

_STATS = {"windows": 0, "micro_batches": 0, "layer_calls": 0, "recomputes": 0, "aborts": 0, "rng_mismatches": 0,
          "last_abort": None}
_TLS = threading.local()
_CACHE_KWARGS = ("past_key_value", "past_key_values", "cache", "layer_past")


class LayerMajorAbort(BaseException):
    """Unwinds a micro-batch's worker (BaseException: trainer code catching Exception must not swallow it)."""


def layer_major_mode():
    """'off', 'on' (whenever eligible) or 'auto' (only where block swap measured copy stalls) from
    UNSLOTH_OFFLOAD_LAYER_MAJOR."""
    v = os.environ.get("UNSLOTH_OFFLOAD_LAYER_MAJOR", "auto").strip().lower()
    if v in ("0", "false", "off", "no"):
        return "off"
    if v in ("1", "true", "on", "yes", "force"):
        return "on"
    return "auto"


def layer_major_stats(reset = False):
    out = dict(_STATS)
    if reset:
        for k in _STATS:
            _STATS[k] = None if k == "last_abort" else 0
    return out


def swap_totals(swapper):
    """A BlockSwap's cumulative copy / stall / compute (and disk read wait) totals, without resetting its stats()
    window; None when it keeps none."""
    try:
        swapper._harvest()
        out = dict(swapper._tot)
    except Exception:
        return None
    tier = getattr(swapper, "_disk_tier", None)
    if tier is not None:
        try:
            out.update({k: v for k, v in tier.stats().items() if k.startswith("disk_")})
        except Exception:
            pass
    return out


def stall_fraction(before, after):
    """Share of the swapped layers' GPU time spent waiting for copies (or disk reads) between two swap_totals()."""
    if before is None or after is None:
        return None
    d = {k: after.get(k, 0) - before.get(k, 0) for k in after}
    stall = max(d.get("stall_ms", 0), d.get("disk_wait_ms", 0))
    busy = d.get("compute_ms", 0) + stall
    return stall / busy if busy > 0 else None


def boundary_bytes(num_tokens, hidden_size, num_layers, element_size = 2):
    """Device bytes a window holds for the layer inputs of micro-batches with `num_tokens` (rows x columns of
    each) tokens: every layer's input of every micro-batch, plus the last layer's output (the loss part's leaf)."""
    return sum(int(t) for t in num_tokens) * int(hidden_size) * (int(num_layers) + 1) * int(element_size)


class _ReplayAbort(Exception):
    """A decoder recompute that does not match its forward: the window rolls back."""


_DISAGREE = "another rank stopped its layer-major window"


class _Agreement:
    """Data-parallel votes on one window; `agree(ok, stage)` is a MIN all-reduce. Every rank votes "forward" (before
    any loss part's collectives); "backward" (if vote_before_backward) before the decoder backward, "commit" after it."""
    def __init__(self, agree, backward = False):
        self.agree = agree
        self.stages = ("forward", "backward", "commit") if backward else ("forward", "commit")
        self.next = 0
        self.stage = 0 if agree is not None else 2   # 0: forward vote due, 1: a later vote due, 2: done

    def due(self, name):
        return self.stage != 2 and self.stages[self.next] == name

    def vote(self, ok):
        if self.stage == 2:
            return ok and self.agree is None
        stage = self.stages[self.next]
        result = bool(self.agree(bool(ok), stage))
        self.next += 1
        self.stage = 2 if (self.next == len(self.stages) or not result) else 1
        return result

    def close(self):
        """A window that stops early: False for every vote still due."""
        while self.stage != 2:
            self.vote(False)


class LayerMajorProvider:
    """Hooks a weight-residency layout gives run_layer_major (all optional; this class is the no-op default).

    * begin() / finish(): before the first micro-batch / after the commit vote kept the window.
    * forward_end(l) / backward_end(l): after the last micro-batch's forward / backward of decoder layer l.
    * input_backward_end(m): after micro-batch m's backward into the input side (a trainable embedding).
    * rollback(): when the window is abandoned: put the layout back as begin() found it.
    * drain(): before the forward vote, on a rank that stops early (also when refused before begin()).
    * owns_hook(hook): whether a decoder forward (pre-)hook belongs to the layout (FSDP2's unshard / reshard hooks).
    """
    vote_before_backward = False
    strict_backward = False

    def begin(self):
        pass

    def forward_end(self, l):
        pass

    def backward_start(self):
        pass

    def backward_end(self, l):
        pass

    def input_backward_end(self, m):
        pass

    def finish(self):
        pass

    def rollback(self):
        pass

    def drain(self):
        pass

    def owns_hook(self, hook):
        return False


def _provider_call(provider, name, *args):
    if provider is None:
        return None
    fn = getattr(provider, name, None)
    return fn(*args) if fn is not None else None


def _saved_tensor_hooks_active():
    """Whether saved-tensor hooks (activation offloading, save_on_cpu) are active on this thread. Torch without the
    query: entering disable_saved_tensors_hooks raises while hooks are registered."""
    try:
        return torch._C._autograd._top_saved_tensors_default_hooks(False) is not None
    except (AttributeError, TypeError):
        pass
    try:
        with torch.autograd.graph.disable_saved_tensors_hooks("unsloth layer-major probe"):
            return False
    except RuntimeError:
        return True


def _is_cache(obj):
    """A mutable KV / state cache object (transformers Cache, Mamba cache_params and the like)."""
    if obj is None or isinstance(obj, (torch.Tensor, bool, int, float, str, tuple, list, dict)):
        return False
    cache_utils = sys.modules.get("transformers.cache_utils")
    base = getattr(cache_utils, "Cache", None)
    if isinstance(base, type) and isinstance(obj, base):
        return True
    return "Cache" in type(obj).__name__ or "cache" in type(obj).__name__


_RECORD_SKIP = ("hidden_states", "_hidden_states_layers")


def _capture_collector():
    """transformers 5.x: this thread's active output collector (key -> list), or None."""
    mod = sys.modules.get("transformers.utils.output_capturing")
    var = getattr(mod, "_active_collector", None)
    try:
        active = var.get() if var is not None else None
    except Exception:
        return None
    return active if isinstance(active, dict) else None


def _is_capture_hook(hook):
    """transformers 5.x output-capturing forward hook (it records only while a collector is active), or a
    per-call router recorder that records only its own thread's calls (Unsloth's gpt-oss model forward marks it
    `_unsloth_router_recorder = (thread id, list)`)."""
    if getattr(hook, "_unsloth_router_recorder", None) is not None:
        return True
    return getattr(hook, "__module__", None) == "transformers.utils.output_capturing" and \
        getattr(hook, "__name__", None) == "output_capturing_hook"


def _code_mentions(code, name, depth = 0):
    if name in code.co_names or name in code.co_varnames or name in code.co_freevars or name in code.co_cellvars:
        return True
    return depth < 4 and any(_code_mentions(c, name, depth + 1) for c in code.co_consts if hasattr(c, "co_names"))


def _forward_swapping_capture():
    """transformers 4.x check_model_inputs: records outputs by assigning a capture wrapper to `module.forward` per
    model call (and assigning the original back afterwards)."""
    gen = sys.modules.get("transformers.utils.generic")
    fn = getattr(gen, "check_model_inputs", None)
    code = getattr(fn, "__code__", None)
    return code is not None and "transformers.utils.output_capturing" not in sys.modules and \
        _code_mentions(code, "monkey_patched_layers")


def _closure(fn):
    code, cells = getattr(fn, "__code__", None), getattr(fn, "__closure__", None)
    if code is None or not cells:
        return {}
    out = {}
    for name, cell in zip(code.co_freevars, cells):
        try:
            out[name] = cell.cell_contents
        except ValueError:
            pass
    return out


def _recording_on(model, key):
    """Whether the model's config asks transformers to record `key` (output_router_logits and the like)."""
    config = getattr(model, "config", None)
    configs = [config]
    get = getattr(config, "get_text_config", None)
    if callable(get):
        try:
            configs.append(get())
        except Exception:
            pass
    return any(bool(getattr(c, f"output_{key}", False)) for c in configs if c is not None)


def _recorder_targets(model, layers):
    """Module classes inside the decoder layers that transformers' output recorders (_can_record_outputs) target,
    for the keys the model's config records (router logits when output_router_logits is on). Keys a caller asks
    for per call are not known here: a forward swapped for them during a window aborts it (output recorders)."""
    specs = []
    for module in ([model] if model is not None else []) + list(layers):
        for m in module.modules():
            flags = getattr(type(m), "_can_record_outputs", None)
            if isinstance(flags, dict):
                for key, value in flags.items():
                    if _recording_on(model, key):
                        specs.extend(value if isinstance(value, list) else [value])
    classes = set()
    for layer in layers:
        for m in layer.modules():
            for spec in specs:
                target = spec if isinstance(spec, type) else getattr(spec, "target_class", None)
                name = spec if isinstance(spec, str) else getattr(spec, "class_name", None)
                if (isinstance(target, type) and isinstance(m, target)) or \
                        (isinstance(name, str) and type(m).__name__.endswith(name)):
                    classes.add(type(m))
    return classes


def _capture_wrapper_vars(fn):
    """The closure of a transformers 4.x capture wrapper (check_model_inputs' make_capture_wrapper), or None."""
    cv = _closure(fn)
    sink = cv.get("collected_outputs")
    if isinstance(sink, dict) and "key" in cv and "index" in cv and "orig_forward" in cv:
        return cv
    return None


# Windows carry router losses (recorded router logits, per-turn capture wrappers): the trainer checks this.
MOE_ROUTER_LOSSES = True
_MIRROR_KEYS = ("_unsloth_eager_value", "_unsloth_eager_single", "_unsloth_eager_unordered")
_MIRROR = [None]   # (collector variable, its mirror state when the window started); one window per process


def _collector_var():
    """transformers 5.x's output collector, when Unsloth mirrors it for compiled code (temporary_patches/misc.py:
    compiled hooks read `_unsloth_eager_value` while `_unsloth_eager_single`)."""
    var = getattr(sys.modules.get("transformers.utils.output_capturing"), "_active_collector", None)
    return var if var is not None and getattr(type(var), "_unsloth_eager_mirror", False) else None


@contextmanager
def _collector_mirror_scope():
    """The mirror state the window found, put back after it: with several micro-batches' model calls active at
    once (and their collectors reset out of order) the mirror would otherwise read as multi-threaded / unordered
    from then on, and compiled code would take another path than in standard training."""
    var = _collector_var()
    if var is None:
        _MIRROR[0] = None
    else:
        # Every mirror attribute (the active-set list by its contents), the thread-local depth object aside.
        keys = set(_MIRROR_KEYS) | {k for k in var.__dict__ if k.startswith("_unsloth_eager") and k != "_unsloth_eager_tls"}
        saved = {k: var.__dict__.get(k, _MISSING) for k in keys}
        if isinstance(saved.get("_unsloth_eager_active"), list):
            saved["_unsloth_eager_active"] = (saved["_unsloth_eager_active"], list(saved["_unsloth_eager_active"]))
        _MIRROR[0] = (var, saved)
    if var is not None:
        # A micro-batch's model call sets / resets its collector during its turn: the mirror follows that one
        # (single-threaded, in order), as it does in standard training, instead of seeing every worker's at once.
        cls = type(var)

        def _set(value, _cls = cls, _var = var):
            token = _cls.set(_var, value)
            _mirror_pin()
            return token

        def _reset(token, _cls = cls, _var = var):
            result = _cls.reset(_var, token)
            _mirror_pin()
            return result
        var.__dict__["set"], var.__dict__["reset"] = _set, _reset
    try:
        yield
    finally:
        if var is not None:
            var.__dict__.pop("set", None)
            var.__dict__.pop("reset", None)
        _mirror_settle()
        _MIRROR[0] = None


def _mirror_pin():
    """Before a decoder layer call in a worker: the mirror reads this micro-batch's collector, single-threaded, as
    it does in standard training while that micro-batch's model call is the only one active."""
    if _MIRROR[0] is None:
        return
    var = _MIRROR[0][0]
    try:
        active = var.context_var.get()
    except Exception:
        return
    var.__dict__["_unsloth_eager_value"] = active
    var.__dict__["_unsloth_eager_single"] = True


def _mirror_settle():
    if _MIRROR[0] is None:
        return
    var, saved = _MIRROR[0]
    for k, v in saved.items():
        if v is _MISSING:
            var.__dict__.pop(k, None)
        elif k == "_unsloth_eager_active" and isinstance(v, tuple):
            v[0][:] = v[1]
            var.__dict__[k] = v[0]
        else:
            var.__dict__[k] = v


_MODULE_INTERNALS = frozenset(vars(torch.nn.Module())) | {"forward"}
_CALL_STATE = [None]   # the running window's _CallState (one window per process)


def _tensor_bearing(value, depth = 0):
    if isinstance(value, torch.Tensor):
        return True
    if depth < 2 and isinstance(value, (tuple, list)):
        return any(_tensor_bearing(v, depth + 1) for v in value)
    if depth < 2 and isinstance(value, dict):
        return any(_tensor_bearing(v, depth + 1) for v in value.values())
    return False


class _CallState:
    """Per-call caches decoder modules keep as plain instance attributes (Unsloth's `_unsloth_varlen`: a model
    call's packed-sequence boundaries, set on every linear-attention mixer at the call's start and left in place
    for its checkpoint recompute). In standard accumulation each micro-batch's layers and recompute read that
    micro-batch's values; in a window the micro-batches' model calls interleave. So such an attribute (one that a
    micro-batch writes with tensors in it) is per-micro-batch state: written values are kept per micro-batch and
    swapped in with its turn, loaded before its decoder backward, the last micro-batch's left after a window (as
    standard accumulation leaves them), the window-start values put back on any rollback. Plain counters and flags
    (no tensors) stay shared, as they are in standard accumulation."""
    def __init__(self, layers):
        seen, self.modules = set(), []
        for layer in layers:
            for mod in layer.modules():
                if id(mod) not in seen:
                    seen.add(id(mod))
                    self.modules.append(mod)
        self.start = [{k: v for k, v in mod.__dict__.items() if k not in _MODULE_INTERNALS} for mod in self.modules]
        self.views, self.keys = {}, set()

    def _value(self, m, k):
        view = self.views.get(m)
        if view is not None and k in view:
            return view[k]
        return self.start[k[0]].get(k[1], _MISSING)

    def record(self, m):
        """What micro-batch m wrote during its turn (its view was live)."""
        for i, mod in enumerate(self.modules):
            d = mod.__dict__
            for key, value in d.items():
                if key in _MODULE_INTERNALS:
                    continue
                k = (i, key)
                expect = self._value(m, k)
                if value is not expect and (k in self.keys or _tensor_bearing(value) or _tensor_bearing(expect)):
                    self.keys.add(k)
                    self.views.setdefault(m, {})[k] = value
        for i, key in [k for k in self.keys if k[1] not in self.modules[k[0]].__dict__]:
            if self._value(m, (i, key)) is not _MISSING:
                self.views.setdefault(m, {})[(i, key)] = _MISSING

    def load(self, m):
        """Micro-batch m's view (None: the window-start values)."""
        for i, key in self.keys:
            value = self.start[i].get(key, _MISSING) if m is None else self._value(m, (i, key))
            d = self.modules[i].__dict__
            if value is _MISSING:
                d.pop(key, None)
            else:
                d[key] = value


def _unwrapped_forward(mod):
    """A module's instance forward without transformers 4.x capture wrappers (None for none, or for the bound
    class forward check_model_inputs assigns back after a call)."""
    fn = mod.__dict__.get("forward")
    for _ in range(8):
        cv = _capture_wrapper_vars(fn) if fn is not None else None
        if cv is None:
            break
        fn = cv["orig_forward"]
    if getattr(fn, "__self__", None) is mod and getattr(fn, "__func__", None) is getattr(type(mod), "forward", None):
        return None
    return fn


_NO_COMPILE_MESSAGE = "torch.compile stance is 'fail_on_recompile'"


def _recompile_limit(error):
    """A compile the window may not do (recompile limits, or a new graph under the window's no-compile stance):
    the window rolls back and the caller's standard step compiles it."""
    if isinstance(error, RuntimeError) and _NO_COMPILE_MESSAGE in str(error):
        return True
    exc = sys.modules.get("torch._dynamo.exc")
    kinds = tuple(cls for name in ("FailOnRecompileLimitHit", "RecompileLimitExceeded", "CacheLimitExceeded")
                  if isinstance(cls := getattr(exc, name, None), type))
    return bool(kinds) and isinstance(error, kinds)


def _first_line(error):
    """Which function would have compiled: its name only (no source paths, guard values or tensor data in the
    trainer's log)."""
    import re
    found = re.search(r"function name: '([A-Za-z_][A-Za-z0-9_.<>]*)'", str(error))
    return f"cache miss in {found.group(1)}" if found else "cache miss"


def _no_compiles():
    """Dynamo may not compile inside a window: a new graph there would be built in the window's call order (and
    stay cached after a rollback), so standard accumulation could later run other kernels than in a run without
    windows. Under torch's 'fail_on_recompile' stance a cache miss raises instead of compiling (torch >= 2.6);
    compile_epoch() is the backstop for compiles the stance does not cover (a lazily compiled backward)."""
    compiler = getattr(torch, "compiler", None)
    set_stance = getattr(compiler, "set_stance", None)
    if set_stance is None or "torch._dynamo" not in sys.modules:
        return nullcontext()
    # A stance the caller set stays: under force_eager standard accumulation runs eager (a warm compiled graph must
    # not run in the window), and fail_on_recompile is already this.
    active = getattr(getattr(sys.modules.get("torch._dynamo.eval_frame"), "_stance", None), "stance", "default")
    if active != "default":
        return nullcontext()
    try:
        return set_stance("fail_on_recompile")
    except Exception:
        return nullcontext()


def _compiles_unguarded():
    """torch without set_stance (< 2.6) once anything has been compiled: a window could compile in its own order."""
    if getattr(getattr(torch, "compiler", None), "set_stance", None) is not None:
        return False
    epoch = compile_epoch()
    return epoch is not None and any(v for _, v in epoch)


def _all_rng_state():
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None
    return torch.get_rng_state(), cuda


def _set_all_rng_state(state):
    cpu, cuda = state
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


# ---- generator states in standard order ----
# Standard accumulation draws every random number of micro-batch 0 (its embedding noise, every layer's dropout, its
# head), then all of micro-batch 1's, and so on; the window interleaves the micro-batches per layer. Each micro-batch
# therefore runs on its own generator cursor (loaded when its worker gets the turn, saved when it passes it), starting
# where standard accumulation would start it: micro-batch m starts where micro-batch m - 1 ends. A micro-batch's draws
# depend only on its own computation, so the caller passes how many each one takes (rng_plan, learned from standard
# steps); the window checks that every micro-batch ended exactly where the next one started.

_MT_N, _MT_M = 624, 397
# CPU generator state (CPUGeneratorImplState): seed u64, left i32, seeded i32, next u64, 624 x u64 MT19937 words, then
# the cached normal samples, which a draw count cannot carry.
_CPU_STATE_BYTES = 5056
_CPU_WORDS = 24
_CPU_TAIL = _CPU_WORDS + 8 * _MT_N
# Most MT19937 twists rng_consumption walks before calling CPU consumption uncountable (~1.6e8 draws).
_MT_MAX_TWISTS = 1 << 18


def _mt_twist(words):
    """One MT19937 state regeneration (ATen's mt19937::next_state) of 624 uint32 words."""
    import numpy as np
    old = words
    new = np.empty_like(old)
    upper, lower, matrix = np.uint32(0x80000000), np.uint32(0x7fffffff), np.uint32(0x9908b0df)

    def mix(u, v):
        return (((u & upper) | (v & lower)) >> np.uint32(1)) ^ np.where(v & np.uint32(1), matrix, np.uint32(0))

    k = _MT_N - _MT_M   # 227
    new[:k] = old[_MT_M:] ^ mix(old[:k], old[1:k + 1])
    new[k:2 * k] = new[:k] ^ mix(old[k:2 * k], old[k + 1:2 * k + 1])
    new[2 * k:_MT_N - 1] = new[k:_MT_N - 1 - k] ^ mix(old[2 * k:_MT_N - 1], old[2 * k + 1:_MT_N])
    new[_MT_N - 1] = new[_MT_M - 1] ^ mix(old[_MT_N - 1:], new[:1])[0]
    return new


def _cpu_parse(state):
    """(header without left / next, next normalised, words, tail) of a CPU generator state."""
    import numpy as np
    import struct
    if len(state) != _CPU_STATE_BYTES:
        return None
    seed, left, seeded, nxt = struct.unpack_from("<QiiQ", state, 0)
    if left + nxt != _MT_N + 1:
        if not (left == 1 and nxt == 0):
            return None
        nxt = _MT_N   # freshly seeded: the next draw regenerates, exactly as after 624 draws
    words = np.frombuffer(state, dtype = "<u8", count = _MT_N, offset = _CPU_WORDS).astype(np.uint32)
    return (seed, seeded), nxt, words, bytes(state[_CPU_TAIL:])


def _cpu_build(head, nxt, words, tail):
    import struct
    seed, seeded = head
    return (struct.pack("<QiiQ", seed, _MT_N + 1 - nxt, seeded, nxt) + words.astype("<u8").tobytes() + tail)


def _cpu_same(a, b):
    if a == b:
        return True
    pa, pb = _cpu_parse(a), _cpu_parse(b)
    if pa is None or pb is None:
        return False
    return pa[0] == pb[0] and pa[1] == pb[1] and pa[3] == pb[3] and bool((pa[2] == pb[2]).all())


def _rng_devices():
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return list(range(torch.cuda.device_count()))
    return []


def rng_snapshot(devices = None):
    """The CPU generator's state and the default CUDA generators' (all initialised devices, or `devices`), as bytes."""
    devices = _rng_devices() if devices is None else [torch.device(d).index if not isinstance(d, int) else d
                                                       for d in devices]
    cuda = tuple((d, bytes(torch.cuda.default_generators[d].get_state().numpy().tobytes())) for d in devices)
    return bytes(torch.get_rng_state().numpy().tobytes()), cuda


def rng_load(snapshot):
    cpu, cuda = snapshot
    torch.set_rng_state(torch.frombuffer(bytearray(cpu), dtype = torch.uint8))
    for d, state in cuda:
        torch.cuda.default_generators[d].set_state(torch.frombuffer(bytearray(state), dtype = torch.uint8))


def _cuda_split(state):
    import struct
    seed, offset = struct.unpack_from("<QQ", state, 0)
    return seed, offset


def rng_same(a, b):
    """Whether two snapshots are the same generator positions (a freshly seeded CPU state equals one 624 draws on)."""
    if not _cpu_same(a[0], b[0]):
        return False
    # The same CUDA devices, each at the same position: a device only one snapshot has is not "the same".
    return dict(a[1]) == dict(b[1])


def rng_consumption(before, after):
    """What a stretch of work drew between two snapshots: (CPU 32-bit draw count, ((device, Philox offset delta),
    ...)), or None when it cannot be replayed by count (a reseed, the CPU's cached normal samples changed, or more
    than _MT_MAX_TWISTS regenerations)."""
    if before[0] == after[0]:
        count = 0
    else:
        pa, pb = _cpu_parse(before[0]), _cpu_parse(after[0])
        if pa is None or pb is None or pa[0] != pb[0] or pa[3] != pb[3]:
            return None
        words, twists = pa[2], 0
        while not (words == pb[2]).all():
            twists += 1
            if twists > _MT_MAX_TWISTS:
                return None
            words = _mt_twist(words)
        count = twists * _MT_N + pb[1] - pa[1]
        if count < 0:
            return None
    deltas, other = [], dict(after[1])
    if set(other) != {d for d, _ in before[1]}:
        return None   # a CUDA generator only one snapshot has (initialised in between): no countable delta
    for d, state in before[1]:
        (s0, o0), (s1, o1) = _cuda_split(state), _cuda_split(other[d])
        if s0 != s1 or o1 < o0 or len(state) != len(other[d]):
            return None
        if o1 != o0:
            deltas.append((d, o1 - o0))
    return count, tuple(deltas)


ZERO_CONSUMPTION = (0, ())


def rng_advance(snapshot, consumption):
    """`snapshot` moved on by `consumption` (see rng_consumption)."""
    import struct
    cpu, cuda = snapshot
    count, deltas = consumption
    if count:
        p = _cpu_parse(cpu)
        if p is None:
            raise ValueError("unrecognised CPU generator state")
        head, nxt, words, tail = p
        total = nxt + int(count)
        twists = (total - 1) // _MT_N
        for _ in range(twists):
            words = _mt_twist(words)
        cpu = _cpu_build(head, total - twists * _MT_N, words, tail)
    if deltas:
        delta = dict(deltas)
        out = []
        for d, state in cuda:
            if delta.get(d):
                seed, offset = _cuda_split(state)
                state = struct.pack("<QQ", seed, offset + int(delta[d])) + state[16:]
            out.append((d, state))
        cuda = tuple(out)
    return cpu, cuda


# torch.compile state is a hidden input of a step: Dynamo specialises a graph on the first shapes and grad mode it
# sees and recompiles (with dynamic shapes) on the next ones, so the window's order of first calls (every micro-batch's
# no-grad forward before any recompute) can pick other graphs, and other kernels, than standard accumulation's for the
# same call. A window therefore must not compile anything: the caller runs windows only once a standard step compiled
# nothing, and a window that compiled rolls back.
COMPILED_IN_WINDOW = "torch.compile built new graphs inside the window"


def compile_epoch():
    """A value that changes whenever Dynamo / AOTAutograd / Inductor compiles something in this process (None when
    torch._dynamo was never imported): (counter name, count) pairs."""
    utils = sys.modules.get("torch._dynamo.utils")
    counters = getattr(utils, "counters", None)
    if counters is None:
        return None
    try:
        inductor = counters.get("inductor", {})
        # Graphs, not frames: Dynamo also counts frames it looks at and leaves alone (no tensors, skipped files).
        return (("graphs", counters.get("stats", {}).get("unique_graphs", 0)),
                ("aot_autograd", sum(counters.get("aot_autograd", {}).values())),
                ("inductor_graphs", sum(v for k, v in inductor.items() if str(k).startswith("fxgraph_cache"))))
    except Exception:
        return (("unknown", 0),)


def _epoch_change(before, after):
    if before is None or after is None:
        return "torch._dynamo imported"
    b = dict(before)
    return ", ".join(f"{k} +{v - b.get(k, 0)}" for k, v in after if v != b.get(k, 0))


def _autocast_state():
    state = []
    devices = ("cuda", "cpu") if torch.cuda.is_available() else ("cpu",)
    for dev in devices:
        try:
            state.append((dev, torch.is_autocast_enabled(dev), torch.get_autocast_dtype(dev)))
        except (TypeError, RuntimeError, AttributeError):
            pass
    return tuple(state), torch.is_autocast_cache_enabled()


def _autocast(state):
    devices, cache = state
    stack = ExitStack()
    for dev, enabled, dtype in devices:
        stack.enter_context(torch.autocast(device_type = dev, enabled = enabled, dtype = dtype,
                                           cache_enabled = cache))
    return stack


def _rng_state(devices):
    """CPU generator state and those of the CUDA devices a layer call runs on (its parameters' and its input's):
    the recompute must draw the same dropout masks."""
    return torch.get_rng_state(), [(d, torch.cuda.get_rng_state(d)) for d in devices]


@contextmanager
def _replay_rng(state):
    cpu, devices = state
    with torch.random.fork_rng(devices = [d for d, _ in devices], enabled = True):
        torch.set_rng_state(cpu)
        for d, dev_state in devices:
            torch.cuda.set_rng_state(dev_state, d)
        yield


@contextmanager
def _checkpointing_off(layer):
    """The window is the checkpoint: the layer's own checkpoint wrapper must pass the call straight through."""
    value = getattr(layer, "gradient_checkpointing", False)
    if not value:
        yield
        return
    # The flag can be a class property (Unsloth's skip-aware flag keeps its value under another instance key and has
    # no deleter), so restore whatever instance keys the assignment wrote instead of deleting the attribute.
    state = layer.__dict__
    before = dict(state)
    layer.gradient_checkpointing = False
    written = {k: (k in before, before.get(k)) for k, v in state.items() if k not in before or before[k] is not v}
    try:
        yield
    finally:
        if written:
            for k, (had, old) in written.items():
                if had:
                    state[k] = old
                else:
                    state.pop(k, None)
        else:
            # A setter that keeps the value outside the instance dict: assign the old value back through it.
            layer.gradient_checkpointing = value


def _uncached(layer, kwargs):
    """What a checkpointing layer wrapper does to the call's kwargs before it checkpoints (transformers clears the
    cache: the backward replay would update it twice)."""
    if not (getattr(layer, "gradient_checkpointing", False) and layer.training):
        return kwargs
    if kwargs.get("use_cache"):
        kwargs["use_cache"] = False
    if not getattr(layer, "_can_checkpoint_with_cache", False):
        for k in _CACHE_KWARGS:
            if kwargs.get(k) is not None:
                kwargs[k] = None
    return kwargs


def _hidden(args, kwargs):
    if args and isinstance(args[0], torch.Tensor):
        return args[0], 0
    h = kwargs.get("hidden_states")
    if isinstance(h, torch.Tensor):
        return h, "hidden_states"
    return None, None


def _with_hidden(args, kwargs, where, x):
    if where == 0:
        return (x,) + tuple(args[1:]), kwargs
    kwargs = dict(kwargs)
    kwargs[where] = x
    return tuple(args), kwargs


def _needs_grad(obj, depth = 0, skip = ()):
    """Whether `obj` holds a tensor that needs gradients (other than those whose ids are in `skip`)."""
    if isinstance(obj, torch.Tensor):
        return obj.requires_grad and id(obj) not in skip
    if depth < 3 and isinstance(obj, (tuple, list)):
        return any(_needs_grad(o, depth + 1, skip) for o in obj)
    if depth < 3 and isinstance(obj, Mapping):
        return any(_needs_grad(o, depth + 1, skip) for o in obj.values())
    return False


def _shared_state(obj, depth = 0, empties = None):
    """A non-empty mapping or list among a decoder layer's inputs: mutable per-call state one layer can write and a
    later one read. The window's no-grad forward would hand the later layer detached tensors. Tuples (position
    embeddings) are looked into. Empty ones are collected into `empties`: the call must leave them empty. Plain dicts
    and UserDicts passed directly (Gemma 4's KV-sharing mapping) are handled by _SharedMappings instead."""
    if isinstance(obj, (Mapping, list)):
        if len(obj) or empties is None:
            return True
        empties.append(obj)
        return False
    if depth < 3 and isinstance(obj, tuple):
        return any(_shared_state(o, depth + 1, empties) for o in obj)
    return False


class _RecordingDict(dict):
    """A copy of a layer's mapping argument that records reads of keys an earlier decoder layer wrote."""
    def __init__(self, items, written, bad):
        super().__init__(items)
        self._written, self._bad = written, bad

    def _read(self, key):
        if key in self._written:
            self._bad.append(key)

    def __getitem__(self, key):
        self._read(key)
        return super().__getitem__(key)

    def get(self, key, default = None):
        self._read(key)
        return super().get(key, default)

    def __contains__(self, key):
        self._read(key)
        return super().__contains__(key)

    def _read_all(self):
        if self._written:
            self._bad.extend(self._written)

    def __iter__(self):
        self._read_all()
        return super().__iter__()

    def keys(self):
        self._read_all()
        return super().keys()

    def values(self):
        self._read_all()
        return super().values()

    def items(self):
        self._read_all()
        return super().items()

    def setdefault(self, key, default = None):
        self._read(key)
        return super().setdefault(key, default)

    def pop(self, key, *default):
        self._read(key)
        return super().pop(key, *default)

    def popitem(self):
        self._read_all()
        return super().popitem()

    def copy(self):
        self._read_all()
        return dict(super().items())

    def __or__(self, other):
        self._read_all()
        return dict(super().items()) | other

    def __reduce__(self):
        self._read_all()
        return dict, (dict(super().items()),)


class _SharedMappings:
    """Mappings passed directly to every decoder layer (Gemma 4's KV-sharing mapping, which a layer writes even when
    no layer reads it back). Each call gets a recording copy; what the call writes is copied into the real mapping
    after it. A layer reading a key another layer of the window wrote would get the no-grad forward's tensors where
    standard training passes ones with gradients: that aborts (KV consumers are also refused up front)."""
    def __init__(self):
        self.written = {}     # id(real mapping) -> keys written during the window
        self.originals = {}   # id(real mapping) -> (mapping, its contents before the window's first write)
        self.published = []   # leaves standing for values written under grad mode (see commit)
        self.published_ids = set()

    @staticmethod
    def accepted(obj):
        from collections import UserDict
        return type(obj) is dict or isinstance(obj, UserDict)

    def wrap(self, obj, bad):
        """(proxy to pass, real store, the proxy's store, keys written so far)."""
        from collections import UserDict
        written = self.written.setdefault(id(obj), set())
        if isinstance(obj, UserDict):
            proxy = type(obj).__new__(type(obj))
            proxy.__dict__.update(obj.__dict__)
            proxy.data = _RecordingDict(obj.data, written, bad)
            return proxy, obj.data, proxy.data, written
        proxy = _RecordingDict(obj, written, bad)
        return proxy, obj, proxy, written

    def commit(self, real, copy, written):
        """Copy the call's writes into the real store, in the order the call made them; False when the call deleted
        a key. A value written under grad mode (graph-carrying) is published as a fresh leaf: in standard training
        it carries that graph, so a later reader (a loss, or a layer reading it past the recording copy) would get
        gradients the window cannot give it in standard order. Such a leaf receiving a gradient rolls the window
        back (used_published)."""
        if any(not dict.__contains__(copy, k) for k in list(dict.keys(real))):
            return False
        for k in list(dict.keys(copy)):
            v = dict.__getitem__(copy, k)
            if k not in real or real[k] is not v:
                if id(real) not in self.originals:
                    self.originals[id(real)] = (real, dict(dict.items(real)))
                real[k] = self._publish(v)
                written.add(k)
        return True

    def _publish(self, value, depth = 0):
        if isinstance(value, torch.Tensor):
            if not value.requires_grad:
                return value
            leaf = value.detach().requires_grad_(True)
            self.published.append(leaf)
            self.published_ids.add(id(leaf))
            return leaf
        if depth < 3 and type(value) in (tuple, list):
            return type(value)(self._publish(v, depth + 1) for v in value)
        return value

    def used_published(self):
        return any(leaf.grad is not None for leaf in self.published)

    def restore(self):
        """Put every real mapping the window wrote back to its contents before the window."""
        for real, before in self.originals.values():
            dict.clear(real)
            dict.update(real, before)
        self.originals.clear()


def _grad_observable(obj, allowed, limit = 4096):
    """Whether a gradient flowing into `obj` (tensors, also inside tuples / lists / mappings) reaches any leaf other
    than those in `allowed` (ids): a trainable parameter, or any other tensor whose .grad standard training fills.
    Gemma 4's per-layer inputs under LoRA are computed from frozen weights and the input embeddings, so they reach
    only the micro-batch's first decoder input (the leaf enable_input_require_grads marks), which the window
    backpropagates itself. Too large a graph to walk counts as observable."""
    pending, nodes, seen = [obj], [], {}
    while pending:
        o = pending.pop()
        if isinstance(o, torch.Tensor):
            if o.requires_grad:
                if o.grad_fn is None:
                    if id(o) not in allowed:
                        return True
                else:
                    nodes.append(o.grad_fn)
        elif isinstance(o, (tuple, list)):
            pending.extend(o)
        elif isinstance(o, Mapping):
            pending.extend(o.values())
    while nodes:
        node = nodes.pop()
        if node is None or id(node) in seen:
            continue
        seen[id(node)] = node   # holds the wrapper: a freed one's id could be reused by an unvisited node
        if len(seen) > limit:
            return True
        variable = getattr(node, "variable", None)
        if isinstance(variable, torch.Tensor) and id(variable) not in allowed:
            return True
        nodes.extend(fn for fn, _ in getattr(node, "next_functions", ()))
    return False


def _detach_tensors(obj, depth = 0, skip = ()):
    if isinstance(obj, torch.Tensor):
        return obj.detach() if obj.requires_grad and id(obj) not in skip else obj
    if depth < 3 and type(obj) in (tuple, list):
        return type(obj)(_detach_tensors(o, depth + 1, skip) for o in obj)
    return obj


def _state_object(obj):
    """A per-call state object every decoder layer gets (DeepSeek-V4.1's group state: compressed KV a source layer
    writes and later layers read): not a mapping, list or cache, but read and written through items / update /
    clear / copy, the protocol the model's own checkpoint replay uses."""
    if isinstance(obj, (torch.Tensor, Mapping, tuple, list, str, bytes)) or obj is None or _is_cache(obj):
        return False
    return all(callable(getattr(obj, name, None)) for name in ("items", "update", "clear", "copy"))


def _tensors(*objs):
    """The tensors in `objs`, also inside tuples / lists / mappings (three levels)."""
    pending = [(o, 0) for o in objs]
    while pending:
        o, depth = pending.pop()
        if isinstance(o, torch.Tensor):
            yield o
        elif depth < 4 and isinstance(o, (tuple, list)):
            pending.extend((v, depth + 1) for v in o)
        elif depth < 4 and isinstance(o, Mapping):
            pending.extend((v, depth + 1) for v in o.values())


def _set_state(obj, items):
    obj.clear()
    obj.update(items)


def _contains_cache(values):
    """A live cache anywhere in the call's arguments, nested in tuples / lists / mappings too."""
    pending, seen = list(values), set()
    while pending:
        value = pending.pop()
        if _is_cache(value):
            return True
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, Mapping):
            pending.extend(value.values())
        elif isinstance(value, (tuple, list)):
            pending.extend(value)
    return False


def _output_metadata(out):
    """The container type and the plain values after the hidden states (floats by their bytes: -0.0 and NaN)."""
    import struct

    values = tuple(out[1:]) if type(out) in (tuple, list) else ()
    return type(out), tuple((torch.Tensor, tuple(v.shape), v.dtype, v.device) if isinstance(v, torch.Tensor) else
                            (type(v), struct.pack("!d", v) if type(v) is float else v) for v in values)


def _stock_checkpoint(fn):
    """torch's own checkpoint function, by provenance (the module it was defined in), not by the current value of
    torch.utils.checkpoint.checkpoint, which an integration can rebind to a wrapper: the function body must come
    from torch.utils.checkpoint, and an outer wrapper may only be torch's own dynamo-disable decorator."""
    ck = torch.utils.checkpoint
    body = getattr(fn, "__wrapped__", fn)
    code = getattr(body, "__code__", None)
    if code is None or getattr(body, "__globals__", None) is not vars(ck) or code.co_name != "checkpoint":
        return False
    if fn is body:
        return True
    outer = getattr(fn, "__globals__", {}) or {}
    return outer.get("__name__") == "torch._compile" and getattr(fn, "__wrapped__", None) is body


def _unsloth_non_reentrant(fn):
    """Unsloth's process-wide non-reentrant checkpoint (unsloth/models/non_reentrant_checkpoint.py, installed when
    the MoE router loss is on): torch's checkpoint with use_reentrant forced False, optionally inside saved-tensor
    hooks that copy the checkpoint's inputs to the host and back unchanged."""
    return getattr(fn, "__module__", None) == "unsloth.models.non_reentrant_checkpoint" and \
        getattr(fn, "__qualname__", None) == "non_reentrant_checkpoint.<locals>._nonre_checkpoint" and \
        _stock_checkpoint(getattr(fn, "_unsloth_original", None))


def _compiled_layers(layers):
    """A decoder layer whose forward runs compiled (Unsloth's block compile, torch.compile)."""
    optimized = getattr(getattr(torch, "_dynamo", None), "OptimizedModule", None)
    for layer in layers:
        forward = getattr(type(layer), "forward", None)
        # By the code's file: the block compile wrapper copies the original forward's __module__ (functools.wraps).
        code = getattr(forward, "__code__", None)
        if (getattr(forward, "__module__", "") or "").startswith("unsloth.models._block_compile") or \
                os.path.basename(getattr(code, "co_filename", "") or "") == "_block_compile.py":
            return True
        for m in layer.modules():
            if getattr(m, "_compiled_call_impl", None) is not None or (optimized is not None and isinstance(m, optimized)):
                return True
    return False


def _kv_shared_layers(layers):
    """Decoder layers that reuse another layer's key / value states (Gemma 4 is_kv_shared_layer)."""
    for layer in layers:
        for module in layer.modules():
            if getattr(module, "is_kv_shared_layer", False) is True:
                return True
    return False


_CKPT_SHIMS = ("unsloth_checkpoint", "unsloth_gradient_checkpoint", "unsloth_offloaded_gradient_checkpoint")


def _unsloth_checkpoint_function():
    """Unsloth's smart gradient checkpointing is patched in: torch's reentrant checkpoint and unsloth_checkpoint
    both run UnslothCheckpointFunction (offloaded inputs, MoE routing frames)."""
    return getattr(torch.utils.checkpoint.CheckpointFunction, "__name__", "") == "UnslothCheckpointFunction"


@contextmanager
def _unsloth_frames(layer, x, swapper = None, calls = None, last = False):
    """Around the window's no-grad forward of a layer whose checkpoint is Unsloth's (a shim, or torch's reentrant
    checkpoint once Unsloth's CheckpointFunction is patched in). Yields [refusal reason or None, routing frame,
    (scope, saved-attention frame) or None, whether a shim, store dtype or None]:
    standard training gives that checkpoint a MoE routing frame its recompute replays (the window keeps one per
    layer and micro-batch)."""
    state = [None, None, None, False, None]
    gc = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    fn = getattr(layer, "_gradient_checkpointing_func", None)
    for _ in range(4):
        attrs = getattr(fn, "__dict__", None) or {}
        if isinstance(fn, functools.partial):
            fn = fn.func
        elif swapper is not None and attrs.get("_unsloth_block_swap") is swapper and \
                attrs.get("_unsloth_block_swap_wrapper") is fn:
            fn = fn.__wrapped__   # block swap's own residency wrapper, as _checkpoint_mode resolves it
        else:
            break
    shim = gc is not None and any(fn is getattr(gc, name, None) for name in _CKPT_SHIMS)
    state[3] = shim
    if gc is None or not (shim or _unsloth_checkpoint_function()):
        yield state
        return
    store = getattr(gc, "_offload_store_dtype", None)
    # Every path but unsloth_gradient_checkpoint (which keeps the input as is) runs UnslothCheckpointFunction.
    exact = shim and fn is getattr(gc, "unsloth_gradient_checkpoint", None)
    refused = "Unsloth's checkpoint stores float32 layer inputs in bfloat16 for the recompute"
    if not exact and calls is not None and x.requires_grad:
        # Unsloth numbers only calls whose input needs grad, and keeps the last of them exact.
        calls["n"] += 1
        rounding = getattr(gc, "_offload_rounding", None)
        if rounding is None:
            state[0] = refused
        else:
            state[4], problem = rounding(x, calls["n"])
            if problem is None and store is not None and store(x) != x.dtype:
                if (calls["n"] == getattr(gc, "LAST_GC_INDEX", None)) != bool(last):
                    problem = "Unsloth's checkpoint numbers the decoder layers differently from the window"
            if problem is None and last and calls["rounded"] and calls["n"] != getattr(gc, "LAST_GC_INDEX", None):
                problem = "Unsloth's checkpoint numbers the decoder layers differently from the window"
            if problem is not None:
                state[0] = f"{refused} ({problem})"
            calls["rounded"] = calls["rounded"] or state[4] is not None
        if state[0] is not None:
            yield state
            return
    elif not exact and store is not None and store(x) != x.dtype:
        state[0] = refused
        yield state
        return
    with ExitStack() as stack:
        scope, new_frame = getattr(gc, "_checkpoint_routing_scope", None), getattr(gc, "_new_checkpoint_routing_frame", None)
        frame = new_frame((x,)) if scope is not None and new_frame is not None else None
        if frame is not None:
            state[1] = frame
            stack.enter_context(scope(frame, False))
        saved = sys.modules.get("unsloth_zoo.saved_attention")
        new_attention = getattr(saved, "new_saved_attention_frame", None)
        attention_scope = getattr(saved, "saved_attention_scope", None)
        if not exact and new_attention is not None and attention_scope is not None:
            # UnslothCheckpointFunction keeps the forward's attention outputs (UNSLOTH_GC_SAVE_ATTENTION, or its
            # automatic mode at long sequences) for its recompute: the window keeps them the same way, one frame
            # per layer and micro-batch, replayed by that recompute.
            attention = new_attention((x,))
            if attention is not None:
                state[2] = (attention_scope, attention)
                stack.enter_context(attention_scope(attention, False))
        yield state


def _checkpoint_mode(layer, swapper = None, training = None, call = None):
    """(no_grad_forward, problem) for the layer's own checkpoint wrapper, which the window bypasses. Only these
    function objects (identity, not names: functools.wraps copies those) are known: torch's checkpoint (current or
    the pristine one Unsloth keeps; what Unsloth's own layers carry), optionally a functools.partial binding nothing
    but use_reentrant, the checkpoint wrapper this block swap installed around it, and Unsloth's checkpoint shims
    (reentrant; their MoE routing and saved-attention frames are handled per call). Anything else is refused. no_grad_forward: standard training runs the
    layer's forward without gradients (reentrant: use_reentrant True or unset, which torch resolves to True), so the
    window's no-grad forward and grad-mode recompute are exactly standard accumulation's, also where the two differ
    in the last bit (a compiled block's inference and training graphs)."""
    training = getattr(layer, "training", False) if training is None else training
    if not (getattr(layer, "gradient_checkpointing", False) and training):
        return False, None
    forced = getattr(call[0], "_unsloth_non_reentrant_call", None) if call is not None else None
    if callable(forced) and forced(*call[1:]):
        # The layer class's own __call__ runs this call through a non-reentrant checkpoint whatever the layer's
        # checkpoint function is (DeepSeek-V4.1's group-state replay): a grad-mode forward, as torch's own.
        return False, None
    fn, reentrant = getattr(layer, "_gradient_checkpointing_func", None), None
    shims = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    shim_fns = {id(f) for f in (getattr(shims, name, None) for name in _CKPT_SHIMS) if f is not None}
    for _ in range(4):
        if fn is None:
            break
        if isinstance(fn, functools.partial):
            if reentrant is not None or fn.args or set(fn.keywords) - {"use_reentrant"}:
                return False, "a decoder layer's checkpoint has custom options (context_fn and the like)"
            reentrant = fn.keywords.get("use_reentrant")
            fn = fn.func
            continue
        if id(fn) in shim_fns:
            # Reentrant whatever use_reentrant says: a no-grad forward, then a grad-mode recompute from the kept
            # (or offloaded and reloaded) input. Their routing / saved-attention frames: _unsloth_frames.
            return True, None
        if _stock_checkpoint(fn):
            return reentrant is None or reentrant is True, None
        if _unsloth_non_reentrant(fn):
            return False, None   # grad-mode forward, recompute in backward: values checked like torch's own
        attrs = getattr(fn, "__dict__", None) or {}
        if swapper is not None and attrs.get("_unsloth_block_swap") is swapper and \
                attrs.get("_unsloth_block_swap_wrapper") is fn and reentrant is None:
            fn = fn.__wrapped__   # block swap's own residency wrapper around the layer's checkpoint
            continue
        break
    return False, "a decoder layer's checkpoint wrapper is not one the window can reproduce"


def _operator_modes_active():
    """TorchFunctionMode / TorchDispatchMode on this thread: thread-local, so workers would run without them."""
    for probe in (getattr(torch._C, "_len_torch_function_stack", None),
                  getattr(torch._C, "_len_torch_dispatch_stack", None),
                  getattr(getattr(torch, "_ops", None), "_len_torch_dispatch_stack_pre_dispatch", None)):
        try:
            if probe is not None and probe():
                return True
        except Exception:
            return True
    return False


_INT_VIEW = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _differs(a, b):
    """Device-side flag: whether two tensors of the same shape and dtype differ in any bit (NaN-safe)."""
    view = _INT_VIEW.get(a.element_size())
    a, b = a.detach().contiguous(), b.detach().contiguous()
    if view is None or a.dtype.is_complex:
        return a.ne(b).any()
    return a.view(view).ne(b.view(view)).any()


def _split_output(out):
    """(hidden, rebuild, extras) for a layer output that is the hidden states or a plain tuple / list led by them.
    extras: positions of further tensors in it (router logits a layer returns), which the window turns into leaves
    of their own; rebuild(h, {position: leaf}) puts them back in."""
    if isinstance(out, torch.Tensor):
        return out, lambda h, replace = None: h, ()
    if type(out) in (tuple, list) and out and isinstance(out[0], torch.Tensor):
        # Values nested in containers (a dict of auxiliary losses) computed without gradients would silently lose
        # their gradient: only tensors and plain metadata may follow the hidden states.
        if any(type(o) not in (type(None), bool, int, float, str) and not isinstance(o, torch.Tensor) for o in out[1:]):
            return None, None, ()
        kind, items = type(out), tuple(out)
        extras = tuple(i for i in range(1, len(items)) if isinstance(items[i], torch.Tensor))

        def rebuild(h, replace = None):
            new = list(items)
            new[0] = h
            for i, v in (replace or {}).items():
                new[i] = v
            return kind(new)
        return items[0], rebuild, extras
    return None, None, ()


class _Window:
    def __init__(self, layers, n, swapper, device, streams, provider = None):
        self.layers = list(layers)
        self.provider = provider
        self.L = len(self.layers)
        self.n = n
        self.index = {id(m): i for i, m in enumerate(self.layers)}
        self.swapper = swapper
        self.device = device
        self.streams = streams
        self.input_hooks = []
        self.cv = threading.Condition()
        self.turn = 0
        self.alive = [True] * n
        self.next_layer = [0] * n
        self.last_out = [None] * n
        self.last_version = [None] * n
        self.h0 = [None] * n
        self.saved = [[None] * n for _ in range(self.L)]
        self.gc_calls = [{"n": 0, "rounded": False} for _ in range(n)]
        self.rounded = [[None] * n for _ in range(self.L)]
        self.attention = [[None] * n for _ in range(self.L)]   # (scope, saved-attention frame) per call
        self.routing = [[None] * n for _ in range(self.L)]     # Unsloth MoE routing frame per call, replayed
        # Auxiliary outputs per call (router logits a recorder captured or the layer returned), as leaves:
        # {"records": [(collector #, key, ordinal, leaf)], "recorders": [None (5.x collector) or
        # [(module, key, index)] (4.x capture wrappers)], "extras": [(position, leaf)]}.
        self.aux = [[None] * n for _ in range(self.L)]
        # Layers run through their own non-reentrant checkpoint: the forward's graph (it keeps no activations, only the
        # checkpoint's recompute), backpropagated as standard accumulation does: (hidden output, {id(leaf): output}).
        self.graphs = [[None] * n for _ in range(self.L)]
        # transformers 4.x capture: the recorded modules whose instance `forward` each micro-batch's model call swaps;
        # the window swaps them per turn (exactly one worker runs at a time), see _swap_forwards.
        self.swap_modules, self.swap_ids, self.swap_state = [], set(), [None] * n
        self.call_state = None   # _CallState: per-call caches the micro-batches keep on decoder modules
        # Every layer's output as the model sees it: a leaf, so a loss on intermediate hidden states (and the
        # loss part on the last one) leaves its gradient there for the backward.
        self.outs = [[None] * n for _ in range(self.L)]
        self.results = [None] * n
        self.error = None
        self.abort_reason = None
        self.held = set()
        self.signatures = [self._call_signature(l) for l in range(self.L)]
        self.layer_devices = [{p.device for p in layer.parameters() if p.is_cuda} for layer in self.layers]
        # Layers whose standard forward runs under grad mode: the window's no-grad forward must match its recompute.
        self.check_values = [False] * self.L
        # Layers whose standard forward is a non-reentrant checkpoint: the window's forward and recompute go through
        # that checkpoint too (its own recompute then runs inside the backward, as in standard training).
        self.through_checkpoint = [False] * self.L
        self.in_backward = False
        self.input_used = [False] * n
        # Generator cursors in standard order (set by _execute_window): start[m] where micro-batch m starts, cursor[m]
        # where it is now (saved when its worker passes the turn), end[m] where it finished.
        self.rng_start = self.rng_cursor = self.rng_end = None
        self.mappings = _SharedMappings()
        # Tensors a layer returned beside its hidden states or wrote into a per-call state object, as leaves, per
        # micro-batch: {id(leaf): (layer, leaf)}. A later layer may take them as inputs that need gradients (carried
        # state): its recompute accumulates their gradient, which their own layer's recompute backpropagates.
        self.carried = [{} for _ in range(n)]
        self.consumed = [{} for _ in range(n)]   # those a later layer took: a loss part may not also use them
        self.states = [[None] * n for _ in range(self.L)]   # [(state object, its items before the call)] per call
        self.state_originals = {}   # id(state object) -> (object, items before the window's first call)

    def restore_states(self):
        """Put every per-call state object the window wrote back to its contents before the window."""
        for obj, items in self.state_originals.values():
            _set_state(obj, items)
        self.state_originals.clear()

    def _call_signature(self, l):
        """Forward hooks and instance-level forwards in layer l (and the global hooks): what a per-call output
        recorder changes."""
        from torch.nn.modules import module as nn_module
        sig = [len(getattr(nn_module, "_global_forward_hooks", ())), len(getattr(nn_module, "_global_forward_pre_hooks", ()))]
        for mod in self.layers[l].modules():
            # transformers 5.x installs its output-capture hooks on the first call that records (inside a window
            # too); they record per thread, so they are not counted.
            hooks = sum(not _is_capture_hook(h) for h in mod._forward_hooks.values())
            # A swapped-per-turn module's capture wrappers belong to the micro-batch whose turn it is.
            forward = _unwrapped_forward(mod) if id(mod) in self.swap_ids else mod.__dict__.get("forward")
            sig += (hooks, len(mod._forward_pre_hooks), id(forward))
        return tuple(sig)

    # ---- turn taking: exactly one worker runs at a time, in micro-batch order ----
    def _wait_turn(self, m):
        with self.cv:
            while self.turn != m and self.abort_reason is None:
                self.cv.wait()
            if self.abort_reason is not None:
                raise LayerMajorAbort(self.abort_reason)
        _mirror_pin()   # this micro-batch's collector, as while its model call is the only one active
        if self.rng_cursor is not None:
            # This micro-batch's draws continue where its own last ran, not where the previous worker stopped.
            rng_load(self.rng_cursor[m])

    def _next_alive(self, m):
        for k in range(1, self.n + 1):
            j = (m + k) % self.n
            if self.alive[j]:
                return j
        return None

    def _swap_forwards(self, out_m, in_m):
        """Keep the outgoing micro-batch's instance forwards of the recorded modules (its capture wrappers) and put
        the incoming one's back: each micro-batch's model call sees only its own, as in standard training."""
        if self.call_state is not None:
            self.call_state.record(out_m)
            if in_m is not None and in_m != out_m:
                self.call_state.load(in_m)
        if not self.swap_modules or in_m is None or in_m == out_m:
            return
        self.swap_state[out_m] = [mod.__dict__.get("forward", _MISSING) for mod in self.swap_modules]
        state = self.swap_state[in_m] or self.swap_originals
        for mod, value in zip(self.swap_modules, state):
            if value is _MISSING:
                mod.__dict__.pop("forward", None)
            else:
                mod.__dict__["forward"] = value

    def _pass_turn(self, m):
        if self.rng_cursor is not None:
            self.rng_cursor[m] = rng_snapshot(self.rng_devices)
        with self.cv:
            nxt = self._next_alive(m)
            self._swap_forwards(m, nxt)
            self.turn = nxt
            self.cv.notify_all()

    def _abort(self, reason):
        with self.cv:
            if self.abort_reason is None:
                self.abort_reason = reason
            self.cv.notify_all()
        raise LayerMajorAbort(reason)

    # ---- the decoder layer call inside a worker ----
    def layer_call(self, layer, orig_call, args, kwargs):
        m = _TLS.micro
        l = self.index.get(id(layer))
        if l is None:
            # Another model's layer of the same class (a reference model): not part of the window.
            return orig_call(layer, *args, **kwargs)
        if l != self.next_layer[m]:
            self._abort(f"micro-batch {m} called decoder layer {l} where layer {self.next_layer[m]} was due")
        if not torch.is_grad_enabled():
            self._abort("a decoder layer ran with gradients off (a checkpoint around the layer call)")
        h, where = _hidden(args, kwargs)
        if h is None:
            self._abort("a decoder layer call without a hidden_states tensor")
        if l > 0 and (h is not self.last_out[m] or h._version != self.last_version[m]):
            self._abort("the hidden states changed between two decoder layers")
        if where == 0:
            others = (args[1:], kwargs)
        else:
            others = (args, {k: v for k, v in kwargs.items() if k != where})
        # Per-call state objects (DeepSeek-V4.1's group state), each once, with their contents before the call.
        states = {}
        for v in (*others[0], *others[1].values()):
            if _state_object(v):
                states.setdefault(id(v), (v, dict(v.items())))
        states = list(states.values())
        for obj, items in states:
            self.state_originals.setdefault(id(obj), (obj, items))
        # Leaves the window published into a shared mapping (see _SharedMappings.commit) are its own: a gradient
        # reaching one rolls the window back. Leaves an earlier layer of this micro-batch returned or wrote into
        # per-call state are carried state: their gradient is accumulated and backpropagated by their own layer.
        carried = self.carried[m]
        own = self.mappings.published_ids | set(carried)
        if _needs_grad(tuple(items for _, items in states), skip = own):
            self._abort("a per-call state object passed to the decoder layers holds a tensor from outside the "
                        "window that needs gradients")
        if _needs_grad(others, skip = own):
            first = h if l == 0 else self.h0[m]
            if first is None or not first.is_leaf or isinstance(first, torch.nn.Parameter) or \
                    _grad_observable(others, {id(first)} | own):
                self._abort("a decoder layer input other than the hidden states needs gradients that reach a "
                            "trained weight (such as Gemma 4's per-layer inputs with a trainable projection)")
            # Their gradient reaches nothing but this micro-batch's first decoder input, a leaf (frozen per-layer
            # embeddings under LoRA): passed without one, so the recompute does not backpropagate into the input
            # side once per layer; that leaf's own .grad is the only value that differs, and nothing trains it.
            if where == 0:
                args = (args[0],) + _detach_tensors(tuple(args[1:]), skip = set(carried))
            else:
                args = _detach_tensors(tuple(args), skip = set(carried))
            kwargs = {k: (v if k == where else _detach_tensors(v, skip = set(carried))) for k, v in kwargs.items()}
            others = (args[1:], {k: v for k, v in kwargs.items() if k != where}) if where == 0 else \
                (args, {k: v for k, v in kwargs.items() if k != where})
        # Plain dicts / UserDicts passed directly: recording copies (_SharedMappings); anything else that is a
        # non-empty mapping or list (or one inside a tuple) aborts.
        shared, bad = [], []
        if where == 0:
            args = (args[0],) + tuple(self._share(a, shared, bad) for a in args[1:])
        else:
            args = tuple(self._share(a, shared, bad) for a in args)
        kwargs = {k: (v if k == where else self._share(v, shared, bad)) for k, v in kwargs.items()}
        empties = []
        plain = [v for v in (*(args[1:] if where == 0 else args), *(v for k, v in kwargs.items() if k != where))
                 if not any(v is entry[0] for entry in shared)]
        if _shared_state(tuple(plain), empties = empties):
            self._abort("a decoder layer input is a mapping or list (state shared between layers, such as shared KV)")
        if _operator_modes_active():
            self._abort("a TorchFunctionMode / TorchDispatchMode is active inside the micro-batch")
        if _saved_tensor_hooks_active():
            # Entered inside the micro-batch (a callback): the window's decoder replay would bypass them.
            self._abort("saved-tensor hooks are active inside the micro-batch")
        if self._call_signature(l) != self.signatures[l]:
            # Per-call output recorders (transformers' output_hidden_states / output_attentions capture wrappers,
            # hooks) would collect every interleaved micro-batch's outputs.
            self._abort("a decoder layer's forward or hooks changed during the window (output recorders)")
        if l == 0 and h.requires_grad:
            self.h0[m] = h
            # The input-side graph is traversed once, after the layers: a loss part that backpropagates into it
            # directly (a loss on the embedding output) would consume it first.
            self.input_hooks.append(h.register_hook(functools.partial(self._input_grad, m)))
        # Same requires_grad as the input a reentrant checkpoint passes its no-grad forward (compiled guards).
        x = h.detach().requires_grad_(h.requires_grad)
        if _contains_cache((*others[0], *others[1].values())):
            # A live KV / state cache, positional or under any keyword (deprecated aliases included), checked on
            # the call as made: the recompute would update it a second time.
            self._abort("a decoder layer call with a live KV cache")
        no_grad_forward, problem = _checkpoint_mode(layer, self.swapper, call = (orig_call, args, kwargs))
        if problem is not None:
            self._abort(problem)
        if no_grad_forward and (where != 0 or not h.requires_grad):
            # A reentrant checkpoint only produces gradients from a positional input that needs them: without
            # one, standard training gets no decoder gradient at all here.
            self._abort("a reentrant checkpoint without a positional hidden state that needs gradients")
        self.check_values[l] = self.check_values[l] or not no_grad_forward
        kwargs = _uncached(layer, dict(kwargs))
        args2, kwargs2 = _with_hidden(args, kwargs, where, x)
        devices = self.layer_devices[l] | ({x.device} if x.is_cuda else set())
        self.saved[l][m] = (args2, kwargs2, where, _autocast_state(), _rng_state(sorted(devices, key = str)))
        if states:
            self.states[l][m] = states
        if m == 0 and self.swapper is not None:
            self.swapper.hold(l)
            self.held.add(l)
        collectors = self._collectors(layer)
        before = [_record_counts(c) for c, _ in collectors]
        with ExitStack() as forward:
            # Entered inside the stack: a context that fails to enter leaves none of the earlier ones behind.
            if no_grad_forward:
                # Standard training runs this forward without gradients (reentrant checkpoint): so does the window.
                forward.enter_context(torch.no_grad())
                forward.enter_context(_checkpointing_off(layer))
                frames = forward.enter_context(_unsloth_frames(layer, x, self.swapper, calls = self.gc_calls[m],
                                                               last = l == self.L - 1))
            else:
                # Standard training runs it under grad mode (non-reentrant checkpoint, or none): the window runs the
                # very same call, through the layer's own checkpoint, so compiled blocks run the same training graph.
                forward.enter_context(torch.enable_grad())
                frames = [None, None, None, False, None]
                self.through_checkpoint[l] = bool(getattr(layer, "gradient_checkpointing", False) and layer.training)
            if frames[0] is not None:
                self._abort(frames[0])
            _mirror_pin()
            with _no_compiles():
                out = orig_call(layer, *args2, **kwargs2)
        if any(len(c) for c in empties):
            for c in empties:
                c.clear()   # they were empty: the standard retry must find them so
            self._abort("a decoder layer wrote into a mapping or list passed to every layer (shared KV states)")
        if bad:
            self._abort("a decoder layer read a mapping entry another decoder layer wrote (shared KV states)")
        for _, real, copy, written in shared:
            if not self.mappings.commit(real, copy, written):
                self._abort("a decoder layer removed entries from a mapping passed to every layer")
        written = []
        for si, (obj, before) in enumerate(states):
            now = dict(obj.items())
            if any(k not in now for k in before):
                self._abort("a decoder layer removed entries from a per-call state object passed to every layer")
            for k, v in now.items():
                if before.get(k, _MISSING) is v:
                    continue
                if no_grad_forward:
                    # Its recompute would write the state again in the backward, where standard training's does.
                    self._abort("a decoder layer wrote into a per-call state object under a reentrant checkpoint")
                if isinstance(v, torch.Tensor) and v.requires_grad:
                    # A later layer reads it: a leaf of its own, as a tensor the layer returns.
                    leaf = v.detach().requires_grad_(True)
                    obj.update({k: leaf})
                    written.append((si, k, leaf, v))
        if frames[4] is not None:
            # Recompute from the rounded input, as standard training does.
            self.saved[l][m] = _with_hidden(args2, kwargs2, where, x.detach().to(frames[4])) + self.saved[l][m][2:]
            self.rounded[l][m] = x.dtype
        if frames[1] is not None and frames[1].entries:
            # Standard training's Unsloth checkpoint replays this routing in its recompute; so does the window's.
            self.routing[l][m] = frames[1]
        self.attention[l][m] = frames[2]
        out_h, rebuild, extras = _split_output(out)
        if out_h is None:
            self._abort("a decoder layer output that is not the hidden states (or a tuple led by them)")
        self.saved[l][m] += (_output_metadata(out),)
        keep_graph = self.through_checkpoint[l] and out_h.grad_fn is not None
        replace = self._aux_leaves(l, m, collectors, before, out, extras, x,
                                   grads = not no_grad_forward, shim = frames[3], keep_graph = keep_graph,
                                   layer = layer, args = (args2, kwargs2))
        if written:
            aux = self.aux[l][m]
            if aux is None:
                aux = self.aux[l][m] = {"records": [], "recorders": [], "extras": [], "originals": {}}
            aux["states"] = [(si, k, leaf) for si, k, leaf, _ in written]
            if keep_graph:
                aux["originals"].update({id(leaf): v for _, _, leaf, v in written if v.grad_fn is not None})
        for leaf in (*replace.values(), *(leaf for _, _, leaf, _ in written)):
            carried[id(leaf)] = (l, leaf)
        for t in _tensors((args2, kwargs2), tuple(items for _, items in states)):
            if id(t) in carried and carried[id(t)][1] is t:
                self.consumed[m][id(t)] = t
        if keep_graph:
            aux = self.aux[l][m]
            self.graphs[l][m] = (out_h, dict(aux["originals"]) if aux is not None else {})
        if l in self.held and m == self.n - 1:
            self.held.discard(l)
            self.swapper.unhold(l)
        if m == self.n - 1 and self.provider is not None:
            self.provider.forward_end(l)
        if l == self.L - 1 and m == self.n - 1 and self.agreement.stage == 0:
            # Vote before any loss part issues its own collectives.
            if not self.agreement.vote(self.abort_reason is None):
                self._abort(_DISAGREE)
        _STATS["layer_calls"] += 1
        self.next_layer[m] = l + 1
        # The output tensor itself becomes the leaf (it has no graph): anything that kept a reference to it inside
        # the call (transformers' hidden-state capture) then holds the leaf, and a loss on it reaches the layers.
        leaf = out_h.requires_grad_(True) if out_h is not x and out_h.is_leaf else out_h.detach().requires_grad_(True)
        self.outs[l][m] = leaf
        out = rebuild(leaf, replace)
        self.last_out[m], self.last_version[m] = leaf, leaf._version
        # Let the other micro-batches through this layer; after the last layer the loss parts run in order.
        self._pass_turn(m)
        self._wait_turn(m)
        return out

    def _share(self, value, shared, bad):
        if not _SharedMappings.accepted(value):
            return value
        entry = self.mappings.wrap(value, bad)
        shared.append(entry)
        return entry[0]

    def _collectors(self, layer):
        """[(collector, recorders)] recording this thread's micro-batch: transformers 5.x's active collector
        (recorders None: its hooks record whenever it is active), and transformers 4.x capture wrappers this
        micro-batch's model call assigned to modules of `layer` (recorders [(module, key, index)])."""
        out = []
        active = _capture_collector()
        if active is not None:
            out.append((active, None))
        me = threading.get_ident()
        for mod in layer.modules():
            for hook in mod._forward_hooks.values():
                rec = getattr(hook, "_unsloth_router_recorder", None)
                if rec is not None and rec[0] == me and isinstance(rec[1], list):
                    # One sink per model call; its entries are this layer's recorded router outputs.
                    out.append(({"router_logits": rec[1]}, [(mod, "router_logits", "hook")]))
        if self.swap_ids:
            found = {}
            for mod in layer.modules():
                if id(mod) not in self.swap_ids:
                    continue
                # check_model_inputs stacks one capture wrapper per recorded key on the instance forward.
                fn = mod.__dict__.get("forward")
                for _ in range(8):
                    cv = _capture_wrapper_vars(fn) if fn is not None else None
                    if cv is None:
                        break
                    found.setdefault(id(cv["collected_outputs"]), (cv["collected_outputs"], []))[1].append(
                        (mod, cv["key"], cv["index"]))
                    fn = cv["orig_forward"]
            out.extend(found.values())
        return out

    def _aux_leaves(self, l, m, collectors, before, out, extras, x, grads, shim, keep_graph = False, layer = None,
                    args = None):
        """Turn this call's auxiliary outputs into leaves (in place, so every holder sees the leaf) where standard
        accumulation differentiates them, and remember them for the recompute. Recorded outputs (router logits,
        attentions) are differentiable in standard training only when its forward runs under grad mode (`grads`):
        a reentrant checkpoint records them without gradients. Tensors the layer returns after the hidden states
        get gradients through any checkpoint. Returns {position: leaf} for the rebuilt output."""
        records, recorders, replace, made, originals = [], [], {}, {}, {}
        # Tensors that existed before the call (weights, buffers, inputs): turning one into a leaf in place would
        # change it outside the window (a frozen weight would start to require gradients).
        existing = {id(x)}
        if layer is not None:
            existing.update(id(t) for t in (*layer.parameters(), *layer.buffers()))
        pending = [args] if args is not None else []
        while pending:
            o = pending.pop()
            if isinstance(o, torch.Tensor):
                existing.add(id(o))
            elif isinstance(o, (tuple, list)):
                pending.extend(o)
            elif isinstance(o, Mapping):
                pending.extend(o.values())

        def leafify(t):
            if id(t) in made:
                return made[id(t)]
            if t is x or (t.requires_grad and t.is_leaf):
                self._abort("a decoder layer recorded an auxiliary output that already needs gradients (it aliases "
                            "an input)")
            # A grad-mode forward's output has a graph, and a tensor from before the call must stay as it is: a
            # detached leaf replaces it where it was recorded. Fresh no-grad outputs become the leaf in place.
            fresh = t.is_leaf and id(t) not in existing
            made[id(t)] = t.requires_grad_(True) if fresh else t.detach().requires_grad_(True)
            if keep_graph and made[id(t)] is not t and t.grad_fn is not None:
                originals[id(made[id(t)])] = t
            return made[id(t)]

        for ci, ((sink, recs), counts) in enumerate(zip(collectors, before)):
            recorders.append(recs)
            for key, now in _record_counts(sink).items():
                start = counts.get(key, 0)
                for j, t in enumerate(tuple(sink[key])[start:now]):
                    # Under grad mode a recorded tensor without gradients (computed from frozen inputs) has none in
                    # standard training either: it stays as recorded.
                    if grads and isinstance(t, torch.Tensor) and t.is_floating_point() and t.requires_grad:
                        leaf = leafify(t)
                        if leaf is not t:
                            if isinstance(sink[key], list):
                                sink[key][start + j] = leaf
                            else:   # transformers 4.x keeps tuples
                                sink[key] = sink[key][:start + j] + (leaf,) + sink[key][start + j + 1:]
                        records.append((ci, key, j, leaf))
        if extras:
            if shim:
                self._abort("a decoder layer returns tensors besides the hidden states under Unsloth's checkpoint "
                            "shim, whose backward differentiates only the hidden states")
            for i in extras:
                t = out[i]
                if not isinstance(t, torch.Tensor) or not t.is_floating_point():
                    continue
                if grads and not t.requires_grad:
                    continue   # frozen under grad mode: no gradient in standard training either
                if id(t) in made:
                    replace[i] = made[id(t)]
                    continue
                fresh = t.is_leaf and not t.requires_grad and id(t) not in existing
                replace[i] = t.requires_grad_(True) if fresh else t.detach().requires_grad_(True)
                made[id(t)] = replace[i]
                if keep_graph and replace[i] is not t and t.grad_fn is not None:
                    originals[id(replace[i])] = t
        if records or replace:
            self.aux[l][m] = {"records": records, "recorders": recorders,
                              "extras": list(replace.items()), "originals": originals}
        return replace

    @contextmanager
    def _capture(self, aux):
        """Record a recompute's auxiliary outputs the way its forward's were: a private transformers 5.x collector
        on this thread, or (4.x) a capture wrapper per recorded module, kept for this thread only."""
        records = aux["records"] if aux is not None else ()
        if not records:
            yield None
            return
        keys = {}
        for ci, key, _, _ in records:
            keys.setdefault(ci, set()).add(key)
        sinks = {ci: {k: [] for k in ks} for ci, ks in keys.items()}
        installed = []
        token, var = None, None
        try:
            for ci, recs in enumerate(aux["recorders"]):
                if ci not in sinks:
                    continue
                if recs is None:
                    var = getattr(sys.modules.get("transformers.utils.output_capturing"), "_active_collector", None)
                    token = var.set(sinks[ci])
                    continue
                for mod, key, index in recs:
                    if key not in sinks[ci]:
                        continue
                    if index == "hook":
                        sink, owner = sinks[ci][key], threading.get_ident()

                        def record(module, args, output, sink = sink, owner = owner):
                            if threading.get_ident() == owner:
                                sink.append(output[0] if isinstance(output, tuple) else output)
                        handle = mod.register_forward_hook(record)
                        installed.append((None, handle))
                        continue
                    # The decoder backward runs alone: the recompute's own capture wrapper on the instance.
                    before = mod.__dict__.get("forward", _MISSING)
                    mod.__dict__["forward"] = _capture_wrapper(mod.forward, sinks[ci][key], index)
                    installed.append((before, mod))
            yield sinks
        finally:
            for before, mod in reversed(installed):
                if before is None:
                    mod.remove()   # a temporary hook handle
                elif before is _MISSING:
                    mod.__dict__.pop("forward", None)
                else:
                    mod.__dict__["forward"] = before
            if var is not None:
                var.reset(token)

    def _input_grad(self, m, grad):
        if not self.in_backward:
            self.input_used[m] = True

    def _worker(self, m, fn):
        _TLS.window, _TLS.micro = self, m
        try:
            self._wait_turn(m)
            with ExitStack() as stack:
                if self.device is not None and self.device.type == "cuda":
                    # The caller's current stream on every device the model runs on (thread-local, like the
                    # current device): inputs produced there are ordered before the micro-batch's kernels.
                    for stream in self.streams:
                        stack.enter_context(torch.cuda.stream(stream))
                    stack.enter_context(torch.cuda.device(self.device))
                # Grad mode and autocast are thread-local: the caller's apply to its micro-batches.
                stack.enter_context(torch.set_grad_enabled(self.caller_grad))
                stack.enter_context(_autocast(self.caller_autocast))
                self.results[m] = fn()
            if self.next_layer[m] != self.L and self.abort_reason is None:
                with self.cv:
                    self.abort_reason = (f"micro-batch {m} ran {self.next_layer[m]} of {self.L} decoder layers")
        except LayerMajorAbort as e:
            # Also one a micro-batch raised itself (not through _abort): the window must not count as complete.
            with self.cv:
                if self.abort_reason is None:
                    self.abort_reason = str(e) or f"micro-batch {m} aborted the window"
        except RuntimeError as e:
            # The model writes in place into a layer output between layers (a leaf here): no window.
            inplace = "leaf Variable that requires grad" in str(e)
            with self.cv:
                if self.error is None and not inplace:
                    self.error = e
                if self.abort_reason is None:
                    self.abort_reason = ("the model writes in place into the hidden states between layers" if inplace
                                         else f"micro-batch {m} raised {type(e).__name__}: {e}")
        except BaseException as e:   # surfaced by the caller once every worker is done
            with self.cv:
                if self.error is None:
                    self.error = e
                if self.abort_reason is None:
                    self.abort_reason = f"micro-batch {m} raised {type(e).__name__}: {e}"
        finally:
            _TLS.window = None
            try:
                if self.rng_cursor is not None and self.turn == m:
                    self.rng_end[m] = rng_snapshot(self.rng_devices)
            except BaseException as e:
                with self.cv:
                    if self.error is None:
                        self.error = e
                    if self.abort_reason is None:
                        self.abort_reason = f"micro-batch {m} could not save its generator state ({type(e).__name__})"
            with self.cv:
                self.alive[m] = False
                nxt = self._next_alive(m)
                self._swap_forwards(m, nxt)
                self.turn = nxt
                self.cv.notify_all()

    # ---- backward, layer by layer, on the calling thread ----
    def backward(self, orig_calls):
        self.in_backward = True
        self.carried = self.consumed = None   # the leaves stay with their producing and consuming calls
        _provider_call(self.provider, "backward_start")
        g = [None] * self.n
        # One flag per device, read once after the decoder backward: where standard training's forward runs under
        # grad mode, a recompute whose hidden states differ in any bit from the window's no-grad forward (a layer
        # that computes something else under grad mode) would train a different function than standard.
        differs = {}
        for l in range(self.L - 1, -1, -1):
            layer = self.layers[l]
            orig_call = orig_calls[type(layer)]
            if self.swapper is not None:
                self.swapper.hold(l)
            try:
                for m in range(self.n):
                    saved, self.saved[l][m] = self.saved[l][m], None
                    attention, self.attention[l][m] = self.attention[l][m], None
                    routing, self.routing[l][m] = self.routing[l][m], None
                    aux, self.aux[l][m] = self.aux[l][m], None
                    states, self.states[l][m] = self.states[l][m], None
                    leaf, self.outs[l][m] = self.outs[l][m], None
                    # The loss part's gradient on the last output, or a loss on an intermediate one.
                    extra = leaf.grad if leaf is not None else None
                    if extra is not None:
                        g[m] = extra if g[m] is None else g[m] + extra
                    del extra
                    if self.call_state is not None and self.call_state.keys:
                        self.call_state.load(m)   # its per-call caches, which the recompute reads
                    # Auxiliary outputs the loss part reached (router logits in a load-balancing loss).
                    wanted = _aux_wanted(aux, self.check_values[l], hidden = leaf)
                    if saved is None or (g[m] is None and not any(a.grad is not None for *_, a in wanted)):
                        del leaf, aux, wanted
                        continue
                    args2, kwargs2, where, ac, rng, metadata = saved
                    x = args2[0] if where == 0 else kwargs2[where]
                    rounded, self.rounded[l][m] = self.rounded[l][m], None
                    if rounded is not None:
                        x = x.to(rounded)
                        args2, kwargs2 = _with_hidden(args2, kwargs2, where, x)
                    kept, self.graphs[l][m] = self.graphs[l][m], None
                    if kept is not None:
                        # The forward ran through the layer's non-reentrant checkpoint under grad mode, as standard
                        # accumulation's does: backpropagating its graph runs the checkpoint's own recompute, the same
                        # call (and compiled graph) standard accumulation's backward makes.
                        out_h, originals = kept
                        roots, grads = ([out_h], [g[m]]) if g[m] is not None else ([], [])
                        for _, a in wanted:
                            if a.grad is not None:
                                if id(a) not in originals:
                                    raise _ReplayAbort("an auxiliary output of a checkpointed layer has no graph")
                                roots.append(originals[id(a)])
                                grads.append(a.grad)
                        del leaf, wanted, aux, kept, originals, states
                        torch.autograd.backward(roots, grads)
                        del roots, grads, out_h
                        _STATS["recomputes"] += 1
                        g[m] = x.grad
                        del x, args2, kwargs2, saved
                        continue
                    x.requires_grad_(True)
                    for obj, items in states or ():
                        _set_state(obj, items)   # the state this call read in the forward
                    with torch.enable_grad(), _autocast(ac), \
                            (nullcontext() if self.through_checkpoint[l] else _checkpointing_off(layer)), _replay_rng(rng), \
                            (attention[0](attention[1], True) if attention is not None else nullcontext()), \
                            _routing_replay(routing), self._capture(aux) as sinks:
                        out = orig_call(layer, *args2, **kwargs2)
                    out_h, _, _ = _split_output(out)
                    if out_h is None or not out_h.requires_grad or leaf is None or \
                            (out_h.shape, out_h.dtype, out_h.device) != (leaf.shape, leaf.dtype, leaf.device):
                        raise _ReplayAbort("a decoder recompute returned an output its forward did not")
                    if self.check_values[l] and _output_metadata(out) != metadata:
                        raise _ReplayAbort("a decoder recompute changed the layer's output metadata")
                    roots, grads = ([out_h], [g[m]]) if g[m] is not None else ([], [])
                    r = a = None
                    pairs = [(out_h, leaf)]
                    for where_aux, a in wanted:
                        r = _recomputed_aux(out, sinks, where_aux, states)
                        if r is None or not r.requires_grad or (r.shape, r.dtype, r.device) != (a.shape, a.dtype, a.device):
                            raise _ReplayAbort("a decoder recompute did not reproduce an auxiliary output (router logits)")
                        pairs.append((r, a))
                        if a.grad is not None:
                            roots.append(r)
                            grads.append(a.grad)
                    if self.check_values[l]:
                        with torch.no_grad():
                            for r, a in pairs:
                                flag = _differs(r, a)
                                prev = differs.get(flag.device)
                                differs[flag.device] = flag if prev is None else prev.logical_or_(flag)
                        del flag, prev
                    del leaf, pairs, wanted, aux, sinks, r, a, states
                    torch.autograd.backward(roots, grads)
                    del roots, grads
                    _STATS["recomputes"] += 1
                    g[m] = x.grad
                    del out, out_h, x, args2, kwargs2, saved
                _provider_call(self.provider, "backward_end", l)
            finally:
                if self.swapper is not None:
                    self.swapper.unhold(l)
        mismatch = any(bool(flag) for flag in differs.values())
        differs.clear()
        # Runs even after a local mismatch: other ranks run these backwards (and their collectives) before the commit vote.
        for m in range(self.n):
            if self.h0[m] is not None and g[m] is not None:
                torch.autograd.backward(self.h0[m], g[m])
                _provider_call(self.provider, "input_backward_end", m)
        self.h0 = [None] * self.n
        if mismatch:
            error = _ReplayAbort("a decoder recompute changed the hidden states its forward produced")
            error.after_collectives = True   # every backward ran: all ranks reach the commit vote
            raise error


def _record_counts(sink):
    """Entries per recorded key of an output collector (hidden states are the window's own leaves)."""
    return {k: len(v) for k, v in sink.items() if k not in _RECORD_SKIP and isinstance(v, (list, tuple))}


def _capture_wrapper(fn, sink, index):
    """What transformers 4.x's capture wrapper records: the output, or its `index` entry when it is a tuple."""
    def forward(*args, **kwargs):
        output = fn(*args, **kwargs)
        if not isinstance(output, tuple):
            sink.append(output)
        elif output[index] is not None:
            sink.append(output[index])
        return output
    return forward


def _aux_wanted(aux, check, hidden = None):
    """[(where, leaf)] of a call's auxiliary leaves to recompute: those the loss part reached (all of them where the
    recompute's values are checked), each leaf once (a recorded router output the layer also returns is one leaf,
    whose .grad already holds both uses)."""
    if aux is None:
        return []
    out = [(("rec", ci, key, j), a) for ci, key, j, a in aux["records"]]
    out += [(("out", i), a) for i, a in aux["extras"]]
    out += [(("state", si, k), a) for si, k, a in aux.get("states", ())]
    seen, unique = set(), []
    for w, a in out:
        if a is not hidden and id(a) not in seen and (check or a.grad is not None):
            seen.add(id(a))
            unique.append((w, a))
    return unique


def _recomputed_aux(out, sinks, where, states = None):
    try:
        if where[0] == "out":
            return out[where[1]]
        if where[0] == "state":
            return dict(states[where[1]][0].items()).get(where[2])
        return sinks[where[1]][where[2]][where[3]]
    except (KeyError, IndexError, TypeError):
        return None


@contextmanager
def _routing_replay(frame):
    """Replay a forward's Unsloth MoE routing frame, as UnslothCheckpointFunction's recompute does."""
    gc = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    scope = getattr(gc, "_checkpoint_routing_scope", None)
    if frame is None or scope is None:
        yield
        return
    with scope(frame, True):
        yield


class _Workers:
    """Long-lived worker threads: a fresh thread pays CUDA library set-up (handles, workspaces) on its first
    launches, tens of ms per thread per step on a small model."""
    def __init__(self):
        self.lock = threading.Lock()
        self.queues = []

    def _loop(self, q):
        while True:
            job = q.get()
            if job is None:
                return
            window, m, fn, done = job
            try:
                window._worker(m, fn)
            finally:
                # An idle worker must not keep the last step's model, trainer and batch alive.
                job = window = fn = None
                done.set()

    def run(self, window, fns, events):
        """Submit one job per micro-batch, appending each one's done event to `events`. The window's lock is held
        while submitting: no worker enters the model until every job is in, and an interrupted submission aborts
        the window, so the workers already given a job leave instead of waiting for the others."""
        import queue
        with self.lock:
            while len(self.queues) < len(fns):
                q = queue.SimpleQueue()
                threading.Thread(target = self._loop, args = (q,), daemon = True,
                                 name = f"unsloth-layer-major-{len(self.queues)}").start()
                self.queues.append(q)
            queues = self.queues[:len(fns)]
        with window.cv:
            try:
                for m, (q, fn) in enumerate(zip(queues, fns)):
                    done = threading.Event()
                    q.put((window, m, fn, done))
                    events.append(done)
            except BaseException:
                if window.abort_reason is None:
                    window.abort_reason = "interrupted while submitting micro-batches"
                window.cv.notify_all()
                raise


_WORKERS = _Workers()


@contextmanager
def _intercept(window, layers):
    """Route the decoder layers' calls through the window, for its worker threads only (class-level, undone after,
    also when setting up fails halfway). Each interceptor handles instances of exactly its class, so a derived class
    calling its parent's __call__ is intercepted once."""
    orig_calls = {cls: cls.__call__ for cls in {type(layer) for layer in layers}}
    patched = []
    try:
        for cls, orig in orig_calls.items():
            patched.append((cls, "__call__" in cls.__dict__, orig))

            def call(self, *args, _cls = cls, _orig = orig, **kwargs):
                w = getattr(_TLS, "window", None)
                if w is None or type(self) is not _cls:
                    return _orig(self, *args, **kwargs)
                return w.layer_call(self, _orig, args, kwargs)

            cls.__call__ = call
        yield orig_calls
    finally:
        for cls, had, orig in reversed(patched):
            if had:
                cls.__call__ = orig
            elif "__call__" in cls.__dict__:
                del cls.__call__


_WINDOW_LOCK = threading.Lock()
# The worker threads exist only in the process that started them: a fork child inherits their queues, not them.
_WINDOW_PID = os.getpid()


def run_layer_major(layers, micro_fns, swapper = None, model = None, agree = None, rng_plan = None, rng_trace = None,
                    provider = None):
    """Run `micro_fns` (one full training step per micro-batch: forward, loss, its scaling and backward) layer-major
    over `layers`. Returns (results, None) with every gradient accumulated, or (None, reason) after a safe abort or
    refusal: every trainable gradient of `model` (and of `layers`) and the RNG state are as they were, so the caller
    can run the same micro-batches the standard way. A real error in a micro-batch is raised. One window per process
    at a time: a concurrent caller is refused (the decoder classes and the worker pool are shared).

    Data parallel needs `agree` (see _Agreement): all ranks keep or all roll back. Micro-batches must not reduce
    gradients (run them on the module inside DDP); the caller reduces after the window.

    Random draws: micro-batch m starts from the state standard accumulation gives it, the window's start moved on by
    `rng_plan[0] + ... + rng_plan[m - 1]` (rng_consumption of each micro-batch's standard training step; None: no
    draws). A micro-batch that ends anywhere else rolls the window back ("random draws of micro-batch ..."), so a
    wrong or missing plan costs a standard retry, never different numerics. `rng_trace`, a list, receives each
    micro-batch's (start, end) snapshots (see rng_consumption)."""
    agreement = _Agreement(agree, backward = bool(getattr(provider, "vote_before_backward", False)))

    def refuse(why):
        if agreement.stage == 0:
            # The other ranks' forwards still issue their layout's collectives before the forward vote.
            _provider_call(provider, "drain")
        agreement.close()
        return None, why

    if os.getpid() != _WINDOW_PID:
        return refuse("layer-major workers cannot be reused after fork")
    if model is None:
        # Every trainable gradient the micro-batches can write must be snapshotted for a rollback.
        return refuse("layer-major accumulation needs the full model (gradient rollback)")
    if not _WINDOW_LOCK.acquire(blocking = False):
        return refuse("another layer-major window is running in this process")
    try:
        reset = getattr(swapper, "reset", None)
        try:
            results, why = _run_layer_major(layers, micro_fns, swapper, model, agreement, rng_plan, rng_trace,
                                            provider = provider)
        except BaseException:
            # The gradients and RNG are already put back; blocks a raising window left pending are released.
            if reset is not None:
                reset()
            raise
        if results is None:
            if reset is not None:
                reset()       # an interrupted window leaves blocks pending: release them all
            return refuse(why)
        return results, why
    finally:
        _CALL_STATE[0] = None
        _WINDOW_LOCK.release()


def _decoder_forward_hooks(layers, swapper, provider = None):
    from torch.nn.modules import module as nn_module

    if getattr(nn_module, "_global_forward_pre_hooks", None) or getattr(nn_module, "_global_forward_hooks", None):
        return True
    own = {handle.id for handle in getattr(swapper, "handles", ()) if hasattr(handle, "id")}
    owns = getattr(provider, "owns_hook", None)

    def owned(i, h):
        return i in own or (owns is not None and owns(h))

    for layer in layers:
        for module in layer.modules():
            if any(not owned(i, h) for i, h in module._forward_pre_hooks.items()):
                return True
            # transformers 5.x output capture records into the calling thread's collector only: the window gives
            # each micro-batch's forward its own and the recompute a private one.
            if any(not owned(i, h) and not _is_capture_hook(h) for i, h in module._forward_hooks.items()):
                return True
    return False


def _tied_trainable_io(model):
    """A trainable parameter shared by the input embedding and the output head: the window adds the head's
    contributions of every micro-batch before any embedding contribution (standard accumulation interleaves)."""
    get_in, get_out = getattr(model, "get_input_embeddings", None), getattr(model, "get_output_embeddings", None)
    if not (callable(get_in) and callable(get_out)):
        return False
    try:
        emb, head = get_in(), get_out()
    except (NotImplementedError, AttributeError):
        return False
    if emb is None or head is None:
        return False
    trainable = {id(p) for p in emb.parameters() if p.requires_grad}
    return any(id(p) in trainable for p in head.parameters())


# Most decoder buffer bytes a window copies for a rollback (rotary tables and expert biases are KBs).
_BUFFER_SNAPSHOT_MAX = 256 * 2**20


class _BufferGuard:
    """The decoder layers' buffers as a window found them: which tensor each module registers under each name, and
    each unique buffer's version and value. A forward or backward that writes one (in place, or by rebinding the
    name to a new tensor: an expert bias or token counter updated from the routed load) makes the window roll back,
    and every rollback puts bindings and values back. Inference tensors have no version counter and cannot be written
    in place outside inference mode: only their binding is watched."""
    def __init__(self, layers):
        self.bindings, seen, self.values = [], set(), []
        for layer in layers:
            for module in layer.modules():
                if id(module) in seen:
                    continue
                seen.add(id(module))
                self.bindings.append((module, dict(module._buffers),
                                      set(getattr(module, "_non_persistent_buffers_set", ()))))
        unique = {}
        for _, slots, _ in self.bindings:
            for b in slots.values():
                if b is not None:
                    unique.setdefault(id(b), b)
        self.unique = list(unique.values())

    def too_large(self):
        return sum(b.numel() * b.element_size() for b in self.unique) > _BUFFER_SNAPSHOT_MAX

    def snapshot(self):
        self.values = [(b, b._version, b.detach().clone()) for b in self.unique if not b.is_inference()]

    def changed(self):
        for module, slots, persistent in self.bindings:
            now = module._buffers
            if now.keys() != slots.keys() or any(now[k] is not v for k, v in slots.items()) or \
                    set(getattr(module, "_non_persistent_buffers_set", ())) != persistent:
                return True
        return any(b._version != version for b, version, _ in self.values)

    def restore(self):
        for module, slots, persistent in self.bindings:
            if module._buffers.keys() != slots.keys() or any(module._buffers[k] is not v for k, v in slots.items()):
                module._buffers.clear()
                module._buffers.update(slots)
            if hasattr(module, "_non_persistent_buffers_set"):
                module._non_persistent_buffers_set.clear()
                module._non_persistent_buffers_set.update(persistent)
        with torch.no_grad():
            for b, version, copy in self.values:
                if b._version != version:
                    b.copy_(copy)

def _run_layer_major(layers, micro_fns, swapper, model, agreement, rng_plan = None, rng_trace = None, provider = None):
    n = len(micro_fns)
    if n < 1 or not len(layers):
        return None, "nothing to run"
    if agreement.agree is None and torch.distributed.is_available() and torch.distributed.is_initialized() and \
            torch.distributed.get_world_size() > 1:
        # DDP would reduce before the decoder backward exists, and ranks could disagree on rollback.
        return None, "distributed training (gradient reduction would miss the decoder backward)"
    if model is not None and _tied_trainable_io(model):
        return None, "the input embedding and the output head share a trainable weight"
    if _kv_shared_layers(layers):
        # A consumer layer replays before its producer and would read the producer's no-grad key / value states.
        return None, "decoder layers share key / value states (KV sharing)"
    if _operator_modes_active():
        return None, "a TorchFunctionMode / TorchDispatchMode is active (the workers would run without it)"
    # As the micro-batches will run them (the trainer switches to train mode inside each training step).
    if _decoder_forward_hooks(layers, swapper, provider):
        # Standard training runs them once around a checkpointed forward; the window calls the layer twice (no-grad
        # forward and grad-mode recompute).
        return None, "a decoder layer has forward hooks the window cannot reproduce"
    if _saved_tensor_hooks_active():
        # Saved-tensor hooks (activation offloading) are thread-local: the workers' loss parts would run without.
        return None, "saved-tensor hooks are active (activation offloading)"
    # Decoder weights get gradients only from the window's backward; one the loss parts write (a regulariser on a
    # decoder weight) would be added before every recompute contribution instead of interleaved with them.
    decoder, seen_dec = [], set()
    for layer in layers:
        for p in layer.parameters():
            if not p.requires_grad:
                continue
            if id(p) in seen_dec:
                # Standard accumulation adds its layers' contributions micro-batch by micro-batch, the window
                # layer by layer.
                return None, "decoder layers share a trainable weight"
            seen_dec.add(id(p))
            decoder.append(p)
    # A loss part can also write gradients directly (a regulariser on a decoder weight): an abort puts back all.
    params, seen = [], set()
    for owner in ([model] if model is not None else []) + list(layers):
        for p in owner.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                params.append(p)
    try:
        outside = [(p, None if p.grad is None else p.grad.clone()) for p in params]
    except torch.OutOfMemoryError:
        return None, "out of memory while saving the gradients a window would have to restore"
    if _compiles_unguarded():
        return None, "this torch has no torch.compiler.set_stance (2.6+) to keep a window from compiling"
    # Decoder buffers: a forward that writes one (an expert bias or counter updated from the routed load) refuses
    # the window, and the standard retry must start from the values (and bindings) it found.
    buffers = _BufferGuard(layers)
    if buffers.too_large():
        return None, f"over {_BUFFER_SNAPSHOT_MAX >> 20} MiB of decoder buffers to keep for a rollback"
    try:
        buffers.snapshot()
    except torch.OutOfMemoryError:
        return None, "out of memory while saving the decoder buffers a window would have to restore"
    rng = _all_rng_state()
    watched = [(p, p.grad, None if p.grad is None else p.grad._version) for p in decoder]

    def restore():
        # The layout first (its pending collectives settle and it frees what it gathered), then the gradients.
        _provider_call(provider, "rollback")
        if _CALL_STATE[0] is not None:
            _CALL_STATE[0].load(None)   # a stale per-call cache would reach the standard retry
        for p, g in outside:
            p.grad = g
        buffers.restore()
        _set_all_rng_state(rng)   # draws made by the abandoned window (NEFTune noise, dropout) are not consumed

    def roll_back(reason):
        restore()
        _STATS["aborts"] += 1
        _STATS["last_abort"] = reason
        return None, reason

    scope = getattr(swapper, "layer_major_window", None)
    try:
        with scope() if scope is not None else nullcontext():
            results, why = _execute_window(layers, micro_fns, swapper, model, n, watched, roll_back, agreement,
                                           rng_plan, rng_trace, buffer_guard = buffers, provider = provider)
        if results is not None:
            _provider_call(provider, "finish")
            if scope is not None:
                try:
                    swapper._end_step()   # the step's single end, once its whole backward is done
                except torch.OutOfMemoryError:
                    # Only the optional prefetch for the next step ran out: the step's gradients are complete.
                    reset = getattr(swapper, "reset", None)
                    if reset is not None:
                        reset()
            _STATS["windows"] += 1
            _STATS["micro_batches"] += n
        return results, why
    except BaseException:
        # A real error (or an interrupt) propagates, but a caller that catches it must not inherit a partial
        # accumulation or consumed RNG draws.
        restore()
        raise


def _execute_window(layers, micro_fns, swapper, model, n, watched, roll_back, agreement, rng_plan = None,
                    rng_trace = None, buffer_guard = None, provider = None):
    classes = _recorder_targets(model, layers) if _forward_swapping_capture() else set()
    # transformers 4.x assigns capture wrappers to `module.forward` and puts the original back only when the model
    # call returns: a micro-batch the window unwinds would leave them installed for good.
    owners = ([model] if model is not None else []) + list(layers)
    forwards_before = {id(m): (m, m.__dict__.get("forward", _MISSING)) for o in owners for m in o.modules()}
    try:
        swapped = [m for o in owners for m in o.modules() if type(m) in classes]
        forwards = list({id(m): m for m in swapped}.values())
        holder = []
        try:
            with _collector_mirror_scope():
                return _execute_window_body(layers, micro_fns, swapper, model, n, watched, roll_back, agreement,
                                            forwards, rng_plan, rng_trace, buffer_guard = buffer_guard,
                                            holder = holder, provider = provider)
        except BaseException:
            if holder:
                holder[0].mappings.restore()   # writes the window published into the callers' mappings
                holder[0].restore_states()
            raise
    finally:
        for m, before in forwards_before.values():
            now = m.__dict__.get("forward", _MISSING)
            if now is not before:
                if before is _MISSING:
                    m.__dict__.pop("forward", None)
                else:
                    m.__dict__["forward"] = before


_MISSING = object()


def _execute_window_body(layers, micro_fns, swapper, model, n, watched, roll_back, agreement, forwards,
                         rng_plan = None, rng_trace = None, buffer_guard = None, holder = None, provider = None):
    device, streams = None, ()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        device = torch.device("cuda", torch.cuda.current_device())
        devices = {device} | {torch.device(d) for d in getattr(swapper, "_peak_devs", ())}
        for owner in ([model] if model is not None else []) + list(layers):
            devices.update(t.device for t in (*owner.parameters(), *owner.buffers()) if t.is_cuda)
        streams = tuple(torch.cuda.current_stream(d) for d in sorted(devices, key = lambda d: d.index or 0))
    w = _Window(layers, n, swapper, device, streams, provider = provider)
    if holder is not None:
        holder.append(w)
    outer_roll_back = roll_back

    def roll_back(reason):
        w.mappings.restore()   # a rolled-back window's writes into the callers' mappings are undone too
        w.restore_states()
        return outer_roll_back(reason)

    w.agreement = agreement
    w.rng_devices = _rng_devices()
    start = rng_snapshot(w.rng_devices)
    w.rng_start = [start]
    for m in range(n - 1):
        planned = rng_plan[m] if rng_plan is not None and m < len(rng_plan) else None
        w.rng_start.append(rng_advance(w.rng_start[-1], planned if planned is not None else ZERO_CONSUMPTION))
    w.rng_cursor, w.rng_end = list(w.rng_start), [None] * n
    w.swap_modules, w.swap_ids = forwards, {id(m) for m in forwards}
    w.call_state = _CALL_STATE[0] = _CallState(layers)
    w.swap_originals = [m.__dict__.get("forward", _MISSING) for m in forwards]
    w.signatures = [w._call_signature(l) for l in range(w.L)]
    # Decoder buffers (an expert bias or token counter updated in the forward): standard accumulation writes them
    # micro-batch after micro-batch (its recompute again), the window layer by layer.
    buffers = buffer_guard if buffer_guard is not None else _BufferGuard(layers)
    if buffer_guard is None:
        buffers.snapshot()
    w.caller_grad, w.caller_autocast = torch.is_grad_enabled(), _autocast_state()
    epoch = compile_epoch()
    _provider_call(provider, "begin")
    try:
        with _intercept(w, layers) as orig_calls:
            events = []
            try:
                _WORKERS.run(w, micro_fns, events)
                for done in events:
                    while not done.wait(0.5):
                        pass
            except BaseException:
                with w.cv:
                    if w.abort_reason is None:
                        w.abort_reason = "interrupted"
                    w.cv.notify_all()
                for done in events:
                    done.wait()
                raise
            if rng_trace is not None:
                rng_trace[:] = list(zip(w.rng_start, w.rng_end))
            if w.abort_reason is None:
                for m in range(n):
                    if w.rng_end[m] is None:
                        w.abort_reason = f"micro-batch {m} finished without its generator state"
                        break
                    if m + 1 < n and not rng_same(w.rng_end[m], w.rng_start[m + 1]):
                        # Micro-batch m + 1 ran its draws from a state standard accumulation would not give it.
                        _STATS["rng_mismatches"] += 1
                        w.abort_reason = (f"random draws of micro-batch {m} differ from the plan (micro-batch "
                                          f"{m + 1} started from another generator state than standard accumulation)")
                        break
            if w.abort_reason is None and any(out is not None and out.grad is not None
                                              for row in w.outs[:-1] for out in row):
                # Autograd would interleave those contributions with the decoder's; the window adds them first.
                w.abort_reason = "a loss directly uses an intermediate decoder output"
            if w.abort_reason is None and any(t.grad is not None for row in w.consumed for t in row.values()):
                # Carried state a later layer took: its gradient from that layer and from the loss part would mix.
                w.abort_reason = "a loss directly uses a tensor one decoder layer passes to another"
            if w.abort_reason is None and any(out is None or out.grad is None for out in w.outs[-1]):
                # A targeted backward (inputs = ...) or a loss that never reaches the last decoder output.
                w.abort_reason = "a micro-batch did not backpropagate into the last decoder output"
            if w.abort_reason is None and any(w.input_used):
                w.abort_reason = ("a loss part backpropagated into the first decoder layer's input directly "
                                  "(a loss on the embedding output)")
            if w.abort_reason is None and buffers.changed():
                w.abort_reason = ("a decoder layer wrote one of its buffers in the forward (an expert bias or token "
                                  "counter update), which standard accumulation does between micro-batches")
            if w.abort_reason is None and any(
                    s is not None and (s[0][0] if s[2] == 0 else s[1][s[2]]).grad is not None
                    for row in w.saved for s in row):
                w.abort_reason = "a loss used a decoder layer's recorded input (output_hidden_states)"
            if w.abort_reason is None and any(p.grad is not g or (g is not None and g._version != v)
                                              for p, g, v in watched):
                w.abort_reason = "a loss part wrote a decoder layer weight's gradient (a regulariser on it)"
            if w.abort_reason is None and w.mappings.used_published():
                w.abort_reason = ("a loss or another decoder layer used a tensor a decoder layer wrote into a mapping "
                                  "passed to every layer")
            if w.abort_reason is None and compile_epoch() != epoch:
                w.abort_reason = f"{COMPILED_IN_WINDOW} (forward: {_epoch_change(epoch, compile_epoch())})"
            if w.abort_reason is None and agreement.due("backward"):
                # The decoder backward issues the layout's collectives: every rank enters it or none does.
                if not agreement.vote(True):
                    w.abort_reason = _DISAGREE
    finally:
        # The first-input hooks only watch the loss parts; a reused input tensor must not keep the window alive.
        for handle in w.input_hooks:
            handle.remove()
        w.input_hooks.clear()
        if w.swapper is not None:
            for l in sorted(w.held):
                w.swapper.unhold(l)
            w.held.clear()
    if w.abort_reason is not None:
        w.saved = w.outs = w.h0 = w.aux = w.routing = w.graphs = w.states = w.carried = w.consumed = None
        error, w.error = w.error, None
        if error is not None and (agreement.stage == 1 or
                                  (not isinstance(error, torch.OutOfMemoryError) and not _recompile_limit(error))):
            # After the forward vote, loss parts may have run collectives another rank is still in: a rollback
            # vote could pair with them, so raise as a standard step would.
            raise error
        if error is not None and _NO_COMPILE_MESSAGE in str(error):
            w.abort_reason = f"{COMPILED_IN_WINDOW} (forward: {_first_line(error)})"
        if error is not None:
            # Its traceback's frames hold the failed forward's tensors (and the window): free them now, before
            # the caller's standard step needs the memory.
            traceback.clear_frames(error.__traceback__)
            error.__traceback__ = None
        del error
        return roll_back(w.abort_reason)
    # Standard accumulation leaves the generators where the last micro-batch ended (the recompute replays its own).
    rng_load(w.rng_end[-1])
    _mirror_settle()   # the decoder backward sees the collector state standard training's backward sees
    try:
        with _no_compiles():
            w.backward(orig_calls)
    except (torch.OutOfMemoryError, _ReplayAbort, Exception) as error:
        # The recompute builds a graph the no-grad forward did not: it can run out where the forward fit, or hit
        # a compiled block's recompile limit. strict_backward raises them unless after_collectives: other ranks are inside.
        if (not isinstance(error, (torch.OutOfMemoryError, _ReplayAbort)) and not _recompile_limit(error)) or \
                (getattr(provider, "strict_backward", False) and not getattr(error, "after_collectives", False)):
            raise
        reason = ("out of memory in the decoder backward" if isinstance(error, torch.OutOfMemoryError)
                  else str(error) if isinstance(error, _ReplayAbort)
                  else f"{COMPILED_IN_WINDOW} (decoder backward: {_first_line(error)})"
                  if _NO_COMPILE_MESSAGE in str(error)
                  else "torch.compile recompile limit in the decoder backward")
        traceback.clear_frames(error.__traceback__)
        del error
        w.saved = w.outs = w.h0 = w.graphs = None
        return roll_back(reason)
    if compile_epoch() != epoch:
        # The decoder recompute compiled a graph standard accumulation would have compiled at another point.
        w.saved = w.outs = w.h0 = w.graphs = None
        return roll_back(f"{COMPILED_IN_WINDOW} (decoder backward: {_epoch_change(epoch, compile_epoch())})")
    if buffers.changed():
        # A recompute wrote a buffer: standard accumulation does that between micro-batches.
        w.saved = w.outs = w.h0 = w.graphs = None
        return roll_back("a decoder layer wrote one of its buffers in the decoder backward (recompute)")
    if w.mappings.used_published():
        w.saved = w.outs = w.h0 = w.graphs = None
        return roll_back("a decoder layer's backward used a tensor another decoder layer wrote into a shared mapping")
    if not agreement.vote(True):
        w.saved = w.outs = w.h0 = w.graphs = None
        return roll_back(_DISAGREE)
    if w.call_state.keys:
        w.call_state.load(n - 1)   # standard accumulation ends with the last micro-batch's per-call caches
    return w.results, None
