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

"""Sequence tiling for token-local modules: each row tile runs under torch's non-reentrant checkpoint."""

import functools
import os
import sys
import threading
import types

import torch

from torch.compiler import is_compiling as _is_compiling
from torch._higher_order_ops.wrap import tag_activation_checkpoint as _tag_activation_checkpoint

__all__ = [
    "tiled_call",
]

_CONTRACTS = ("rows", "rows_flat", "sum", "none")


# Unsloth's checkpoint shims force the reentrant path; tiles need torch's genuine non-reentrant one.
_IMPORT_TIME_CHECKPOINT = torch.utils.checkpoint.checkpoint


def _torch_checkpoint_fn():
    ck = torch.utils.checkpoint
    return getattr(ck, "_unsloth_pristine_checkpoint", None) or _IMPORT_TIME_CHECKPOINT
pass


# (start, rows) of the running tile in the flattened rows, None outside one; also set in its recompute.
_CURRENT_TILE = [None]


def current_tile():
    return _CURRENT_TILE[0]
pass


# Traced (unroll) tiles: (start, rows) as traced values, read at trace time by code that passes them to an op.
_TRACED_TILE = [None]


def traced_tile():
    return _TRACED_TILE[0]
pass


def _publishes_traced_tile():
    # Only routing replay reads it: the store is a side effect an enclosing checkpoint (a checkpointed layer) rejects.
    replay = sys.modules.get("unsloth_zoo.routing_replay")
    return replay is not None and getattr(replay, "_READS_TRACED_TILE", False)
pass


def _run_in_tile(span, fn, *args):
    previous = _CURRENT_TILE[0]
    _CURRENT_TILE[0] = span
    try:
        return fn(*args)
    finally:
        _CURRENT_TILE[0] = previous
pass


def _owned(fn, x, *args):
    """Runs on a copy of the rows: a fused LoRA MLP with inplace=True writes dX into the shared input."""
    return fn(x.clone(), *args)
pass


try:
    from torch.utils.checkpoint import CheckpointPolicy as _CheckpointPolicy
    from torch.utils.checkpoint import create_selective_checkpoint_contexts as _selective_contexts
except ImportError:   # torch < 2.5
    _CheckpointPolicy = _selective_contexts = None


def _keep_moe_routing(ctx, op, *args, **kwargs):
    # The MoE checkpoint routing op's output is the forward's routing: save it, as a recompute in the compiled backward
    # would run the op past its checkpoint replay and take the backward graph's own top-k.
    route = getattr(getattr(torch.ops, "unsloth_zoo", None), "moe_checkpoint_route", None)
    if route is not None and op is route.default:
        return _CheckpointPolicy.MUST_SAVE
    return _CheckpointPolicy.PREFER_RECOMPUTE


def _traced_checkpoint_kwargs():
    if _selective_contexts is None:
        return {}
    return {"context_fn": functools.partial(_selective_contexts, _keep_moe_routing)}


def _checkpoint(fn, args, preserve_rng_state, span = None):
    # Inductor min-cut fails on checkpointed one-row tiles (torch 2.14+); skip checkpoint.
    if _is_compiling() and args[0].numel() <= args[0].shape[-1]:
        return _owned(fn, *args)
    body = functools.partial(_owned, fn)
    if _is_compiling():
        # Dynamo matches checkpoint by identity, which a shim may have replaced: call its higher order op directly.
        return _tag_activation_checkpoint(
            body, *args, use_reentrant = False, preserve_rng_state = preserve_rng_state,
            **_traced_checkpoint_kwargs(),
        )
    flag = _block_inline_flag()
    return _torch_checkpoint_fn()(
        functools.partial(_replay_tile, body, _tile_gc_flag(), choice = [None],
                          inline = None if flag is None else flag[0], span = span, routing = [None]), *args,
        use_reentrant = False, preserve_rng_state = preserve_rng_state,
    )
pass


def _block_inline_flag():
    """Looked up, never imported: importing temporary_patches mid-tile patches its recompute (CheckpointError)."""
    return getattr(sys.modules.get("unsloth_zoo.temporary_patches.utils"), "UNSLOTH_DECODE_COMPILE", None)
pass


def _gc_tls():
    try:
        from unsloth_zoo.gradient_checkpointing import _GC_RECOMPUTE_TLS
        return _GC_RECOMPUTE_TLS
    except Exception:
        return None
pass


def _routing_tls():
    """Looked up, never imported, as _block_inline_flag."""
    return getattr(sys.modules.get("unsloth_zoo.gradient_checkpointing"), "_GC_ROUTING_TLS", None)
pass


_TILE_TAKES = threading.local()


def tile_kept_take(frame, key, tensor):
    """KeepSlot.take's kept base output inside a tile: noted for that tile's recompute (and any enclosing tile's), and
    handed out as a copy, since the LoRA fold writes into the base it gets."""
    noted = False
    for owner, taken in getattr(_TILE_TAKES, "stack", ()):
        if owner is frame:
            taken[key] = tensor
            noted = True
    return tensor.clone() if noted else tensor
pass


def _note_takes(frame):
    if frame is None or not frame.replaying:
        return None
    if not hasattr(_TILE_TAKES, "stack"):
        _TILE_TAKES.stack = []
    entry = (frame, {})
    _TILE_TAKES.stack.append(entry)
    return entry
pass


def _end_takes(entry):
    if entry is None:
        return {}
    stack = _TILE_TAKES.stack
    for i in range(len(stack) - 1, -1, -1):
        if stack[i] is entry:
            del stack[i]
            break
    return entry[1]
pass


def _pin_routing(routing):
    """Tile forward and recompute must route alike, else CheckpointError (MoE routing replay saves more tensors).

    A tile's forward can run inside an Unsloth checkpoint replay, whose routing frame hands it the first pass's
    routing and kept base expert outputs, while its recompute runs later in backward, after that scope closed. The
    first call notes the routing frame, its cursors and the kept outputs it takes; each later call (a recompute, one
    per backward) restores them for its run. Returns the state to put back, or None."""
    tls = _routing_tls() if routing is not None else None
    if tls is None:
        return None
    if routing[0] is None:
        frame = getattr(tls, "frame", None)
        cursors = None if frame is None else (frame.replaying, frame.cursor, frame.selection_cursor)
        routing[0] = [frame, getattr(tls, "suspended", False), cursors, None]
        entry = _note_takes(frame)
        return None if entry is None else (routing, entry)
    frame, suspended, cursors, consumed = routing[0]
    previous = (getattr(tls, "frame", None), getattr(tls, "suspended", False))
    tls.frame, tls.suspended = frame, suspended
    frame_previous, added, entry = None, {}, None
    if frame is not None:
        frame_previous = (frame.replaying, frame.cursor, frame.selection_cursor, frame.current)
        frame.replaying, frame.cursor, frame.selection_cursor = cursors
        frame.current = None
        if consumed:
            # The forward took these, so the recompute would rebuild them from its own (maybe rounded) inputs.
            added = {key: value for key, value in consumed.items() if key not in frame.kept}
            frame.kept.update(added)
            entry = _note_takes(frame)
    return previous, frame, frame_previous, added, entry
pass


def _unpin_routing(pinned):
    if pinned is None:
        return
    if len(pinned) == 2:
        routing, entry = pinned
        routing[0][3] = _end_takes(entry) or None
        return
    (tls_frame, tls_suspended), frame, frame_previous, added, entry = pinned
    _end_takes(entry)
    tls = _routing_tls()
    tls.frame, tls.suspended = tls_frame, tls_suspended
    if frame is not None:
        frame.replaying, frame.cursor, frame.selection_cursor, frame.current = frame_previous
        for key, value in added.items():
            if frame.kept.get(key) is value:
                del frame.kept[key]   # left over when the recompute stopped early
pass


def _tile_gc_flag():
    # Runs must read 'not in a checkpoint recompute'; per-tile pinning raised eager peak on G4.
    return None if _gc_tls() is None else False
pass


def _replay_tile(fn, gc_flag, *args, choice = None, inline = None, span = None, routing = None):
    """Forward and recompute must read the same in_gradient_checkpoint_recompute() and MoE routing frame; else
    CheckpointError."""
    pinned = _pin_routing(routing)
    tls = _gc_tls() if gc_flag is not None else None
    previous = getattr(tls, "active", False) if tls is not None else None
    if tls is not None:
        tls.active = gc_flag
    flag = _block_inline_flag() if inline is not None else None
    inline_previous = flag[0] if flag is not None else None
    if flag is not None:
        flag[0] = inline
    tile_previous = _CURRENT_TILE[0]
    _CURRENT_TILE[0] = span
    try:
        body = fn.args[0] if isinstance(fn, functools.partial) and fn.func is _owned and fn.args else None
        if isinstance(body, _TileBody):
            return body.run(choice, args[0].clone(), *args[1:])  # _owned with the pinned side
        if _is_dynamic_body(fn):
            return fn(*args)
        return _dynamic_inner_compiles(fn, *args)
    except BaseException as exc:
        # with_traceback(None) breaks the cycle a re-raise creates, which keeps every tile
        # recomputed intermediates alive; bare raise re-attaches the traceback on Py 3.9/3.10.
        if _STOP_RECOMPUTATION is not None and isinstance(exc, _STOP_RECOMPUTATION):
            raise exc.with_traceback(None)
        raise
    finally:
        _CURRENT_TILE[0] = tile_previous
        _unpin_routing(pinned)
        if tls is not None:
            tls.active = previous
        if flag is not None:
            flag[0] = inline_previous
pass

_STOP_RECOMPUTATION = getattr(torch.utils.checkpoint, "_StopRecomputationError", None)


def _is_dynamic_body(fn):
    while isinstance(fn, functools.partial):
        if getattr(fn, "_unsloth_dynamic_body", False):
            return True
        fn = fn.args[0] if fn.func is _owned and fn.args else fn.func
    return bool(getattr(fn, "_unsloth_dynamic_body", False))
pass


def _dynamic_inner_compiles(fn, *args):
    """Compile dynamic from first call, else recompute raises "A different number of tensors was saved"."""
    try:
        patch = torch._dynamo.config.patch(assume_static_by_default = False)
    except Exception:
        return fn(*args)
    with patch:
        return fn(*args)
pass


class _WriteRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, buf, tile, dim, start):
        length = tile.shape[dim]
        ctx.dim, ctx.start, ctx.length = dim, start, length
        buf.narrow(dim, start, length).copy_(tile)
        ctx.mark_dirty(buf)
        return buf

    @staticmethod
    def backward(ctx, grad):
        return grad, grad.narrow(ctx.dim, ctx.start, ctx.length), None, None
pass


def _normalise_contract(output_contract):
    if output_contract is None:
        return None
    if isinstance(output_contract, str):
        output_contract = (output_contract,)
    output_contract = tuple(output_contract)
    for c in output_contract:
        if c not in _CONTRACTS:
            raise ValueError(f"Unsloth: unknown tiled output contract {c!r}; expected one of {_CONTRACTS}.")
    return output_contract
pass


def _infer_contract(out, tile_ndim, index):
    if out is None:
        return "none"
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"Unsloth: tiled output {index} is a {type(out).__name__}; pass output_contract explicitly.")
    if out.dim() == tile_ndim:
        return "rows"
    if out.dim() == 2 and tile_ndim == 3:
        return "rows_flat"
    raise ValueError(
        f"Unsloth: tiled output {index} has shape {tuple(out.shape)}; its token axis is ambiguous (a scalar aux loss "
        f"needs output_contract 'sum', and only if it is additive over tokens)."
    )
pass


def _sym_min(a, b):
    # torch.sym_min on two plain ints (static shapes) is not traceable on torch 2.6.
    return min(a, b) if isinstance(a, int) and isinstance(b, int) else torch.sym_min(a, b)


def _sym_max(a, b):
    return max(a, b) if isinstance(a, int) and isinstance(b, int) else torch.sym_max(a, b)


def _tile_bounds(rows, n_tiles, compiling):
    """(start, length) per tile, ceil(rows / n_tiles) rows each. Depending on rows only through that ceil keeps one
    compiled graph per tile-count bucket (tensor_split guards on rows % n_tiles). Compiled callers keep 0-row tiles:
    dropping them would guard on the length."""
    chunk = (rows + n_tiles - 1) // n_tiles
    bounds = []
    for i in range(n_tiles):
        start = i * chunk
        if compiling:
            length = _sym_max(0, _sym_min(chunk, rows - start))
            start = _sym_min(start, rows)
        else:
            length = min(chunk, rows - start)
            if length <= 0:
                break
        bounds.append((start, length))
    return bounds
pass


def tiled_call(fn, x, *token_args, n_tiles, needs_rng = True, output_contract = None):
    """Runs token-local fn(x, *token_args) over n_tiles row tiles of x under non-reentrant
    checkpoint; x is [B, S, H], [1, N, H] or [N, H] (3-D tiles [1, t, H], 2-D [t, H]); token_args
    share row bounds; output_contract per output: rows, rows_flat, sum or none; None infers it."""
    n_tiles = int(n_tiles)
    if n_tiles <= 1:
        return fn(x, *token_args)
    compiling = _is_compiling()
    if compiling:
        mode = _outside_graph_mode()
        if mode != "unroll":
            return _tiled_call_eager(
                fn, x, *token_args, n_tiles = n_tiles, needs_rng = needs_rng, output_contract = output_contract,
                compile_tile = mode in ("compile_tile", "op"),
            )
    lead = x.shape[:-1]
    if x.dim() == 2:
        flat, dim = x, 0
    elif x.dim() >= 3:
        flat, dim = x.reshape(1, -1, x.shape[-1]), 1
    else:
        return fn(x, *token_args)
    rows = flat.shape[dim]
    if not compiling and n_tiles > rows:
        n_tiles = rows
        if n_tiles <= 1:
            return fn(x, *token_args)
    bounds = _tile_bounds(rows, n_tiles, compiling)
    n_lead = len(lead)
    token_flat = [
        None if a is None else a.reshape(flat.shape[:-1] + a.shape[n_lead:])
        for a in token_args
    ]

    contract = _normalise_contract(output_contract)
    grad = torch.is_grad_enabled()
    is_tuple = None
    pieces = None
    main_buf = None
    tile_ndim = flat.dim()

    publish = compiling and _publishes_traced_tile()
    traced_previous = _TRACED_TILE[0] if publish else None
    for i, (start, length) in enumerate(bounds):
        x_tile = flat.narrow(dim, start, length)
        args = (x_tile,) + tuple(None if a is None else a.narrow(dim, start, length) for a in token_flat)
        # Traced (unroll), a Python global would only be set at trace time: the traced span goes to the
        # tile's ops as graph values instead (set out here, a checkpointed body must not mutate globals).
        span = None if compiling else (start, rows)
        if publish:
            _TRACED_TILE[0] = (start, rows)
        if grad:
            out = _checkpoint(fn, args, needs_rng, span)
        elif span is None:
            out = fn(*args)
        else:
            out = _run_in_tile(span, fn, *args)
        if is_tuple is None:
            is_tuple = isinstance(out, (tuple, list))
            outs0 = tuple(out) if is_tuple else (out,)
            if contract is None:
                contract = tuple(_infer_contract(o, tile_ndim, j) for j, o in enumerate(outs0))
            elif not is_tuple:
                contract = contract[:1]
            if len(contract) != len(outs0):
                raise ValueError(f"Unsloth: tiled fn returned {len(outs0)} outputs, output_contract has {len(contract)}.")
            pieces = [[] if c in ("rows", "rows_flat") else None for c in contract]
        outs = tuple(out) if is_tuple else (out,)
        if isinstance(out, (tuple, list)) != is_tuple or len(outs) != len(contract):
            raise ValueError(f"Unsloth: tile {i} returned {len(outs)} outputs, the first tile {len(contract)}.")
        for j, (c, o) in enumerate(zip(contract, outs)):
            if c in ("rows", "rows_flat"):
                got_rows = o.shape[dim] if c == "rows" else o.shape[0]
                if compiling:
                    torch._check(got_rows == length)  # no message: Dynamo on torch 2.6 cannot trace one
                elif got_rows != length:
                    raise ValueError(
                        f"Unsloth: tiled output {j} of tile {i} has {got_rows} rows, the tile has {length}."
                    )
            if c == "none":
                if o is not None:
                    raise ValueError(f"Unsloth: tiled output {j} has contract 'none' but is not None.")
            elif c == "sum":
                pieces[j] = o if pieces[j] is None else pieces[j] + o
            elif j == 0 and c == "rows" and not compiling:
                if main_buf is None:
                    main_buf = o.new_empty(flat.shape[:-1] + o.shape[tile_ndim - 1:])
                main_buf = _WriteRows.apply(main_buf, o, dim, start)
            else:
                pieces[j].append(o)
        pass
    pass
    if publish:
        _TRACED_TILE[0] = traced_previous

    results = []
    for j, c in enumerate(contract):
        if c == "none":
            results.append(None)
        elif c == "sum":
            results.append(pieces[j])
        elif c == "rows":
            y = main_buf if (j == 0 and main_buf is not None) else torch.cat(pieces[j], dim = dim)
            results.append(y.reshape(tuple(lead) + tuple(y.shape[tile_ndim - 1:])))
        else:
            results.append(torch.cat(pieces[j], dim = 0))
    pass
    if is_tuple:
        return tuple(results)
    return results[0]
pass


_ENV_COMPILE = "UNSLOTH_TILED_COMPILE"


def _outside_graph_mode():
    """Modes: unroll, op, compile_tile, break (UNSLOTH_TILED_COMPILE forces one); blocks use op as
    unrolling costs compile time and loses overlap; fullgraph=True user compiles unroll."""
    mode = os.environ.get(_ENV_COMPILE, "auto").strip().lower()
    if mode in ("unroll", "op", "compile_tile", "break"):
        return mode
    block = sys.modules.get("unsloth.models._block_compile")
    flag = getattr(block, "_IN_COMPILED_REGION", None)
    return "op" if (bool(flag) and bool(flag[0])) else "unroll"
pass


class _tile_gc_scope:
    """Every tile reads "not in a checkpoint recompute" (see _replay_tile), forward and backward alike."""
    __slots__ = ("tls", "previous")

    def __enter__(self):
        self.tls = _gc_tls()
        if self.tls is not None:
            self.previous = getattr(self.tls, "active", False)
            self.tls.active = False
        return self

    def __exit__(self, *exc):
        if self.tls is not None:
            self.tls.active = self.previous
        return False
pass


_AUTOGRAD_KEYS = tuple(
    getattr(torch._C.DispatchKey, k) for k in (
        "AutogradCPU", "AutogradCUDA", "AutogradXPU", "AutogradMPS", "AutogradPrivateUse1", "ADInplaceOrView",
    ) if hasattr(torch._C.DispatchKey, k)
)
_AUTOCAST_KEYS = tuple(
    (device, getattr(torch._C.DispatchKey, k)) for device, k in (
        ("cpu", "AutocastCPU"), ("cuda", "AutocastCUDA"), ("xpu", "AutocastXPU"), ("mps", "AutocastMPS"),
    ) if hasattr(torch._C.DispatchKey, k)
)


def _autocast_on(device):
    try:
        return torch.is_autocast_enabled(device)
    except TypeError:
        return torch.is_autocast_cpu_enabled() if device == "cpu" else (device == "cuda" and torch.is_autocast_enabled())
    except Exception:
        return False


class _autograd_reenabled:
    """A custom op's kernel runs below autograd and autocast; the tile body must run as it would outside the op (its
    backward kernel differentiates it), so lift the autograd exclusion and, where the caller enabled autocast, that
    device's autocast exclusion (an autocast key is excluded by default and casts even when disabled)."""
    __slots__ = ("guard",)

    def __enter__(self):
        C = torch._C
        exclude = C._dispatch_tls_local_exclude_set()
        for k in _AUTOGRAD_KEYS:
            exclude = exclude.remove(k)
        for device, k in _AUTOCAST_KEYS:
            if _autocast_on(device):
                exclude = exclude.remove(k)
        self.guard = C._ForceDispatchKeyGuard(C._dispatch_tls_local_include_set(), exclude)
        self.guard.__enter__()
        return self

    def __exit__(self, *exc):
        return self.guard.__exit__(*exc)
pass


def _call_tile(func, *args, **kwargs):
    return func(*args, **kwargs)
pass


_COMPILED_TILES = {}
# Tile frames Dynamo cannot compile whole; eager from then on.
_EAGER_TILES = set()
# A fullgraph frame past the recompile limit raises FailOnRecompileLimitHit, a plain Exception (torch 2.9 to 2.15).
_TRACE_ERRORS = (torch._dynamo.exc.TorchDynamoException,) + tuple(
    e for e in (getattr(torch._dynamo.exc, "FailOnRecompileLimitHit", None),) if isinstance(e, type)
)


def _compiled_tile_for(key):
    """One compiled tile frame per (class, inner fn): a shared frame guards on the class and hits the recompile limit."""
    compiled = _COMPILED_TILES.get(key)
    if compiled is None:
        code = _call_tile.__code__.replace(co_name = f"_call_tile_{len(_COMPILED_TILES)}")
        frame = types.FunctionType(code, _call_tile.__globals__, code.co_name)
        compiled = _COMPILED_TILES[key] = torch.compile(frame, dynamic = True, fullgraph = True)
    return compiled
pass


class _TileBody:
    """Fullgraph-compiled or eager, never partly compiled: a partial body's recompute saves other tensors than its
    forward (qwen3_moe LoRA router CheckpointError). A checkpointed tile recomputes on its forward's side."""
    _unsloth_dynamic_body = True
    __slots__ = ("key", "compiled", "eager")

    def __init__(self, key, compiled, eager):
        self.key, self.compiled, self.eager = key, compiled, eager

    def __call__(self, *tile_args):
        return self.run(None, *tile_args)

    def run(self, cell, *tile_args):
        side = cell[0] if cell is not None else None
        if side is None:
            side = "eager" if self.key in _EAGER_TILES else "compiled"
        if side == "compiled":
            try:
                out = self.compiled(*tile_args)
            except _TRACE_ERRORS:
                if cell is not None and cell[0] == "compiled":
                    raise  # a recompute must not switch sides: its forward ran compiled
                _EAGER_TILES.add(self.key)
            else:
                if cell is not None:
                    cell[0] = "compiled"
                return out
        if cell is not None:
            cell[0] = "eager"
        return _dynamic_inner_compiles(self.eager, *tile_args)
pass


def _compiled_tile_fn(fn):
    if isinstance(fn, functools.partial):
        func, bound, keywords = fn.func, fn.args, fn.keywords or {}
        owner = type(bound[0]) if bound else None
        key = (getattr(func, "__code__", func), owner)
        compiled = _compiled_tile_for(key)
        return _TileBody(key, lambda *tile_args: compiled(func, *bound, *tile_args, **keywords), fn)
    key = (getattr(fn, "__code__", fn), None)
    compiled = _compiled_tile_for(key)
    return _TileBody(key, lambda *tile_args: compiled(fn, *tile_args), fn)
pass


def _tiled_call_eager_impl(fn, x, *token_args, n_tiles, needs_rng, output_contract, compile_tile):
    if compile_tile:
        fn = _compiled_tile_fn(fn)
    return tiled_call(fn, x, *token_args, n_tiles = n_tiles, needs_rng = needs_rng, output_contract = output_contract)
pass


_tiled_call_eager = torch.compiler.disable(_tiled_call_eager_impl, recursive = True)
