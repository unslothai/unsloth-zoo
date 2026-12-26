# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Per-layer embedding tables read from the checkpoint while a model trains, one batch's rows at a time."""

import contextlib
import functools
import os
import time
import warnings
import weakref

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from ._keep_layers import _PEAK


_MIN_TABLE_BYTES = 256 << 20
_COMPARED_BYTES = 64 << 20
_COPIED_BYTES = 64 << 20
_HELD_ROWS = 8192
_HELD_NGRAMS = 1 << 17
_NO_ROW = np.iinfo(np.int64).max
_STEP_SHARE = 0.9
_PROBED_ROWS = 1024
_SWAPPED_SHARE = 0.2  # of the tables' size, in one step
_READ_SHARE, _READ_SECONDS = 0.1, 1.0  # a disk above this share of training time, and at least this long, is too slow


def _has_metal():
    return mx.metal.is_available()


class BatchRowEmbedding(nn.Module):
    """Compiled steps trace ids, so `read` must take in their rows before the call; ids not read give NaN."""

    def __init__(self, disk, ids):
        super().__init__()
        object.__setattr__(self, "disk", disk)
        object.__setattr__(self, "held", np.zeros(0, np.int64))
        self.slots = mx.zeros((ids,), mx.int32)  # row 0 is the NaN row
        object.__setattr__(self, "fields", tuple(field.name for field in disk._tables[0].fields))
        self.read(mx.zeros((1,), mx.int32))

    def read(self, *batch):
        """Take in the rows of every id in `batch`; rows of earlier batches stay while there is room."""
        wanted = [np.asarray(value).reshape(-1) for _, value in tree_flatten(batch)
                  if isinstance(value, mx.array) and mx.issubdtype(value.dtype, mx.integer)]
        wanted = np.unique(np.concatenate([np.zeros(1, np.int64), *wanted]).astype(np.int64))
        wanted = wanted[(wanted >= 0) & (wanted < self.slots.size)]
        new = np.setdiff1d(wanted, self.held, assume_unique=True)
        if not new.size:
            return
        table = self.disk._tables[0]
        # A new size compiles the step again, so it only grows, by doubling.
        capacity = max(self[self.fields[0]].shape[0] if self.fields[0] in self else 0, 1 << int(wanted.size).bit_length(),
                       min(_HELD_ROWS, self.slots.size + 1))
        kept = self.held if self.held.size + new.size < capacity else np.intersect1d(self.held, wanted, assume_unique=True)
        at = self.slots[mx.array(kept.astype(np.int32))]
        buffers = table.buffers(new.size)
        self.disk._read(np.zeros(new.size, np.int64), new, buffers)
        for field, buffer in zip(table.fields, buffers):
            values = field.to_mx(buffer)
            missing = 0 if values.dtype == mx.uint32 else float("nan")
            row = lambda count: mx.full((count, *values.shape[1:]), missing, values.dtype)  # noqa: B023, E731
            old = [self[field.name][at]] if kept.size else []
            self[field.name] = mx.concatenate([row(1), *old, values, row(capacity - 1 - kept.size - new.size)])
        held, slots = np.concatenate([kept, new]), np.zeros(self.slots.size, np.int32)
        slots[held] = np.arange(1, held.size + 1)
        self.slots = mx.array(slots)
        mx.eval(self.parameters())
        object.__setattr__(self, "held", held)
        self.freeze()

    def __call__(self, x):
        try:
            mx.eval(x)
        except ValueError:  # traced
            at = self.slots[x]
            return self.disk._dequantized([self[field][at] for field in self.fields])
        return self.disk(x)


class NgramRowEmbedding(BatchRowEmbedding):
    def __init__(self, disk, owner):
        nn.Module.__init__(self)
        for name, value in (("disk", disk), ("owner", owner), ("held", np.zeros(0, np.int64)),
                            ("fields", tuple(field.name for field in disk._tables[0].fields))):
            object.__setattr__(self, name, value)
        self._take_in(np.zeros(1, np.int64))

    def read(self, *batch):
        tokens = [value for _, value in tree_flatten(batch)
                  if isinstance(value, mx.array) and value.ndim == 2 and mx.issubdtype(value.dtype, mx.integer)]
        ids = [_hashed_ids(self.owner, value) for value in tokens]
        if ids:
            ids = np.unique(np.concatenate([np.asarray(value).reshape(-1) for value in ids]))
            self._take_in(ids[(ids >= 0) & (ids < self.disk._offsets[-1])])

    def _take_in(self, wanted):
        new = np.setdiff1d(wanted, self.held, assume_unique=True)
        if not new.size:
            return
        capacity = max(self.ids.size if "ids" in self else _HELD_NGRAMS, 1 << int(wanted.size - 1).bit_length())
        room = self.held.size + new.size <= capacity
        kept = np.arange(self.held.size) if room else np.flatnonzero(np.isin(self.held, wanted, assume_unique=True))
        ids = np.concatenate([self.held[kept], new])
        order = np.argsort(ids)
        shard = np.searchsorted(self.disk._offsets, new, side="right") - 1
        buffers = self.disk._tables[0].buffers(new.size)
        self.disk._read(shard, new - self.disk._offsets[shard], buffers)
        at = mx.array(np.concatenate([[0], order + 1]).astype(np.int32))  # row 0 is the row of an id nobody read
        for field, buffer in zip(self.disk._tables[0].fields, buffers):
            values = field.to_mx(buffer)
            missing = 0 if values.dtype == mx.uint32 else float("nan")
            row = lambda count: mx.full((count, *values.shape[1:]), missing, values.dtype)  # noqa: B023, E731
            old = [self[field.name][mx.array(kept.astype(np.int32)) + 1]] if kept.size else []
            rows = mx.concatenate([row(1), *old, values])[at]
            self[field.name] = mx.concatenate([rows, row(capacity - ids.size)]) if capacity > ids.size else rows
        held = ids[order]
        self.ids = mx.array(np.concatenate([held, np.full(capacity - held.size, _NO_ROW)]))
        mx.eval(self.parameters())
        object.__setattr__(self, "held", held)
        self.freeze()

    def __call__(self, x):
        if _is_traced(x):
            ids, at, step = x.astype(mx.int64), mx.zeros(x.shape, mx.int32), self.ids.size // 2
            while step:
                at = mx.where(self.ids[at + step - 1] < ids, at + step, at)
                step //= 2
            at = mx.where(self.ids[at] == ids, at + 1, 0)
            return self.disk._shaped(self.disk._dequantized([self[field][at] for field in self.fields]), x)
        return self.disk(x)


class _Ids(Exception):
    pass


def _hashed_ids(owner, tokens):
    """The rows `owner`, a model's n-gram embedding, looks up for `tokens`: its own code runs, up to the lookup."""
    def stop(ids):
        raise _Ids(ids)

    class Hashing:
        ngram_embedding = staticmethod(stop)

        def __getattr__(self, name):
            return getattr(owner, name)

    try:
        type(owner).__call__(Hashing(), tokens, None)
    except _Ids as found:
        return found.args[0]
    raise TypeError(f"{type(owner).__name__} looked up no rows")


def _as_stored(table, module):
    """Whether `module` still holds the checkpoint's rows: an earlier run may have trained them."""
    step = max(1, _COMPARED_BYTES // sum(field.row_bytes for field in table.fields))
    for start in range(0, table.rows, step):
        same = [mx.array_equal(field.to_mx(field.map[start:start + step]), module[field.name][start:start + step])
                for field in table.fields]
        if not all(value.item() for value in same):
            return False
    return True


def reads_batch_rows(model, step):
    tables = getattr(model, "_unsloth_batch_rows", None)
    if tables is None:
        return step

    @functools.wraps(step)
    def call(*args, **kwargs):
        for table in tables.on_disk():
            table.read(args, kwargs)
        return step(*args, **kwargs)
    return call


class BatchRowTables:
    """Per-layer tables of a training run, moved to the checkpoint when memory runs short."""

    def __init__(self, model, sites, limit, report, forced):
        self.model, self.sites, self.limit, self.report, self.forced = model, sites, limit, report, forced
        self.moved, self.short, self.slow, self.swapped = [], 0, False, None
        self.unread = bool(getattr(model, "_unsloth_unread_tables", ()))  # tables that never fitted do not come back
        self.size = sum(value.nbytes for _, module in sites for _, value in tree_flatten(module.parameters()))
        self.read_s = self.train_s = 0.0
        self.steps, self.clock = 0, time.perf_counter()
        _PEAK.mark()

    def on_disk(self):
        return [replacement for _, _, replacement, _ in self.moved]

    def _fits(self):
        from ._memory import _swapped_bytes

        # Free memory and compression do not tell: only a run that is too large keeps writing to swap.
        swapped, before = _swapped_bytes(), self.swapped
        self.swapped = swapped
        self.short = self.short + 1 if before is not None and swapped - before > _SWAPPED_SHARE * self.size else 0
        return _PEAK.since_mark() <= self.limit and self.short < 2

    def after_step(self):
        now = time.perf_counter()
        if self.moved:
            self.steps, self.train_s = self.steps + 1, self.train_s + now - self.clock
            if not self.forced and not self.unread and self.steps >= 2 and self.read_s > max(_READ_SECONDS, _READ_SHARE * self.train_s):
                self.slow = True
                self.put_back()
                self.report("Unsloth: the disk of this checkpoint is slow, so the per-layer embeddings are back in memory.")
        elif not self.slow and (self.forced or not self._fits()):
            self.move()
        _PEAK.mark()
        self.clock = time.perf_counter()

    def move(self):
        from .offload import DiskEmbedding, _replace_module, _RowTable

        owners, unread = dict(self.model.named_modules()), getattr(self.model, "_unsloth_unread_tables", ())
        for path, module in self.sites:
            try:
                parts, quantization, store = _stored_parts(self.model._src_path, path, module)
                if parts is None:
                    continue
                tables = [_RowTable(store, names, 0, casts) for _, (names, casts) in parts]
                if path not in unread and not all(_as_stored(table, part) for table, (part, _) in zip(tables, parts)):
                    continue
                files = {store.specs[name][0]: None for _, (names, _) in parts for name in names.values()}
                files = {path: (store.fd(path), _stamp(store.fd(path))) for path in files}
                hashed = type(module).__name__ == "ShardedEmbedding"
                rows, dims = module["weight"].shape[0] if not hashed else 0, module.dims if hashed or quantization is not None else module["weight"].shape[-1]
                disk = DiskEmbedding(tables, quantization, dims, normalize_zero=hashed)
                object.__setattr__(disk, "_read", self._watched(disk._read, files))
                replacement = NgramRowEmbedding(disk, owners[path.rpartition(".")[0]]) if hashed else BatchRowEmbedding(disk, rows)
                lazy = _lazy(parts, store) if path not in unread else []
            except (OSError, KeyError, ValueError) as error:
                warnings.warn(f"Unsloth: kept the table at {path} in memory: {error}", stacklevel=2)
                continue
            _replace_module(self.model, path, replacement)
            for part, field, value in lazy:
                part[field] = value
            self.moved.append((path, module, replacement, files))
        self.slow = not self.moved  # nothing to try again
        if self.moved:
            mx.clear_cache()
            mx.reset_peak_memory()  # the trainer sizes its cache by the peak, which had the tables in it
            self.read_s, self.train_s, self.steps = 0.0, 0.0, 0
            size = sum(value.nbytes for _, module, *_ in self.moved for _, value in tree_flatten(module.parameters()))
            why = ("because Metal cannot hold one of them in a single buffer on this Mac." if any(_too_large(module) for _, module, *_ in self.moved)
                   else "as UNSLOTH_MLX_TRAIN_PLE_FROM_DISK=1 asks." if self.forced else
                   "because this Mac is short of memory for this run. UNSLOTH_MLX_TRAIN_PLE_FROM_DISK=0 keeps them in memory.")
            self.report(f"Unsloth: {size / 1e9:.2f} GB of embedding tables are now read from disk, a batch's rows at a time, {why}")

    def _watched(self, read, files):
        def call(*args, **kwargs):
            start = time.perf_counter()
            _raise_if_changed(files)
            try:
                return read(*args, **kwargs)
            except OSError as error:
                raise RuntimeError(f"Unsloth: cannot read the per-layer embeddings from {next(iter(files))} any more. Was its "
                                   "disk disconnected?") from error
            finally:
                self.read_s += time.perf_counter() - start
        return call

    def put_back(self):
        from .loader import _eval_in_chunks
        from .offload import _replace_module

        while self.moved:
            path, module, _, files = self.moved.pop()
            _replace_module(self.model, path, module)
            _raise_if_changed(files)
            if path not in getattr(self.model, "_unsloth_unread_tables", ()):
                _eval_in_chunks(module.parameters())


def _stored_parts(folder, path, module):
    from .offload import CheckpointTensors, _ple_parts

    if getattr(module, "weight_scale", None) is not None or getattr(module, "fused", None) is not None:
        return None, None, None
    store = CheckpointTensors(folder)
    parts, quantization, reason = _ple_parts(
        store, path, module, lambda _, dtype: dtype if mx.issubdtype(dtype, mx.floating) else None,
        converted=_left_unread(module))  # the load converts a table after it left it unread
    return (parts, quantization, store) if reason is None else (None, None, None)


def _lazy(parts, store):
    from .loader import _any_thread_streams, _default_streams

    with _default_streams(_any_thread_streams()):  # a save may bring them back on another thread
        found = [(part, field, mx.load(store.specs[name][0], format="safetensors")[name])
                 for part, (names, _) in parts for field, name in names.items()]
        return [(part, field, value if value.dtype == part[field].dtype else value.astype(part[field].dtype))
                for part, field, value in found]


def _too_large(module):
    """Whether Metal cannot hold a tensor of `module` in one buffer: Gemma 4 E2B's per-layer table takes 4.7 GB in 16-bit,
    and a Mac with 8 GB allows 3.8. Such a table is only ever read by rows."""
    limit = mx.device_info(mx.gpu).get("max_buffer_length") if _has_metal() else None
    return bool(limit) and any(value.nbytes > limit for _, value in tree_flatten(module.parameters()))


def tables_over_the_buffer_limit(model):
    return [path for path, module in _left_tables(model) if _too_large(module)] if isinstance(model, nn.Module) else []


def _left_unread(module):
    """Whether a load may leave `module` in the checkpoint: an n-gram table, or one too large to be read."""
    return type(module).__name__ == "ShardedEmbedding" or "_unsloth_unread" in module.__dict__ or _too_large(module)


def _left_tables(model):
    from .offload import ple_sites

    return [(path, module) for path, module in ple_sites(model) if _left_unread(module)]


def _bytes(module):
    return sum(value.nbytes for _, value in tree_flatten(module.parameters()))


def _setting():
    setting = os.environ.get("UNSLOTH_MLX_TRAIN_PLE_FROM_DISK", "auto").strip().lower()
    return {"0": "off", "1": "on"}.get(setting, setting)


def _stays_on_disk(tables, share, more=0):
    tables = list(tables)
    if any(_too_large(module) for module in tables):
        return True
    setting, size = _setting(), sum(_bytes(module) for module in tables if not module.__dict__["_unsloth_unread"]["read"])
    if setting in ("on", "off") or not size or not _has_metal():
        return setting == "on"
    limit = 0.85 * mx.device_info(mx.gpu)["max_recommended_working_set_size"]
    return mx.get_active_memory() + size + more > share * limit


def _run_bytes(model):
    return sum(value.size * (value.itemsize + 8) for _, value in tree_flatten(model.trainable_parameters()))


def _is_traced(ids):
    try:
        mx.eval(ids)
    except ValueError:
        return True
    return False


@functools.lru_cache(maxsize=None)
def _rows_until_read(native):
    """`native`, a sharded table a load left unread: a call reads it if it fits, else takes its own rows; so do the first few calls, for the trainer's probe."""
    def call(self, ids, *args, **kwargs):
        unread = self.__dict__["_unsloth_unread"]
        unread["rows"] += ids.size
        few = unread["rows"] <= _PROBED_ROWS
        if unread["disk"] is None and (few or _stays_on_disk([self], 1)):
            from .offload import DiskEmbedding, _RowTable

            parts, quantization, store = _stored_parts(unread["folder"], unread["path"], self)
            if parts is not None:
                tables = [_RowTable(store, names, 0, casts) for _, (names, casts) in parts]
                hashed = native.__name__ == "ShardedEmbedding"
                dims = self.dims if hashed or quantization is not None else self["weight"].shape[-1]
                unread["disk"] = DiskEmbedding(tables, quantization, dims, normalize_zero=hashed)
        if unread["disk"] is not None and (few or _stays_on_disk([self], 1)) and not _is_traced(ids):
            return unread["disk"](ids)
        read_ngram_tables(unread["model"]())
        return native.__call__(self, ids, *args, **kwargs)

    return type(native.__name__, (native,), {"__call__": call, "__module__": native.__module__,
                                             "__qualname__": native.__qualname__, "_unsloth_native": native})


def leave_ngram_tables(model, folder):
    paths = set()
    for path, module in _left_tables(model) if isinstance(model, nn.Module) else ():
        if "_unsloth_native" not in vars(type(module)) and _bytes(module) >= _MIN_TABLE_BYTES and _stored_parts(str(folder), path, module)[0] is not None:
            # A dict: a forward that is undone afterwards (`_call_restoring_module_state`) does not undo what it read.
            object.__setattr__(module, "_unsloth_unread", {
                "model": weakref.ref(model), "path": path, "folder": str(folder), "disk": None, "rows": 0, "read": False})
            module.__class__ = _rows_until_read(type(module))
            paths.add(path)
    return frozenset(paths)


def read_ngram_tables(model, share=None):
    unread = getattr(model, "_unsloth_unread_tables", ())
    found = {path: module for path, module in _left_tables(model) if path in unread and not _too_large(module)} if unread else {}
    if not found or share is not None and _stays_on_disk(found.values(), share):
        return
    from .loader import _read_modules

    _read_modules(list(found.values()), getattr(model, "_unsloth_unread_files", ()))
    for module in found.values():
        module.__class__ = vars(type(module)).get("_unsloth_native", type(module))
        module.__dict__["_unsloth_unread"].update(read=True, disk=None)
    model._unsloth_unread_tables = frozenset(unread) - found.keys()


def rows_to_save(model, dequantize=False):
    """`{name: function}` for `_write_safetensors`, for the tables of `model` that are too large to be read."""
    from .offload import _RowTable

    unread, found = getattr(model, "_unsloth_unread_tables", ()), {}
    for path, module in _left_tables(model) if unread else ():
        if path not in unread or not _too_large(module):
            continue
        parts, quantization, store = _stored_parts(module.__dict__["_unsloth_unread"]["folder"], path, module)
        for index, (_, (names, casts)) in enumerate(parts or ()):
            name = f"{path}.shards.{index}" if type(module).__name__ == "ShardedEmbedding" else path
            fields = _RowTable(store, names, 0, casts).fields
            dense = dequantize and quantization is not None
            for used in [fields] if dense else [[field] for field in fields]:
                def rows(used=used, quantization=quantization if dense else None):
                    step = max(1, _COPIED_BYTES // (used[0].row_bytes * (1 if quantization is None else 16 // quantization[1])))
                    for start in range(0, used[0].map.shape[0], step):
                        value, *scales = (field.to_mx(field.map[start:start + step]) for field in used)
                        if quantization is not None:
                            value = mx.dequantize(value, *scales, *([None] * (2 - len(scales))), *quantization)
                        mx.eval(value)
                        yield value
                found[f"{name}.{used[0].name}"] = rows
    return found


def forget_ngram_tables(model, saved_to):
    """After a save that read tables the load had left unread: leave them again, unless it wrote into their folder."""
    paths, model._unsloth_tables_read_to_save = getattr(model, "_unsloth_tables_read_to_save", ()), ()
    for path, module in _left_tables(model) if paths else ():
        folder = module.__dict__.get("_unsloth_unread", {}).get("folder")
        if path not in paths or os.path.realpath(folder) == os.path.realpath(saved_to):
            continue
        parts, _, store = _stored_parts(folder, path, module)
        for part, field, value in _lazy(parts, store) if parts is not None else ():
            part[field] = value
        model._unsloth_unread_tables |= leave_ngram_tables(model, folder)
    run = getattr(model, "_unsloth_batch_rows", None)
    if run is not None and getattr(model, "_unsloth_unread_tables", ()):
        run.move()


def _stamp(fd):
    stat = os.fstat(fd)
    return stat.st_size, stat.st_mtime_ns


def _raise_if_changed(files):
    """A deleted or replaced file stays readable through its descriptor; one that was written over does not."""
    for path, (fd, stamp) in files.items():
        if _stamp(fd) != stamp:
            raise RuntimeError(f"Unsloth: {path} was changed while a run read its per-layer embeddings from it. Load the model "
                               "again, and use UNSLOTH_MLX_TRAIN_PLE_FROM_DISK=0 if something has to write to that file.")


@contextlib.contextmanager
def tables_on_disk(model, report=print, generates=False):
    """A run that `generates` moves no per-layer tables unless forced: each token would wait for its row. Unread n-gram tables are read if they fit, else stay on disk."""
    from .offload import ple_sites

    setting = _setting()
    forced, folder = setting == "on", getattr(model, "_src_path", None)
    unread = getattr(model, "_unsloth_unread_tables", ())
    tables = [(path, module) for path, module in _left_tables(model) if path in unread] if unread else []
    if tables and (any(tree_flatten(module.trainable_parameters()) for _, module in tables)
                   or not _stays_on_disk([module for _, module in tables], _STEP_SHARE, _run_bytes(model))):
        read_ngram_tables(model)
        tables = []
    sites = []
    if setting != "off" and (forced or _has_metal() and not generates) and folder and os.path.isdir(str(folder)):
        sites = [(path, module) for path, module in (ple_sites(model) if isinstance(model, nn.Module) else ())
                 if not tree_flatten(module.trainable_parameters()) and (forced or _bytes(module) >= _MIN_TABLE_BYTES)]
    if not sites and not tables:
        yield None
        return
    limit = mx.device_info(mx.gpu)["max_recommended_working_set_size"] if not forced else float("inf")
    run = model._unsloth_batch_rows = BatchRowTables(model, tables or sites, limit, report, forced)
    try:
        if forced or tables:
            run.move()
        yield run
    finally:
        model._unsloth_batch_rows = None
        run.put_back()
