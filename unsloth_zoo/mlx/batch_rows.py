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

"""Per-layer embedding tables read from the checkpoint while a model trains, one batch's rows at a time."""

import contextlib
import functools
import os
import time
import warnings

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from ._keep_layers import _PEAK


_MIN_TABLE_BYTES = 256 << 20
_COMPARED_BYTES = 64 << 20
_HELD_ROWS = 8192  # 41 MB for Gemma 4 E2B in 4-bit
_SWAPPED_SHARE = 0.2  # of the tables' size, in one step
_READ_SHARE, _READ_SECONDS = 0.1, 1.0  # a disk that takes more of the training time, and at least this long, is too slow


def _has_metal():
    return mx.metal.is_available()


class BatchRowEmbedding(nn.Module):
    """A frozen embedding whose table stays in the checkpoint. Ids it can see it looks up there; a compiled step, whose
    ids are traced, finds them among the rows `read` took in before the call. Ids it did not read give NaN."""

    def __init__(self, disk, ids):
        super().__init__()
        object.__setattr__(self, "disk", disk)
        object.__setattr__(self, "held", np.zeros(0, np.int64))
        self.slots = mx.zeros((ids,), mx.int32)  # row 0 is the NaN row
        object.__setattr__(self, "fields", tuple(field.name for field in disk._tables[0].fields))
        self.read(mx.zeros((1,), mx.int32))

    def read(self, *batch):
        """Take in the rows of every id in `batch`. Rows of earlier batches stay while there is room, so that a run reads
        the common words of its data from disk once."""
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
    """`step`, a compiled function of a batch, with the batch's rows read first while a table is on disk."""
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
    """The per-layer tables of a training run. They stay in memory until a step has needed more than the Mac has left,
    then in the checkpoint; and come back for good when that disk is slow, or for the time of a whole-model save."""

    def __init__(self, model, sites, limit, report, forced):
        self.model, self.sites, self.limit, self.report, self.forced = model, sites, limit, report, forced
        self.moved, self.short, self.slow, self.swapped = [], 0, False, None
        self.size = sum(value.nbytes for _, module in sites for _, value in tree_flatten(module.parameters()))
        self.read_s = self.train_s = 0.0
        self.steps, self.clock = 0, time.perf_counter()
        _PEAK.mark()

    def on_disk(self):
        return [replacement for _, _, replacement, _ in self.moved]

    def _fits(self):
        from ._memory import _swapped_bytes

        # Neither free memory nor compression tells: macOS fills memory with files, and compresses for some steps while a
        # run settles that then fits. Only a run that is too large keeps writing to swap, step after step.
        swapped, before = _swapped_bytes(), self.swapped
        self.swapped = swapped
        self.short = self.short + 1 if before is not None and swapped - before > _SWAPPED_SHARE * self.size else 0
        return _PEAK.since_mark() <= self.limit and self.short < 2

    def after_step(self):
        now = time.perf_counter()
        if self.moved:
            self.steps, self.train_s = self.steps + 1, self.train_s + now - self.clock
            if not self.forced and self.steps >= 2 and self.read_s > max(_READ_SECONDS, _READ_SHARE * self.train_s):
                self.slow = True
                self.put_back()
                self.report("Unsloth: the disk of this checkpoint is slow, so the per-layer embeddings are back in memory.")
        elif not self.slow and (self.forced or not self._fits()):
            self.move()
        _PEAK.mark()
        self.clock = time.perf_counter()

    def move(self):
        from .loader import _any_thread_streams, _default_streams
        from .offload import CheckpointTensors, DiskEmbedding, _ple_parts, _replace_module, _RowTable

        for path, module in self.sites:
            try:
                store = CheckpointTensors(self.model._src_path)
                parts, quantization, reason = _ple_parts(
                    store, path, module, lambda _, dtype: dtype if mx.issubdtype(dtype, mx.floating) else None)
                if reason is not None:
                    continue
                (_, (names, casts)), = parts
                table = _RowTable(store, names, 0, casts)
                if not _as_stored(table, module):
                    continue
                files = {store.specs[name][0]: None for name in names.values()}
                files = {path: (store.fd(path), _stamp(store.fd(path))) for path in files}
                rows, dims = module["weight"].shape[0], module.dims if quantization is not None else module["weight"].shape[-1]
                disk = DiskEmbedding([table], quantization, dims, normalize_zero=False)
                object.__setattr__(disk, "_read", self._watched(disk._read, files))
                replacement, lazy = BatchRowEmbedding(disk, rows), {}
                with _default_streams(_any_thread_streams()):  # a save may bring them back on another thread
                    for field, name in names.items():
                        value = mx.load(store.specs[name][0], format="safetensors")[name]
                        lazy[field] = value.astype(module[field].dtype) if value.dtype != module[field].dtype else value
            except (OSError, KeyError, ValueError) as error:
                warnings.warn(f"Unsloth: kept the table at {path} in memory: {error}", stacklevel=2)
                continue
            _replace_module(self.model, path, replacement)
            for field, value in lazy.items():
                module[field] = value
            self.moved.append((path, module, replacement, files))
        self.slow = not self.moved  # nothing to try again
        if self.moved:
            mx.clear_cache()
            mx.reset_peak_memory()  # the trainer sizes its cache by the peak, which had the tables in it
            self.read_s, self.train_s, self.steps = 0.0, 0.0, 0
            size = sum(value.nbytes for _, module, *_ in self.moved for _, value in tree_flatten(module.parameters()))
            self.report(
                f"Unsloth: this Mac is short of memory for this run, so {size / 1e9:.2f} GB of per-layer embeddings are now read "
                "from disk, a batch's rows at a time. UNSLOTH_MLX_TRAIN_PLE_FROM_DISK=0 keeps them in memory.")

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
            _eval_in_chunks(module.parameters())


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
    """Let a training run read its per-layer embedding tables from the checkpoint when they do not fit. A run that
    `generates` its batches does so only on request: each token waits for its row, 23% of a GRPO step on an M5 Max."""
    from .offload import ple_sites

    setting = os.environ.get("UNSLOTH_MLX_TRAIN_PLE_FROM_DISK", "auto").strip().lower()
    forced, folder = setting in ("1", "on"), getattr(model, "_src_path", None)
    sites = []
    if setting not in ("0", "off") and (forced or _has_metal() and not generates) and folder and os.path.isdir(str(folder)):
        sites = [(path, module) for path, module in (ple_sites(model) if isinstance(model, nn.Module) else ())
                 if type(module).__name__ != "ShardedEmbedding" and not tree_flatten(module.trainable_parameters())
                 and (forced or sum(value.nbytes for _, value in tree_flatten(module.parameters())) >= _MIN_TABLE_BYTES)]
    if not sites:
        yield None
        return
    limit = mx.device_info(mx.gpu)["max_recommended_working_set_size"] if not forced else float("inf")
    tables = model._unsloth_batch_rows = BatchRowTables(model, sites, limit, report, forced)
    try:
        if forced:
            tables.move()
        yield tables
    finally:
        model._unsloth_batch_rows = None
        tables.put_back()
