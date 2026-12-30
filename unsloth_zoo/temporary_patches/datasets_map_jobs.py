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

import functools
import inspect
import io
import os

__all__ = ["patch_datasets_map_jobs"]

from .common import TEMPORARY_PATCHES

# A worker holds the shared bytes and what they unpickle to for a moment, so large closures go the usual way.
_MAX_SHARED_BYTES = 128 << 20


class _Job:
    """Arguments of one map worker, unpickled as a plain dict; `shared` holds the ones all workers get, already pickled."""

    def __init__(self, loads, shared, own):
        self.loads, self.shared, self.own = loads, shared, own

    def __reduce__(self):
        return self.loads, (self.shared,), None, None, iter(self.own.items())


class _Buffer(io.BytesIO):
    def write(self, data):
        if self.tell() + len(data) > _MAX_SHARED_BYTES:
            raise OverflowError("too large to share")
        return super().write(data)


def _refuse(value):
    raise TypeError(f"{type(value).__name__} is handed to one worker at a time")


def _pickle_once(value):
    from multiprocess.reduction import ForkingPickler
    buffer = _Buffer()
    pickler = ForkingPickler(buffer)
    # Pipes and sockets pickle to a ticket that a single worker can redeem.
    one_use = [t for t in ForkingPickler._extra_reducers if t.__module__ not in ("builtins", "functools", "array")]
    pickler.dispatch_table = {**pickler.dispatch_table, **dict.fromkeys(one_use, _refuse)}
    pickler.dump(value)
    return buffer.getvalue()


def _share_common_arguments(pool, jobs):
    """Yields the jobs, so that nothing here holds the pickled bytes once the pool has sent them."""
    from multiprocess.pool import Pool
    from multiprocess.reduction import ForkingPickler
    common = {}
    if (
        len(jobs) > 1 and isinstance(pool, Pool) and all("function" in job for job in jobs)
        # A with_transform function may share objects with the mapped one.
        and all(getattr(job.get("shard"), "_format_type", None) != "custom" for job in jobs)
    ):
        common = {k: v for k, v in jobs[0].items() if all(k in job and job[k] is v for job in jobs)}
    shared = None
    if "function" in common:
        try:
            shared = _pickle_once(common)
        except Exception:
            pass  # sent as before; the pool reports what cannot be pickled
    for job in jobs:
        yield job if shared is None else _Job(ForkingPickler.loads, shared, {k: v for k, v in job.items() if k not in common})


def patch_datasets_map_jobs():
    """Dataset.map(num_proc = N) pickles its function, with the whole tokenizer, N times in a row: pickle it once."""
    if os.environ.get("UNSLOTH_SHARED_MAP_JOBS", "1") == "0":
        return
    try:
        from datasets import arrow_dataset
        original = arrow_dataset.iflatmap_unordered
    except Exception:
        return
    if getattr(original, "_unsloth_shared_map_jobs", False):
        return
    if list(inspect.signature(original).parameters) != ["pool", "func", "kwargs_iterable"]:
        return

    @functools.wraps(original)
    def iflatmap_unordered(pool, func, *, kwargs_iterable):
        return original(pool, func, kwargs_iterable = _share_common_arguments(pool, list(kwargs_iterable)))

    iflatmap_unordered._unsloth_shared_map_jobs = True
    arrow_dataset.iflatmap_unordered = iflatmap_unordered
    return True


TEMPORARY_PATCHES.append(patch_datasets_map_jobs)
