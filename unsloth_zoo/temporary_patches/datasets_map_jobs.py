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
import os

__all__ = ["patch_datasets_map_jobs"]

from .common import TEMPORARY_PATCHES


class _Job:
    """Arguments of one map worker, unpickled as a plain dict; `shared` holds the ones all workers get, already pickled."""

    def __init__(self, loads, shared, own):
        self.loads, self.shared, self.own = loads, shared, own

    def __reduce__(self):
        return self.loads, (self.shared,), None, None, iter(self.own.items())


def _share_common_arguments(pool, jobs):
    from multiprocess.pool import Pool
    from multiprocess.reduction import ForkingPickler
    if len(jobs) < 2 or not isinstance(pool, Pool) or not all("function" in job for job in jobs):
        return jobs
    first = jobs[0]
    common = {k: v for k, v in first.items() if all(k in job and job[k] is v for job in jobs)}
    if "function" not in common:
        return jobs
    try:
        shared = bytes(ForkingPickler.dumps(common))
    except Exception:
        return jobs  # the pool reports what cannot be pickled
    return [_Job(ForkingPickler.loads, shared, {k: v for k, v in job.items() if k not in common}) for job in jobs]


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

    @functools.wraps(original)
    def iflatmap_unordered(pool, func, *, kwargs_iterable):
        return original(pool, func, kwargs_iterable = _share_common_arguments(pool, list(kwargs_iterable)))

    iflatmap_unordered._unsloth_shared_map_jobs = True
    arrow_dataset.iflatmap_unordered = iflatmap_unordered
    return True


TEMPORARY_PATCHES.append(patch_datasets_map_jobs)
