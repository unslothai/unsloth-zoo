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

"""TRL maps whose result depends on where a batch starts give the same rows for any `dataset_num_proc`."""

import functools

__all__ = ["patch_datasets_map_same_rows"]

from .common import TEMPORARY_PATCHES

# KTO's mismatched pairs (TRL 1.x, 0.2x), and unpairing (KTO, BCO), which writes a batch's chosen rows, then its rejected.
_DEPEND_ON_THE_BATCH_START = {"add_kl_completion_ids", "_get_kl_dataset", "_unpair_row"}


def patch_datasets_map_same_rows():
    """Every worker of a map starts its own batches, so those rows followed the CPUs and the free RAM of a machine, and
    could differ between the ranks of a run. See dataset_utils.same_rows_when_packed."""
    try:
        from datasets import Dataset
    except Exception:
        return
    original = Dataset.map
    if getattr(original, "_unsloth_same_rows", False):
        return

    @functools.wraps(original)
    def map(self, function = None, *args, **kwargs):
        if (
            type(self) is Dataset
            and getattr(function, "__name__", None) in _DEPEND_ON_THE_BATCH_START
            and not getattr(self, "_unsloth_batches_aligned", False)
        ):
            from unsloth_zoo.dataset_utils import same_rows_when_packed
            self = same_rows_when_packed(self)
            return self.map(function, *args, **kwargs)
        return original(self, function, *args, **kwargs)

    map._unsloth_same_rows = True
    Dataset.map = map
    return True


TEMPORARY_PATCHES.append(patch_datasets_map_same_rows)
