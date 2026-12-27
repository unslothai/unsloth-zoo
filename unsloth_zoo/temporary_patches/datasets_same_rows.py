# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import functools

__all__ = ["patch_datasets_map_same_rows"]

from .common import TEMPORARY_PATCHES

# Maps whose rows depend on where a batch starts: KTO's mismatched pairs, and unpairing (a batch's chosen rows, then its rejected).
_DEPEND_ON_THE_BATCH_START = {"add_kl_completion_ids", "_get_kl_dataset", "_unpair_row"}


def patch_datasets_map_same_rows():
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
