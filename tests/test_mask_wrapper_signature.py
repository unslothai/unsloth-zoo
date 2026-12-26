# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


import inspect

import transformers.masking_utils as masking_utils

from unsloth_zoo.temporary_patches.misc import patch_transformers_masks


def test_patched_mask_builders_expose_original_signature():
    patch_transformers_masks()
    for name in ("create_causal_mask", "create_sliding_window_causal_mask"):
        original = getattr(masking_utils, f"_unsloth_original_{name}")
        patched = getattr(masking_utils, name)
        assert patched is not original
        assert inspect.signature(patched) == inspect.signature(original)
        accepted = set(inspect.signature(patched).parameters)
        assert "config" in accepted and "attention_mask" in accepted
