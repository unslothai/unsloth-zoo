# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from .utils import (
    HAS_FLEX_ATTENTION,
    FLEX_ATTENTION_BLOCK_SIZE,
    flex_attention,
    create_block_mask_cached,
    causal_mask,
    generate_sliding_window_mask,
)

if HAS_FLEX_ATTENTION:
    from .attention_sink import (
        old_flex_attention_with_sink,
        flex_attention_with_sink,
        is_flex_attention_decoding,
        flex_attention_with_sink_decoding,
        flex_attention_add_sinks,
        flex_attention_with_sink_inference,
        flash_attention_left_padded,
    )
else:
    old_flex_attention_with_sink = None
    flex_attention_with_sink = None
    flex_attention_with_sink_inference = None
