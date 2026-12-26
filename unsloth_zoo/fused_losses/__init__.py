# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from .cross_entropy_loss import *
from .forward_adapter import EMPTY_LOGITS, unsloth_fused_lm_head_loss
from .forward_install import (
    install_modeling_import_hook,
    install_for_module,
    install_for_class,
    register_canonical,
    audit,
    is_enabled,
    mark_model,
    require_model_marker,
)
from .chunked_logprob import (
    UnslothChunkedLogProbs,
    UnslothChunkedCE,
    unsloth_chunked_ce_loss,
    unsloth_chunked_logprobs,
    unsloth_masked_logprobs,
    chunked_logprob_rows,
)
