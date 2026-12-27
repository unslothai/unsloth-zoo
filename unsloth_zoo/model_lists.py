# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

__all__ = ["FORCE_FLOAT32"]


FORCE_FLOAT32 = [
    "embedding_gemma2",
    "embedding_gemma2_text",
    "gemma3,",     # the comma stops gemma3 prefix-matching gemma3n
    "gemma3text",
    "gemma3n",
    "gemma4",
    "gemma4text",
    "glm4_moe",
    "glm4_moe_lite",
    "gpt_oss",
    "qwen3_5",
    "qwen3_moe",
]
