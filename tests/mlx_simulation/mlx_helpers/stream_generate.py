# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Stub token stream that runs no real model by default."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class _GenerationResponse:
    token: int
    text: str
    finish_reason: str | None = None


def stream_generate(model, tokenizer, prompt, *,
                    max_tokens: int = 100,
                    sampler=None,
                    logits_processors=None,
                    **kwargs):
    if os.environ.get("UNSLOTH_MLX_SIM_REAL_GENERATE", "0") == "1":
        yield from _real_stream_generate(model, tokenizer, prompt,
                                         max_tokens=max_tokens, **kwargs)
        return

    for i in range(min(max_tokens, 8)):
        yield _GenerationResponse(token=100 + i, text=f" tok{i}")
    yield _GenerationResponse(token=2, text="", finish_reason="stop")


def vlm_stream_generate(model, processor, prompt, image=None, *,
                        max_tokens: int = 100,
                        **kwargs):
    if os.environ.get("UNSLOTH_MLX_SIM_REAL_GENERATE", "0") == "1":
        yield from _real_stream_generate(model, processor, prompt,
                                         max_tokens=max_tokens, **kwargs)
        return
    for i in range(min(max_tokens, 8)):
        yield _GenerationResponse(token=200 + i, text=f" img-tok{i}")
    yield _GenerationResponse(token=2, text="", finish_reason="stop")


def _real_stream_generate(model, tokenizer, prompt, *, max_tokens, **kwargs):
    raise NotImplementedError(
        "mlx-shim: UNSLOTH_MLX_SIM_REAL_GENERATE=1 path not implemented yet "
        "(Phase 5)."
    )
