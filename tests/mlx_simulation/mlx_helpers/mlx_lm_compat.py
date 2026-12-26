# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations


def load(repo_path, *args, **kwargs):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo_path, **{
        k: v for k, v in kwargs.items() if k in ("trust_remote_code", "revision")
    })
    model = AutoModelForCausalLM.from_pretrained(repo_path, **{
        k: v for k, v in kwargs.items()
        if k in ("trust_remote_code", "revision", "torch_dtype")
    })
    return model, tokenizer
