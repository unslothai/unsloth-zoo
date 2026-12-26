# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os

import pytest

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
_TINY_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def tiny_snapshot() -> str:
    from huggingface_hub import snapshot_download
    try:
        path = snapshot_download(TINY)
    except Exception as error:  # noqa: BLE001 - offline, rate limited
        pytest.skip(f"{TINY} unavailable: {type(error).__name__}: {error}")
    missing = [f for f in _TINY_FILES if not os.path.isfile(os.path.join(path, f))]
    if missing:
        pytest.skip(f"{TINY} only partly cached and the hub is unreachable: missing {missing}")
    return path
