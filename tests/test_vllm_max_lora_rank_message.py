# SPDX-License-Identifier: AGPL-3.0-only
import pytest

from unsloth_zoo import vllm_utils


def test_unsupported_rank_error_names_the_supported_ranks(monkeypatch):
    monkeypatch.setattr(vllm_utils, "get_lora_supported_ranks", lambda: [8, 16, 32])
    with pytest.raises(RuntimeError) as info:
        vllm_utils.determine_max_lora_rank(64)
    assert "[8, 16, 32]" in str(info.value)
    assert "{possible_max_ranks}" not in str(info.value)
