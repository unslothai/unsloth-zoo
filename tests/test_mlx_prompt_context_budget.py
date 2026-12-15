# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent

# A fresh interpreter: real MLX on Apple Silicon, else the torch simulation, which must not leak into other test files.
_SCRIPT = textwrap.dedent(
    """
    import sys
    try:
        import mlx.core as mx
    except ImportError:
        try:
            import torch
        except ImportError:
            print("SKIP")
            raise SystemExit(0)
        sys.path.insert(0, sys.argv[1])
        from mlx_simulation import simulate_mlx_on_torch
        simulate_mlx_on_torch()
        import mlx.core as mx
    from unsloth_zoo.mlx.speculative import _PromptContexts

    def stored(dtype, max_bytes):
        contexts = _PromptContexts(max_bytes)
        contexts.complete(None, list(range(10)), mx.zeros((1, 10, 3), dtype), 4)
        return len(contexts._entries)

    # 4 rows x 3 features at the element size, plus 10 token ids of 8 bytes.
    for dtype, size in ((mx.float32, 4), (mx.float16, 2), (mx.bfloat16, 2)):
        budget = 4 * 3 * size + 8 * 10
        assert stored(dtype, budget) == 1, (dtype, budget)
        assert stored(dtype, budget - 1) == 0, (dtype, budget - 1)
    print("OK")
    """
)


def test_prompt_context_cache_budget_counts_element_bytes():
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(_TESTS)],
        capture_output = True,
        text = True,
        timeout = 600,
        cwd = _TESTS.parent,
    )
    if result.returncode == 0 and result.stdout.strip().endswith("SKIP"):
        pytest.skip("needs real MLX or torch for the simulation")
    assert result.returncode == 0 and result.stdout.strip().endswith("OK"), result.stdout[-2000:] + result.stderr[-4000:]
