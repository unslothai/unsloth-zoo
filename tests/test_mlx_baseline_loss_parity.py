# SPDX-License-Identifier: AGPL-3.0-only
# Source is pinned because the torch MLX shim cannot check numerical parity.

from __future__ import annotations

import inspect
import re
import textwrap

import pytest


@pytest.fixture(autouse=True, scope="module")
def _install_mlx_shim():
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()


def _labels_none_block():
    from unsloth_zoo.mlx import utils
    src = inspect.getsource(utils.make_baseline_loss_fn)
    m = re.search(
        r"if labels is None:\s*\n(.*?)(?:# labels-aware path|else:\s*\n)",
        src,
        flags=re.DOTALL,
    )
    assert m, "make_baseline_loss_fn must keep a `labels is None` fast path"
    raw = textwrap.dedent(m.group(1))
    code_lines = []
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        code_lines.append(line)
    return "\n".join(code_lines)


def test_no_fp32_mask_cast_in_fast_path():
    block = _labels_none_block()
    bad_patterns = (
        r"length_mask\.astype\(mx\.float32\)",
        r"mask\s*=\s*[^=]*\.astype\(mx\.float32\)",
    )
    for pat in bad_patterns:
        assert not re.search(pat, block), (
            f"labels=None fast path must not contain `{pat}`; "
            "matches mlx-lm requires a bool mask."
        )


def test_no_safe_targets_where_in_fast_path():
    block = _labels_none_block()
    assert "mx.where" not in block, (
        "labels=None fast path must not include mx.where on targets; "
        "mlx-lm's default_loss does not call mx.where."
    )
    assert "safe_targets" not in block, (
        "labels=None fast path must use `targets` directly; "
        "`safe_targets = mx.where(...)` belongs only to the labels-aware path."
    )


def test_no_safe_token_denominator_in_fast_path():
    block = _labels_none_block()
    assert "_safe_token_denominator" not in block, (
        "labels=None fast path must divide by raw ntoks for mlx-lm parity. "
        "_safe_token_denominator is fine on the labels-aware path."
    )


def test_fast_path_returns_ce_and_ntoks_in_that_order():
    block = _labels_none_block()
    m = re.search(r"return\s+(\w+),\s*(\w+)", block)
    assert m, "labels=None fast path must return a (loss, ntoks) tuple"
    loss_name, ntoks_name = m.group(1), m.group(2)
    assert ntoks_name in ("ntoks", "n_toks", "ntokens"), (
        f"second return value name should look like a token count, got "
        f"{ntoks_name!r}"
    )


def test_labels_aware_path_still_uses_safe_targets():
    from unsloth_zoo.mlx import utils
    src = inspect.getsource(utils.make_baseline_loss_fn)
    # This path is after the fast path's return, so read full source.
    assert "mx.where" in src, (
        "make_baseline_loss_fn must still call mx.where on the labels-aware path"
    )
    assert "safe_targets" in src, "labels-aware path must keep safe_targets"
