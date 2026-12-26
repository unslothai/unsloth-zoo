# SPDX-License-Identifier: AGPL-3.0-only
# +1 keeps a full input after the [:, :-1] shift.

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True, scope="module")
def _install_mlx_shim():
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()


def _mlx_lm_padded_len(max_len, pad_to=32):
    """Mirrors mlx_lm/tuner/trainer.py:158."""
    return 1 + pad_to * ((max_len + pad_to - 1) // pad_to)


def _zoo_padded_len(max_len, pad_multiple=32):
    return 1 + ((max_len + pad_multiple - 1) // pad_multiple) * pad_multiple


@pytest.mark.parametrize(
    "max_len, expected",
    [
        (1, 33),
        (14, 33),
        (31, 33),
        (32, 33),
        (33, 65),
        (63, 65),
        (64, 65),
        (65, 97),
        (97, 129),
        (128, 129),
        (129, 161),
    ],
)
def test_zoo_padding_matches_mlx_lm(max_len, expected):
    assert _zoo_padded_len(max_len) == expected
    assert _mlx_lm_padded_len(max_len) == expected
    assert _zoo_padded_len(max_len) == _mlx_lm_padded_len(max_len)


def test_padding_formula_includes_plus_one():
    from unsloth_zoo.mlx import trainer
    from unsloth_zoo.mlx.utils import _finite_text_pad_width as width

    m = trainer._PAD_MULTIPLE
    assert [
        width(m, pad_to_multiple=m, max_seq_length=10_000),
        width(m - 1, pad_to_multiple=m, max_seq_length=10_000),
        width(m + 1, pad_to_multiple=m, max_seq_length=10_000),
        width(m + 1, pad_to_multiple=m, max_seq_length=20),
        width(0, pad_to_multiple=m, minimum_width=2, max_seq_length=64),
        width(5, max_seq_length=64),
        width(100, max_seq_length=64),
    ] == [1 + m, 1 + m, 1 + 2 * m, 20, 2, 5, 64]


def test_pad_multiple_constant_still_32():
    from unsloth_zoo.mlx import trainer
    assert trainer._PAD_MULTIPLE == 32
