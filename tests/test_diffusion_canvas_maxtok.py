# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import pytest

from unsloth_zoo.diffusion_studio.visual_engine import _canvas_maxtok


@pytest.mark.parametrize(
    "value, expected",
    [
        (0, 0),
        (1, 1),
        (4096, 4096),
        (8192, 8192),
        (8193, 0),
        (32768, 0),
        (262144, 0),
    ],
)
def test_canvas_maxtok_defers_oversized_to_autosize(value, expected):
    assert _canvas_maxtok(value) == expected


def test_canvas_maxtok_coerces_str():
    assert _canvas_maxtok("4096") == 4096
    assert _canvas_maxtok("99999") == 0
