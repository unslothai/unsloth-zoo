# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import pathlib

_ROOT = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo"


def test_compile_options_and_inductor_config_skip_cuda_knobs():
    src = (_ROOT / "temporary_patches" / "common.py").read_text()
    assert '"cuda.compile_opt_level"' not in src and '"cuda.enable_cuda_lto"' not in src
    src = (_ROOT / "patching_utils.py").read_text()
    assert "config.cuda.enable_cuda_lto" not in src and "config.cuda.compile_opt_level" not in src
