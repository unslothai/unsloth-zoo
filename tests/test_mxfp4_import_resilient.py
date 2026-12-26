# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import subprocess
import sys
import textwrap

import pytest


def test_convert_moe_packed_tensors_survives_missing_cpu_variant():
    pytest.importorskip("transformers.integrations.mxfp4")
    # A fresh process has no unsloth-injected _cpu.
    code = textwrap.dedent(
        """
        import transformers.integrations.mxfp4 as m
        from unsloth_zoo import saving_utils as sv
        base_in_stock = hasattr(m, "convert_moe_packed_tensors")
        # With the split import, saving_utils captures the base function whenever transformers
        # exposes it, regardless of whether the Unsloth-only _cpu variant is present.
        assert (sv.convert_moe_packed_tensors is not None) == base_in_stock, (
            "convert_moe_packed_tensors", sv.convert_moe_packed_tensors, "base_in_stock", base_in_stock,
        )
        print("OK")
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, f"stdout={r.stdout}\nstderr={r.stderr}"
    assert "OK" in r.stdout
