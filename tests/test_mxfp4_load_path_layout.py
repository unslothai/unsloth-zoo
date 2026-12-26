# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import subprocess
import sys
import textwrap

import pytest


# Golden is captured before the patch, so it follows the installed transformers.
_PROBE = textwrap.dedent(
    """
    import inspect
    import torch
    import transformers
    import transformers.integrations.mxfp4 as m

    if not hasattr(m, "dequantize_convertops"):
        print("SKIP no dequantize_convertops (pre-5.0 ConversionOps path)")
        raise SystemExit(0)

    # Arity-agnostic. transformers 5.0.0 declares
    # (blocks, scales, target_device); 5.1.0 and newer declare (blocks, scales).
    # Hardcoding two positionals made this probe die on 5.0.0 with "missing 1
    # required positional argument: 'target_device'" while capturing the golden,
    # i.e. it went red before it could measure the corruption it exists to detect.
    # Mirror Mxfp4Dequantize.convert, which passes the blocks' own device.
    # 5.23 declares (blocks, scales, dtype) and passes the dtype of the parameter the experts load into.
    _PARAMS = tuple(inspect.signature(m.dequantize_convertops).parameters)

    def _call(fn, blocks, scales):
        if _PARAMS == ("blocks", "scales", "dtype"):
            return fn(blocks, scales, torch.bfloat16)
        if len(_PARAMS) >= 3:
            return fn(blocks, scales, blocks.device)
        return fn(blocks, scales)

    E, D, G, B = 2, 4, 3, 16
    torch.manual_seed(0)
    blocks = torch.randint(0, 255, (E, D, G, B), dtype=torch.uint8)
    scales = torch.full((E, D, G), 127, dtype=torch.uint8)

    golden = _call(m.dequantize_convertops, blocks.clone(), scales.clone()).clone()

    from unsloth_zoo.temporary_patches.mxfp4 import patch_convert_moe_packed_tensors
    patch_convert_moe_packed_tensors()

    after = _call(m.dequantize_convertops, blocks.clone(), scales.clone())

    # .cpu(): zoo's convert_moe_packed_tensors moves inputs to the accelerator when
    # one is present, which is intended and irrelevant to the layout being checked.
    got, want = tuple(after.shape), tuple(golden.shape)
    if got != want:
        print(
            "FAIL transformers %s: loader got %s, stock transformers gives %s. "
            "Zoo's un-transposed convert_moe_packed_tensors reached the loader with "
            "nothing restoring transpose(1, 2), so GPT-OSS loads with dims 1 and 2 "
            "swapped." % (transformers.__version__, got, want)
        )
        raise SystemExit(1)
    if not torch.equal(after.cpu(), golden.cpu()):
        print("FAIL transformers %s: shape %s matches but values differ"
              % (transformers.__version__, got))
        raise SystemExit(1)
    print("OK transformers %s: loader layout %s matches stock"
          % (transformers.__version__, got))
    """
)


def test_mxfp4_load_path_layout_matches_stock_transformers():
    pytest.importorskip("transformers.integrations.mxfp4")
    env = dict(os.environ)
    env["UNSLOTH_ALLOW_CPU"] = "1"
    # UNSLOTH_ZOO_DISABLE_GPU_INIT skips the unsloth requirement; UNSLOTH_ALLOW_CPU allows no GPU.
    env["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = "1"
    r = subprocess.run(
        [sys.executable, "-c", _PROBE], capture_output=True, text=True, env=env,
    )
    if "SKIP" in r.stdout:
        pytest.skip(r.stdout.strip().split("SKIP", 1)[1].strip())
    assert r.returncode == 0, f"stdout={r.stdout}\nstderr={r.stderr}"
    assert "OK" in r.stdout, f"stdout={r.stdout}\nstderr={r.stderr}"
