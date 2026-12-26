# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import subprocess
import sys
import tempfile
import textwrap

import pytest


_RUNNER = textwrap.dedent(
    """
    import os, sys, tempfile
    from collections import defaultdict
    import torch
    from safetensors.torch import save_file, safe_open

    mode, outfile, B = sys.argv[1], sys.argv[2], int(sys.argv[3])

    torch.manual_seed(0)
    E, D, G = 2, 6, 4                  # dequant last dim = G*B*2
    blocks = torch.randint(0, 256, (E, D, G, B), dtype=torch.uint8)
    scales = torch.randint(120, 135, (E, D, G), dtype=torch.uint8)

    save_dir = tempfile.mkdtemp(prefix="mxfp4regr_")
    fname = "model-00001-of-00001.safetensors"
    kb = "model.layers.0.mlp.experts.gate_up_proj"
    save_file({kb + "_blocks": blocks, kb + "_scales": scales},
              os.path.join(save_dir, fname), metadata={"format": "pt"})

    if mode == "patched":
        from unsloth_zoo.temporary_patches.mxfp4 import patch_convert_moe_packed_tensors
        patch_convert_moe_packed_tensors()

    import unsloth_zoo.saving_utils as sv
    sv._merge_and_overwrite_lora_mxfp4(
        save_directory=save_dir,
        filename=fname,
        lora_weights=defaultdict(lambda: None),
        output_dtype=torch.bfloat16,
        model_class_name="GptOssForCausalLM",
    )
    with safe_open(os.path.join(save_dir, fname), framework="pt", device="cpu") as f:
        W = f.get_tensor(kb)
    torch.save(W.float().cpu(), outfile)
    print("SHAPE", tuple(W.shape))
    """
)


def _run(mode, outfile, B):
    env = dict(os.environ)
    r = subprocess.run(
        [sys.executable, "-c", _RUNNER, mode, outfile, str(B)],
        capture_output=True, text=True, env=env,
    )
    assert r.returncode == 0, f"mode={mode} failed:\nstdout={r.stdout}\nstderr={r.stderr}"
    return r.stdout


@pytest.mark.parametrize("B", [8, 16])
def test_mxfp4_export_layout_matches_with_and_without_cpu_variant(B):
    # transformers.integrations.mxfp4 needs ~4.55; the pin floor is older.
    pytest.importorskip("transformers.integrations.mxfp4")
    import torch
    with tempfile.TemporaryDirectory() as d:
        stock = os.path.join(d, "stock.pt")
        patched = os.path.join(d, "patched.pt")
        out_stock = _run("stock", stock, B)
        out_patched = _run("patched", patched, B)
        Ws = torch.load(stock)
        Wp = torch.load(patched)
        # The correct GPT-OSS layout is [E, G*B*2, D].
        assert tuple(Wp.shape) == (2, 8 * B, 6), (out_patched, Wp.shape)
        assert tuple(Ws.shape) == (2, 8 * B, 6), (
            "missing-_cpu export is double-transposed (wrong layout)", out_stock, Ws.shape,
        )
        assert torch.equal(Ws, Wp), "missing-_cpu export does not match the patched export"
