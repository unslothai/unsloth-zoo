# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Forced float32 Gemma4RMSNorm must read the epsilon under both transformers spellings (`eps`, `variance_epsilon` >= 5.25)."""

import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPT = r'''
import json, os, torch
import unsloth_zoo, unsloth_zoo.temporary_patches
from unsloth_zoo.temporary_patches.common import TEMPORARY_PATCHES
assert unsloth_zoo.__file__.startswith(os.environ["REPO"]), unsloth_zoo.__file__
try:
    import transformers.models.gemma4.modeling_gemma4 as g
except Exception:
    print("RESULT " + json.dumps({"skip": "no gemma4"})); raise SystemExit
for fn in TEMPORARY_PATCHES:
    try:
        fn()
    except Exception:
        pass
assert "gemma4_float32" in g.Gemma4RMSNorm.forward.__code__.co_filename, "float32 patches not applied"
res = {}
x = torch.randn(3, 16, generator = torch.Generator().manual_seed(0)).half()
for attr in ("eps", "variance_epsilon"):
    for with_scale in (True, False):
        norm = g.Gemma4RMSNorm(16, eps = 0.5, with_scale = with_scale).half()
        norm.__dict__.pop("eps", None); norm.__dict__.pop("variance_epsilon", None)
        setattr(norm, attr, 0.5)
        if with_scale:
            with torch.no_grad(): norm.weight.copy_(torch.linspace(0.5, 1.5, 16))
        xf = x.float()
        ref = xf * torch.pow(xf.pow(2).mean(-1, keepdim = True) + 0.5, -0.5)
        if with_scale: ref = ref * norm.weight.float()
        try:
            out = norm(x).float()
            res[f"{attr}-{with_scale}"] = float((out - ref).abs().max())
        except Exception as e:
            res[f"{attr}-{with_scale}"] = f"{type(e).__name__}: {e}"
print("RESULT " + json.dumps(res))
'''


def test_forced_float32_gemma4_rmsnorm_reads_both_epsilon_spellings(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    env.update(HF_HUB_OFFLINE = "1", REPO = REPO, UNSLOTH_COMPILE_LOCATION = str(tmp_path / "ucc"),
               PYTHONPATH = os.pathsep.join(p for p in (REPO, os.environ.get("PYTHONPATH")) if p),
               CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1", UNSLOTH_ALLOW_CPU = "1",
               UNSLOTH_ZOO_DISABLE_GPU_INIT = "1", UNSLOTH_FORCE_FLOAT32 = "1", TORCHDYNAMO_DISABLE = "1")
    proc = subprocess.run([sys.executable, "-c", SCRIPT], env = env, cwd = tmp_path, capture_output = True, text = True, timeout = 900)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    res = json.loads(lines[-1][len("RESULT "):])
    if "skip" in res:
        import pytest
        pytest.skip(res["skip"])
    for key, err in res.items():
        # eps = 0.5 makes a dropped or default (1e-6) epsilon miss the reference by far more than fp16 rounding.
        assert isinstance(err, float) and err < 1e-2, (key, err)
