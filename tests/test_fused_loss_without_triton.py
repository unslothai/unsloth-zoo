# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Without Triton the forward still scores the loss in chunks: building all logits took 7 GiB on Gemma 4 12B."""

import os
import subprocess
import sys

import pytest

_CHILD = """
import sys
if sys.argv[1] == "missing":
    sys.modules["triton"] = None
else:
    import types
    sys.modules["triton"] = types.ModuleType("triton")
    sys.modules["triton"].__version__ = sys.argv[1]
import ast
import importlib.util
path = importlib.util.find_spec("unsloth_zoo").submodule_search_locations[0] + "/compiler.py"
from packaging.version import Version
try:
    import triton
except ImportError:
    triton = None
node = next(n for n in ast.parse(open(path, encoding = "utf-8").read()).body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "OLD_TRITON_VERSION")
print("OLD", eval(ast.unparse(node.value)))
"""

_LOSS = """
import sys
sys.modules["triton"] = None
import torch
import torch.nn.functional as F
import unsloth_zoo
from unsloth_zoo.fused_losses import fused_linear
from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_fused_ce_loss
assert not fused_linear._HAS_TRITON
torch.manual_seed(0)
hidden, head = torch.randn(1, 40, 32), torch.randn(500, 32)
labels = torch.randint(0, 500, (1, 40)); labels[0, :7] = -100
a, b = hidden.clone().requires_grad_(True), hidden.clone().requires_grad_(True)
loss = unsloth_fused_ce_loss(None, a, head, None, labels, logit_softcapping = 30.0)
z = 30.0 * torch.tanh((b @ head.T) / 30.0)
want = F.cross_entropy(z[0, :-1], labels[0, 1:], ignore_index = -100)
loss.backward(); want.backward()
assert torch.allclose(loss, want, atol = 1e-5), (loss, want)
assert torch.allclose(a.grad, b.grad, atol = 1e-5)
print("LOSS OK")
"""


def _run(code, *args):
    env = dict(os.environ, UNSLOTH_IS_PRESENT = "1", UNSLOTH_COMPILE_DISABLE = "1", TORCHDYNAMO_DISABLE = "1")
    out = subprocess.run([sys.executable, "-c", code, *args], capture_output = True, text = True, env = env, timeout = 600)
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout


@pytest.mark.parametrize("version, old", [("missing", False), ("2.1.0", True), ("3.7.0", False)])
def test_only_an_installed_old_triton_turns_the_fused_loss_off(version, old):
    assert f"OLD {old}" in _run(_CHILD, version)


def test_the_fused_loss_is_right_without_triton():
    assert "LOSS OK" in _run(_LOSS)
