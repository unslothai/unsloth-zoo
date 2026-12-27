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
a, b = hidden.clone().requires_grad_(True), hidden.double().requires_grad_(True)
loss = unsloth_fused_ce_loss(None, a, head, None, labels, logit_softcapping = 30.0)
z = 30.0 * torch.tanh((b @ head.double().T) / 30.0)
want = F.cross_entropy(z[0, :-1], labels[0, 1:], ignore_index = -100)
loss.backward(); want.backward()
torch.testing.assert_close(loss.double(), want, rtol = 1e-5, atol = 1e-5)
torch.testing.assert_close(a.grad.double(), b.grad, rtol = 1e-5, atol = 1e-5)
print("LOSS OK")
"""

# Gemma 2: the import hook, which needs no Triton either, does not fuse a forward that softcaps its logits.
_COMPILED = """
import sys
sys.modules["triton"] = None
import torch
from transformers import Gemma2Config
from transformers.models.gemma2 import modeling_gemma2
config = Gemma2Config(vocab_size = 128, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                      num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8, attn_implementation = "eager")
torch.manual_seed(0)
ids = torch.randint(3, 128, (2, 24))
labels = ids.clone(); labels[0, :9] = -100
heads = []

def custom(logits, labels, vocab_size = None, **_):
    return logits.float().logsumexp(-1).mean()

def steps(model):
    model.lm_head.register_forward_hook(lambda *_: heads.append(1))
    out, built = [], []
    for kwargs, loss_function in (({}, None), ({"num_items_in_batch": torch.tensor(77)}, None), ({}, custom)):
        heads.clear()
        model.zero_grad()
        if loss_function is not None: model.loss_function = loss_function
        loss = model(input_ids = ids, labels = labels, **kwargs).loss
        loss.backward()
        out += [loss.detach()] + [p.grad.clone() for p in model.parameters()]
        built.append(len(heads))
    return out, built

stock = modeling_gemma2.Gemma2ForCausalLM(config).float()
want, built = steps(stock)
assert built == [1, 1, 1]
import unsloth_zoo.compiler as compiler
from unsloth_zoo.fused_losses.forward_install import mark_model
compiler.unsloth_compile_transformers("gemma2", fast_lora_forwards = False, import_from_cache = False)
model = modeling_gemma2.Gemma2ForCausalLM(config).float()
model.load_state_dict(stock.state_dict())
mark_model(model)
got, built = steps(model)
assert built == [0, 0, 1], built
for a, b in zip(got, want, strict = True):
    torch.testing.assert_close(a, b, rtol = 1e-4, atol = 1e-6)
print("COMPILED OK")
"""


def _run(code, *args, cwd = None):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, UNSLOTH_IS_PRESENT = "1", UNSLOTH_COMPILE_DISABLE = "1", TORCHDYNAMO_DISABLE = "1")
    # With several CPU threads the first torch.tanh of a process is sometimes off by 4e-5, in plain PyTorch too.
    env.update(OMP_NUM_THREADS = "1", MKL_NUM_THREADS = "1")
    env["PYTHONPATH"] = os.pathsep.join([root, os.environ.get("PYTHONPATH", "")])
    out = subprocess.run([sys.executable, "-c", code, *args], capture_output = True, text = True, encoding = "utf-8",
                         errors = "replace", env = env, cwd = cwd, timeout = 600)
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout


@pytest.mark.parametrize("version, old", [("missing", False), ("2.1.0", True), ("3.7.0", False)])
def test_only_an_installed_old_triton_turns_the_fused_loss_off(version, old):
    assert f"OLD {old}" in _run(_CHILD, version)


def test_the_fused_loss_is_right_without_triton():
    assert "LOSS OK" in _run(_LOSS)


def test_a_compiled_model_builds_no_logits_without_triton(tmp_path):
    assert "COMPILED OK" in _run(_COMPILED, cwd = tmp_path)
