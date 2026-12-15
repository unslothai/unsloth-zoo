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

"""Gemma3 attention patch under offload hooks: q_norm / k_norm weights live off device until their own call.

diffusers leaf-level group offloading and accelerate cpu_offload move a module's weight onto the execution device
only inside that module's forward. The compiled prepare() used to read q_norm.weight directly, so it saw the
offloaded copy (cpu or meta) and Dynamo failed with "Tensor on device cpu is not on the expected device cuda:0".
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = r"""
import os, sys
import torch
import transformers
from transformers import Gemma3ForCausalLM, Gemma3TextConfig
import unsloth_zoo.temporary_patches.gemma as g

forced = os.environ.get("UNSLOTH_FORCE_FLOAT32") == "1"
if forced:
    g.patch_Gemma3RMSNorm(); g.patch_Gemma3Attention()
else:
    g.patch_Gemma3RMSNorm_generic(); g.patch_Gemma3Attention_generic()
modeling = transformers.models.gemma3.modeling_gemma3
assert modeling.Gemma3Attention.forward.__module__.startswith("unsloth_zoo"), modeling.Gemma3Attention.forward

# Count the hooked path where it exists, so a tree without it fails on the forward below, not on a missing name.
calls = [0]
original = getattr(g, "_gemma3_prepare_through_norms", None)
def counted(*args, **kwargs):
    calls[0] += 1
    return original(*args, **kwargs)
if original is not None:
    g._gemma3_prepare_through_norms = counted
expect = (lambda n: n) if original is not None else (lambda n: 0)

torch.manual_seed(0)
config = Gemma3TextConfig(
    vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
    num_attention_heads = 2, num_key_value_heads = 1, head_dim = 256, sliding_window = 512,
    layer_types = ["sliding_attention", "full_attention"], max_position_embeddings = 2048,
)
config._attn_implementation = "sdpa"
dtype = torch.float16 if forced else torch.bfloat16
model = Gemma3ForCausalLM(config).to(dtype).eval()
for m in model.modules():
    w = getattr(m, "weight", None)
    if isinstance(w, torch.Tensor) and w.dim() == 1:
        torch.nn.init.normal_(w, std = 0.5)
ids = torch.randint(0, 128, (1, 37))
# The hooked path runs the norm as its own kernel, not fused into prepare(): equal on recent torch, last-ulp
# reduction order differences on older Inductor (torch 2.10, forced float32 fp16).
TOL = dict(atol = 1e-2, rtol = 1e-2)

with torch.no_grad():
    resident = model(ids).logits.float()
assert calls[0] == 0, f"resident model took the hooked path {calls[0]} times"

# A plain instance-forward hook, the way diffusers' HookRegistry and accelerate wrap a module.
norm = model.model.layers[0].self_attn.q_norm
plain_forward = norm.forward
norm.forward = lambda *a, **k: plain_forward(*a, **k)
with torch.no_grad():
    hooked = model(ids).logits.float()
assert calls[0] == expect(1), calls[0]
torch.testing.assert_close(hooked, resident, **TOL)
del norm.forward

# Multi-GPU device_map: AlignDevicesHook without offload keeps the weight resident, so the compiled path stays.
from accelerate import cpu_offload, dispatch_model
from accelerate.hooks import remove_hook_from_submodules
names = dict(model.named_modules())
dispatch_model(model, device_map = {k: "cpu" for k in names if k.count(".") == 2 or k in ("model.embed_tokens", "model.norm", "lm_head")}, force_hooks = True)
assert type(model.model.layers[0].self_attn.q_norm._hf_hook).__name__ == "AlignDevicesHook"
with torch.no_grad():
    dispatched = model(ids).logits.float()
assert calls[0] == expect(1), calls[0]
torch.testing.assert_close(dispatched, resident, **TOL)
remove_hook_from_submodules(model)

cpu_offload(model, execution_device = torch.device("cpu"))
assert model.model.layers[0].self_attn.q_norm.weight.device.type == "meta"
calls[0] = 0
with torch.no_grad():
    offloaded = model(ids).logits.float()
assert calls[0] == expect(config.num_hidden_layers), calls[0]
torch.testing.assert_close(offloaded, resident, **TOL)
print("OK")
"""


@pytest.mark.parametrize("forced_float32", ["0", "1"])
def test_gemma3_attention_offload_hooks(forced_float32):
    pytest.importorskip("transformers.models.gemma3.modeling_gemma3")
    pytest.importorskip("accelerate")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1", UNSLOTH_ZOO_DISABLE_GPU_INIT = "1")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), os.environ.get("PYTHONPATH")) if p)
    env.pop("UNSLOTH_COMPILE_DISABLE", None)
    env.pop("UNSLOTH_MODEL_NAME", None)
    env["UNSLOTH_FORCE_FLOAT32"] = forced_float32
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT], capture_output = True, text = True, timeout = 900, env = env,
    )
    assert result.returncode == 0 and "OK" in result.stdout, (result.stdout[-2000:] + result.stderr[-4000:])
