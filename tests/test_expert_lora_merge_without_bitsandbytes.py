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

"""Without bitsandbytes: the stand-in answers isinstance with False, so merging a LoRA on experts in memory works."""

import os
import subprocess
import sys

import pytest

_MERGE = r"""
import sys
from importlib.machinery import PathFinder
find = PathFinder.find_spec
PathFinder.find_spec = staticmethod(lambda name, path = None, target = None:
    None if name.split(".")[0] == "bitsandbytes" else find(name, path, target))
import torch, unsloth_zoo
if sys.argv[1] == "stub":
    from unsloth_zoo.stubs.bitsandbytes_stub import inject_into_sys_modules
    inject_into_sys_modules()
from unsloth_zoo.temporary_patches import moe_utils_bnb4bit as M
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
from peft import LoraConfig, get_peft_model
assert not M.HAS_BNB
M.patch_peft_param_wrapper_merge_4bit()
torch.manual_seed(0)
model = Qwen3MoeForCausalLM(Qwen3MoeConfig(
    vocab_size = 64, hidden_size = 32, intermediate_size = 32, moe_intermediate_size = 16, num_hidden_layers = 1,
    num_attention_heads = 2, num_key_value_heads = 2, head_dim = 16, num_experts = 4, num_experts_per_tok = 2,
)).float()
stacks = [name for name, _ in model.named_parameters() if name.endswith(("experts.gate_up_proj", "experts.down_proj"))]
assert len(stacks) == 2
base = model.model.layers[0].mlp.experts.down_proj.detach().clone()
model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj"], target_parameters = stacks))
for name, param in model.named_parameters():
    if ".lora_" in name: param.data.normal_(std = 0.05)
ids = torch.arange(8)[None]
want = model(input_ids = ids).logits
merged = model.merge_and_unload()
assert not torch.equal(merged.model.layers[0].mlp.experts.down_proj, base)
assert (merged(input_ids = ids).logits - want).abs().max() < 1e-4
print("merged")
"""


def test_nothing_is_an_instance_of_a_stubbed_class():
    from unsloth_zoo.stubs import bitsandbytes_stub as stub

    params, linear = stub._make_module("bitsandbytes.nn").Params4bit, stub.nn.Linear4bit
    assert not isinstance(1, params) and not isinstance(1, (linear, params))
    assert isinstance(1, (params, int))
    assert not issubclass(int, linear)
    # Still told apart from a real class, which decides whether 4-bit code runs at all.
    assert not isinstance(params, type)
    with pytest.raises(NotImplementedError):
        params(1)


@pytest.mark.parametrize("package", ["stub", "missing"])
def test_an_expert_lora_merges_without_bitsandbytes(package):
    from unsloth_zoo.temporary_patches.common import is_transformers_v5_moe_quantization_available
    if not is_transformers_v5_moe_quantization_available(): pytest.skip("Transformers 4 has no expert stacks")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH = root, UNSLOTH_IS_PRESENT = "1", CUDA_VISIBLE_DEVICES = "")
    run = subprocess.run([sys.executable, "-c", _MERGE, package], capture_output = True, text = True, env = env, timeout = 600)
    assert run.returncode == 0 and "merged" in run.stdout, run.stderr[-2000:]
