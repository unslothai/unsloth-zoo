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
"""merged_16bit of an expert LoRA on GraniteMoe (granite-4.0-h-tiny): the stacks sit on disk as
block_sparse_moe.input_linear.weight / output_linear.weight, not under the experts module that trains."""

import glob
import os
import sys

import pytest

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
transformers = pytest.importorskip("transformers")
from packaging.version import Version
if Version(transformers.__version__).major < 5:
    pytest.skip("GraniteMoe has an experts module from transformers 5 on", allow_module_level = True)

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from unsloth_zoo import saving_utils

STACKS = ["block_sparse_moe.experts.gate_up_proj", "block_sparse_moe.experts.down_proj"]
IDS = torch.arange(5, 25)[None]


def tensors(folder):
    return {k: v.float() for f in glob.glob(str(folder) + "/*.safetensors") for k, v in load_file(f).items()}


def trained(tmp_path, family, hidden, width, targets):
    kwargs = dict(vocab_size = 99, hidden_size = hidden, intermediate_size = width, num_hidden_layers = 2,
                  num_attention_heads = 2, num_key_value_heads = 2, num_local_experts = 4, num_experts_per_tok = 2,
                  max_position_embeddings = 64)
    if family == "GraniteMoeHybrid":
        kwargs.update(shared_intermediate_size = 48, layer_types = ["attention"] * 2, position_embedding_type = "rope", mamba_n_heads = 4)
    if family == "GraniteMoeShared":
        kwargs.update(shared_intermediate_size = 48)
    torch.manual_seed(0)
    base = tmp_path / "base"
    cls = getattr(transformers, family + "ForCausalLM")
    cls(getattr(transformers, family + "Config")(**kwargs)).float().save_pretrained(base)
    model = cls.from_pretrained(base, dtype = torch.float32)
    torch.manual_seed(1)
    model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"], target_parameters = targets,
                                             init_lora_weights = False, task_type = "CAUSAL_LM")).eval()
    with torch.no_grad():
        return cls, base, model, model(input_ids = IDS).logits


def export(model, base, out):
    model.get_base_model().config._name_or_path = str(base)
    saving_utils.merge_and_overwrite_lora(
        get_model_name = lambda name, **kwargs: str(base), model = model, tokenizer = None, save_directory = str(out),
        push_to_hub = False, private = False, token = None, output_dtype = torch.float32, save_method = "merged_16bit")


# granite-4.0-h-tiny has 2 * width < hidden, granite-3.0-1b-a400m a square stack.
@pytest.mark.parametrize("hidden, width", [(48, 16), (32, 16), (32, 24)])
@pytest.mark.parametrize("family", ["GraniteMoe", "GraniteMoeShared", "GraniteMoeHybrid"])
def test_expert_lora_reaches_the_merged_checkpoint(tmp_path, family, hidden, width):
    cls, base, model, want = trained(tmp_path, family, hidden, width, STACKS)
    export(model, base, tmp_path / "merged")
    before, after = tensors(base), tensors(tmp_path / "merged")
    assert set(before) == set(after)
    for leaf in ("input_linear", "output_linear"):
        key = f"model.layers.0.block_sparse_moe.{leaf}.weight"
        assert float((after[key] - before[key]).abs().max()) > 1e-3
    with torch.no_grad():
        got = cls.from_pretrained(tmp_path / "merged", dtype = torch.float32).eval()(input_ids = IDS).logits
    torch.testing.assert_close(got, want, atol = 1e-4, rtol = 0)


@pytest.mark.parametrize("target, moved, still", [(STACKS[0], "input_linear", "output_linear"), (STACKS[1], "output_linear", "input_linear")])
def test_one_stack_alone(tmp_path, target, moved, still):
    cls, base, model, want = trained(tmp_path, "GraniteMoeHybrid", 48, 16, [target])
    export(model, base, tmp_path / "merged")
    before, after = tensors(base), tensors(tmp_path / "merged")
    key = "model.layers.1.block_sparse_moe.{}.weight"
    assert float((after[key.format(moved)] - before[key.format(moved)]).abs().max()) > 1e-3
    assert torch.equal(after[key.format(still)], before[key.format(still)])
    with torch.no_grad():
        got = cls.from_pretrained(tmp_path / "merged", dtype = torch.float32).eval()(input_ids = IDS).logits
    torch.testing.assert_close(got, want, atol = 1e-4, rtol = 0)


def test_an_unknown_expert_layout_is_refused(tmp_path):
    _, base, model, _ = trained(tmp_path, "GraniteMoe", 48, 16, STACKS)
    (path,) = glob.glob(str(base / "*.safetensors"))
    save_file({k.replace("input_linear", "in_stack").replace("output_linear", "out_stack"): v for k, v in load_file(path).items()},
              path, metadata = {"format": "pt"})
    with pytest.raises(saving_utils.PartialLoraMergeError, match = "4 expert stacks"):
        export(model, base, tmp_path / "merged")
