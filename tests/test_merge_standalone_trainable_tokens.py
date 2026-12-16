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

"""A standalone peft.TrainableTokensConfig (no LoRA) on the vocabulary layers: the merged export carries the
trained rows, as merge_and_unload does. Its TrainableTokensLayer has a base_layer, which the vocabulary
override used to strip down to the untrained table."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _merge_e2e_helpers import read_safetensors_dir, run_merge, set_offline_cpu_env  # noqa: E402

ROWS = [10, 11]


def _base(tmp_path, tie):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                         num_attention_heads = 4, num_key_value_heads = 2, tie_word_embeddings = tie)
    base_dir = str(tmp_path / "base")
    LlamaForCausalLM(config).save_pretrained(base_dir)
    return base_dir


@pytest.mark.parametrize("targets", [["lm_head"], ["embed_tokens"], ["embed_tokens", "lm_head"]])
@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_standalone_trainable_tokens_merge_writes_the_trained_rows(tmp_path, targets, active, tie, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip(reason = "cuda parametrization needs a CUDA device; the cpu cases cover the same merge path")
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM
    set_offline_cpu_env()
    base_dir = _base(tmp_path, tie = tie)
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype = torch.float32).to(device)
    model = peft.get_peft_model(model, peft.TrainableTokensConfig(target_modules = targets, token_indices = ROWS))
    with torch.no_grad():
        for module in model.modules():
            delta = getattr(module, "trainable_tokens_delta", None)
            if delta is not None and "default" in delta:
                delta["default"].fill_(0.5)
    if not active:
        # An inactive adapter (disabled layers) exports the untrained table, as merge_and_unload would not merge it.
        model.base_model.disable_adapter_layers()
    out = str(tmp_path / "merged")
    run_merge(model, base_dir, out, save_dtype = torch.float32)
    saved = read_safetensors_dir(out)
    base = read_safetensors_dir(base_dir)
    for target in targets:
        # A tied checkpoint stores the one table as embed_tokens.
        key = "lm_head.weight" if target == "lm_head" and not tie else "model.embed_tokens.weight"
        want = torch.full_like(base[key][ROWS], 0.5) if active else base[key][ROWS]
        torch.testing.assert_close(saved[key][ROWS], want)
        torch.testing.assert_close(saved[key][:10], base[key][:10])
