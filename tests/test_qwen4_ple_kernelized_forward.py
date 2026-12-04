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

"""transformers 5.26 wraps the Qwen4Exp / Qwen4 MoE PLE layer in kernels' `use_kernelized_func`, whose forward needs
`_kernel_funcs`, which the compiler's copy of the class (decorator stripped) never sets."""
import importlib
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo.temporary_patches import qwen4_exp as zoo  # noqa: E402


def _family(family, prefix):
    try:
        modeling = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
        configuration = importlib.import_module(f"transformers.models.{family}.configuration_{family}")
    except Exception:
        pytest.skip(f"this transformers has no {family}")
    config = getattr(configuration, f"{prefix}TextConfig")(
        hidden_size = 64, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32,
        indexer_budget = 16, indexer_compress_ratio = 4, indexer_head_dim = 16, indexer_n_heads = 2,
        indexer_kv_heads = 1, partial_rotary_factor = 0.25, num_hidden_layers = 2, vocab_size = 128,
        linear_num_key_heads = 2, linear_num_value_heads = 2, linear_key_head_dim = 16, linear_value_head_dim = 16,
        num_experts = 4, num_experts_per_tok = 2, moe_intermediate_size = 16, shared_expert_intermediate_size = 32,
        hc_count = 2, hc_lowrank = 8, ple_layer_ids = [1], ple_embed_dim = 64, ngram_vocab_size_base = 100,
        layer_types = ["linear_attention", "full_attention"], eos_token_id = 1,
    )
    return modeling, config


@pytest.mark.parametrize("family, prefix", [("qwen4_exp", "Qwen4Exp"), ("qwen4_moe", "Qwen4Moe")])
def test_ple_forward_without_kernel_funcs_matches(monkeypatch, family, prefix):
    modeling, config = _family(family, prefix)
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "gpu")
    zoo.patch_qwen4_exp()
    ple_cls = getattr(modeling, f"{prefix}TextPLELayer")
    assert ple_cls.forward is zoo.qwen4_exp_ple_layer_forward
    torch.manual_seed(0)
    layer = ple_cls(config, layer_idx = 1, ple_layer_index = 0).eval()
    if "_kernel_funcs" not in layer.__dict__:
        pytest.skip("this transformers / kernels does not wrap the PLE layer in use_kernelized_func")
    hidden_states = torch.randn(2, 12, config.hc_count * config.hidden_size)
    input_ids = torch.randint(2, 128, (2, 12))
    with torch.no_grad():
        want = layer(hidden_states, input_ids, None)
        # As Unsloth's compiled copy of the class builds it: no use_kernelized_func __init__, so no _kernel_funcs.
        del layer.__dict__["_kernel_funcs"]
        got = layer(hidden_states, input_ids, None)
    torch.testing.assert_close(got, want, rtol = 0, atol = 0)


def test_reference_is_untouched_without_kernels_wrapper():
    def forward(self, hidden_states):
        return hidden_states

    assert zoo._without_unset_kernel_funcs(forward) is forward
