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

"""CPU chunked cross entropy covers Qwen3.5 (text and the composite VL class), LFM2 and OLMo 3: their causal-LM
forwards are lm_head(self.model(...)) into the stock loss, so the chunked loss and gradients match the stock ones."""

import pytest
import torch
import transformers


_BASE = dict(hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2, num_attention_heads = 4,
             num_key_value_heads = 2, vocab_size = 512)
_QWEN3_5_TEXT = dict(**_BASE, head_dim = 16, layer_types = ["linear_attention", "full_attention"],
                     linear_num_key_heads = 2, linear_num_value_heads = 4, linear_key_head_dim = 16,
                     linear_value_head_dim = 16, tie_word_embeddings = True)


def _build(name):
    T = transformers
    if name == "olmo3":
        return T.Olmo3ForCausalLM(T.Olmo3Config(**_BASE))
    if name == "lfm2":
        return T.Lfm2ForCausalLM(T.Lfm2Config(**_BASE, block_ff_dim = 128, layer_types = ["conv", "full_attention"]))
    if not hasattr(T, "Qwen3_5ForCausalLM"):
        pytest.skip(f"transformers {T.__version__} has no Qwen3.5")
    if name == "qwen3_5_text":
        return T.Qwen3_5ForCausalLM(T.Qwen3_5TextConfig(**_QWEN3_5_TEXT))
    return T.Qwen3_5ForConditionalGeneration(T.Qwen3_5Config(
        text_config = _QWEN3_5_TEXT,
        vision_config = dict(depth = 1, hidden_size = 32, intermediate_size = 64, num_heads = 2, out_hidden_size = 64),
    ))


@pytest.mark.parametrize("name", ["qwen3_5_text", "qwen3_5", "lfm2", "olmo3"])
def test_chunked_ce_matches_stock_loss(name):
    from unsloth_zoo.cpu import ops
    torch.manual_seed(0)
    model = _build(name).train()
    ids = torch.randint(0, 512, (2, 48), generator = torch.Generator().manual_seed(1))
    labels = ids.clone()
    labels[:, :7] = -100
    ref = model(input_ids = ids, labels = labels)
    ref.loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()

    assert ops.patch_chunked_causal_lm_loss(model)
    model._unsloth_cpu_chunked_ce_active = True
    out = model(input_ids = ids, labels = labels)
    assert out.logits is None  # the chunked path ran: no full-vocab logits
    out.loss.backward()
    torch.testing.assert_close(out.loss, ref.loss, rtol = 1e-5, atol = 1e-5)
    for n, p in model.named_parameters():
        if n in ref_grads:
            torch.testing.assert_close(p.grad, ref_grads[n], rtol = 1e-4, atol = 1e-6)
