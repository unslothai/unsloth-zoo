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

import pytest
import torch
import transformers

from unsloth_zoo.cpu import ops
from unsloth_zoo.cpu import trainer as cpu_trainer
from unsloth_zoo.fused_losses import chunked_logprob, packed_head

V, H = 512, 64


@pytest.fixture(autouse = True)
def _eager_chunks(monkeypatch):
    monkeypatch.setattr(chunked_logprob, "_COMPILE", False)  # Inductor's CPU compile would dominate the run time


class PackedHead(torch.nn.Linear):
    _unsloth_packed_lm_head = True

    def __init__(self, table):
        torch.nn.Module.__init__(self)
        self.out_features, self.in_features = table.shape
        self.register_buffer("table", table)
        self.register_parameter("bias", None)
        self.whole_reads = 0
        self.full_logits = 0
        self.densified = []

    @property
    def weight(self):
        self.whole_reads += 1
        return self.table.clone()

    def unsloth_decode_rows(self, start, stop, dtype = None):
        return self.table[start:stop].to(dtype or self.table.dtype)

    def unsloth_gather_rows(self, index, dtype = None):
        return self.table.index_select(0, index).to(dtype or self.table.dtype)

    def unsloth_weight_meta(self):
        return torch.empty((0,), dtype = self.table.dtype, device = self.table.device)

    def unsloth_densify(self, reason = ""):
        self.densified.append(reason)
        return True

    def forward(self, x):
        self.full_logits += 1
        return x.to(self.table.dtype) @ self.table.t()


def _pair(softcap = None):
    T = transformers
    kwargs = dict(hidden_size = H, intermediate_size = 128, num_hidden_layers = 2, num_attention_heads = 4,
                  num_key_value_heads = 2, vocab_size = V, tie_word_embeddings = False)
    if softcap is None:
        build = lambda: T.LlamaForCausalLM(T.LlamaConfig(**kwargs))
    else:
        build = lambda: T.Gemma2ForCausalLM(T.Gemma2Config(**kwargs, head_dim = 16, final_logit_softcapping = softcap))
    torch.manual_seed(0)
    dense = build().train()
    torch.manual_seed(0)
    packed = build().train()
    packed.load_state_dict(dense.state_dict())
    table = dense.lm_head.weight.detach().clone()
    dense.lm_head.weight.requires_grad_(False)
    packed.lm_head = PackedHead(table)
    return dense, packed


@pytest.mark.parametrize("softcap", [None, 5.0])
@pytest.mark.parametrize("n_items", [None, 37])
def test_chunked_sft_loss_scores_packed_head_by_chunks(monkeypatch, softcap, n_items):
    monkeypatch.setattr(packed_head, "_VOCAB_CHUNK", 96)  # several vocabulary chunks
    dense, packed = _pair(softcap)
    ids = torch.randint(0, V, (2, 24), generator = torch.Generator().manual_seed(1))
    labels = ids.clone()
    labels[:, :5] = -100
    extra = {} if n_items is None else {"num_items_in_batch": torch.tensor(n_items)}
    ref = dense(input_ids = ids, labels = labels, **extra)
    ref.loss.backward()

    assert ops.patch_chunked_causal_lm_loss(packed)
    packed._unsloth_cpu_chunked_ce_active = True
    calls = packed_head._PACKED_HEAD_CE_CALLS
    out = packed(input_ids = ids, labels = labels, **extra)
    out.loss.backward()
    head = packed.lm_head
    assert out.logits is None and packed_head._PACKED_HEAD_CE_CALLS == calls + 1
    assert head.full_logits == 0 and head.whole_reads == 0
    torch.testing.assert_close(out.loss, ref.loss, rtol = 1e-5, atol = 1e-6)
    grads = {n: p.grad for n, p in dense.named_parameters() if p.grad is not None}
    for n, p in packed.named_parameters():
        if n in grads:
            torch.testing.assert_close(p.grad, grads[n], rtol = 1e-4, atol = 1e-6)


def test_fp16_head_scales_gradients_with_the_cpu_grad_scaler():
    dense, packed = _pair()
    packed.lm_head = PackedHead(packed.lm_head.table.half())
    ids = torch.randint(0, V, (2, 24), generator = torch.Generator().manual_seed(1))
    dense(input_ids = ids, labels = ids).loss.backward()
    assert ops.patch_chunked_causal_lm_loss(packed)
    packed._unsloth_cpu_chunked_ce_active = True
    scaler = torch.amp.GradScaler("cpu")
    packed._unsloth_cpu_grad_scaler = scaler
    scaler.scale(packed(input_ids = ids, labels = ids).loss).backward()
    grad, ref = packed.model.norm.weight.grad, dense.model.norm.weight.grad
    assert torch.isfinite(grad).all()
    torch.testing.assert_close(grad / scaler.get_scale(), ref, rtol = 2e-2, atol = 1e-4)


def test_eval_logits_to_keep_reads_no_whole_head():
    _, packed = _pair()
    assert ops.patch_chunked_causal_lm_loss(packed)
    ids = torch.randint(0, V, (1, 12))
    with torch.no_grad():
        packed(input_ids = ids, logits_to_keep = 1)
    assert packed.lm_head.whole_reads == 0


class _Owner:
    pass


def _trainer_of(module_name, model):
    cls = type("DPOTrainer" if "dpo" in module_name else "SFTTrainer", (_Owner,), {})
    cls.__module__ = module_name
    trainer = type("UserTrainer", (cls,), {})()
    trainer.model = model
    return trainer


@pytest.mark.parametrize("module_name, densified", [
    ("trl.trainer.dpo_trainer", 1), ("trl.experimental.kto.kto_trainer", 1), ("trl.trainer.grpo_trainer", 1),
    ("trl.trainer.sft_trainer", 0), ("my_project.trainer", 0),
])
def test_preference_and_rl_trainers_decode_the_packed_head(module_name, densified):
    _, packed = _pair()
    assert cpu_trainer._densify_packed_heads(_trainer_of(module_name, packed)) == densified
    assert len(packed.lm_head.densified) == densified
