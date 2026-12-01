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
"""CPU rollouts of a full finetune with float32 weights under bf16 autocast (GRPO with float32 masters): accelerate
runs each forward in its own autocast region with the cast cache off, so every decoded token cast every float32
projection to bf16 again. A train-mode generate now casts each projection once: same tokens and scores, far fewer
casts, forwards restored afterwards; UNSLOTH_CPU_ROLLOUT_BF16_CACHE=0 keeps the per-token cast."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode


@pytest.fixture
def bf16_host(monkeypatch):
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: True)
    monkeypatch.delenv("UNSLOTH_CPU_ROLLOUT_BF16_CACHE", raising = False)
    return loader


def _tiny_fp32_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    from unsloth_zoo.cpu import loader
    torch.manual_seed(0)
    # Every projection at least 256 x 256: above the size floor that leaves LoRA adapters alone
    config = LlamaConfig(vocab_size = 512, hidden_size = 256, intermediate_size = 512, num_hidden_layers = 2,
                         num_attention_heads = 4, num_key_value_heads = 4, max_position_embeddings = 128)
    model = LlamaForCausalLM(config).float()
    loader.FastCPUModel._attach(model)
    # As accelerate's prepare_model: every forward in its own bf16 autocast region, cache off (zoo's CPU handler).
    model.forward = torch.autocast("cpu", dtype = torch.bfloat16, cache_enabled = False)(model.forward)
    return model.train()


class _WeightCasts(TorchDispatchMode):
    """fp32 -> bf16 casts of tensors shaped like one of the model's projection weights."""
    def __init__(self, shapes):
        super().__init__()
        self.shapes, self.n = shapes, 0

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        kwargs = kwargs or {}
        if func in (torch.ops.aten._to_copy.default, torch.ops.aten.to.dtype, torch.ops.aten.copy_.default):
            src = args[1] if func is torch.ops.aten.copy_.default else args[0]
            dst = args[0].dtype if func is torch.ops.aten.copy_.default else kwargs.get("dtype", args[1] if len(args) > 1 else None)
            if isinstance(src, torch.Tensor) and src.dtype == torch.float32 and dst == torch.bfloat16 \
                    and tuple(src.shape) in self.shapes:
                self.n += 1
        return func(*args, **(kwargs or {}))


def _rollout(model, new_tokens = 12):
    ids = torch.randint(1, 512, (2, 5), generator = torch.Generator().manual_seed(0))
    shapes = {tuple(m.weight.shape) for m in model.modules() if isinstance(m, torch.nn.Linear)}
    counter = _WeightCasts(shapes)
    with torch.no_grad(), counter:
        out = model.generate(input_ids = ids, do_sample = False, max_new_tokens = new_tokens, min_new_tokens = new_tokens,
                             pad_token_id = 0, output_scores = True, return_dict_in_generate = True)
    return out.sequences, torch.stack(out.scores), counter.n


def test_rollout_casts_each_projection_once_with_the_same_tokens(bf16_host, monkeypatch):
    model = _tiny_fp32_llama()
    linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    before = getattr(bf16_host, "ROLLOUT_BF16_CACHE_ENGAGED", [0])[0]
    tokens, scores, casts = _rollout(model)
    assert casts <= len(linears)  # once per projection for the whole rollout
    assert bf16_host.ROLLOUT_BF16_CACHE_ENGAGED[0] == before + 1
    assert all("forward" not in m.__dict__ for m in linears)  # restored
    monkeypatch.setenv("UNSLOTH_CPU_ROLLOUT_BF16_CACHE", "0")
    tokens_off, scores_off, casts_off = _rollout(model)
    assert casts_off >= 12 * len(linears)  # per decoded token
    assert bf16_host.ROLLOUT_BF16_CACHE_ENGAGED[0] == before + 1
    assert torch.equal(tokens, tokens_off) and torch.equal(scores, scores_off)  # bit for bit


def test_training_forward_after_a_rollout_still_trains_the_float32_weights(bf16_host):
    model = _tiny_fp32_llama()
    _rollout(model, new_tokens = 4)
    ids = torch.randint(1, 512, (2, 8), generator = torch.Generator().manual_seed(1))
    model(input_ids = ids, labels = ids).loss.backward()
    q = model.model.layers[0].self_attn.q_proj.weight
    assert q.dtype == torch.float32 and q.grad is not None and q.grad.abs().sum() > 0


def test_no_cache_without_native_bf16_in_eval_mode_or_for_small_layers(bf16_host, monkeypatch):
    model = _tiny_fp32_llama()
    before = bf16_host.ROLLOUT_BF16_CACHE_ENGAGED[0]
    model.eval()  # inference generate: not a training rollout
    _rollout(model, new_tokens = 2)
    assert bf16_host.ROLLOUT_BF16_CACHE_ENGAGED[0] == before
    model.train()
    monkeypatch.setattr(bf16_host, "cpu_bf16_supported", lambda: False)
    assert bf16_host._rollout_bf16_cache_linears(model) == []
    monkeypatch.setattr(bf16_host, "cpu_bf16_supported", lambda: True)
    small = torch.nn.Sequential(torch.nn.Linear(64, 8), torch.nn.Linear(8, 64))  # LoRA-sized
    assert bf16_host._rollout_bf16_cache_linears(small) == []
    monkeypatch.setattr(bf16_host, "available_ram", lambda: 1024)  # the bf16 copies do not fit
    assert bf16_host._rollout_bf16_cache_linears(model) == []


def test_rollout_without_autocast_is_untouched(bf16_host):
    """fp32 training without autocast (bf16 off): the wrapped forwards pass straight through, nothing is cast."""
    from transformers import LlamaConfig, LlamaForCausalLM
    from unsloth_zoo.cpu import loader
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 512, hidden_size = 256, intermediate_size = 512, num_hidden_layers = 1,
                         num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 128)
    model = LlamaForCausalLM(config).float()
    loader.FastCPUModel._attach(model)
    model.train()
    before = bf16_host.ROLLOUT_BF16_CACHE_ENGAGED[0]
    _, _, casts = _rollout(model, new_tokens = 3)
    assert casts == 0 and bf16_host.ROLLOUT_BF16_CACHE_ENGAGED[0] == before
