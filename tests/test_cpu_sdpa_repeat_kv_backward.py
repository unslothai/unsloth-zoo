# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from unsloth_zoo.cpu import ops

TORCH_REPEATS = tuple(int(part) for part in torch.__version__.split(".")[:2]) >= (2, 9)


@pytest.fixture
def attention(monkeypatch):
    from transformers.integrations import sdpa_attention
    if not hasattr(sdpa_attention, "use_gqa_in_sdpa"):
        pytest.skip("this transformers has no shared-head SDPA")
    monkeypatch.setattr(sdpa_attention, "use_gqa_in_sdpa", sdpa_attention.use_gqa_in_sdpa)
    monkeypatch.delenv("UNSLOTH_CPU_SDPA_REPEAT_KV", raising = False)
    assert ops.patch_cpu_sdpa_gqa()
    shared, original = [], torch.nn.functional.scaled_dot_product_attention

    def record(query, key, *args, **kwargs):
        shared.append(key.shape[1] != query.shape[1])
        return original(query, key, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record)
    return shared


def _model(kv_heads):
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 8,
        num_key_value_heads = kv_heads, max_position_embeddings = 64, attn_implementation = "sdpa",
    ))


def _step(model, batch):
    model.zero_grad()
    ids = torch.arange(batch * 16).reshape(batch, 16) % 64
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters()}


@pytest.mark.parametrize("kv_heads, batch, repeats", [(1, 2, True), (2, 1, True), (1, 1, False), (1, 3, False), (4, 4, False)])
def test_backward_repeats_too_few_key_heads(monkeypatch, attention, kv_heads, batch, repeats):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    repeats = repeats and TORCH_REPEATS
    model = _model(kv_heads)
    loss, grads = _step(model, batch)
    assert attention == [not repeats] * 2
    monkeypatch.setenv("UNSLOTH_CPU_SDPA_REPEAT_KV", "0")
    loss_shared, grads_shared = _step(model, batch)
    assert attention[2:] == [True] * 2
    torch.testing.assert_close(loss, loss_shared)
    for name in grads:
        torch.testing.assert_close(grads[name], grads_shared[name], rtol = 1e-4, atol = 1e-6)


def test_no_grad_forward_keeps_the_shared_heads(monkeypatch, attention):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 16)
    with torch.no_grad():
        _model(1)(input_ids = torch.arange(16)[None])
    assert attention == [True] * 2


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reference_forward_matches_the_policy_forward(monkeypatch, attention, dtype):
    """DPO / GRPO compare a no-grad forward with the training one: equal weights must give equal logits."""
    monkeypatch.setattr(torch, "get_num_threads", lambda: 16)
    model, ids = _model(1).to(dtype), torch.arange(32).reshape(2, 16)
    policy = model(input_ids = ids).logits
    with torch.no_grad():
        reference = model(input_ids = ids).logits
    assert attention == [not TORCH_REPEATS] * 2 + [True] * 2
    assert torch.equal(policy.detach(), reference)


def test_compiled_choice_has_no_graph_break(monkeypatch, attention):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    assert ops.patch_cpu_sdpa_gqa()  # reads the thread count again
    monkeypatch.undo()
    key = torch.randn(2, 1, 4, 8)
    choose = torch.compile(lambda q, k: q * (1 + ops._gqa_backward_starves(k)), backend = "eager", fullgraph = True)
    query = torch.ones(2)
    assert torch.equal(choose(query, key), query)
    assert torch.equal(choose(query, key.clone().requires_grad_()), 2 * query)
