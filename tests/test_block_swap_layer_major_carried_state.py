# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Layer-major gradient accumulation on decoder layers that carry more than the hidden states (CPU, float64): a
tensor returned beside the hidden states and passed to the next layer (DeepSeek-V4.1's hyper-connection mix) and
tensors written into a per-call state object that later layers read (its compressed KV). Losses and every trainable
gradient equal standard accumulation bitwise, the window runs (no fallback), and what stays outside the protocol
(state written under a reentrant checkpoint, state holding a tensor from outside the window, a loss on a carried
tensor) still aborts."""

import functools
import importlib.util
import os
import sys
import threading

import pytest
import torch

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "block_swap_layer_major_carried_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap_layer_major.py"))
lm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lm)

torch.set_num_threads(min(4, torch.get_num_threads()))


class _State:
    """A per-call state object like DeepSeek-V4.1's group state: not a mapping, read through items / update."""
    __slots__ = ("_d",)

    def __init__(self, items = None):
        self._d = dict(items or {})

    def __getitem__(self, key):
        return self._d[key]

    def items(self):
        return self._d.items()

    def update(self, other):
        self._d.update(other)

    def clear(self):
        self._d.clear()

    def copy(self):
        return _State(self._d)


class _Layer(torch.nn.Module):
    def __init__(self, d, source):
        super().__init__()
        self.lin = torch.nn.Linear(d, d)
        self.mix = torch.nn.Linear(d, 2)
        self.kv = torch.nn.Linear(d, d) if source else None

    def forward(self, h, carry, state = None):
        if self.kv is not None:
            state.update({"kv": self.kv(h), "index": torch.arange(h.shape[1])})
        x = (h.unflatten(-1, (2, -1)) * carry.unsqueeze(-1)).flatten(-2)
        h = h + torch.tanh(self.lin(x)) + 0.5 * torch.tanh(state["kv"][:, state["index"]])
        return h, torch.sigmoid(self.mix(h))


class _Toy(torch.nn.Module):
    def __init__(self, d = 8, layers = 4, vocab = 32, outside = False, carry_loss = False, derived = False):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, d)
        self.layers = torch.nn.ModuleList(_Layer(d, i % 2 == 0) for i in range(layers))
        self.head = torch.nn.Linear(d, vocab)
        self.outside, self.carry_loss, self.derived = outside, carry_loss, derived
        if derived:
            self.embed.weight.requires_grad_(False)   # LoRA: frozen embeddings, a leaf first decoder input

    def forward(self, ids):
        h = self.embed(ids)
        if self.derived:
            h.requires_grad_(True)
        carry = h.new_ones(*h.shape[:2], 2)
        state = _State({"x0": h} if self.outside else None)
        carries = []
        for layer in self.layers:
            h, carry = layer(h, carry * 2 if self.derived else carry, state = state)
            carries.append(carry)
        loss = torch.nn.functional.cross_entropy(self.head(h * carry.mean(-1, keepdim = True)).flatten(0, 1),
                                                 ids.flatten())
        if self.carry_loss:
            loss = loss + carries[1].square().mean()   # carried into layer 2 as well
        return loss


def _toy(**kwargs):
    torch.manual_seed(0)
    return _Toy(**kwargs).double().train()


def _batches(n = 3):
    g = torch.Generator().manual_seed(1)
    return [torch.randint(0, 32, (2, 5 + m), generator = g) for m in range(n)]


def _step(model, ids, n):
    loss = model(ids) / n
    loss.backward()
    return loss.detach()


def _grads(model):
    return {k: p.grad.clone() for k, p in model.named_parameters() if p.requires_grad and p.grad is not None}


def _run(model, layers, step, batches):
    model.zero_grad(set_to_none = True)
    base = [step(b) for b in batches]
    base_grads = _grads(model)
    model.zero_grad(set_to_none = True)
    lm.layer_major_stats(reset = True)
    losses, why = lm.run_layer_major(layers, [functools.partial(step, b) for b in batches], model = model)
    return base, base_grads, losses, why


def _assert_engaged_and_equal(base, base_grads, losses, why, model, layers, n):
    assert why is None, why
    stats = lm.layer_major_stats()
    # The window ran: every layer once per micro-batch, each recomputed, nothing rolled back.
    assert (stats["windows"], stats["aborts"]) == (1, 0), stats
    assert stats["layer_calls"] == stats["recomputes"] == len(layers) * n, stats
    assert all(torch.equal(a, b) for a, b in zip(base, losses))
    grads = _grads(model)
    assert grads.keys() == base_grads.keys() and grads
    for k in grads:
        assert torch.equal(grads[k], base_grads[k]), (k, (grads[k] - base_grads[k]).abs().max().item())


def test_carried_tensor_and_state_bitwise_equal_to_standard():
    model = _toy()
    batches = _batches()
    step = lambda ids: _step(model, ids, len(batches))
    out = _run(model, model.layers, step, batches)
    _assert_engaged_and_equal(*out, model, model.layers, len(batches))
    # Both carried paths reach the trained weights: the source layers' state projection and the mix of every layer.
    assert all(model.layers[i].kv.weight.grad.abs().sum() > 0 for i in (0, 2))
    assert all(layer.mix.weight.grad.abs().sum() > 0 for layer in model.layers[:-1])


def test_router_recorder_on_a_stateful_layer():
    """A per-call state object beside a router-logits recorder (an MoE layer under output_router_logits)."""
    model = _toy()
    batches = _batches()

    def step(ids):
        sink, me = [], threading.get_ident()

        def record(module, args, output):
            if threading.get_ident() == me:
                sink.append(output)
        record._unsloth_router_recorder = (me, sink)
        handles = [layer.mix.register_forward_hook(record) for layer in model.layers]
        try:
            loss = model(ids)
        finally:
            for h in handles:
                h.remove()
        assert len(sink) == len(model.layers)
        loss = (loss + 0.1 * sum(r.square().mean() for r in sink)) / len(batches)
        loss.backward()
        return loss.detach()

    out = _run(model, model.layers, step, batches)
    _assert_engaged_and_equal(*out, model, model.layers, len(batches))


def test_state_written_under_a_reentrant_checkpoint_aborts():
    from transformers.modeling_layers import GradientCheckpointingLayer

    class Layer(_Layer, GradientCheckpointingLayer):
        pass

    model = _toy()
    for i, layer in enumerate(model.layers):
        layer.__class__ = Layer
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant = True)
    # (No standard baseline: the reentrant recompute rewrites the state in the backward, which standard training
    # itself cannot backpropagate.)
    lm.layer_major_stats(reset = True)
    fns = [functools.partial(_step, model, ids, 3) for ids in _batches()]
    _, why = lm.run_layer_major(model.layers, fns, model = model)
    assert why is not None and "per-call state object under a reentrant checkpoint" in why
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("kwargs, reason", [
    (dict(outside = True), "holds a tensor from outside the window"),
    (dict(carry_loss = True), "a loss directly uses a tensor one decoder layer passes to another"),
    (dict(derived = True), "a decoder layer input other than the hidden states needs gradients"),
])
def test_unsupported_carried_state_aborts(kwargs, reason):
    model = _toy(**kwargs)
    batches = _batches()
    _, _, _, why = _run(model, model.layers, lambda ids: _step(model, ids, 3), batches)
    assert why is not None and reason in why, why
    assert all(p.grad is None for p in model.parameters())


def _dsv41():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from _dsv41_impl import available
    finally:
        sys.path.pop(0)
    impls = available()
    return impls[0] if impls else None


@pytest.mark.parametrize("gc", ["non_reentrant", "reentrant", "none"])
def test_deepseek_v41_layer_major_matches_standard(gc):
    """DeepSeek-V4.1 passes pre_mix (the previous FFN's hyper-connection mix) from layer to layer and shares the
    compressed KV of its source layers through the group state: both carry gradients."""
    peft = pytest.importorskip("peft")
    impl = _dsv41()
    if impl is None:
        pytest.skip(reason = "needs a DeepSeek-V4.1 implementation (transformers port, or unsloth's native module)")
    import unsloth_zoo
    from unsloth_zoo.temporary_patches.deepseek_v41 import (
        patch_deepseek_v41_gradient_checkpointing,
        patch_deepseek_v41_grouped_lora,
    )
    assert os.path.dirname(os.path.dirname(os.path.abspath(unsloth_zoo.__file__))) == _HERE
    impl.register()
    patch_deepseek_v41_gradient_checkpointing()
    patch_deepseek_v41_grouped_lora()
    config = impl.TextConfig(
        vocab_size = 256, hidden_size = 64, num_hidden_layers = 6, num_attention_heads = 2, head_dim = 64,
        qk_rope_head_dim = 16, q_lora_rank = 32, o_groups = 2, o_lora_rank = 16, moe_intermediate_size = 32,
        n_routed_experts = 4, num_experts_per_tok = 2, sliding_window = 8,
        compress_ratios = [0, 0, 2, 2, 1, 1], kv_source_layer_ids = [2, 4], index_source_layer_ids = [2, 3, 4, 5],
        candidate_source_layer_id = 4, candidate_topk_blocks = 2, candidate_block_size = 2, index_n_heads = 2,
        index_head_dim = 32, index_topk = 4, hc_mult = 2, hc_sinkhorn_iters = 3, engram_layer_ids = [],
        num_nextn_predict_layers = 0, rms_norm_eps = 1e-6, tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = impl.modeling.DeepseekV41ForCausalLM(config).double()
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.05)
    model.config.use_cache = False
    if gc != "none":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": gc == "reentrant"})
    model = peft.get_peft_model(model, peft.LoraConfig(
        r = 4, lora_alpha = 8, init_lora_weights = False,
        target_modules = ["q_a_proj", "q_b_proj", "kv_proj", "o_b_proj", "gate_proj", "up_proj", "down_proj"]))
    model.enable_input_require_grads()
    model.train()
    names = [k for k, p in model.named_parameters() if p.requires_grad]
    assert any(".compressor." in k for k in names)
    g = torch.Generator().manual_seed(1)
    batches = [torch.randint(0, 256, (2, 16 + 4 * m), generator = g) for m in range(3)]

    def step(ids):
        loss = model(input_ids = ids, labels = ids).loss / len(batches)
        loss.backward()
        return loss.detach()

    layers = model.get_base_model().model.layers
    out = _run(model, layers, step, batches)
    _assert_engaged_and_equal(*out, model, layers, len(batches))
    grads = _grads(model)
    assert all(grads[k].abs().sum() > 0 for k in names if ".compressor." in k and "lora_B" in k)
