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


"""Routing replay under sequence tiling: a tiled MoE block calls its router once per row tile, so the replay,
the R2 capture and the checkpoint records must follow the tile's rows. CPU only."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
try:
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter  # noqa: F401
except Exception:
    pytest.skip(reason = "needs transformers >= 5 router modules (Qwen3MoeTopKRouter)", allow_module_level = True)

import unsloth_zoo.routing_replay as rr
import unsloth_zoo.tiling_registry as tiling

PAD = 0
NUM_LAYERS = 2
NUM_EXPERTS = 8
TOP_K = 2
TILE_MODE = "rows:2"


def _model(seed = 0):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(seed)
    config = Qwen3MoeConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, moe_intermediate_size = 16,
        num_hidden_layers = NUM_LAYERS, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8,
        num_experts = NUM_EXPERTS, num_experts_per_tok = TOP_K, norm_topk_prob = True, pad_token_id = PAD,
    )
    model = Qwen3MoeForCausalLM(config).float()
    for layer in model.model.layers:
        layer.mlp.gate.weight.data.normal_(0, 0.5)
    return model


def _tile(model):
    report = tiling.install(model, TILE_MODE, verbose = False)
    assert len(report.tiled) == NUM_LAYERS


def _install(model):
    assert rr.install_routing_replay(model, None, SimpleNamespace(pad_token_id = PAD)) == NUM_LAYERS


class _Calls:
    """Expert ids of every router call, in call order, per layer."""

    def __init__(self, model):
        self.calls = {i: [] for i in range(NUM_LAYERS)}
        self.handles = [
            layer.mlp.gate.register_forward_hook(
                lambda m, a, out, i = i: self.calls[i].append(out[2].detach().clone())
            )
            for i, layer in enumerate(model.model.layers)
        ]

    def forward_ids(self, n_calls = None):
        # [rows, L, k] of the forward's calls (a tiled block calls once per tile), sorted per row.
        per_layer = [torch.cat(self.calls[i][:n_calls]) for i in range(NUM_LAYERS)]
        return torch.stack(per_layer, dim = 1).sort(-1).values

    def clear(self):
        for v in self.calls.values():
            v.clear()


def _natural_ids(model, ids):
    calls = _Calls(model)
    with torch.no_grad():
        model(input_ids = torch.tensor([ids]))
    for h in calls.handles:
        h.remove()
    return torch.stack([calls.calls[i][-1] for i in range(NUM_LAYERS)], dim = 1)


def _request(prompt, completion, routed):
    return SimpleNamespace(
        prompt_token_ids = list(prompt),
        outputs = [SimpleNamespace(token_ids = list(completion), routed_experts = np.asarray(routed, dtype = np.uint8)[:-1])],
    )


@pytest.fixture
def r3(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    monkeypatch.delenv(rr.ROUTING_REPLAY_R2_ENV, raising = False)
    rr.reset_routing_replay()
    yield rr
    rr.reset_routing_replay()


@pytest.fixture
def r2(monkeypatch):
    monkeypatch.delenv(rr.ROUTING_REPLAY_ENV, raising = False)
    monkeypatch.setenv(rr.ROUTING_REPLAY_R2_ENV, "1")
    rr.reset_routing_replay()
    yield rr
    rr.reset_routing_replay()


@pytest.mark.parametrize("checkpointing", [None, False, True])
def test_r3_tiled_forward_and_grad_match_untiled(r3, checkpointing):
    prompt, completion = [5, 6, 7], [30, 31, 32, 33]
    ids = prompt + completion
    natural = _natural_ids(_model(), ids)
    forced = (natural + 3) % NUM_EXPERTS
    forced[-1] = natural[-1]

    def run(tiled):
        m = _model()
        m.train()
        if checkpointing is not None:
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": checkpointing})
        m.model.embed_tokens.weight.requires_grad_(True)
        if tiled:
            _tile(m)
        rr.reset_routing_replay()
        _install(m)
        calls = _Calls(m)
        rr.record_routed_experts([_request(prompt, completion, forced.numpy())])
        logits = m(input_ids = torch.tensor([ids])).logits
        routed = calls.forward_ids()
        calls.clear()
        logits.float().pow(2).mean().backward()
        # Every recompute (the decoder checkpoint and the tiles' own) routes like the forward did.
        for i in range(NUM_LAYERS):
            for ids_call in calls.calls[i]:
                n = ids_call.shape[0]
                assert any(
                    torch.equal(ids_call.sort(-1).values, routed[s : s + n, i]) for s in range(0, routed.shape[0] - n + 1)
                )
        grads = [p.grad.clone() for p in (m.model.embed_tokens.weight, m.model.layers[1].mlp.gate.weight)]
        return logits.detach(), routed, grads, rr.routing_replay_stats()["router_calls_replayed"]

    logits_plain, routed_plain, grads_plain, _ = run(False)
    logits_tiled, routed_tiled, grads_tiled, replayed = run(True)
    want = forced[:-1].long().sort(-1).values
    assert torch.equal(routed_plain[:-1].long(), want)
    assert torch.equal(routed_tiled[:-1].long(), want)
    assert replayed > 0
    torch.testing.assert_close(logits_tiled, logits_plain, rtol = 1e-4, atol = 1e-5)
    for a, b in zip(grads_tiled, grads_plain):
        torch.testing.assert_close(a, b, rtol = 1e-4, atol = 1e-5)


def test_r3_tiled_no_decoder_checkpointing_survives_interleaved_forward(r3):
    # Tiles checkpoint even without decoder checkpointing: a no-grad forward of other rows between the
    # forward and its backward must not change the tiles' recompute.
    prompt, completion = [5, 6, 7], [30, 31, 32, 33]
    ids = prompt + completion
    natural = _natural_ids(_model(), ids)
    forced = (natural + 3) % NUM_EXPERTS
    forced[-1] = natural[-1]

    def run(tiled):
        m = _model()
        m.train()
        m.model.embed_tokens.weight.requires_grad_(True)
        if tiled:
            _tile(m)
        rr.reset_routing_replay()
        _install(m)
        rr.record_routed_experts([_request(prompt, completion, forced.numpy())])
        logits = m(input_ids = torch.tensor([ids])).logits
        with torch.no_grad():
            m(input_ids = torch.tensor([[9, 10, 11, 12, 13, 14]]))
        logits.float().pow(2).mean().backward()
        return logits.detach(), [p.grad.clone() for p in (m.model.embed_tokens.weight, m.model.layers[1].mlp.gate.weight)]

    logits_plain, grads_plain = run(False)
    logits_tiled, grads_tiled = run(True)
    torch.testing.assert_close(logits_tiled, logits_plain, rtol = 1e-4, atol = 1e-5)
    for a, b in zip(grads_tiled, grads_plain):
        torch.testing.assert_close(a, b, rtol = 1e-4, atol = 1e-5)


def _rollout(model):
    with torch.no_grad():
        model.generate(input_ids = torch.tensor([[3, 4]]), max_new_tokens = 2, do_sample = False, pad_token_id = PAD)


def _policy_update(model, seed = 3):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.gate.weight.add_(torch.randn(layer.mlp.gate.weight.shape, generator = generator) * 0.5)


def test_r2_tiled_replays_the_old_forward_experts(r2):
    model = _model()
    _tile(model)
    _install(model)
    calls = _Calls(model)
    _rollout(model)
    input_ids = torch.tensor([[PAD, PAD, 5, 6, 7, 30, 31, 32], [8, 9, 10, 11, 40, 41, 42, 43]])
    mask = (input_ids != PAD).long()
    calls.clear()
    with torch.no_grad():
        model(input_ids = input_ids, attention_mask = mask)
    old = calls.forward_ids()
    assert old.shape[0] == input_ids.numel()  # the forward ran tiled
    assert rr.routing_replay_stats()["r2_recorded"] == 2

    _policy_update(model)
    model.train()
    calls.clear()
    out = model(input_ids = input_ids, attention_mask = mask).logits
    new = calls.forward_ids()
    out.float().pow(2).mean().backward()
    keep = mask.reshape(-1).bool()
    assert torch.equal(new[keep], old[keep])
    assert rr.routing_replay_stats()["router_calls_replayed"] > 0
