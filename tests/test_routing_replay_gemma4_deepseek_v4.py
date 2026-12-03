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

"""Routing replay on Gemma 4 (Gemma4TextRouter: softmax probs, renormalised top-k times per_expert_scale) and
DeepSeek-V4 routers (sqrt(softplus) scores with a score correction bias and routed_scaling_factor). The routers are
copies of the transformers ones, so this runs on any transformers. CPU only."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import unsloth_zoo.routing_replay as rr

HIDDEN = 16
NUM_EXPERTS = 8
TOP_K = 2
TOKENS = 6


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    rr.reset_routing_replay()
    yield rr
    rr.reset_routing_replay()


class Gemma4TextRouter(torch.nn.Module):
    """transformers Gemma4TextRouter.forward (norm without scale, then proj, fp32 softmax, top-k, renorm, scale)."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(HIDDEN, NUM_EXPERTS, bias = False)
        self.scale = torch.nn.Parameter(torch.ones(HIDDEN))
        self.per_expert_scale = torch.nn.Parameter(torch.linspace(0.5, 2.0, NUM_EXPERTS))
        self.proj.weight.data.normal_(0, 1.0)

    def forward(self, hidden_states):
        hidden_states = hidden_states * torch.rsqrt(hidden_states.pow(2).mean(-1, keepdim = True) + 1e-6)
        hidden_states = hidden_states * self.scale * HIDDEN ** -0.5
        probs = F.softmax(self.proj(hidden_states), dim = -1, dtype = torch.float32)
        top_k_weights, top_k_index = torch.topk(probs, k = TOP_K, dim = -1)
        top_k_weights /= top_k_weights.sum(dim = -1, keepdim = True)
        top_k_weights = top_k_weights * self.per_expert_scale[top_k_index]
        return probs, top_k_weights, top_k_index


class SqrtSoftplusActivation(torch.nn.Module):
    def forward(self, input):
        return F.softplus(input).sqrt()


class DeepseekV4TopKRouter(torch.nn.Module):
    """transformers DeepseekV4TopKRouter.forward (scoring_func sqrtsoftplus)."""

    def __init__(self, scale = 1.5):
        super().__init__()
        self.top_k = TOP_K
        self.hidden_dim = HIDDEN
        self.weight = torch.nn.Parameter(torch.randn(NUM_EXPERTS, HIDDEN))
        self.score_fn = SqrtSoftplusActivation()
        self.routed_scaling_factor = scale
        # Large enough to change which experts win: the weights still come from the unbiased scores.
        self.e_score_correction_bias = torch.nn.Buffer(torch.linspace(-1.0, 1.0, NUM_EXPERTS))

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(flat, self.weight)
        scores = self.score_fn(logits)
        indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim = -1, sorted = False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim = -1, keepdim = True) + 1e-20)
        return logits, weights * self.routed_scaling_factor, indices


def _forced(natural_ids):
    # Every row on experts other than its natural pick, one row left unrouted (-1: keeps natural routing).
    forced = torch.stack([(natural_ids[:, 0] + 3) % NUM_EXPERTS, (natural_ids[:, 0] + 5) % NUM_EXPERTS], -1)
    forced[-1] = -1
    return forced


def _replay(router, hidden, forced):
    rr._STATE.current = forced[:, None, :].clone()
    natural = router(hidden)
    return natural, rr._router_hook(0)(router, (hidden,), natural)


def test_gemma4_router_is_hooked():
    assert rr._is_router(Gemma4TextRouter())


def test_gemma4_router_replays_forced_experts_with_per_expert_scale(replay):
    torch.manual_seed(0)
    router = Gemma4TextRouter()
    hidden = torch.randn(TOKENS, HIDDEN)
    natural = router(hidden)
    forced = _forced(natural[2])
    natural, out = _replay(router, hidden, forced)
    assert out is not None, "the hook kept natural routing"
    probs, weights, ids = out
    assert router._unsloth_replay_formula == "probs_renorm"
    assert torch.equal(ids[:-1], forced[:-1]) and torch.equal(ids[-1], natural[2][-1])
    p = natural[0].gather(-1, forced[:-1])
    expected = p / p.sum(-1, keepdim = True) * router.per_expert_scale[forced[:-1]]
    torch.testing.assert_close(weights[:-1], expected)
    torch.testing.assert_close(weights[-1], natural[1][-1])
    assert rr.routing_replay_stats()["router_calls_replayed"] == 1
    # per_expert_scale is trainable: the replayed weights keep its gradient, at the forced experts.
    weights[:-1].sum().backward()
    assert router.per_expert_scale.grad is not None
    assert router.per_expert_scale.grad[forced[:-1].unique()].abs().sum() > 0


def test_gemma4_router_natural_ids_reproduce_natural_weights(replay):
    torch.manual_seed(1)
    router = Gemma4TextRouter()
    hidden = torch.randn(TOKENS, HIDDEN)
    natural, out = _replay(router, hidden, router(hidden)[2])
    torch.testing.assert_close(out[1], natural[1])
    assert torch.equal(out[2], natural[2])


def test_gemma4_rollout_weights_with_per_expert_scale_are_used(replay, monkeypatch):
    # vLLM's Gemma 4 top-k weights carry per_expert_scale[ids] too, so they need not sum to 1.
    monkeypatch.setattr(rr, "_VLLM_WEIGHTS_PACKED", True)
    torch.manual_seed(3)
    router = Gemma4TextRouter()
    hidden = torch.randn(TOKENS, HIDDEN)
    natural = router(hidden)
    forced = natural[2]
    p = natural[0].gather(-1, forced)
    rollout = (p + 1e-3 * torch.rand(p.shape)) / p.sum(-1, keepdim = True) * router.per_expert_scale[forced]
    rr._STATE.current = forced[:, None, :].clone()
    rr._STATE.current_weights = rollout[:, None, :].detach().clone()
    out = rr._router_hook(0)(router, (hidden,), router(hidden))
    torch.testing.assert_close(out[1], rollout.detach())
    assert int(rr._STATE.changed[1]) == TOKENS


@pytest.mark.parametrize("scale", [1.0, 1.5])
def test_deepseek_v4_sqrtsoftplus_router_is_replayed(replay, scale):
    torch.manual_seed(2)
    router = DeepseekV4TopKRouter(scale)
    hidden = torch.randn(TOKENS, HIDDEN)
    natural = router(hidden)
    forced = _forced(natural[2])
    natural, out = _replay(router, hidden, forced)
    assert out is not None, "the hook kept natural routing"
    logits, weights, ids = out
    assert router._unsloth_replay_formula == "sqrtsoftplus_renorm"
    assert torch.equal(ids[:-1], forced[:-1])
    s = F.softplus(logits[:-1]).sqrt().gather(-1, forced[:-1])
    torch.testing.assert_close(weights[:-1], s / (s.sum(-1, keepdim = True) + 1e-20) * scale)
    torch.testing.assert_close(weights[-1], natural[1][-1])
    assert rr.routing_replay_stats()["router_calls_replayed"] == 1


def test_declared_score_function_orders_the_formula_probe():
    assert rr._formula_order(DeepseekV4TopKRouter())[0] == "sqrtsoftplus_renorm"
    assert rr._formula_order(SimpleNamespace(score_func = "sqrtsoftplus"))[0] == "sqrtsoftplus_renorm"
    assert rr._formula_order(SimpleNamespace(score_func = "softmax"))[0] == "softmax_renorm"
    # A biased router naming nothing keeps the sigmoid-first order.
    assert rr._formula_order(SimpleNamespace(e_score_correction_bias = None))[0] == "sigmoid_renorm"


def test_route_scale_is_a_scale_candidate():
    # Unsloth's DeepSeek-V4.1 router names its routed_scaling_factor route_scale.
    assert rr._scale_candidates(SimpleNamespace(route_scale = 1.5)) == (1.5, 1.0)


def test_sqrtsoftplus_gather_has_a_finite_gradient_far_below_zero():
    logits = torch.tensor([[-200.0, 0.0, 1.0]], requires_grad = True)
    w = rr._sqrtsoftplus_gather(logits, torch.tensor([[0, 1]]), True)
    w.sum().backward()
    assert torch.isfinite(w).all() and torch.isfinite(logits.grad).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
