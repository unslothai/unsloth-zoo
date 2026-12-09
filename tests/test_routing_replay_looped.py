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

"""Old-policy routing replay (R2) on looped models (Inkling-2 style: the same decoder layers and routers run once
per loop pass). Every visit of a looped layer records and replays its own experts, in the forward and in the
gradient checkpointing recompute (reentrant and non-reentrant). Rollout replay (R3) stays off there. CPU only."""

from types import SimpleNamespace

import pytest
import torch

transformers = pytest.importorskip("transformers")
try:
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter  # noqa: F401
except Exception:
    pytest.skip("needs transformers >= 5 router modules", allow_module_level = True)

import unsloth_zoo.routing_replay as rr

PAD = 0
NUM_LAYERS = 3
LOOP_START, LOOP_END, PASSES = 1, 3, 3
NUM_EXPERTS = 8
TOP_K = 2
# Router calls of one forward: layer 0, then layers 1-2 three times.
ORDER = [0] + list(range(LOOP_START, LOOP_END)) * PASSES


def test_imports_this_tree():
    import os
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(rr.__file__).startswith(here), rr.__file__


@pytest.fixture
def r2(monkeypatch):
    monkeypatch.delenv(rr.ROUTING_REPLAY_ENV, raising = False)
    monkeypatch.setenv(rr.ROUTING_REPLAY_R2_ENV, "1")
    rr.reset_routing_replay()
    yield rr
    rr.reset_routing_replay()


class _LoopedLayers(torch.nn.ModuleList):
    """The decoder's `self.layers[:n]` walks the looped layers PASSES times, as Inkling-2's forward does."""

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [super(_LoopedLayers, self).__getitem__(i) for i in ORDER]
        return super().__getitem__(idx)


def _model(seed = 0):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(seed)
    config = Qwen3MoeConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, moe_intermediate_size = 16,
        num_hidden_layers = NUM_LAYERS, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8,
        num_experts = NUM_EXPERTS, num_experts_per_tok = TOP_K, norm_topk_prob = True, pad_token_id = PAD,
    )
    model = Qwen3MoeForCausalLM(config).float()
    model.model.layers = _LoopedLayers(list(model.model.layers))
    model.config.loop_num_passes = PASSES
    # One KV cache slot per layer: the passes would append to it three times.
    model.config.use_cache = False
    for layer in model.model.layers:
        layer.mlp.gate.weight.data.normal_(0, 0.5)
    return model


class _Calls:
    """Expert ids of every router call of the last forward, in call order (registered after install: replayed ids)."""

    def __init__(self, model):
        self.calls = []
        self.handles = [
            layer.mlp.gate.register_forward_hook(lambda m, a, out, i = i: self.calls.append((i, out[2].detach().clone())))
            for i, layer in enumerate(model.model.layers)
        ]

    def take(self):
        calls, self.calls = self.calls, []
        assert [i for i, _ in calls] == ORDER
        return torch.stack([ids for _, ids in calls], dim = 1).sort(-1).values


def _llm():
    # A vLLM stand-in: its generate call marks the rollout R2 records pi_old after.
    return SimpleNamespace(generate = lambda *a, **k: [])


def _install(model):
    llm = _llm()
    assert rr.install_routing_replay(model, llm, SimpleNamespace(pad_token_id = PAD)) == NUM_LAYERS
    calls = _Calls(model)
    llm.generate(["rollout"])
    return calls


def _policy_update(model, seed = 3):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.gate.weight.add_(torch.randn(layer.mlp.gate.weight.shape, generator = generator) * 0.5)


def _batch():
    input_ids = torch.tensor([[PAD, PAD, 5, 6, 7, 30, 31, 32], [8, 9, 10, 11, 40, 41, 42, 43]])
    return input_ids, (input_ids != PAD).long()


def _assert_visits_differ(ids, mask):
    # Each pass of a looped layer routes its tokens elsewhere: a store keyed by layer would replay the wrong pass.
    keep = mask.reshape(-1).bool()
    for layer in range(LOOP_START, LOOP_END):
        cols = [c for c, i in enumerate(ORDER) if i == layer]
        for a, b in zip(cols, cols[1:]):
            assert not torch.equal(ids[keep, a], ids[keep, b]), (layer, a, b)


@pytest.mark.parametrize("old_mode", ["no_grad", "inference_mode"])
def test_every_visit_replays_its_own_old_policy_experts(r2, old_mode):
    model = _model()
    calls = _install(model)
    input_ids, mask = _batch()
    with (torch.no_grad() if old_mode == "no_grad" else torch.inference_mode()):
        model(input_ids = input_ids, attention_mask = mask)
    old = calls.take()
    _assert_visits_differ(old, mask)
    assert rr.routing_replay_stats()["r2_recorded"] == 2

    _policy_update(model)
    model.train()
    model(input_ids = input_ids, attention_mask = mask).logits.float().pow(2).mean().backward()
    keep = mask.reshape(-1).bool()
    assert torch.equal(calls.take()[keep], old[keep])
    assert rr.routing_replay_stats()["r2_replayed_tokens"] == int(mask.sum())
    assert model.model.layers[LOOP_START].mlp.gate.weight.grad.abs().sum() > 0


def test_without_r2_the_looped_passes_route_differently(monkeypatch):
    # Base arm: the policy update really moves every pass's routes.
    monkeypatch.delenv(rr.ROUTING_REPLAY_R2_ENV, raising = False)
    model = _model()
    calls = _Calls(model)
    input_ids, mask = _batch()
    with torch.no_grad():
        model(input_ids = input_ids, attention_mask = mask)
    old = calls.take()
    _policy_update(model)
    model(input_ids = input_ids, attention_mask = mask)
    new = calls.take()
    keep = mask.reshape(-1).bool()
    for col in range(len(ORDER)):
        assert not torch.equal(new[keep, col], old[keep, col]), col


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_checkpoint_recompute_replays_each_visit(r2, use_reentrant):
    input_ids, mask = _batch()

    def run(checkpointing):
        rr.reset_routing_replay()
        m = _model()
        calls = _install(m)
        with torch.no_grad():
            m(input_ids = input_ids, attention_mask = mask)
        old = calls.take()
        _policy_update(m)
        m.train()
        if checkpointing:
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": use_reentrant})
        m.model.embed_tokens.weight.requires_grad_(True)
        logits = m(input_ids = input_ids, attention_mask = mask).logits
        now = calls.take()
        logits.float().pow(2).mean().backward()
        stats = rr.routing_replay_stats()
        grads = [layer.mlp.gate.weight.grad.clone() for layer in m.model.layers]
        grads.append(m.model.embed_tokens.weight.grad.clone())
        return logits.detach(), grads, old, now, stats

    plain = run(False)
    gc = run(True)
    keep = mask.reshape(-1).bool()
    for _, _, old, now, _ in (plain, gc):
        assert torch.equal(now[keep], old[keep])
    # Every looped visit's recompute found its own forward's routes (reentrant recomputes the router calls too).
    assert gc[4]["router_calls_recomputed"] >= len(ORDER) if use_reentrant else gc[4]["router_calls_recomputed"] > 0
    torch.testing.assert_close(gc[0], plain[0], rtol = 1e-5, atol = 1e-6)
    for got, want in zip(gc[1], plain[1]):
        torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-6)


def test_r2_rows_hold_one_route_per_visit(r2):
    model = _model()
    calls = _install(model)
    ids = torch.tensor([[5, 6, 7, 30, 31, 32]])
    with torch.no_grad():
        model(input_ids = ids, attention_mask = torch.ones_like(ids))
    old = calls.take()
    rows = rr._STATE.r2_exact[tuple(ids[0].tolist())]
    assert rows.shape == (6, NUM_LAYERS * PASSES, TOP_K)
    for col, layer in enumerate(ORDER):
        visit = ORDER[:col].count(layer)
        assert torch.equal(torch.from_numpy(rows[:, visit * NUM_LAYERS + layer]).long().sort(-1).values, old[:, col])
    # Rows no call wrote (visits past the first of the unlooped layer 0) stay natural.
    assert (rows[:, NUM_LAYERS + 0] == -1).all() and (rows[:, 2 * NUM_LAYERS + 0] == -1).all()


def test_rollout_replay_stays_off_for_looped_models(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    monkeypatch.delenv(rr.ROUTING_REPLAY_R2_ENV, raising = False)
    monkeypatch.setattr(rr, "_engine_arg_names", lambda: {"enable_return_routed_experts"})
    rr.reset_routing_replay()
    looped = _model()
    with pytest.warns(UserWarning, match = "looped model"):
        assert rr.routing_replay_engine_args(looped.config) == {}
    with pytest.warns(UserWarning, match = "looped model"):
        assert rr.install_routing_replay(looped, _llm(), SimpleNamespace(pad_token_id = PAD)) == 0
    # R3 and R2 together: R2 is installed, the vLLM captures are never recorded.
    monkeypatch.setenv(rr.ROUTING_REPLAY_R2_ENV, "1")
    rr.reset_routing_replay()
    looped = _model()
    llm = SimpleNamespace(generate = lambda *a, **k: [SimpleNamespace(prompt_token_ids = [1], outputs = [])])
    with pytest.warns(UserWarning, match = "looped model"):
        assert rr.install_routing_replay(looped, llm, SimpleNamespace(pad_token_id = PAD)) == NUM_LAYERS
    llm.generate(["x"])
    assert rr._STATE.r2_rollout == 1 and not rr._STATE.generations
    rr.reset_routing_replay()


def _inkling2_loop(seed = 0):
    pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

    config = Inkling2LoopTextConfig(
        vocab_size = 64, unpadded_vocab_size = 64, hidden_size = 32, num_hidden_layers = 4,
        num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16, swa_num_attention_heads = 2,
        swa_num_key_value_heads = 1, swa_head_dim = 16, d_rel = 4, rel_extent = 8, sliding_window_size = 4,
        n_routed_experts = NUM_EXPERTS, num_experts_per_tok = TOP_K, moe_intermediate_size = 16,
        loop_layer_index_start = 1, loop_layer_index_end = 3, loop_num_passes = PASSES, loop_gate_rank = 4,
        n_layers_per_attn_res_block = 1, pad_token_id = PAD,
    )
    torch.manual_seed(seed)
    model = Inkling2LoopForCausalLM(config).float()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        # Random init leaves gates and residual queries flat: give every path signal.
        for name, p in model.named_parameters():
            p.copy_(torch.randn(p.shape, generator = generator) * (0.5 if "gate" in name else 0.1))
    return model


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_inkling2_loop_checkpointed_replay_matches(r2, use_reentrant):
    input_ids, mask = _batch()

    def run(checkpointing):
        rr.reset_routing_replay()
        m = _inkling2_loop()
        routers = [mod for name, mod in m.named_modules() if type(mod).__name__.endswith("TopKRouter")]
        llm = _llm()
        assert rr.install_routing_replay(m, llm, SimpleNamespace(pad_token_id = PAD)) == len(routers)
        calls = []
        for r in routers:
            r.register_forward_hook(lambda mod, a, out: calls.append(out[2].detach().sort(-1).values.clone()))
        llm.generate(["rollout"])
        with torch.no_grad():
            m(input_ids = input_ids, attention_mask = mask)
        old, calls[:] = list(calls), []
        _policy_update_all(m)
        m.train()
        if checkpointing:
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": use_reentrant})
            m.get_input_embeddings().weight.requires_grad_(True)
        logits = m(input_ids = input_ids, attention_mask = mask).logits
        now, calls[:] = list(calls), []
        logits.float().pow(2).mean().backward()
        grads = [p.grad.clone() for p in m.parameters() if p.grad is not None]
        return logits.detach(), grads, old, now, len(routers), rr.routing_replay_stats()

    plain = run(False)
    gc = run(True)
    keep = mask.reshape(-1).bool()
    for _, _, old, now, routers, _ in (plain, gc):
        # More router calls than routers: the looped layers' routers run once per pass.
        assert len(old) == len(now) == routers + (PASSES - 1) * (LOOP_END - LOOP_START)
        assert sum(not torch.equal(a[keep], b[keep]) for a, b in zip(old[1:], old[:-1])) > 0
        for a, b in zip(old, now):
            assert torch.equal(a[keep], b[keep])
    assert plain[5]["r2_replayed_tokens"] == int(mask.sum()) and gc[5]["router_calls_recomputed"] > 0
    torch.testing.assert_close(gc[0], plain[0], rtol = 1e-5, atol = 1e-6)
    assert len(gc[1]) == len(plain[1])
    for got, want in zip(gc[1], plain[1]):
        torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-6)


def _policy_update_all(model, seed = 3):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, mod in model.named_modules():
            if type(mod).__name__.endswith("TopKRouter"):
                mod.weight.add_(torch.randn(mod.weight.shape, generator = generator) * 0.5)
