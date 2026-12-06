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

"""Rollout routing replay (R3) on looped models (Inkling-2 style). vLLM >= 0.35 sizes its routed experts capture to
`num_layer_visits` and writes one row per layer visit in execution order (the layers before the loop, every pass of
the looped layers, then the layers after it); the trainer replays each visit's rollout experts. A vLLM that keeps one
row per layer leaves R3 off. CPU only: a stand-in vLLM module provides the capture shape function."""

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
try:
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter  # noqa: F401
except Exception:
    pytest.skip("needs transformers >= 5 router modules", allow_module_level = True)

import unsloth_zoo.routing_replay as rr

PAD = 0
NUM_LAYERS = 4
LOOP_START, LOOP_END, PASSES = 1, 3, 3
NUM_EXPERTS = 8
TOP_K = 2
# Router calls of one forward: layer 0, layers 1-2 three times, then layer 3.
ORDER = [0] + list(range(LOOP_START, LOOP_END)) * PASSES + list(range(LOOP_END, NUM_LAYERS))
NUM_VISITS = NUM_LAYERS + (PASSES - 1) * (LOOP_END - LOOP_START)


def test_imports_this_tree():
    import os
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(rr.__file__).startswith(here), rr.__file__


def _fake_vllm(monkeypatch, per_visit):
    """A stand-in for vllm.model_executor.layers.fused_moe.routed_experts_capturer: per_visit mirrors vLLM >= 0.35
    (rows = hf_text_config.num_layer_visits), else one row per layer as before."""
    def shape(vllm_config):
        model_config = vllm_config.model_config
        layers = model_config.get_total_num_hidden_layers()
        if per_visit:
            layers = getattr(model_config.hf_text_config, "num_layer_visits", None) or layers
        return layers, model_config.get_num_experts(), model_config.get_num_experts_per_tok()

    names = ["vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.fused_moe"]
    parent = None
    for name in names + [names[-1] + ".routed_experts_capturer"]:
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        if parent is not None:
            setattr(parent, name.rpartition(".")[2], module)
        parent = module
    parent._get_routed_experts_shape = shape


@pytest.fixture
def r3(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    monkeypatch.setenv(rr.ROUTING_REPLAY_WEIGHTS_ENV, "0")
    monkeypatch.delenv(rr.ROUTING_REPLAY_R2_ENV, raising = False)
    monkeypatch.setattr(rr, "_engine_arg_names", lambda: {"enable_return_routed_experts"})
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
    # Inkling-2's config fields: loop_layer_index_start / end and loop_num_passes.
    model.config.loop_num_passes = PASSES
    model.config.loop_layer_index_start = LOOP_START
    model.config.loop_layer_index_end = LOOP_END
    model.config.use_cache = False
    for layer in model.model.layers:
        layer.mlp.gate.weight.data.normal_(0, 0.5)
    return model


def _inkling2_loop(seed = 0):
    pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

    config = Inkling2LoopTextConfig(
        vocab_size = 64, unpadded_vocab_size = 64, hidden_size = 32, num_hidden_layers = NUM_LAYERS,
        num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16, swa_num_attention_heads = 2,
        swa_num_key_value_heads = 1, swa_head_dim = 16, d_rel = 4, rel_extent = 8, sliding_window_size = 4,
        n_routed_experts = NUM_EXPERTS, num_experts_per_tok = TOP_K, moe_intermediate_size = 16,
        loop_layer_index_start = LOOP_START, loop_layer_index_end = LOOP_END, loop_num_passes = PASSES,
        loop_gate_rank = 4, n_layers_per_attn_res_block = 1, pad_token_id = PAD,
    )
    torch.manual_seed(seed)
    model = Inkling2LoopForCausalLM(config).float()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        # Random init leaves gates and residual queries flat: give every path signal.
        for name, p in model.named_parameters():
            p.copy_(torch.randn(p.shape, generator = generator) * (0.5 if "gate" in name else 0.1))
    return model


def _routers(model):
    return [m for m in model.modules() if type(m).__name__.endswith("TopKRouter")]


class _Calls:
    """Expert ids of every router call, in call order (registered after install: the replayed ids)."""

    def __init__(self, model):
        self.calls = []
        self.handles = [
            router.register_forward_hook(lambda m, a, out: self.calls.append(out[2].detach().reshape(-1, TOP_K).clone()))
            for router in _routers(model)
        ]

    def remove(self):
        for handle in self.handles:
            handle.remove()

    def take(self):
        calls, self.calls = self.calls, []
        assert len(calls) == NUM_VISITS
        return torch.stack(calls, dim = 1).sort(-1).values


def _policy_update(model, seed = 3):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for router in _routers(model):
            router.weight.add_(torch.randn(router.weight.shape, generator = generator) * 0.5)


PROMPT, COMPLETION = [5, 6, 7], [30, 31, 32]


def _rollout_llm(rollout):
    # vLLM's capture: one row per layer visit in execution order, i.e. the router call order. The last sampled
    # token is never forwarded, so it has no row.
    routed = rollout.numpy().astype(np.uint8)[: len(PROMPT) + len(COMPLETION) - 1]
    output = SimpleNamespace(prompt_token_ids = PROMPT, outputs = [SimpleNamespace(token_ids = COMPLETION, routed_experts = routed)])
    return SimpleNamespace(generate = lambda *a, **k: [output])


def test_visit_map_matches_vllm_layer_visit_ids():
    config = SimpleNamespace(
        num_hidden_layers = 6, loop_num_passes = 3, loop_layer_index_start = 2, loop_layer_index_end = 4,
    )
    keys, rows, width = rr._visit_map(config)
    assert width == 6 + 2 * 2
    # vLLM's rows: 0, 1 before the loop, 2-3 / 4-5 / 6-7 for the three passes, 8, 9 after it.
    want = {(0, 0): 0, (1, 0): 1, (2, 0): 2, (3, 0): 3, (2, 1): 4, (3, 1): 5, (2, 2): 6, (3, 2): 7, (4, 0): 8, (5, 0): 9}
    got = {(k % 6, k // 6): r for k, r in zip(keys.tolist(), rows.tolist())}
    assert got == want
    # loop_config (the checkpoint's form) and a text_config wrapper give the same map.
    nested = SimpleNamespace(text_config = SimpleNamespace(
        num_hidden_layers = 6, loop_num_passes = 3, loop_config = {"core_start": 2, "core_end": 4, "num_passes": 3},
    ))
    assert all(torch.equal(a, b) for a, b in zip(rr._visit_map(nested)[:2], (keys, rows)))
    assert rr._visit_map(SimpleNamespace(num_hidden_layers = 6, loop_num_passes = 3)) is None
    assert rr._visit_map(SimpleNamespace(num_hidden_layers = 6)) is None


@pytest.mark.parametrize("per_visit", [True, False])
def test_engine_args_follow_the_vllm_capture(r3, monkeypatch, per_visit):
    _fake_vllm(monkeypatch, per_visit)
    config = _model().config
    if per_visit:
        assert rr.routing_replay_engine_args(config) == {"enable_return_routed_experts": True}
    else:
        with pytest.warns(UserWarning, match = "looped model"):
            assert rr.routing_replay_engine_args(config) == {}


def _replay_run(r3, monkeypatch, make_model, checkpointing = False):
    _fake_vllm(monkeypatch, True)
    model = make_model()
    calls = _Calls(model)
    ids = torch.tensor([PROMPT + COMPLETION])
    with torch.no_grad():
        model(input_ids = ids, attention_mask = torch.ones_like(ids))
    rollout = calls.take()
    calls.remove()
    # Each pass of a looped layer routes elsewhere: one row per layer would replay the wrong pass.
    for layer in range(LOOP_START, LOOP_END):
        cols = [c for c, i in enumerate(ORDER) if i == layer]
        assert any(not torch.equal(rollout[:, a], rollout[:, b]) for a, b in zip(cols, cols[1:])), layer
    rr.reset_routing_replay()
    llm = _rollout_llm(rollout)
    assert rr.install_routing_replay(model, llm, SimpleNamespace(pad_token_id = PAD)) == len(_routers(model))
    assert not rr._STATE.r3_off and rr._STATE.visit_map[2] == NUM_VISITS
    calls = _Calls(model)
    llm.generate(["rollout"])
    _policy_update(model)
    model.train()
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
        model.get_input_embeddings().weight.requires_grad_(True)
    logits = model(input_ids = ids, attention_mask = torch.ones_like(ids)).logits
    now = calls.take()
    logits.float().pow(2).mean().backward()
    return rollout, now, logits.detach(), rr.routing_replay_stats()


def test_every_visit_replays_its_rollout_experts(r3, monkeypatch):
    rollout, now, _, stats = _replay_run(r3, monkeypatch, _model)
    forwarded = len(PROMPT) + len(COMPLETION) - 1
    # 100% agreement on every replayed token and visit; the last token has no rollout row.
    assert torch.equal(now[:forwarded], rollout[:forwarded])
    assert stats["replayed_tokens"] == len(PROMPT) + len(COMPLETION)
    assert stats["router_calls_replayed"] == NUM_VISITS


def test_without_replay_the_update_moves_the_routes(monkeypatch):
    # Base arm for the test above: the policy update really changes the routes.
    monkeypatch.delenv(rr.ROUTING_REPLAY_ENV, raising = False)
    model = _model()
    calls = _Calls(model)
    ids = torch.tensor([PROMPT + COMPLETION])
    with torch.no_grad():
        model(input_ids = ids)
    old = calls.take()
    _policy_update(model)
    model(input_ids = ids)
    assert not torch.equal(calls.take()[:-1], old[:-1])


def test_checkpoint_recompute_keeps_the_rollout_routes(r3, monkeypatch):
    _, _, plain, _ = _replay_run(r3, monkeypatch, _model)
    rr.reset_routing_replay()
    rollout, now, gc, stats = _replay_run(r3, monkeypatch, _model, checkpointing = True)
    forwarded = len(PROMPT) + len(COMPLETION) - 1
    assert torch.equal(now[:forwarded], rollout[:forwarded])
    assert stats["router_calls_recomputed"] > 0
    torch.testing.assert_close(gc, plain, rtol = 1e-5, atol = 1e-6)


def test_inkling2_loop_replays_every_pass(r3, monkeypatch):
    rollout, now, _, stats = _replay_run(r3, monkeypatch, _inkling2_loop)
    forwarded = len(PROMPT) + len(COMPLETION) - 1
    assert torch.equal(now[:forwarded], rollout[:forwarded])
    assert stats["router_calls_replayed"] == NUM_VISITS


def test_one_row_per_layer_vllm_keeps_r3_off(r3, monkeypatch):
    _fake_vllm(monkeypatch, False)
    model = _model()
    with pytest.warns(UserWarning, match = "looped model"):
        assert rr.install_routing_replay(model, SimpleNamespace(generate = lambda *a, **k: []), SimpleNamespace(pad_token_id = PAD)) == 0
