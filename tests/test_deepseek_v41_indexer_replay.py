# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _dsv41_impl import available, pin_patch_target  # noqa: E402

IMPLS = available()
pytestmark = pytest.mark.skipif(
    not IMPLS, reason = "needs a DeepSeek-V4.1 implementation (transformers port, or unsloth's native module)"
)


@pytest.fixture(params = IMPLS or [None], ids = lambda impl: getattr(impl, "name", "none"))
def impl(request, monkeypatch):
    request.param.register()
    pin_patch_target(request.param, monkeypatch)
    from unsloth_zoo.temporary_patches.deepseek_v41 import patch_deepseek_v41_gradient_checkpointing

    patch_deepseek_v41_gradient_checkpointing()
    return request.param


def _tiny_model(impl):
    # Index sources: layers 2-3 candidate-free, 4 the candidate source, 5 a reader; n_comp > index_topk.
    config = impl.TextConfig(
        vocab_size = 256, hidden_size = 64, num_hidden_layers = 6, num_attention_heads = 2, head_dim = 64,
        qk_rope_head_dim = 16, q_lora_rank = 32, o_groups = 2, o_lora_rank = 16, moe_intermediate_size = 32,
        n_routed_experts = 4, num_experts_per_tok = 2, sliding_window = 8,
        compress_ratios = [0, 0, 2, 2, 1, 1], kv_source_layer_ids = [2, 4], index_source_layer_ids = [2, 3, 4, 5],
        candidate_source_layer_id = 4, candidate_topk_blocks = 2, candidate_block_size = 2, index_n_heads = 2,
        index_head_dim = 32, index_topk = 4, hc_mult = 2, hc_sinkhorn_iters = 3, engram_layer_ids = [],
        num_nextn_predict_layers = 0, rms_norm_eps = 1e-6,
    )
    torch.manual_seed(0)
    model = impl.modeling.DeepseekV41ForCausalLM(config).float()
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.05)
    return model


def _indexers(model):
    return [m for m in model.modules() if type(m).__name__ == "DeepseekV41Indexer"]


def _step(model, ids, gradient_checkpointing, retain_graph = False):
    """Scorings are counted at weights_proj, which replay skips."""
    counts = {"forward": 0, "backward": 0}
    phase = ["forward"]
    hooks = [
        indexer.weights_proj.register_forward_hook(lambda *_: counts.__setitem__(phase[0], counts[phase[0]] + 1))
        for indexer in _indexers(model)
    ]
    try:
        model.zero_grad(set_to_none = True)
        if gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()
        model.train()
        loss = model(input_ids = ids, labels = ids, use_cache = False).loss
        phase[0] = "backward"
        loss.backward(retain_graph = retain_graph)
        if retain_graph:
            loss.backward()
    finally:
        for hook in hooks:
            hook.remove()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, counts["forward"], counts["backward"]


def _selection_stats():
    import collections

    from unsloth_zoo import gradient_checkpointing as gc_module

    stats = getattr(gc_module, "GC_SELECTION_STATS", collections.Counter())
    stats.clear()
    return stats


def _ids():
    return torch.randint(0, 256, (2, 24), generator = torch.Generator().manual_seed(0))


@pytest.fixture
def one_thread():
    # Multi-threaded CPU reductions are not bitwise reproducible.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_recompute_replays_the_indexer_selection(impl, monkeypatch, one_thread):
    model = _tiny_model(impl)
    n_index = len(_indexers(model))
    assert n_index == 4
    ids = _ids()

    monkeypatch.setenv("UNSLOTH_GC_REPLAY_SELECTION", "0")
    loss_off, g_off, fwd_off, bwd_off = _step(model, ids, True)
    monkeypatch.delenv("UNSLOTH_GC_REPLAY_SELECTION")
    stats = _selection_stats()
    loss_on, g_on, fwd_on, bwd_on = _step(model, ids, True)

    assert (fwd_off, bwd_off) == (n_index, n_index)
    assert (fwd_on, bwd_on) == (n_index, 0)
    assert stats["stored"] == n_index
    assert stats["reused"] == n_index
    assert stats["mismatch"] == 0 and stats["unmatched"] == 0
    assert torch.equal(loss_on, loss_off)
    assert g_on.keys() == g_off.keys()
    for name in g_off:
        assert torch.equal(g_on[name], g_off[name]), name

    loss_ref, g_ref, _, _ = _step(model, ids, False)
    torch.testing.assert_close(loss_on, loss_ref)
    assert g_ref.keys() == g_on.keys()
    for name in g_ref:
        torch.testing.assert_close(g_on[name], g_ref[name], rtol = 1e-4, atol = 1e-6, msg = name)


def test_second_backward_replays_again(impl):
    model = _tiny_model(impl)
    n_index = len(_indexers(model))
    ids = _ids()
    stats = _selection_stats()
    loss, grads, fwd, bwd = _step(model, ids, True, retain_graph = True)
    assert (fwd, bwd) == (n_index, 0)
    assert stats["reused"] == 2 * n_index
    loss1, grads1, _, _ = _step(model, ids, True)
    for name in grads1:
        torch.testing.assert_close(grads[name], 2 * grads1[name], rtol = 1e-5, atol = 1e-7, msg = name)


def test_no_frame_outside_checkpointing(impl):
    model = _tiny_model(impl)
    n_index = len(_indexers(model))
    ids = _ids()
    stats = _selection_stats()
    _, _, fwd, bwd = _step(model, ids, False)
    assert (fwd, bwd) == (n_index, 0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    with torch.no_grad():
        model(input_ids = ids, use_cache = False)
    assert sum(stats.values()) == 0


def test_replay_reaches_an_indexer_class_a_compiled_cache_installed(impl, monkeypatch, one_thread):
    """The compiled cache swaps in an indexer class; the post_compile run wraps it."""
    from unsloth_zoo.temporary_patches.deepseek_v41 import patch_deepseek_v41_gradient_checkpointing

    original = impl.modeling.DeepseekV41Indexer
    unwrapped = getattr(original.forward, "_unsloth_original", original.forward)
    compiled = type("DeepseekV41Indexer", (original,), {"forward": unwrapped})
    monkeypatch.setattr(impl.modeling, "DeepseekV41Indexer", compiled)
    patch_deepseek_v41_gradient_checkpointing()
    assert getattr(compiled.forward, "_unsloth_selection_replay", False)

    model = _tiny_model(impl)
    assert {type(m) for m in _indexers(model)} == {compiled}
    _, _, fwd_on, bwd_on = _step(model, _ids(), True)
    assert (fwd_on, bwd_on) == (len(_indexers(model)), 0)
