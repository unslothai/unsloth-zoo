# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Dense qwen4 shares qwen4_moe's top-k QSA, so packed rows take the document flex mask."""

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

modeling = pytest.importorskip("transformers.models.qwen4.modeling_qwen4")
if not hasattr(modeling, "select_compression_indices"):
    pytest.skip("needs transformers >= 5.26 top-k QSA", allow_module_level = True)
pytest.importorskip("torch.nn.attention.flex_attention")

from unsloth_zoo.temporary_patches import qwen4_exp as zoo  # noqa: E402
from unsloth_zoo.temporary_patches.utils import torch_compile_with_fallback as REAL_COMPILE_WITH_FALLBACK  # noqa: E402

BUDGET, RATIO = 32, 4


def _model(layers = 2):
    import transformers as T
    config = T.Qwen4TextConfig(
        vocab_size = 97, hidden_size = 64, intermediate_size = 128, num_hidden_layers = layers,
        layer_types = ["indexed_attention"] * layers, num_attention_heads = 4, num_key_value_heads = 2,
        head_dim = 16, max_position_embeddings = 512, indexer_n_heads = 2, indexer_kv_heads = 1,
        indexer_head_dim = 16, indexer_budget = BUDGET, indexer_compress_ratio = RATIO, hc_count = 2,
        hc_lowrank = 8, rope_parameters = dict(rope_type = "default", rope_theta = 10000.0,
                                               partial_rotary_factor = 0.5, mrope_section = [2, 1, 1],
                                               mrope_interleaved = True),
        tie_word_embeddings = False, attn_implementation = "sdpa",
    )
    torch.manual_seed(0)
    model = T.Qwen4ForCausalLM(config).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.1)
    return model


@pytest.fixture(scope = "module")
def patched():
    attention = modeling.Qwen4TextAttention.forward
    if attention is not zoo.qwen4_topk_attention_forward and not zoo._topk_forward_matches(
        attention, zoo._TOPK_ATTENTION_MARKERS
    ):
        pytest.skip("this transformers' Qwen4 attention is not the top-k QSA forward the patch mirrors")
    zoo.patch_qwen4_exp()
    assert modeling.Qwen4TextAttention.forward is zoo.qwen4_topk_attention_forward
    return modeling


def _packed_logits(model, docs, mode, monkeypatch):
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_DOC_FLEX", mode)
    ids = torch.cat(docs)[None]
    cu = torch.tensor([0] + [len(d) for d in docs]).cumsum(0).int().to(ids.device)
    pos = torch.cat([torch.arange(len(d)) for d in docs])[None].to(ids.device)
    return model(input_ids = ids, position_ids = pos, cu_seq_lens_q = cu, use_cache = False).logits[0]


def _docs(lengths, seed = 0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(1, 97, (n,), generator = g) for n in lengths]


def test_dense_qwen4_indexer_and_attention_are_patched(patched):
    assert zoo._is_transformers_indexer_forward(zoo._TOPK_REFERENCE[("Qwen4TextAttention", "attention")])
    assert modeling.Qwen4TextQSAIndexer.forward is zoo.qwen4_topk_indexer_forward
    zoo.patch_qwen4_exp()
    assert zoo._TOPK_REFERENCE[("Qwen4TextAttention", "attention")] is not zoo.qwen4_topk_attention_forward


def test_dense_qwen4_packed_documents_use_one_flex_mask(patched, monkeypatch):
    model = _model()
    docs = _docs([BUDGET + RATIO - 1, 7, 20, 1, BUDGET])
    with torch.no_grad():
        per_doc = torch.cat([model(input_ids = d[None], use_cache = False).logits[0] for d in docs])
        stock = _packed_logits(model, docs, "0", monkeypatch)
        stats = dict(zoo.QWEN4_QSA_DOC_FLEX_STATS)
        flex = _packed_logits(model, docs, "force", monkeypatch)
    assert zoo.QWEN4_QSA_DOC_FLEX_STATS["flex"] - stats["flex"] == 2
    assert zoo.QWEN4_QSA_DOC_FLEX_STATS["masks"] - stats["masks"] == 1
    torch.testing.assert_close(stock, per_doc, atol = 2e-5, rtol = 1e-5)
    torch.testing.assert_close(flex, per_doc, atol = 2e-5, rtol = 1e-5)


def test_dense_qwen4_packed_gradients_match_stock(patched, monkeypatch):
    model = _model().train()
    docs = _docs([20, 13, 31], seed = 3)
    grads = {}
    for mode in ("0", "force"):
        model.zero_grad()
        _packed_logits(model, docs, mode, monkeypatch).float().logsumexp(-1).sum().backward()
        grads[mode] = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert grads["0"].keys() == grads["force"].keys() and grads["0"]
    for name in grads["0"]:
        torch.testing.assert_close(grads["force"][name], grads["0"][name], atol = 1e-5, rtol = 1e-4)


def test_dense_qwen4_over_budget_document_keeps_the_indexer(patched, monkeypatch):
    model = _model()
    docs = _docs([BUDGET + RATIO, 9], seed = 1)
    with torch.no_grad():
        stats = dict(zoo.QWEN4_QSA_DOC_FLEX_STATS)
        flex = _packed_logits(model, docs, "force", monkeypatch)
        stock = _packed_logits(model, docs, "0", monkeypatch)
    assert zoo.QWEN4_QSA_DOC_FLEX_STATS["flex"] == stats["flex"]
    assert zoo.QWEN4_QSA_DOC_FLEX_STATS["over_budget"] > stats["over_budget"]
    torch.testing.assert_close(flex, stock, atol = 0, rtol = 0)


def test_dense_qwen4_padded_rows_match_stock(patched, monkeypatch):
    model = _model()
    g = torch.Generator().manual_seed(2)
    ids = torch.randint(1, 97, (3, 30), generator = g)
    mask = torch.ones(3, 30, dtype = torch.long)
    mask[0, :9] = 0
    mask[1, 25:] = 0
    out = {}
    with torch.no_grad():
        for mode in ("0", "force"):
            monkeypatch.setenv("UNSLOTH_QWEN4_QSA_DOC_FLEX", mode)
            out[mode] = model(input_ids = ids, attention_mask = mask, use_cache = False).logits
    keep = mask.bool()
    torch.testing.assert_close(out["force"][keep], out["0"][keep], atol = 2e-5, rtol = 1e-5)


@pytest.fixture
def compiled_owner(patched, monkeypatch):
    """The fake compile decorator records and counts instead of compiling."""
    import unsloth_zoo.temporary_patches.utils as zoo_utils
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)  # Core CI sets it
    wrapped, calls = [], [0]

    def fake_compile(fullgraph = False, **kwargs):
        assert fullgraph is False and kwargs.get("dynamic") is True and kwargs.get("options") == {"dce": True}

        def decorate(function):
            wrapped.append(function)

            def compiled(*args, **kw):
                calls[0] += 1
                return function(*args, **kw)
            return compiled
        return decorate

    import sys
    import types
    compiled_module = types.ModuleType("unsloth_compiled_module_qwen4")
    compiled_module.torch_compile_options = {"dce": True}
    monkeypatch.setitem(sys.modules, "unsloth_compiled_module_qwen4", compiled_module)
    # A forward the compiler rebound from its cache file.
    compiled_module.__file__ = "/cache/unsloth_compiled_module_qwen4.py"
    namespace = {}
    exec(compile("def forward(self):\n    pass\n", compiled_module.__file__, "exec"), namespace)
    monkeypatch.setattr(modeling, "_UnslothRebound", type("X", (), {"forward": namespace["forward"]}), raising = False)
    monkeypatch.setattr(zoo_utils, "torch_compile_with_fallback", fake_compile)
    monkeypatch.setattr(zoo, "_TOPK_COMPILED_INDEXER", {})
    return wrapped, calls


def _generate(model, ids, steps = 6):
    with torch.no_grad():
        return model.generate(input_ids = ids, attention_mask = torch.ones_like(ids), max_new_tokens = steps,
                              min_new_tokens = steps, do_sample = False, output_logits = True,
                              return_dict_in_generate = True)


def test_dense_qwen4_cached_indexer_calls_run_the_compiled_stock_forward(compiled_owner, monkeypatch):
    wrapped, calls = compiled_owner
    model = _model()
    ids = torch.stack(_docs([12, 12], seed = 4))
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_COMPILED_INDEXER", "0")
    eager = _generate(model, ids)
    assert calls[0] == 0 and not wrapped
    monkeypatch.delenv("UNSLOTH_QWEN4_QSA_COMPILED_INDEXER")
    compiled = _generate(model, ids)
    assert calls[0] == model.config.num_hidden_layers * 6
    assert wrapped == [zoo._TOPK_REFERENCE[("Qwen4TextQSAIndexer", "indexer")]]
    torch.testing.assert_close(compiled.sequences, eager.sequences, atol = 0, rtol = 0)
    for a, b in zip(compiled.logits, eager.logits):
        torch.testing.assert_close(a, b, atol = 0, rtol = 0)


def test_dense_qwen4_packed_documents_do_not_reach_the_indexer(compiled_owner, monkeypatch):
    wrapped, calls = compiled_owner
    model = _model()
    with torch.no_grad():
        stats = dict(zoo.QWEN4_QSA_DOC_FLEX_STATS)
        _packed_logits(model, _docs([20, 9], seed = 5), "force", monkeypatch)
    assert zoo.QWEN4_QSA_DOC_FLEX_STATS["flex"] > stats["flex"]
    assert calls[0] == 0 and not wrapped


def test_dense_qwen4_uncompiled_owner_keeps_the_eager_indexer(patched, monkeypatch):
    import sys
    monkeypatch.delitem(sys.modules, "unsloth_compiled_module_qwen4", raising = False)
    monkeypatch.setattr(zoo, "_TOPK_COMPILED_INDEXER", {})
    indexer = _model(layers = 1).model.layers[0].self_attn.indexer
    reference = zoo._TOPK_REFERENCE[("Qwen4TextQSAIndexer", "indexer")]
    assert zoo._topk_compiled_indexer(indexer, reference) is reference
    assert not zoo._TOPK_COMPILED_INDEXER


def test_dense_qwen4_outer_compile_traces_the_stock_indexer(compiled_owner, monkeypatch):
    wrapped, calls = compiled_owner
    reference = zoo._TOPK_REFERENCE[("Qwen4TextQSAIndexer", "indexer")]
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert zoo._topk_compiled_indexer(None, reference) is reference
    assert not wrapped and not zoo._TOPK_COMPILED_INDEXER


def test_dense_qwen4_compile_disabled_keeps_the_eager_indexer(compiled_owner, monkeypatch):
    wrapped, calls = compiled_owner
    reference = zoo._TOPK_REFERENCE[("Qwen4TextQSAIndexer", "indexer")]
    monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", "1")
    assert zoo._topk_compiled_indexer(None, reference) is reference
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE")
    # unsloth_compile_transformers(disable=True): generated module present, nothing installed.
    monkeypatch.delattr(modeling, "_UnslothRebound")
    assert zoo._topk_compiled_indexer(None, reference) is reference
    assert not wrapped


@pytest.mark.parametrize("cache", ["dynamic", "static"])
def test_dense_qwen4_layers_share_the_compiled_indexer(compiled_owner, monkeypatch, cache):
    import unsloth_zoo.temporary_patches.utils as zoo_utils
    from transformers import StaticCache
    graphs, real_compile = [], torch.compile

    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward

    monkeypatch.setattr(zoo_utils, "torch_compile_with_fallback", REAL_COMPILE_WITH_FALLBACK)
    monkeypatch.setattr(zoo_utils, "UNSLOTH_COMPILE_DISABLE", False)
    monkeypatch.setattr(torch, "compile", lambda function, fullgraph, dynamic, options: (
        real_compile(function, fullgraph = fullgraph, dynamic = dynamic, backend = backend)))

    def run(layers):
        torch._dynamo.reset()
        graphs.clear()
        monkeypatch.setattr(zoo, "_TOPK_COMPILED_INDEXER", {})
        model = _model(layers)
        ids = torch.stack(_docs([12, 12], seed = 4))
        kwargs = {}
        if cache == "static":
            kwargs["past_key_values"] = StaticCache(config = model.config, max_cache_len = 24)
        with torch.no_grad():
            out = model.generate(input_ids = ids, attention_mask = torch.ones_like(ids), max_new_tokens = 6,
                                 min_new_tokens = 6, do_sample = False, output_logits = True,
                                 return_dict_in_generate = True, **kwargs)
        return torch.stack(out.logits), len(graphs)

    try:
        _, one = run(1)
        logits, four = run(4)
        monkeypatch.setenv("UNSLOTH_QWEN4_QSA_COMPILED_INDEXER", "0")
        eager, none = run(4)
    finally:
        torch._dynamo.reset()
    assert none == 0 and 0 < four <= one + 1, (one, four)
    torch.testing.assert_close(logits, eager, atol = 1e-5, rtol = 1e-5)
