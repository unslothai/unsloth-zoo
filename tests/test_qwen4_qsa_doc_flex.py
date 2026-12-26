# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

modeling = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
if not hasattr(modeling, "select_compression_indices"):
    pytest.skip("needs transformers >= 5.26 top-k QSA", allow_module_level = True)
flex_attention = pytest.importorskip("torch.nn.attention.flex_attention")

from unsloth_zoo.temporary_patches import qwen4_exp as zoo  # noqa: E402

BUDGET, RATIO = 32, 4


def _model(layers = 2, family = "Qwen4Moe"):
    import transformers as T
    config = getattr(T, f"{family}TextConfig")(
        vocab_size = 97, hidden_size = 64, num_hidden_layers = layers, layer_types = ["indexed_attention"] * layers,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, max_position_embeddings = 512,
        moe_intermediate_size = 32, shared_expert_intermediate_size = 32, num_experts = 4, num_experts_per_tok = 2,
        indexer_n_heads = 2, indexer_kv_heads = 1, indexer_head_dim = 16, indexer_budget = BUDGET,
        indexer_compress_ratio = RATIO, ple_layer_ids = [], hc_count = 2, hc_lowrank = 8,
        rope_parameters = dict(rope_type = "default", rope_theta = 10000.0, partial_rotary_factor = 0.5,
                               mrope_section = [2, 1, 1], mrope_interleaved = True),
        tie_word_embeddings = False, attn_implementation = "sdpa",
    )
    torch.manual_seed(0)
    model = getattr(T, f"{family}ForCausalLM")(config).float().eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.1)
    return model


@pytest.fixture(scope = "module")
def patched():
    zoo._patch_qwen4_topk_qsa(modeling, "Qwen4Moe")
    if modeling.Qwen4MoeTextAttention.forward is not zoo.qwen4_topk_attention_forward:
        pytest.skip("top-k QSA forward not patched on this transformers")
    return modeling


def _packed_logits(model, docs, mode, monkeypatch):
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_DOC_FLEX", mode)
    ids = torch.cat(docs)[None]
    cu = torch.tensor([0] + [len(d) for d in docs]).cumsum(0).int().to(ids.device)
    pos = torch.cat([torch.arange(len(d)) for d in docs])[None].to(ids.device)
    return model(input_ids = ids, position_ids = pos, cu_seq_lens_q = cu, use_cache = False).logits[0]


def _doc_logits(model, docs):
    return torch.cat([model(input_ids = d[None], use_cache = False).logits[0] for d in docs])


def _docs(lengths, seed = 0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(1, 97, (n,), generator = g) for n in lengths]


def test_packed_documents_within_budget_use_one_flex_mask(patched, monkeypatch):
    model = _model()
    docs = _docs([BUDGET + RATIO - 1, 7, 20, 1, BUDGET])
    with torch.no_grad():
        per_doc = _doc_logits(model, docs)
        stock = _packed_logits(model, docs, "0", monkeypatch)
        stats = dict(zoo.QWEN4_QSA_DOC_FLEX_STATS)
        flex = _packed_logits(model, docs, "force", monkeypatch)
    assert zoo.QWEN4_QSA_DOC_FLEX_STATS["flex"] - stats["flex"] == 2
    assert zoo.QWEN4_QSA_DOC_FLEX_STATS["masks"] - stats["masks"] == 1
    torch.testing.assert_close(stock, per_doc, atol = 2e-5, rtol = 1e-5)
    torch.testing.assert_close(flex, per_doc, atol = 2e-5, rtol = 1e-5)


def test_flash_next_qwen4_exp_packs_on_flex(monkeypatch):
    exp = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
    zoo._patch_qwen4_topk_qsa(exp, "Qwen4Exp")
    if exp.Qwen4ExpTextAttention.forward is not zoo.qwen4_topk_attention_forward:
        pytest.skip("top-k QSA forward not patched for qwen4_exp")
    model = _model(family = "Qwen4Exp")
    docs = _docs([BUDGET + RATIO - 1, 7, 20, BUDGET], seed = 7)
    with torch.no_grad():
        per_doc = _doc_logits(model, docs)
        stats = zoo.QWEN4_QSA_DOC_FLEX_STATS["flex"]
        flex = _packed_logits(model, docs, "force", monkeypatch)
    assert zoo.QWEN4_QSA_DOC_FLEX_STATS["flex"] - stats == 2
    torch.testing.assert_close(flex, per_doc, atol = 2e-5, rtol = 1e-5)


def test_document_over_budget_keeps_the_indexer(patched, monkeypatch):
    model = _model()
    docs = _docs([BUDGET + RATIO, 9], seed = 1)
    with torch.no_grad():
        stats = dict(zoo.QWEN4_QSA_DOC_FLEX_STATS)
        flex = _packed_logits(model, docs, "force", monkeypatch)
        stock = _packed_logits(model, docs, "0", monkeypatch)
    assert zoo.QWEN4_QSA_DOC_FLEX_STATS["flex"] == stats["flex"]
    assert zoo.QWEN4_QSA_DOC_FLEX_STATS["over_budget"] > stats["over_budget"]
    torch.testing.assert_close(flex, stock, atol = 0, rtol = 0)


def test_padded_rows_match_stock(patched, monkeypatch):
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
            stats = zoo.QWEN4_QSA_DOC_FLEX_STATS["flex"]
            out[mode] = model(input_ids = ids, attention_mask = mask, use_cache = False).logits
            assert (zoo.QWEN4_QSA_DOC_FLEX_STATS["flex"] > stats) == (mode == "force")
    keep = mask.bool()
    torch.testing.assert_close(out["force"][keep], out["0"][keep], atol = 2e-5, rtol = 1e-5)


def test_packed_gradients_match_stock(patched, monkeypatch):
    model = _model().train()
    docs = _docs([20, 13, 31], seed = 3)
    grads = {}
    for mode in ("0", "force"):
        model.zero_grad()
        _packed_logits(model, docs, mode, monkeypatch).float().logsumexp(-1).sum().backward()
        grads[mode] = {n: p.grad.clone() for n, p in model.named_parameters()
                       if p.grad is not None and "self_attn" in n and "indexer" not in n}
    assert grads["0"].keys() == grads["force"].keys() and grads["0"]
    for name in grads["0"]:
        torch.testing.assert_close(grads["force"][name], grads["0"][name], atol = 1e-5, rtol = 1e-4)


def test_other_attention_routers_and_indexer_stand_ins_are_left_alone(patched, monkeypatch):
    model = _model(layers = 1)
    attention = model.model.layers[0].self_attn
    counts = torch.arange(-4, 21)
    hidden = torch.zeros(1, 20, 64)
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_DOC_FLEX", "force")
    assert zoo._qsa_doc_flex_ok(attention, hidden, counts, {})
    assert not zoo._qsa_doc_flex_ok(attention, hidden, counts, {"unsloth_qsa_dense_causal": True})
    assert not zoo._qsa_doc_flex_ok(attention, hidden, counts[None, None], {})
    attention.__dict__["indexer"] = type("Stand", (), {"compress_ratio": RATIO, "token_budget": 1 << 40})()
    try:
        assert not zoo._qsa_doc_flex_ok(attention, hidden, counts, {})
    finally:
        attention.__dict__.pop("indexer")
    attention.config._attn_implementation = "other_router"
    try:
        assert not zoo._qsa_doc_flex_ok(attention, hidden, counts, {})
    finally:
        attention.config._attn_implementation = "sdpa"
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_DOC_FLEX", "0")
    assert not zoo._qsa_doc_flex_ok(attention, hidden, counts, {})


def test_dense_causal_rows_skip_the_compiler_disabled_check(patched, monkeypatch):
    model = _model(layers = 1)
    attention = model.model.layers[0].self_attn
    calls = []
    monkeypatch.setattr(zoo, "_qsa_doc_flex_ok", lambda *a, **k: calls.append(1) or False)
    hidden = torch.randn(1, 12, 64)
    position_ids = torch.arange(12).view(1, 1, -1).expand(3, 1, -1)
    rope = model.model.rotary_emb(hidden, position_ids)
    with torch.no_grad():
        attention(hidden, rope, attention_mask = torch.arange(13), unsloth_qsa_dense_causal = True)
        assert calls == []
        attention(hidden, rope, attention_mask = torch.arange(13))
    assert calls == [1]


@pytest.mark.parametrize("seed", range(6))
def test_block_mask_is_exact_document_causal(seed):
    g = torch.Generator().manual_seed(seed)
    b, s = 2, 300 + 37 * seed
    documents = torch.full((b, s), -1, dtype = torch.int32)
    for row in range(b):
        pos, doc = int(torch.randint(0, 20, (1,), generator = g)), 0
        while pos < s - 5:
            n = int(torch.randint(1, 160, (1,), generator = g))
            documents[row, pos: pos + n] = doc
            pos += n + int(torch.randint(0, 3, (1,), generator = g))
            doc += 1
    if seed >= 4:
        documents[:, 150:153] = -1
    block_mask = zoo._qsa_document_block_mask(documents)
    positions = torch.arange(s)
    want = (documents[:, :, None] == documents[:, None, :]) & (documents[:, None, :] >= 0) & (
        positions[:, None] >= positions[None, :])
    dense = block_mask.to_dense()[:, 0].bool()
    n = dense.shape[-1]
    padded = torch.nn.functional.pad(want, (0, n * 128 - s, 0, n * 128 - s)).view(b, n, 128, n, 128)
    needed = padded.any(dim = 4).any(dim = 2)
    assert bool((dense | ~needed).all())
    q = torch.randn(b, 2, s, 8, generator = g)
    k, v = torch.randn(b, 1, s, 8, generator = g), torch.randn(b, 1, s, 8, generator = g)
    out = flex_attention.flex_attention(q, k, v, block_mask = block_mask, enable_gqa = True)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k.expand(b, 2, s, 8), v.expand(b, 2, s, 8), attn_mask = want[:, None])
    rows = want.any(-1)[:, None, :, None].expand_as(ref)
    torch.testing.assert_close(out[rows], ref[rows], atol = 1e-5, rtol = 1e-5)
    assert bool((out[~rows] == 0).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA / ROCm GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gpu_packed_flex_matches_stock_forward_and_backward(patched, monkeypatch, dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("no bf16")
    from unsloth_zoo.sparse_attention import _flex_eligible
    model = _model().to("cuda", dtype).train()
    probe = torch.empty((1, 1, 1, 16), device = "cuda", dtype = torch.bfloat16)
    mode = "force" if dtype == torch.float32 else "1"
    if mode == "1" and not _flex_eligible(probe):
        pytest.skip("flex not eligible on this GPU")
    docs = [d.cuda() for d in _docs([BUDGET + RATIO - 1, 7, 20, 1, BUDGET, 13], seed = 5)]
    results = {}
    for arm in ("0", mode, mode):                    # stock, then flex twice (second call reuses the compile)
        model.zero_grad()
        stats = dict(zoo.QWEN4_QSA_DOC_FLEX_STATS)
        logits = _packed_logits(model, docs, arm, monkeypatch)
        logits.float().logsumexp(-1).sum().backward()
        grads = torch.cat([p.grad.flatten().float() for n, p in model.named_parameters()
                           if p.grad is not None and "self_attn" in n and "indexer" not in n])
        flex_calls = zoo.QWEN4_QSA_DOC_FLEX_STATS["flex"] - stats["flex"]
        results[arm] = (logits.float(), grads, flex_calls)
    assert results["0"][2] == 0 and results[mode][2] == 2
    assert zoo.QWEN4_QSA_DOC_FLEX_STATS["fallback"] == 0
    atol = 2e-4 if dtype == torch.float32 else 6e-2
    torch.testing.assert_close(results[mode][0], results["0"][0], atol = atol, rtol = 1e-3 if atol < 1e-3 else 5e-2)
    cos = torch.nn.functional.cosine_similarity(results[mode][1], results["0"][1], dim = 0)
    assert cos > (0.99999 if dtype == torch.float32 else 0.995), cos


def test_compiled_doc_flex_attention_keeps_one_graph_across_lengths(patched, monkeypatch):
    # Graph-break resumes restart from eager values, which need dynamic marks to avoid recompiles.
    from torch._dynamo.testing import CompileCounter

    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_DOC_FLEX", "force")
    model = _model(layers = 1)
    attention = model.model.layers[0].self_attn
    counter = CompileCounter()
    torch._dynamo.reset()
    compiled = torch.compile(attention, backend = counter, dynamic = None)
    frames = []
    for lengths in ([20, 7, 13], [25, 9, 30], [11, 33, 6, 17]):
        docs = _docs(lengths)
        ids = torch.cat(docs)[None]
        cu = torch.tensor([0] + lengths).cumsum(0).int()
        pos = torch.cat([torch.arange(n) for n in lengths]).view(1, 1, -1).expand(3, 1, -1)
        hidden = model.model.embed_tokens(ids).detach()
        counts = modeling.create_compression_mask(
            config = model.config, inputs_embeds = hidden, attention_mask = None, cu_seq_lens_q = cu)
        rope = model.model.rotary_emb(hidden, pos)
        # As the block compiler marks a layer's inputs (sequence dims and the counts mask).
        torch._dynamo.maybe_mark_dynamic(hidden, 1)
        torch._dynamo.maybe_mark_dynamic(counts, counts.dim() - 1)
        for t in rope:
            torch._dynamo.maybe_mark_dynamic(t, t.dim() - 2)
        stats = dict(zoo.QWEN4_QSA_DOC_FLEX_STATS)
        with torch.no_grad():
            compiled(hidden, rope, attention_mask = counts)
        assert zoo.QWEN4_QSA_DOC_FLEX_STATS["flex"] - stats["flex"] == 1
        frames.append(counter.frame_count)
    torch._dynamo.reset()
    assert frames[1] == frames[0] and frames[2] == frames[0], frames


@pytest.mark.skipif(not hasattr(torch.compiler, "set_stance"), reason = "needs torch.compile stances")
@pytest.mark.parametrize("layers", [1, 3])
def test_doc_flex_retries_after_a_layer_major_cache_miss(patched, monkeypatch, layers):
    from torch._dynamo.testing import CompileCounter
    from unsloth_zoo import block_swap_layer_major as lm, sparse_attention

    # Exercise the real Dynamo guards and FlexAttention on CPU. Reentrant recompute uses dense CPU backward.
    monkeypatch.delenv("UNSLOTH_QWEN4_QSA_DOC_FLEX", raising = False)
    monkeypatch.setattr(zoo, "_DOC_FLEX_FAILED", {})
    monkeypatch.setattr(zoo, "QWEN4_QSA_DOC_FLEX_STATS", dict.fromkeys(zoo.QWEN4_QSA_DOC_FLEX_STATS, 0))
    monkeypatch.setattr(sparse_attention, "_flex_eligible", lambda q, kv_len = None: q.shape[:3] == (1, 1, 1))
    counter = CompileCounter()
    monkeypatch.setattr(sparse_attention, "_FLEX", torch.compile(flex_attention.flex_attention, backend = counter))
    model = _model(layers = layers).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})

    def step(n):
        ids = torch.cat(_docs([32] * n))[None]
        pos = torch.arange(32).repeat(n)[None]
        cu = torch.arange(n + 1, dtype = torch.int32) * 32
        out = model(input_ids = ids, position_ids = pos, cu_seq_lens_q = cu, use_cache = False)
        loss = out.logits.square().mean()
        loss.backward()
        return loss.detach()

    torch._dynamo.reset()
    try:
        step(8)
        model.zero_grad(set_to_none = True)
        calls = [lambda: step(16)] * 2
        result, why = lm.run_layer_major(model.model.layers, calls, model = model)
        assert not zoo._DOC_FLEX_FAILED
        if result is None:
            # Retry in standard order, where the new length can compile.
            assert why.startswith(lm.COMPILED_IN_WINDOW), why
            assert all(p.grad is None for p in model.parameters())
            for call in calls:
                call()
        model.zero_grad(set_to_none = True)
        before = zoo.QWEN4_QSA_DOC_FLEX_STATS["flex"]
        result, why = lm.run_layer_major(model.model.layers, calls, model = model)
        assert why is None, why
        assert zoo.QWEN4_QSA_DOC_FLEX_STATS["flex"] == before + 2 * layers
        assert zoo.QWEN4_QSA_DOC_FLEX_STATS["fallback"] == 0
    finally:
        torch._dynamo.reset()
