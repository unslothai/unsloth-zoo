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

"""transformers 5.26 Qwen4 QSA: blocked indexer scoring selects like stock; sparse attend matches the dense mask."""
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo.temporary_patches import qwen4_exp as zoo  # noqa: E402

modeling = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
if not hasattr(modeling, "select_compression_indices"):
    pytest.skip(reason = "transformers < 5.26: the QSA indexer returns a selection mask, covered by "
                "test_qwen4_exp_fast_qsa.py", allow_module_level = True)
from transformers.masking_utils import create_compression_mask  # noqa: E402


def _config():
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    config = Qwen4ExpTextConfig(
        hidden_size = 64, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32,
        indexer_budget = 16, indexer_compress_ratio = 4, indexer_head_dim = 16, indexer_n_heads = 2,
        indexer_kv_heads = 1, partial_rotary_factor = 0.25, num_hidden_layers = 2, vocab_size = 128,
        linear_num_key_heads = 2, linear_num_value_heads = 2, linear_key_head_dim = 16, linear_value_head_dim = 16,
        num_experts = 4, num_experts_per_tok = 2, moe_intermediate_size = 16, shared_expert_intermediate_size = 32,
        hc_count = 2, hc_lowrank = 8, ple_layer_ids = [1], ple_embed_dim = 64, ngram_vocab_size_base = 100,
        layer_types = ["linear_attention", "full_attention"], eos_token_id = 1,
    )
    config._attn_implementation = "sdpa"
    return config


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "gpu")
    zoo.patch_qwen4_exp()
    assert modeling.Qwen4ExpTextQSAIndexer.forward is zoo.qwen4_topk_indexer_forward
    assert modeling.Qwen4ExpTextAttention.forward is zoo.qwen4_topk_attention_forward
    return zoo


def _indexer_inputs(config, seq, batch = 2, packed = False):
    torch.manual_seed(0)
    indexer = modeling.Qwen4ExpTextQSAIndexer(config, layer_idx = 1).eval()
    hidden = torch.randn(batch, seq, config.hidden_size)
    rotary = modeling.Qwen4ExpTextRotaryEmbedding(config)
    position_ids = torch.arange(seq).view(1, 1, -1).expand(3, batch, -1)
    position_embeddings = rotary(hidden, position_ids)
    kwargs = {}
    if packed:
        cut = seq // 3
        kwargs["cu_seq_lens_q"] = torch.tensor([0, cut, seq], dtype = torch.int32)
        hidden = hidden[:1]
        position_embeddings = tuple(x[:1] for x in position_embeddings)
    mask = create_compression_mask(config = config, inputs_embeds = hidden, attention_mask = None, cache = None, **kwargs)
    return indexer, hidden, position_embeddings, mask


@pytest.mark.parametrize("packed", [False, True])
def test_chunked_indexer_selects_like_stock(patched, monkeypatch, packed):
    config = _config()
    indexer, hidden, pe, mask = _indexer_inputs(config, seq = 203, packed = packed)
    stock = zoo._topk_reference(indexer, "indexer")
    with torch.no_grad():
        want = stock(indexer, hidden, pe, mask)
        before = dict(zoo.QWEN4_QSA_TOPK_STATS)
        same = indexer(hidden, pe, mask)
        assert zoo.QWEN4_QSA_TOPK_STATS["chunked"] == before["chunked"]
        torch.testing.assert_close(same, want, rtol = 0, atol = 0)
        # 64-row blocks, last one ragged.
        monkeypatch.setattr(zoo, "_TOPK_SCORE_BYTES", 1)
        got = indexer(hidden, pe, mask)
    assert zoo.QWEN4_QSA_TOPK_STATS["chunked"] == before["chunked"] + 1
    assert got.shape == want.shape and got.dtype == want.dtype
    # top-k order may differ between equal scores
    torch.testing.assert_close(got.sort(-1).values, want.sort(-1).values, rtol = 0, atol = 0)


def test_compiled_indexer_keeps_the_chunked_path(patched, monkeypatch):
    # torch 2.15 traces a decorated forward's __module__ as the decorator's module: looked up that way, the modeling
    # module has no helpers and a compiled indexer silently scored every row at once.
    indexer, hidden, pe, mask = _indexer_inputs(_config(), seq = 203)
    select, calls = zoo._qsa_topk_select_rows, []
    monkeypatch.setattr(zoo, "_TOPK_SCORE_BYTES", 1)
    monkeypatch.setattr(zoo, "_qsa_topk_select_rows",
                        torch.compiler.disable(lambda *args: calls.append(args[6]) or select(*args)))
    torch._dynamo.reset()
    with torch.no_grad():
        want = indexer(hidden, pe, mask)
        assert calls == [64]
        got = torch.compile(indexer, backend = "eager")(hidden, pe, mask)
    torch._dynamo.reset()
    assert calls == [64, 64]
    torch.testing.assert_close(got.sort(-1).values, want.sort(-1).values, rtol = 0, atol = 0)


def test_chunked_rows_bound_the_score_tensor(patched):
    # 32K tokens, 4 heads x 8192 groups: 2048-row blocks (256 MiB) instead of 4 GiB; 2K stays stock.
    assert zoo._qsa_topk_rows(1, 32768, 4, 8192) == 2048
    assert zoo._qsa_topk_rows(1, 2048, 4, 512) == 0


def test_sparse_attention_matches_dense_mask(patched, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SPARSE_ATTN_BACKEND", "torch")
    config = _config()
    torch.manual_seed(0)
    model = modeling.Qwen4ExpForCausalLM(config).float().train()
    input_ids = torch.randint(2, 128, (2, 61))

    def run(sparse):
        monkeypatch.setenv("UNSLOTH_QWEN4_QSA_TOPK_SPARSE", "1" if sparse else "0")
        model.zero_grad(set_to_none = True)
        out = model(input_ids = input_ids, labels = input_ids, use_cache = False)
        out.loss.backward()
        return out.loss.detach(), out.logits.detach(), model.model.layers[1].self_attn.q_proj.weight.grad.clone()

    before = dict(zoo.QWEN4_QSA_TOPK_STATS)
    dense_loss, dense_logits, dense_grad = run(False)
    assert zoo.QWEN4_QSA_TOPK_STATS["sparse"] == before["sparse"]
    sparse_loss, sparse_logits, sparse_grad = run(True)
    assert zoo.QWEN4_QSA_TOPK_STATS["sparse"] == before["sparse"] + 1
    torch.testing.assert_close(sparse_logits, dense_logits, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(sparse_grad, dense_grad, rtol = 1e-4, atol = 1e-6)


def test_kill_switches_keep_stock(patched, monkeypatch):
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_CHUNKED", "0")
    assert zoo._qsa_topk_rows(1, 32768, 4, 8192) == 0
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_TOPK_SPARSE", "0")
    monkeypatch.setenv("UNSLOTH_SPARSE_ATTN_BACKEND", "torch")
    config = _config()
    model = modeling.Qwen4ExpForCausalLM(config).float().eval()
    before = dict(zoo.QWEN4_QSA_TOPK_STATS)
    with torch.no_grad():
        model(input_ids = torch.randint(2, 128, (1, 61)), use_cache = False)
    assert zoo.QWEN4_QSA_TOPK_STATS["sparse"] == before["sparse"]
    assert zoo.QWEN4_QSA_TOPK_STATS["reference"] == before["reference"] + 1


def test_config_output_attentions_keeps_eager_weights(patched, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SPARSE_ATTN_BACKEND", "torch")
    config = _config()
    config._attn_implementation = "eager"
    config.output_attentions = True
    model = modeling.Qwen4ExpForCausalLM(config).float().eval()
    with torch.no_grad():
        out = model(input_ids = torch.randint(2, 128, (1, 61)), use_cache = False)
    assert [tuple(a.shape) for a in out.attentions] == [(1, 4, 61, 61)]


def test_no_kernel_card_takes_torch_path_only_when_dense_scores_cannot_fit(patched, monkeypatch):
    # No sparse kernel, 14 GiB free, 16 heads: 8K scores (4 GiB) stay dense, 16K (16 GiB) go torch.
    import types as _types
    from unsloth_zoo import sparse_attention

    monkeypatch.setattr(sparse_attention, "sparse_gqa_fast_path", lambda *a, **k: False)
    monkeypatch.setattr(zoo, "_free_device_bytes", lambda device: 14 << 30)
    config = _types.SimpleNamespace(num_attention_heads = 16, num_key_value_heads = 2, _attn_implementation = "sdpa")
    module = _types.SimpleNamespace(config = config, head_dim = 256, training = True, attention_dropout = 0.0)
    hidden = torch.empty(())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert zoo._qsa_topk_sparse_ok(module, hidden, (1, 8192), {}) is None
    assert zoo._qsa_topk_sparse_ok(module, hidden, (1, 16384), {}) == "torch"
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_TOPK_SPARSE", "0")
    assert zoo._qsa_topk_sparse_ok(module, hidden, (1, 16384), {}) is None


def _attention_case(seq = 41):
    config = _config()
    torch.manual_seed(0)
    module = modeling.Qwen4ExpTextAttention(config, layer_idx = 1).float().train()
    hidden = torch.randn(1, seq, config.hidden_size, requires_grad = True)
    rotary = modeling.Qwen4ExpTextRotaryEmbedding(config)
    cos, sin = rotary(hidden, torch.arange(seq).view(1, 1, -1).expand(3, 1, -1))
    mask = create_compression_mask(config, hidden, torch.ones(1, seq, dtype = torch.long))
    return module, hidden, cos, sin, mask


class _CudaLike:
    # Dynamo reads Tensor.is_cuda from tensor metadata, so a patched property does not reach compiled code.
    is_cuda = True

    def __init__(self, tensor):
        self.tensor, self.device = tensor, tensor.device

    def new_empty(self, shape):
        return self.tensor.new_empty(shape)


def _simulated_card(monkeypatch, free_bytes):
    """No sparse kernel, a CUDA activation, `free_bytes()` free on the card."""
    from unsloth_zoo import sparse_attention

    selector = zoo._qsa_topk_sparse_ok
    monkeypatch.setattr(zoo, "_qsa_topk_sparse_ok", lambda m, h, s, k, p = None: selector(m, _CudaLike(h), s, k, p))
    monkeypatch.setattr(sparse_attention, "sparse_gqa_fast_path", lambda *a, **k: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (free_bytes(), 1 << 50))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 0)


@pytest.mark.parametrize("free_gib,grad,sparse", [(40, False, True), (50, False, False), (50, True, True), (60, True, False)])
def test_dense_budget_counts_math_sdpa_peak(patched, monkeypatch, free_gib, grad, sparse):
    # 16K x 16 heads: 16 GiB of fp32 scores; math SDPA peaks at 3x (48 GiB), 3.5x under grad (56 GiB).
    import types as _types
    from unsloth_zoo import sparse_attention

    monkeypatch.setattr(sparse_attention, "sparse_gqa_fast_path", lambda *a, **k: False)
    monkeypatch.setattr(zoo, "_free_device_bytes", lambda device: free_gib << 30)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    config = _types.SimpleNamespace(num_attention_heads = 16, num_key_value_heads = 2, _attn_implementation = "sdpa")
    module = _types.SimpleNamespace(config = config, head_dim = 256, training = True, attention_dropout = 0.0)
    with torch.set_grad_enabled(grad):
        got = zoo._qsa_topk_sparse_ok(module, torch.empty(()), (1, 16384), {})
    assert got == ("torch" if sparse else None)


def test_free_bytes_respects_per_process_fraction(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (10 << 30, 16 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 2 << 30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 2 << 30)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device = None: 0.5, raising = False)
    assert zoo._free_device_bytes(0) == 6 << 30


@pytest.mark.parametrize("free_bytes,sparse", [(1 << 40, False), (1, True)])
def test_compiled_forward_asks_the_card(patched, monkeypatch, free_bytes, sparse):
    # No size is safe to assume under memory pressure, so a compiled forward probes too (one graph break).
    _simulated_card(monkeypatch, lambda: free_bytes)
    probes = []
    free_device_bytes = zoo._free_device_bytes
    monkeypatch.setattr(zoo, "_free_device_bytes", lambda d: probes.append(d) or free_device_bytes(d))
    module, hidden, cos, sin, mask = _attention_case()

    def block(hidden, cos, sin, mask):
        return module(hidden, (cos, sin), mask)[0].square().mean()

    torch._dynamo.reset()
    before = zoo.QWEN4_QSA_TOPK_STATS.get("sparse_calls", 0)
    want = block(hidden, cos, sin, mask)
    assert (zoo.QWEN4_QSA_TOPK_STATS.get("sparse_calls", 0) > before) is sparse
    probes.clear()
    got = torch.compile(block, backend = "eager")(hidden, cos, sin, mask)
    assert probes
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize("forward_free,recompute_free", [(1, 1 << 40), (1 << 40, 1)])
def test_checkpoint_recompute_reuses_the_forward_choice(patched, monkeypatch, forward_free, recompute_free):
    from torch.utils.checkpoint import checkpoint

    monkeypatch.setenv("UNSLOTH_SPARSE_ATTN_BACKEND", "torch")
    free = [forward_free]
    _simulated_card(monkeypatch, lambda: free[0])
    module, hidden, cos, sin, mask = _attention_case()

    def block(hidden):
        return module(hidden, (cos, sin), mask)[0]

    want, = torch.autograd.grad(block(hidden).square().mean(), hidden)
    before = zoo.QWEN4_QSA_TOPK_STATS.get("sparse_calls", 0)
    out = checkpoint(block, hidden, use_reentrant = False)
    free[0] = recompute_free  # the card crosses the threshold between forward and recomputation
    got, = torch.autograd.grad(out.square().mean(), hidden)
    calls = zoo.QWEN4_QSA_TOPK_STATS.get("sparse_calls", 0) - before
    assert calls == (2 if forward_free == 1 else 0)
    torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-6)


@pytest.mark.parametrize("compiled", [False, True])
def test_checkpointed_forwards_before_one_backward_keep_their_own_choice(patched, monkeypatch, compiled):
    # GRPO scores several same-shape chunks before one backward; the card fills up between them.
    from torch.utils.checkpoint import checkpoint

    monkeypatch.setenv("UNSLOTH_SPARSE_ATTN_BACKEND", "torch")
    free = [1 << 40]
    _simulated_card(monkeypatch, lambda: free[0])
    module, hidden, _, _, mask = _attention_case()
    rotary = modeling.Qwen4ExpTextRotaryEmbedding(module.config)
    positions = torch.arange(hidden.shape[1]).view(1, 1, -1).expand(3, 1, -1)

    def block(hidden, cos, sin):
        return module(hidden, (cos, sin), mask)[0]

    torch._dynamo.reset()
    run = torch.compile(block, backend = "eager") if compiled else block

    # Each chunk's rotary tables come from the model forward, outside the layer checkpoint.
    chunks = [rotary(hidden, positions) for _ in range(2)]
    want, = torch.autograd.grad(sum(block(hidden, *c).square().mean() for c in chunks), hidden)
    before = zoo.QWEN4_QSA_TOPK_STATS.get("sparse_calls", 0)
    first = checkpoint(run, hidden, *chunks[0], use_reentrant = False)
    free[0] = 1
    second = checkpoint(run, hidden, *chunks[1], use_reentrant = False)
    free[0] = 1 << 40
    got, = torch.autograd.grad(first.square().mean() + second.square().mean(), hidden)
    # Dense first chunk, sparse second chunk: its forward plus its recompute.
    assert zoo.QWEN4_QSA_TOPK_STATS.get("sparse_calls", 0) - before == 2
    torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-6)


def test_small_working_sets_are_probed(patched, monkeypatch):
    _simulated_card(monkeypatch, lambda: 1)
    module, hidden, _, _, _ = _attention_case()
    assert zoo._qsa_topk_sparse_ok(module, hidden, (1, 41), {}) == "torch"


def test_strict_recompute_detected_on_this_torch(patched):
    # Drift guard: if torch renames its non-reentrant recompute hook, every recompute replays (safe, no fallback).
    assert zoo._STRICT_RECOMPUTE_DETECTED and zoo._detect_strict_recompute()


@pytest.mark.parametrize("detected", [None, False, True])
def test_first_call_inside_a_checkpoint_saves_what_recompute_saves(patched, monkeypatch, detected):
    # The decision must not run a checkpoint of its own under the enclosing checkpoint's hooks.
    from torch.utils.checkpoint import checkpoint

    monkeypatch.setattr(zoo, "_STRICT_RECOMPUTE_DETECTED", detected)
    _simulated_card(monkeypatch, lambda: 1 << 40)
    module, hidden, cos, sin, mask = _attention_case()
    out = checkpoint(lambda h: module(h, (cos, sin), mask)[0], hidden, use_reentrant = False)
    out.square().mean().backward()
    assert zoo._STRICT_RECOMPUTE_DETECTED is detected
    assert torch.isfinite(hidden.grad).all()


@pytest.mark.parametrize("reentrant", [False, True])
def test_reentrant_recompute_may_fall_back_to_sparse(patched, monkeypatch, reentrant):
    from torch.utils.checkpoint import checkpoint

    monkeypatch.setenv("UNSLOTH_SPARSE_ATTN_BACKEND", "torch")
    free = [1 << 40]
    _simulated_card(monkeypatch, lambda: free[0])
    module, hidden, cos, sin, mask = _attention_case()

    def block(hidden):
        return module(hidden, (cos, sin), mask)[0]

    want, = torch.autograd.grad(block(hidden).square().mean(), hidden)
    before = zoo.QWEN4_QSA_TOPK_STATS.get("sparse_calls", 0)
    out = checkpoint(block, hidden, use_reentrant = reentrant)
    free[0] = 1  # dense no longer fits by backward
    hidden.grad = None
    out.square().mean().backward()  # use_reentrant=True rejects autograd.grad
    got = hidden.grad
    # Non-reentrant must replay dense; reentrant rebuilds the graph and takes the sparse path.
    assert zoo.QWEN4_QSA_TOPK_STATS.get("sparse_calls", 0) - before == (1 if reentrant else 0)
    torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-6)


class _LargestOutput(torch.utils._python_dispatch.TorchDispatchMode):
    """Records the largest float tensor any aten op allocates (a device-free peak proxy)."""

    def __init__(self):
        super().__init__()
        self.numel = 0

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        out = func(*args, **(kwargs or {}))
        for t in torch.utils._pytree.tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                self.numel = max(self.numel, t.numel())
        return out


@pytest.mark.parametrize("batch", [1, 2, 3])
def test_chunked_indexer_batches_select_like_stock(patched, monkeypatch, batch):
    config = _config()
    indexer, hidden, pe, mask = _indexer_inputs(config, seq = 203, batch = batch)
    stock = zoo._topk_reference(indexer, "indexer")
    with torch.no_grad():
        want = stock(indexer, hidden, pe, mask)
        monkeypatch.setattr(zoo, "_TOPK_SCORE_BYTES", 1)
        got = indexer(hidden, pe, mask)
    torch.testing.assert_close(got.sort(-1).values, want.sort(-1).values, rtol = 0, atol = 0)


@pytest.mark.parametrize("batch", [1, 2, 3])
def test_row_block_scores_do_not_copy_keys_per_row(batch):
    # matmul(q [B, r, H, D], k [B, 1, D, G]) copies the keys per query row (on CPU even for B = 1): B*r*D*G, D/H times the scores.
    seq, heads, head_dim, group_size, rows = 512, 2, 64, 4, 64
    groups = seq // group_size
    torch.manual_seed(0)
    q = torch.randn(batch, seq, heads, head_dim, dtype = torch.bfloat16)
    k = torch.randn(batch, groups, head_dim, dtype = torch.bfloat16)
    counts = torch.arange(1, seq + 2).expand(batch, -1).contiguous()
    with _LargestOutput() as mode:
        zoo._qsa_topk_select_rows(q, k, counts, 64, group_size, head_dim, rows, modeling.select_topk_indices)
    assert mode.numel <= batch * rows * heads * groups, (mode.numel, batch * rows * heads * groups)


def test_einsum_indexer_source_still_installs(patched, monkeypatch, tmp_path):
    # Later transformers write the indexer product as an einsum; the chunked indexer must still install there.
    import importlib.util
    import inspect
    import sys

    matmul = "scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))"
    einsum = 'scores = torch.einsum("bqhd,bkd->bqhk", q.float(), k.float())'
    source = inspect.getsource(modeling)
    if matmul not in source:
        assert einsum in source
        return
    # Same family directory: the install accepts only forwards defined under transformers/models/qwen4*/.
    folder = tmp_path / "transformers" / "models" / "qwen4_exp"
    folder.mkdir(parents = True)
    path = folder / "modeling_qwen4_exp_einsum.py"
    path.write_text(source.replace(matmul, einsum))
    spec = importlib.util.spec_from_file_location("transformers.models.qwen4_exp._unsloth_einsum_copy", path)
    copy = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, copy)
    spec.loader.exec_module(copy)
    monkeypatch.setattr(zoo, "_TOPK_REFERENCE", dict(zoo._TOPK_REFERENCE))
    zoo._patch_qwen4_topk_qsa(copy, "Qwen4Exp")
    assert copy.Qwen4ExpTextQSAIndexer.forward is zoo.qwen4_topk_indexer_forward
    assert copy.Qwen4ExpTextAttention.forward is zoo.qwen4_topk_attention_forward
