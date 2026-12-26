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

"""In-budget Qwen4 QSA runs SDPA is_causal and matches the stock masked path; ineligible calls keep it bit for bit."""

import importlib
from types import SimpleNamespace

import pytest
import torch

import unsloth_zoo.temporary_patches.qwen4_exp as q4

FAMILIES = (("qwen4_moe", "Qwen4Moe"), ("qwen4_exp", "Qwen4Exp"))


def _modeling(family):
    try:
        modeling = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
    except ModuleNotFoundError:
        return None
    return modeling if hasattr(modeling, "select_compression_indices") else None


def _config(family, budget):
    cfg_mod = importlib.import_module(f"transformers.models.{family}.configuration_{family}")
    text_cls = getattr(cfg_mod, "Qwen4MoeTextConfig" if family == "qwen4_moe" else "Qwen4ExpTextConfig")
    return text_cls(
        num_hidden_layers = 4, hidden_size = 64, head_dim = 16, num_attention_heads = 4, num_key_value_heads = 2,
        hc_count = 2, hc_lowrank = 16, full_attention_interval = 4, linear_conv_kernel_dim = 4,
        linear_key_head_dim = 16, linear_value_head_dim = 16, linear_num_key_heads = 2, linear_num_value_heads = 4,
        moe_intermediate_size = 32, shared_expert_intermediate_size = 32, num_experts = 4, num_experts_per_tok = 2,
        ple_embed_dim = 128, ple_layer_ids = [2], ple_conv_kernel_size = 4, ngram_size = 3, heads_per_ngram = 8,
        ngram_vocab_size_base = 1009, split_ngram_parts = 4, make_ngram_vocab_size_divisible_by = 4,
        indexer_head_dim = 16, indexer_n_heads = 2, indexer_kv_heads = 1, indexer_budget = budget,
        indexer_compress_ratio = 4, mtp_num_hidden_layers = 0, vocab_size = 1000, bos_token_id = 1,
        eos_token_id = 2, pad_token_id = None, max_position_embeddings = 512, tie_word_embeddings = False,
        use_cache = False,
        rope_parameters = {"mrope_interleaved": True, "mrope_section": [1, 1, 0], "partial_rotary_factor": 0.25,
                           "rope_theta": 10000000, "rope_type": "default"},
    )


def _model(family, prefix, budget, attn = "sdpa"):
    modeling = _modeling(family)
    if modeling is None:
        pytest.skip(f"transformers without the top-k {family} indexer")
    assert q4.patch_qwen4_qsa_dense_causal(modeling, prefix)
    config = _config(family, budget)
    config._attn_implementation = attn
    torch.manual_seed(0)
    model = getattr(modeling, f"{prefix}ForCausalLM")(config).float().train()
    calls = {"masked_sdpa": 0}
    real = torch.nn.functional.scaled_dot_product_attention

    def counting(*args, **kwargs):
        if kwargs.get("attn_mask") is not None or (len(args) > 3 and args[3] is not None):
            calls["masked_sdpa"] += 1
        return real(*args, **kwargs)

    model._counting_sdpa = counting
    return model, calls


def _run(monkeypatch, model, calls, dense_on, ids, **kwargs):
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_DENSE_CAUSAL", "force" if dense_on else "0")
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", model._counting_sdpa)
    model.zero_grad(set_to_none = True)
    before = dict(q4.QWEN4_QSA_DENSE_STATS)
    calls["masked_sdpa"] = 0
    out = model(input_ids = ids, **kwargs)
    out.logits.float().square().mean().backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    dense = q4.QWEN4_QSA_DENSE_STATS["dense"] - before["dense"]
    unmasked = q4.QWEN4_QSA_DENSE_STATS["sdpa_unmasked"] - before["sdpa_unmasked"]
    return out.logits.detach(), grads, dense, calls["masked_sdpa"], unmasked


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize("family,prefix", FAMILIES)
@pytest.mark.parametrize("seq", [9, 32])
@pytest.mark.parametrize("ones_mask", [False, True])
def test_within_budget_matches_stock(monkeypatch, family, prefix, seq, ones_mask):
    model, calls = _model(family, prefix, budget = 32)
    ids = torch.randint(3, 1000, (2, seq), generator = torch.Generator().manual_seed(seq))
    kwargs = {"attention_mask": torch.ones_like(ids)} if ones_mask else {}
    stock = _run(monkeypatch, model, calls, False, ids, **kwargs)
    fast = _run(monkeypatch, model, calls, True, ids, **kwargs)
    assert stock[2] == 0 and stock[3] == 1 and stock[4] == 0
    assert fast[2] == 1 and fast[3] == 0 and fast[4] == 1
    assert _rel(fast[0], stock[0]) < 1e-5
    assert stock[1].keys() == fast[1].keys()
    for name in stock[1]:
        assert _rel(fast[1][name], stock[1][name]) < 1e-4, name


@pytest.mark.parametrize("family,prefix", FAMILIES)
@pytest.mark.parametrize("case", ["padded", "over_budget", "use_cache", "eager", "not_causal"])
def test_ineligible_keeps_stock_path(monkeypatch, family, prefix, case):
    model, calls = _model(family, prefix, budget = 16, attn = "eager" if case == "eager" else "sdpa")
    seq = 24 if case == "over_budget" else 12
    ids = torch.randint(3, 1000, (2, seq), generator = torch.Generator().manual_seed(1))
    kwargs = {}
    if case == "padded":
        mask = torch.ones_like(ids)
        mask[0, -3:] = 0
        kwargs["attention_mask"] = mask
    elif case == "use_cache":
        kwargs["use_cache"] = True
    elif case == "not_causal":
        kwargs["is_causal"] = False   # forwarded to SDPA: only the selection mask keeps the prefix causal
    stock = _run(monkeypatch, model, calls, False, ids, **kwargs)
    fast = _run(monkeypatch, model, calls, True, ids, **kwargs)
    assert fast[2] == 0 and fast[4] == 0
    assert fast[3] == stock[3]
    assert torch.equal(fast[0], stock[0])
    for name in stock[1]:
        assert torch.equal(fast[1][name], stock[1][name]), name


@pytest.mark.parametrize("family,prefix", FAMILIES)
@pytest.mark.parametrize("local", [False, True])
def test_patch_is_idempotent(monkeypatch, family, prefix, local):
    modeling = _modeling(family)
    if modeling is None:
        pytest.skip(f"transformers without the top-k {family} indexer")
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    stock = lambda *args, **kwargs: None
    # Earlier test files may leave patched functions; setitem on the registry itself would leave a local override behind.
    monkeypatch.setattr(ALL_ATTENTION_FUNCTIONS, "_local_mapping", {"sdpa": stock} if local else {})
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS._global_mapping, "sdpa", stock)
    assert q4.patch_qwen4_qsa_dense_causal(modeling, prefix)
    text_forward = getattr(modeling, f"{prefix}TextModel").forward
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    assert q4.patch_qwen4_qsa_dense_causal(modeling, prefix)
    assert getattr(modeling, f"{prefix}TextModel").forward is text_forward
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is sdpa
    assert q4._sdpa_unwraps_to_dense(sdpa)
    assert not getattr(text_forward.__wrapped__, "_unsloth_qsa_dense", False)
    assert sdpa.__wrapped__ is stock
    # indexer and mask builder stay stock: Unsloth's compiled copies use them unchanged
    assert not getattr(getattr(modeling, f"{prefix}TextQSAIndexer").forward, "_unsloth_qsa_dense", False)


def test_sdpa_hook_only_acts_on_flagged_calls():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    assert q4.patch_qwen4_qsa_dense_sdpa()
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    module = torch.nn.Module()
    module.is_causal, module.num_key_value_groups, module.training = True, 2, False
    torch.manual_seed(0)
    q, k, v = torch.randn(1, 4, 6, 8), torch.randn(1, 2, 6, 8), torch.randn(1, 2, 6, 8)
    window = torch.ones(6, 6, dtype = torch.bool).tril().triu(-1)[None, None]
    plain = sdpa(module, q, k, v, window, scaling = 0.5)[0]
    flagged = sdpa(module, q, k, v, None, scaling = 0.5, **{q4._QSA_DENSE_KWARG: True})[0]
    causal = sdpa(module, q, k, v, torch.ones(6, 6, dtype = torch.bool).tril()[None, None], scaling = 0.5,
                  **{q4._QSA_DENSE_KWARG: True})[0]
    assert not torch.allclose(plain, causal)
    assert torch.allclose(flagged, causal, atol = 1e-6)


def test_decision_checks_backend_and_tracing(monkeypatch):
    modeling = _modeling("qwen4_moe")
    if modeling is None:
        pytest.skip("transformers without the top-k qwen4_moe indexer")
    config = _config("qwen4_moe", 32)
    config._attn_implementation = "sdpa"
    ids = torch.zeros(1, 16, dtype = torch.long)
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_DENSE_CAUSAL", "1")
    assert not q4._qsa_dense_causal(config, ids, None, None, False, {})
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_DENSE_CAUSAL", "force")
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode() as mode:
        fake = mode.from_tensor(torch.ones(1, 16, dtype = torch.long))
    assert not q4._qsa_dense_causal(config, ids, fake, None, False, {})


def test_selection_is_the_causal_prefix_within_budget():
    modeling = _modeling("qwen4_moe")
    if modeling is None:
        pytest.skip("transformers without the top-k qwen4_moe indexer")
    from transformers.masking_utils import build_selection_mask
    for seq, budget in ((32, 32), (31, 32), (5, 32), (64, 2048)):
        counts = torch.arange(seq + 1).expand(2, -1)
        scores = torch.randn(2, seq, (seq + 3) // 4)
        idx = modeling.select_compression_indices(scores, counts, budget, group_size = 4)
        mask = build_selection_mask(idx, seq)
        assert torch.equal(mask, torch.ones(seq, seq, dtype = torch.bool).tril().expand(2, -1, -1)), (seq, budget)
    seq = 40
    counts = torch.arange(seq + 1).expand(1, -1)
    idx = modeling.select_compression_indices(torch.randn(1, seq, 10), counts, 16, group_size = 4)
    assert not torch.equal(build_selection_mask(idx, seq), torch.ones(seq, seq, dtype = torch.bool).tril()[None])


def test_decision_declines_packed_cached_and_non_sdpa(monkeypatch):
    """Tested on the decision: a full forward with cu_seq_lens needs flash-linear-attention for the GDN layers."""
    modeling = _modeling("qwen4_moe")
    if modeling is None:
        pytest.skip("transformers without the top-k qwen4_moe indexer")
    config = _config("qwen4_moe", 32)
    config._attn_implementation = "sdpa"
    ids = torch.zeros(1, 16, dtype = torch.long)
    monkeypatch.setenv("UNSLOTH_QWEN4_QSA_DENSE_CAUSAL", "force")
    assert q4._qsa_dense_causal(config, ids, None, None, False, {})
    assert not q4._qsa_dense_causal(config, ids, None, None, False, {"is_causal": False})
    cu = torch.tensor([0, 5, 16], dtype = torch.int32)
    assert not q4._qsa_dense_causal(config, ids, None, None, False, {"cu_seq_lens_q": cu})
    assert not q4._qsa_dense_causal(config, ids, None, None, False, {"packed_seq_lengths": cu})
    assert not q4._qsa_dense_causal(config, ids, None, None, False, {"output_attentions": True})
    assert not q4._qsa_dense_causal(config, ids, None, object(), False, {})
    assert q4._qsa_dense_causal(config, ids, None, None, None, {})
    assert not q4._qsa_dense_causal(config, ids, None, None, True, {})
    assert not q4._qsa_dense_causal(config, ids, torch.ones(1, 16)[None], None, False, {})
    assert not q4._qsa_dense_causal(config, ids[:, :1], None, None, False, {})
    config._attn_implementation = "flex_attention"
    assert not q4._qsa_dense_causal(config, ids, None, None, False, {})


def test_live_indexer_budget_wins_over_the_config(monkeypatch):
    """transformers copies indexer_budget at construction; a later config edit must not make sparse selection look causal."""
    model, calls = _model("qwen4_moe", "Qwen4Moe", budget = 8)
    model.config.indexer_budget = 32
    ids = torch.randint(3, 1000, (1, 32), generator = torch.Generator().manual_seed(2))
    stock = _run(monkeypatch, model, calls, False, ids)
    fast = _run(monkeypatch, model, calls, True, ids)
    assert fast[2] == 0 and fast[4] == 0 and fast[3] == stock[3] == 1
    assert torch.equal(fast[0], stock[0])


def test_backend_probe_failure_is_not_cached(monkeypatch):
    if _modeling("qwen4_moe") is None:
        pytest.skip("transformers without the top-k qwen4_moe indexer")
    config = _config("qwen4_moe", 32)
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise RuntimeError("out of memory")

    monkeypatch.setattr(torch, "empty", boom)
    monkeypatch.setattr(torch.cuda, "device", lambda d: __import__("contextlib").nullcontext())
    q4._QSA_DENSE_BACKENDS.clear()
    dev = torch.device("cuda", 0)
    assert not q4._qsa_dense_backend_ok(config, dev, torch.bfloat16)
    assert not q4._qsa_dense_backend_ok(config, dev, torch.bfloat16)
    assert len(calls) == 2 and not q4._QSA_DENSE_BACKENDS


def test_non_causal_layer_keeps_the_mask(monkeypatch):
    model, calls = _model("qwen4_moe", "Qwen4Moe", budget = 32)
    for module in model.modules():
        if type(module).__name__.endswith("TextAttention"):
            module.is_causal = False
    ids = torch.randint(3, 1000, (1, 24), generator = torch.Generator().manual_seed(3))
    stock = _run(monkeypatch, model, calls, False, ids)
    fast = _run(monkeypatch, model, calls, True, ids)
    assert fast[2] == 0 and fast[4] == 0 and fast[3] == stock[3] == 1
    assert torch.equal(fast[0], stock[0])
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    module = torch.nn.Module()
    module.is_causal, module.num_key_value_groups, module.training = False, 1, False
    q = torch.randn(1, 2, 5, 8)
    band = torch.ones(5, 5, dtype = torch.bool).tril()[None, None]
    out = ALL_ATTENTION_FUNCTIONS["sdpa"](module, q, q, q, band, scaling = 0.5, **{q4._QSA_DENSE_KWARG: True})[0]
    ref = ALL_ATTENTION_FUNCTIONS["sdpa"](module, q, q, q, band, scaling = 0.5)[0]
    assert torch.equal(out, ref)


def test_probe_cache_keys_on_grad_mode(monkeypatch):
    if _modeling("qwen4_moe") is None:
        pytest.skip("transformers without the top-k qwen4_moe indexer")
    config = _config("qwen4_moe", 32)
    seen = []
    monkeypatch.setattr(torch, "empty", lambda *a, **k: seen.append(k.get("requires_grad")) or torch.zeros(1))
    monkeypatch.setattr(torch.cuda, "device", lambda d: __import__("contextlib").nullcontext())
    monkeypatch.setattr(torch.backends.cuda, "SDPAParams", lambda *a: a)
    for name in ("can_use_flash_attention", "can_use_cudnn_attention", "can_use_efficient_attention"):
        monkeypatch.setattr(torch.backends.cuda, name, lambda params, debug: params[0].requires_grad if hasattr(params[0], "requires_grad") else False, raising = False)
    q4._QSA_DENSE_BACKENDS.clear()
    dev = torch.device("cuda", 0)
    with torch.no_grad():
        q4._qsa_dense_backend_ok(config, dev, torch.bfloat16)
    q4._qsa_dense_backend_ok(config, dev, torch.bfloat16)
    assert len(q4._QSA_DENSE_BACKENDS) == 2 and False in seen and True in seen
    q4._QSA_DENSE_BACKENDS.clear()


@pytest.mark.parametrize("family,prefix", FAMILIES)
def test_reset_position_ids_match_stock(monkeypatch, family, prefix):
    # Stock mask ignores position_ids (only cu_seq_lens_q splits documents), so position-id packing is one causal row there too.
    model, calls = _model(family, prefix, budget = 32)
    ids = torch.randint(3, 1000, (1, 20), generator = torch.Generator().manual_seed(7))
    position_ids = torch.cat([torch.arange(12), torch.arange(8)])[None]
    stock = _run(monkeypatch, model, calls, False, ids, position_ids = position_ids)
    fast = _run(monkeypatch, model, calls, True, ids, position_ids = position_ids)
    assert stock[3] == 1 and fast[2] == 1 and fast[3] == 0
    assert _rel(fast[0], stock[0]) < 1e-5
    for name in stock[1]:
        assert _rel(fast[1][name], stock[1][name]) < 1e-4, name


def test_quantized_q_proj_probes_hidden_dtype(monkeypatch):
    # bnb 4-bit q_proj stores uint8: the probe must see the hidden-state dtype, not decline on the storage dtype.
    model, _ = _model("qwen4_moe", "Qwen4Moe", budget = 32)
    text = model.model.language_model if hasattr(model.model, "language_model") else model.model
    text.embed_tokens.to(torch.bfloat16)
    for attn in q4._attention_layers(text):
        attn.q_proj.weight = torch.nn.Parameter(torch.zeros(attn.q_proj.weight.shape, dtype = torch.uint8), requires_grad = False)
    seen = []
    monkeypatch.setattr(q4, "_qsa_dense_backend_ok", lambda config, device, dtype, dropout = 0.0: seen.append(dtype) or True)
    assert q4._layers_dense_ok(text, "1", None) == 32
    assert seen and all(d == torch.bfloat16 for d in seen)


@pytest.mark.parametrize("base, lora, runs_on", [
    ("cuda:1", "cuda:1", "cuda:1"),   # 16-bit
    ("cpu", "cuda:1", "cuda:1"),   # int8 / FP8 LoRA base: the 16-bit weight waits in host RAM
    ("cpu", "cpu", "cpu"),   # a layer that really is on the CPU
])
def test_offloaded_base_weight_does_not_turn_the_dense_path_off(monkeypatch, base, lora, runs_on):
    class Weight:
        def __init__(self, device):
            self.device, self.dtype = torch.device(device), torch.bfloat16

    weight, adapter = Weight(base), Weight(lora)
    attn = SimpleNamespace(
        indexer = SimpleNamespace(token_budget = 32), is_causal = True, attention_dropout = 0.0, training = True,
        config = None, q_proj = SimpleNamespace(weight = weight), parameters = lambda: iter((weight, adapter)))
    model = SimpleNamespace(layers = [SimpleNamespace(self_attn = attn)])
    asked = []
    monkeypatch.setattr(q4, "_qsa_dense_backend_ok",
                        lambda config, device, *rest: asked.append(device) or device.type == "cuda")
    assert q4._layers_dense_ok(model, "1", torch.bfloat16) == (32 if runs_on != "cpu" else 0)
    assert asked == [torch.device(runs_on)]
