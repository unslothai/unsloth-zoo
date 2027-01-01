# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import sys, os, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch


def _linear(weight, output_sizes = None):
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(weight.clone(), requires_grad = False)
    module.bias = None
    if output_sizes is not None:
        module.output_sizes = list(output_sizes)
    return module


def _hf_experts(sd, m, n_experts):
    if f"{m}.experts.gate_up_proj" in sd:
        return sd[f"{m}.experts.gate_up_proj"], sd[f"{m}.experts.down_proj"]
    w1, w2, w3 = ("w1", "w2", "w3") if f"{m}.experts.0.w1.weight" in sd else ("gate_proj", "down_proj", "up_proj")
    w13 = torch.stack([torch.cat([sd[f"{m}.experts.{e}.{w1}.weight"], sd[f"{m}.experts.{e}.{w3}.weight"]]) for e in range(n_experts)])
    w2 = torch.stack([sd[f"{m}.experts.{e}.{w2}.weight"] for e in range(n_experts)])
    return w13, w2


def _vllm_mixtral_from_hf(hf):
    """Mirrors vLLM's mixtral.py at TP=1: block_sparse_moe holds gate + experts (MoERunner on vLLM >= 0.24), no layer.mlp."""
    sd = hf.state_dict()
    config = hf.config
    hf_moe = "mlp" if any(".mlp." in k for k in sd) else "block_sparse_moe"
    root = torch.nn.Module()
    model = torch.nn.Module()
    model.embed_tokens = _linear(sd["model.embed_tokens.weight"])
    layers = torch.nn.ModuleList()
    for kk in range(config.num_hidden_layers):
        p = f"model.layers.{kk}"
        layer = torch.nn.Module()
        attn = torch.nn.Module()
        q, k, v = (sd[f"{p}.self_attn.{x}_proj.weight"] for x in "qkv")
        attn.qkv_proj = _linear(torch.cat([q, k, v]), [q.shape[0], k.shape[0], v.shape[0]])
        attn.o_proj = _linear(sd[f"{p}.self_attn.o_proj.weight"])
        layer.self_attn = attn
        if f"{p}.shared_mlp.input_linear.weight" in sd:
            layer.shared_mlp = torch.nn.Module()
            for name in ("input_linear", "output_linear"):
                setattr(layer.shared_mlp, name, _linear(sd[f"{p}.shared_mlp.{name}.weight"]))
        layer.input_layernorm = _linear(sd[f"{p}.input_layernorm.weight"])
        layer.post_attention_layernorm = _linear(sd[f"{p}.post_attention_layernorm.weight"])
        layers.append(layer)
        layer.block_sparse_moe = None
        if not any(".experts." in k and k.startswith(p + ".") for k in sd):
            continue
        moe = torch.nn.Module()
        router = f"{p}.{hf_moe}.gate.weight"
        moe.gate = _linear(sd[router if router in sd else f"{p}.{hf_moe}.router.weight"])
        w13, w2 = _hf_experts(sd, f"{p}.{hf_moe}", getattr(config, "num_local_experts", None) or config.moe_num_experts)
        routed = torch.nn.Module()
        routed.w13_weight = torch.nn.Parameter(w13.clone(), requires_grad = False)
        routed.w2_weight = torch.nn.Parameter(w2.clone(), requires_grad = False)
        routed.quant_method = types.SimpleNamespace(unquantized_backend = types.SimpleNamespace(name = "TRITON"))
        moe.experts = torch.nn.Module()
        moe.experts.routed_experts = routed
        layer.block_sparse_moe = moe
    model.layers = layers
    model.norm = _linear(sd["model.norm.weight"])
    root.model = model
    root.lm_head = model.embed_tokens if config.tie_word_embeddings else _linear(sd["lm_head.weight"])
    root.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    engine = types.SimpleNamespace(model_executor = types.SimpleNamespace(
        driver_worker = types.SimpleNamespace(model_runner = types.SimpleNamespace(model = root))))
    return types.SimpleNamespace(llm_engine = engine), root


def _tiny(monkeypatch):
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 0))
    config = transformers.MixtralConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 8, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 4, num_local_experts = 4,
        num_experts_per_tok = 2, max_position_embeddings = 64, tie_word_embeddings = False,
    )
    config.architectures = ["MixtralForCausalLM"]
    torch.manual_seed(0)
    hf = transformers.MixtralForCausalLM(config).float().eval()
    with torch.no_grad():
        for param in hf.parameters():
            param.normal_(0, 0.3)
    return hf, config


def test_mixtral_block_sparse_moe_is_extracted(monkeypatch):
    from unsloth_zoo import vllm_utils
    assert vllm_utils.__file__.startswith(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    hf, config = _tiny(monkeypatch)
    llm, root = _vllm_mixtral_from_hf(hf)
    state_dict, _ = vllm_utils._get_vllm_state_dict(llm, return_state_dict = True, config = config)
    moe = root.model.layers[1].block_sparse_moe
    hf_moe = "mlp" if any(".mlp." in k for k in hf.state_dict()) else "block_sparse_moe"
    p = f"model.layers.1.{hf_moe}"
    assert state_dict[f"{p}.gate.weight"].data_ptr() == moe.gate.weight.data_ptr()
    assert state_dict[f"{p}.experts.gate_up_proj"].data_ptr() == moe.experts.routed_experts.w13_weight.data_ptr()
    assert state_dict[f"{p}.experts.down_proj"].data_ptr() == moe.experts.routed_experts.w2_weight.data_ptr()


def test_mixtral_rebuilt_model_shares_experts_and_matches_reference(monkeypatch):
    from unsloth_zoo import vllm_utils
    hf, config = _tiny(monkeypatch)
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu", raising = False)
    llm, root = _vllm_mixtral_from_hf(hf)
    _, quant_state_dict = vllm_utils._get_vllm_state_dict(llm, config = config)
    rebuilt = vllm_utils.convert_vllm_to_huggingface(quant_state_dict, config, dtype = torch.float32)
    storages = {t.untyped_storage().data_ptr() for t in root.parameters()}
    names = [n for n, _ in rebuilt.named_parameters() if ".experts." in n or ".gate." in n]
    assert names
    for name, param in rebuilt.named_parameters():
        assert param.untyped_storage().data_ptr() in storages, name
    ids = torch.randint(1, config.vocab_size, (1, 12), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        ref = hf(input_ids = ids).logits
        got = rebuilt(input_ids = ids).logits
    torch.testing.assert_close(got, ref, rtol = 1e-5, atol = 1e-5)


def test_per_expert_w1_w2_w3_modules_alias_stacked_rows():
    from unsloth_zoo import vllm_utils
    E, I, H = 3, 4, 5
    experts = torch.nn.ModuleList()
    for _ in range(E):
        expert = torch.nn.Module()
        expert.w1, expert.w2, expert.w3 = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
        experts.append(expert)
    w13, w2 = torch.randn(E, 2 * I, H), torch.randn(E, H, I)
    vllm_utils._set_per_expert_linears(experts, "gate_up_proj", w13, "layer 0")
    vllm_utils._set_per_expert_linears(experts, "down_proj", w2, "layer 0")
    for e, expert in enumerate(experts):
        assert expert.w1.weight.data_ptr() == w13[e, :I].data_ptr()
        assert expert.w3.weight.data_ptr() == w13[e, I:].data_ptr()
        assert expert.w2.weight.data_ptr() == w2[e].data_ptr()


def _tiny_granite(monkeypatch, kind = "GraniteMoe", **overrides):
    transformers = pytest.importorskip("transformers")
    from unsloth_zoo.vllm_utils import granite_moe_has_fused_experts
    if not granite_moe_has_fused_experts(kind.lower()) and overrides.get("num_local_experts") != 0:
        pytest.skip("transformers < 5.13 names Granite's experts input_linear / output_linear")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 0))
    kwargs = dict(
        vocab_size = 64, hidden_size = 16, intermediate_size = 8, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, num_local_experts = 4, num_experts_per_tok = 2, max_position_embeddings = 64,
        tie_word_embeddings = False,
    )
    config = getattr(transformers, kind + "Config")(**{**kwargs, **overrides})
    config.architectures = [kind + "ForCausalLM"]
    torch.manual_seed(0)
    hf = getattr(transformers, kind + "ForCausalLM")(config).float().eval()
    with torch.no_grad():
        for param in hf.parameters():
            param.normal_(0, 0.3)
    return hf, config


def _assert_rebuilds(monkeypatch, hf, config):
    from unsloth_zoo import vllm_utils
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu", raising = False)
    llm, root = _vllm_mixtral_from_hf(hf)
    _, quant_state_dict = vllm_utils._get_vllm_state_dict(llm, config = config)
    rebuilt = vllm_utils.convert_vllm_to_huggingface(quant_state_dict, config, dtype = torch.float32)
    storages = {t.untyped_storage().data_ptr() for t in root.parameters()}
    shapes = {n: p.shape for n, p in hf.named_parameters()}
    for name, param in rebuilt.named_parameters():
        assert param.shape == shapes[name], name
        assert param.untyped_storage().data_ptr() in storages, name
    ids = torch.randint(1, config.vocab_size, (1, 12), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(input_ids = ids).logits, hf(input_ids = ids).logits, rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize("kind,overrides", [
    ("GraniteMoe", {}),
    ("GraniteMoe", dict(tie_word_embeddings = True)),
    ("GraniteMoeShared", dict(shared_intermediate_size = 12)),
    ("GraniteMoeHybrid", dict(shared_intermediate_size = 12, layer_types = ["attention"] * 2, position_embedding_type = "rope", mamba_n_heads = 4)),
    # Granite 4.0 Micro: no experts, only shared_mlp
    ("GraniteMoeHybrid", dict(shared_intermediate_size = 12, layer_types = ["attention"] * 2, num_local_experts = 0, position_embedding_type = "rope", mamba_n_heads = 4)),
])
def test_granite_moe_shares_all_weights_with_vllm(monkeypatch, kind, overrides):
    hf, config = _tiny_granite(monkeypatch, kind, **overrides)
    try:
        hf(input_ids = torch.ones(1, 4, dtype = torch.long))
    except ValueError as error:
        if "has_previous_state" not in str(error): raise
        pytest.skip(f"transformers cannot run a hybrid without Mamba layers: {error}")
    _assert_rebuilds(monkeypatch, hf, config)


@pytest.mark.parametrize("kind", ["GraniteMoe", "GraniteMoeShared", "GraniteMoeHybrid"])
def test_granite_experts_of_an_older_transformers_are_refused(monkeypatch, kind):
    pytest.importorskip("transformers")
    from unsloth_zoo import vllm_utils
    name = f"transformers.models.{kind.lower()}.modeling_{kind.lower()}"
    older = types.ModuleType(name)
    setattr(older, f"{kind}ParallelExperts", torch.nn.Module)  # transformers 5.2 to 5.12
    hf, config = _tiny(monkeypatch)
    llm, _ = _vllm_mixtral_from_hf(hf)
    monkeypatch.setitem(sys.modules, name, older)
    config.model_type = kind.lower()
    with pytest.raises(NotImplementedError, match = "upgrade transformers to 5.13 or newer"):
        vllm_utils._get_vllm_state_dict(llm, config = config)


def test_granite_fp8_experts_share_weights_and_scales(monkeypatch):
    fp8 = pytest.importorskip("transformers.integrations.finegrained_fp8")
    if not hasattr(fp8, "FP8Experts"):
        pytest.skip("transformers without FP8Experts")
    from test_vllm_fp8_moe_sharing import E, H, I, _fp8_routed
    from unsloth_zoo import vllm_utils
    hf, config = _tiny_granite(monkeypatch, hidden_size = H, intermediate_size = I, num_local_experts = E)
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu", raising = False)
    llm, root = _vllm_mixtral_from_hf(hf)
    for layer in root.model.layers:
        layer.block_sparse_moe.experts.routed_experts = _fp8_routed()
    _, quant_state_dict = vllm_utils._get_vllm_state_dict(llm, config = config)
    rebuilt = vllm_utils.convert_vllm_to_huggingface(quant_state_dict, config, dtype = torch.bfloat16)
    for layer, source in zip(rebuilt.model.layers, root.model.layers):
        experts, routed = layer.block_sparse_moe.experts, source.block_sparse_moe.experts.routed_experts
        for name, key in (("gate_up_proj", "w13_weight"), ("down_proj", "w2_weight")):
            assert getattr(experts, name).data_ptr() == getattr(routed, key).data_ptr()
            assert getattr(experts, f"{name}_scale_inv").data_ptr() == getattr(routed, f"{key}_scale_inv").data_ptr()


def test_weights_that_vllm_never_handed_over_are_refused(monkeypatch):
    from unsloth_zoo import vllm_utils
    hf, config = _tiny_granite(monkeypatch)
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu", raising = False)
    llm, _ = _vllm_mixtral_from_hf(hf)
    _, quant_state_dict = vllm_utils._get_vllm_state_dict(llm, config = config)
    del quant_state_dict["model.layers.1.block_sparse_moe.router.weight"]
    with pytest.raises(NotImplementedError, match = r"layers\.1\.block_sparse_moe\.router\.weight got no weights"):
        vllm_utils.convert_vllm_to_huggingface(quant_state_dict, config, dtype = torch.float32)


def test_only_a_shrunk_weight_counts_as_unfilled():
    from unsloth_zoo.empty_model import unfilled_layer_weights

    def model(**weights):
        root = torch.nn.Module()
        root.layers = torch.nn.ModuleList([torch.nn.Module()])
        for name, value in weights.items():
            setattr(root.layers[0], name, value)
        return root

    def weight(*shape, **attributes):
        param = torch.nn.Parameter(torch.zeros(*shape), requires_grad = False)
        for name, value in attributes.items():
            setattr(param, name, value)
        return param

    full = dict(score = weight(16, 1), proj = weight(8, 16), norm = weight(16))
    assert unfilled_layer_weights(model(**full), model(**full)) == []
    assert unfilled_layer_weights(model(**{**full, "proj": weight(8, 1)}), model(**full)) == ["layers.0.proj"]
    for fine in (
        weight(64, 1, quant_state = types.SimpleNamespace(shape = torch.Size([8, 16]))),  # packed by bitsandbytes
        weight(1, 16, _unsloth_vllm_tp = (0, (8, 16))),  # one rank's share of a tensor parallel layer
        weight(128),  # packed into another layout
    ):
        assert unfilled_layer_weights(model(**{**full, "proj": fine}), model(**full)) == []
    # An expert parallel rank with one expert is filled; a 1-wide stack is not.
    def stack(*shape):
        root = model()
        root.layers[0].experts = torch.nn.Module()
        root.layers[0].experts.down_proj = weight(*shape)
        return root
    assert unfilled_layer_weights(stack(1, 16, 8), stack(4, 16, 8)) == []
    assert unfilled_layer_weights(stack(4, 1, 1), stack(4, 16, 8)) == ["layers.0.experts.down_proj"]
    # transformers 5.5.0 builds k_proj / v_proj in Gemma-4's KV-shared layers and never reads them.
    def attention(width, shared):
        root = model()
        root.layers[0].self_attn = attn = torch.nn.Module()
        attn.k_proj, attn.is_kv_shared_layer = _linear(torch.zeros(8, width)), shared
        return root
    assert unfilled_layer_weights(attention(1, True), attention(16, True)) == []
    assert unfilled_layer_weights(attention(1, False), attention(16, False)) == ["layers.0.self_attn.k_proj.weight"]
    # Quantized or LoRA layers keep other names; a head or an embedding is no layer weight.
    assert unfilled_layer_weights(model(score = weight(16, 1), proj_packed = weight(2, 2)), model(**full)) == []
    outside = model(**full)
    outside.lm_head = weight(8, 1)
    reference = model(**full)
    reference.lm_head = weight(8, 16)
    outside.vision_tower, reference.vision_tower = model(proj = weight(8, 1)), model(**full)
    assert unfilled_layer_weights(outside, reference) == []
    assert unfilled_layer_weights(model(proj = weight(8, 1)), None) == []


@pytest.mark.parametrize("wrapped", [False, True])
def test_ernie_router_reaches_training_in_float32(monkeypatch, wrapped):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Ernie4_5_MoeForCausalLM"):
        pytest.skip("this transformers has no Ernie 4.5 MoE")
    from unsloth_zoo import vllm_utils
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 0))
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu", raising = False)
    config = transformers.Ernie4_5_MoeConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 8, moe_intermediate_size = 8, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, moe_num_experts = 4, moe_k = 2, moe_layer_start_index = 0,
        moe_layer_end_index = 1, moe_num_shared_experts = 1, tie_word_embeddings = False,
    )
    config.architectures = ["Ernie4_5_MoeForCausalLM"]
    bias = (62.85 + torch.arange(4.0) * 1e-5)[None]
    sd = {
        name: bias if name.endswith("e_score_correction_bias") else torch.randn(param.shape)
        for name, param in transformers.Ernie4_5_MoeForCausalLM(config).named_parameters()
    }
    # In bf16 the first two experts would tie.
    router = sd["model.layers.0.mlp.gate.weight"]
    router.zero_()[:, 0] = torch.tensor([1.000, 1.002, 2.0, 0.0])
    llm, root = _vllm_mixtral_from_hf(types.SimpleNamespace(config = config, state_dict = lambda: sd))
    for kk, layer in enumerate(root.model.layers):
        layer.mlp = layer.block_sparse_moe
        del layer.block_sparse_moe
        layer.mlp.gate.e_score_correction_bias = torch.nn.Parameter(bias[0].clone(), requires_grad = False)
        if wrapped:  # vLLM 0.11.2's LoRA wrapper does not pass the bias on
            wrapper = torch.nn.Module()
            wrapper.base_layer = layer.mlp.gate
            layer.mlp.gate = wrapper
        layer.mlp.shared_experts = shared = torch.nn.Module()
        gate, up, down = (sd[f"model.layers.{kk}.mlp.shared_experts.{x}_proj.weight"] for x in ("gate", "up", "down"))
        shared.gate_up_proj = _linear(torch.cat([gate, up]), [gate.shape[0], up.shape[0]])
        shared.down_proj = _linear(down)
    _, quant_state_dict = vllm_utils._get_vllm_state_dict(llm, config = config)
    rebuilt = vllm_utils.convert_vllm_to_huggingface(quant_state_dict, config, dtype = torch.bfloat16)
    biases, routers = 0, 0
    for name, param in rebuilt.named_parameters():
        if name.endswith("e_score_correction_bias"):
            biases += 1
            assert param.dtype == torch.float32 and torch.equal(param, bias), name
        elif name.endswith(".mlp.gate.weight"):
            routers += 1
            assert param.dtype == torch.float32 and torch.equal(param, sd[name]), name
        else:
            assert torch.equal(param, sd[name].to(param.dtype)), name
    assert biases == routers == config.num_hidden_layers
    gate = rebuilt.model.layers[0].mlp.gate
    picks = []
    gate.register_forward_hook(lambda module, args, out: picks.append((args[0].detach().float(), out)))
    with torch.no_grad():
        assert rebuilt(input_ids = torch.arange(1, 13)[None]).logits.isfinite().all()
        hidden, _ = picks[0]
        scores = torch.nn.functional.linear(hidden.reshape(-1, config.hidden_size), router).softmax(-1) + bias
        seen = torch.nn.functional.linear(hidden.reshape(-1, config.hidden_size), gate.weight.float()).softmax(-1) + bias
        assert torch.equal(scores.topk(2).indices, seen.topk(2).indices)


@pytest.mark.parametrize("vllm_ties", [False, True])
@pytest.mark.parametrize("flag", [False, True])
def test_vllm_decides_whether_the_head_is_tied(monkeypatch, vllm_ties, flag):
    from unsloth_zoo import vllm_utils
    hf, config = _tiny(monkeypatch)
    llm, root = _vllm_mixtral_from_hf(hf)
    if vllm_ties:
        root.lm_head.weight = root.model.embed_tokens.weight
    config.tie_word_embeddings = flag
    _, quant_state_dict = vllm_utils._get_vllm_state_dict(llm, config = config)
    assert quant_state_dict["lm_head.weight"].data_ptr() == root.lm_head.weight.data_ptr()


@pytest.mark.parametrize("kind", ["same module", "quantized beside the embedding", "no lm_head"])
def test_every_way_vllm_ties_the_head_stays_tied(monkeypatch, kind):
    from unsloth_zoo import vllm_utils
    hf, config = _tiny(monkeypatch)
    llm, root = _vllm_mixtral_from_hf(hf)
    table = root.model.embed_tokens.weight
    config.tie_word_embeddings = kind == "no lm_head"
    if kind == "same module":
        root.lm_head = root.model.embed_tokens
    elif kind == "no lm_head":
        del root.lm_head
    else:
        root.lm_head = torch.nn.Module()
        root.lm_head.weight = torch.nn.Parameter(
            torch.zeros(table.shape[0], table.shape[1] // 8, dtype = torch.int32), requires_grad = False)
        root.lm_head.online_lm_head_tied_weight = True
    _, quant_state_dict = vllm_utils._get_vllm_state_dict(llm, config = config)
    assert quant_state_dict["lm_head.weight"].data_ptr() == table.data_ptr()
    assert quant_state_dict["lm_head.weight"].dtype == table.dtype


def test_a_missing_head_of_an_untied_model_stops(monkeypatch):
    from unsloth_zoo import vllm_utils
    hf, config = _tiny(monkeypatch)
    llm, root = _vllm_mixtral_from_hf(hf)
    del root.lm_head
    config.tie_word_embeddings = False
    with pytest.raises(RuntimeError, match = "could not find lm_head"):
        vllm_utils._get_vllm_state_dict(llm, config = config)


def test_unknown_block_sparse_moe_models_are_refused(monkeypatch):
    # Skipped silently, the trained model kept empty router and expert weights and failed in its first step.
    from unsloth_zoo import vllm_utils
    hf, config = _tiny(monkeypatch)
    llm, _ = _vllm_mixtral_from_hf(hf)
    config.model_type = "phimoe"
    with pytest.raises(NotImplementedError, match = "fast_inference cannot rebuild layer 0"):
        vllm_utils._get_vllm_state_dict(llm, return_state_dict = True, config = config)
