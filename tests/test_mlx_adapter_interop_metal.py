# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""PEFT <-> MLX adapter interop contracts, on genuine peft-generated files."""

import json
import os
import shutil
import sys

import numpy as np
import pytest
from pathlib import Path

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
nn = pytest.importorskip("mlx.nn")
load_model = pytest.importorskip("mlx_lm.utils").load_model
st_load_file = pytest.importorskip("safetensors.torch").load_file

from mlx_simulation import mlx_is_simulated
from unsloth_zoo.mlx.utils import (
    attach_and_bind_peft_adapter,
    detect_adapter_format,
    normalize_peft_adapter_config,
)
from unsloth_zoo.mlx.peft_interop import (
    MLX_WEIGHTS_FILE,
    PEFT_WEIGHTS_FILE,
    convert_mlx_dir_to_peft,
    convert_peft_dir_to_mlx,
    _resolve_pattern,
)

pytestmark = pytest.mark.skipif(mlx_is_simulated(), reason = "needs real mlx, not the simulation shim")

VOCAB, HIDDEN, LAYERS = 256, 64, 2
IDS = [1, 5, 9, 13]


@pytest.fixture(scope="module")
def base_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-llama-base")
    config = transformers.LlamaConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=128,
        num_hidden_layers=LAYERS, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    transformers.LlamaForCausalLM(config).to(torch.float32).save_pretrained(
        path, safe_serialization=True
    )
    transformers.AutoTokenizer.from_pretrained(
        "hf-internal-testing/llama-tokenizer"
    ).save_pretrained(path)
    return str(path)


def test_falcon_h1_attention_applies_its_key_multiplier(tmp_path, monkeypatch):
    """mlx-lm drops key_multiplier from a transformers checkpoint, so the models it converted lack it too."""
    from mlx.utils import tree_flatten
    from unsloth_zoo.mlx import loader
    from unsloth_zoo.mlx.utils import save_merged_model
    monkeypatch.setattr("unsloth_zoo.mlx.utils._save_tokenizer", lambda *args: None)
    torch.manual_seed(0)
    model = transformers.FalconH1ForCausalLM(transformers.FalconH1Config(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=128, num_hidden_layers=LAYERS, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=128, mamba_d_ssm=64, mamba_n_heads=4, mamba_d_head=16,
        mamba_d_state=16, mamba_expand=1, tie_word_embeddings=False, key_multiplier=0.1, attention_out_multiplier=0.5,
        embedding_multiplier=2.0, lm_head_multiplier=0.5, mlp_multipliers=[0.5, 0.25], ssm_out_multiplier=0.5,
    )).to(torch.float32).eval()
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if "self_attn" in name:
                weight.mul_(20)  # far from uniform attention, so its scale shows
    model.save_pretrained(tmp_path / "hf")
    ids = torch.randint(3, VOCAB, (1, 60))
    with torch.no_grad():
        expected = model(ids).logits.numpy()

    def load(path):
        return load_model(path, model_config=loader._mlx_lm_config_backfill("tiny", str(path), {}))[0]

    def logits(model):
        # mlx-lm 0.31.3 runs only the first layer without a cache.
        out = model(mx.array(ids.numpy()), cache=model.make_cache())
        return np.array(getattr(out, "logits", out))

    loaded = load(tmp_path / "hf")
    (tmp_path / "mlx").mkdir()
    shutil.copy(tmp_path / "hf" / "config.json", tmp_path / "mlx")
    mx.save_safetensors(str(tmp_path / "mlx" / "model.safetensors"), dict(tree_flatten(loaded.parameters())), {"format": "mlx"})
    for ours in (loaded, load(tmp_path / "mlx")):
        np.testing.assert_allclose(logits(ours), expected, atol=1e-3)

    if loader._resolve_mlx_vlm_model_class("falcon_h1"):  # not in mlx-vlm 0.6.4
        from mlx_vlm.utils import load_model as load_vlm_model

        class Loaded(Exception):
            pass

        def load_vlm(path, *args, **kwargs):
            raise Loaded(load_vlm_model(Path(path), strict=False))

        monkeypatch.setattr(loader, "_load_mlx_vlm_with_extra_weight_filter", load_vlm)
        with pytest.warns(UserWarning, match="does not appear to be a VLM"), pytest.raises(Loaded) as vlm:
            loader.FastMLXModel.from_pretrained(str(tmp_path / "hf"), load_in_4bit=False, text_only=False)
        np.testing.assert_allclose(logits(vlm.value.args[0]), expected, atol=1e-3)

    # A merged model carries the multiplier in its keys, for an mlx-lm that ignores it; packed scales cannot.
    config = json.loads((tmp_path / "hf" / "config.json").read_text())
    for mode, bits, kept in ((None, None, 1.0), ("affine", 8, 1.0), ("mxfp4", 4, 0.1)):
        ours, folder = load(tmp_path / "mlx"), tmp_path / str(mode)
        ours._config = dict(config)
        if mode:
            ours._config["quantization"] = {"group_size": 32, "bits": bits, "mode": mode}
            nn.quantize(ours, **ours._config["quantization"])
        before = logits(ours)
        save_merged_model(ours, None, folder)
        assert json.loads((folder / "config.json").read_text())["key_multiplier"] == kept
        for after in (ours, load(folder)):
            np.testing.assert_allclose(logits(after), before, atol=1e-4)


def test_falcon_h1_key_multiplier_reaches_the_split_mlx_lm_package(monkeypatch):
    """mlx-lm main has Model in falcon_h1/model.py and the attention in falcon_h1/layers.py."""
    from types import ModuleType, SimpleNamespace
    from unsloth_zoo.mlx.loader import _ensure_falcon_h1_key_multiplier

    class FalconH1Attention:
        def __init__(self, args):
            self.scale = 0.25

    class FalconH1DecoderLayer:
        pass

    class Model:
        pass

    layers, model = ModuleType("split_falcon.layers"), ModuleType("split_falcon.model")
    FalconH1DecoderLayer.__module__, Model.__module__ = layers.__name__, model.__name__
    layers.FalconH1Attention, model.FalconH1DecoderLayer = FalconH1Attention, FalconH1DecoderLayer
    for module in (layers, model):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    for _ in range(2):
        _ensure_falcon_h1_key_multiplier(Model)
    assert FalconH1Attention(SimpleNamespace(key_multiplier=0.5)).scale == 0.125


@pytest.mark.parametrize("scaling", [None, {
    "rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
    "original_max_position_embeddings": 32,
}], ids=["default", "llama3"])
def test_transformers_checkpoint_keeps_its_rotations(tmp_path, monkeypatch, scaling):
    """Transformers 5 saves the RoPE base and scaling under rope_parameters only, which mlx-lm's llama does not read."""
    from unsloth_zoo.mlx.distill import load_teacher
    from unsloth_zoo.mlx.loader import _mlx_lm_config_backfill
    monkeypatch.setattr("mlx_lm.utils.load_tokenizer", lambda *args, **kwargs: None)
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=128, num_hidden_layers=LAYERS, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=128, rope_theta=500000.0, rope_scaling=scaling,
    )).to(torch.float32).eval()
    model.save_pretrained(tmp_path)
    ids = torch.randint(0, VOCAB, (1, 100))
    with torch.no_grad():
        expected = model(ids).logits.numpy()
    student, _ = load_model(tmp_path, model_config=_mlx_lm_config_backfill("tiny", str(tmp_path), {}))
    teacher, _ = load_teacher(str(tmp_path))
    for ours in (student, teacher):
        np.testing.assert_allclose(np.array(ours(mx.array(ids.numpy()))), expected, atol=1e-4)


@pytest.mark.parametrize("family", ["gemma3", "mistral3", "mistral3-old-rope-theta"])
def test_vision_checkpoint_keeps_its_rotations(tmp_path, monkeypatch, family):
    """The same keys one level down, in text_config: through mlx-vlm, and through mlx-lm as a teacher."""
    vlm_utils = pytest.importorskip("mlx_vlm.utils")
    from unsloth_zoo.mlx import loader
    from unsloth_zoo.mlx.distill import load_teacher
    monkeypatch.setattr("mlx_lm.utils.load_tokenizer", lambda *args, **kwargs: None)
    text = dict(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4,
                num_key_value_heads=2, head_dim=16, max_position_embeddings=128)
    vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, patch_size=14)
    default = {"rope_type": "default"}
    if family == "gemma3":
        text["rope_parameters"] = {
            "full_attention": {**default, "rope_theta": 432100.0}, "sliding_attention": {**default, "rope_theta": 23000.0},
        }
        config = transformers.Gemma3Config(
            text_config=text, vision_config={**vision, "image_size": 224}, image_token_index=255, vocab_size=VOCAB,
        )
    else:
        text.update(model_type="mistral", rope_parameters={**default, "rope_theta": 432100.0})
        config = transformers.Mistral3Config(
            text_config=text, vision_config={**vision, "model_type": "pixtral", "image_size": 28}, image_token_index=255,
            tie_word_embeddings=False,
        )
    torch.manual_seed(0)
    model = transformers.AutoModelForImageTextToText.from_config(config, dtype=torch.float32).eval()
    model.save_pretrained(tmp_path)
    if family == "mistral3-old-rope-theta":
        saved = json.loads((tmp_path / "config.json").read_text())
        saved["text_config"]["rope_theta"] = 10000.0
        (tmp_path / "config.json").write_text(json.dumps(saved))
    ids = torch.randint(0, 250, (1, 100))
    with torch.no_grad():
        expected = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.numpy()

    class Loaded(Exception):
        pass

    def load(path, *args, **kwargs):
        raise Loaded(vlm_utils.load_model(Path(path), strict=False))

    monkeypatch.setattr(loader, "_load_mlx_vlm_with_extra_weight_filter", load)
    with pytest.raises(Loaded) as loaded:
        loader.FastMLXModel.from_pretrained(str(tmp_path), load_in_4bit=False)
    ids = mx.array(ids.numpy())
    student = loaded.value.args[0](ids, pixel_values=None, mask=None).logits
    teacher, _ = load_teacher(str(tmp_path))
    for ours in (student, teacher(ids)):
        np.testing.assert_allclose(np.array(ours), expected, atol=1e-4)


@pytest.mark.skipif(not hasattr(transformers, "Mistral4Config"), reason="needs transformers with Mistral 4")
def test_mistral4_attention_has_the_yarn_scale(tmp_path, monkeypatch):
    vlm_utils = pytest.importorskip("mlx_vlm.utils")
    from unsloth_zoo.mlx import loader
    text = dict(
        model_type="mistral4", vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=128, moe_intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, q_lora_rank=32, kv_lora_rank=32, v_head_dim=16,
        qk_nope_head_dim=8, qk_rope_head_dim=8, head_dim=16, n_routed_experts=4, num_experts_per_tok=2, first_k_dense_replace=2,
        max_position_embeddings=1024, tie_word_embeddings=False, rope_parameters={
            "rope_type": "yarn", "type": "yarn", "rope_theta": 10000.0, "factor": 128.0, "beta_fast": 32.0, "beta_slow": 1.0,
            "mscale": 1.0, "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1, "original_max_position_embeddings": 64, "partial_rotary_factor": 0.5,
        },
    )
    vision = dict(model_type="pixtral", hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                  patch_size=14, image_size=28)
    torch.manual_seed(0)
    model = transformers.AutoModelForImageTextToText.from_config(transformers.Mistral3Config(
        text_config=text, vision_config=vision, image_token_index=255, tie_word_embeddings=False,
    ), dtype=torch.float32).eval()
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if "self_attn" in name and weight.ndim == 2:
                weight.mul_(8)  # far from uniform attention, so its scale shows
    model.save_pretrained(tmp_path)
    ids = torch.randint(0, 250, (1, 100))
    with torch.no_grad():
        expected = model(input_ids=ids).logits.numpy()

    class Loaded(Exception):
        pass

    def load(path, *args, **kwargs):
        raise Loaded(vlm_utils.load_model(Path(path), strict=False))

    monkeypatch.setattr(loader, "_load_mlx_vlm_with_extra_weight_filter", load)
    with pytest.raises(Loaded) as loaded:
        loader.FastMLXModel.from_pretrained(str(tmp_path), load_in_4bit=False)
    ours = loaded.value.args[0](mx.array(ids.numpy()), pixel_values=None, mask=None).logits
    np.testing.assert_allclose(np.array(ours), expected, atol=1e-3)


def _make_peft_adapter(base_dir, out, dtype=torch.float32,
                       save_embedding_layers=False, mutate=None, **lora_kwargs):
    model = transformers.LlamaForCausalLM.from_pretrained(base_dir, dtype=dtype)
    kwargs = dict(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
    kwargs.update(lora_kwargs)
    wrapped = peft.get_peft_model(model, peft.LoraConfig(**kwargs))
    torch.manual_seed(7)
    with torch.no_grad():
        for name, param in wrapped.named_parameters():
            if "lora_B" in name or "lora_embedding_A" in name:
                param.copy_(torch.randn_like(param) * 0.05)
            if "lora_" in name:
                # peft autocasts adapters to fp32; force dtype so bf16 runs test real bf16.
                param.data = param.data.to(dtype)
    if mutate is not None:
        with torch.no_grad():
            mutate(wrapped)
    wrapped.save_pretrained(out, save_embedding_layers=save_embedding_layers)
    cfg_path = os.path.join(out, "adapter_config.json")
    cfg = json.load(open(cfg_path))
    cfg["base_model_name_or_path"] = base_dir
    json.dump(cfg, open(cfg_path, "w"))
    return wrapped, cfg


def _peft_logits(wrapped, ids=IDS):
    with torch.no_grad():
        return wrapped(torch.tensor([ids])).logits[0, -1].float().numpy()


def _mlx_logits(model, ids=IDS):
    out = model(mx.array([ids]))
    logits = out.logits if hasattr(out, "logits") else out
    return np.array(logits[0, -1].astype(mx.float32))


def test_format_detection_and_fresh_destination(tmp_path, base_dir):
    d = tmp_path / "a"
    d.mkdir()
    with pytest.raises(FileNotFoundError):
        detect_adapter_format(str(d))
    (d / PEFT_WEIGHTS_FILE).write_bytes(b"")
    (d / MLX_WEIGHTS_FILE).write_bytes(b"")
    with pytest.raises(ValueError, match="both"):
        detect_adapter_format(str(d))
    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(base_dir, peft_dir)
    (tmp_path / "dst").mkdir()
    with pytest.raises(ValueError, match="already exists"):
        convert_peft_dir_to_mlx(peft_dir, str(tmp_path / "dst"), {"num_hidden_layers": LAYERS})


def test_converter_refuses_disagreeing_factor_ranks(tmp_path, base_dir):
    """A factor pair whose ranks disagree is refused, not silently bound."""
    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(base_dir, peft_dir)
    wf = os.path.join(peft_dir, PEFT_WEIGHTS_FILE)
    tensors = st_load_file(wf)
    key = next(k for k in tensors if k.endswith("lora_B.weight"))
    tensors[key] = torch.zeros(HIDDEN, 4)   # rank 4 against lora_A's 8
    from safetensors.torch import save_file as _st_save
    _st_save(tensors, wf)

    with pytest.raises(ValueError, match="lora_A rank 8 but lora_B rank 4"):
        convert_peft_dir_to_mlx(
            peft_dir, str(tmp_path / "mlx"),
            json.load(open(os.path.join(base_dir, "config.json"))),
        )
    mlx_dir = str(tmp_path / "mlx-ok")
    _make_peft_adapter(base_dir, str(tmp_path / "p2"))
    convert_peft_dir_to_mlx(
        str(tmp_path / "p2"), mlx_dir,
        json.load(open(os.path.join(base_dir, "config.json"))),
    )
    mt = st_load_file(os.path.join(mlx_dir, MLX_WEIGHTS_FILE))
    bkey = next(k for k in mt if k.endswith(".lora_b"))
    mt[bkey] = torch.zeros(4, HIDDEN)
    _st_save(mt, os.path.join(mlx_dir, MLX_WEIGHTS_FILE))
    with pytest.raises(ValueError, match="lora_a rank 8 but lora_b rank 4"):
        convert_mlx_dir_to_peft(mlx_dir, str(tmp_path / "back"))


@pytest.fixture(scope="module")
def tied_base_dir(tmp_path_factory):
    """Tied-embedding base: peft auto-saves both embedding and head."""
    path = tmp_path_factory.mktemp("tiny-llama-tied")
    torch.manual_seed(0)
    transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=128,
        num_hidden_layers=LAYERS, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=128,
        tie_word_embeddings=True,
    )).to(torch.float32).save_pretrained(path, safe_serialization=True)
    return str(path)


def test_tied_output_head_snapshot_folds_or_refuses(tmp_path, tied_base_dir):
    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(
        tied_base_dir, peft_dir, save_embedding_layers=True,
        mutate=lambda pm: pm.get_input_embeddings().weight.add_(0.02),
    )
    base_config = json.load(open(os.path.join(tied_base_dir, "config.json")))
    wf = os.path.join(peft_dir, PEFT_WEIGHTS_FILE)
    head = next(k for k in st_load_file(wf) if "lm_head" in k)

    convert_peft_dir_to_mlx(peft_dir, str(tmp_path / "ok"), base_config)
    mlx_cfg = json.load(open(os.path.join(tmp_path, "ok", "adapter_config.json")))
    assert "lm_head" not in json.dumps(mlx_cfg.get("full_state_modules") or {})
    assert any("embed_tokens" in p for p in mlx_cfg["full_state_modules"])
    torch.testing.assert_close(
        st_load_file(os.path.join(tmp_path, "ok", MLX_WEIGHTS_FILE))[
            "model.embed_tokens.weight"
        ],
        st_load_file(wf)[head],
    )

    cfg = json.load(open(os.path.join(peft_dir, "adapter_config.json")))
    model, _ = load_model(Path(tied_base_dir))
    attach_and_bind_peft_adapter(model, peft_dir, cfg)
    assert not any(
        "lm_head" in p
        for p in getattr(model, "_unsloth_full_state_modules", {})
    )

    assert any(
        "embed_tokens" in p
        for p in getattr(model, "_unsloth_full_state_modules", {})
    )
    emb = dict(model.named_modules())["model.embed_tokens"]
    torch.testing.assert_close(
        torch.tensor(np.array(emb.weight)),
        st_load_file(wf)[head],
    )

    from unsloth_zoo.mlx.peft_interop import export_peft_adapter
    ok_cfg = os.path.join(tmp_path, "ok", "adapter_config.json")
    _c = json.load(open(ok_cfg))
    _c["full_state_modules"] = {"model.embed_tokens": "modules_to_save"}
    json.dump(_c, open(ok_cfg, "w"))
    with pytest.raises(ValueError, match="tied embedding or output head"):
        export_peft_adapter(
            str(tmp_path / "ok"), str(tmp_path / "exp"), base_config=base_config,
        )

    tensors = st_load_file(wf)
    tensors[head] = tensors[head] + 1.0
    from safetensors.torch import save_file as _st_save
    _st_save(tensors, wf)
    with pytest.raises(ValueError, match="tied output-head snapshot"):
        convert_peft_dir_to_mlx(peft_dir, str(tmp_path / "bad"), base_config)
    model2, _ = load_model(Path(tied_base_dir))
    with pytest.raises(ValueError, match="tied output-head snapshot"):
        attach_and_bind_peft_adapter(model2, peft_dir, cfg)


@pytest.mark.parametrize("field,value,match", [
    ("target_parameters", ["experts.gate_up_proj"], "expert-parameter"),
    ("alora_invocation_tokens", [1, 2], "aLoRA"),
    ("bias", "all", "bias"),
    ("corda_config", {"x": 1}, "corda_config"),
    ("layer_replication", [[0, 1], [0, 1]], "layer_replication"),
    ("use_qalora", True, "QALoRA"),
    ("lora_bias", True, "lora_bias"),
    ("init_lora_weights", "pissa_niter_4", "mutated"),
    ("init_lora_weights", "OLoRA", "mutated"),
    ("init_lora_weights", "mica", "MiCA"),
    ("loftq_config", {"bits": 4}, "LoftQ"),
])
def test_normalize_rejects_by_name(field, value, match):
    cfg = {"peft_type": "LORA", "r": 8, "lora_alpha": 16, field: value}
    with pytest.raises(ValueError, match=match):
        normalize_peft_adapter_config(cfg)


def test_pattern_resolution_and_eva_acceptance():
    normalize_peft_adapter_config({"peft_type": "LORA", "r": 8, "init_lora_weights": "eva", "eva_config": {"rho": 1.0}})
    path = "model.layers.0.self_attn.q_proj"
    assert _resolve_pattern({"q_proj": 4}, path) == 4
    assert _resolve_pattern({"layers.0": 4}, path) is None  # end-anchored
    assert _resolve_pattern({"layers.0.self_attn.q_proj": 2, "q_proj": 4}, path) == 2
    with pytest.raises(ValueError, match="regular expression"):
        _resolve_pattern({"(": 1}, "x")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_roundtrip_bitwise_with_revision_and_nested_layers(tmp_path, base_dir, dtype):
    peft_dir = str(tmp_path / "peft")
    _, cfg = _make_peft_adapter(base_dir, peft_dir, dtype=dtype)
    cfg["revision"] = "deadbeef"
    json.dump(cfg, open(os.path.join(peft_dir, "adapter_config.json"), "w"))
    mlx_dir, back_dir = str(tmp_path / "mlx"), str(tmp_path / "back")
    convert_peft_dir_to_mlx(
        peft_dir, tmp_path / "mlx", {"text_config": {"num_hidden_layers": LAYERS}}
    )
    mlx_cfg = json.load(open(os.path.join(mlx_dir, "adapter_config.json")))
    assert mlx_cfg["num_layers"] == LAYERS
    assert mlx_cfg["base_model_revision"] == "deadbeef"
    assert mlx_cfg["lora_parameters"]["keys"] == mlx_cfg["unsloth_mlx_lora_module_paths"]
    convert_mlx_dir_to_peft(mlx_dir, back_dir)

    orig = st_load_file(os.path.join(peft_dir, PEFT_WEIGHTS_FILE))
    back = st_load_file(os.path.join(back_dir, PEFT_WEIGHTS_FILE))
    assert set(orig) == set(back)
    for key in orig:
        assert orig[key].dtype == back[key].dtype and torch.equal(orig[key], back[key]), key
    back_cfg = json.load(open(os.path.join(back_dir, "adapter_config.json")))
    assert back_cfg["r"] == 8 and back_cfg["lora_alpha"] == pytest.approx(16)
    assert back_cfg["revision"] == "deadbeef"
    targets = back_cfg["target_modules"]
    assert len(targets) == 2 * LAYERS and all(
        t.startswith("model.layers.") for t in targets
    )
    if dtype is torch.float32:  # exported artifact must BIND in peft
        base = transformers.LlamaForCausalLM.from_pretrained(
            base_dir, dtype=torch.float32
        )
        back_cfg.pop("revision")
        json.dump(back_cfg, open(os.path.join(back_dir, "adapter_config.json"), "w"))
        reloaded = peft.PeftModel.from_pretrained(base, back_dir)
        orig_model = transformers.LlamaForCausalLM.from_pretrained(
            base_dir, dtype=torch.float32
        )
        ref = peft.PeftModel.from_pretrained(orig_model, peft_dir)
        np.testing.assert_allclose(
            _peft_logits(reloaded), _peft_logits(ref), atol=1e-5,
        )


def test_attach_matches_peft_forward_with_patterns(tmp_path, base_dir):
    peft_dir = str(tmp_path / "peft")
    wrapped, cfg = _make_peft_adapter(
        base_dir, peft_dir,
        rank_pattern={"q_proj": 4}, alpha_pattern={"v_proj": 8}, use_rslora=True,
        lora_dropout=0.1,
    )
    wrapped.eval()
    model, _ = load_model(Path(base_dir))
    assert attach_and_bind_peft_adapter(
        model, peft_dir, normalize_peft_adapter_config(cfg)
    ) == 2 * LAYERS
    modules = dict(model.named_modules())
    assert modules["model.layers.0.self_attn.q_proj"].lora_a.shape[-1] == 4
    np.testing.assert_allclose(_mlx_logits(model), _peft_logits(wrapped), atol=2e-4)
    assert model._unsloth_lora_module_scales[
        "model.layers.0.self_attn.v_proj"
    ] == pytest.approx(8 / (8 ** 0.5))
    np.testing.assert_array_equal(_mlx_logits(model), _mlx_logits(model))


def test_attach_normalizes_raw_config(tmp_path, base_dir):
    peft_dir = str(tmp_path / "peft")
    _, cfg = _make_peft_adapter(base_dir, peft_dir)
    model, _ = load_model(Path(base_dir))
    with pytest.raises(ValueError, match="aLoRA"):
        attach_and_bind_peft_adapter(
            model, peft_dir, {**cfg, "alora_invocation_tokens": [1, 2]}
        )


@pytest.mark.parametrize("key,shape,match", [
    ("base_model.model.decoder.blocks.0.attn.q_proj.lora_A.weight",
     (8, HIDDEN), "decoder.blocks"),
    ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
     (HIDDEN + 8, 8), "out-dim"),
])
def test_attach_rejects_bad_tensors(tmp_path, base_dir, key, shape, match):
    peft_dir = str(tmp_path / "peft")
    _, cfg = _make_peft_adapter(base_dir, peft_dir)

    def mutate(tensors):
        tensors[key] = torch.zeros(*shape)
        if "decoder.blocks" in key:  # give the alien path a complete pair
            tensors[key.replace("lora_A", "lora_B")] = torch.zeros(HIDDEN, 8)

    from safetensors.torch import save_file
    wpath = os.path.join(peft_dir, PEFT_WEIGHTS_FILE)
    tensors = st_load_file(wpath)
    mutate(tensors)
    save_file(tensors, wpath)
    model, _ = load_model(Path(base_dir))
    with pytest.raises(ValueError, match=match):
        attach_and_bind_peft_adapter(
            model, peft_dir, normalize_peft_adapter_config(cfg)
        )


@pytest.mark.parametrize("lora_kwargs,q_rank,q_scale,v_scale", [
    ({"rank_pattern": {"q_proj": 4}, "alpha_pattern": {"v_proj": 8}}, 4, 4.0, 1.0),
    ({"alpha_pattern": {"v_proj": 8}}, 8, 2.0, 1.0),  # scale-only repair path
])
def test_converted_dir_full_loop(tmp_path, base_dir, lora_kwargs, q_rank, q_scale, v_scale):
    peft_dir = str(tmp_path / "peft")
    wrapped, _ = _make_peft_adapter(base_dir, peft_dir, **lora_kwargs)
    mlx_dir = str(tmp_path / "mlx")
    convert_peft_dir_to_mlx(
        peft_dir, mlx_dir,
        json.load(open(os.path.join(base_dir, "config.json"))),
    )
    assert json.load(open(os.path.join(mlx_dir, "adapter_config.json")))[
        "unsloth_mlx_requires_unsloth_loader"
    ] is True

    from unsloth_zoo.mlx.loader import FastMLXModel
    model, _ = FastMLXModel.from_pretrained(
        mlx_dir, load_in_4bit=False, max_seq_length=64,
    )
    modules = dict(model.named_modules())
    q = modules["model.layers.0.self_attn.q_proj"]
    assert q.lora_a.shape[-1] == q_rank and q.scale == pytest.approx(q_scale)
    assert modules["model.layers.0.self_attn.v_proj"].scale == pytest.approx(v_scale)
    wrapped_paths = {n for n, m in modules.items() if hasattr(m, "lora_a")}
    assert len(wrapped_paths) == 2 * LAYERS  # no zero-init topology growth
    np.testing.assert_allclose(_mlx_logits(model), _peft_logits(wrapped), atol=5e-3)

    from unsloth_zoo.mlx.utils import save_lora_adapters
    resaved = str(tmp_path / "resaved")
    save_lora_adapters(model, resaved)
    recfg = json.load(open(os.path.join(resaved, "adapter_config.json")))
    assert recfg.get("unsloth_mlx_requires_unsloth_loader") is True
    model2, _ = FastMLXModel.from_pretrained(
        resaved, load_in_4bit=False, max_seq_length=64,
    )
    m2 = dict(model2.named_modules())
    assert m2["model.layers.0.self_attn.q_proj"].scale == pytest.approx(q_scale)
    assert m2["model.layers.0.self_attn.v_proj"].scale == pytest.approx(v_scale)
    np.testing.assert_allclose(_mlx_logits(model2), _mlx_logits(model), atol=2e-4)
    import mlx.optimizers as optim
    q2 = m2["model.layers.0.self_attn.q_proj"]
    lora_b_before = mx.array(q2.lora_b)
    def loss_fn(m):
        logits = m(mx.array([IDS]))
        logits = logits.logits if hasattr(logits, "logits") else logits
        return nn.losses.cross_entropy(logits, mx.array([IDS[1:] + [2]])).mean()
    _, grads = nn.value_and_grad(model2, loss_fn)(model2)
    optim.AdamW(learning_rate=1e-2).update(model2, grads)
    mx.eval(model2.parameters())
    assert not mx.array_equal(q2.lora_b, lora_b_before)
    saved2 = str(tmp_path / "stepped")
    save_lora_adapters(model2, saved2)
    model3, _ = FastMLXModel.from_pretrained(saved2, load_in_4bit=False, max_seq_length=64)
    q3 = dict(model3.named_modules())["model.layers.0.self_attn.q_proj"]
    assert mx.array_equal(q3.lora_b, q2.lora_b)


def test_peft_import_honors_quantized_base_request(tmp_path, base_dir):
    peft_dir = str(tmp_path / "peft")
    wrapped, _ = _make_peft_adapter(base_dir, peft_dir)
    from unsloth_zoo.mlx.loader import FastMLXModel
    model, _ = FastMLXModel.from_pretrained(peft_dir, max_seq_length=64)
    q = dict(model.named_modules())["model.layers.0.self_attn.q_proj"]
    assert type(q.linear) is nn.QuantizedLinear  # default load_in_4bit=True
    np.testing.assert_allclose(_mlx_logits(model), _peft_logits(wrapped), atol=0.35)
    import mlx.optimizers as optim
    lora_b_before, base_before = mx.array(q.lora_b), mx.array(q.linear.weight)
    def loss_fn(m):
        logits = m(mx.array([IDS]))
        logits = logits.logits if hasattr(logits, "logits") else logits
        return nn.losses.cross_entropy(logits, mx.array([IDS[1:] + [2]])).mean()
    _, grads = nn.value_and_grad(model, loss_fn)(model)
    optim.AdamW(learning_rate=1e-2).update(model, grads)
    mx.eval(model.parameters())
    assert not mx.array_equal(q.lora_b, lora_b_before)
    assert mx.array_equal(q.linear.weight, base_before)
    from unsloth_zoo.mlx.utils import save_lora_adapters
    from unsloth_zoo.mlx.loader import FastMLXModel as _F
    saved = str(tmp_path / "stepped")
    save_lora_adapters(model, saved)
    m2, _ = _F.from_pretrained(saved, max_seq_length=64)
    np.testing.assert_allclose(_mlx_logits(m2), _mlx_logits(model), atol=2e-3)


def test_native_save_over_stale_peft_file_loads_as_mlx(tmp_path, base_dir):
    import shutil
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx.utils import save_lora_adapters
    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(base_dir, peft_dir)
    model, _ = FastMLXModel.from_pretrained(peft_dir, load_in_4bit=False, max_seq_length=64)
    saved = str(tmp_path / "lora_model")
    save_lora_adapters(model, saved)
    shutil.copy(os.path.join(peft_dir, PEFT_WEIGHTS_FILE), saved)
    m2, _ = FastMLXModel.from_pretrained(saved, load_in_4bit=False, max_seq_length=64)
    np.testing.assert_allclose(_mlx_logits(m2), _mlx_logits(model), atol=2e-3)


def test_converter_entries_reject_ambiguous_and_subclassed(tmp_path, base_dir):
    peft_dir = str(tmp_path / "peft")
    _, cfg = _make_peft_adapter(base_dir, peft_dir)
    mlx_dir = str(tmp_path / "mlx")
    convert_peft_dir_to_mlx(
        peft_dir, mlx_dir,
        json.load(open(os.path.join(base_dir, "config.json"))),
    )
    open(os.path.join(mlx_dir, PEFT_WEIGHTS_FILE), "wb").close()
    with pytest.raises(ValueError, match="both"):
        convert_mlx_dir_to_peft(mlx_dir, str(tmp_path / "b"))
    model, _ = load_model(Path(base_dir))

    class _Fusedish(nn.Linear):
        pass
    layer0 = model.model.layers[0].self_attn
    sub = _Fusedish(HIDDEN, HIDDEN, bias=False)
    sub.weight = layer0.q_proj.weight
    layer0.q_proj = sub
    with pytest.raises(ValueError, match="_Fusedish"):
        attach_and_bind_peft_adapter(
            model, peft_dir, normalize_peft_adapter_config(cfg),
        )


def test_helpers_import_without_torch(tmp_path):
    import subprocess, sys, textwrap
    script = textwrap.dedent("""
        import importlib.abc, sys
        class _Block(importlib.abc.MetaPathFinder):
            BLOCKED = ("torch", "bitsandbytes", "peft", "triton", "xformers")
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in self.BLOCKED:
                    raise ModuleNotFoundError("blocked: " + name)
        sys.meta_path.insert(0, _Block())
        import unsloth_zoo.mlx.peft_interop as s
        cfg = {"peft_type": "LORA", "r": 8, "lora_alpha": 16}
        assert s.normalize_peft_adapter_config(cfg)["_unsloth_peft_import"]
        import unsloth_zoo.mlx.utils as mu
        assert mu.normalize_peft_adapter_config(dict(cfg))["_unsloth_peft_import"]
        print("OK")
    """)
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        # The variable switches MLX mode off, and only MLX mode does without torch.
        env={k: v for k, v in os.environ.items() if k != "UNSLOTH_FORCE_GPU_PATH"},
    )
    assert out.returncode == 0 and "OK" in out.stdout, out.stderr[-2000:]


def test_peft_import_quant_override_predicate():
    from unsloth_zoo.mlx.loader import _peft_import_quant_override as ov
    assert ov({"load_in_4bit": False})            # explicit full-precision
    assert ov({"load_in_8bit": True})
    assert ov({"q_bits": 8})
    assert ov({"quantization_config": {"load_in_8bit": True}})
    assert not ov({"load_in_4bit": True})         # untouched default


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_converters_torch_fallback_without_mlx(tmp_path, base_dir, monkeypatch, dtype):
    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(base_dir, peft_dir, dtype=dtype)
    for name in ("mlx", "mlx.core"):
        monkeypatch.setitem(sys.modules, name, None)
    convert_peft_dir_to_mlx(
        peft_dir, str(tmp_path / "m2"), {"num_hidden_layers": LAYERS}
    )
    convert_mlx_dir_to_peft(str(tmp_path / "m2"), str(tmp_path / "back"))
    orig = st_load_file(os.path.join(peft_dir, PEFT_WEIGHTS_FILE))
    back = st_load_file(os.path.join(str(tmp_path / "back"), PEFT_WEIGHTS_FILE))
    assert set(orig) == set(back)
    for key in orig:
        assert orig[key].dtype == back[key].dtype, key
        assert torch.equal(orig[key], back[key]), key


def test_save_lora_adapters_peft_format(tmp_path, base_dir):
    peft_dir = str(tmp_path / "peft")
    wrapped, _ = _make_peft_adapter(base_dir, peft_dir)
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx.utils import save_lora_adapters
    model, _ = FastMLXModel.from_pretrained(
        peft_dir, load_in_4bit=False, max_seq_length=64,
    )
    with pytest.raises(ValueError, match="adapter_format"):
        save_lora_adapters(model, str(tmp_path / "x"), adapter_format="bogus")
    out = str(tmp_path / "exported")
    model.save_lora_adapters(out, adapter_format="peft")  # bound method
    base = transformers.LlamaForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    reexported = peft.PeftModel.from_pretrained(base, out)
    np.testing.assert_allclose(
        _peft_logits(reexported), _mlx_logits(model), atol=5e-3,
    )


class _Tokenizer:
    def save_pretrained(self, folder):
        (Path(folder) / "tokenizer.json").write_text("{}")


@pytest.mark.parametrize("lora", [
    {},
    {"use_dora": True, "rank_pattern": {"layers.0.self_attn.q_proj": 2}, "alpha_pattern": {"v_proj": 3}},
    {"modules_to_save": ["lm_head"]},
], ids=["plain", "dora_ranks", "head"])
def test_save_pretrained_and_push_write_the_peft_format(tmp_path, base_dir, monkeypatch, recwarn, lora):
    import huggingface_hub
    from unsloth_zoo.mlx import utils
    from unsloth_zoo.mlx.loader import FastMLXModel

    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(base_dir, peft_dir, **lora)
    model, _ = FastMLXModel.from_pretrained(peft_dir, load_in_4bit=False, max_seq_length=64)

    def in_peft(folder):
        assert (Path(folder) / "adapter_model.safetensors").exists()
        assert not (Path(folder) / "adapters.safetensors").exists()
        base = transformers.LlamaForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
        return _peft_logits(peft.PeftModel.from_pretrained(base, str(folder)))

    out = tmp_path / "exported"
    for _ in range(2):
        model.save_pretrained(str(out), _Tokenizer(), adapter_format="peft")
    assert (out / "tokenizer.json").exists()
    np.testing.assert_allclose(in_peft(out), _mlx_logits(model), atol=5e-3)
    assert not [w for w in recwarn if "adapter_format" in str(w.message)]

    pushed = {}

    class Api:
        def __init__(self, token=None):
            pass

        def upload_folder(self, folder_path, allow_patterns, **kwargs):
            pushed.update(kwargs, allowed=allow_patterns)
            pushed["logits"] = in_peft(folder_path)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(utils, "_ensure_hub_repo_visibility", lambda *args: None)
    monkeypatch.setattr("unsloth_zoo.hub_card.prepare_mlx_card", lambda *args: False)
    model.push_to_hub("user/repo", tokenizer=_Tokenizer(), adapter_format="peft")
    np.testing.assert_allclose(pushed["logits"], _mlx_logits(model), atol=5e-3)
    assert "adapter_model.safetensors" in pushed["allowed"] and "adapters.safetensors" not in pushed["allowed"]
    assert pushed["delete_patterns"] == ["adapters.safetensors"]

    mlx_format = tmp_path / "mlx_format"
    model.save_pretrained(str(mlx_format), _Tokenizer())
    assert (mlx_format / "adapters.safetensors").exists() and not (mlx_format / "adapter_model.safetensors").exists()
    with pytest.raises(ValueError, match="another folder"):
        model.save_pretrained(str(mlx_format), _Tokenizer(), adapter_format="peft")
    with pytest.raises(ValueError, match="adapter_format"):
        model.save_pretrained(str(tmp_path / "x"), _Tokenizer(), adapter_format="bogus")


def test_what_peft_cannot_hold_is_neither_saved_nor_pushed(tmp_path, base_dir, monkeypatch):
    import huggingface_hub
    from unsloth_zoo.mlx.loader import FastMLXModel

    model, _ = FastMLXModel.from_pretrained(base_dir, load_in_4bit=False, max_seq_length=64)
    model = FastMLXModel.get_peft_model(model, r=4, target_modules=["q_proj"], modules_to_save=["lm_head"])
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kwargs: pytest.fail("reached the Hub"))
    with pytest.raises(ValueError, match="cannot represent"):
        model.save_pretrained(str(tmp_path / "x"), _Tokenizer(), adapter_format="peft")
    assert not (tmp_path / "x").exists()
    with pytest.raises(ValueError, match="cannot represent"):
        model.push_to_hub("user/repo", tokenizer=_Tokenizer(), adapter_format="peft")


def test_an_interrupted_peft_save_keeps_the_earlier_adapter(tmp_path, base_dir, monkeypatch):
    from unsloth_zoo.mlx import utils
    from unsloth_zoo.mlx.loader import FastMLXModel

    peft_dir = tmp_path / "peft"
    _make_peft_adapter(base_dir, str(peft_dir))
    model, _ = FastMLXModel.from_pretrained(str(peft_dir), load_in_4bit=False, max_seq_length=64)
    before = {file.name: file.read_bytes() for file in peft_dir.iterdir()}
    first = model.model.layers[0].self_attn.q_proj
    first.lora_b, first.scale = first.lora_b * 2, first.scale * 2

    for file in peft_dir.iterdir():
        file.chmod(0o600)
    copied, copy = [], utils.shutil.copyfile

    def disk_full(source, target):
        if copied:
            Path(target).write_bytes(b"half")
            raise OSError("No space left on device")
        copy(source, target)
        copied.append(Path(target).stat().st_mode & 0o777)

    monkeypatch.setattr(utils.shutil, "copyfile", disk_full)
    with pytest.raises(OSError, match="No space"):
        model.save_pretrained(str(peft_dir), _Tokenizer(), adapter_format="peft")
    assert {file.name: file.read_bytes() for file in peft_dir.iterdir()} == before
    monkeypatch.setattr(utils.shutil, "copyfile", copy)
    model.save_pretrained(str(peft_dir), _Tokenizer(), adapter_format="peft")
    assert (peft_dir / "adapter_model.safetensors").read_bytes() != before["adapter_model.safetensors"]
    if os.name != "nt":
        assert copied == [0o600] and (peft_dir / "adapter_model.safetensors").stat().st_mode & 0o777 == 0o600


@pytest.fixture(scope="module")
def granite_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-granite4-base")
    torch.manual_seed(0)
    transformers.GraniteMoeHybridForCausalLM(transformers.GraniteMoeHybridConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=96, shared_intermediate_size=96,
        num_hidden_layers=LAYERS, layer_types=["attention"] * LAYERS, num_attention_heads=4, num_key_value_heads=2,
        num_local_experts=0, num_experts_per_tok=0, position_embedding_type="rope", max_position_embeddings=128,
        tie_word_embeddings=False, use_cache=False,
    )).to(torch.float32).save_pretrained(path)
    # Newer Transformers writes "full_attention"; mlx-lm needs "attention".
    config = path / "config.json"
    data = json.loads(config.read_text(encoding="utf-8"))
    data["layer_types"] = ["attention"] * LAYERS
    config.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def _granite_with_peft(granite_dir, adapter):
    base = transformers.GraniteMoeHybridForCausalLM.from_pretrained(granite_dir, dtype=torch.float32)
    wrapped = peft.PeftModel.from_pretrained(base, adapter).eval()
    bound = sum("lora_A" in name for name, _ in wrapped.named_parameters())
    return _peft_logits(wrapped), bound


def _granite_lora(granite_dir, targets, **options):
    from unsloth_zoo.mlx.loader import FastMLXModel, _patch_mlx_saving
    model, _ = load_model(Path(granite_dir))
    _patch_mlx_saving(model, None)
    return FastMLXModel.get_peft_model(
        model, r=4, lora_alpha=8, target_modules=targets, use_gradient_checkpointing=False, **options)


_GRANITE_TARGETS = ["q_proj", "gate_proj", "up_proj", "down_proj"]


@pytest.mark.parametrize("targets,options,modules", [
    (_GRANITE_TARGETS, {}, 3),
    (_GRANITE_TARGETS, {"use_dora": True}, 3),
    (["gate_proj"], {}, 1),
    (["up_proj"], {}, 1),
], ids=["lora", "dora", "gate only", "up only"])
def test_granite_mlp_lora_reaches_peft_and_comes_back(tmp_path, granite_dir, targets, options, modules):
    model = _granite_lora(granite_dir, targets, **options)
    mx.random.seed(0)
    for name, module in model.named_modules():
        if hasattr(module, "lora_b"):
            module.lora_b = mx.random.normal(module.lora_b.shape) * (0.1 if "gate" in name else 0.05)
            if "up_proj" in name:
                module.scale = 1.0
                model._unsloth_lora_module_scales = {**(getattr(model, "_unsloth_lora_module_scales", None) or {}), name: 1.0}
    trained = _mlx_logits(model)
    model.save_lora_adapters(str(tmp_path / "peft"), adapter_format="peft")

    served, bound = _granite_with_peft(granite_dir, str(tmp_path / "peft"))
    np.testing.assert_allclose(served, trained, atol=2e-4)
    assert bound == modules * LAYERS
    with open(tmp_path / "peft" / "adapter_config.json") as f:
        config = json.load(f)
    tensors = st_load_file(tmp_path / "peft" / "adapter_model.safetensors")
    assert {v.shape[0] for k, v in tensors.items() if "lora_A" in k} == {config["r"]}
    assert "rank_pattern" not in config and "alpha_pattern" not in config

    again, _ = load_model(Path(granite_dir))
    attach_and_bind_peft_adapter(again, str(tmp_path / "peft"), config)
    np.testing.assert_allclose(_mlx_logits(again), trained, atol=2e-4)
    assert {m.lora_a.shape[1] for _, m in again.named_modules() if hasattr(m, "lora_a")} == {4}
    assert {name for name, m in again.named_modules() if hasattr(m, "lora_a")} == {
        name for name, m in model.named_modules() if hasattr(m, "lora_a")
    }


@pytest.mark.parametrize("options", [{}, {"use_dora": True}, {"use_rslora": True, "alpha_pattern": {"input_linear": 3}}],
                         ids=["lora", "dora", "rslora"])
def test_granite_mlp_lora_from_peft_loads(tmp_path, granite_dir, options):
    from unsloth_zoo.mlx.utils import save_lora_adapters
    base = transformers.GraniteMoeHybridForCausalLM.from_pretrained(granite_dir, dtype=torch.float32)
    torch.manual_seed(1)
    wrapped = peft.get_peft_model(base, peft.LoraConfig(
        r=4, lora_alpha=8, task_type="CAUSAL_LM", init_lora_weights=False,
        target_modules=["q_proj", "shared_mlp.input_linear", "shared_mlp.output_linear"], **options)).eval()
    wrapped.save_pretrained(tmp_path / "peft")
    model, _ = load_model(Path(granite_dir))
    with open(tmp_path / "peft" / "adapter_config.json") as f:
        attach_and_bind_peft_adapter(model, str(tmp_path / "peft"), json.load(f))
    np.testing.assert_allclose(_mlx_logits(model), _peft_logits(wrapped), atol=2e-4)
    save_lora_adapters(model, str(tmp_path / "again"), adapter_format="peft")
    with open(tmp_path / "again" / "adapter_config.json") as f:
        assert json.load(f)["r"] == 4
    np.testing.assert_allclose(_granite_with_peft(granite_dir, str(tmp_path / "again"))[0], _peft_logits(wrapped), atol=2e-4)


@pytest.mark.parametrize("source", ["peft", "mlx", "live"])
def test_granite_adapter_directories_keep_the_names_vllm_metal_looks_up(tmp_path, granite_dir, source):
    from unsloth_zoo.mlx.vllm_utils import _peft_dir
    model = _granite_lora(granite_dir, _GRANITE_TARGETS + ["lm_head"])
    for name, module in model.named_modules():
        if hasattr(module, "lora_b"):
            module.lora_b = mx.random.normal(module.lora_b.shape)
    saved = None if source == "live" else str(tmp_path / "saved")
    if saved:
        model.save_lora_adapters(saved, adapter_format=source)
        if source == "peft":
            assert any("shared_mlp.input_linear" in k for k in st_load_file(Path(saved) / PEFT_WEIGHTS_FILE))
    path = _peft_dir(saved, model)

    with open(Path(path) / "adapter_config.json") as f:
        assert json.load(f)["r"] == 4
    tensors = st_load_file(Path(path) / "adapter_model.safetensors")
    for name, module in model.named_modules():
        if hasattr(module, "lora_b"):
            found = [tensors.pop(f"base_model.model.{name}.lora_{x}.weight").float().numpy() for x in "AB"]
            np.testing.assert_allclose(found[1] @ found[0], np.array((module.lora_a @ module.lora_b).T), atol=1e-5)
    assert not tensors


@pytest.mark.parametrize("trained", [(), ("0.mlp.gate_proj", "0.mlp.up_proj", "1.mlp.gate_proj")],
                         ids=["fresh", "one half in layer 1"])
def test_granite_untrained_loras_keep_their_rank(tmp_path, granite_dir, trained):
    model = _granite_lora(granite_dir, _GRANITE_TARGETS)
    for name, module in model.named_modules():
        if name.endswith(trained) and hasattr(module, "lora_b"):
            module.lora_b = mx.random.normal(module.lora_b.shape) * 0.1
    model.save_lora_adapters(str(tmp_path / "peft"), adapter_format="peft")
    assert any("shared_mlp.input_linear" in k for k in st_load_file(tmp_path / "peft" / PEFT_WEIGHTS_FILE))
    again, _ = load_model(Path(granite_dir))
    with open(tmp_path / "peft" / "adapter_config.json") as f:
        attach_and_bind_peft_adapter(again, str(tmp_path / "peft"), json.load(f))
    np.testing.assert_allclose(_mlx_logits(again), _mlx_logits(model), atol=2e-4)
    assert {m.lora_a.shape[1] for _, m in again.named_modules() if hasattr(m, "lora_a")} == {4}
    restored = dict(again.named_modules())
    convert_peft_dir_to_mlx(tmp_path / "peft", tmp_path / "native", json.loads(
        (Path(granite_dir) / "config.json").read_text(encoding="utf-8")))
    native = mx.load(str(tmp_path / "native" / MLX_WEIGHTS_FILE))
    for name, module in model.named_modules():
        if hasattr(module, "lora_a"):
            assert mx.array_equal(restored[name].lora_a, module.lora_a)
            assert mx.array_equal(native[name + ".lora_a"], module.lora_a)


def test_granite_peft_adapter_with_a_full_head_loads_for_vllm_metal(tmp_path, granite_dir):
    from unsloth_zoo.mlx.vllm_utils import _peft_dir
    base = transformers.GraniteMoeHybridForCausalLM.from_pretrained(granite_dir, dtype=torch.float32)
    peft.get_peft_model(base, peft.LoraConfig(
        r=4, target_modules=["q_proj", "input_linear"], modules_to_save=["lm_head"])).save_pretrained(tmp_path / "peft")
    path = _peft_dir(str(tmp_path / "peft"), load_model(Path(granite_dir))[0])
    weights = st_load_file(Path(path) / PEFT_WEIGHTS_FILE)
    assert "base_model.model.lm_head.weight" in weights
    assert "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight" in weights


def test_granite_dora_on_half_an_mlp_module_is_refused(tmp_path, granite_dir):
    model = _granite_lora(granite_dir, ["gate_proj"], use_dora=True)
    with pytest.raises(ValueError, match="only one of gate_proj and up_proj"):
        model.save_lora_adapters(str(tmp_path / "peft"), adapter_format="peft")


def test_peft_export_includes_lm_head_on_mirrored_layout(tmp_path, base_dir):
    peft_dir = str(tmp_path / "peft")
    wrapped, _ = _make_peft_adapter(
        base_dir, peft_dir, target_modules=["q_proj", "lm_head"],
        rank_pattern={"q_proj": 4},
    )
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx.utils import save_lora_adapters
    model, _ = FastMLXModel.from_pretrained(
        peft_dir, load_in_4bit=False, max_seq_length=64,
    )
    out = str(tmp_path / "exported")
    save_lora_adapters(model, out, adapter_format="peft")
    keys = set(st_load_file(os.path.join(out, PEFT_WEIGHTS_FILE)))
    assert any("lm_head.lora_A" in k for k in keys)
    exported_cfg_text = open(os.path.join(out, "adapter_config.json")).read()
    assert "rank_pattern" in exported_cfg_text
    assert "unsloth_mlx" not in exported_cfg_text  # no zoo-internal leaks
    base = transformers.LlamaForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    reexported = peft.PeftModel.from_pretrained(base, out)
    np.testing.assert_allclose(
        _peft_logits(reexported), _mlx_logits(model), atol=8e-3,
    )


@pytest.mark.parametrize("wrapper", ["fused", "dora_embedding"])
def test_peft_export_rejects_unsupported_wrapper(tmp_path, base_dir, wrapper):
    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(base_dir, peft_dir)
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx.utils import save_lora_adapters
    model, _ = FastMLXModel.from_pretrained(
        peft_dir, load_in_4bit=False, max_seq_length=64,
    )

    class _FusedWrap(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.lora_a, self.lora_b = inner.lora_a, inner.lora_b
            self.linear = inner.linear

    if wrapper == "fused":
        attn = model.model.layers[0].self_attn
        attn.q_proj = _FusedWrap(attn.q_proj)
        match = "_FusedWrap"
    else:
        from mlx_lm.tuner.dora import DoRAEmbedding
        model.model.embed_tokens = DoRAEmbedding.from_base(
            model.model.embed_tokens, r=4,
        )
        match = "DoRAEmbedding"
    with pytest.raises(ValueError, match=match):
        save_lora_adapters(model, str(tmp_path / "x"), adapter_format="peft")


def test_peft_export_rejects_mixed_dropout(tmp_path, base_dir):
    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(base_dir, peft_dir, lora_dropout=0.1)
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx.utils import save_lora_adapters
    model, _ = FastMLXModel.from_pretrained(
        peft_dir, load_in_4bit=False, max_seq_length=64,
    )
    modules = dict(model.named_modules())
    modules["model.layers.0.self_attn.q_proj"].dropout = nn.Dropout(p=0.4)
    with pytest.raises(ValueError, match="different lora_dropout"):
        save_lora_adapters(model, str(tmp_path / "x"), adapter_format="peft")


def test_dangling_symlink_destination_refused(tmp_path, base_dir):
    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(base_dir, peft_dir)
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "missing-target")
    for spelling in (str(link), str(link) + os.sep):
        with pytest.raises(ValueError, match="already exists"):
            convert_peft_dir_to_mlx(
                peft_dir, spelling, {"num_hidden_layers": LAYERS}
            )
    assert not (tmp_path / "missing-target").exists()


def test_exported_patterns_are_exact_anchored(tmp_path, base_dir):
    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(base_dir, peft_dir, rank_pattern={"q_proj": 4})
    mlx_dir, back = str(tmp_path / "m"), str(tmp_path / "b")
    convert_peft_dir_to_mlx(
        peft_dir, mlx_dir,
        json.load(open(os.path.join(base_dir, "config.json"))),
    )
    convert_mlx_dir_to_peft(mlx_dir, back)
    cfg = json.load(open(os.path.join(back, "adapter_config.json")))
    pattern = cfg["rank_pattern"]
    assert pattern and all(k.startswith("^") for k in pattern)
    key, rank = next(iter(sorted(pattern.items())))
    path = key[1:].replace("\\.", ".")
    assert _resolve_pattern({key: rank}, path) == rank
    assert _resolve_pattern({key: rank}, "prefix." + path) is None


def test_dora_import_roundtrip_and_training(tmp_path, base_dir):
    peft_dir = str(tmp_path / "peft")
    wrapped, cfg = _make_peft_adapter(base_dir, peft_dir, use_dora=True)
    with torch.no_grad():  # make magnitudes informative
        for n, prm in wrapped.named_parameters():
            if "lora_magnitude_vector" in n:
                prm.add_(torch.randn_like(prm) * 0.05)
    wrapped.save_pretrained(peft_dir, save_embedding_layers=False)

    from unsloth_zoo.mlx.loader import FastMLXModel
    model, _ = FastMLXModel.from_pretrained(
        peft_dir, load_in_4bit=False, max_seq_length=64,
    )
    np.testing.assert_allclose(_mlx_logits(model), _peft_logits(wrapped), atol=5e-3)

    q = dict(model.named_modules())["model.layers.0.self_attn.q_proj"]
    m_before = mx.array(q.m)
    base_before = mx.array(q.linear.weight)
    import mlx.optimizers as optim
    def loss_fn(m):
        logits = m(mx.array([IDS]))
        logits = logits.logits if hasattr(logits, "logits") else logits
        return nn.losses.cross_entropy(logits, mx.array([IDS[1:] + [2]])).mean()
    _, grads = nn.value_and_grad(model, loss_fn)(model)
    optim.AdamW(learning_rate=1e-2).update(model, grads)
    mx.eval(model.parameters())
    assert not mx.array_equal(q.m, m_before)  # magnitude trains
    assert mx.array_equal(q.linear.weight, base_before)  # fp base frozen

    from unsloth_zoo.mlx.utils import save_lora_adapters
    saved = str(tmp_path / "saved")
    save_lora_adapters(model, saved)
    stepped = _mlx_logits(model)
    model2, _ = FastMLXModel.from_pretrained(saved, load_in_4bit=False, max_seq_length=64)
    np.testing.assert_allclose(_mlx_logits(model2), stepped, atol=2e-4)

    exported = str(tmp_path / "exported")
    model2.save_lora_adapters(exported, adapter_format="peft")
    ecfg = json.load(open(os.path.join(exported, "adapter_config.json")))
    assert ecfg["use_dora"] is True
    keys = set(st_load_file(os.path.join(exported, PEFT_WEIGHTS_FILE)))
    # peft's canonical on-disk key has no .weight suffix.
    assert any(k.endswith(".lora_magnitude_vector") for k in keys)
    assert not any(".lora_magnitude_vector.weight" in k for k in keys)
    base = transformers.LlamaForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    reloaded = peft.PeftModel.from_pretrained(base, exported)
    np.testing.assert_allclose(_peft_logits(reloaded), stepped, atol=5e-3)


def test_dora_dropout_rejected():
    with pytest.raises(ValueError, match="different training-mode"):
        normalize_peft_adapter_config({
            "peft_type": "LORA", "r": 8, "use_dora": True, "lora_dropout": 0.1,
        })


def test_dora_rejects_partial_magnitudes(tmp_path, base_dir):
    peft2 = str(tmp_path / "p2")
    _make_peft_adapter(base_dir, peft2, use_dora=True)
    from safetensors.torch import save_file
    wpath = os.path.join(peft2, PEFT_WEIGHTS_FILE)
    tensors = st_load_file(wpath)
    drop = next(k for k in tensors if "lora_magnitude_vector" in k)
    tensors.pop(drop)
    save_file(tensors, wpath)
    with pytest.raises(ValueError, match="all-or-nothing|magnitude"):
        convert_peft_dir_to_mlx(
            peft2, str(tmp_path / "m"),
            json.load(open(os.path.join(base_dir, "config.json"))),
        )


def test_mixed_lora_dora_save_refused(tmp_path, base_dir):
    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(base_dir, peft_dir, use_dora=True)
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx.utils import save_lora_adapters
    from mlx_lm.tuner.lora import LoRALinear
    model, _ = FastMLXModel.from_pretrained(
        peft_dir, load_in_4bit=False, max_seq_length=64,
    )
    attn = model.model.layers[1].self_attn
    attn.k_proj = LoRALinear.from_base(attn.k_proj, r=4)
    from unsloth_zoo.mlx.utils import save_trainable_adapters
    for saver in (save_lora_adapters, save_trainable_adapters):
        with pytest.raises(ValueError, match="mixes plain-LoRA and DoRA"):
            saver(model, str(tmp_path / "x"))


def test_embedding_lora_is_refused(tmp_path, base_dir):
    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(
        base_dir, peft_dir, target_modules=["q_proj", "embed_tokens"],
        save_embedding_layers="auto",
    )
    assert any("lora_embedding_A" in k for k in st_load_file(
        os.path.join(peft_dir, PEFT_WEIGHTS_FILE)
    ))
    with pytest.raises(ValueError, match="does not support"):
        convert_peft_dir_to_mlx(
            peft_dir, str(tmp_path / "mlx"),
            json.load(open(os.path.join(base_dir, "config.json"))),
        )
    from unsloth_zoo.mlx.loader import FastMLXModel
    with pytest.raises(ValueError, match="does not support"):
        FastMLXModel.from_pretrained(
            peft_dir, load_in_4bit=False, max_seq_length=64,
        )


def test_full_state_modules_lifecycle(tmp_path, base_dir):
    def _mutate(pm):
        dict(pm.named_modules())["base_model.model.lm_head"].modules_to_save[
            "default"
        ].weight += 0.01
        pm.get_input_embeddings().weight += 0.02
    peft_dir = str(tmp_path / "peft")
    wrapped, _ = _make_peft_adapter(
        base_dir, peft_dir, modules_to_save=["lm_head"],
        save_embedding_layers=True, mutate=_mutate,
    )
    from unsloth_zoo.mlx.loader import FastMLXModel
    model, _ = FastMLXModel.from_pretrained(peft_dir, load_in_4bit=False, max_seq_length=64)
    assert model._unsloth_full_state_modules == {
        "lm_head": "modules_to_save", "model.embed_tokens": "embedding_auto",
    }
    mods = dict(model.named_modules())
    emb_live = mods["model.embed_tokens"].weight
    assert mx.array_equal(
        emb_live,
        mx.array(
            wrapped.get_input_embeddings().weight.detach().numpy()
        ).astype(emb_live.dtype),
    )
    np.testing.assert_allclose(_mlx_logits(model), _peft_logits(wrapped), atol=5e-3)
    from mlx.utils import tree_flatten
    trainable = dict(tree_flatten(model.trainable_parameters()))
    assert "lm_head.weight" in trainable
    assert "model.embed_tokens.weight" not in trainable

    import mlx.optimizers as optim
    lm_before = mx.array(mods["lm_head"].weight)
    emb_before = mx.array(mods["model.embed_tokens"].weight)
    def loss_fn(m):
        logits = m(mx.array([IDS]))
        logits = logits.logits if hasattr(logits, "logits") else logits
        return nn.losses.cross_entropy(logits, mx.array([IDS[1:] + [2]])).mean()
    _, grads = nn.value_and_grad(model, loss_fn)(model)
    optim.AdamW(learning_rate=1e-2).update(model, grads)
    mx.eval(model.parameters())
    assert not mx.array_equal(mods["lm_head"].weight, lm_before)
    assert mx.array_equal(mods["model.embed_tokens"].weight, emb_before)

    from unsloth_zoo.mlx.utils import save_lora_adapters
    mlx_dir = str(tmp_path / "mlx")
    save_lora_adapters(model, mlx_dir)
    cfg = json.load(open(os.path.join(mlx_dir, "adapter_config.json")))
    assert cfg["full_state_modules"] == model._unsloth_full_state_modules
    model2, _ = FastMLXModel.from_pretrained(mlx_dir, load_in_4bit=False, max_seq_length=64)
    mods2 = dict(model2.named_modules())
    assert mx.array_equal(mods2["lm_head"].weight, mods["lm_head"].weight)
    assert mx.array_equal(mods2["model.embed_tokens"].weight, emb_before)
    assert model2._unsloth_full_state_modules == model._unsloth_full_state_modules
    tr2 = dict(tree_flatten(model2.trainable_parameters()))
    assert "lm_head.weight" in tr2
    assert "model.embed_tokens.weight" not in tr2

    exported = str(tmp_path / "exported")
    save_lora_adapters(model2, exported, adapter_format="peft")
    ecfg = json.load(open(os.path.join(exported, "adapter_config.json")))
    assert ecfg["modules_to_save"] == ["lm_head"]
    base = transformers.LlamaForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    reloaded = peft.PeftModel.from_pretrained(base, exported, is_trainable=True)
    m2s_param = dict(reloaded.named_parameters())[
        "base_model.model.lm_head.modules_to_save.default.weight"
    ]
    assert m2s_param.requires_grad
    np.testing.assert_allclose(
        m2s_param.detach().numpy(),
        np.array(mods["lm_head"].weight.astype(mx.float32)), atol=0,
    )
    np.testing.assert_allclose(
        reloaded.get_input_embeddings().weight.detach().to(torch.float32).numpy(),
        np.array(emb_before.astype(mx.float32)), atol=0,
    )


def test_float16_import_trains_modules_to_save_in_float32(tmp_path, base_dir):
    """Adam's 1e-8 eps is 0 in float16, so one step on a float16 head or embedding made it nan."""
    def _mutate(pm):
        for name, param in pm.named_parameters():
            if "modules_to_save" in name:
                param += 0.01
    names = ["model.embed_tokens", "lm_head"]
    peft_dir = str(tmp_path / "peft")
    wrapped, _ = _make_peft_adapter(
        base_dir, peft_dir, modules_to_save=["embed_tokens", "lm_head", "model.norm"], mutate=_mutate,
    )
    from unsloth_zoo.mlx.loader import FastMLXModel
    model, _ = FastMLXModel.from_pretrained(
        peft_dir, load_in_4bit=False, max_seq_length=64, dtype="float16",
    )
    mods, saved = dict(model.named_modules()), dict(wrapped.named_parameters())
    assert mods["model.layers.0.self_attn.k_proj"].weight.dtype == mx.float16
    for name in names:
        assert mods[name].weight.dtype == mx.float32
        np.testing.assert_array_equal(
            np.array(mods[name].weight),
            saved[f"base_model.model.{name}.modules_to_save.default.weight"].detach().numpy(),
        )
    assert model.model(mx.array([IDS])).dtype == mx.float16
    np.testing.assert_allclose(_mlx_logits(model), _peft_logits(wrapped), atol=2e-2)

    import mlx.optimizers as optim
    def loss_fn(m):
        logits = m(mx.array([IDS]))
        logits = logits.logits if hasattr(logits, "logits") else logits
        return nn.losses.cross_entropy(logits, mx.array([IDS[1:] + [2]])).mean()
    before = {name: mx.array(mods[name].weight) for name in names}
    _, grads = nn.value_and_grad(model, loss_fn)(model)
    optim.AdamW(learning_rate=1e-3).update(model, grads)
    mx.eval(model.parameters())
    for name in names:
        assert mx.all(mx.isfinite(mods[name].weight)).item()
        assert not mx.array_equal(mods[name].weight, before[name])


def test_trainer_keeps_modules_to_save_norms_trainable(tmp_path, base_dir):
    from mlx.utils import tree_flatten
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx.trainer import MLXTrainer
    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(base_dir, peft_dir, modules_to_save=["model.norm"])
    model, _ = FastMLXModel.from_pretrained(peft_dir, load_in_4bit=False, max_seq_length=64)
    before = set(dict(tree_flatten(model.trainable_parameters())))
    assert "model.norm.weight" in before
    model.model.layers[0].input_layernorm.unfreeze()  # an accident: still frozen
    MLXTrainer._ensure_lora_frozen(model)
    assert set(dict(tree_flatten(model.trainable_parameters()))) == before


def test_preference_reference_for_modules_to_save_norms(tmp_path, base_dir):
    """A teacher needs the base, which a trained norm hides."""
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx.preference import build_reference_policy
    from unsloth_zoo.mlx.trainer import MLXTrainer

    def _mutate(pm):
        for name, param in pm.named_parameters():
            if "modules_to_save" in name:
                param += 0.01
    peft_dir, mlx_dir = str(tmp_path / "peft"), str(tmp_path / "mlx")
    _make_peft_adapter(base_dir, peft_dir, modules_to_save=["model.norm"], mutate=_mutate)
    model, _ = FastMLXModel.from_pretrained(peft_dir, load_in_4bit=False, max_seq_length=64)
    MLXTrainer._ensure_lora_frozen(model)

    def _reference(path=None, objective="GKD"):
        return build_reference_policy(
            model, reference_free=False, resume_provenance=None, ref_adapter_name=path, objective_name=objective,
        )[1]["kind"]
    assert _reference(objective="DPO") == _reference(objective="KTO") == "starting_adapter"
    with pytest.raises(ValueError, match=r"'model\.norm\.weight'.*save_pretrained\(path\)"):
        _reference()
    with pytest.raises(ValueError, match=r"holds a PEFT adapter.*save_pretrained\(path\)"):
        _reference(peft_dir)
    model.save_pretrained(mlx_dir)
    assert _reference(mlx_dir) == "reference_adapter"


def test_full_state_shape_mismatch_rejected(tmp_path, base_dir):
    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(
        base_dir, peft_dir, modules_to_save=["lm_head"],
        mutate=lambda pm: None,
    )
    wf = os.path.join(peft_dir, PEFT_WEIGHTS_FILE)
    tensors = st_load_file(wf)
    key = "base_model.model.lm_head.weight"
    tensors[key] = torch.cat([tensors[key], tensors[key][:4]], dim=0)
    from safetensors.torch import save_file as _st_save
    _st_save(tensors, wf)
    from unsloth_zoo.mlx.loader import FastMLXModel
    with pytest.raises(Exception, match="shape mismatch"):
        FastMLXModel.from_pretrained(peft_dir, load_in_4bit=False, max_seq_length=64)


def test_auto_saved_base_state_refused_off_embedding_and_head(tmp_path, base_dir):
    peft_dir = str(tmp_path / "peft")
    _make_peft_adapter(base_dir, peft_dir)
    wf = os.path.join(peft_dir, PEFT_WEIGHTS_FILE)
    tensors = st_load_file(wf)
    target = "model.layers.0.self_attn.q_proj"
    tensors[f"base_model.model.{target}.base_layer.weight"] = torch.zeros(
        HIDDEN, HIDDEN
    )
    from safetensors.torch import save_file as _st_save
    _st_save(tensors, wf)
    refused = pytest.raises(
        ValueError, match="not the input embedding or output head",
    )

    model, _ = load_model(Path(base_dir))
    before = np.array(dict(model.named_modules())[target].weight)
    cfg = json.load(open(os.path.join(peft_dir, "adapter_config.json")))
    with refused:
        attach_and_bind_peft_adapter(model, peft_dir, cfg)
    live = dict(model.named_modules())[target]
    assert np.array_equal(np.array(getattr(live, "linear", live).weight), before)

    mlx_dir = tmp_path / "mlx"
    with refused:
        convert_peft_dir_to_mlx(
            peft_dir, str(mlx_dir),
            json.load(open(os.path.join(base_dir, "config.json"))),
        )
    assert not mlx_dir.exists()


@pytest.mark.parametrize("path,accepted", [
    ("model.embed_tokens", True),
    ("lm_head", True),
    ("transformer.wte", True),                 # GPT-2 / MPT
    ("gpt_neox.embed_in", True),
    ("backbone.embeddings", True),             # Mamba
    ("model.transformer.ff_out", True),        # OLMo's root output head
    ("model.tok_embeddings", True),            # InternLM2
    ("model.layers.0.self_attn.q_proj", False),
    ("model.ngram.embedders.0", False),
    ("model.embed_tokens_per_layer", False),   # Gemma 4 auxiliary table
    ("model.layers.0.mlp.gate_proj", False),
    ("model.transformer.blocks.0.ff_out", False),
    ("model.layers.0.attention.output", False),
])
def test_grouping_admits_only_hugging_face_embedding_and_head_paths(path, accepted):
    from unsloth_zoo.mlx.peft_interop import group_peft_lora_pairs
    lora = "base_model.model.model.layers.0.self_attn.q_proj"
    _, full_state, rejected = group_peft_lora_pairs({
        f"{lora}.lora_A.weight": mx.zeros((8, HIDDEN)),
        f"{lora}.lora_B.weight": mx.zeros((HIDDEN, 8)),
        f"base_model.model.{path}.base_layer.weight": mx.zeros((VOCAB, HIDDEN)),
    }, {})
    assert (not rejected) is accepted
    assert (path in full_state) is accepted


def _peft_task_type(name):
    from peft import TaskType
    return getattr(TaskType, name)


@pytest.mark.parametrize("cfg_extra, refused", [
    ({"task_type": "CAUSAL_LM"}, False),
    ({"task_type": "causal_lm"}, False),
    ({}, False),
    ({"task_type": "SEQ_CLS"}, True),
    ({"task_type": "SEQ_2_SEQ_LM"}, True),
    ({"task_type": _peft_task_type("CAUSAL_LM")}, False),
])
def test_import_refuses_non_causal_task(cfg_extra, refused):
    from unsloth_zoo.mlx.peft_interop import normalize_peft_adapter_config
    cfg = {"peft_type": "LORA", "r": 4, "lora_alpha": 8,
           "target_modules": ["q_proj"], **cfg_extra}
    if refused:
        with pytest.raises(ValueError, match="CAUSAL_LM"):
            normalize_peft_adapter_config(cfg)
    else:
        normalize_peft_adapter_config(cfg)


def test_import_accepts_a_live_peft_config():
    # to_dict() returns peft's enum (str() "PeftType.LORA"); must still import.
    import peft
    from unsloth_zoo.mlx.peft_interop import normalize_peft_adapter_config
    cfg = peft.LoraConfig(
        task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=["q_proj"],
    ).to_dict()
    normalize_peft_adapter_config(cfg)
