# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import os
import tempfile

import pytest

# Skip before importing mlx.nn/utils so non-MLX collection does not error.
pytest.importorskip("mlx.core")
import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mu


@pytest.fixture(autouse=True)
def _require_real_metal():
    # Re-import: the shim may have swapped mlx.core in sys.modules.
    import mlx.core as _mx
    if not (getattr(_mx, "metal", None) and _mx.metal.is_available()
            and _mx.default_device() == _mx.gpu):
        pytest.skip("real Metal required; shim active or no GPU")


class _Attn(nn.Module):
    def __init__(s):
        super().__init__()
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(s, n, nn.Linear(32, 32, bias=False))


class _Core(nn.Module):
    def __init__(s, tied, emb):
        super().__init__()
        s._emb, s._tied = emb, tied
        s.model = nn.Module()
        setattr(s.model, emb, nn.Embedding(64, 32))
        lyr = nn.Module(); lyr.self_attn = _Attn(); s.model.layers = [lyr]
        if tied:
            s.args = type("A", (), {"tie_word_embeddings": True})()
        else:
            s.lm_head = nn.Linear(32, 64, bias=False)

    @property
    def layers(s):
        return s.model.layers

    def __call__(s, x):
        e = getattr(s.model, s._emb); h = e(x)
        return e.as_linear(h) if s._tied else s.lm_head(h)


def _tiny(tied=False, emb="embed_tokens"):
    return _Core(tied, emb)


def _peft(model, **kw):
    from unsloth_zoo.mlx.loader import FastMLXModel
    return FastMLXModel.get_peft_model(
        model, r=4, use_gradient_checkpointing="none", **kw)


def test_untied_cpt_partition_lr_key_and_save_reload():
    m = _tiny()
    _peft(m, target_modules=["q_proj", "embed_tokens", "lm_head"])
    trainable = set(dict(mu.tree_flatten(m.trainable_parameters())))
    assert "model.embed_tokens.weight" in trainable
    assert {"lm_head.lora_a", "lm_head.lora_b"} <= trainable
    assert "lm_head.weight" not in trainable
    assert m._unsloth_cpt_full_module_weight_keys == {"model.embed_tokens.weight"}
    from unsloth_zoo.mlx.loader import _mlx_save_lora_adapters  # noqa: E402
    d, d2 = tempfile.mkdtemp(), tempfile.mkdtemp()
    _mlx_save_lora_adapters(m, d)
    assert "model.embed_tokens.weight" in mx.load(os.path.join(d, "adapters.safetensors"))
    r = _tiny(); r.freeze(); r.model.embed_tokens.unfreeze(recurse=True)
    _mlx_save_lora_adapters(r, d2)
    assert "model.embed_tokens.weight" in mx.load(os.path.join(d2, "adapters.safetensors"))


def test_tied_trains_shared_matrix_and_rejects_lm_head():
    m = _tiny(tied=True)
    _peft(m, target_modules=["embed_tokens"], finetune_language_layers=False)
    assert m._unsloth_cpt_full_module_weight_keys == {"model.embed_tokens.weight"}
    m2 = _tiny(tied=True)
    _peft(m2, target_modules=["embed_tokens", "lm_head"], finetune_language_layers=False)
    assert m2._unsloth_cpt_full_module_weight_keys == {"model.embed_tokens.weight"}
    trn = set(dict(mu.tree_flatten(m2.trainable_parameters())))
    assert not any(k.startswith("lm_head") for k in trn)
    with pytest.raises(ValueError, match="tied"):
        _peft(_tiny(tied=True), target_modules=["lm_head"])


def test_set_valued_target_modules_are_not_silently_emptied():
    m = _tiny()
    _peft(m, target_modules={"q_proj", "embed_tokens"})
    assert m._unsloth_cpt_full_module_weight_keys == {"model.embed_tokens.weight"}
    ms = _tiny()
    _peft(ms, target_modules=["q_proj"], modules_to_save="embed_tokens")
    assert ms._unsloth_cpt_full_module_weight_keys == {"model.embed_tokens.weight"}


def test_all_linear_sentinel_accepts_set_form():
    m = _tiny()
    _peft(m, target_modules={"all-linear"})
    trn = set(dict(mu.tree_flatten(m.trainable_parameters())))
    assert any(k.endswith("q_proj.lora_a") for k in trn)


def test_all_linear_expands_inside_a_mixed_cpt_target_list():
    # A literal all-linear in CPT lists matches nothing and silences the no-target guard.
    m = _tiny()
    _peft(m, target_modules=["all-linear", "embed_tokens"])
    trn = set(dict(mu.tree_flatten(m.trainable_parameters())))
    assert "model.embed_tokens.weight" in trn
    for leaf in ("q_proj", "k_proj", "v_proj", "o_proj"):
        assert any(k.endswith(f"{leaf}.lora_a") for k in trn), leaf
    assert m._unsloth_cpt_full_module_weight_keys == {"model.embed_tokens.weight"}

    h = _tiny()
    _peft(h, target_modules=["all-linear", "lm_head"])
    trn = set(dict(mu.tree_flatten(h.trainable_parameters())))
    assert {"lm_head.lora_a", "lm_head.lora_b"} <= trn
    assert any(k.endswith("q_proj.lora_a") for k in trn)

    s = _tiny()
    _peft(s, target_modules={"all-linear", "embed_tokens", "lm_head"})
    trn = set(dict(mu.tree_flatten(s.trainable_parameters())))
    assert {"lm_head.lora_a", "model.embed_tokens.weight"} <= trn
    assert any(k.endswith("v_proj.lora_a") for k in trn)


def test_full_module_only_checkpoint_reloads_without_unfreezing_the_base():
    # mlx-lm load_adapters never freezes, so a pathless reload must selectively freeze the base.
    import json

    from unsloth_zoo.mlx.loader import (
        _is_partial_mlx_checkpoint,
        _load_pathless_mlx_adapter,
        _mlx_save_lora_adapters,
        _normalize_mlx_lora_module_paths,
    )

    m = _tiny()
    _peft(m, target_modules=["embed_tokens"])
    assert set(dict(mu.tree_flatten(m.trainable_parameters()))) == {
        "model.embed_tokens.weight"}
    d = tempfile.mkdtemp()
    _mlx_save_lora_adapters(m, d)
    weights = os.path.join(d, "adapters.safetensors")
    assert sorted(mx.load(weights)) == ["model.embed_tokens.weight"]
    with open(os.path.join(d, "adapter_config.json")) as fh:
        cfg = json.load(fh)
    assert cfg["fine_tune_type"] == "full"
    assert not _normalize_mlx_lora_module_paths(
        cfg.get("unsloth_mlx_lora_module_paths"))

    r = _load_pathless_mlx_adapter(_tiny(), d, weights, cfg, False)
    assert set(dict(mu.tree_flatten(r.trainable_parameters()))) == {
        "model.embed_tokens.weight"}
    assert getattr(r, "_unsloth_cpt_full_module_weight_keys", set()) == {
        "model.embed_tokens.weight"}
    assert mx.array_equal(r.model.embed_tokens.weight, m.model.embed_tokens.weight)

    hm = _tiny()
    _peft(hm, target_modules=[], modules_to_save=["lm_head"])
    hd = tempfile.mkdtemp()
    _mlx_save_lora_adapters(hm, hd)
    hw = os.path.join(hd, "adapters.safetensors")
    with open(os.path.join(hd, "adapter_config.json")) as fh:
        hcfg = json.load(fh)
    hr = _load_pathless_mlx_adapter(_tiny(), hd, hw, hcfg, False)
    assert set(dict(mu.tree_flatten(hr.trainable_parameters()))) == {
        "lm_head.weight"}
    assert getattr(hr, "_unsloth_cpt_full_module_weight_keys", set()) == {
        "lm_head.weight"}

    fd = tempfile.mkdtemp()
    whole = _tiny()
    mx.save_safetensors(
        os.path.join(fd, "adapters.safetensors"),
        dict(mu.tree_flatten(whole.parameters())),
    )
    assert not _is_partial_mlx_checkpoint(
        _tiny(), os.path.join(fd, "adapters.safetensors"))
    ff = _load_pathless_mlx_adapter(_tiny(), d, weights, cfg, True)
    assert len(dict(mu.tree_flatten(ff.trainable_parameters()))) == len(
        dict(mu.tree_flatten(ff.parameters())))


def test_set_target_modules_respects_finetune_filters():
    m = _tiny()
    _peft(m, target_modules={"q_proj", "embed_tokens"},
          finetune_attention_modules=False)
    trn = set(dict(mu.tree_flatten(m.trainable_parameters())))
    assert "model.embed_tokens.weight" in trn
    assert not any("q_proj.lora" in k for k in trn)


class _AltHead(nn.Module):

    def __init__(s):
        super().__init__()
        s.model = nn.Module()
        s.model.embed_tokens = nn.Embedding(64, 32)
        lyr = nn.Module(); lyr.self_attn = _Attn(); s.model.layers = [lyr]
        s.embed_out = nn.Linear(32, 64, bias=False)

    @property
    def layers(s):
        return s.model.layers

    def __call__(s, x):
        return s.embed_out(s.model.embed_tokens(x))


def test_unusable_lm_head_keeps_the_other_lora_targets():
    m = _tiny(tied=True)
    with pytest.warns(UserWarning, match="tied"):
        _peft(m, target_modules=["q_proj", "lm_head"])
    trn = set(dict(mu.tree_flatten(m.trainable_parameters())))
    assert any(k.endswith("q_proj.lora_a") for k in trn)
    assert not any(k.startswith("lm_head") for k in trn)

    alt = _AltHead()
    with pytest.warns(UserWarning, match="output head could not be resolved"):
        _peft(alt, target_modules=["q_proj", "lm_head"])
    assert any(k.endswith("q_proj.lora_a")
               for k in dict(mu.tree_flatten(alt.trainable_parameters())))


class _WrappedHead(nn.Module):

    def __init__(s, d=32, v=64):
        super().__init__()
        s.ln = nn.LayerNorm(d); s.linear = nn.Linear(d, v, bias=False)

    def __call__(s, x):
        return s.linear(s.ln(x))


def test_lm_head_wrapper_mlx_lm_cannot_lora_is_dropped_not_fatal():
    m = _tiny(); m.lm_head = _WrappedHead()
    with pytest.warns(UserWarning, match="cannot wrap as a LoRA layer"):
        _peft(m, target_modules=["q_proj", "lm_head"])
    assert any(k.endswith("q_proj.lora_a")
               for k in dict(mu.tree_flatten(m.trainable_parameters())))

    full = _tiny(); full.lm_head = _WrappedHead()
    _peft(full, target_modules=["q_proj"], modules_to_save=["lm_head"])
    trn = set(dict(mu.tree_flatten(full.trainable_parameters())))
    assert "lm_head.linear.weight" in trn


def test_wrapper_head_records_its_real_weight_keys_for_the_scoped_lr():
    # A wrapper head owns no .weight, so scoped LR needs its real weight keys.
    m = _tiny(); m.lm_head = _WrappedHead()
    _peft(m, target_modules=["q_proj"], modules_to_save=["lm_head"])
    keys = m._unsloth_cpt_full_module_weight_keys
    assert keys == {"lm_head.ln.weight", "lm_head.linear.weight"}
    trainable = set(dict(mu.tree_flatten(m.trainable_parameters())))
    assert keys <= trainable
    plain = _tiny()
    _peft(plain, target_modules=["q_proj", "embed_tokens"],
          modules_to_save=["lm_head"])
    assert plain._unsloth_cpt_full_module_weight_keys == {
        "model.embed_tokens.weight", "lm_head.weight",
    }


def test_quantized_child_of_a_wrapper_head_is_rejected():
    # A wrapper head carries scales on a descendant, which a leaf-only check misses.
    m = _tiny(); m.lm_head = _WrappedHead()
    m.lm_head.linear = nn.QuantizedLinear.from_linear(
        m.lm_head.linear, group_size=32, bits=4)
    with pytest.raises(ValueError, match=r"quantized module at 'lm_head\.linear'"):
        _peft(m, target_modules=["q_proj"], modules_to_save=["lm_head"])
    e = _tiny()
    e.model.embed_tokens = nn.QuantizedEmbedding.from_embedding(
        e.model.embed_tokens, group_size=32, bits=4)
    with pytest.raises(
        ValueError, match=r"quantized module at 'model\.embed_tokens'",
    ):
        _peft(e, target_modules=["q_proj", "embed_tokens"])


def test_unusable_lm_head_still_raises_when_nothing_else_trains():
    # Dropping lm_head must never leave an empty selection for auto-discovery.
    with pytest.raises(ValueError, match="tied"):
        _peft(_tiny(tied=True), target_modules=["lm_head"])
    with pytest.raises(ValueError, match="output head could not be resolved"):
        _peft(_AltHead(), target_modules=["lm_head"])
    with pytest.raises(ValueError, match="tied"):
        _peft(_tiny(tied=True), target_modules=["q_proj"],
              modules_to_save=["lm_head"])


class _VlmCore(nn.Module):

    def __init__(s):
        super().__init__()
        s.language_model = _Core(False, "embed_tokens")
        s._is_vlm_model = True

    @property
    def layers(s):
        return s.language_model.layers

    def __call__(s, x):
        return s.language_model(x)


def test_root_lm_head_lora_is_attached_outside_the_layer_walk():
    head_only = _tiny()
    _peft(head_only, target_modules=["lm_head"])
    assert {"lm_head.lora_a", "lm_head.lora_b"} <= set(
        dict(mu.tree_flatten(head_only.trainable_parameters())))

    mixed = _tiny()
    _peft(mixed, target_modules=["q_proj", "lm_head"])
    trn = set(dict(mu.tree_flatten(mixed.trainable_parameters())))
    assert {"lm_head.lora_a", "lm_head.lora_b"} <= trn
    assert any(k.endswith("q_proj.lora_a") for k in trn)

    cpt = _tiny()
    _peft(cpt, target_modules=["embed_tokens", "lm_head"])
    trn = set(dict(mu.tree_flatten(cpt.trainable_parameters())))
    assert {"lm_head.lora_a", "lm_head.lora_b",
            "model.embed_tokens.weight"} <= trn

    vlm = _VlmCore()
    _peft(vlm, target_modules=["q_proj", "lm_head"],
          finetune_vision_layers=False, train_projector=False)
    trn = set(dict(mu.tree_flatten(vlm.trainable_parameters())))
    assert {"language_model.lm_head.lora_a",
            "language_model.lm_head.lora_b"} <= trn


def test_reloaded_cpt_adapter_rebuilds_the_scoped_lr_keys():
    import json

    from unsloth_zoo.mlx.loader import (
        _apply_lora_at_paths,
        _mlx_save_lora_adapters,
        _unfreeze_saved_mlx_non_adapter_parameters,
    )

    m = _tiny(emb="tok_embeddings")
    _peft(m, target_modules=["q_proj", "embed_tokens"])
    assert m._unsloth_cpt_full_module_weight_keys == {
        "model.tok_embeddings.weight"}
    d = tempfile.mkdtemp()
    _mlx_save_lora_adapters(m, d)
    weights = os.path.join(d, "adapters.safetensors")
    with open(os.path.join(d, "adapter_config.json")) as fh:
        cfg = json.load(fh)

    r = _tiny(emb="tok_embeddings")
    r.freeze()
    _apply_lora_at_paths(r, cfg.get("unsloth_mlx_lora_module_paths"), cfg,
                         adapter_weights_file=weights)
    r.load_weights(weights, strict=False)
    _unfreeze_saved_mlx_non_adapter_parameters(r, weights)
    assert "model.tok_embeddings.weight" in set(
        dict(mu.tree_flatten(r.trainable_parameters())))
    assert getattr(r, "_unsloth_cpt_full_module_weight_keys", set()) == {
        "model.tok_embeddings.weight"}


def test_float16_full_modules_train_in_float32():
    import mlx.optimizers as optim

    m = _tiny()
    m.apply(lambda p: p.astype(mx.float16))
    _peft(m, target_modules=["q_proj", "embed_tokens"], modules_to_save=["lm_head"])
    weights = lambda: (m.model.embed_tokens.weight, m.lm_head.weight)
    assert {w.dtype for w in weights()} == {mx.float32}
    ids = mx.array([[1, 2, 3, 4]])  # most embedding rows get a zero gradient
    assert m.model.embed_tokens(ids).dtype == mx.float16  # decoder stays float16, as on CUDA
    grads = nn.value_and_grad(m, lambda m: nn.losses.cross_entropy(m(ids), ids, reduction="mean"))(m)[1]
    optim.AdamW(learning_rate=1e-3).update(m, grads)
    mx.eval(m.parameters())
    assert not any(mx.isnan(w).any().item() for w in weights())
    d = tempfile.mkdtemp()
    from unsloth_zoo.mlx.utils import save_merged_model
    save_merged_model(m, type("Tok", (), {"save_pretrained": lambda self, d: None})(), d)
    saved = mx.load(os.path.join(d, "model.safetensors"))
    assert saved["model.embed_tokens.weight"].dtype == mx.float16
    assert saved["lm_head.weight"].dtype == mx.float16
    assert {w.dtype for w in weights()} == {mx.float32}


@pytest.mark.parametrize("saved", [mx.float32, mx.float16])
def test_reloaded_float16_cpt_embedding_trains_in_float32_and_outputs_float16(saved):
    # float16 = an adapter saved before float32 masters, which would nan on the next step.
    from unsloth_zoo.mlx.loader import _unfreeze_saved_mlx_non_adapter_parameters

    d = tempfile.mkdtemp()
    weights = os.path.join(d, "adapters.safetensors")
    r = _tiny()
    r.apply(lambda p: p.astype(mx.float16))
    mx.save_safetensors(weights, {"model.embed_tokens.weight": r.model.embed_tokens.weight.astype(saved)})
    r.freeze()
    r.load_weights(weights, strict=False)
    _unfreeze_saved_mlx_non_adapter_parameters(r, weights)
    assert r.model.embed_tokens.weight.dtype == mx.float32
    assert r.model.embed_tokens(mx.array([[1, 2]])).dtype == mx.float16


def test_float16_tied_cpt_embedding_keeps_its_exact_type_for_head_resolution():
    # Head lookups match exact types; a subclass would make the tied head "unknown".
    from unsloth_zoo.mlx.utils import describe_output_head

    m = _tiny(tied=True)
    m.apply(lambda p: p.astype(mx.float16))
    before = describe_output_head(m)
    _peft(m, target_modules=["embed_tokens"], finetune_language_layers=False)
    assert type(m.model.embed_tokens) is nn.Embedding
    after = describe_output_head(m)
    assert (after.status, after.raw) == (before.status, before.raw) == ("tied", True)
    assert m.model.embed_tokens(mx.array([[1, 2]])).dtype == mx.float16
    assert nn.Embedding(4, 2)(mx.array([1])).dtype == mx.float32
