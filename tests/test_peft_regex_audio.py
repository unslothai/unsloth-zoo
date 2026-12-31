# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import re
import pytest
import torch
import torch.nn as nn

from unsloth_zoo.peft_utils import get_peft_regex


def _add(root: nn.Module, path: str, leaf_module: nn.Module):
    *mids, leaf = path.split(".")
    cur = root
    for m in mids:
        if not hasattr(cur, m):
            setattr(cur, m, nn.Module())
        cur = getattr(cur, m)
    setattr(cur, leaf, leaf_module)


class FakeModel(nn.Module):
    def __init__(self, linear_paths, other_paths=(), name="fake", model_type="fake"):
        super().__init__()
        self.model = nn.Module()
        for p in linear_paths:
            _add(self.model, p, nn.Linear(8, 8, bias=False))
        for p, kind in other_paths:
            _add(self.model, p, kind())
        class _Cfg:
            pass
        cfg = _Cfg()
        cfg._name_or_path = name
        cfg.model_type = model_type
        self.config = cfg


def linear_names(model):
    return [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]


def matched(regex, names):
    return {n for n in names if re.fullmatch(regex, n)}


def leaf(name):
    # Strip only a trailing .linear wrapper suffix, never a leaf like linear_start.
    if name.endswith(".linear"):
        name = name[: -len(".linear")]
    return name.rsplit(".", 1)[-1]


def _text_stack(prefix, n=2, heads=("q_proj", "k_proj", "v_proj", "o_proj"),
                mlp=("gate_proj", "up_proj", "down_proj")):
    out = []
    for i in range(n):
        out += [f"{prefix}.{i}.self_attn.{h}" for h in heads]
        out += [f"{prefix}.{i}.mlp.{m}" for m in mlp]
    return out


LLAMA      = _text_stack("language_model.layers") + ["lm_head"]
QWEN3      = _text_stack("language_model.layers") + ["lm_head"]
QWEN2_VL   = (_text_stack("language_model.layers")
              + [f"visual.blocks.{i}.attn.{p}" for i in range(2) for p in ("qkv", "proj")]
              + [f"visual.blocks.{i}.mlp.{p}" for i in range(2) for p in ("fc1", "fc2")]
              + ["visual.merger.mlp.0", "visual.merger.mlp.2"])
LLAVA      = (_text_stack("language_model.layers")
              + [f"vision_tower.vision_model.encoder.layers.{i}.self_attn.{p}"
                 for i in range(2) for p in ("q_proj", "k_proj", "v_proj", "out_proj")]
              + ["multi_modal_projector.linear_1", "multi_modal_projector.linear_2"])
GEMMA3_VL  = (_text_stack("language_model.layers")
              + [f"vision_tower.vision_model.encoder.layers.{i}.self_attn.{p}"
                 for i in range(2) for p in ("q_proj", "k_proj", "v_proj", "out_proj")]
              + [f"vision_tower.vision_model.encoder.layers.{i}.mlp.{p}"
                 for i in range(2) for p in ("fc1", "fc2")]
              + ["multi_modal_projector.mm_input_projection"])
# Must stay byte-identical when the audio flag is off.
QWEN2_AUDIO = (_text_stack("language_model.layers")
               + [f"audio_tower.layers.{i}.self_attn.{p}"
                  for i in range(2) for p in ("q_proj", "k_proj", "v_proj", "out_proj")]
               + [f"audio_tower.layers.{i}.fc1" for i in range(2)]
               + [f"audio_tower.layers.{i}.fc2" for i in range(2)]
               + ["multi_modal_projector.linear"])
# audio_model.encoder is a decoy without an audio_tower segment, to prove the anchor.
WHISPER     = (_text_stack("language_model.layers")
               + [f"audio_model.encoder.layers.{i}.self_attn.{p}"
                  for i in range(2) for p in ("q_proj", "k_proj", "v_proj", "out_proj")])

NON_GEMMA_ARCHS = {
    "llama": LLAMA, "qwen3": QWEN3, "qwen2_vl": QWEN2_VL,
    "llava": LLAVA, "gemma3_vl": GEMMA3_VL,
}
AUDIO_ARCHS = {"qwen2_audio": QWEN2_AUDIO, "whisper": WHISPER}

FLAG_COMBOS = [
    dict(finetune_vision_layers=True,  finetune_language_layers=True,  finetune_attention_modules=True,  finetune_mlp_modules=True),
    dict(finetune_vision_layers=False, finetune_language_layers=True,  finetune_attention_modules=True,  finetune_mlp_modules=True),
    dict(finetune_vision_layers=True,  finetune_language_layers=False, finetune_attention_modules=True,  finetune_mlp_modules=True),
    dict(finetune_vision_layers=True,  finetune_language_layers=True,  finetune_attention_modules=True,  finetune_mlp_modules=False),
    dict(finetune_vision_layers=True,  finetune_language_layers=True,  finetune_attention_modules=False, finetune_mlp_modules=True),
]


def _gemma3n():
    lin = _text_stack("language_model.layers")
    conf = []
    others = []
    for i in range(2):
        b = f"audio_tower.conformer.{i}"
        conf += [f"{b}.attention.attn.{p}" for p in ("q_proj", "k_proj", "v_proj")]
        conf += [f"{b}.attention.attn.relative_position_embedding.pos_proj"]
        conf += [f"{b}.attention.post"]
        conf += [f"{b}.ffw_layer_start.ffw_layer_1", f"{b}.ffw_layer_start.ffw_layer_2"]
        conf += [f"{b}.ffw_layer_end.ffw_layer_1",   f"{b}.ffw_layer_end.ffw_layer_2"]
        conf += [f"{b}.lconv1d.linear_start", f"{b}.lconv1d.linear_end"]
        others += [(f"{b}.lconv1d.depthwise_conv1d", lambda: nn.Conv1d(8, 8, 3)),
                   (f"{b}.lconv1d.conv_norm", lambda: nn.LayerNorm(8)),
                   (f"{b}.attention.post_norm", lambda: nn.LayerNorm(8))]
    conf += ["audio_tower.subsample_conv_projection.input_proj_linear"]
    others += [("audio_tower.subsample_conv_projection.conv_0.conv", lambda: nn.Conv2d(1, 8, 3)),
               ("embed_audio.hard_embedding_norm", lambda: nn.LayerNorm(8)),
               ("embed_vision.soft_embedding_norm", lambda: nn.LayerNorm(8))]
    lin += [f"audio_model.encoder.layers.{i}.self_attn.q_proj" for i in range(2)]
    lin += conf + ["embed_audio.embedding_projection", "embed_vision.embedding_projection"]
    return FakeModel(lin, others, name="unsloth/gemma-3n-E4B-it", model_type="gemma3n")


def _gemma4(size="E2B"):
    lin = _text_stack("language_model.layers")
    others = []
    for i in range(2):
        b = f"vision_tower.encoder.layers.{i}"
        lin += [f"{b}.self_attn.{p}.linear" for p in ("q_proj", "k_proj", "v_proj", "o_proj")]
        lin += [f"{b}.mlp.{p}.linear" for p in ("gate_proj", "up_proj", "down_proj")]
    lin += ["vision_tower.patch_embedder.input_proj"]
    for i in range(2):
        b = f"audio_tower.layers.{i}"
        lin += [f"{b}.feed_forward1.ffw_layer_1.linear", f"{b}.feed_forward1.ffw_layer_2.linear"]
        lin += [f"{b}.feed_forward2.ffw_layer_1.linear", f"{b}.feed_forward2.ffw_layer_2.linear"]
        lin += [f"{b}.attention.attn.q_proj.linear", f"{b}.attention.attn.k_proj.linear",
                f"{b}.attention.attn.v_proj.linear", f"{b}.attention.attn.relative_k_proj.linear"]
        lin += [f"{b}.attention.post.linear", f"{b}.lconv1d.linear_start.linear",
                f"{b}.lconv1d.linear_end.linear"]
        others += [(f"{b}.lconv1d.depthwise_conv1d", lambda: nn.Conv1d(8, 8, 3)),
                   (f"{b}.attention.norm_post_attn", lambda: nn.LayerNorm(8))]
    lin += ["audio_tower.subsample_conv_projection.input_proj_linear",
            "audio_tower.output_proj"]
    lin += ["embed_audio.embedding_projection"]
    if size == "12B":
        # Loaded module names; checkpoints say vision_embedder.patch_dense / embed_vision.embedding_projection.
        lin += ["embed_vision.patch_dense", "embed_vision.multimodal_embedder.embedding_projection"]
    else:
        lin += ["embed_vision.embedding_projection"]
    return FakeModel(lin, others, name=f"unsloth/gemma-4-{size}-it", model_type="gemma4")


@pytest.mark.parametrize("arch_name", list(NON_GEMMA_ARCHS) + list(AUDIO_ARCHS))
@pytest.mark.parametrize("flags", FLAG_COMBOS)
def test_audio_flag_off_is_inert(arch_name, flags):
    names_map = {**NON_GEMMA_ARCHS, **AUDIO_ARCHS}
    model = FakeModel(names_map[arch_name])
    ns = linear_names(model)
    r_absent = get_peft_regex(model, **flags)
    r_off    = get_peft_regex(model, **flags, finetune_audio_layers=False)
    assert r_absent == r_off, "audio=False must equal omitting the kwarg"
    assert "audio_tower" not in r_off, "audio branch leaked with flag off"
    assert matched(r_off, ns) == matched(r_absent, ns)


@pytest.mark.parametrize("arch_name", list(NON_GEMMA_ARCHS))
@pytest.mark.parametrize("flags", FLAG_COMBOS)
def test_audio_flag_additive_for_non_audio_archs(arch_name, flags):
    model = FakeModel(NON_GEMMA_ARCHS[arch_name])
    r_off = get_peft_regex(model, **flags, finetune_audio_layers=False)
    r_on  = get_peft_regex(model, **flags, finetune_audio_layers=True)
    assert r_off == r_on


def test_qwen2audio_off_no_leak_and_no_qwen_specific_leaves():
    # The audio branch is built only for Gemma 4 and Gemma 3N, by model_type and architectures.
    model = FakeModel(QWEN2_AUDIO, model_type="qwen2_audio")
    ns = linear_names(model)
    off = matched(get_peft_regex(model, finetune_audio_layers=False), ns)
    on  = matched(get_peft_regex(model, finetune_audio_layers=True), ns)
    assert not any("audio_tower" in n for n in off)
    assert off == on, "non-Gemma audio model must be unaffected by finetune_audio_layers"
    on_leaves = {leaf(n) for n in on if "audio_tower" in n}
    assert not ({"out_proj", "fc1", "fc2"} & on_leaves), \
        f"unexpectedly targeted Qwen-specific audio leaves: {on_leaves}"


def test_audio_branch_keys_on_audio_tower_anchor():
    model = _gemma3n()
    ns = linear_names(model)
    on = matched(get_peft_regex(model, finetune_vision_layers=False,
                                finetune_language_layers=True,
                                finetune_audio_layers=True), ns)
    assert any(".language_model." in n for n in on)
    assert any(".audio_tower." in n for n in on)
    assert not any("audio_model" in n for n in on), \
        f"audio branch leaked into a non-audio_tower encoder: {[n for n in on if 'audio_model' in n]}"


@pytest.mark.parametrize("builder,name", [(_gemma3n, "gemma3n"),
                                          (lambda: _gemma4("E2B"), "gemma4_e2b"),
                                          (lambda: _gemma4("12B"), "gemma4_12b")])
def test_gemma_audio_attaches(builder, name):
    model = builder()
    ns = linear_names(model)

    off = matched(get_peft_regex(model, finetune_vision_layers=False,
                                 finetune_language_layers=True,
                                 finetune_audio_layers=False), ns)
    assert not any(".audio_tower." in n or n.endswith("embed_audio.embedding_projection") for n in off)

    on = matched(get_peft_regex(model, finetune_vision_layers=False,
                                finetune_language_layers=True,
                                finetune_audio_layers=True), ns)
    audio_hits = {n for n in on if ".audio_tower." in n}
    assert audio_hits, f"{name}: audio_tower got 0 LoRA targets"
    assert any(n.endswith("embed_audio.embedding_projection") for n in on), f"{name}: projector missed"

    leaves = {leaf(n) for n in audio_hits}
    assert {"ffw_layer_1", "ffw_layer_2"} <= leaves
    assert {"linear_start", "linear_end"} <= leaves
    assert "post" in leaves
    assert {"q_proj", "k_proj", "v_proj"} <= leaves

    assert not any(n.endswith("depthwise_conv1d") for n in on)
    assert not any(n.endswith(".conv") or n.endswith("_norm") or n.endswith(".norm") for n in on)

    assert {n for n in off if ".language_model." in n} == {n for n in on if ".language_model." in n}


@pytest.mark.parametrize("builder", [_gemma3n, lambda: _gemma4("E2B"), lambda: _gemma4("12B")])
def test_vision_flag_attaches_vision_projector(builder):
    model = builder()
    ns = linear_names(model)
    on = matched(get_peft_regex(model, finetune_vision_layers=True,
                                finetune_language_layers=True,
                                finetune_audio_layers=False), ns)
    vision_embedder = [n for n in ns if ".embed_vision." in n]
    assert vision_embedder and set(vision_embedder) <= on


GEMMA4_12B_VISION = {"model.embed_vision.patch_dense", "model.embed_vision.multimodal_embedder.embedding_projection"}


@pytest.fixture(scope="module")
def gemma4_12b():
    """Transformers' own class without weights: a renamed module must fail here, not go untrained."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma4UnifiedForConditionalGeneration"):
        pytest.skip("this transformers has no Gemma 4 12B")
    config = transformers.Gemma4UnifiedConfig(vision_config=transformers.Gemma4UnifiedVisionConfig())
    text = config.text_config
    text.num_hidden_layers = 2
    text.layer_types = ["sliding_attention", "full_attention"]
    with torch.device("meta"):
        return transformers.Gemma4UnifiedForConditionalGeneration(config)


@pytest.mark.parametrize("flags,expected", [
    (dict(), GEMMA4_12B_VISION),
    (dict(finetune_language_layers=False), GEMMA4_12B_VISION),
    (dict(finetune_vision_layers=False), set()),
    (dict(finetune_mlp_modules=False), set()),
    (dict(target_modules=["q_proj", "patch_dense"]), {"model.embed_vision.patch_dense"}),
])
def test_gemma4_12b_vision_flag_trains_its_vision_part(gemma4_12b, flags, expected):
    # This model has no vision tower: these two Linears are all of its vision part.
    ns = linear_names(gemma4_12b)
    assert {n for n in ns if "vision" in n} == GEMMA4_12B_VISION
    on = matched(get_peft_regex(gemma4_12b, **flags), ns)
    assert {n for n in on if "vision" in n} == expected
    assert any(".language_model." in n for n in on) is flags.get("finetune_language_layers", True)


def test_audio_only_does_not_match_language():
    model = _gemma3n()
    ns = linear_names(model)
    on = matched(get_peft_regex(model, finetune_vision_layers=False,
                                finetune_language_layers=False,
                                finetune_audio_layers=True), ns)
    assert on, "audio-only should still match audio modules"
    assert not any(".language_model." in n for n in on), "audio-only leaked into language stack"


def test_vision_only_no_language_does_not_touch_language():
    model = _gemma3n()
    ns = linear_names(model)
    on = matched(get_peft_regex(model, finetune_vision_layers=True,
                                finetune_language_layers=False,
                                finetune_audio_layers=False), ns)
    assert any(n.endswith("embed_vision.embedding_projection") for n in on)
    assert not any(".language_model." in n for n in on), \
        f"vision-only leaked into the language stack: {[n for n in on if '.language_model.' in n]}"


def test_audio_respects_explicit_target_modules():
    model = _gemma3n()
    ns = linear_names(model)
    on = matched(get_peft_regex(model, finetune_vision_layers=False,
                                finetune_language_layers=True,
                                finetune_audio_layers=True,
                                target_modules=["q_proj", "v_proj"]), ns)
    at = {leaf(n) for n in on if ".audio_tower." in n}
    assert {"q_proj", "v_proj"} <= at
    assert "k_proj" not in at and "ffw_layer_1" not in at and "post" not in at, \
        f"explicit target_modules not respected by audio branch: {at}"
    assert not any(n.endswith("embed_audio.embedding_projection") for n in on)


def all_module_names(model):
    return [n for n, m in model.named_modules()]


@pytest.mark.parametrize("builder,name", [(lambda: _gemma4("E2B"), "gemma4_e2b"),
                                          (lambda: _gemma4("12B"), "gemma4_12b")])
def test_gemma4_audio_matches_inner_linear_not_wrapper(builder, name):
    # PEFT scans all modules, so match only the inner .linear of Gemma4ClippableLinear.
    model = builder()
    r = get_peft_regex(model, finetune_vision_layers=True, finetune_language_layers=True,
                       finetune_audio_layers=True)
    lin = set(linear_names(model))
    def _ours(n):
        return ".audio_tower." in n or "embed_audio" in n or "embed_vision" in n
    bad = [n for n in all_module_names(model) if _ours(n) and n not in lin and re.fullmatch(r, n)]
    assert not bad, f"{name}: regex matched non-Linear audio/embedder modules (wrappers?): {bad[:6]}"
    inner = [n for n in lin if ".audio_tower." in n and n.endswith(".linear")]
    assert inner and all(re.fullmatch(r, n) for n in inner), f"{name}: inner audio Linears not matched"
    bare = [n for n in lin if ".audio_tower." in n and not n.endswith(".linear")]
    assert bare and all(re.fullmatch(r, n) for n in bare), f"{name}: bare audio Linears not matched"


def test_explicit_leaf_matches_full_segment_not_prefix():
    # The .*? before a leaf must stop at a dot, so k_proj never matches relative_k_proj.
    model = _gemma4("E2B")
    ns = linear_names(model)
    on = matched(get_peft_regex(model, finetune_vision_layers=False,
                                finetune_language_layers=True,
                                finetune_audio_layers=True,
                                target_modules=["k_proj"]), ns)
    at = [n for n in on if ".audio_tower." in n]
    assert any(leaf(n) == "k_proj" for n in at), "k_proj should match in audio_tower"
    assert not any(leaf(n) == "relative_k_proj" for n in at), \
        f"k_proj wrongly matched relative_k_proj: {at}"


def test_audio_respects_attn_mlp_flags():
    model = _gemma3n()
    ns = linear_names(model)
    on = matched(get_peft_regex(model, finetune_vision_layers=False,
                                finetune_language_layers=True,
                                finetune_attention_modules=False,
                                finetune_mlp_modules=True,
                                finetune_audio_layers=True), ns)
    at = {leaf(n) for n in on if ".audio_tower." in n}
    assert {"ffw_layer_1", "ffw_layer_2"} <= at
    assert "q_proj" not in at and "k_proj" not in at and "post" not in at, \
        f"attn-off should drop audio attention leaves: {at}"


def test_positional_target_modules_not_shadowed():
    model = FakeModel(LLAMA)
    ns = linear_names(model)
    kw = get_peft_regex(model, True, True, True, True, ["q_proj", "v_proj"])
    pos = get_peft_regex(model, finetune_vision_layers=True, finetune_language_layers=True,
                         finetune_attention_modules=True, finetune_mlp_modules=True,
                         target_modules=["q_proj", "v_proj"])
    assert kw == pos
    m = matched(kw, ns)
    assert m and all(leaf(n) in ("q_proj", "v_proj") for n in m)


def test_positional_tag_overrides_not_shadowed():
    model = FakeModel(LLAMA)
    r = get_peft_regex(model, True, True, True, True, None, ["zzvision"])
    assert "zzvision" in r, "7th positional did not bind to vision_tags"
    assert "audio_tower" not in r, "list mis-bound to finetune_audio_layers"


def test_embedder_branches_gated_to_gemma_model_type():
    shared = ["embed_vision.embedding_projection",
              "vision_tower.patch_embedder.input_proj"]
    mistral = FakeModel(_text_stack("language_model.layers") + shared,
                        name="mistralai/Mistral-Small-3", model_type="mistral3")
    ns = linear_names(mistral)
    on = matched(get_peft_regex(mistral, finetune_vision_layers=True,
                                finetune_language_layers=True), ns)
    assert not any(n.endswith(tuple(shared)) for n in on), \
        f"non-Gemma embedder Linears wrongly targeted: {[n for n in on if n.endswith(tuple(shared))]}"
    gem = _gemma4("12B")
    gon = matched(get_peft_regex(gem, finetune_vision_layers=True,
                                 finetune_language_layers=True), linear_names(gem))
    assert any(n.endswith("embed_vision.multimodal_embedder.embedding_projection") for n in gon)


def test_projector_branches_gated_under_mlp_flag():
    model = _gemma3n()
    ns = linear_names(model)
    attn_only = matched(get_peft_regex(model, finetune_vision_layers=True,
                                       finetune_language_layers=True,
                                       finetune_attention_modules=True,
                                       finetune_mlp_modules=False,
                                       finetune_audio_layers=True), ns)
    assert not any(n.endswith("embed_vision.embedding_projection") for n in attn_only), \
        "vision projector attached under attention-only"
    assert not any(n.endswith("embed_audio.embedding_projection") for n in attn_only), \
        "audio projector attached under attention-only"
    mlp_on = matched(get_peft_regex(model, finetune_vision_layers=True,
                                    finetune_language_layers=True,
                                    finetune_attention_modules=False,
                                    finetune_mlp_modules=True,
                                    finetune_audio_layers=True), ns)
    assert any(n.endswith("embed_vision.embedding_projection") for n in mlp_on)
    assert any(n.endswith("embed_audio.embedding_projection") for n in mlp_on)


def test_guard_allows_audio_only_and_blocks_nothing_selected():
    model = _gemma3n()
    with pytest.raises(RuntimeError):
        get_peft_regex(model, finetune_vision_layers=False,
                       finetune_language_layers=False, finetune_audio_layers=False)
    get_peft_regex(model, finetune_vision_layers=False,
                   finetune_language_layers=False, finetune_audio_layers=True)


@pytest.mark.parametrize("vision", [True, False])
def test_qualified_suffix_and_leaf_keep_the_family_filters(vision):
    model = FakeModel(GEMMA3_VL + ["language_model.layers.0.cross_attn.q_proj"])
    names = linear_names(model)
    targets = ["self_attn.q_proj", "layers.1.self_attn.v_proj", "o_proj", "mlp.up_proj"]
    pattern = get_peft_regex(model, target_modules = targets, finetune_vision_layers = vision,
                             finetune_mlp_modules = False)
    assert matched(pattern, names) == {
        n for n in names if (vision or "vision_tower" not in n)
        and ".self_attn." in n and n.endswith(tuple("." + t for t in targets))
    }


def test_full_path_stays_on_one_layer_even_for_an_untagged_decoder():
    name = "model.decoder.layers.1.self_attn.q_proj"
    model = FakeModel(_text_stack("decoder.layers"))
    pattern = get_peft_regex(model, target_modules = [name], finetune_vision_layers = False)
    assert matched(pattern, linear_names(model)) == {name}


@pytest.mark.parametrize("make,audio,targets", [
    (_gemma3n, True, ["attn.q_proj", "ffw_layer_start.ffw_layer_1", "embed_vision.embedding_projection"]),
    (_gemma4, True, ["self_attn.q_proj", "feed_forward1.ffw_layer_1", "layers.1.self_attn.post"]),
])
def test_qualified_names_reach_the_gemma_towers(make, audio, targets):
    model = make()
    names = linear_names(model)
    kw = dict(finetune_audio_layers = audio, finetune_language_layers = False)
    bare = get_peft_regex(model, target_modules = sorted({t.rsplit(".", 1)[-1] for t in targets}), **kw)
    want = {n for n in matched(bare, names)
            if n.removesuffix(".linear").endswith(tuple("." + t for t in targets))}
    assert any("audio_tower" in n for n in want)
    assert matched(get_peft_regex(model, target_modules = targets, **kw), names) == want


def test_qualified_name_selects_only_the_routed_experts_it_names():
    experts = [f"layers.{i}.mlp.experts.{e}.up_proj" for i in range(2) for e in (0, 10)]
    model = FakeModel(_text_stack("layers") + experts)
    targets = ["self_attn.q_proj", "up_proj", "experts.0.up_proj"]
    pattern = get_peft_regex(model, target_modules = targets, finetune_vision_layers = False)
    assert matched(pattern, linear_names(model)) == {
        f"model.layers.{i}.{n}" for i in range(2)
        for n in ("self_attn.q_proj", "mlp.up_proj", "mlp.experts.0.up_proj")
    }


def test_full_path_is_literal_and_never_selects_a_longer_index_or_a_codec():
    model = FakeModel(_text_stack("layers", n = 12) + ["layersx1.self_attn.q_proj"])
    pattern = get_peft_regex(model, target_modules = ["layers.1.self_attn.q_proj"], finetune_vision_layers = False)
    assert matched(pattern, linear_names(model)) == {"model.layers.1.self_attn.q_proj"}
    codec = FakeModel(["depth_decoder.layers.0.self_attn.q_proj", "codec_model.layers.0.self_attn.q_proj", "lm_head"])
    pattern = get_peft_regex(codec, target_modules = ["self_attn.q_proj", "model.lm_head"], finetune_vision_layers = False)
    assert matched(pattern, linear_names(codec)) == {"model.depth_decoder.layers.0.self_attn.q_proj"}


def _gemma3n_with_vision_attention():
    model = _gemma3n()
    block = "vision_tower.timm_model.blocks.2.9.attn."
    paths = [block + name + ".proj" for name in ("query", "key", "value", "output")]
    for path in paths:
        _add(model.model, path, nn.Conv2d(8, 8, 1))
    _add(model.model, block + "key.down_conv", nn.Conv2d(8, 8, 3, groups = 8))
    return model, ["model." + path for path in paths]


@pytest.mark.parametrize("mlp", [False, True])
def test_gemma3n_vision_only_trains_the_vision_attention(mlp):
    model, paths = _gemma3n_with_vision_attention()
    flags = dict(finetune_language_layers = False, finetune_mlp_modules = mlp)
    names = all_module_names(model)
    projector = {"model.embed_vision.embedding_projection"} if mlp else set()
    assert matched(get_peft_regex(model, **flags), names) == set(paths) | projector
    query = get_peft_regex(model, target_modules = ["attn.query.proj"], **flags)
    assert matched(query, names) == {paths[0]}


@pytest.mark.parametrize("mlp", [False, True])
def test_gemma3n_vision_only_never_falls_back_to_audio(mlp):
    model, _ = _gemma3n_with_vision_attention()
    flags = dict(target_modules = ["q_proj"], finetune_language_layers = False, finetune_mlp_modules = mlp)
    with pytest.raises(RuntimeError, match = "Only the vision layers.*target_modules = None.*finetune_audio_layers = True"):
        get_peft_regex(model, **flags)
    audio = matched(get_peft_regex(model, finetune_audio_layers = True, **flags), all_module_names(model))
    assert audio and all("audio_tower" in name for name in audio)


def test_a_speech_model_without_vision_still_trains_its_audio_encoder():
    model = FakeModel(QWEN2_AUDIO, name = "qwen2_audio", model_type = "qwen2_audio")
    names = matched(get_peft_regex(model, finetune_language_layers = False), linear_names(model))
    assert names and all("audio_tower" in name for name in names)


def test_gemma3n_defaults_stay_on_linear_layers():
    model, paths = _gemma3n_with_vision_attention()
    assert not matched(get_peft_regex(model), paths)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
