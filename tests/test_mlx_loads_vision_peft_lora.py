# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A LoRA that PEFT saved for a vision model loads in MLX and gives PEFT's logits."""

import pytest

from unsloth_zoo.mlx.peft_interop import rename_to_mlx_tree

VLM = {
    "language_model.model.layers.0.self_attn.q_proj", "language_model.model.embed_tokens",
    "language_model.lm_head", "vision_tower.blocks.0.attn.qkv", "multi_modal_projector.linear_1",
}


@pytest.mark.parametrize("path, names, expected", [
    ("model.language_model.layers.0.self_attn.q_proj", VLM, "language_model.model.layers.0.self_attn.q_proj"),
    ("model.layers.0.self_attn.q_proj", VLM, "language_model.model.layers.0.self_attn.q_proj"),
    ("language_model.model.layers.0.self_attn.q_proj", VLM, "language_model.model.layers.0.self_attn.q_proj"),
    ("model.language_model.embed_tokens", VLM, "language_model.model.embed_tokens"),
    ("lm_head", VLM, "language_model.lm_head"),
    ("model.visual.blocks.0.attn.qkv", VLM, "vision_tower.blocks.0.attn.qkv"),
    ("model.multi_modal_projector.linear_1", VLM, "multi_modal_projector.linear_1"),
    ("model.vision_tower.encoder.layers.0.mlp.fc1", {"vision_tower.vision_model.encoder.layers.0.mlp.fc1"},
     "vision_tower.vision_model.encoder.layers.0.mlp.fc1"),
    ("model.layers.0.mlp.up_proj", {"model.layers.0.mlp.up_proj"}, "model.layers.0.mlp.up_proj"),
    # An unknown name is kept, so the loader can refuse it by that name.
    ("model.visual.blocks.9.attn.qkv", VLM, "model.visual.blocks.9.attn.qkv"),
])
def test_transformers_names_find_the_mlx_module(path, names, expected):
    assert rename_to_mlx_tree({path: 1}, names) == ({expected: 1}, {expected: path})


def test_one_module_named_twice_is_refused():
    entries = {"model.language_model.layers.0.self_attn.q_proj": 1, "model.layers.0.self_attn.q_proj": 2}
    for order in (entries, dict(reversed(entries.items()))):
        with pytest.raises(ValueError, match="twice"):
            rename_to_mlx_tree(order, VLM)


@pytest.fixture(scope="module", params=["text", "text_and_vision"])
def saved(request, tmp_path_factory):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("mlx_vlm")
    try:
        import mlx.core  # noqa: F401
    except ImportError as error:
        pytest.skip(reason=f"MLX does not run here: {error}")
    huggingface_hub = pytest.importorskip("huggingface_hub")
    if not hasattr(transformers, "Qwen3VLForConditionalGeneration"):
        pytest.skip(reason="this transformers has no Qwen3-VL")
    try:
        base = huggingface_hub.snapshot_download("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration")
    except Exception as error:
        pytest.skip(reason=f"the tiny model cannot be downloaded: {error}")
    model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(base).float().eval()
    scope = r".*language_model" if request.param == "text" else ""
    config = peft.LoraConfig(
        r=4, lora_alpha=8, target_modules=scope + r".*\.(q_proj|v_proj|down_proj|qkv|linear_fc1)",
        # Written with the names of transformers.
        alpha_pattern={r"^model\.language_model\.layers\.1\.self_attn\.q_proj": 32},
    )
    model = peft.get_peft_model(model, config)
    torch.manual_seed(0)
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            parameter.data = 0.3 * torch.randn_like(parameter)
    model.peft_config["default"].base_model_name_or_path = base
    folder = str(tmp_path_factory.mktemp(request.param) / "lora")
    model.save_pretrained(folder)
    ids = torch.randint(5, 200, (1, 12))
    with torch.no_grad():
        logits = model(input_ids=ids).logits
        with model.disable_adapter():
            assert (model(input_ids=ids).logits - logits).abs().max() > 0.1
    count = sum(1 for name, _ in model.named_modules() if name.endswith(".lora_A.default"))
    return folder, ids.numpy(), logits.numpy(), count


def test_the_lora_gives_the_same_logits_as_in_peft(saved):
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_map
    from mlx_lm.tuner.lora import LoRALinear
    from unsloth_zoo.mlx.loader import FastMLXModel

    folder, ids, expected, count = saved
    model, _ = FastMLXModel.from_pretrained(folder, load_in_4bit=False)
    assert sum(isinstance(m, LoRALinear) for _, m in model.named_modules()) == count
    model.update(tree_map(
        lambda x: x.astype(mx.float32) if mx.issubdtype(x.dtype, mx.floating) else x, model.parameters()
    ))
    model.eval()
    out = getattr(model, "language_model", model)(mx.array(ids))
    got = np.array(getattr(out, "logits", out).astype(mx.float32))
    assert np.abs(got - expected).max() < 1e-3
