# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

from mlx_simulation import mlx_is_simulated
from unsloth_zoo.mlx.peft_interop import peft_spellings, rename_to_mlx_tree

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
    ("model.visual.deepstack_merger_list.0.linear_fc1", {"vision_tower.deepstack_merger_list.0.linear_fc1"},
     "vision_tower.deepstack_merger_list.0.linear_fc1"),
    ("model.layers.0.self_attn.q_proj", VLM | {"model.layers.0.self_attn.q_proj"}, "model.layers.0.self_attn.q_proj"),
    ("model.language_model.layers.0.self_attn.q_proj", VLM | {"model.layers.0.self_attn.q_proj"},
     "language_model.model.layers.0.self_attn.q_proj"),
    ("model.visual.blocks.9.attn.qkv", VLM, "model.visual.blocks.9.attn.qkv"),
])
def test_transformers_names_find_the_mlx_module(path, names, expected):
    assert rename_to_mlx_tree({path: 1}, names) == ({expected: 1}, {expected: path})


@pytest.mark.parametrize("path, name", [
    ("vision_tower", "model.visual"), ("vision_tower.vision_model", "model.vision_tower"),
    ("vision_tower.merger", "model.visual.merger"), ("multi_modal_projector", "model.multi_modal_projector"),
    ("language_model.model", "model.language_model"), ("language_model.lm_head", "lm_head"),
])
def test_an_mlx_module_knows_its_transformers_name(path, name):
    assert name in peft_spellings(path)


def test_one_module_named_twice_is_refused():
    entries = {"model.language_model.layers.0.self_attn.q_proj": 1, "model.layers.0.self_attn.q_proj": 2}
    for order in (entries, dict(reversed(entries.items()))):
        with pytest.raises(ValueError, match="twice"):
            rename_to_mlx_tree(order, VLM)


def _tiny(architecture):
    for name in ("torch", "peft", "mlx_vlm"):
        pytest.importorskip(name)
    transformers = pytest.importorskip("transformers")
    huggingface_hub = pytest.importorskip("huggingface_hub")
    try:
        import mlx.core  # noqa: F401
    except ImportError as error:
        pytest.skip(reason=f"MLX does not run here: {error}")
    if mlx_is_simulated():  # an earlier test file of this process installed the torch stand-in
        pytest.skip(reason="needs real MLX: the stand-in cannot load a model folder")
    if not hasattr(transformers, architecture):
        pytest.skip(reason=f"this transformers has no {architecture}")
    try:
        base = huggingface_hub.snapshot_download(f"trl-internal-testing/tiny-{architecture}")
    except Exception as error:
        pytest.skip(reason=f"the tiny model cannot be downloaded: {error}")
    return base, getattr(transformers, architecture).from_pretrained(base).float().eval()


def _mlx_logits(model, ids):
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_map

    model.update(tree_map(
        lambda x: x.astype(mx.float32) if mx.issubdtype(x.dtype, mx.floating) else x, model.parameters()
    ))
    model.eval()
    out = getattr(model, "language_model", model)(mx.array(ids))
    return np.array(getattr(out, "logits", out).astype(mx.float32))


@pytest.fixture(scope="module", params=["text", "text_and_vision"])
def saved(request, tmp_path_factory):
    base, model = _tiny("Qwen3VLForConditionalGeneration")
    import peft
    import torch
    scope = r".*language_model" if request.param == "text" else ""
    config = peft.LoraConfig(
        r=4, lora_alpha=8, target_modules=scope + r".*\.(q_proj|v_proj|down_proj|qkv|linear_fc1)",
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
    import numpy as np
    from mlx_lm.tuner.lora import LoRALinear
    from unsloth_zoo.mlx.loader import FastMLXModel

    folder, ids, expected, count = saved
    model, _ = FastMLXModel.from_pretrained(folder, load_in_4bit=False)
    assert sum(isinstance(m, LoRALinear) for _, m in model.named_modules()) == count
    assert np.abs(_mlx_logits(model, ids) - expected).max() < 1e-3


@pytest.mark.parametrize("target", ["short", "path", "regex"])
@pytest.mark.parametrize("architecture", ["Gemma3ForConditionalGeneration", "Qwen3VLForConditionalGeneration"])
def test_a_lora_saved_on_mlx_in_the_peft_format_loads_in_both(tmp_path, architecture, target):
    base, reference = _tiny(architecture)
    import mlx.core as mx
    import numpy as np
    import peft
    from unsloth_zoo.mlx.loader import FastMLXModel

    targets = {"short": ["q_proj", "down_proj"], "path": ["model.language_model.layers.1.self_attn.q_proj", "mlp.up_proj"],
               "regex": r".*layers\.1\..*(q|v)_proj"}[target]
    model, _ = FastMLXModel.from_pretrained(base, load_in_4bit=False)
    model = FastMLXModel.get_peft_model(
        model, r=4, lora_alpha=12, target_modules=targets, finetune_vision_layers=False, use_rslora=True)
    trained = {name: m for name, m in model.named_modules() if hasattr(m, "lora_a")}
    mx.random.seed(0)
    for module in trained.values():
        module.lora_b = 0.3 * mx.random.normal(module.lora_b.shape)
    model.save_lora_adapters(str(tmp_path / "lora"), adapter_format="peft")

    loaded, _ = FastMLXModel.from_pretrained(str(tmp_path / "lora"), load_in_4bit=False)
    again = {name: m for name, m in loaded.named_modules() if hasattr(m, "lora_a")}
    assert trained and again.keys() == trained.keys()
    for name, module in trained.items():
        assert mx.array_equal(again[name].lora_a, module.lora_a) and mx.array_equal(again[name].lora_b, module.lora_b)
        assert again[name].scale == pytest.approx(module.scale)

    in_peft = peft.PeftModel.from_pretrained(reference, str(tmp_path / "lora")).base_model.model
    in_peft = {name: m for name, m in in_peft.named_modules() if hasattr(m, "get_delta_weight")}
    prefix = "language_model.model."
    assert {name.replace("model.language_model.", prefix, 1) for name in in_peft} == again.keys()
    for name, module in again.items():
        delta = in_peft[name.replace(prefix, "model.language_model.", 1)].get_delta_weight("default")
        ours = np.array(module.scale * (module.lora_a @ module.lora_b).T)
        assert np.abs(ours).max() > 0.01 and np.allclose(ours, delta.detach().numpy(), atol=1e-5)


@pytest.mark.parametrize("name", ["merger", "visual.merger", "model.visual.merger"])
def test_an_incomplete_projector_snapshot_is_refused(tmp_path, name):
    base, model = _tiny("Qwen3VLForConditionalGeneration")
    import peft
    from safetensors.torch import load_file, save_file
    from unsloth_zoo.mlx.loader import FastMLXModel

    config = peft.LoraConfig(r=4, target_modules=r".*language_model.*q_proj", modules_to_save=[name])
    config.base_model_name_or_path = base
    peft.get_peft_model(model, config).save_pretrained(str(tmp_path))
    model, _ = FastMLXModel.from_pretrained(str(tmp_path), load_in_4bit=False)
    assert "vision_tower.merger.linear_fc1" in model._unsloth_full_state_modules

    weights = load_file(str(tmp_path / "adapter_model.safetensors"))
    del weights["base_model.model.model.visual.merger.linear_fc1.bias"]
    save_file(weights, str(tmp_path / "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="lacks this tensor"):
        FastMLXModel.from_pretrained(str(tmp_path), load_in_4bit=False)
