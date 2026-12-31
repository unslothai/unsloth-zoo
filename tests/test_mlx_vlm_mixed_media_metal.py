# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A batch holding images and videos embeds each row as that row alone would (HF encodes the two streams apart)."""

import platform

import pytest

mx = pytest.importorskip("mlx.core")
if "mlx_simulation" in str(getattr(mx, "__file__", "")) or platform.machine() != "arm64":
    pytest.skip("requires Apple Silicon Metal", allow_module_level=True)

from unsloth_zoo.mlx.utils import _vlm_encodes_both_media  # noqa: E402

IMAGE, VIDEO, START, END = 60, 61, 62, 63
IMAGE_GRID, VIDEO_GRID = [1, 4, 4], [2, 4, 4]   # 4 and 8 merged tokens


def _qwen35():
    from mlx_vlm.models.qwen3_5 import config, qwen3_5
    from unsloth_zoo.mlx import compile as mc

    mc.install_mlx_compile_patches()
    assert _vlm_encodes_both_media("qwen3_5")
    return qwen3_5.Model(config.ModelConfig(
        model_type="qwen3_5", vocab_size=64, image_token_id=IMAGE, video_token_id=VIDEO,
        vision_start_token_id=START, vision_end_token_id=END,
        text_config=config.TextConfig(model_type="qwen3_5", hidden_size=32, intermediate_size=64, linear_num_value_heads=2,
                                      linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
                                      linear_conv_kernel_dim=4, num_hidden_layers=1, num_attention_heads=2, rms_norm_eps=1e-6,
                                      vocab_size=64, num_key_value_heads=1, max_position_embeddings=128, head_dim=16),
        vision_config=config.VisionConfig(depth=1, hidden_size=32, intermediate_size=64, out_hidden_size=32, num_heads=2,
                                          patch_size=16, num_position_embeddings=64))), 16


def _qwen25():
    from mlx_vlm.models.qwen2_5_vl import config, qwen2_5_vl
    from unsloth_zoo.mlx import compile as mc

    mc.install_mlx_compile_patches()
    assert _vlm_encodes_both_media("qwen2_5_vl")
    return qwen2_5_vl.Model(config.ModelConfig(
        model_type="qwen2_5_vl", vocab_size=64, image_token_id=IMAGE, video_token_id=VIDEO,
        vision_start_token_id=START, vision_end_token_id=END,
        text_config=config.TextConfig(model_type="qwen2_5_vl", hidden_size=32, num_hidden_layers=1, intermediate_size=64,
                                      num_attention_heads=2, rms_norm_eps=1e-6, vocab_size=64, num_key_value_heads=1,
                                      max_position_embeddings=128,
                                      rope_scaling={"type": "mrope", "mrope_section": [4, 2, 2]}),
        vision_config=config.VisionConfig(depth=2, hidden_size=32, intermediate_size=64, out_hidden_size=32, num_heads=2,
                                          patch_size=14, window_size=56, fullatt_block_indexes=[1]))), 14


def _pixels(grid, patch):
    t, h, w = grid
    return mx.random.normal((t * h * w, 3 * 2 * patch * patch))


def _row(*spans, length=24):
    ids = [START]
    for token, count in spans:
        ids += [token] * count + [END, START]
    ids = ids[:-1] + [5] * (length - len(ids) + 1)
    return ids[:length]


def _positions(rows):
    length = len(rows[0])
    return mx.broadcast_to(mx.arange(length)[None, None, :], (3, len(rows), length))


def _embed(model, rows, **media):
    ids = mx.array(rows)
    out = model.get_input_embeddings(ids, media.pop("pixel_values", None), position_ids=_positions(rows), **media)
    return out.inputs_embeds


@pytest.mark.parametrize("build", [_qwen35, _qwen25], ids=["qwen3_5", "qwen2_5_vl"])
@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_mixed_batch_rows_embed_as_they_do_alone(build, training):
    mx.random.seed(0)
    model, patch = build()
    model.train(training)
    image, video = _pixels(IMAGE_GRID, patch), _pixels(VIDEO_GRID, patch)
    image_row, video_row = _row((IMAGE, 4)), _row((VIDEO, 8))
    image_kw = {"pixel_values": image, "image_grid_thw": mx.array([IMAGE_GRID])}
    video_kw = {"pixel_values_videos": video, "video_grid_thw": mx.array([VIDEO_GRID])}

    alone = {"image": _embed(model, [image_row], **image_kw), "video": _embed(model, [video_row], **video_kw)}
    # Both orders: the video's placeholders come before the image's in the second batch.
    for order in (("image", "video"), ("video", "image")):
        rows = [image_row if kind == "image" else video_row for kind in order]
        mixed = _embed(model, rows, **image_kw, **video_kw)
        assert mx.allclose(mixed, mx.concatenate([alone[kind] for kind in order]), atol=1e-5).item(), order

    # One row holding both: each placeholder span takes its own stream's features, in order.
    both_row = _row((IMAGE, 4), (VIDEO, 8))
    both = _embed(model, [both_row], **image_kw, **video_kw)[0]
    first = _embed(model, [_row((IMAGE, 4), (5, 8))], **image_kw)[0]
    second = _embed(model, [_row((5, 4), (VIDEO, 8))], **video_kw)[0]
    ids = mx.array(both_row)
    expected = mx.where(mx.expand_dims(ids == VIDEO, -1), second, first)
    assert mx.allclose(both, expected, atol=1e-5).item()
    import inspect
    timed = "second_per_grid_ts" in inspect.signature(model.language_model.get_rope_index).parameters
    timing = {"second_per_grid_ts": mx.array([2.0])} if timed else {}
    rollout = model.get_input_embeddings(ids[None], **image_kw, **video_kw, **timing)
    assert mx.allclose(rollout.inputs_embeds[0], expected, atol=1e-5).item()
    positions, deltas = model.language_model.get_rope_index(
        ids[None], image_kw["image_grid_thw"], video_kw["video_grid_thw"], **timing)
    assert mx.array_equal(rollout.position_ids, positions) and mx.array_equal(rollout.rope_deltas, deltas)


def test_mixed_batch_trains_the_vision_tower_from_both_streams():
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    mx.random.seed(0)
    model, patch = _qwen25()
    model.train()
    image, video = _pixels(IMAGE_GRID, patch), _pixels(VIDEO_GRID, patch)
    rows = [_row((IMAGE, 4)), _row((VIDEO, 8))]
    kwargs = {"image_grid_thw": mx.array([IMAGE_GRID]), "pixel_values_videos": video,
              "video_grid_thw": mx.array([VIDEO_GRID]), "position_ids": _positions(rows)}

    def loss(model, image_pixels, video_pixels):
        logits = model(mx.array(rows), image_pixels, **{**kwargs, "pixel_values_videos": video_pixels}).logits
        return nn.losses.cross_entropy(logits[:, :-1], mx.array(rows)[:, 1:]).mean()

    grads = dict(tree_flatten(nn.value_and_grad(model, loss)(model, image, video)[1]))
    assert float(mx.abs(grads["vision_tower.patch_embed.proj.weight"]).max()) > 0
    # Each stream backpropagates through the tower: a stop_gradient on either one's features zeroes its pixel gradient.
    image_grad, video_grad = mx.grad(lambda i, v: loss(model, i, v), argnums=(0, 1))(image, video)
    assert float(mx.abs(image_grad).max()) > 0 and float(mx.abs(video_grad).max()) > 0


def _qwen3_vl():
    from mlx_vlm.models.qwen3_vl import config, qwen3_vl
    from unsloth_zoo.mlx import compile as mc

    mc.install_mlx_compile_patches()
    assert _vlm_encodes_both_media("qwen3_vl")
    mx.random.seed(0)
    return qwen3_vl.Model(config.ModelConfig(
        model_type="qwen3_vl", vocab_size=64, image_token_id=IMAGE, video_token_id=VIDEO, image_token_index=IMAGE,
        video_token_index=VIDEO, vision_start_token_id=START, vision_end_token_id=END,
        text_config=config.TextConfig(model_type="qwen3_vl", num_hidden_layers=2, hidden_size=32, intermediate_size=64,
                                      num_attention_heads=2, rms_norm_eps=1e-6, vocab_size=64, num_key_value_heads=1,
                                      head_dim=16, rope_theta=10000.0, max_position_embeddings=128,
                                      rope_scaling={"type": "mrope", "mrope_section": [4, 2, 2]}),
        vision_config=config.VisionConfig(depth=2, hidden_size=32, intermediate_size=64, out_hidden_size=32, num_heads=2,
                                          patch_size=16, num_position_embeddings=64, deepstack_visual_indexes=[0])))


def test_qwen3_vl_losses_read_deepstack_in_eval_too():
    from unsloth_zoo.mlx.utils import _vlm_hidden_states

    model = _qwen3_vl()
    ids, pixels, grid = mx.array([_row((IMAGE, 4)), _row((5, 4))]), _pixels(IMAGE_GRID, 16), mx.array([IMAGE_GRID])
    positions, _ = model.language_model.get_rope_index(ids, grid, None, None)
    batch = dict(input_ids=ids, position_ids=positions, _unsloth_collated_position_ids=True, pixel_values=pixels,
                 image_grid_thw=grid)
    for training in (True, False):
        model.train(training)
        want = model(ids, pixels, position_ids=positions, image_grid_thw=grid).logits
        got = model.language_model.lm_head(_vlm_hidden_states(model, batch))
        assert mx.allclose(got, want, atol=1e-5).item(), training
    features = model.get_input_embeddings(ids, pixels, image_grid_thw=grid)
    assert features.deepstack_visual_embeds and features.to_dict()["deepstack_visual_embeds"] is None


def test_qwen3_vl_mixed_batch_rows_score_as_they_do_alone():
    # Logits, not embeddings: Qwen3-VL adds deepstack rows inside the decoder.
    model = _qwen3_vl()
    image, video = _pixels(IMAGE_GRID, 16), _pixels(VIDEO_GRID, 16)
    image_row, video_row = _row((IMAGE, 4)), _row((VIDEO, 8))
    image_kw = {"image_grid_thw": mx.array([IMAGE_GRID])}
    video_kw = {"pixel_values_videos": video, "video_grid_thw": mx.array([VIDEO_GRID])}

    def logits(rows, pixels, **kwargs):
        # Real rope positions, as collation builds them: in eval upstream recomputes them for a single-stream batch.
        ids = mx.array(rows)
        positions, _ = model.language_model.get_rope_index(
            ids, kwargs.get("image_grid_thw"), kwargs.get("video_grid_thw"), None
        )
        return model(ids, pixels, position_ids=positions, **kwargs).logits

    for training in (True, False):
        model.train(training)
        alone = {"image": logits([image_row], image, **image_kw), "video": logits([video_row], None, **video_kw)}
        for order in (("image", "video"), ("video", "image")):
            rows = [image_row if kind == "image" else video_row for kind in order]
            mixed = logits(rows, image, **image_kw, **video_kw)
            assert mx.allclose(mixed, mx.concatenate([alone[k] for k in order]), atol=1e-4).item(), (training, order)


def test_qwen3_omni_mixed_eval_reads_both_deepstack_streams():
    omni = pytest.importorskip("mlx_vlm.models.qwen3_omni_moe")
    from mlx_vlm.models.qwen3_omni_moe import config
    from unsloth_zoo.mlx import compile as mc
    from unsloth_zoo.mlx.utils import _vlm_hidden_states

    mc.install_mlx_compile_patches()
    mx.random.seed(0)
    thinker = config.ThinkerConfig(
        image_token_id=IMAGE, video_token_id=VIDEO, vision_start_token_id=START, vision_end_token_id=END,
        text_config=config.TextConfig(
            num_hidden_layers=2, hidden_size=32, intermediate_size=64, num_attention_heads=2, num_experts=2,
            num_experts_per_tok=1, decoder_sparse_step=1, mlp_only_layers=[], moe_intermediate_size=32,
            rms_norm_eps=1e-6, vocab_size=64, num_key_value_heads=1, head_dim=16, rope_theta=10000.,
            max_position_embeddings=128, rope_scaling={"type": "mrope", "mrope_section": [4, 2, 2]}),
        vision_config=config.VisionConfig(depth=2, hidden_size=32, intermediate_size=64, out_hidden_size=32,
                                          num_heads=2, num_position_embeddings=64, deepstack_visual_indexes=[0]),
        audio_config=config.AudioConfig(d_model=32, encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=64,
                                        num_hidden_layers=1, output_dim=32, downsample_hidden_size=8))
    model = omni.Model(config.ModelConfig(thinker, None, None, enable_audio_output=False))
    rows = [_row((IMAGE, 4)), _row((VIDEO, 8))]
    batch = dict(input_ids=mx.array(rows), position_ids=_positions(rows), _unsloth_collated_position_ids=True,
                 pixel_values=_pixels(IMAGE_GRID, 16), image_grid_thw=mx.array([IMAGE_GRID]),
                 pixel_values_videos=_pixels(VIDEO_GRID, 16), video_grid_thw=mx.array([VIDEO_GRID]))
    model.train()
    trained = _vlm_hidden_states(model, batch)
    model.eval()
    assert mx.allclose(_vlm_hidden_states(model, batch), trained, atol=1e-5).item()


@pytest.fixture(scope="module", autouse=True)
def glimmer_eager_methods():
    from importlib.util import find_spec

    # Capture the stock methods before the Qwen tests install all compile patches.
    if find_spec("mlx_vlm") is None or find_spec("mlx_vlm.models.muse_glimmer") is None:
        return None
    from mlx_vlm.models.muse_glimmer.muse_glimmer import Model, VisionModel

    return Model.get_input_embeddings, VisionModel.__call__


@pytest.fixture
def glimmer_checkpoint(tmp_path, monkeypatch, glimmer_eager_methods):
    import json

    from mlx.utils import tree_flatten
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    glimmer = pytest.importorskip("mlx_vlm.models.muse_glimmer.muse_glimmer")
    embed, vision_call = glimmer_eager_methods
    monkeypatch.setattr(glimmer.Model, "get_input_embeddings", embed)
    monkeypatch.setattr(glimmer.VisionModel, "__call__", vision_call)
    config = {
        "model_type": "Muse_Glimmer", "image_token_id": IMAGE, "video_token_id": VIDEO,
        "out_hidden_size": 128, "projector_hidden_size": 32,
        "text_config": {
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "head_dim": 32,
            "num_attention_heads": 1, "num_key_value_heads": 1, "num_hidden_layers": 1,
            "bos_token_id": 1, "eos_token_id": 2, "max_position_embeddings": 64,
        },
        "vision_config": {
            "hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 1,
            "num_hidden_layers": 2, "patch_size": 2, "use_ij_pos_encoding": True,
        },
    }
    mx.random.seed(0)
    model = glimmer.Model(glimmer.ModelConfig.from_dict(config))
    mlp = model.vision_tower.layers[-1].mlp
    mlp.fc1.weight = mx.zeros_like(mlp.fc1.weight)
    mlp.fc1.bias = mx.full(mlp.fc1.bias.shape, 32)
    ramp = (mx.arange(32, dtype=mx.float32) - 16) * 4
    mlp.fc2.weight = mx.broadcast_to(ramp[:, None], mlp.fc2.weight.shape)

    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters())),
                        metadata={"format": "mlx"})
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "<|patch|>": IMAGE, "<|video|>": VIDEO}
    vocab.update({f"w{i}": i for i in range(3, 64) if i not in (IMAGE, VIDEO)})
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        unk_token="<unk>", bos_token="<s>", eos_token="</s>",
    ).save_pretrained(tmp_path)
    return tmp_path


def _glimmer_pixels():
    return mx.arange(32 * 24, dtype=mx.float32).reshape(32, 24) / (32 * 24)


def _glimmer_embeddings(model, pixels):
    return model.get_input_embeddings(
        mx.array([[5, *([IMAGE] * 8), 6]]), pixels, image_grid_thw=mx.array([[1, 4, 8]]),
    ).inputs_embeds[:, 1:-1]


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_muse_glimmer_fp16_vision_after_dtype_change(
    glimmer_checkpoint, glimmer_eager_methods, monkeypatch, compiled,
):
    from mlx_vlm.models.muse_glimmer.muse_glimmer import Model
    from unsloth_zoo.mlx import compile as mc
    from unsloth_zoo.mlx import loader

    if compiled:
        if hasattr(Model, "_encode_vision") and not hasattr(mc, "_muse_glimmer_vision_call"):
            pytest.skip("The native mlx-vlm PR needs the dual-API Glimmer compile wrapper")
        monkeypatch.setattr(loader, "install_mlx_compile_patches", mc._install_muse_glimmer_compile_patches)
        monkeypatch.setattr(mc, "_patch_method", monkeypatch.setattr)
        monkeypatch.setattr(mc, "_PATCHED_ARCHES", set(mc._PATCHED_ARCHES))

    model, _ = loader.FastMLXModel.from_pretrained(
        str(glimmer_checkpoint), dtype="bfloat16", load_in_4bit=False,
        patch_mode="patched" if compiled else "unpatched",
    )
    embed, vision_call = glimmer_eager_methods
    tower_class = type(model.vision_tower)._unsloth_reads_when_called  # its weights are still unread
    if compiled:
        assert type(model).get_input_embeddings.__module__ == mc.__name__
        assert tower_class.__call__.__module__ == mc.__name__
    else:
        assert type(model).get_input_embeddings is embed
        assert tower_class.__call__ is vision_call
    model.set_dtype(mx.float16)
    grid = mx.array([[1, 4, 8]])

    def encode(ids, pixels):
        return model.get_input_embeddings(ids, pixels, image_grid_thw=grid).inputs_embeds[:, 1:-1]

    ids = mx.array([[5, *([IMAGE] * 8), 6]])
    embeds = (mx.compile(encode) if compiled else encode)(ids, _glimmer_pixels())
    assert embeds.dtype == mx.float16
    assert mx.all(mx.isfinite(embeds)).item()

    tower = model.vision_tower
    assert tower.layers[0].mlp(mx.zeros((2, 32), dtype=mx.float16)).dtype == mx.float16
    assert tower(_glimmer_pixels().astype(mx.float16), grid).dtype == mx.float16


def test_muse_glimmer_fp16_mlp_matches_stock_forward(glimmer_checkpoint):
    import mlx.nn as nn
    from mlx_vlm.models.muse_glimmer.vision import VisionMLP
    from unsloth_zoo.mlx.loader import FastMLXModel

    model, _ = FastMLXModel.from_pretrained(
        str(glimmer_checkpoint), dtype="float16", load_in_4bit=False, patch_mode="unpatched",
    )
    tower = model.vision_tower
    mlp = tower.layers[-1].mlp
    mlp.fc1.weight = (mx.eye(64, 32) * 0.5).astype(mx.float16)
    mlp.fc1.bias = mx.linspace(-1, 1, 64).astype(mx.float16)
    x = mx.linspace(-1, 1, 96).reshape(3, 32).astype(mx.float16)

    class WideProjection(nn.Linear):
        def __call__(self, x):
            return super().__call__(x.astype(mx.float32))

    stock = VisionMLP(tower.config)
    stock.fc1 = mlp.fc1
    stock.fc2 = WideProjection(64, 32)
    stock.fc2.update(mlp.fc2.parameters())

    actual, expected = mlp(x), stock(x)
    assert actual.dtype == expected.dtype == mx.float32
    assert mx.array_equal(actual.view(mx.uint32), expected.view(mx.uint32)).item()


@pytest.mark.parametrize("keyword", [False, True], ids=["positional", "keyword"])
def test_muse_glimmer_pixel_shuffle_preserves_pool_factor(glimmer_checkpoint, keyword):
    import inspect

    from mlx_vlm.models.muse_glimmer.vision import VisionModel
    from unsloth_zoo.mlx.loader import FastMLXModel

    if "pool_factor" not in inspect.signature(VisionModel._pixel_shuffle).parameters:
        pytest.skip("This mlx-vlm build has no Glimmer video pooling")
    model, _ = FastMLXModel.from_pretrained(
        str(glimmer_checkpoint), dtype="float16", load_in_4bit=False, patch_mode="unpatched",
    )
    tower = model.vision_tower
    hidden = mx.arange(2 * 4 * 8 * 32, dtype=mx.float32).reshape(-1, 32) / 3072
    grid = [(2, 4, 8)]
    if keyword:
        pooled = tower._pixel_shuffle(hidden, grid, pool_factor=2)
    else:
        pooled = tower._pixel_shuffle(hidden, grid, 2)
    expected = VisionModel._pixel_shuffle(tower, hidden.astype(mx.float16), grid, pool_factor=2)

    assert pooled.shape == (4, 128)
    assert pooled.dtype == mx.float16
    assert mx.array_equal(pooled.view(mx.uint16), expected.view(mx.uint16)).item()


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_muse_glimmer_vision_precision_unchanged(glimmer_checkpoint, monkeypatch, dtype):
    from unsloth_zoo.mlx import loader

    options = dict(dtype=dtype, load_in_4bit=False, patch_mode="unpatched")
    model, _ = loader.FastMLXModel.from_pretrained(str(glimmer_checkpoint), **options)
    with monkeypatch.context() as no_patch:
        no_patch.setattr(loader, "_protect_muse_glimmer_vision", lambda *args: None)
        baseline, _ = loader.FastMLXModel.from_pretrained(str(glimmer_checkpoint), **options)
    bits = mx.uint32 if dtype == "float32" else mx.uint16
    pixels = _glimmer_pixels()
    actual = _glimmer_embeddings(model, pixels).view(bits)
    expected = _glimmer_embeddings(baseline, pixels).view(bits)
    assert mx.array_equal(actual, expected).item()


def test_muse_glimmer_vision_without_ij_encoding(glimmer_checkpoint):
    import json

    from unsloth_zoo.mlx.loader import FastMLXModel

    config_path = glimmer_checkpoint / "config.json"
    config = json.loads(config_path.read_text())
    config["vision_config"].pop("use_ij_pos_encoding")
    config_path.write_text(json.dumps(config))
    model, _ = FastMLXModel.from_pretrained(
        str(glimmer_checkpoint), dtype="float16", load_in_4bit=False, patch_mode="unpatched",
    )
    assert not mx.all(mx.isfinite(_glimmer_embeddings(model, _glimmer_pixels()))).item()


def test_muse_glimmer_fp16_vision_after_lora_merge(glimmer_checkpoint, tmp_path):
    import json

    import mlx.nn as nn

    from unsloth_zoo.mlx.loader import FastMLXModel

    model, _ = FastMLXModel.from_pretrained(
        str(glimmer_checkpoint), dtype="float16", load_in_4bit=False, patch_mode="unpatched",
    )
    model = FastMLXModel.get_peft_model(
        model, r=4, lora_alpha=4, target_modules=["fc2"],
        train_vision=True, finetune_language_layers=False, use_gradient_checkpointing=False,
    )
    mlp = model.vision_tower.layers[-1].mlp
    adapter = mlp.fc2
    assert hasattr(adapter, "lora_b")
    pixels = _glimmer_pixels()

    def loss(model):
        features = _glimmer_embeddings(model, pixels).astype(mx.float32)
        return features[0, 1, 7]

    value, grads = nn.value_and_grad(model, loss)(model)
    grad = grads["vision_tower"]["layers"][-1]["mlp"]["fc2"]["lora_b"]
    assert mx.isfinite(value).item()
    assert mx.all(mx.isfinite(grad)).item()
    assert mx.any(grad != 0).item()
    adapter.lora_b = adapter.lora_b - grad * 0.5
    before = _glimmer_embeddings(model, pixels)

    merged = tmp_path / "merged"
    model.save_pretrained_merged(str(merged), save_method="merged_16bit")
    assert mlp.fc2 is adapter  # the live model keeps its adapter
    assert mx.array_equal(_glimmer_embeddings(model, pixels).view(mx.uint16), before.view(mx.uint16)).item()

    saved_config = json.loads((merged / "config.json").read_text())
    assert saved_config["vision_config"]["use_ij_pos_encoding"] is True
    reloaded, _ = FastMLXModel.from_pretrained(
        str(merged), dtype="float16", load_in_4bit=False, patch_mode="unpatched",
    )
    reloaded_features = _glimmer_embeddings(reloaded, pixels)
    assert reloaded_features.dtype == mx.float16
    assert type(reloaded.vision_tower.layers[-1].mlp.fc2) is nn.Linear
    assert mx.all(mx.isfinite(reloaded_features)).item()
    assert mx.allclose(reloaded_features, before, atol=2e-3).item()
