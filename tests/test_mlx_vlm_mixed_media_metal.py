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

"""A batch holding images and videos embeds each row as that row alone would (HF encodes the two streams apart)."""

import platform

import pytest

mx = pytest.importorskip("mlx.core")
if "mlx_simulation" in str(getattr(mx, "__file__", "")) or platform.machine() != "arm64":
    pytest.skip("requires Apple Silicon Metal", allow_module_level=True)

IMAGE, VIDEO, START, END = 60, 61, 62, 63
IMAGE_GRID, VIDEO_GRID = [1, 4, 4], [2, 4, 4]   # 4 and 8 merged tokens


def _qwen35():
    from mlx_vlm.models.qwen3_5 import config, qwen3_5
    from unsloth_zoo.mlx import compile as mc

    mc.install_mlx_compile_patches()
    assert "qwen3_5" in mc._MIXED_MEDIA_ARCHES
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
    assert "qwen2_5_vl" in mc._MIXED_MEDIA_ARCHES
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


def test_qwen3_vl_mixed_batch_rows_score_as_they_do_alone():
    # Logits, not embeddings: Qwen3-VL also adds each stream's deepstack rows at the decoder's visual positions.
    from mlx_vlm.models.qwen3_vl import config, qwen3_vl
    from unsloth_zoo.mlx import compile as mc

    mc.install_mlx_compile_patches()
    assert "qwen3_vl" in mc._MIXED_MEDIA_ARCHES
    mx.random.seed(0)
    model = qwen3_vl.Model(config.ModelConfig(
        model_type="qwen3_vl", vocab_size=64, image_token_id=IMAGE, video_token_id=VIDEO, image_token_index=IMAGE,
        video_token_index=VIDEO, vision_start_token_id=START, vision_end_token_id=END,
        text_config=config.TextConfig(model_type="qwen3_vl", num_hidden_layers=2, hidden_size=32, intermediate_size=64,
                                      num_attention_heads=2, rms_norm_eps=1e-6, vocab_size=64, num_key_value_heads=1,
                                      head_dim=16, rope_theta=10000.0, max_position_embeddings=128,
                                      rope_scaling={"type": "mrope", "mrope_section": [4, 2, 2]}),
        vision_config=config.VisionConfig(depth=2, hidden_size=32, intermediate_size=64, out_hidden_size=32, num_heads=2,
                                          patch_size=16, num_position_embeddings=64, deepstack_visual_indexes=[0])))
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
