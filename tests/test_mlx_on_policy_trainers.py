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

"""On-policy MLX training with real arrays."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

mx = pytest.importorskip("mlx.core", reason="needs real MLX")
nn = pytest.importorskip("mlx.nn", reason="needs real MLX")

from mlx_simulation import mlx_is_simulated  # noqa: E402

if mlx_is_simulated():
    pytest.skip("needs real MLX, the torch shim is installed", allow_module_level=True)

from unsloth_zoo.mlx.distill import place_column_images, row_images  # noqa: E402
from unsloth_zoo.mlx.grpo import _trl_multimodal_messages  # noqa: E402


def test_hidden_state_scoring_keeps_qwen3s_deepstack_features_in_eval_mode():
    from mlx_vlm.models.base import InputEmbeddingsFeatures
    from unsloth_zoo.mlx import compile as mc, utils

    seen, levels = mx.array([[False, True, True]]), [mx.ones((2, 4)), mx.zeros((2, 4))]
    embed = mc._qwen3_batch_embedding_adapter(lambda *_, **__: InputEmbeddingsFeatures(mx.zeros((1, 3, 4)), None, seen, levels))
    features = embed(SimpleNamespace(training=False))
    assert utils._unpack_embed_result(features, None)[1]["deepstack_visual_embeds"] is levels
    assert features.to_dict()["deepstack_visual_embeds"] is None  # a generation prompt carries the compact state instead


def test_distillation_media_stays_with_its_row(monkeypatch):
    from unsloth_zoo.mlx import distill as vision, grpo
    from unsloth_zoo.mlx.preference import _media_inputs

    clip = vision._AudioClip(np.ones(16), 16000)
    frames = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    monkeypatch.setattr("unsloth_zoo.mlx.preference._extract_vlm_audio", lambda row, *a: [clip] if "audio" in row else [])
    video = {"prompt": [{"role": "user", "content": [{"type": "video", "video": frames, "fps": 2}]}]}
    audio = {"prompt": [{"role": "user", "content": [{"type": "audio"}]}], "audio": clip}
    for unused in ({"pixel_values": 1}, {"messages": audio["prompt"]}):
        with pytest.raises(ValueError, match="not read there"):
            vision.row_images({**video, **unused}, SimpleNamespace())
    for rates in ((4, None), (None, 4)):
        parts = [{"type": "video", "video": frames, "fps": fps} for fps in rates]
        clips = vision.row_images({"prompt": [{"role": "user", "content": parts}]}, SimpleNamespace(fps=2))
        assert [clip.fps for clip in clips] == [fps or 2 for fps in rates]
    rows = [vision.row_images(row, SimpleNamespace()) for row in (video, audio)]
    fields = _media_inputs(rows)
    assert fields["all_images"] == [[], []] and not fields["all_videos"][1]
    assert np.array_equal(fields["all_videos"][0][0], frames)
    ids, timing = np.array([[2, 3]]), "_unsloth_second_per_grid_ts"

    def inputs(*args, **kwargs):
        if len(args[1]) == 2:
            assert kwargs["all_audio"] == [[], [clip]]
            raise RuntimeError("both rows")
        return {"input_ids": ids, timing: (0.5,)}

    monkeypatch.setattr("unsloth_zoo.mlx.preference._processor_vlm_inputs", inputs)
    with pytest.raises(RuntimeError, match="both rows"):
        grpo._prompt_inputs(None, ["video", "audio"], rows)
    assert grpo._encode_grpo_text(None, "video", rows[0], None)[3]["second_per_grid_ts"].tolist() == [0.5]
    monkeypatch.setattr("unsloth_zoo.mlx.preference._prepare_vlm_batch_for_compile", lambda batch, _, **kw: batch)
    assert grpo._grpo_vision_batch(None, {}, ids, np.array([[2, 2]]), [("video", rows[0])])[timing] == (0.5,)


def test_distillation_slots():
    prompt = [{"role": "user", "content": [{"image": "old"}]}]
    assert _trl_multimodal_messages(prompt, 1) == prompt
    slot = {"type": "image", "resized_height": 112, "resized_width": 112}
    bare = {"prompt": [{"role": "user", "content": [slot]}], "image": Image.new("RGB", (56, 56))}
    assert row_images(bare)[0].size == (112, 112)
    turns = [{"role": "user", "content": "look"}, {"role": "tool", "content": [{"type": "image"}]}]
    bound = place_column_images({"messages": turns, "images": ["user", "tool"]})
    assert [t["content"][0]["image"] for t in bound["messages"]] == ["user", "tool"]
    for kind in ("image", "video"):
        shape = (8, 8, 3) if kind == "image" else (4, 3, 8, 8)
        items = [np.full(shape, n, np.uint8) for n in (1, 2, 3)]
        if kind == "image":
            items = list(map(Image.fromarray, items))
        slots = [{"type": kind, kind: items[0]}, {"type": kind}]
        for role, order in (("assistant", slots), ("assistant", slots[::-1]), ("tool", slots)):
            for column in (items[1:], items[1:2], items):
                turns = [{"role": role, "content": order}, {"role": "user", "content": "what?"}]
                row = {"prompt": turns, "completion": "a", kind + "s": tuple(column) if kind == "image" else column}
                if len(column) == 3:
                    with pytest.raises(ValueError, match=kind):
                        row_images(row, SimpleNamespace())
                    continue
                want = [2, 3] if len(column) == 2 else [1, 2] if order is slots else [2, 1]
                assert [np.asarray(x).flat[0] for x in row_images(row, SimpleNamespace())] == want
                parts = place_column_images(row)["prompt"][0]["content"]
                assert [np.asarray(x[kind]).flat[0] for x in parts] == want


def test_distillation_preserves_both_media():
    for color, value in (("red", 1), ("blue", 1), ("red", 2)):
        image = Image.new("RGB", (32, 32), color)
        frames = np.full((4, 32, 32, 3), value, dtype=np.uint8)
        parts = [{"type": "video", "video": frames}, {"type": "image", "image": image}]
        row = {"prompt": [{"role": "user", "content": parts}]}
        still, clip = row_images(row, SimpleNamespace(model_type="gemma4"))
        assert np.array_equal(still, image) and np.array_equal(clip.frames, frames)
        earlier = {"role": "tool", "content": [parts[1]]}
        later = Image.new("RGB", (32, 32), "green")
        both = {"prompt": [earlier, {"role": "user", "content": parts[:1]}], "images": [later]}
        assert row_images(both, SimpleNamespace(model_type="gemma4"))[:2] == (image, later)
        both["prompt"][1]["content"].append({"type": "text", "text": "<image>"})
        assert row_images(both, SimpleNamespace(model_type="gemma4"))[:2] == (image, later)
        with pytest.raises(ValueError, match="cannot encode both"):
            row_images(row, SimpleNamespace(model_type="phi4mm"))


@pytest.mark.parametrize("family", ["gemma4", "gemma4_unified"])
def test_gemma4_checks_each_image_count_before_expansion(family):
    from unsloth_zoo.mlx.utils import _processor_vlm_inputs

    processor = SimpleNamespace(image_token="<i>", model_type=family)
    for n in (1, 2):
        with pytest.raises(ValueError, match="row 1 .*image markers"):
            _processor_vlm_inputs(processor, ["ok", "<i>" * n, "<i>" * (3 - n)], [[], [1] * (3 - n), [2] * n], None)


def test_image_prompts_carry_earlier_tool_turns():
    call = {"role": "assistant", "tool_calls": [{"function": {"name": "look", "arguments": {}}}]}
    turns = _trl_multimodal_messages([{"role": "user", "content": "see"}, call, {"role": "tool", "content": "a cat"}], 1)
    assert turns[0]["content"] == [{"type": "image"}, {"type": "text", "text": "see"}]
    assert turns[1] == call and turns[2] == {"role": "tool", "content": [{"type": "text", "text": "a cat"}]}
