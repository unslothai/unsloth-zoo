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
"""Gemma 4 with a bidirectional image mask (26B, 31B): images without mm_token_type_ids get the mask that the processor's marks give."""

import pytest

torch = pytest.importorskip("torch")
modeling_gemma4 = pytest.importorskip("transformers.models.gemma4.modeling_gemma4")

IMAGE, VIDEO = 60, 61


@pytest.fixture
def forward(monkeypatch):
    from unsloth_zoo.temporary_patches.gemma4_moe import patch_gemma4_grpo_hidden_states

    cls = modeling_gemma4.Gemma4ForConditionalGeneration
    seen = {}

    def stock(self, input_ids = None, past_key_values = None, mm_token_type_ids = None, **kwargs):
        seen["ids"] = mm_token_type_ids
        return seen

    monkeypatch.setattr(cls, "forward", stock)
    monkeypatch.setattr(cls, "_unsloth_grpo_hidden_states_patched", False, raising = False)
    monkeypatch.delenv("UNSLOTH_RETURN_HIDDEN_STATES", raising = False)
    patch_gemma4_grpo_hidden_states()

    class Model:
        config = type("Config", (), dict(image_token_id = IMAGE, video_token_id = VIDEO))
        training = True

    def call(training = True, **kwargs):
        model = Model()
        model.training = training
        return cls.forward(model, **kwargs)["ids"]

    return call


IDS = torch.tensor([[5, IMAGE, IMAGE, 7, VIDEO, VIDEO, 9]])
MARKS = [[0, 1, 1, 0, 2, 2, 0]]


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("pixels", ["pixel_values", "pixel_values_videos"])
def test_missing_marks_come_from_the_image_and_video_tokens(forward, pixels, training):
    assert forward(training, input_ids = IDS, **{pixels: torch.zeros(1)}).tolist() == MARKS


def test_text_steps_and_given_marks_stay_as_they_were(forward):
    assert forward(input_ids = IDS).tolist() == [[0] * 7]
    assert forward(inputs_embeds = torch.zeros(1, 7, 4)).tolist() == [[0] * 7]
    assert forward(False, input_ids = IDS) is None
    given = torch.tensor(MARKS)
    assert forward(input_ids = IDS, mm_token_type_ids = given, pixel_values = torch.zeros(1)) is given


def test_embeddings_with_images_are_not_marked_as_text(forward):
    # Nothing here says where the image is, so Transformers decides (5.5 stops with a clear error).
    assert forward(inputs_embeds = torch.zeros(1, 7, 4), pixel_values = torch.zeros(1)) is None


def test_a_chunk_after_a_cache_is_not_marked(forward):
    # Marks of the chunk alone would sit at the wrong positions and let text see the image after it.
    assert forward(False, input_ids = IDS, past_key_values = object(), pixel_values = torch.zeros(1)) is None
    assert forward(input_ids = IDS, past_key_values = object(), pixel_values = torch.zeros(1)).tolist() == [[0] * 7]


def _tiny():
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    size = dict(hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 2, num_key_value_heads = 1)
    config = Gemma4Config(
        text_config = dict(
            size, head_dim = 16, vocab_size = 64, vocab_size_per_layer_input = 64, hidden_size_per_layer_input = 0, sliding_window = 16,
            layer_types = ["sliding_attention", "full_attention"], num_kv_shared_layers = 0, use_bidirectional_attention = "vision",
        ),
        vision_config = dict(
            size, head_dim = 16, patch_size = 4, pooling_kernel_size = 2, position_embedding_size = 16, default_output_length = 4,
        ),
        image_token_id = IMAGE, video_token_id = VIDEO, boi_token_id = 62, eoi_token_id = 63, audio_token_id = 59,
    )
    torch.manual_seed(0)
    return Gemma4ForConditionalGeneration(config)


def test_an_image_step_without_marks_equals_the_step_with_them(monkeypatch):
    from unsloth_zoo.temporary_patches.gemma4_moe import patch_gemma4_grpo_hidden_states

    cls = modeling_gemma4.Gemma4ForConditionalGeneration
    monkeypatch.setattr(cls, "forward", getattr(cls.forward, "__wrapped__", cls.forward) if getattr(cls, "_unsloth_grpo_hidden_states_patched", False) else cls.forward)
    monkeypatch.setattr(cls, "_unsloth_grpo_hidden_states_patched", False, raising = False)
    monkeypatch.delenv("UNSLOTH_RETURN_HIDDEN_STATES", raising = False)
    patch_gemma4_grpo_hidden_states()
    model = _tiny().train()
    side = torch.arange(4)
    ids = torch.tensor([[5, 62, IMAGE, IMAGE, IMAGE, IMAGE, 63, 7, 8, 9]])
    batch = dict(
        input_ids = ids, attention_mask = torch.ones_like(ids), pixel_values = torch.rand(1, 16, 48, generator = torch.Generator().manual_seed(1)),
        image_position_ids = torch.stack(torch.meshgrid(side, side, indexing = "xy"), -1).reshape(1, 16, 2),
    )
    marks = (ids == IMAGE).long()
    wanted = model(**batch, mm_token_type_ids = marks).logits
    assert not torch.allclose(wanted, model(**batch, mm_token_type_ids = torch.zeros_like(ids)).logits)  # zeros are another mask
    assert torch.equal(model(**batch).logits, wanted)
