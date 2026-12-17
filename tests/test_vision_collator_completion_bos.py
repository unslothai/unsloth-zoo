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

"""Prompt-completion rows: completion labels are the answer tokens only; MllamaProcessor prepends BOS to any text."""
import types

import pytest

pytest.importorskip("transformers")
import torch
from PIL import Image

from unsloth_zoo.vision_utils import UnslothVisionDataCollator

TINY = "hf-tiny-v2/tiny-random-MllamaForConditionalGeneration"
# Llama 3.2 Vision Instruct's layout; the tiny checkpoint ships no chat template
CHAT_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m['role'] }}<|end_header_id|>\n\n"
    "{% for c in m['content'] %}{% if c['type'] == 'image' %}<|image|>{% else %}{{ c['text'] }}{% endif %}{% endfor %}"
    "<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
)


def _collator():
    from transformers import AutoConfig, AutoProcessor
    try:
        processor = AutoProcessor.from_pretrained(TINY)
        config = AutoConfig.from_pretrained(TINY)
    except OSError as e:  # config or API breaks must fail
        pytest.skip(reason = f"{TINY} not downloadable (Hub or network unavailable): {e}")
    processor.chat_template = CHAT_TEMPLATE
    model = types.SimpleNamespace(
        config = config, max_seq_length = 256,
        get_input_embeddings = lambda: types.SimpleNamespace(weight = torch.empty(0, dtype = torch.float32)),
    )
    return processor, UnslothVisionDataCollator(model, processor)


@pytest.mark.parametrize("with_image", [True, False])
def test_mllama_completion_labels_have_no_bos(with_image):
    processor, collator = _collator()
    tok = processor.tokenizer
    answers = ["A red square.", "Blue."]
    image = Image.new("RGB", (32, 32), (255, 0, 0))
    content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": "Describe."}]
    examples = [
        {"prompt": [{"role": "user", "content": content}],
         "completion": [{"role": "assistant", "content": [{"type": "text", "text": a}]}],
         "images": [image] if with_image else []}
        for a in answers
    ]
    batch = collator(examples)
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    for j, answer in enumerate(answers):
        ids, labels = batch["input_ids"][j], batch["labels"][j]
        # Trained on exactly what the model must generate after the assistant header
        assert ids[labels != -100].tolist() == tok(answer, add_special_tokens = False)["input_ids"] + [eot]
        assert int((ids == tok.bos_token_id).sum()) == 1
