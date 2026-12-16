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

"""FastLanguageModel.from_pretrained(<composite VLM checkpoint>, rope_scaling = {...}) on CPU: the GPU route scales the
text config (get_text_config()); the CPU route resolved and set the override on the top-level config, which the text
model never reads, so the explicit scaling silently did nothing (logits identical)."""

import importlib.util
import json
import os
import subprocess
import sys

import pytest

_PROBE = r"""
import json, sys, tempfile, torch
import unsloth
from unsloth import FastLanguageModel
from transformers import Gemma3Config, Gemma3ForConditionalGeneration
cfg = Gemma3Config(
    text_config = dict(vocab_size = 300, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                       num_attention_heads = 2, num_key_value_heads = 1, head_dim = 32, max_position_embeddings = 128,
                       sliding_window = 64, layer_types = ["sliding_attention", "full_attention"]),
    vision_config = dict(hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 2,
                         image_size = 28, patch_size = 14),
    mm_tokens_per_image = 4,
)
path = tempfile.mkdtemp()
torch.manual_seed(0)
Gemma3ForConditionalGeneration(cfg).save_pretrained(path)
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
backend = Tokenizer(models.WordLevel({"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, **{str(i): i for i in range(4, 300)}},
                                     unk_token = "<unk>"))
backend.pre_tokenizer = pre_tokenizers.Whitespace()
PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<bos>", eos_token = "<eos>",
                        unk_token = "<unk>").save_pretrained(path)
kwargs = dict(max_seq_length = 64, load_in_4bit = False, dtype = torch.float32)
plain, _ = FastLanguageModel.from_pretrained(path, **kwargs)
scaled, _ = FastLanguageModel.from_pretrained(path, rope_scaling = {"rope_type": "linear", "factor": 2.0}, **kwargs)
ids = torch.randint(5, 290, (1, 24), generator = torch.Generator().manual_seed(1))
with torch.no_grad():
    diff = float((plain(input_ids = ids).logits - scaled(input_ids = ids).logits).abs().max())
text = scaled.config.get_text_config()
rope = getattr(text, "rope_parameters", None) or getattr(text, "rope_scaling", None)
print("PROBE " + json.dumps({"diff": diff, "rope": str(rope)}))
"""


def test_explicit_rope_scaling_reaches_the_vlm_text_model(tmp_path):
    if importlib.util.find_spec("unsloth") is None:
        pytest.skip("needs unsloth (the CPU route's rope_scaling resolver lives there)")
    env = {k: v for k, v in os.environ.items() if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK", "UNSLOTH_FORCE_GPU_PATH")}
    env.update({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_CPU": "1", "HF_HUB_OFFLINE": "1"})
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    run = subprocess.run([sys.executable, "-c", _PROBE], capture_output = True, text = True, env = env,
                         timeout = 900, cwd = tmp_path)
    lines = [l for l in run.stdout.splitlines() if l.startswith("PROBE ")]
    assert lines, run.stdout[-2000:] + run.stderr[-4000:]
    result = json.loads(lines[-1][6:])
    assert result["diff"] > 1e-4, (
        f"rope_scaling = linear x2 changed the logits by {result['diff']}; text config RoPE {result['rope']}"
    )
