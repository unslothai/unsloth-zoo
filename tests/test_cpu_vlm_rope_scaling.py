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


# Llava has no causal LM class on transformers 4.x, so the CPU route loads its text model; an explicit rope_scaling
# must reach it, and max_seq_length past the window adds no automatic scaling (the GPU vision route adds none).
_LLAVA_PROBE = r"""
import json, tempfile, torch
import unsloth
from unsloth import FastLanguageModel
from transformers import LlavaConfig, LlavaForConditionalGeneration
cfg = LlavaConfig(
    text_config = dict(model_type = "llama", vocab_size = 300, hidden_size = 64, intermediate_size = 128,
                       num_hidden_layers = 2, num_attention_heads = 2, num_key_value_heads = 1,
                       max_position_embeddings = 128),
    vision_config = dict(model_type = "clip_vision_model", hidden_size = 32, intermediate_size = 64,
                         num_hidden_layers = 1, num_attention_heads = 2, image_size = 28, patch_size = 14,
                         projection_dim = 32),
    image_token_index = 299,
)
path = tempfile.mkdtemp()
torch.manual_seed(0)
LlavaForConditionalGeneration(cfg).save_pretrained(path)
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
backend = Tokenizer(models.WordLevel({"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{str(i): i for i in range(4, 300)}},
                                     unk_token = "<unk>"))
backend.pre_tokenizer = pre_tokenizers.Whitespace()
PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>", eos_token = "</s>",
                        unk_token = "<unk>").save_pretrained(path)
kwargs = dict(load_in_4bit = False, dtype = torch.float32)
plain, _ = FastLanguageModel.from_pretrained(path, max_seq_length = 64, **kwargs)
long, _ = FastLanguageModel.from_pretrained(path, max_seq_length = 512, **kwargs)
scaled, _ = FastLanguageModel.from_pretrained(path, max_seq_length = 64, rope_scaling = {"rope_type": "linear", "factor": 2.0}, **kwargs)
ids = torch.randint(5, 290, (1, 100), generator = torch.Generator().manual_seed(1))
with torch.no_grad():
    base = plain(input_ids = ids).logits
    out = {"long": float((base - long(input_ids = ids).logits).abs().max()),
           "scaled": float((base - scaled(input_ids = ids).logits).abs().max())}
print("PROBE " + json.dumps(out))
"""


def _run_probe(probe, tmp_path):
    pytest.importorskip("unsloth", reason = "the CPU route's rope_scaling resolver lives in unsloth")
    env = {k: v for k, v in os.environ.items() if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK", "UNSLOTH_FORCE_GPU_PATH")}
    env.update({"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_FORCE_CPU": "1", "HF_HUB_OFFLINE": "1"})
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    run = subprocess.run([sys.executable, "-c", probe], capture_output = True, text = True, env = env,
                         timeout = 900, cwd = tmp_path)
    lines = [line for line in run.stdout.splitlines() if line.startswith("PROBE ")]
    assert lines, run.stdout[-2000:] + run.stderr[-4000:]
    return json.loads(lines[-1][6:])


def test_explicit_rope_scaling_reaches_the_vlm_text_model(tmp_path):
    result = _run_probe(_PROBE, tmp_path)
    assert result["diff"] > 1e-4, (
        f"rope_scaling = linear x2 changed the logits by {result['diff']}; text config RoPE {result['rope']}"
    )


def test_llava_text_model_fallback_takes_rope_scaling_and_no_automatic_scaling(tmp_path):
    result = _run_probe(_LLAVA_PROBE, tmp_path)
    assert result["scaled"] > 1e-4, result
    assert result["long"] == 0.0, result
