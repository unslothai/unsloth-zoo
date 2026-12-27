# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A model imported after gpt-oss trains with its own attention mask. Subprocess: the import order matters."""
import subprocess
import sys

import pytest

_SETUP = r"""
import os, sys
os.environ["UNSLOTH_ALLOW_CPU"] = "1"
os.environ["UNSLOTH_MODEL_NAME"] = "unsloth/gpt-oss-20b"
os.environ["UNSLOTH_COMPILE_DISABLE"] = "0"
os.environ["UNSLOTH_ENABLE_FLEX_ATTENTION"] = "1"
import torch
torch.compile = lambda model = None, *a, **k: (lambda fn: fn) if model is None else model
if not torch.cuda.is_available():  # unsloth_zoo has no flex attention where it sees no graphics card
    import types
    torch.cuda.memory.mem_get_info = lambda *a, **k: (0, 80 * 1024**3)
    torch.cuda.device_count = lambda: 1
    torch.cuda.get_device_capability = lambda *a, **k: (8, 0)
    torch.cuda.get_device_properties = lambda *a, **k: types.SimpleNamespace(
        major = 8, minor = 0, total_memory = 80 * 1024**3, multi_processor_count = 108, name = "stub")
import unsloth_zoo
from unsloth_zoo.temporary_patches import gpt_oss
from unsloth_zoo.temporary_patches.misc import patch_transformers_masks
patch_transformers_masks()
LATER = "transformers.models.qwen3.modeling_qwen3"
assert LATER not in sys.modules, "the test needs Qwen3 to be imported after the gpt-oss patch"
gpt_oss.patch_GptOssAttention()
gpt_oss.patch_GptOssModel()
gpt_oss._GPT_OSS_FLEX_SINK_ATTENTION_INSTALLED = True
import transformers.masking_utils as masking_utils
from transformers.models.qwen3 import modeling_qwen3
from transformers import Qwen3Config
assert modeling_qwen3.create_causal_mask is masking_utils.create_causal_mask
assert masking_utils.__patched_causal_mask__
torch.manual_seed(0)
config = Qwen3Config(
    hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
    num_key_value_heads = 2, head_dim = 8, vocab_size = 64, max_position_embeddings = 64,
    pad_token_id = 0, bos_token_id = 1, eos_token_id = 2,
)
config._attn_implementation = "sdpa"
model = modeling_qwen3.Qwen3ForCausalLM(config).float().train()
def logits(ids, **kwargs):
    embeds = model.get_input_embeddings()(torch.tensor(ids)).detach().requires_grad_(True)
    return model(inputs_embeds = embeds, use_cache = False, **kwargs).logits.detach()
first, second = [5, 6, 7, 8, 9], [10, 11, 12, 13]
alone = [logits([first])[0], logits([second])[0]]
def close(name, got, want):
    worst = (got - want).abs().max().item()
    assert worst < 1e-4, (name, worst)
"""

_PACKED = _SETUP + r"""
got = logits([first + second], position_ids = torch.tensor([list(range(5)) + list(range(4))]))[0]
close("first document", got[:5], alone[0])
close("second document", got[5:], alone[1])
print("MASK_OK")
"""

_LEFT_PADDED = _SETUP + r"""
mask = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 1, 1]])
got = logits([first, [0] + second], attention_mask = mask, position_ids = torch.tensor([[0, 1, 2, 3, 4], [0, 0, 1, 2, 3]]))
close("full row", got[0], alone[0])
close("padded row", got[1, 1:], alone[1])
print("MASK_OK")
"""


@pytest.mark.parametrize("script", [_PACKED, _LEFT_PADDED], ids = ["packed", "left_padded"])
def test_a_model_imported_after_gpt_oss_keeps_its_own_mask(script):
    proc = subprocess.run([sys.executable, "-c", script], capture_output = True, text = True, timeout = 600)
    assert proc.returncode == 0 and "MASK_OK" in proc.stdout, proc.stdout[-2000:] + proc.stderr[-4000:]
