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

"""One `_supports_sdpa = False` in a modeling file must not drop every attention module in it to stock code.

transformers 5.20 added Gemma 4's audio tower (`_supports_sdpa = False`) to modeling_gemma4.py and 5.22 set
Gemma 2 to `_supports_sdpa = False` (SDPA drops its softcap). The compiler checked the marker over the whole
file, so Gemma4TextAttention and Gemma2Attention lost Unsloth's attention patch. Modules that only dispatch
through ALL_ATTENTION_FUNCTIONS run whatever their config selected, so they keep the patch, and the patched
forward must give the stock module's logits (eager, softcap kept)."""

import json
import os
import subprocess
import sys

import pytest

_CHILD = r'''
import contextlib, copy, importlib, io, json, re, sys
import torch
from unsloth_zoo.compiler import unsloth_compile_transformers

model_type, class_name = sys.argv[1:3]
modeling = importlib.import_module(f"transformers.models.{model_type}.modeling_{model_type}")
source = open(modeling.__file__).read()

model = None
if class_name:
    from transformers import AutoConfig
    cfg = AutoConfig.for_model(model_type)
    for key, value in dict(
        vocab_size = 128, hidden_size = 32, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 8, intermediate_size = 64, query_pre_attn_scalar = 8,
        sliding_window = 4,
    ).items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = getattr(modeling, class_name)(copy.deepcopy(cfg)).eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    ids = torch.randint(3, 120, (2, 12), generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        stock = model(input_ids = ids).logits

buf = io.StringIO()
supports_sdpa = [None]
with contextlib.redirect_stdout(buf):
    unsloth_compile_transformers(
        model_type = model_type, fast_lora_forwards = False, fullgraph = True,
        import_from_cache = False, disable = False, supports_sdpa = supports_sdpa,
    )
out = {
    "fast": sorted(set(re.findall(r"Fast Attention patch for (\w+)\.", buf.getvalue()))),
    "file_false": "_supports_sdpa = False" in source,
    "supports_sdpa": supports_sdpa[0],
}
if model is not None:
    patched = getattr(modeling, class_name)(copy.deepcopy(cfg)).eval()
    patched.load_state_dict(state)
    attn = [type(m).__name__ for m in patched.modules() if type(m).__name__.endswith("Attention")
            and (getattr(type(m).forward, "__module__", "") or "").startswith("unsloth")]
    with torch.no_grad():
        out["maxdiff"] = (patched(input_ids = ids).logits - stock).abs().max().item()
    out["runtime_patched"] = sorted(set(attn))
print("@@@" + json.dumps(out))
'''


def _run(tmp_path, model_type, class_name = ""):
    pytest.importorskip(f"transformers.models.{model_type}.modeling_{model_type}")
    env = dict(os.environ)
    env.update(
        UNSLOTH_ALLOW_CPU = "1", UNSLOTH_ZOO_DISABLE_GPU_INIT = "1",
        UNSLOTH_COMPILE_DISABLE = "1", UNSLOTH_COMPILE_LOCATION = "unsloth_compiled_cache",
    )
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.pathsep.join(
        [repo_root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, model_type, class_name],
        cwd = str(tmp_path), env = env, capture_output = True, text = True, timeout = 1800,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    line = [row for row in result.stdout.splitlines() if row.startswith("@@@")]
    assert line, result.stdout[-4000:] + result.stderr[-4000:]
    return json.loads(line[-1][3:])


def test_dispatches_attention_at_runtime():
    from unsloth_zoo.compiler import _dispatches_attention_at_runtime

    assert _dispatches_attention_at_runtime(
        "attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager)"
    )
    # A direct SDPA call still needs the file to allow SDPA.
    assert not _dispatches_attention_at_runtime(
        "ALL_ATTENTION_FUNCTIONS\nout = torch.nn.functional.scaled_dot_product_attention(q, k, v)"
    )
    assert not _dispatches_attention_at_runtime("attn = torch.softmax(q @ k.T, -1)")


def test_gemma4_text_attention_keeps_fast_patch(tmp_path):
    out = _run(tmp_path, "gemma4")
    assert "Gemma4TextAttention" in out["fast"], out
    assert out["supports_sdpa"] is True, out


def test_gemma2_attention_keeps_fast_patch_and_softcap(tmp_path):
    out = _run(tmp_path, "gemma2", "Gemma2ForCausalLM")
    assert "Gemma2Attention" in out["fast"], out
    assert "Gemma2Attention" in out["runtime_patched"], out
    # The patch only wraps the dispatcher, so eager (with the attention softcap) gives the stock logits.
    assert out["maxdiff"] == 0.0, out


def test_llama_attention_unchanged(tmp_path):
    out = _run(tmp_path, "llama")
    assert "LlamaAttention" in out["fast"], out
    assert out["supports_sdpa"] is True, out
