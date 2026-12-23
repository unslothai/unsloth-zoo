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

"""Gemma 3 with vision trains on text rows without token_type_ids; a step with images still needs them."""

import inspect
import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
modeling_gemma3 = pytest.importorskip("transformers.models.gemma3.modeling_gemma3")
_STOCK = getattr(modeling_gemma3, "create_causal_mask_mapping", None)
_STOCK = getattr(_STOCK, "_unsloth_original", _STOCK)  # another test may have loaded the patches already
_REFUSES = _STOCK is not None and "`token_type_ids` is required" in inspect.getsource(_STOCK)
refusing = pytest.mark.skipif(not _REFUSES, reason = "this Transformers version accepts text rows itself")

_MODEL = r'''
import torch
from transformers import Gemma3Config, Gemma3ForConditionalGeneration

def tiny():
    size = dict(hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 2)
    config = Gemma3Config(
        text_config = dict(size, num_key_value_heads = 1, head_dim = 16, vocab_size = 64, sliding_window = 8),
        vision_config = dict(size, image_size = 28, patch_size = 14), mm_tokens_per_image = 4,
        image_token_index = 60, boi_token_index = 61, eoi_token_index = 62,
    )
    torch.manual_seed(0)
    return Gemma3ForConditionalGeneration(config).train()

def text_batch():
    ids = (torch.arange(24) * 7 % 49 + 1).view(2, 12)
    mask = torch.ones_like(ids)
    mask[0, :3] = 0
    return dict(input_ids = ids, attention_mask = mask)
'''
exec(_MODEL)


@pytest.fixture
def patched(monkeypatch):
    from unsloth_zoo.temporary_patches.gemma3_text_rows import patch_gemma3_text_rows

    if _STOCK is not None:
        monkeypatch.setattr(modeling_gemma3, "create_causal_mask_mapping", _STOCK)
    return patch_gemma3_text_rows


def _grads(model, batch, seen = None):
    model.zero_grad()
    seen = batch["attention_mask"].bool() if seen is None else seen
    logits = model(**batch).logits
    logits[seen].float().square().mean().backward()
    return logits.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_a_text_step_trains_and_equals_zero_token_type_ids(patched):
    model, batch = tiny(), text_batch()
    if _REFUSES:
        with pytest.raises(ValueError, match = "token_type_ids"):
            model(**batch)
    assert patched() is _REFUSES
    assert patched() is False  # idempotent
    logits, grads = _grads(model, batch)
    zero_logits, zero_grads = _grads(model, dict(batch, token_type_ids = torch.zeros_like(batch["input_ids"])))
    seen = batch["attention_mask"].bool()
    assert torch.equal(logits[seen], zero_logits[seen])
    assert grads.keys() == zero_grads.keys() and all(torch.equal(grads[n], zero_grads[n]) for n in grads)


def test_a_text_step_equals_the_plain_causal_mask_written_by_hand(patched):
    patched()
    model, batch = tiny(), text_batch()
    model.set_attn_implementation("eager")
    seen = batch["attention_mask"].bool()
    width = seen.shape[1]
    back = torch.arange(width)[:, None] - torch.arange(width)[None]  # how far back each token looks
    masks = {}
    for name, reach in (("full_attention", width), ("sliding_attention", 8)):  # 8 = sliding_window
        sees = ((back >= 0) & (back < reach))[None, None] & seen[:, None, None]
        masks[name] = torch.zeros(sees.shape).masked_fill(~sees, torch.finfo(torch.float32).min)
    logits, grads = _grads(model, batch)
    by_hand, hand_grads = _grads(model, dict(batch, attention_mask = masks), seen)
    torch.testing.assert_close(logits[seen], by_hand[seen])
    assert grads.keys() == hand_grads.keys()
    for name in grads:
        torch.testing.assert_close(grads[name], hand_grads[name])


@refusing
def test_an_image_step_without_the_ids_is_still_refused(patched):
    patched()
    batch = text_batch()
    batch["input_ids"][:, 4:8] = 60
    with pytest.raises(ValueError, match = "token_type_ids"):
        tiny()(**batch, pixel_values = torch.zeros(2, 3, 28, 28))


def test_the_cpu_backend_patches_gemma3_once_its_module_is_loaded(patched, monkeypatch):
    from unsloth_zoo.cpu.runtime import apply_cpu_security_patches

    name = modeling_gemma3.__name__
    monkeypatch.delitem(sys.modules, name)
    assert "patch_gemma3_text_rows" not in apply_cpu_security_patches()
    assert name not in sys.modules  # a CPU import of Unsloth stays free of it
    monkeypatch.setitem(sys.modules, name, modeling_gemma3)
    assert "patch_gemma3_text_rows" in apply_cpu_security_patches()
    fn = getattr(modeling_gemma3, "create_causal_mask_mapping", None)
    assert hasattr(fn, "_unsloth_original") is _REFUSES


_CHILD = r'''
import contextlib, inspect, io, json, os
os.environ["UNSLOTH_COMPILE_LOCATION"] = "unsloth_compiled_cache"
import unsloth_zoo
from unsloth_zoo.compiler import unsloth_compile_transformers
from unsloth_zoo.temporary_patches.common import TEMPORARY_PATCHES
for patch in TEMPORARY_PATCHES:
    if patch.__name__ == "patch_gemma3_text_rows": patch()
with contextlib.redirect_stdout(io.StringIO()):
    unsloth_compile_transformers(
        model_type = "gemma3", fast_lora_forwards = False, import_from_cache = False, disable = False, supports_sdpa = [None],
    )
''' + _MODEL.replace("from transformers import Gemma3Config, Gemma3ForConditionalGeneration", "from transformers import Gemma3Config\nfrom transformers.models.gemma3.modeling_gemma3 import Gemma3ForConditionalGeneration") + r'''
model = tiny()
loss = model(**text_batch(), labels = text_batch()["input_ids"]).loss
loss.backward()
print("@@@" + json.dumps({"module": inspect.unwrap(type(model).forward).__code__.co_filename, "loss": float(loss)}))
'''


def test_the_compiled_model_trains_on_text_rows(tmp_path):
    env = dict(os.environ, UNSLOTH_ALLOW_CPU = "1", TORCHDYNAMO_DISABLE = "1", CUDA_VISIBLE_DEVICES = "")
    env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(os.path.dirname(os.path.abspath(__file__))), env.get("PYTHONPATH", "")])
    done = subprocess.run([sys.executable, "-c", _CHILD], cwd = tmp_path, env = env, capture_output = True, text = True, timeout = 600)
    line = next((x[3:] for x in done.stdout.splitlines() if x.startswith("@@@")), None)
    assert line, done.stderr[-3000:]
    out = json.loads(line)
    assert "unsloth_compiled_module_gemma3" in out["module"] and out["loss"] > 0
