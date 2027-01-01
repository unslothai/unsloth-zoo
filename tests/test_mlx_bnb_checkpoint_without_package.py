# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A bitsandbytes 4-bit or 8-bit folder is unpacked for MLX without the bitsandbytes package, on Unsloth's stand-in."""

import json
import os
import platform
import subprocess
import sys

import pytest

pytest.importorskip("transformers")
pytest.importorskip("accelerate")
pytest.importorskip("mlx")

from mlx_simulation import mlx_is_simulated

if mlx_is_simulated():
    pytest.skip("needs real MLX: the subprocesses here do not get the torch shim", allow_module_level = True)

# The package may be installed where the tests run: Python's own finder does not see it there.
HIDE = """
import importlib.machinery as _m
_find, _dists = _m.PathFinder.find_spec, _m.PathFinder.find_distributions
_m.PathFinder.find_spec = lambda name, path = None, target = None: None if name == "bitsandbytes" and path is None else _find(name, path, target)
_m.PathFinder.find_distributions = lambda *a, **k: (d for d in _dists(*a, **k) if "bitsandbytes" not in str(getattr(d, "_path", "")).lower().rsplit("site-packages", 1)[-1])
"""
BODY = """
import json, os, shutil, sys, torch
os.environ["UNSLOTH_BNB_SHIM"] = "0"   # as on a Mac with MLX: `import unsloth` puts nothing in the package's place
import unsloth
os.environ["UNSLOTH_BNB_SHIM"] = "auto"
EIGHT = False
from unsloth_zoo.mlx import loader
from unsloth_zoo.stubs import bitsandbytes_stub
if not loader._bitsandbytes_is_stubbed(): bitsandbytes_stub.inject_into_sys_modules()
loader._load_mlx_tokenizer = lambda *a, **k: type("T", (), {"save_pretrained": lambda *a: None})()
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, LlamaConfig, LlamaForCausalLM
torch.manual_seed(0)
LlamaForCausalLM(LlamaConfig(vocab_size = 64, hidden_size = 96, intermediate_size = 160, num_hidden_layers = 2, num_attention_heads = 4,
    num_key_value_heads = 2, max_position_embeddings = 64)).save_pretrained("dense")
ids = (torch.arange(48).view(2, 24) * 7) % 64
with loader._lifted_bitsandbytes_stub(), loader._package_or_own_bitsandbytes(EIGHT):
    import bitsandbytes as bnb
    model = AutoModelForCausalLM.from_pretrained("dense", torch_dtype = torch.float32, device_map = {"": "cpu"},
        quantization_config = BitsAndBytesConfig(load_in_4bit = not EIGHT, load_in_8bit = EIGHT, bnb_4bit_quant_type = "nf4", bnb_4bit_use_double_quant = NESTED))
    kind = type(model.model.layers[0].mlp.up_proj).__name__
    model.save_pretrained("packed")
    if EIGHT: want = {n: p.data.cpu().float() * p.SCB.cpu().float()[:, None] / 127 for n, p in model.named_parameters() if getattr(p, "SCB", None) is not None}
    else: want = {n: bnb.functional.dequantize_4bit(p.data, p.quant_state).cpu().float() for n, p in model.named_parameters() if hasattr(p, "quant_state")}
out = loader._dequantize_bnb_to_tempdir(os.path.abspath("packed"), token = None, trust_remote_code = False, load_in_8bit = EIGHT)
from safetensors.torch import load_file
got = load_file(os.path.join(out, "model.safetensors"))
config = json.load(open(os.path.join(out, "config.json")))
far = max(float((got[n].float() - w).abs().max()) for n, w in want.items())
shutil.rmtree(out)
print("OUT " + json.dumps([kind, len(want), far, "quantization_config" in config, loader._bitsandbytes_is_stubbed()]))
"""


@pytest.mark.parametrize("nested, eight", [(True, False), (False, False), (False, True)])
def test_checkpoint_is_unpacked(tmp_path, nested, eight):
    out = _run(tmp_path, BODY.replace("NESTED", str(nested)).replace("EIGHT = False", f"EIGHT = {eight}"))
    kind, packed, far, still_quantized, stub_is_back = out
    assert kind == ("Linear8bitLt" if eight else "Linear4bit") and packed == 14 and far < 1e-4
    assert not still_quantized and stub_is_back


def test_nothing_of_the_stand_in_stays(tmp_path):
    """Three loads in threads and a failing one, with transformers' module for bitsandbytes imported before them."""
    start, pack = BODY.replace("NESTED", "True").split("out = loader._deq")[0].split("from transformers import", 1)
    body = """
import importlib.metadata, threading
import transformers.integrations.bitsandbytes as integration
import transformers.utils.import_utils as tu, accelerate.utils.imports as au
try: import peft.import_utils as pu
except ImportError: pu = None
from unsloth import bnb_shim
from unsloth_zoo import patching_utils
def version():
    try: return importlib.metadata.version("bitsandbytes")
    except importlib.metadata.PackageNotFoundError: return None
def state():
    return [version(), bnb_shim.is_active(), [type(f).__name__ for f in sys.meta_path], sorted(m for m in sys.modules if m.startswith("bitsandbytes")),
        loader._bitsandbytes_is_stubbed(), hasattr(integration, "bnb"), hasattr(patching_utils, "bnb"), os.environ.get("UNSLOTH_BNB_SHIM_CPU_CACHE"),
        tu.is_bitsandbytes_available(), pu and [pu.is_bnb_available(), pu.is_bnb_4bit_available()], au.is_bnb_available(), au.is_4bit_bnb_available()]
before = state()
from transformers import""" + pack + """
kept, errors = [], []
functional = loader._OWN_BITSANDBYTES_MODULES["bitsandbytes.functional"]
functional._keep_cpu_dense = lambda *a: kept.append(1)
def load(folder):
    try: shutil.rmtree(loader._dequantize_bnb_to_tempdir(os.path.abspath(folder), token = None, trust_remote_code = False))
    except Exception as error: errors.append(repr(error))
threads = [threading.Thread(target = load, args = ("packed",)) for _ in range(3)]
for t in threads: t.start()
for t in threads: t.join()
loaded = list(errors)
load("missing")
print("OUT " + json.dumps([before, state(), loaded, len(errors), len(kept)]))
"""
    before, after, loaded, failed, kept = _run(tmp_path, start + body)
    assert loaded == [] and failed == 1
    assert after == before
    assert kept == 0  # no second copy of the model in RAM


@pytest.mark.parametrize("env, load_in_8bit", [("0", False), ("auto", True)])
def test_switched_off_asks_for_the_package(tmp_path, env, load_in_8bit):
    body = f"""
import json, os, unsloth
os.environ["UNSLOTH_BNB_SHIM"] = "{env}"
from unsloth_zoo.mlx import loader
from unsloth_zoo.stubs import bitsandbytes_stub
if not loader._bitsandbytes_is_stubbed(): bitsandbytes_stub.inject_into_sys_modules()
try: got = loader._dequantize_bnb_to_tempdir("x", token = None, trust_remote_code = False, load_in_8bit = {load_in_8bit})
except ImportError as error: got = str(error)
print("OUT " + json.dumps(got))
"""
    assert "bitsandbytes" in _run(tmp_path, body, UNSLOTH_BNB_SHIM = "0", UNSLOTH_BNB_SHIM_INT8 = "0")


@pytest.mark.parametrize("version, mps, before, during", [
    ("2.14.1", True, None, "1"), ("2.14.1", True, "0", "1"), ("2.14.1", False, None, None),
    ("2.16.0", True, None, None), ("2.16.0", True, "0", "0"),
])
def test_old_torch_copies_one_weight_at_a_time_to_mps(monkeypatch, version, mps, before, during):
    import types
    from unittest import mock
    import torch
    import transformers
    from unsloth_zoo.mlx import loader

    seen = []
    def from_pretrained(*args, device_map, **kwargs):
        seen.append((device_map[""], os.environ.get("HF_DEACTIVATE_ASYNC_LOAD")))
        raise OSError("stop here")
    monkeypatch.delenv("HF_DEACTIVATE_ASYNC_LOAD", raising = False)
    if before is not None:
        monkeypatch.setenv("HF_DEACTIVATE_ASYNC_LOAD", before)
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    package = {"bitsandbytes": types.ModuleType("bitsandbytes")}
    monkeypatch.setattr(loader, "_package_or_own_bitsandbytes", lambda *a: mock.patch.dict(sys.modules, package))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", from_pretrained)
    with pytest.raises(OSError, match = "stop here"):
        loader._dequantize_bnb_to_tempdir("x", token = None, trust_remote_code = False)
    assert seen == [("mps" if mps else "cpu", during)]
    assert os.environ.get("HF_DEACTIVATE_ASYNC_LOAD") == before


@pytest.mark.skipif(not (sys.platform == "darwin" and platform.machine() == "arm64"), reason = "needs MLX on a Mac")
@pytest.mark.parametrize("eight", [False, True])
def test_mlx_loads_the_folder(tmp_path, eight):
    pytest.importorskip("mlx_lm")
    make = BODY.replace("NESTED", "True").replace("EIGHT = False", f"EIGHT = {eight}").split("out = loader._deq")[0] + """
import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
t = Tokenizer(models.WordLevel({f"w{i}": i for i in range(64)}, unk_token = "w0")); t.pre_tokenizer = pre_tokenizers.Whitespace()
PreTrainedTokenizerFast(tokenizer_object = t, unk_token = "w0", eos_token = "w1", pad_token = "w2").save_pretrained("packed")
with torch.no_grad(): np.save("want.npy", model(ids).logits.float().numpy())
print("OUT 0")
"""
    _run(tmp_path, make)
    load = """
import json
from unsloth import FastLanguageModel
import numpy as np, mlx.core as mx
model, _ = FastLanguageModel.from_pretrained("packed", max_seq_length = 64, load_in_4bit = False)
want = np.load("want.npy")
got = np.array(model(mx.array((np.arange(48).reshape(2, 24) * 7) % 64)).astype(mx.float32))
print("OUT " + json.dumps(float(np.linalg.norm(got - want) / np.linalg.norm(want))))
"""
    assert _run(tmp_path, load) < 0.05


# A load takes about 5 seconds. One hung until the CI job ended, which left no word on where.
STUCK_SECONDS = 300


def _run(tmp_path, body, **env):
    watch = f"import faulthandler; faulthandler.dump_traceback_later({STUCK_SECONDS}, exit = True)\n"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full = {k: v for k, v in os.environ.items() if not k.startswith(("UNSLOTH_BNB", "UNSLOTH_FORCE_GPU_PATH", "BNB_"))}
    full.update(HF_HUB_OFFLINE = "1", PYTHONPATH = os.pathsep.join([root, os.environ.get("PYTHONPATH", "")]), **env)
    p = subprocess.run([sys.executable, "-c", watch + HIDE + body], env = full, cwd = tmp_path, capture_output = True, text = True, timeout = STUCK_SECONDS + 60)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-9000:]
    return json.loads([line for line in p.stdout.splitlines() if line.startswith("OUT ")][-1][4:])
