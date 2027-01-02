# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Our package asks for no torch on Apple Silicon: response masking, pictures and the row order work without it."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = '''
import importlib.machinery, json, sys, types

if sys.argv[1] == "without":
    find = importlib.machinery.PathFinder.find_spec
    def find_spec(name, *args, **kwargs):
        if name.split(".")[0] in ("torch", "torchvision", "torchao", "accelerate", "peft", "trl"):
            return None
        return find(name, *args, **kwargs)
    importlib.machinery.PathFinder.find_spec = staticmethod(find_spec)

# Without __init__, which imports torch where there is no MLX.
package = types.ModuleType("unsloth_zoo")
package.__path__ = [sys.argv[2]]
sys.modules["unsloth_zoo"] = package
from unsloth_zoo import dataset_utils, vision_utils

assert (dataset_utils.torch is None) == (sys.argv[1] == "without")
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

words = ["<unk>", "<eos>", "<user>", "<assistant>", "what", "is", "this", "a", "cat", "dog", "no"]
inner = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token = "<unk>"))
inner.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tokenizer = PreTrainedTokenizerFast(tokenizer_object = inner, unk_token = "<unk>", eos_token = "<eos>")
tokenizer.add_special_tokens({"additional_special_tokens": ["<user>", "<assistant>"]})
tokenizer.chat_template = "{% for m in messages %}<{{ m['role'] }}> {{ m['content'] }} <eos> {% endfor %}"
chat = [dict(role = role, content = text) for role, text in
        (("user", "what is this"), ("assistant", "a cat"), ("user", "a dog"), ("assistant", "no a cat"))]
ids = tokenizer(tokenizer.apply_chat_template(chat, tokenize = False)).input_ids
out = {"ids": ids}
for name, kwargs in (
    ("given", dict(instruction_part = "<user>", response_part = "<assistant>")),
    ("last", dict(instruction_part = "<user>", response_part = "<assistant>", last_response_only = True)),
    ("without_a_word", dict(instruction_part = "<user>", response_part = "<assistant>", mask_out_tokens = ["cat"])),
):
    mask = dataset_utils.train_on_responses_only(None, tokenizer = tokenizer, return_function = True, **kwargs)
    out[name] = mask({"input_ids": [ids], "attention_mask": [[1] * len(ids)]})["labels"][0]
import base64, io
from PIL import Image

file = io.BytesIO()
Image.new("RGB", (60, 60), (200, 10, 10)).save(file, "PNG")
pictures = [Image.open(file), "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()]
out["pictures"] = [list(vision_utils.fetch_image({"type": "image", "image": x}).size) for x in pictures]
print("OUT" + json.dumps(out))
'''


def _run(torch, tmp_path):
    script = tmp_path / "script.py"
    script.write_text(SCRIPT, encoding = "utf-8")
    zoo = Path(__file__).resolve().parents[1] / "unsloth_zoo"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "-1", PYTHONIOENCODING = "utf-8")
    done = subprocess.run([sys.executable, str(script), torch, str(zoo)], env = env, capture_output = True, text = True, encoding = "utf-8")
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.split("OUT", 1)[1])


def test_response_masking_and_pictures_without_torch(tmp_path):
    pytest.importorskip("PIL")
    got = _run("without", tmp_path)
    ids = got["ids"]
    answers = [i for i, x in enumerate(got["given"]) if x != -100]
    assert answers and all(got["given"][i] == ids[i] for i in answers) and len(answers) < len(ids)
    assert 0 < sum(x != -100 for x in got["last"]) < len(answers)
    assert 8 not in got["without_a_word"] and 7 in got["without_a_word"]
    try:
        import torch  # noqa: F401
    except ImportError:
        return
    assert got == _run("with", tmp_path)


def test_the_row_order_is_that_of_torch(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("mlx.core")
    from unsloth_zoo.mlx.utils import _torch_randperm_order

    cases = [(n, seed) for n in (0, 1, 2, 7, 1000) for seed in (None, 0, 3407, 2**32 - 1, 2**32 + 5, -3)]
    want = [
        torch.randperm(n, generator = torch.Generator().manual_seed(3407 if seed is None else seed)).tolist() for n, seed in cases
    ]
    monkeypatch.setitem(sys.modules, "torch", None)
    assert [_torch_randperm_order(n, seed) for n, seed in cases] == want
