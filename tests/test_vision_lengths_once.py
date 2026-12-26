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

"""Vision attentions read their image lengths back from the GPU once per forward, with the outputs unchanged."""

import copy
import gc
import glob
import importlib
import os
import re

import pytest
import torch
import transformers
from torch.utils.checkpoint import checkpoint

from unsloth_zoo import compiler, vision_lengths as VL

MODELS = os.path.join(os.path.dirname(transformers.__file__), "models")
READ = re.compile(r"torch\.split\(\w+, lengths\.tolist\(\), dim=2\)")
FILES = [f for f in sorted(glob.glob(os.path.join(MODELS, "*", "modeling_*.py"))) if READ.search(open(f, encoding="utf-8").read())]


@pytest.fixture(autouse=True)
def _count_on_cpu(monkeypatch):
    # CPU tensors have nothing to wait for and skip the store: switch that off so that it runs here.
    monkeypatch.setattr(VL, "_NO_WAIT", ())
    monkeypatch.setattr(VL, "ENABLED", True)
    monkeypatch.setattr(VL, "STATS", {"read": 0, "kept": 0})
    VL.clear_vision_lengths()
    yield
    VL.clear_vision_lengths()


def _cu(*lengths):
    return torch.tensor((0,) + lengths).cumsum(0)


def _read(cu):
    return VL.vision_lengths(cu, cu[1:] - cu[:-1])


def test_every_family_of_this_transformers_is_rewritten():
    assert FILES
    for file in FILES:
        source = open(file, encoding="utf-8").read()
        new = VL.read_vision_lengths_once(source)
        assert not READ.search(new), file
        assert new.count("_unsloth_vision_lengths(") == len(READ.findall(source)), file
        assert VL.read_vision_lengths_once(new) == new


def test_other_source_is_untouched():
    for source in ("x = 1\n", "chunk_list = features.split(chunk_lengths.tolist(), dim=0)\n"):
        assert VL.read_vision_lengths_once(source) is source


STOCK = """def forward(self, cu_seqlens, q, k, v):
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    splits = [
        torch.split(tensor, lengths.tolist(), dim=2) for tensor in (q, k, v)
    ]
    return splits
"""


@pytest.mark.parametrize("old, new", [
    ("cu_seqlens[1:] - cu_seqlens[:-1]", "cu_seqlens.diff()"),
    ("    splits", "    lengths = lengths * 4\n    splits"),
    ("torch.split(tensor, lengths.tolist(), dim=2)", "tensor.split(lengths.tolist(), dim=2)"),
    ("dim=2", "dim=1"),
    ("lengths.tolist()", "sizes"),
])
def test_other_wording_keeps_its_own_read(old, new):
    assert VL.read_vision_lengths_once(STOCK) != STOCK
    source = STOCK.replace(old, new, 1)
    assert source != STOCK and VL.read_vision_lengths_once(source) is source


def test_one_read_for_all_layers_and_the_replay():
    cu = _cu(16, 4, 36)
    for _ in range(6):
        assert _read(cu) == [16, 4, 36]
        assert _read(cu.detach()) == [16, 4, 36]
    assert VL.STATS == {"read": 1, "kept": 11}


def test_two_kinds_of_lengths_alternate():
    full, window = _cu(16, 4), _cu(4, 4, 4, 4, 4)
    for _ in range(5):
        assert _read(full) == [16, 4] and _read(window) == [4] * 5
    assert VL.STATS["read"] == 2


def test_views_of_one_storage_are_kept_apart():
    base = _cu(3, 5, 7, 9)
    assert _read(base[:3]) == [3, 5]
    assert _read(base[2:]) == [7, 9]
    assert _read(base[::2]) == [8, 16]


def test_a_write_in_place_is_seen():
    cu = _cu(8, 8)
    assert _read(cu) == [8, 8]
    cu[1] = 4
    assert _read(cu) == [4, 12]


def test_a_new_tensor_at_an_old_address_is_read_again():
    for i in range(200):
        cu = _cu(1 + i, 2)
        assert _read(cu) == [1 + i, 2]
        del cu
    gc.collect()
    assert len(VL._KEPT) <= VL._KEEP


def test_inference_mode():
    with torch.inference_mode():
        cu = _cu(5, 6)
        assert _read(cu) == _read(cu) == [5, 6]
    assert VL.STATS == {"read": 1, "kept": 1}


def test_the_caller_may_change_its_list():
    cu = _cu(5, 6)
    _read(cu).append(1)
    assert _read(cu) == [5, 6]


def test_switched_off(monkeypatch):
    monkeypatch.setattr(VL, "ENABLED", False)
    cu = _cu(5, 6)
    assert _read(cu) == _read(cu) == [5, 6]
    assert VL.STATS == {"read": 0, "kept": 0}


def _attention(name, cls, config):
    module = importlib.import_module(f"transformers.models.{name}.modeling_{name}")
    if not hasattr(module, cls):
        pytest.skip(f"no {cls} in transformers {transformers.__version__}")
    cfg = getattr(importlib.import_module(f"transformers.models.{name}.configuration_{name}"), config)()
    for key, value in (("hidden_size", 32), ("embed_dim", 32), ("num_heads", 2), ("num_attention_heads", 2)):
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return module, getattr(module, cls)(cfg).train()


CASES = [
    ("qwen2_vl", "VisionAttention", "Qwen2VLVisionConfig"),
    ("qwen2_5_vl", "Qwen2_5_VLVisionAttention", "Qwen2_5_VLVisionConfig"),
    ("qwen3_vl", "Qwen3VLVisionAttention", "Qwen3VLVisionConfig"),
    ("qwen3_vl_moe", "Qwen3VLMoeVisionAttention", "Qwen3VLMoeVisionConfig"),
]


@pytest.mark.parametrize("replay", [False, True], ids=["plain", "checkpoint"])
@pytest.mark.parametrize("name, cls, config", CASES, ids=[c[0] for c in CASES])
def test_generated_attention_equals_transformers(monkeypatch, name, cls, config, replay):
    monkeypatch.setattr(compiler, "transformers", transformers, raising=False)
    module, layer = _attention(name, cls, config)
    source = compiler.create_standalone_class(
        cls, f"transformers.models.{name}.modeling_{name}", dir(module), fullgraph=False, disable=True,
    )
    assert "_unsloth_vision_lengths(" in source and "lengths.tolist()" not in source
    scope = dict(vars(module), torch_compiler_disable_unless_decode=lambda f: f)
    exec(source, scope)
    ours = copy.deepcopy(layer)
    ours.__class__ = scope[cls]
    cu = _cu(16, 4, 36)
    rope = torch.randn(56, 16)
    results = []
    for m in (layer, ours):
        x = torch.randn(56, 32, generator=torch.Generator().manual_seed(1)).requires_grad_(True)
        y = x
        for _ in range(3):
            call = lambda h: m(h, cu_seqlens=cu, position_embeddings=(rope.cos(), rope.sin()))
            y = checkpoint(call, y, use_reentrant=True) if replay else call(y)
        y.square().sum().backward()
        results.append([y.detach(), x.grad] + [p.grad for p in m.parameters()])
        for p in m.parameters():
            p.grad = None
    assert all(torch.equal(a, b) for a, b in zip(*results))
    assert VL.STATS["read"] == 1 and VL.STATS["kept"] == (17 if replay else 8)


def test_compiled_caller_keeps_transformers_read():
    def split(x, cu):
        lengths = cu[1:] - cu[:-1]
        return torch.cat([t.sum(0, keepdim=True) for t in torch.split(x, VL.vision_lengths(cu, lengths), dim=0)])

    x, cu = torch.randn(9, 4), _cu(4, 5)
    assert torch.equal(torch.compile(split, backend="eager")(x, cu), split(x, cu))
