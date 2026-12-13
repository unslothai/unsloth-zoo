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

import importlib.util
import os
import sys

import pytest
import torch

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_dspec = importlib.util.spec_from_file_location(
    "unsloth_zoo.block_swap_disk", os.path.join(_HERE, "unsloth_zoo", "block_swap_disk.py"))
_dmod = importlib.util.module_from_spec(_dspec)
_dspec.loader.exec_module(_dmod)
sys.modules.setdefault("unsloth_zoo.block_swap_disk", _dmod)
_spec = importlib.util.spec_from_file_location(
    "block_swap_only_overflow_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
_disk = _mod._disk()

pytestmark = pytest.mark.skipif(_disk.disk_tier_reason() is not None, reason = "no disk tier on this platform")


@pytest.fixture(autouse = True)
def _env(tmp_path, monkeypatch):
    spill = tmp_path / "spill"
    spill.mkdir()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(spill))
    for k in ("UNSLOTH_OFFLOAD_DISK", "UNSLOTH_OFFLOAD_HOST_LIMIT", "UNSLOTH_OFFLOAD_DISK_INPLACE"):
        monkeypatch.delenv(k, raising = False)
    # The host budget reads live free RAM less a max(4 GiB, 15%) reserve. On a 16 GB runner whose other xdist
    # workers hold memory it reaches 0 and the "enough host RAM" load spills, so pin a roomy host: the cap these
    # tests set is the only limit.
    total = 64 << 30
    monkeypatch.setattr(_mod, "_host_memory", lambda: (total, _mod._host_reserve(total) + (32 << 30)))
    _disk._SPILL[:] = []
    yield
    _disk._SPILL[:] = []


def _checkpoint(path):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(hidden_size = 128, intermediate_size = 256, num_hidden_layers = 8, num_attention_heads = 4,
                      num_key_value_heads = 2, vocab_size = 256, max_position_embeddings = 64)
    LlamaForCausalLM(cfg).save_pretrained(path)


def _load(path, n):
    from transformers import LlamaForCausalLM
    with _mod.load_layers_to_host(n, placement = "spread") as state:
        model = LlamaForCausalLM.from_pretrained(path, dtype = torch.float32)
    return model, state


def _count(monkeypatch):
    made = {"spill": 0, "striped": 0, "index": 0, "reader": 0}
    for cls, key in ((_disk.SpillFile, "spill"), (_disk.StripedSpill, "striped"), (_disk.CheckpointIndex, "index"),
                     (_disk._CkptFile, "reader")):
        original = cls.__init__

        def init(self, *args, _original = original, _key = key, **kwargs):
            made[_key] += 1
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(cls, "__init__", init)
    return made


@pytest.mark.parametrize("cap", [None, "1GB"])
def test_enough_host_ram_makes_no_disk_layer_and_no_spill(tmp_path, monkeypatch, cap):
    _checkpoint(tmp_path / "m")
    if cap is not None:
        monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", cap)
    made = _count(monkeypatch)
    model, state = _load(tmp_path / "m", 6)
    assert len(state.indices) == 6 and not state.disk and sorted(state.done) == sorted(state.indices)
    assert made == {"spill": 0, "striped": 0, "index": 0, "reader": 0}
    assert _disk.live_spill() is None and not os.listdir(os.environ["UNSLOTH_OFFLOAD_DISK_DIR"])
    assert not any(getattr(p, "_unsloth_disk", None) is not None for p in model.parameters())


def test_only_the_overflow_goes_to_disk(tmp_path, monkeypatch):
    _checkpoint(tmp_path / "m")
    _, roomy = _load(tmp_path / "m", 6)
    size = max(roomy.done_bytes)
    cap = int(5.6 * size)
    headroom = 2 * _disk.staging_slot_bytes(size) + size
    fit = max(m for m in range(7) if m * size + headroom <= cap)
    assert 6 * size > cap and 1 <= fit < 6
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", str(cap))
    model, state = _load(tmp_path / "m", 6)
    ram = [i for i in state.indices if i not in state.disk]
    assert len(ram) == fit and len(state.disk) == 6 - fit, (fit, ram, state.disk)
    assert max(ram) < min(state.disk)
    for i, layer in enumerate(model.model.layers):
        on_disk = any(getattr(p, "_unsloth_disk", None) is not None for p in layer.parameters())
        assert on_disk == (i in state.disk), i
