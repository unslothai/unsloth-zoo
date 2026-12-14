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

"""A merged export into a folder holding an older export leaves none of the older weight files behind."""

import json
import os

import pytest
import torch

import _merge_e2e_helpers as H


def _weights(out):
    return sorted(
        f for f in os.listdir(out)
        if f.startswith(("model", "pytorch_model")) and f.endswith((".safetensors", ".bin", ".json"))
        and f not in _UNRELATED
    )


_UNRELATED = ["adapter_model.safetensors", "other_model.safetensors", "model-notes.txt",
              "model-00001-of-00002.bin", "my_model.safetensors"]


def _index_shards(out):
    with open(os.path.join(out, "model.safetensors.index.json")) as f:
        return sorted(set(json.load(f)["weight_map"].values()))


@pytest.fixture
def setup(tmp_path):
    H.set_offline_cpu_env()
    spec = H.make_spec("llama")
    base_single = str(tmp_path / "base_single")
    model = H.build_and_save_base(spec, base_single)
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    bases = {"single": base_single}
    for name, parts in (("four", 4), ("two", 2)):
        bases[name] = str(tmp_path / f"base_{name}")
        model.save_pretrained(bases[name], safe_serialization = True, max_shard_size = total // parts + 1024)
    peft_model = H.attach_lora(model, spec, "full")
    out = tmp_path / "merged"
    out.mkdir()
    for name in _UNRELATED:
        (out / name).write_text("keep")
    return peft_model, bases, str(out)


def _export(peft_model, base, out):
    from safetensors.torch import load_file
    H.run_merge(peft_model, base, out, save_dtype = torch.float32)
    tensors = {}
    for name in _weights(out):
        if name.endswith(".safetensors"):
            tensors.update(load_file(os.path.join(out, name)))
    return tensors


def test_fewer_shards_leave_no_older_shard(setup):
    peft_model, bases, out = setup
    _export(peft_model, bases["four"], out)
    many = _index_shards(out)
    assert len(many) > 2
    _export(peft_model, bases["two"], out)
    fewer = _index_shards(out)
    assert 1 < len(fewer) < len(many)
    assert _weights(out) == sorted(fewer + ["model.safetensors.index.json"])
    assert all(open(os.path.join(out, n)).read() == "keep" for n in _UNRELATED)


def test_single_file_then_sharded_drops_the_single_file(setup):
    from transformers import AutoModelForCausalLM
    peft_model, bases, out = setup
    _export(peft_model, bases["single"], out)
    # An older export of other weights: transformers loads model.safetensors before an index.
    from safetensors.torch import load_file, save_file
    stale = {k: torch.zeros_like(v) for k, v in load_file(os.path.join(out, "model.safetensors")).items()}
    save_file(stale, os.path.join(out, "model.safetensors"), metadata = {"format": "pt"})
    with open(os.path.join(out, "pytorch_model.bin.index.json"), "w") as f:
        json.dump({"weight_map": {}}, f)
    torch.save({}, os.path.join(out, "pytorch_model-00001-of-00001.bin"))
    _export(peft_model, bases["two"], out)
    assert _weights(out) == sorted(_index_shards(out) + ["model.safetensors.index.json"])
    reloaded = AutoModelForCausalLM.from_pretrained(out, dtype = torch.float32)
    sharded = _export(peft_model, bases["two"], out)
    for key, value in reloaded.state_dict().items():
        if key in sharded:
            assert torch.equal(value, sharded[key]), key
    assert any(v.abs().sum() > 0 for v in sharded.values())
    assert all(open(os.path.join(out, n)).read() == "keep" for n in _UNRELATED)


def test_sharded_then_single_file_drops_index_and_shards(setup):
    peft_model, bases, out = setup
    sharded = _export(peft_model, bases["four"], out)
    target = os.path.join(os.path.dirname(out), "elsewhere.safetensors")
    with open(target, "w") as f:
        f.write("keep")
    os.symlink(target, os.path.join(out, "model-00009-of-00009.safetensors"))
    single = _export(peft_model, bases["single"], out)
    assert open(target).read() == "keep"  # a stale link is unlinked, its target kept
    assert _weights(out) == ["model.safetensors"]
    assert set(single) == set(sharded) and all(torch.equal(single[k], sharded[k]) for k in single)
    assert all(open(os.path.join(out, n)).read() == "keep" for n in _UNRELATED)


def test_in_place_export_keeps_the_source_files(setup):
    peft_model, bases, out = setup
    before = sorted(os.listdir(bases["two"]))
    H.run_merge(peft_model, bases["two"], bases["two"], save_dtype = torch.float32)
    assert all(n in os.listdir(bases["two"]) for n in before if n.endswith(".safetensors"))
