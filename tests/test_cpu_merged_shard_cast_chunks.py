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

"""The CPU merged 16-bit shard writer casts float32 weights a bounded run at a time, byte-identical to save_file."""

import pytest
import torch

loader = pytest.importorskip("unsloth_zoo.cpu.loader")
safetensors_torch = pytest.importorskip("safetensors.torch")


def _tensors():
    torch.manual_seed(0)
    big = torch.randn(257, 41)
    big.view(-1)[:6] = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 0.0, 1e-40])
    return {
        "model.embed_tokens.weight": big,
        "model.layers.0.mlp.down_proj.weight": torch.randn(64, 32).t(),  # strided: the whole-tensor path
        "model.norm.weight": torch.randn(41),
        "model.scale": torch.tensor(3.25),
        "model.empty": torch.zeros(0, 7),
        "model.position_ids": torch.arange(11),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8, dtype = torch.bfloat16),
    }


@pytest.mark.parametrize("target", [torch.bfloat16, torch.float16])
def test_chunked_cast_matches_save_file_and_bounds_the_cast(tmp_path, monkeypatch, target):
    from torch.utils._python_dispatch import TorchDispatchMode

    tensors = _tensors()
    dtype = {name: (target if t.dtype.is_floating_point else t.dtype) for name, t in tensors.items()}
    entries = [(name, (lambda t = t: t), dtype[name], t.numel(), tuple(t.shape)) for name, t in tensors.items()]
    monkeypatch.setattr(loader, "_WRITE_CAST_ELEMENTS", 256, raising = False)

    largest = [0]

    class Casts(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            out = func(*args, **(kwargs or {}))
            if func is torch.ops.aten._to_copy.default and torch.is_tensor(out) and out.dtype == target \
                    and args[0].dtype == torch.float32 and args[0].is_contiguous():
                largest[0] = max(largest[0], out.numel())
            return out

    path = tmp_path / "streamed.safetensors"
    with Casts():
        loader._write_safetensors(str(path), entries)
    assert largest[0] <= 256  # not the 257 x 41 embedding at once

    reference = tmp_path / "reference.safetensors"
    safetensors_torch.save_file({name: t.to(dtype[name]).contiguous() for name, t in tensors.items()},
                                str(reference), metadata = {"format": "pt"})
    assert path.read_bytes() == reference.read_bytes()
