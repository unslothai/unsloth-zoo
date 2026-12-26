# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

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
    assert largest[0] <= 256

    reference = tmp_path / "reference.safetensors"
    safetensors_torch.save_file({name: t.to(dtype[name]).contiguous() for name, t in tensors.items()},
                                str(reference), metadata = {"format": "pt"})
    assert path.read_bytes() == reference.read_bytes()
