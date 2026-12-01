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

import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")

from torch.utils.checkpoint import checkpoint

from unsloth_zoo.temporary_patches import bitsandbytes as bnb_patches

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope = "module", autouse = True)
def _patched():
    patch = getattr(bnb_patches, "patch_bitsandbytes_matmul4bit_checkpoint_weight", None)
    if patch is not None:
        patch()
    yield


def _packed(out_features = 96, in_features = 128):
    torch.manual_seed(0)
    w = torch.randn(out_features, in_features, device = DEVICE, dtype = torch.float32) / in_features ** 0.5
    try:
        return bnb.functional.quantize_4bit(w, quant_type = "nf4")
    except Exception as e:
        pytest.skip(reason = f"bitsandbytes build has no NF4 quantize kernel for {DEVICE}: {e}")


def _setup():
    packed, quant_state = _packed()
    holder = {"w": packed, "calls": 0}
    x0 = torch.randn(4, 16, 128, device = DEVICE, dtype = torch.float32)

    def layer(x):
        holder["calls"] += 1
        return bnb.matmul_4bit(x, holder["w"].t(), quant_state = quant_state)

    x = x0.clone().requires_grad_(True)
    (ref,) = torch.autograd.grad(layer(x), x, torch.ones(4, 16, 96, device = DEVICE))
    holder["calls"] = 0
    return holder, layer, x0, ref


class _Without:
    """``inner`` with some attributes hidden (None) or replaced."""

    def __init__(self, inner, **override):
        self._inner, self._override = inner, override

    def __getattr__(self, name):
        if name in self._override:
            if self._override[name] is None:
                raise AttributeError(name)
            return self._override[name]
        return getattr(self._inner, name)


def _hide_hook_getter(monkeypatch):
    # torch < 2.8 has no torch._C._autograd._top_saved_tensors_default_hooks. torch's own checkpoint needs it on
    # newer versions, so hide it only from the patch module, then install the old-torch hook tracking.
    import torch.utils.checkpoint as checkpoint_module
    autograd = _Without(torch._C._autograd, _top_saved_tensors_default_hooks = None)
    monkeypatch.setattr(bnb_patches, "torch", _Without(torch, _C = _Without(torch._C, _autograd = autograd)))
    assert getattr(bnb_patches.torch._C._autograd, "_top_saved_tensors_default_hooks", None) is None
    for name in ("_checkpoint_hook", "_recomputation_hook"):
        cls = getattr(checkpoint_module, name)
        for attr in ("__enter__", "__exit__", "_unsloth_tracked"):
            monkeypatch.setattr(cls, attr, getattr(cls, attr, False), raising = False)
    bnb_patches._track_checkpoint_hooks()


def _move(holder):
    # Block swap / FSDP: the weight moves to a new buffer and its old storage is reused.
    old = holder["w"]
    holder["w"] = old.clone()
    old.fill_(0x77)


def test_every_retained_backward_recomputes_the_weight():
    holder, layer, x0, ref = _setup()
    x = x0.clone().requires_grad_(True)
    y = checkpoint(layer, x, use_reentrant = False)
    g = torch.ones_like(y)
    for i in range(3):
        _move(holder)
        (dx,) = torch.autograd.grad(y, x, g, retain_graph = i < 2)
        assert torch.equal(dx, ref), f"backward {i} used a weight kept from an earlier backward"
    assert holder["calls"] == 4  # the forward, then one recompute per backward


def test_backward_does_not_keep_the_recomputed_weight_on_the_node():
    holder, layer, x0, ref = _setup()
    x = x0.clone().requires_grad_(True)
    y = checkpoint(layer, x, use_reentrant = False)
    (dx,) = torch.autograd.grad(y, x, torch.ones_like(y), retain_graph = True)
    assert torch.equal(dx, ref)
    node = y.grad_fn
    while node is not None and type(node).__name__ != "MatMul4BitBackward":
        node = node.next_functions[0][0] if node.next_functions else None
    if node is not None:
        tensors = node.tensors
        assert not isinstance(tensors[1], torch.Tensor), "the node pins the recomputed weight after backward"


def test_checkpoint_found_without_the_hook_getter(monkeypatch):
    _hide_hook_getter(monkeypatch)
    holder, layer, x0, ref = _setup()
    x = x0.clone().requires_grad_(True)
    y = checkpoint(layer, x, use_reentrant = False)
    _move(holder)
    (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
    assert torch.equal(dx, ref), "without the hook getter dX used the weight's forward-time storage"
    assert holder["calls"] == 2
    assert not bnb_patches._in_checkpoint_saved_tensors_hooks()


def test_failed_checkpoint_forward_does_not_leave_the_hook_entered(monkeypatch):
    _hide_hook_getter(monkeypatch)
    holder, layer, x0, ref = _setup()

    def boom(x):
        layer(x)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match = "boom"):
        checkpoint(boom, x0.clone().requires_grad_(True), use_reentrant = False)
    import gc
    gc.collect()
    assert not bnb_patches._in_checkpoint_saved_tensors_hooks()


def test_no_checkpoint_keeps_the_attribute_path_without_the_hook_getter(monkeypatch):
    _hide_hook_getter(monkeypatch)
    packed, quant_state = _packed()
    x = torch.randn(2, 8, 128, device = DEVICE, dtype = torch.float32, requires_grad = True)
    y = bnb.matmul_4bit(x, packed.t(), quant_state = quant_state)
    assert isinstance(y.grad_fn.tensors[1], torch.Tensor)
    assert len(y.grad_fn.saved_tensors) == 0
