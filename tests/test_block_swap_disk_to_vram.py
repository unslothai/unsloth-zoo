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

"""promote_disk_to_vram: disk-tier layers move into spare card memory; training, state_dict and remove() stay
bitwise equal to no swap and to an unpromoted swap, and disk reads drop."""

import copy
import importlib.util
import io
import os
import sys

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The sibling modules are registered only while this copy of block_swap latches them, so test files loaded later
# register (and patch) their own copies.
_added = []
for _name, _file in (("unsloth_zoo.block_swap_codec", "block_swap_codec.py"),
                     ("unsloth_zoo.block_swap_disk", "block_swap_disk.py")):
    if _name not in sys.modules:
        _s = importlib.util.spec_from_file_location(_name, os.path.join(_HERE, "unsloth_zoo", _file))
        _m = importlib.util.module_from_spec(_s)
        _s.loader.exec_module(_m)
        sys.modules[_name] = _m
        _added.append(_name)
_spec = importlib.util.spec_from_file_location(
    "block_swap_disk_to_vram_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
_disk = _mod._disk()
_codec = _mod._codec()
for _name in _added:
    sys.modules.pop(_name, None)
BlockSwap = _mod.BlockSwap


@pytest.fixture(autouse = True)
def _spill_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(tmp_path))
    for k in ("UNSLOTH_OFFLOAD_DISK", "UNSLOTH_OFFLOAD_HOST_LIMIT", "UNSLOTH_OFFLOAD_DISK_COMPRESS",
              "UNSLOTH_BLOCK_SWAP_COMPRESS", "UNSLOTH_OFFLOAD_DISK_PLACEMENT"):
        monkeypatch.delenv(k, raising = False)
    _disk._SPILL[:] = []
    yield
    _disk._SPILL[:] = []


class _Layer(nn.Module):
    def __init__(self, w, norm_dtype = torch.bfloat16):
        super().__init__()
        self.base = nn.Linear(w, w, bias = False, dtype = torch.bfloat16)
        nn.init.normal_(self.base.weight, std = 0.02)
        self.norm = nn.Parameter(torch.rand(w, dtype = norm_dtype) + 0.5, requires_grad = False)
        self.lora_A = nn.Linear(w, 8, bias = False, dtype = torch.float32)
        self.lora_B = nn.Linear(8, w, bias = False, dtype = torch.float32)
        nn.init.normal_(self.lora_B.weight, std = 0.02)

    def forward(self, x):
        h = (x * self.norm).to(torch.bfloat16)
        lora = self.lora_B(self.lora_A(x.float())).to(torch.bfloat16)
        return x + torch.tanh(self.base(h) + lora)


def _stack(n = 12, w = 512, seed = 0, norm_dtype = torch.bfloat16):
    torch.manual_seed(seed)
    layers = nn.ModuleList([_Layer(w, norm_dtype) for _ in range(n)])
    for name, p in layers.named_parameters():
        p.requires_grad_("lora_" in name)
    return layers.to("cuda")


class _NoSwap:
    def stats(self):
        return {"disk_reads": 0}


def _train(layers, sw, steps = 3, ga = 2, reentrant = False, seed = 1):
    g = torch.Generator(device = "cuda").manual_seed(seed)
    # Not layers[0]: evicted layers hold a 0-element norm placeholder.
    w = max(layer.norm.numel() for layer in layers)
    xs = [torch.randn(4, 32, w, device = "cuda", generator = g, dtype = torch.bfloat16) for _ in range(steps * ga + 1)]
    params = [p for n, p in layers.named_parameters() if "lora_" in n]
    opt = torch.optim.SGD(params, lr = 0.5)
    losses, grads, reads = [], [], []
    sw.stats()
    for s in range(steps):
        for m in range(ga):
            h = xs[s * ga + m].detach().requires_grad_(True)
            for layer in layers:
                h = checkpoint(layer, h, use_reentrant = reentrant)
            loss = h.float().pow(2).mean() / ga
            loss.backward()
            losses.append(loss.detach().clone())
        grads.append([p.grad.detach().clone() for p in params])
        opt.step()
        opt.zero_grad(set_to_none = True)
        torch.cuda.synchronize()
        reads.append(sw.stats()["disk_reads"])
    with torch.no_grad():
        h = xs[-1]
        for layer in layers:
            h = layer(h)
    torch.cuda.synchronize()
    return (losses, grads, h.clone()), reads


def _equal(a, b):
    la, ga, ha = a
    lb, gb, hb = b
    assert all(torch.equal(x, y) for x, y in zip(la, lb)), (la, lb)
    for s, (x, y) in enumerate(zip(ga, gb)):
        assert all(torch.equal(p, q) for p, q in zip(x, y)), f"grads differ at step {s}"
    assert torch.equal(ha, hb), "logits differ"


def _per(layers):
    return _mod._Block(layers[0], {}, torch.device("cuda", torch.cuda.current_device())).nbytes()


def _limit_for(layers, ram_layers):
    # BlockSwap keeps the staging ring (two layers) and a layer of release lag out of the host budget.
    per = _per(layers)
    return 2 * _disk.staging_slot_bytes(per) + per + ram_layers * per + 1024


def _frozen(layers):
    return {k: v.clone() for k, v in layers.state_dict().items() if "lora_" not in k}


def _check_readback(base, layers, sw, want):
    sd = layers.state_dict()
    for k, v in want.items():
        assert torch.equal(sd[k].to(v.device), v), k
    sw.remove()
    for a, b in zip(base.parameters(), layers.parameters()):
        if not a.requires_grad:
            assert torch.equal(a, b)


_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA GPU")


def _disk_swap(base, monkeypatch):
    # Raw (no codec in RAM or on disk, as packed GGUF layers read in place), 5 layers of host budget: 11 swapped
    # layers put 5 in RAM and 6 on disk.
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", str(_limit_for(base, 5)))
    monkeypatch.setenv("UNSLOTH_BLOCK_SWAP_COMPRESS", "0")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_COMPRESS", "0")
    _disk._SPILL[:] = []
    layers = copy.deepcopy(base)
    sw = BlockSwap(layers, 11, prefetch_depth = 2, placement = "tail")
    assert sum(b.disk is not None for b in sw.blocks) == 6 and not any(b.compressed() for b in sw.blocks)
    return layers, sw


@_gpu
@pytest.mark.parametrize("reentrant", [False, True])
def test_spare_vram_takes_disk_layers_bitwise(monkeypatch, reentrant):
    base = _stack()
    want = _frozen(base)
    ref, _ = _train(copy.deepcopy(base), _NoSwap(), reentrant = reentrant)
    layers, sw = _disk_swap(base, monkeypatch)
    # Room for 3 of the 6 disk layers ("cuda" without an index is the current card).
    per = _per(base)
    moved, nbytes = sw.promote_disk_to_vram({"cuda": 3 * per + per // 2})
    assert (moved, nbytes) == (3, 3 * per)
    st = sw.stats()
    assert st["disk_layers"] == 3 and st["disk_vram_promoted"] == 3 and st["disk_vram_promoted_bytes"] == 3 * per
    assert sum(b.in_vram() for b in sw.blocks) == 3 and sw.ram_bytes() == 5 * per
    got, reads = _train(layers, sw, reentrant = reentrant)
    _equal(ref, got)
    _check_readback(base, layers, sw, want)
    # The same swap without the promotion: 3 more disk layers, each read at least once per micro-batch (twice unless
    # it sits at a turnaround), 2 micro-batches a step.
    layers2, sw2 = _disk_swap(base, monkeypatch)
    got2, reads2 = _train(layers2, sw2, reentrant = reentrant)
    _equal(ref, got2)
    assert reads2[-1] - reads[-1] >= 2 * 3 and reads[-1] < reads2[-1], (reads, reads2)
    _check_readback(base, layers2, sw2, want)


@_gpu
def test_spare_vram_every_disk_layer_and_no_budget(monkeypatch):
    base = _stack()
    ref, _ = _train(copy.deepcopy(base), _NoSwap())
    layers, sw = _disk_swap(base, monkeypatch)
    per = _per(base)
    # No room, or less than one layer: nothing moves.
    assert sw.promote_disk_to_vram({}) == (0, 0)
    assert sw.promote_disk_to_vram({"cuda": per - 1}) == (0, 0)
    assert sw.stats()["disk_layers"] == 6
    # Layers already fetched into their slot at install move too (their next fetch comes from the card).
    assert sw.promote_disk_to_vram({"cuda": 100 * per}) == (6, 6 * per)
    assert sw.stats()["disk_layers"] == 0
    got, reads = _train(layers, sw)
    _equal(ref, got)
    assert reads[-1] == 0
    sw.remove()


@_gpu
def test_compressed_disk_layers_stay_on_disk(monkeypatch):
    # Encoded disk layers decode through the disk tier's decoders: they keep their tier.
    base = _stack()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", str(_limit_for(base, 5)))
    monkeypatch.setenv("UNSLOTH_BLOCK_SWAP_COMPRESS", "0")
    _disk._SPILL[:] = []
    sw = BlockSwap(copy.deepcopy(base), 11, prefetch_depth = 2, placement = "tail")
    disk = [b for b in sw.blocks if b.disk is not None]
    if not any(b.compressed() for b in disk):
        sw.remove()
        pytest.skip(reason = "no Triton disk codec on this host, so every disk layer is raw and this case has nothing to check")
    assert sw.promote_disk_to_vram({"cuda": 100 * _per(base)}) == (sum(not b.compressed() for b in disk),
                                                                   sum(b.nbytes() for b in disk if not b.compressed()))
    sw.remove()


@_gpu
def test_promoted_mixed_dtype_layers_save(monkeypatch):
    # bf16 weights beside an fp32 norm in one card region: torch.save refuses views of one storage in two dtypes.
    base = _stack(norm_dtype = torch.float32)
    want = _frozen(base)
    layers, sw = _disk_swap(base, monkeypatch)
    assert sw.promote_disk_to_vram({"cuda": 100 * _per(base)})[0] == 6
    buf = io.BytesIO()
    torch.save(layers.state_dict(), buf)
    buf.seek(0)
    got = torch.load(buf)
    for k, v in want.items():
        assert torch.equal(got[k].to(v.device), v), k
    sw.remove()


@_gpu
def test_host_auto_encode_skips_promoted_layers(monkeypatch):
    # The stall-triggered host encoding pass must leave card-held layers raw: they have no host decoders.
    base = _stack()
    ref, _ = _train(copy.deepcopy(base), _NoSwap())
    layers, sw = _disk_swap(base, monkeypatch)
    assert sw.promote_disk_to_vram({"cuda": 100 * _per(base)})[0] == 6
    sw._encode_host_blocks()
    assert not any(b.compressed() for b in sw.blocks if b.in_vram())
    got, _ = _train(layers, sw)
    _equal(ref, got)
    sw.remove()


@_gpu
def test_reversible_promotion_goes_back_to_disk_bitwise(monkeypatch):
    base = _stack()
    want = _frozen(base)
    plain = copy.deepcopy(base)
    ref, _ = _train(plain, _NoSwap())
    ref2, _ = _train(plain, _NoSwap())
    layers, sw = _disk_swap(base, monkeypatch)
    per = _per(base)
    before = torch.cuda.memory_allocated()
    assert sw.promote_disk_to_vram({"cuda": 3 * per + per // 2}, reversible = True) == (3, 3 * per)
    assert sw.stats()["disk_layers"] == 3 and sum(b.in_vram() for b in sw.blocks) == 3
    assert torch.cuda.memory_allocated() - before >= 3 * per
    got, reads = _train(layers, sw)
    _equal(ref, got)
    # Training's results stay allocated: measure only what the demotion itself gives back.
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated()
    assert sw.demote_vram_promotions() == (3, 3 * per)
    assert sw.demote_vram_promotions() == (0, 0)
    st = sw.stats()
    assert st["disk_layers"] == 6 and st["disk_vram_promoted"] == 0 and not any(b.in_vram() for b in sw.blocks)
    torch.cuda.synchronize()
    assert held - torch.cuda.memory_allocated() >= 3 * per
    got2, reads2 = _train(layers, sw)
    _equal(ref2, got2)
    layers3, sw3 = _disk_swap(base, monkeypatch)
    _, reads3 = _train(layers3, sw3)
    assert reads2[-1] == reads3[-1] and reads[-1] < reads2[-1], (reads, reads2, reads3)
    sw3.remove()
    _check_readback(base, layers, sw, want)


@_gpu
def test_a_permanent_promotion_is_not_demoted(monkeypatch):
    base = _stack()
    layers, sw = _disk_swap(base, monkeypatch)
    per = _per(base)
    assert sw.promote_disk_to_vram({"cuda": 2 * per + per // 2}) == (2, 2 * per)
    assert sw.promote_disk_to_vram({"cuda": 2 * per + per // 2}, reversible = True) == (2, 2 * per)
    assert sw.demote_vram_promotions() == (2, 2 * per)
    assert sw.stats()["disk_layers"] == 4 and sum(b.in_vram() for b in sw.blocks) == 2
    sw.remove()


@_gpu
def test_remove_drops_reversible_promotion_snapshots(monkeypatch):
    base = _stack()
    layers, sw = _disk_swap(base, monkeypatch)
    per = _per(base)
    assert sw.promote_disk_to_vram({"cuda": 2 * per + per // 2}, reversible = True) == (2, 2 * per)
    assert sw.__dict__.get("_vram_demotable")
    sw.remove()
    assert "_vram_demotable" not in sw.__dict__ and sw.demote_vram_promotions() == (0, 0)


def _ram_swap(base, monkeypatch):
    monkeypatch.setenv("UNSLOTH_BLOCK_SWAP_COMPRESS", "0")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK", "0")
    layers = copy.deepcopy(base)
    sw = BlockSwap(layers, 11, prefetch_depth = 2, placement = "spread")
    assert not any(b.disk is not None or b.compressed() or b.in_vram() for b in sw.blocks)
    return layers, sw


@_gpu
@pytest.mark.parametrize("reentrant", [False, True])
def test_spare_vram_takes_host_ram_layers_bitwise(monkeypatch, reentrant):
    base = _stack()
    want = _frozen(base)
    ref, _ = _train(copy.deepcopy(base), _NoSwap(), reentrant = reentrant)
    layers, sw = _ram_swap(base, monkeypatch)
    per = _per(base)
    ram_before = sw.ram_bytes()
    moved, nbytes = sw.promote_host_to_vram({"cuda": 4 * per + per // 2})
    assert (moved, nbytes) == (4, 4 * per)
    assert sum(b.in_vram() for b in sw.blocks) == 4 and sw.ram_bytes() == ram_before
    st = sw.stats()
    assert st["host_vram_promoted"] == 4 and st["host_vram_promoted_bytes"] == 4 * per and st["disk_vram_promoted"] == 0
    for b in sw.blocks:
        if b.in_vram():
            assert all(t.device.type == "cuda" for t in b.host_buf.values())
            assert all(h.device.type == "cuda" for h in b.host)
    got, _ = _train(layers, sw, reentrant = reentrant)
    _equal(ref, got)
    _check_readback(base, layers, sw, want)


@_gpu
def test_host_to_vram_budget_kill_switch_and_disk_layers(monkeypatch):
    base = _stack()
    layers, sw = _ram_swap(base, monkeypatch)
    assert sw.promote_host_to_vram({}) == (0, 0)
    assert sw.promote_host_to_vram({"cuda": _per(base) - 1}) == (0, 0)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_TO_VRAM", "0")
    assert sw.promote_host_to_vram({"cuda": 100 * _per(base)}) == (0, 0)
    monkeypatch.delenv("UNSLOTH_OFFLOAD_HOST_TO_VRAM")
    assert sw.promote_host_to_vram({"cuda": 100 * _per(base)})[0] == 11
    assert sw.promote_host_to_vram({"cuda": 100 * _per(base)}) == (0, 0)
    sw.remove()
    monkeypatch.delenv("UNSLOTH_OFFLOAD_DISK")
    layers2, sw2 = _disk_swap(base, monkeypatch)
    assert sw2.promote_host_to_vram({"cuda": 100 * _per(base)})[0] == 5
    assert sum(b.disk is not None for b in sw2.blocks) == 6
    sw2.remove()


@_gpu
def test_host_and_reversible_disk_promotions_compose(monkeypatch):
    """Demoting reversible disk promotions returns only those layers; host RAM promotions stay on the card."""
    base = _stack()
    ref, _ = _train(copy.deepcopy(base), _NoSwap())
    layers, sw = _disk_swap(base, monkeypatch)
    per = _per(base)
    assert sw.promote_host_to_vram({"cuda": 2 * per + per // 2}) == (2, 2 * per)
    assert sw.promote_disk_to_vram({"cuda": 3 * per + per // 2}, reversible = True) == (3, 3 * per)
    assert sw.promote_host_to_vram({"cuda": 100 * per})[0] == 3
    assert sum(b.in_vram() for b in sw.blocks) == 8 and sw.stats()["disk_layers"] == 3
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated()
    assert sw.demote_vram_promotions() == (3, 3 * per)
    torch.cuda.synchronize()
    assert held - torch.cuda.memory_allocated() >= 3 * per
    assert sw.stats()["disk_layers"] == 6 and sum(b.in_vram() for b in sw.blocks) == 5
    assert all(b.disk is None for b in sw.blocks if b.in_vram())
    got, _ = _train(layers, sw)
    _equal(ref, got)
    sw.remove()


@_gpu
@pytest.mark.parametrize("promote", [False, True])
def test_promoted_host_layer_takes_a_rebound_weight(monkeypatch, promote):
    base = _stack()
    layers, sw = _ram_swap(base, monkeypatch)
    if promote:
        assert sw.promote_host_to_vram({"cuda": 100 * _per(base)})[0] == 11
    ref = copy.deepcopy(base)
    for k in (3, 7):
        for m in (layers, ref):
            w = m[k].base.weight
            m[k].base._parameters["weight"] = nn.Parameter(base[k].base.weight.detach() * 1.5, requires_grad = False)
            assert m[k].base.weight is not w
    x = torch.randn(2, 8, base[0].norm.numel(), device = "cuda", dtype = torch.bfloat16)
    with torch.no_grad():
        outs = []
        for m in (ref, layers, layers):
            h = x
            for layer in m:
                h = layer(h)
            outs.append(h)
    torch.cuda.synchronize()
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])
    want = {k: v for k, v in ref.state_dict().items() if "lora_" not in k}
    sd = layers.state_dict()
    for k, v in want.items():
        assert torch.equal(sd[k].to(v.device), v), k
    sw.remove()


@_gpu
def test_reversible_disk_promotion_refuses_a_rebound_weight(monkeypatch):
    base = _stack()
    layers, sw = _disk_swap(base, monkeypatch)
    assert sw.promote_disk_to_vram({"cuda": 100 * _per(base)}, reversible = True)[0] == 6
    k = sw.indices[sw._vram_demotable[0][0]]
    layers[k].base._parameters["weight"] = nn.Parameter(base[k].base.weight.detach() * 1.5, requires_grad = False)
    x = torch.randn(2, 8, base[0].norm.numel(), device = "cuda", dtype = torch.bfloat16)
    with pytest.raises(ValueError, match = "on disk"), torch.no_grad():
        h = x
        for layer in layers:
            h = layer(h)
    sw.remove()


@_gpu
def test_host_promotion_under_inference_mode_then_load_state_dict(monkeypatch):
    base = _stack()
    layers, sw = _ram_swap(base, monkeypatch)
    with torch.inference_mode():
        assert sw.promote_host_to_vram({"cuda": 100 * _per(base)})[0] == 11
    assert not any(h.is_inference() for b in sw.blocks for h in b.host)
    new = copy.deepcopy(base)
    with torch.no_grad():
        for k in (2, 5, 9):
            new[k].base.weight.mul_(1.25)
    frozen = {k: v for k, v in new.state_dict().items() if "lora_" not in k}
    missing, unexpected = layers.load_state_dict(frozen, strict = False)
    assert not unexpected
    ref, _ = _train(copy.deepcopy(new), _NoSwap())
    got, _ = _train(layers, sw)
    _equal(ref, got)
    assert sw.demote_host_promotions()[0] == 11 and not any(b.in_vram() for b in sw.blocks)
    sd = layers.state_dict()
    for k, v in frozen.items():
        assert torch.equal(sd[k].to(v.device), v), k
    sw.remove()


@_gpu
def test_promoted_host_layers_checkpoint_without_device_readback(monkeypatch):
    base = _stack()
    layers, sw = _ram_swap(base, monkeypatch)
    assert sw.promote_host_to_vram({"cuda": 100 * _per(base)})[0] == 11
    readback = []
    real = _mod._own_storage
    monkeypatch.setattr(_mod, "_own_storage", lambda t: readback.append(t.device.type) or real(t))
    sd = layers.state_dict()
    assert readback and set(readback) == {"cpu"}, readback
    for k, v in _frozen(base).items():
        assert torch.equal(sd[k].to(v.device), v), k
    sw.remove()


@_gpu
def test_demote_host_promotions_frees_the_card_copies_bitwise(monkeypatch):
    base = _stack()
    plain = copy.deepcopy(base)
    ref, _ = _train(plain, _NoSwap())
    ref2, _ = _train(plain, _NoSwap())
    layers, sw = _ram_swap(base, monkeypatch)
    per = _per(base)
    assert sw.promote_host_to_vram({"cuda": 5 * per + per // 2}) == (5, 5 * per)
    got, _ = _train(layers, sw)
    _equal(ref, got)
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated()
    assert sw.demote_host_promotions() == (5, 5 * per)
    assert sw.demote_host_promotions() == (0, 0)
    torch.cuda.synchronize()
    assert held - torch.cuda.memory_allocated() >= 5 * per
    assert not any(b.in_vram() for b in sw.blocks) and sw.stats()["host_vram_promoted"] == 0
    got2, _ = _train(layers, sw)
    _equal(ref2, got2)
    sw.remove()


@_gpu
def test_remove_oom_on_a_promoted_host_layer_serves_its_host_ram_copy(monkeypatch):
    base = _stack()
    want = _frozen(base)
    layers, sw = _ram_swap(base, monkeypatch)
    assert sw.promote_host_to_vram({"cuda": 100 * _per(base)})[0] == 11
    target = next(b for b in sw.blocks if not b.resident and b.in_vram())
    ram_buf = target.ram_copy[0]
    real = _mod._restore_raw_weights
    seen = []

    def restore_raw(b):
        if b is target:
            seen.append(b.host_buf)
            if len(seen) == 1:
                raise torch.cuda.OutOfMemoryError("simulated: no room for a second raw copy")
        return real(b)

    monkeypatch.setattr(_mod, "_restore_raw_weights", restore_raw)
    sw.remove()
    assert len(seen) == 2 and seen[1] is ram_buf, seen
    sd = layers.state_dict()
    for k, v in want.items():
        assert torch.equal(sd[k].to(v.device), v), k
        assert sd[k].device.type == "cuda", k


@_gpu
def test_swap_installed_under_inference_mode_then_promoted_takes_load_state_dict(monkeypatch):
    base = _stack()
    monkeypatch.setenv("UNSLOTH_BLOCK_SWAP_COMPRESS", "0")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK", "0")
    layers = copy.deepcopy(base)
    with torch.inference_mode():
        sw = BlockSwap(layers, 11, prefetch_depth = 2, placement = "spread")
    assert sw.promote_host_to_vram({"cuda": 100 * _per(base)})[0] == 11
    kept = [h for b in sw.blocks if b.ram_copy is not None for h in b.ram_copy[1]]
    assert kept and all(h.is_inference() for h in kept)
    new = copy.deepcopy(base)
    with torch.no_grad():
        for k in (2, 5, 9):
            new[k].base.weight.mul_(1.25)
    frozen = {k: v for k, v in new.state_dict().items() if "lora_" not in k}
    _, unexpected = layers.load_state_dict(frozen, strict = False)
    assert not unexpected
    assert sw.demote_host_promotions()[0] == 11
    sd = layers.state_dict()
    for k, v in frozen.items():
        assert torch.equal(sd[k].to(v.device), v), k
    sw.remove()


@_gpu
@pytest.mark.parametrize("promote", [False, True])
def test_swap_installed_under_inference_mode_takes_loads_and_rebinds_after_demote(monkeypatch, promote):
    base = _stack()
    monkeypatch.setenv("UNSLOTH_BLOCK_SWAP_COMPRESS", "0")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK", "0")
    layers = copy.deepcopy(base)
    with torch.inference_mode():
        sw = BlockSwap(layers, 11, prefetch_depth = 2, placement = "spread")
    if promote:
        assert sw.promote_host_to_vram({"cuda": 100 * _per(base)})[0] == 11
        assert sw.demote_host_promotions()[0] == 11
    ref = copy.deepcopy(base)
    with torch.no_grad():
        for k in (2, 5, 9):
            ref[k].base.weight.mul_(1.25)
    frozen = {k: v for k, v in ref.state_dict().items() if "lora_" not in k}
    _, unexpected = layers.load_state_dict(frozen, strict = False)
    assert not unexpected
    for k in (3, 7):
        for m in (layers, ref):
            m[k].base._parameters["weight"] = nn.Parameter(ref[k].base.weight.detach() * 1.5, requires_grad = False)
    x = torch.randn(2, 8, base[0].norm.numel(), device = "cuda", dtype = torch.bfloat16)
    with torch.no_grad():
        outs = []
        for m in (ref, layers, layers):
            h = x
            for layer in m:
                h = layer(h)
            outs.append(h)
    torch.cuda.synchronize()
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])
    sd = layers.state_dict()
    for k, v in ref.state_dict().items():
        if "lora_" not in k:
            assert torch.equal(sd[k].to(v.device), v), k
    sw.remove()
