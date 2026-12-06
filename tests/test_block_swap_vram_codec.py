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

"""Compressed VRAM tier (UNSLOTH_OFFLOAD_VRAM_CODEC=1): swapped bf16 blocks stay on their card stored with the
lossless codec, and each fetch decodes into the slot pool instead of copying from host RAM. GPU tests compare
training, state_dict and remove() bitwise with no swap and with the host RAM tier, and count what engaged."""

import copy
import importlib.util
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
    "block_swap_vram_codec_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
_disk = _mod._disk()
_codec = _mod._codec()
for _name in _added:
    sys.modules.pop(_name, None)
BlockSwap = _mod.BlockSwap


def _triton_decode():
    return (torch.cuda.is_available() and sys.platform.startswith("linux") and _codec.triton_decode_available()
            and _codec.self_check(torch.device("cuda", torch.cuda.current_device()))[1])


_codec_gpu = pytest.mark.skipif(not _triton_decode(), reason = "needs a Linux GPU with the Triton decode")


@pytest.fixture(autouse = True)
def _spill_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(tmp_path))
    for k in ("UNSLOTH_OFFLOAD_DISK", "UNSLOTH_OFFLOAD_HOST_LIMIT", "UNSLOTH_OFFLOAD_DISK_COMPRESS",
              "UNSLOTH_BLOCK_SWAP_COMPRESS", "UNSLOTH_OFFLOAD_DISK_PLACEMENT", "UNSLOTH_OFFLOAD_VRAM_CODEC"):
        monkeypatch.delenv(k, raising = False)
    _disk._SPILL[:] = []
    yield
    _disk._SPILL[:] = []


class _Layer(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.base = nn.Linear(w, w, bias = False, dtype = torch.bfloat16)
        nn.init.normal_(self.base.weight, std = 0.02)
        self.norm = nn.Parameter(torch.rand(w, dtype = torch.bfloat16) + 0.5, requires_grad = False)
        self.lora_A = nn.Linear(w, 8, bias = False, dtype = torch.float32)
        self.lora_B = nn.Linear(8, w, bias = False, dtype = torch.float32)
        nn.init.normal_(self.lora_B.weight, std = 0.02)

    def forward(self, x):
        h = (x * self.norm).to(torch.bfloat16)
        lora = self.lora_B(self.lora_A(x.float())).to(torch.bfloat16)
        return x + torch.tanh(self.base(h) + lora)


def _stack(n = 12, w = 512, seed = 0):
    torch.manual_seed(seed)
    layers = nn.ModuleList([_Layer(w) for _ in range(n)])
    for name, p in layers.named_parameters():
        p.requires_grad_("lora_" in name)
    return layers.to("cuda")


class _NoSwap:
    def stats(self):
        return {"disk_reads": 0}


def _train(layers, sw, steps = 3, ga = 2, reentrant = False, seed = 1):
    g = torch.Generator(device = "cuda").manual_seed(seed)
    w = layers[0].norm.numel()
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




def _install(base, n, monkeypatch, vram = True, **kw):
    if vram:
        monkeypatch.setenv("UNSLOTH_OFFLOAD_VRAM_CODEC", "1")
    else:
        monkeypatch.delenv("UNSLOTH_OFFLOAD_VRAM_CODEC", raising = False)
    layers = copy.deepcopy(base)
    return layers, BlockSwap(layers, n, prefetch_depth = kw.get("depth", 2), placement = "tail")


@_codec_gpu
@pytest.mark.parametrize("reentrant", [False, True])
def test_vram_tier_trains_bitwise_and_takes_no_host_ram(monkeypatch, reentrant):
    base = _stack()
    want = _frozen(base)
    ref, _ = _train(copy.deepcopy(base), _NoSwap(), reentrant = reentrant)
    seen = {}
    for vram in (False, True):
        layers, sw = _install(base, 11, monkeypatch, vram)
        got, _ = _train(layers, sw, reentrant = reentrant)
        _equal(ref, got)
        st = sw.stats()
        seen[vram] = (st["vram_codec"]["layers"], st["ram_bytes"], st["pinned_bytes"], st["vram_codec"]["fetches"],
                      st["vram_codec"]["stored_bytes"], st["vram_codec"]["raw_bytes"])
        _check_readback(base, layers, sw, want)
    # Kill switch N vs 0: host RAM tier without the env; with it every swapped layer is encoded on the card.
    assert seen[False][0] == 0 and seen[False][1] > 0, seen
    layers_n, ram, pinned, fetches, stored, raw = seen[True]
    assert layers_n == 11 and ram == 0 and pinned == 0 and fetches > 0, seen
    assert stored < 0.8 * raw, seen


@_codec_gpu
def test_vram_tier_frees_the_raw_weights(monkeypatch):
    # 39 layers of 2 MiB: a quarter of them saved outweighs the 3-slot pool and the decoder's 4-chunk ring.
    base = _stack(n = 40, w = 1024)
    layers = copy.deepcopy(base)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_VRAM_CODEC", "1")
    sw = BlockSwap(layers, 39, prefetch_depth = 2, placement = "tail")
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()
    v = sw.stats()["vram_codec"]
    decoders = sum(d.nbytes() for d in sw._vram_decoders.values())
    # The originals are gone; only the encodings, the slot pool and the decoder buffers are new.
    assert after - before <= v["stored_bytes"] - v["raw_bytes"] + sw.pool_bytes() + decoders + (1 << 20), \
        (after - before, v, sw.pool_bytes(), decoders)
    assert after < before, (after, before)
    sw.remove()


@_codec_gpu
def test_vram_tier_installs_under_inference_mode(monkeypatch):
    base = _stack()
    with torch.no_grad():
        h = torch.randn(4, 32, base[0].norm.numel(), device = "cuda", dtype = torch.bfloat16)
        want = h
        for layer in base:
            want = layer(want)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_VRAM_CODEC", "1")
    layers = copy.deepcopy(base)
    with torch.inference_mode():
        sw = BlockSwap(layers, 11, prefetch_depth = 2, placement = "tail")
    assert sw.stats()["vram_codec"]["layers"] == 11
    with torch.no_grad():
        got = h
        for layer in layers:
            got = layer(got)
    assert torch.equal(got, want)
    sw.remove()


@_codec_gpu
def test_vram_tier_adds_no_graph_breaks(monkeypatch):
    from torch._dynamo.utils import counters
    base = _stack(n = 6)
    breaks = {}
    for vram in (False, True):
        torch._dynamo.reset()
        counters.clear()
        layers, sw = _install(base, 5, monkeypatch, vram)
        compiled = [torch.compile(layer, backend = "eager") for layer in layers]
        h = torch.randn(4, 32, base[0].norm.numel(), device = "cuda", dtype = torch.bfloat16, requires_grad = True)
        out = h
        for layer in compiled:
            out = layer(out)
        out.float().pow(2).mean().backward()
        breaks[vram] = sum(counters["graph_break"].values())
        sw.remove()
    assert breaks[True] == breaks[False], breaks


@_codec_gpu
@pytest.mark.parametrize("direct", ["1", "0"])
def test_vram_tier_decodes_straight_from_the_card(monkeypatch, direct):
    """Fetches decode the card-resident encoding in place (no staging copy); UNSLOTH_OFFLOAD_VRAM_DIRECT=0 routes
    them through the staged decoder instead. Both train bitwise like no swap."""
    monkeypatch.setenv("UNSLOTH_OFFLOAD_VRAM_DIRECT", direct)
    base = _stack()
    ref, _ = _train(copy.deepcopy(base), _NoSwap())
    calls = []
    real = _codec.decode_resident

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_codec, "decode_resident", counted)
    layers, sw = _install(base, 11, monkeypatch)
    got, _ = _train(layers, sw)
    _equal(ref, got)
    assert (len(calls) > 0) == (direct == "1"), len(calls)
    sw.remove()


@_codec_gpu
@pytest.mark.parametrize("one_launch", [1, 0])
def test_resident_decode_is_bitwise_in_one_launch_or_per_chunk(monkeypatch, one_launch):
    """decode_resident over a multi-chunk region (every 16 bit word, a short last chunk) matches the raw bytes
    whether all chunks go in one launch or one launch per chunk, and the one-launch kernel is what ran."""
    monkeypatch.setattr(_codec, "_ONE_LAUNCH", one_launch)
    d = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator().manual_seed(3)
    every = torch.arange(-32768, 32768, dtype = torch.int32).to(torch.int16).view(torch.bfloat16)
    w = (torch.randn(5 * _codec.GROUP + 3 * 1024 + 256, generator = g) * 0.02).to(torch.bfloat16)
    raw = torch.cat((every, w)).view(torch.uint8).to(d)
    enc = _codec.encode_region(raw.cpu(), chunk = 2 * _codec.GROUP, max_ratio = 10.0, max_escape_fraction = 1.0,
                                     fixed_width = True)
    parts, c = enc
    blob = torch.zeros(c.nbytes, dtype = torch.uint8)
    _codec.write_parts(blob, parts)
    blob = blob.to(d)
    assert c.n_chunks > 1 and c.words % c.chunk
    launches = []
    real = _codec._TRITON_REGION

    class _Counted:
        def __getitem__(self, grid):
            launches.append(grid)
            return real[grid]

    monkeypatch.setattr(_codec, "_TRITON_REGION", _Counted())
    out = torch.full((c.raw_nbytes,), 0xCD, dtype = torch.uint8, device = d)
    s = torch.cuda.Stream(d)
    s.wait_stream(torch.cuda.current_stream(d))
    done = torch.cuda.Event()
    _codec.decode_resident(c, blob, out, s, done)
    torch.cuda.current_stream(d).wait_event(done)
    assert torch.equal(out, raw)
    assert len(launches) == one_launch, launches


@_codec_gpu
def test_remove_drops_each_encoding_once_its_layer_is_restored(monkeypatch):
    """remove() releases a block's card-resident encoding right after restoring it, so the restore never holds
    the whole raw stack beside every encoding; the restored weights equal the originals."""
    base = _stack()
    want = _frozen(base)
    layers, sw = _install(base, 11, monkeypatch)
    assert sw.stats()["vram_codec"]["layers"] == 11
    held = []
    real = _mod._Block._region_on

    def watched(b, d, target):
        k = next(i for i, x in enumerate(sw.blocks) if x is b)
        held.append((sum(x.in_vram() for x in sw.blocks), len(sw.blocks) - k))
        return real(b, d, target)

    monkeypatch.setattr(_mod._Block, "_region_on", watched)
    sw.remove()
    # When block k restores, only it and the blocks after it still hold an encoding.
    assert held and all(a == b for a, b in held), held
    assert len(sw.blocks) == 0
    sd = layers.state_dict()
    for k, v in want.items():
        assert torch.equal(sd[k].to(v.device), v), k


@_codec_gpu
@pytest.mark.parametrize("upload_oom", [False, True])
def test_vram_tier_packs_on_the_host_when_the_card_has_no_room_for_a_raw_layer(monkeypatch, upload_oom):
    """No room on the card for a raw copy of the layer: the layer is assembled and encoded on the host and the
    encoding uploaded (after the originals go, when even that does not fit); it still trains bitwise."""
    base = _stack()
    ref, _ = _train(copy.deepcopy(base), _NoSwap())
    real_encode = _codec.encode_region
    calls = {"card": 0, "host": 0, "upload_ooms": 0}

    def encode(raw, *args, **kwargs):
        if raw.device.type == "cuda":
            calls["card"] += 1
            raise torch.cuda.OutOfMemoryError("simulated: no room for a raw layer")
        calls["host"] += bool(kwargs.get("fixed_width"))     # the codec self-check encodes on the host too
        return real_encode(raw, *args, **kwargs)

    monkeypatch.setattr(_codec, "encode_region", encode)
    if upload_oom:
        real_to = torch.Tensor.to
        fail_next = [True]

        def to(t, *args, **kwargs):
            # Every block's first upload of its encoding fails, the retry (after the originals go) succeeds.
            dev = args[0] if args else kwargs.get("device")
            if t.device.type == "cpu" and isinstance(dev, torch.device) and dev.type == "cuda" and t.dtype == torch.uint8:
                fail, fail_next[0] = fail_next[0], not fail_next[0]
                if fail:
                    calls["upload_ooms"] += 1
                    raise torch.cuda.OutOfMemoryError("simulated: no room until the originals go")
            return real_to(t, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "to", to)
    layers, sw = _install(base, 11, monkeypatch)
    if upload_oom:
        monkeypatch.setattr(torch.Tensor, "to", real_to)
    v = sw.stats()["vram_codec"]
    assert v["layers"] == 11 and v["stored_bytes"] < 0.8 * v["raw_bytes"], v
    assert calls["card"] == 11 and calls["host"] == 11, calls
    assert calls["upload_ooms"] == (11 if upload_oom else 0), calls
    got, _ = _train(layers, sw)
    _equal(ref, got)
    sw.remove()



def _resident(words, chunk, seed):
    d = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator().manual_seed(seed)
    raw = (torch.randn(words, generator = g) * 0.02).to(torch.bfloat16).view(torch.uint8)
    parts, c = _codec.encode_region(raw, chunk = chunk, max_ratio = 10.0, max_escape_fraction = 1.0,
                                     fixed_width = True)
    blob = torch.zeros(c.nbytes, dtype = torch.uint8)
    _codec.write_parts(blob, parts)
    return c, blob.to(d), raw.to(d)


def _variants(kernel):
    caches = getattr(kernel, "device_caches", None)
    if caches is None:
        pytest.skip("this Triton has no device_caches")
    entry = caches.get(torch.cuda.current_device()) if hasattr(caches, "get") else None
    return len(entry[0]) if entry else sum(len(v[0]) for v in caches.values())


@_codec_gpu
def test_resident_decode_kernels_compile_once_across_sizes(monkeypatch):
    """Region sizes, chunk sizes and short last chunks are runtime arguments: one compiled variant of the
    one-launch kernel and of the per-chunk kernel over every shape."""
    shapes = [(_codec.GROUP + 256, _codec.GROUP), (3 * _codec.GROUP + 4096 + 512, 2 * _codec.GROUP),
              (5 * _codec.GROUP, 4 * _codec.GROUP), (2 * _codec.GROUP + 1024, 3 * _codec.GROUP)]
    for one in (1, 0):
        monkeypatch.setattr(_codec, "_ONE_LAUNCH", one)
        for k, (words, chunk) in enumerate(shapes):
            c, blob, raw = _resident(words, chunk, k)
            out = torch.full((c.raw_nbytes,), 0xCD, dtype = torch.uint8, device = raw.device)
            s = torch.cuda.Stream(raw.device)
            s.wait_stream(torch.cuda.current_stream(raw.device))
            done = torch.cuda.Event()
            _codec.decode_resident(c, blob, out, s, done)
            torch.cuda.current_stream(raw.device).wait_event(done)
            assert torch.equal(out, raw), (one, words, chunk)
    assert _variants(_codec._TRITON_REGION) <= 1
    assert _variants(_codec._triton_kernels()[2]) <= 1


@_codec_gpu
def test_resident_decode_replays_bitwise_in_a_cuda_graph():
    """No host sync inside decode_resident: it captures on the capture stream and each replay rewrites the
    same bytes."""
    c, blob, raw = _resident(3 * _codec.GROUP + 4096, 2 * _codec.GROUP, 7)
    d = raw.device
    out = torch.zeros(c.raw_nbytes, dtype = torch.uint8, device = d)
    s = torch.cuda.Stream(d)
    s.wait_stream(torch.cuda.current_stream(d))
    with torch.cuda.stream(s):
        _codec.decode_resident(c, blob, out, s, torch.cuda.Event())   # compile outside the capture
    torch.cuda.synchronize(d)
    out.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream = s):
        _codec.decode_resident(c, blob, out, s, torch.cuda.Event())
    torch.cuda.current_stream(d).wait_stream(s)
    for _ in range(2):
        out.zero_()
        g.replay()
        torch.cuda.synchronize(d)
        assert torch.equal(out, raw)




@_codec_gpu
def test_vram_install_fails_cleanly_when_even_an_encoding_does_not_fit(monkeypatch):
    """Both uploads of one layer's encoding fail after its originals went: the install raises and its rollback
    restores every weight exactly from the host copy (nothing lost, no unbudgeted host RAM tier)."""
    base = _stack()
    want = _frozen(base)
    real_encode = _codec.encode_region

    def encode(raw, *args, **kwargs):
        if raw.device.type == "cuda":
            raise torch.cuda.OutOfMemoryError("simulated: no room for a raw layer")
        return real_encode(raw, *args, **kwargs)

    monkeypatch.setattr(_codec, "encode_region", encode)
    real_to = torch.Tensor.to
    fails = [0]

    def to(t, *args, **kwargs):
        dev = args[0] if args else kwargs.get("device")
        if (t.device.type == "cpu" and isinstance(dev, torch.device) and dev.type == "cuda" and t.dtype == torch.uint8
                and fails[0] < 2):
            fails[0] += 1     # the first layer: both uploads of its encoding fail
            raise torch.cuda.OutOfMemoryError("simulated: no room even for the encoding")
        return real_to(t, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    layers = copy.deepcopy(base)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_VRAM_CODEC", "1")
    with pytest.raises(torch.cuda.OutOfMemoryError):
        BlockSwap(layers, 11, prefetch_depth = 2, placement = "tail")
    monkeypatch.setattr(torch.Tensor, "to", real_to)
    assert fails[0] == 2
    sd = layers.state_dict()
    for k, v in want.items():
        assert sd[k].device.type == "cuda" and torch.equal(sd[k].to(v.device), v), k


@_codec_gpu
def test_remove_drops_the_vram_decoders_before_the_host_decode_retry(monkeypatch):
    """remove() near capacity: once a card decode of a region fails it decodes on the host, and by then no
    reference (the VRAM tier's own included) keeps the decoder buffers alive."""
    import gc
    import weakref
    base = _stack()
    want = _frozen(base)
    layers, sw = _install(base, 11, monkeypatch)
    dec_refs = [weakref.ref(d) for d in sw._vram_decoders.values()]
    assert dec_refs
    real = _mod._Block._region_on
    seen = []

    def region_on(b, d, target):
        if not seen:
            seen.append("card decode refused")
            raise torch.cuda.OutOfMemoryError("simulated: no room for a decoded region")
        return real(b, d, target)

    real_cpu = _codec.decode_region_cpu

    def decode_cpu(*args, **kwargs):
        gc.collect()
        seen.append([r() is not None for r in dec_refs])
        return real_cpu(*args, **kwargs)

    monkeypatch.setattr(_mod._Block, "_region_on", region_on)
    monkeypatch.setattr(_codec, "decode_region_cpu", decode_cpu)
    sw.remove()
    assert len(seen) > 1 and not any(any(x) for x in seen[1:]), seen
    sd = layers.state_dict()
    for k, v in want.items():
        assert torch.equal(sd[k].to(v.device), v), k



@_codec_gpu
def test_remove_moves_a_refused_raw_region_to_the_host_when_its_copy_does_not_fit(monkeypatch):
    """A region the codec refused stays raw on its card. When remove() has no room for a second raw copy beside
    it, the region moves to the host, its VRAM goes back, and the weights still come back bitwise."""
    monkeypatch.setattr(_codec, "encode_region", lambda *args, **kwargs: None)
    base = _stack()
    want = _frozen(base)
    layers, sw = _install(base, 11, monkeypatch)
    raw_blocks = [b for b in sw.blocks if not b.resident and b.in_vram() and not b.compressed()]
    assert raw_blocks
    real = _mod._restore_raw_weights
    seen = []

    def restore_raw(b):
        if b is raw_blocks[-1] and not seen:
            seen.append(b.in_vram())
            raise torch.cuda.OutOfMemoryError("simulated: no room for a second raw copy")
        seen.append(b.in_vram()) if b is raw_blocks[-1] else None
        return real(b)

    monkeypatch.setattr(_mod, "_restore_raw_weights", restore_raw)
    sw.remove()
    # First try with the raw region on the card, the retry after it moved to the host.
    assert seen == [True, False], seen
    sd = layers.state_dict()
    for k, v in want.items():
        assert torch.equal(sd[k].to(v.device), v), k
        assert sd[k].device.type == "cuda", k


@_codec_gpu
def test_vram_install_refuses_host_packing_without_host_room(monkeypatch):
    """No VRAM to encode a layer on the card and no host RAM for the raw layer plus its encoding: the install
    fails before any original is released, and every weight is intact."""
    base = _stack()
    want = _frozen(base)
    real_encode = _codec.encode_region
    host_encodes = []

    def encode(raw, *args, **kwargs):
        if raw.device.type == "cuda":
            raise torch.cuda.OutOfMemoryError("simulated: no room for a raw layer")
        if kwargs.get("fixed_width"):     # a pack, not the codec's own self-check
            host_encodes.append(raw.numel())
        return real_encode(raw, *args, **kwargs)

    monkeypatch.setattr(_codec, "encode_region", encode)
    real_free = _mod._host_free
    packing = [False]
    real_pack = _mod._Block.pack_vram

    def pack_vram(b, *args, **kwargs):
        packing[0] = True
        try:
            return real_pack(b, *args, **kwargs)
        finally:
            packing[0] = False

    def host_free():
        total, avail = real_free()
        return (total, 1 << 20) if packing[0] else (total, avail)

    monkeypatch.setattr(_mod._Block, "pack_vram", pack_vram)
    monkeypatch.setattr(_mod, "_host_free", host_free)
    layers = copy.deepcopy(base)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_VRAM_CODEC", "1")
    with pytest.raises(torch.cuda.OutOfMemoryError, match = "no host RAM"):
        BlockSwap(layers, 11, prefetch_depth = 2, placement = "tail")
    assert host_encodes == []
    sd = layers.state_dict()
    for k, v in want.items():
        assert sd[k].device.type == "cuda" and torch.equal(sd[k].to(v.device), v), k


@_codec_gpu
def test_vram_blocks_publish_no_host_reservation(monkeypatch):
    """VRAM-tier blocks take no host RAM: packing them publishes nothing, so another rank never reads a host
    block before them as already packed."""
    base = _stack()
    published = []
    real = BlockSwap._publish_packed
    monkeypatch.setattr(BlockSwap, "_publish_packed", lambda self, k: (published.append(k), real(self, k))[1])
    layers, sw = _install(base, 11, monkeypatch)
    assert sw.stats()["vram_codec"]["layers"] == 11
    assert published == [], published
    sw.remove()


def test_resident_decode_refuses_the_huffman_format():
    """decode_resident reads only the fixed-width format; a Huffman region is refused, not misread."""
    if not hasattr(_codec, "huff_enabled"):
        pytest.skip("no Huffman format in this codec")
    raw = (torch.randn(8 * _codec.GROUP, generator = torch.Generator().manual_seed(0)) * 0.02).to(torch.bfloat16)
    raw = raw.view(torch.uint8)
    parts, c = _codec.encode_region(raw, max_escape_fraction = 1.0)
    assert c.kind == "huff"
    with pytest.raises(ValueError, match = "fixed-width"):
        _codec.decode_resident(c, torch.zeros(c.nbytes, dtype = torch.uint8), torch.zeros(c.raw_nbytes, dtype = torch.uint8),
                               None, None)
    parts, c = _codec.encode_region(raw, max_escape_fraction = 1.0, fixed_width = True)
    assert c.kind == "v1"
