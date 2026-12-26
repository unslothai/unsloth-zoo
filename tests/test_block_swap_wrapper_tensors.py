# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""offload_layers swaps the tensors inside a wrapper (torchao's Float8Tensor of load_in_fp8, its int8 tensors)."""

import types

import pytest
import torch
from torch import nn

pytest.importorskip("torchao")
quantize_ = pytest.importorskip("torchao.quantization").quantize_
from torchao.quantization import Int8WeightOnlyConfig, PerBlock, PerRow  # noqa: E402

try:
    from torchao.quantization import Float8Tensor
except ImportError:
    pytest.skip("this torchao has no Float8Tensor", allow_module_level = True)

import unsloth_zoo.block_swap as bs  # noqa: E402

DIM = 128


class _Event:
    def __init__(self, *args, **kwargs):
        pass

    def record(self, *args):
        pass

    wait = synchronize = record

    def query(self):
        return True

    def elapsed_time(self, other):
        return 0.0


class _Stream:
    def __init__(self, device = None):
        self.device = device

    def wait_stream(self, other):
        pass

    wait_event = wait_stream

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.fixture(autouse = True)
def cpu_streams(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d = None: _Stream(d))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d = None: None)
    monkeypatch.setattr(bs, "_can_register", lambda: False)
    monkeypatch.setattr(bs, "_host_reserve", lambda total: 0)
    monkeypatch.setattr(bs, "_host_memory", lambda: (64 << 30, 32 << 30))
    monkeypatch.setenv("UNSLOTH_DISABLE_PINNED_MEMORY", "1")
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)


def _fp8(granularity):
    def quantize(linear):
        linear.weight = nn.Parameter(
            Float8Tensor.from_hp(linear.weight.data, granularity = granularity), requires_grad = False)
    return quantize


def _int8(linear):
    quantize_(linear, Int8WeightOnlyConfig())
    linear.weight.requires_grad_(False)


KINDS = {"plain": lambda linear: None, "fp8_row": _fp8(PerRow()), "fp8_block": _fp8(PerBlock([64, 64])), "int8": _int8}
wrapper_kinds = pytest.mark.parametrize("quantize", list(KINDS.values())[1:], ids = list(KINDS)[1:])
kinds = pytest.mark.parametrize("quantize", KINDS.values(), ids = KINDS.keys())


class _Layer(nn.Module):
    def __init__(self, quantize, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.q_proj, self.o_proj = (nn.Linear(DIM, DIM, dtype = torch.bfloat16) for _ in range(2))
        self.norm = nn.Parameter(torch.ones(DIM, dtype = torch.bfloat16), requires_grad = False)
        self.lora_A = nn.Parameter(torch.randn(DIM, dtype = torch.bfloat16) * 0.01)
        for linear in (self.q_proj, self.o_proj):
            linear.requires_grad_(False)
            quantize(linear)

    def forward(self, x):
        for linear in (self.q_proj, self.o_proj):   # dequantized here: the CPU has no float8 matmul
            weight = linear.weight.dequantize() if bs._wraps(linear.weight) else linear.weight
            x = nn.functional.linear(x, weight, linear.bias)
        return x * self.norm + self.lora_A


def _layers(quantize, n = 4):
    return nn.ModuleList([_Layer(quantize, seed) for seed in range(n)])


def _step(layers):
    torch.manual_seed(9)
    x = torch.randn(2, 16, DIM, dtype = torch.bfloat16, requires_grad = True)
    out = x
    for layer in layers:
        out = layer(out)
    grads = torch.autograd.grad(out.float().square().mean(), [x, *(layer.lora_A for layer in layers)])
    return [out.detach(), *grads]


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict = True))


def _bytes(t):
    return [x.detach().clone().contiguous().reshape(-1).view(torch.uint8) for x in bs._tensors(t)]


def _swap(layers, indices = (1, 2, 3), depth = 1):
    return bs.BlockSwap(layers, list(indices), prefetch_depth = depth, device = torch.device("cpu"))


@kinds
def test_training_step_equals_resident_layers(quantize):
    layers = _layers(quantize)
    want = _step(layers)
    swap = _swap(layers)
    inner = bs._tensors(layers[2].q_proj.weight)
    assert len(inner) >= 1 and all(t.numel() == 0 for t in inner)
    for _ in range(2):
        assert _same(_step(layers), want)
    swap.remove()
    assert layers[2].q_proj.weight.shape == bs._tensors(layers[2].q_proj.weight)[0].shape == (DIM, DIM)
    assert _same(_step(layers), want)


@wrapper_kinds
def test_bytes_equal_the_plan(quantize):
    layers = _layers(quantize)
    real = sum(t.nbytes for p in layers[2].parameters() if not p.requires_grad for t in bs._tensors(p))
    dense = sum(p.nbytes for p in layers[2].parameters() if not p.requires_grad)
    assert real < 0.6 * dense
    # What offload_layers = "auto" adds up per layer, and what the swap then allocates (512-byte aligned tensors).
    assert sum(p.nbytes for _, p in bs._swappable(layers[2])) == real
    swap = _swap(layers, depth = 1)
    count = len(bs._swappable(layers[2]))
    assert real <= swap.blocks[1].nbytes() <= real + 512 * count + 4096
    assert swap.host_bytes() == 3 * swap.blocks[1].nbytes()
    sigs = [tuple(s[:2] for s in b.sig) for b in swap.blocks]
    planned = bs._pool_bytes([b.nbytes() for b in swap.blocks], 1, sigs)
    assert planned == swap.pool_bytes() == 2 * swap.blocks[1].nbytes()
    # On the card: the resident layer plus the slots, nothing left behind in the wrappers.
    held = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for layer in layers for p in layer.parameters() if not p.requires_grad for t in bs._tensors(p)}
    assert sum(held.values()) <= real + planned
    swap.remove()


@kinds
def test_host_load_counts_and_moves_the_inner_tensors(quantize):
    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList(
                [nn.Sequential(nn.Linear(DIM, DIM, bias = False, dtype = torch.bfloat16)) for _ in range(4)])

    with torch.device("meta"):
        model = _Model()
    state = bs._HostLoad([1, 2, 3], "tail")
    state.bind(model)
    linear = nn.Linear(DIM, DIM, bias = False, dtype = torch.bfloat16)
    quantize(linear)
    model.model.layers[1][0].weight = linear.weight
    real = sum(t.nbytes for t in bs._tensors(linear.weight))
    state.evict(1)
    assert state.done_bytes == [real]
    # The two layers still on meta are declared in bfloat16 and projected at the real size.
    assert state._layers_to_come(real, 1) == [real, real]


@kinds
def test_state_dict_round_trip(quantize):
    layers, other = _layers(quantize), _layers(quantize, n = 5)[1:]
    saved = {k: _bytes(v) for k, v in layers.state_dict().items()}
    want = _step(other)
    swap = _swap(layers)
    out = layers.state_dict()
    assert {k: type(v) for k, v in out.items()} == {k: type(v) for k, v in other.state_dict().items()}
    assert all(_same(_bytes(v), saved[k]) for k, v in out.items())
    layers.load_state_dict(other.state_dict())
    now = {k: _bytes(v) for k, v in layers.state_dict().items()}
    assert [k for k, v in other.state_dict().items() if not _same(now[k], _bytes(v))] == []
    assert _same(_step(layers), want)
    if bs._wraps(layers[2].q_proj.weight):
        with pytest.raises(RuntimeError, match = "another layout"):
            layers[2].q_proj.load_state_dict({"weight": torch.zeros(DIM, DIM), "bias": layers[2].state_dict()["q_proj.bias"]})
    swap.remove()
    assert _same(_step(layers), want)


@kinds
def test_deferred_state_dict_of_a_compressed_or_disk_layer(quantize, monkeypatch):
    layers = _layers(quantize)
    want = _bytes(layers[2].q_proj.weight)
    swap = _swap(layers)
    block = swap.blocks[1]
    monkeypatch.setattr(bs._Block, "compressed", lambda self: self is block)
    with bs.deferred_swapped_state_dict() as resolve:
        value = layers[2].state_dict()["q_proj.weight"]
        assert value.is_meta and value.shape == (DIM, DIM)
        with bs.swapped_weights_resident(layers[2].q_proj):
            got = resolve(value)
            assert bs._wraps(got) == bs._wraps(layers[2].q_proj.weight) and _same(_bytes(got), want)
    monkeypatch.undo()


@kinds
def test_moving_the_model_keeps_the_swapped_tensors(quantize):
    layers = _layers(quantize)
    want = _step(layers)
    swap = _swap(layers)
    layers.to(torch.device("cpu"))
    layers.to(dtype = torch.bfloat16)
    ids = {id(t) for t in swap.blocks[1].params}
    assert all(id(t) in ids for t in bs._tensors(layers[2].q_proj.weight))
    assert _same(_step(layers), want)
    swap.remove()


@kinds
def test_weight_bound_after_the_install_is_adopted(quantize):
    layers, other = _layers(quantize), _layers(quantize, n = 5)[1:]
    swap = _swap(layers)
    with bs.swapped_weights_resident(layers[2]):
        layers[2].q_proj.weight = other[2].q_proj.weight
    assert all(t.numel() == 0 for t in bs._tensors(layers[2].q_proj.weight))
    want = _layers(quantize)
    want[2].q_proj.weight = _layers(quantize, n = 5)[3].q_proj.weight
    assert _same(_step(layers), _step(want))
    swap.remove()


@wrapper_kinds
def test_wrapper_made_in_host_ram_moves_to_its_card(quantize):
    layers = _layers(quantize)
    kind = type(layers[1].q_proj.weight)
    swap = _swap(layers)
    want = _step(layers)
    block, before = swap.blocks[1], layers[2].q_proj.weight
    old = list(block.params)
    block.devices = [torch.device("cpu", 0)] * len(old)   # another name than the wrapper's "cpu"
    block.wrap_on_card()
    weight = layers[2].q_proj.weight
    assert weight is not before and isinstance(weight, kind) and isinstance(weight, nn.Parameter)
    assert weight.shape == (DIM, DIM) and not weight.requires_grad
    slots = bs._slots_of(block.index, weight)
    assert [id(block.params[k]) for k in slots] == [id(t) for t in bs._tensors(weight)]
    assert all(block.params[k].data.shape == old[k].data.shape for k in slots)
    assert block.index == {id(t): k for k, t in enumerate(block.params)}
    assert _same(_step(layers), want)


def test_plain_tensors_are_their_own_storage():
    p = nn.Parameter(torch.zeros(4, 4))
    assert not bs._wraps(p) and bs._tensors(p) == [p] and bs._own_bytes(p) == p.nbytes


@kinds
def test_one_linear_without_a_bias_is_fetched(quantize):
    layers = _layers(quantize)
    for layer in layers:
        layer.q_proj.bias = None
    linear = layers[2].q_proj
    want = _bytes(linear.weight)
    swap = _swap(layers)
    assert all(t.numel() == 0 for t in bs._tensors(linear.weight))
    with bs.swapped_weights_resident(linear):   # how a merged save reads one LoRA base weight
        assert _same(_bytes(linear.weight), want)
    assert all(t.numel() == 0 for t in bs._tensors(linear.weight))
    assert bs.remove_block_swaps(linear) == 1 and not swap.blocks


@kinds
def test_weight_shared_by_two_layers_is_not_spilled(quantize, monkeypatch):
    layers = _layers(quantize)
    layers[3].q_proj.weight = layers[2].q_proj.weight
    state = bs._HostLoad([2, 3], "tail")
    state.layers, state.indices, state.ckpt_index = layers, [2, 3], False
    seen = []
    monkeypatch.setattr(bs, "_spill_layer_weights", lambda layer, others, *args, **kwargs: seen.extend(
        id(t) for _, t in bs._swappable(layer) if id(t) not in others) or 0)
    state._spill_layer(2, layers[2])
    assert seen and not {id(t) for t in bs._tensors(layers[2].q_proj.weight)} & set(seen)
    assert {id(t) for t in bs._tensors(layers[2].o_proj.weight)} <= set(seen)
