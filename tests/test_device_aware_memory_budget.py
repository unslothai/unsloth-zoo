# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import importlib
import types

import pytest

GIB = 1024 ** 3


@pytest.fixture(autouse = True)
def _allow_cpu_import(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")


def _modules():
    try:
        ce = importlib.import_module("unsloth_zoo.fused_losses.cross_entropy_loss")
        tiled = importlib.import_module("unsloth_zoo.memory_budget")
    except ImportError as e:
        pytest.skip(f"unsloth_zoo import unavailable: {e}")
    return ce, tiled


class _FakeCuda:
    """Two GPUs with different free memory; the process lives on GPU 1 (rank 1)."""

    def __init__(self, free_by_index, current = 1):
        self.free_by_index = dict(free_by_index)
        self.current = current
        self.queried = []

    def is_available(self):
        return True

    def current_device(self):
        return self.current

    def mem_get_info(self, device = None):
        if device is None:
            index = self.current
        elif isinstance(device, int):
            index = device
        else:
            index = device.index if device.index is not None else self.current
        self.queried.append(index)
        free = self.free_by_index[index]
        return (free, 80 * GIB)


def _mock(monkeypatch, free_by_index, current = 1):
    ce, tiled = _modules()
    fake = _FakeCuda(free_by_index, current)
    monkeypatch.setattr(tiled, "DEVICE_TYPE", "cuda", raising = False)
    monkeypatch.setattr(tiled.torch, "cuda", fake, raising = False)
    ce._get_chunk_multiplier.cache_clear()
    return ce, tiled, fake


def test_default_budget_uses_current_device_not_gpu0(monkeypatch):
    _, tiled, fake = _mock(monkeypatch, {0: 2 * GIB, 1: 20 * GIB}, current = 1)
    assert tiled._default_target_gb() == pytest.approx(10.0)
    assert 0 not in fake.queried, fake.queried


def test_default_budget_uses_the_given_device(monkeypatch):
    _, tiled, fake = _mock(monkeypatch, {0: 2 * GIB, 1: 20 * GIB}, current = 0)
    import torch as real_torch
    assert tiled._default_target_gb(real_torch.device("cuda", 1)) == pytest.approx(10.0)
    assert fake.queried == [1], fake.queried


MIB = 1024**2


@pytest.fixture
def fused_linear():
    from unsloth_zoo.fused_losses import fused_linear
    fused_linear._budget_bytes.cache_clear()
    yield fused_linear
    fused_linear._budget_bytes.cache_clear()


@pytest.mark.parametrize("unused,room,rows,tiles", [(2 * GIB, 256, 256, 4096), (200 * MIB, 64, 64, 1024), (0, 32, 32, 512)])
def test_the_loss_on_a_full_card_counts_what_torch_holds_unused(monkeypatch, fused_linear, unused, room, rows, tiles):
    """The driver had 3 MiB left: Gemma 4 E4B's loss ran in chunks of 24 rows, five times as long."""
    from unsloth_zoo.fused_losses import chunked_logprob
    import torch
    ce, tiled, fake = _mock(monkeypatch, {0: 80 * GIB, 1: 3 * MIB})
    fake.memory_allocated = lambda device = None: 9 * GIB
    fake.memory_reserved = lambda device = None: 9 * GIB + unused
    free = min(max(unused / 2, 32 * MIB), 256 * MIB) / GIB
    assert ce._free_target_gb() == pytest.approx(free)
    assert chunked_logprob._default_chunk_gb() == pytest.approx(free)
    assert fused_linear._budget_bytes(None) == room * MIB
    assert fused_linear.fused_linear_rows(4000, 2560, 262_144) == rows
    card = torch.device("cuda", 1)
    assert fused_linear.fused_linear_rows(4000, 2560, 262_144, device = card) == max(rows, 128)
    assert fused_linear.fused_linear_rows(5, 2560, 262_144, device = card) == 5
    with monkeypatch.context() as patch:
        patch.setattr(fused_linear, "_CHUNK_GB", 1 / 64)  # set by the user
        fused_linear._budget_bytes.cache_clear()
        assert fused_linear.fused_linear_rows(4000, 2560, 262_144, device = card) == 16
    fused_linear._budget_bytes.cache_clear()
    fused_linear._FULL[card] = 1  # 128 rows did not fit
    assert fused_linear.fused_linear_rows(4000, 2560, 262_144, device = card) == rows
    monkeypatch.setattr(fused_linear, "_BWD_TILE_BYTES", 256 * MIB)
    monkeypatch.setattr(fused_linear, "_FWD_TILE_COLS", 16384)
    assert fused_linear._tiled_layout(9000, 262_144, 0, 4, None) == (tiles, 16384)


def test_the_loss_asks_again_only_while_the_card_is_full(monkeypatch, fused_linear):
    _, _, fake = _mock(monkeypatch, {0: 80 * GIB, 1: 80 * MIB})
    fake.memory_allocated = fake.memory_reserved = lambda device = None: 9 * GIB
    rooms = []
    for free in (80 * MIB, 60 * MIB, 200 * MIB, 90 * MIB, 3 * GIB, 10 * MIB):
        fake.free_by_index[1] = free
        rooms.append(fused_linear._budget_bytes(None) / MIB)
    assert rooms == [32, 32, 64, 64, 1536, 1536]
    assert len(fake.queried) == 5


@pytest.mark.parametrize("fits,tried", [(100, [2048, 256, 64]), (1, [2048, 256, 64, 16, 4])])
def test_a_loss_that_runs_out_of_memory_takes_smaller_chunks(monkeypatch, fused_linear, fits, tried):
    import torch
    _, _, fake = _mock(monkeypatch, {0: 80 * GIB, 1: 60 * MIB})
    fake.memory_allocated = fake.memory_reserved = lambda device = None: 9 * GIB
    card = types.SimpleNamespace(device = torch.device("cuda", 1))
    fused_linear._ROOM[card.device] = 2048 * MIB
    monkeypatch.setattr(fused_linear, "_use_triton", lambda device: False)
    rooms = []

    @fused_linear._guarded
    def loss(hidden, weight, ext_w = None):
        rooms.append(fused_linear._budget_bytes(weight.device) / MIB)
        if rooms[-1] > fits:
            raise torch.OutOfMemoryError("CUDA out of memory.")
        return "loss"

    with pytest.raises(torch.OutOfMemoryError):
        loss(None, card, ext_w = object())  # part of its sum may already be in the caller's gradient
    assert rooms == [2048]
    rooms.clear()
    if fits > 4:
        assert loss(None, card) == "loss"
    else:
        with pytest.raises(torch.OutOfMemoryError):
            loss(None, card)
    assert rooms == tried
    assert fused_linear._budget_bytes(card.device) == max(rooms[-1], 32) * MIB


def test_cpu_operand_budgets_from_host_ram(monkeypatch):
    _, tiled, fake = _mock(monkeypatch, {0: 2 * GIB, 1: 20 * GIB})
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available = 6 * GIB))
    import torch
    assert tiled._default_target_gb(torch.device("cpu")) == pytest.approx(3.0)
    assert fake.queried == []


def test_fused_ce_budget_is_measured_once_per_device(monkeypatch):
    import torch
    ce, tiled, fake = _mock(monkeypatch, {0: 80 * GIB, 1: 8 * GIB}, current = 1)
    first = ce.get_chunk_size(1, 16_384, 151_936)
    fake.free_by_index[1] = 1 * GIB
    again = ce.get_chunk_size(1, 16_384, 151_936)
    assert again == first
    assert fake.queried == [1], fake.queried
    ce.get_chunk_size(1, 16_384, 151_936, device = torch.device("cuda", 0))
    assert fake.queried == [1, 0], fake.queried



def test_fused_ce_budget_is_read_once_per_device_across_shapes(monkeypatch):
    ce, tiled, fake = _mock(monkeypatch, {0: 80 * GIB, 1: 8 * GIB}, current = 1)
    ce.get_chunk_size(1, 16_384, 151_936)
    ce.get_chunk_size(1, 8_192, 151_936, fixed_gb = 0.5)
    ce.get_chunk_size(2, 4_096, 262_144, fixed_gb = 1.25)
    assert fake.queried == [1], fake.queried

def test_fused_ce_explicit_budget_stays_cached(monkeypatch):
    ce, _, fake = _mock(monkeypatch, {0: 80 * GIB, 1: 8 * GIB})
    a = ce.get_chunk_size(1, 16_384, 151_936, target_gb = 2.0)
    b = ce.get_chunk_size(1, 16_384, 151_936, target_gb = 2.0)
    assert a == b
    assert ce._get_explicit_chunk_multiplier.cache_info().hits >= 1
    assert fake.queried == []


@pytest.mark.parametrize("route", ["torch_func", "fused_linear"])
def test_fused_ce_budgets_the_lm_head_device(monkeypatch, route):
    ce, tiled = _modules()
    import torch
    seen = []
    sentinel = object()

    def record(device = sentinel):
        seen.append(device)
        return 4.0

    if route == "torch_func":
        monkeypatch.setattr(ce, "_CHUNKED_CE", False)
        monkeypatch.setattr(ce, "_free_target_gb", record)
        ce._get_chunk_multiplier.cache_clear()
    else:
        fl = importlib.import_module("unsloth_zoo.fused_losses.fused_linear")
        monkeypatch.setattr(tiled, "_default_target_gb", record)
        fl._budget_bytes.cache_clear()
        monkeypatch.setattr(fl, "_budget_bytes", fl._budget_bytes)
    torch.manual_seed(0)
    hidden = torch.randn(2, 6, 16, requires_grad = True)
    weight = torch.randn(64, 16, requires_grad = True)
    labels = torch.randint(0, 64, (2, 6))
    loss = ce.unsloth_fused_ce_loss(
        trainer = None, hidden_states = hidden, lm_head_weight = weight,
        lm_head_bias = None, labels = labels,
    )
    loss.backward()
    if route == "fused_linear":
        fl._budget_bytes.cache_clear()
    assert seen and all(isinstance(d, torch.device) and d == weight.device for d in seen), seen


def test_tiled_mlp_budget_follows_the_module_device(monkeypatch):
    import torch
    from unsloth_zoo import tiling_registry
    seen = []

    def record(device = None):
        seen.append(device)
        return 0.001

    # Planned at install (outside any compiled region) from the module's own device, never per forward.
    monkeypatch.setattr(tiling_registry, "_default_target_gb", record)

    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = torch.nn.Linear(16, 32)
            self.down = torch.nn.Linear(32, 16)

        def forward(self, x):
            return self.down(torch.nn.functional.gelu(self.up(x)))

    mlp = MLP()
    tiling_registry.install_module(mlp, "auto")
    x = torch.randn(2, 64, 16, requires_grad = True)
    mlp(x).sum().backward()
    mlp(x).sum().backward()
    assert seen == [mlp.up.weight.device], seen
