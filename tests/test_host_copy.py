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

"""Card to RAM through one small page-locked buffer: same bytes, freed after use, and the plain copy otherwise."""

import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from unsloth_zoo import host_copy as mod

MB = 1 << 20
SIZE = mod._PART * mod._PARTS


class _Event:
    """What was copied "without waiting" lands only at synchronize(), as on a card."""
    card = None

    def record(self):
        with self.card.lock:
            self.copies, self.card.fresh = self.card.fresh, []
            self.card.flying += self.copies

    def synchronize(self):
        with self.card.lock:
            for part, data in self.copies:
                torch.Tensor.copy_(part, data)
            self.card.flying = [c for c in self.card.flying if all(c is not d for d in self.copies)]
            self.copies = []


class _Pages(torch.Tensor):
    card = None

    def __getitem__(self, key):
        return torch.Tensor.__getitem__(self, key).as_subclass(_Pages)

    def copy_(self, src, non_blocking = False):
        assert non_blocking
        assert all(self.data_ptr() != p.data_ptr() for p, _ in self.card.flying + self.card.fresh), "part in use"
        self.card.fresh.append((self.as_subclass(torch.Tensor), src.clone()))
        return self


class _Card:
    def __init__(self):
        self.flying, self.fresh, self.lock = [], [], threading.Lock()


@pytest.fixture
def card():
    _Event.card = _Pages.card = made = _Card()
    with ThreadPoolExecutor(mod._PARTS) as threads:
        made.held = lambda: (torch.full((SIZE,), 255, dtype = torch.uint8).as_subclass(_Pages), None, threads)
        yield made
    _Event.card = _Pages.card = None


@pytest.mark.parametrize("nbytes", [1, 8 * MB - 1, 8 * MB, 8 * MB + 1, 32 * MB, 41 * MB + 7])
def test_every_byte_arrives_and_no_part_is_refilled_early(card, nbytes):
    src = torch.randint(0, 255, (nbytes,), dtype = torch.uint8)
    out = torch.zeros_like(src)
    mod._copy_in_parts(out, src, card.held(), _Event)
    assert torch.equal(out, src) and not card.flying


def _on_the_fake_card(monkeypatch, card):
    monkeypatch.setattr(mod, "_takes_the_buffer", lambda t: True)
    monkeypatch.setattr(mod, "_buffer", card.held)
    monkeypatch.setattr(torch.cuda, "Event", _Event)


@pytest.mark.parametrize("nbytes", [1, 8 * MB, 8 * MB + 1, 32 * MB, 41 * MB + 7])
def test_a_file_gets_every_byte_in_order(monkeypatch, card, nbytes):
    _on_the_fake_card(monkeypatch, card)
    src, got = torch.randint(0, 255, (nbytes,), dtype = torch.uint8), bytearray()
    parts = mod.Parts(src)
    for at, data in parts:
        assert at == len(got)
        got += memoryview(data)
    assert parts.nbytes == nbytes and bytes(got) == src.numpy().tobytes()
    assert not card.flying and not mod._COPYING.locked()


def test_a_file_gets_the_rest_the_plain_way_after_an_error(monkeypatch, card):
    _on_the_fake_card(monkeypatch, card)
    src, got, real, calls = torch.randint(0, 255, (41 * MB,), dtype = torch.uint8), bytearray(), _Event.synchronize, []

    def third_fails(self):
        calls.append(1)
        real(self)
        if len(calls) == 3:
            raise RuntimeError("the card is gone")
    monkeypatch.setattr(_Event, "synchronize", third_fails)
    for at, data in mod.Parts(src):
        assert at == len(got)
        got += memoryview(data)
    assert bytes(got) == src.numpy().tobytes() and not card.flying and not mod._COPYING.locked()


def test_a_writer_that_stops_early_leaves_nothing_behind(monkeypatch, card):
    _on_the_fake_card(monkeypatch, card)
    for _ in mod.Parts(torch.zeros(41 * MB, dtype = torch.uint8)):
        break
    gc.collect()
    assert not card.flying and not mod._COPYING.locked()


def test_nothing_is_still_copying_after_an_error(card):
    src = torch.zeros(20 * MB, dtype = torch.uint8)
    with pytest.raises(ValueError):
        mod._copy_in_parts(torch.zeros(3 * MB, dtype = torch.uint8), src, card.held(), _Event)
    assert not card.flying


def test_the_buffer_lives_as_long_as_its_last_user(monkeypatch):
    made = []

    class Buffer:
        def __getitem__(self, i):
            return (None, None, threads)[i]

    threads = ThreadPoolExecutor(1)

    def make():
        made.append(weakref.ref(b := Buffer()))
        return b
    monkeypatch.setattr(mod, "_lock_pages", make)
    assert mod._buffer() is None and not made
    with mod.fast_copies_to_ram():
        assert not made
        assert isinstance(mod._buffer(), Buffer)
        with pytest.raises(ValueError), mod.fast_copies_to_ram():
            raise ValueError
        assert isinstance(mod._buffer(), Buffer) and len(made) == 1
    gc.collect()
    assert made[0]() is None and mod._buffer() is None
    with pytest.raises(RuntimeError):
        threads.submit(int)  # its threads end with it


def test_a_refusal_is_asked_once_per_run(monkeypatch):
    asked = []
    monkeypatch.setattr(mod, "_lock_pages", lambda: asked.append(1))
    for _ in range(2):
        with mod.fast_copies_to_ram():
            assert mod._buffer() is None and mod._buffer() is None
    assert len(asked) == 2


@pytest.mark.parametrize("why", ["switched off", "pinning off", "no way to pin", "no free RAM", "refused"])
def test_no_buffer(monkeypatch, why):
    from unsloth_zoo import block_swap
    monkeypatch.setattr(block_swap, "_can_register", lambda: why != "no way to pin")
    monkeypatch.setattr(block_swap, "_host_memory", lambda: (8 << 30, 0 if why == "no free RAM" else 4 << 30))

    def registered(pages, nbytes):
        assert nbytes == SIZE
        if why == "refused":
            raise RuntimeError("cudaHostRegister failed: 2")
        return "locked"
    monkeypatch.setattr(block_swap, "_Registered", registered)
    if why == "switched off":
        monkeypatch.setenv("UNSLOTH_FAST_RAM_COPIES", "0")
    if why == "pinning off":
        monkeypatch.setenv("UNSLOTH_DISABLE_PINNED_MEMORY", "1")
    assert mod._lock_pages() is None


def test_ram_tensors_take_the_plain_copy(monkeypatch):
    monkeypatch.setattr(mod, "_copy_in_parts", lambda *a: pytest.fail("not on a card"))
    t = torch.randn(1024, 1024)
    with mod.fast_copies_to_ram():
        assert mod.to_ram(t) is t
        out = torch.empty_like(t)
        assert mod.to_ram(t, out) is out and torch.equal(out, t)


def test_a_load_and_a_merge_open_and_close_it(monkeypatch):
    from unsloth_zoo import block_swap, saving_utils
    with block_swap.load_layers_to_host(1):
        assert mod._USERS == 1
    assert mod._USERS == 0
    with pytest.raises(BaseException):
        saving_utils.merge_and_overwrite_lora(None, None, None)
    assert mod._USERS == 0


@pytest.fixture
def parts(monkeypatch):
    if not torch.cuda.is_available() or getattr(torch.cuda, "_unsloth_consolidated_spoof", False):
        pytest.skip("needs a card")
    calls, real = [], mod._copy_in_parts
    monkeypatch.setattr(mod, "_copy_in_parts", lambda *a: (calls.append(1), real(*a))[1])
    return calls


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.uint8, torch.int8, torch.bool])
def test_card_tensors_arrive_unchanged(parts, dtype):
    t = torch.randint(0, 2, (3, 1025, 4099), device = "cuda").to(dtype)
    with mod.fast_copies_to_ram():
        for some in (t, t[1:]):
            got = mod.to_ram(some)
            assert got.device.type == "cpu" and not got.is_pinned() and got.dtype == dtype
            assert torch.equal(got, some.cpu())
            out = torch.empty_like(got)
            assert mod.to_ram(some, out) is out and torch.equal(out, got)
        assert len(parts) == 4
        pages = mod._buffer()[0]
        assert pages.is_pinned()
    assert mod._buffer() is None and not pages.is_pinned()


def test_a_buffer_made_in_inference_mode_serves_a_later_load(parts):
    t = torch.randn(2048, 2048, device = "cuda")
    with mod.fast_copies_to_ram():
        with torch.inference_mode():
            assert torch.equal(mod.to_ram(t), t.cpu())
        assert torch.equal(mod.to_ram(t), t.cpu()) and len(parts) == 2


@pytest.mark.parametrize("why", ["small", "strided", "outside"])
def test_the_plain_copy_where_the_buffer_does_not_apply(parts, why):
    t = torch.randn(2048, 2048, device = "cuda")
    t = {"small": t[:4], "strided": t.t(), "outside": t}[why]
    if why == "outside":
        assert torch.equal(mod.to_ram(t), t.cpu())
    else:
        with mod.fast_copies_to_ram():
            assert torch.equal(mod.to_ram(t), t.cpu())
    assert not parts


class _Quantized(torch.nn.Parameter):
    """Rebuilds itself around the move, as bitsandbytes parameters do."""

    def __new__(cls, data, scale):
        self = torch.Tensor._make_subclass(cls, data, False)
        self.scale = scale
        return self

    def to(self, *args, **kwargs):
        return _Quantized(super().to(*args, **kwargs), self.scale.to(*args, **kwargs))


def _model(device):
    model = torch.nn.Sequential(torch.nn.Linear(2048, 1024), torch.nn.Embedding(4099, 513))
    model.to(device)
    model[0].packed = _Quantized(torch.randint(0, 255, (3 * MB + 5,), dtype = torch.uint8, device = device),
                                 torch.randn(7, device = device))
    model.register_buffer("table", torch.randn(1025, 1025, device = device))
    model.tied = model[1].weight
    return model


def _check_move(model):
    want = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert mod.model_to_ram(model) is model
    got = model.state_dict()
    assert list(got) == list(want) and all(torch.equal(got[k], want[k]) for k in want)
    assert all(v.device.type == "cpu" for v in got.values())
    assert type(model[0].packed) is _Quantized
    assert model.tied is model[1].weight and mod._USERS == 0 and mod._BUFFER is None


def test_a_model_moves_without_a_card():
    _check_move(_model("cpu"))


def test_a_model_leaves_the_card(parts):
    _check_move(_model("cuda"))
    assert len(parts) == 4  # the linear weight, the embedding (tied: once), the packed weight, the table


def test_the_mode_leaves_other_calls_alone(monkeypatch):
    monkeypatch.setattr(mod, "to_ram", lambda *a: pytest.fail("not a move off the card"))
    with mod._MovesThroughBuffer():
        t = torch.randn(4, 4)
        assert torch.equal(t.to("cpu", torch.float64), t.double()) and t.to("cpu") is t
        assert torch.equal((t @ t).to("cpu", copy = True), t @ t)


@pytest.mark.parametrize("shard", ["single pass", "one tensor at a time"])
def test_a_shard_from_the_card_equals_one_from_ram(parts, tmp_path, shard):
    from safetensors.torch import load_file, save_file
    from unsloth_zoo import saving_utils as S
    want = {"big": torch.randn(3, 1025, 4099).to(torch.bfloat16), "small": torch.randn(5, 7)}
    src, out = str(tmp_path / "src.safetensors"), str(tmp_path / "out.safetensors")
    save_file({k: torch.zeros_like(v) for k, v in want.items()}, src, metadata = {"format": "pt"})
    with mod.fast_copies_to_ram():
        if shard == "single pass":
            mm = S._SinglePassShardWriter(src, out)
            for k, v in want.items():
                assert S._write_tensor_direct_torch(mm, mm.header_metadata, mm.length_of_header, k, v.cuda(), v.dtype)
            mm.commit()
            mm.close()
        else:
            tensors = S._ShardOnDisk(out, {k: (v.dtype, tuple(v.shape)) for k, v in want.items()}, {"format": "pt"})
            for k, v in want.items():
                tensors[k] = v.cuda()
            tensors.save()
    got = load_file(out)
    assert all(torch.equal(got[k], want[k]) for k in want) and not parts  # no copy in RAM on the way
