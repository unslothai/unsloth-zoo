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

import random
import threading

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from unsloth_zoo import lora_init_seed
from unsloth_zoo.lora_init_seed import (
    LORA_INIT_BASE_SEED,
    reset_default_lora_seed_counter,
    seed_default_lora_init,
)


@pytest.fixture(autouse = True)
def fresh_counter():
    reset_default_lora_seed_counter()
    yield
    reset_default_lora_seed_counter()


def _make(seen, inner = None):
    @seed_default_lora_init
    def get_peft_model(model, r = 16, random_state = None, **kwargs):
        seen.append(random_state)
        if random_state is not None:
            torch.manual_seed(random_state)
            np.random.seed(random_state)
            random.seed(random_state)
        if inner is not None:
            inner(model)
        return torch.randn(4)

    return get_peft_model


def _snapshot():
    return torch.get_rng_state(), np.random.get_state()[1].copy(), random.getstate()


def test_omitted_seed_counts_from_the_base_and_restores_every_stream():
    seen = []
    get_peft_model = _make(seen)
    torch.manual_seed(1)
    np.random.seed(1)
    random.seed(1)
    before = _snapshot()
    first = get_peft_model(None)
    after = _snapshot()
    assert torch.equal(before[0], after[0])
    assert np.array_equal(before[1], after[1]) and before[2] == after[2]
    second = get_peft_model(None, 8)
    assert seen == [LORA_INIT_BASE_SEED, LORA_INIT_BASE_SEED + 1]
    assert not torch.equal(first, second)
    torch.manual_seed(LORA_INIT_BASE_SEED)
    assert torch.equal(first, torch.randn(4))


def test_explicit_seed_is_passed_through_and_left_set():
    seen = []
    get_peft_model = _make(seen)
    out = get_peft_model(None, 16, 5)
    following = torch.randn(4)
    torch.manual_seed(5)
    assert torch.equal(out, torch.randn(4)) and torch.equal(following, torch.randn(4))
    get_peft_model(None)
    assert seen == [5, LORA_INIT_BASE_SEED]


def test_positional_none_and_keyword_none_count_alike():
    seen = []
    get_peft_model = _make(seen)
    get_peft_model(None, 16, None)
    get_peft_model(None, random_state = None)
    assert seen == [LORA_INIT_BASE_SEED, LORA_INIT_BASE_SEED + 1]


def test_nested_calls_reuse_the_outer_scope():
    inner_seen, outer_seen = [], []
    inner = _make(inner_seen)
    outer = _make(outer_seen, inner = lambda model: inner(model))
    outer(None)
    outer(None, random_state = 7)
    assert outer_seen == [LORA_INIT_BASE_SEED, 7]
    assert inner_seen == [None, None]
    outer(None)
    assert outer_seen[-1] == LORA_INIT_BASE_SEED + 1


def test_counter_is_shared_across_threads():
    seen = []
    get_peft_model = _make(seen)
    threads = [threading.Thread(target = get_peft_model, args = (None,)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(seen) == [LORA_INIT_BASE_SEED + i for i in range(8)]


def test_an_error_in_the_body_still_restores_the_rng():
    @seed_default_lora_init
    def get_peft_model(model, random_state = None):
        torch.manual_seed(random_state)
        raise ValueError("boom")

    torch.manual_seed(1)
    before = torch.get_rng_state()
    with pytest.raises(ValueError, match = "boom"):
        get_peft_model(None)
    assert torch.equal(before, torch.get_rng_state())
    assert getattr(lora_init_seed._local, "depth", 0) == 0


class _ReadOnlyState:
    def __init__(self, key):
        self._key = key

    def __len__(self):
        return 1

    def __getitem__(self, i):
        return self._key[0]

    def __iter__(self):
        return iter(self._key)


@pytest.mark.parametrize("writable", [True, False])
def test_mlx_backend_restores_a_writable_key_and_tolerates_a_read_only_one(monkeypatch, writable):
    import sys
    import types

    key = ["caller-key"]
    fake_random = types.SimpleNamespace(state = key if writable else _ReadOnlyState(key))
    fake_random.seed = lambda s: key.__setitem__(0, f"seeded-{s}")
    core = types.ModuleType("mlx.core")
    core.random = fake_random
    mlx = types.ModuleType("mlx")
    mlx.core = core
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    seen = []

    @seed_default_lora_init(backend = "mlx")
    def get_peft_model(model, random_state = 3407):
        seen.append(random_state)
        core.random.seed(random_state)
        random.random()

    random.seed(1)
    before = random.getstate()
    get_peft_model(None, random_state = None)
    assert seen == [LORA_INIT_BASE_SEED]
    assert random.getstate() == before
    assert key[0] == ("caller-key" if writable else f"seeded-{LORA_INIT_BASE_SEED}")
    # A signature default (3407 here) counts as given, so no counter seed is drawn.
    get_peft_model(None)
    assert seen == [LORA_INIT_BASE_SEED, 3407]


def test_single_generator_device_module_is_restored(monkeypatch):
    # torch.manual_seed also reseeds MPS, which has get_rng_state / set_rng_state but no *_all variants.
    restored = []
    import torch.mps

    monkeypatch.setattr(torch.mps, "is_available", lambda: True, raising = False)
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda *a, **k: "caller-mps-state")
    monkeypatch.setattr(torch.mps, "set_rng_state", lambda state, *a, **k: restored.append(state))
    seen = []
    get_peft_model = _make(seen)
    get_peft_model(None)
    assert seen == [LORA_INIT_BASE_SEED]
    assert restored == ["caller-mps-state"]


def test_an_uninitialized_cuda_stays_uninitialized_and_keeps_its_queued_seed(monkeypatch):
    # CPU route on a GPU host: snapshotting CUDA RNG would initialize CUDA; the body's seed must not stay queued.
    import torch.cuda

    tracker = type(torch.cuda._lazy_seed_tracker)()
    tracker.queue_seed_all(lambda: None, ["caller"])
    caller_calls = list(tracker.get_calls())
    monkeypatch.setattr(torch.cuda, "_lazy_seed_tracker", tracker)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

    def no_init(*args, **kwargs):
        raise AssertionError("CUDA RNG state read on an uninitialized backend")

    monkeypatch.setattr(torch.cuda, "get_rng_state_all", no_init)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", no_init)

    @seed_default_lora_init
    def get_peft_model(model, random_state = None):
        tracker.queue_seed_all(lambda: None, ["body"])

    get_peft_model(None)
    assert tracker.get_calls() == caller_calls
