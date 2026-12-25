# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Buffers past the pinned cap go pageable, not raise; CPU only, torch.empty is spied."""
import types
import weakref

import pytest
import torch
from test_gc_interleaved_schedules import G as checkpoint_streams  # noqa: F401


@pytest.fixture
def gc_module(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    try:
        from unsloth_zoo import gradient_checkpointing as gc_module
    except ImportError as e:
        pytest.skip(f"unsloth_zoo import unavailable: {e}")
    monkeypatch.setattr(gc_module, "PINNED_MEMORY_AVAILABLE", True, raising = False)
    monkeypatch.setattr(gc_module, "_WARNED_ABOUT_PINNED_MEMORY", False, raising = False)
    monkeypatch.setattr(gc_module, "CPU_BUFFERS", [], raising = False)
    monkeypatch.setattr(gc_module, "GC_PINNED_BYTES", 0, raising = False)
    monkeypatch.setattr(gc_module, "GC_PINNED_CAP", None, raising = False)
    monkeypatch.setattr(gc_module, "_PINNED_CACHED", {}, raising = False)
    monkeypatch.setattr(gc_module, "_PINNED_LIVE", {}, raising = False)
    monkeypatch.setattr(gc_module, "_HOST_HELD_BASELINE", None, raising = False)
    # On torch 2.14+ CUDA, import sets pinned_max_round_threshold_mb, routing these through the counted path.
    monkeypatch.setattr(gc_module, "_HOST_ALLOC_KNOBS", False, raising = False)
    monkeypatch.setattr(gc_module, "_PINNED_RELEASED", 0, raising = False)
    from unsloth_zoo import memory_budget
    monkeypatch.setattr(memory_budget, "_cgroup_memory_bounds", lambda: (None, None))
    monkeypatch.setattr(memory_budget, "_windows_commit_headroom", lambda: None)
    _fake_host(monkeypatch, total_gib = 64, available_gib = 32)    # whatever the runner has free
    monkeypatch.setattr(gc_module, "_host_allocator_held_bytes", lambda: None, raising = False)
    monkeypatch.setattr(gc_module, "_host_allocator_free_bytes", lambda: None, raising = False)
    monkeypatch.delenv("UNSLOTH_DISABLE_PINNED_MEMORY", raising = False)
    monkeypatch.delenv("UNSLOTH_GC_PINNED_MAX_GB", raising = False)
    for var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        monkeypatch.delenv(var, raising = False)
    return gc_module


@pytest.fixture
def pin_requests(monkeypatch, gc_module):
    """Pretend pinning works: record the request, hand back a buffer marked pinned."""
    requests = []
    real_empty = torch.empty

    def empty(*args, pin_memory = False, **kwargs):
        requests.append(pin_memory)
        buffer = real_empty(*args, **kwargs)
        buffer._fake_pinned = pin_memory
        return buffer

    def mark(buffer):
        setattr(buffer, gc_module.HOST_PINNED_ATTR, getattr(buffer, "_fake_pinned", False))
        return buffer

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(gc_module, "_mark_host_buffer", mark)
    return requests


def test_pins_until_the_cap_then_goes_pageable(monkeypatch, gc_module, pin_requests):
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", str(3000 / (1 << 30)))
    a = gc_module._new_host_buffer(1000, torch.float16)   # 2000 bytes, a 2048 block, fits
    b = gc_module._new_host_buffer(1000, torch.float16)   # 4096 total, over the cap
    assert pin_requests == [True, False]
    assert getattr(a, gc_module.HOST_PINNED_ATTR) and not getattr(b, gc_module.HOST_PINNED_ATTR)
    assert gc_module.GC_PINNED_BYTES == 2048


@pytest.mark.usefixtures("checkpoint_streams")
@pytest.mark.parametrize("cap", [0, 16, 24])
def test_legacy_cuda_checkpoint_reuses_compact_pinned_slots(gc_module, pin_requests, monkeypatch, cap):
    G = gc_module
    monkeypatch.setattr(G, "DEVICE_TYPE", "cuda")
    monkeypatch.setattr(G, "_TORCH_MINOR", (2, 10))
    monkeypatch.setattr(G, "_GC_PINNED_EXACT", False)
    monkeypatch.setattr(G, "_EXACT_OUTGROWN", False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: None, raising = False)
    monkeypatch.setattr(G, "_synchronize_used_devices", lambda: None)
    monkeypatch.delenv("UNSLOTH_GC_PINNED_EXACT", raising = False)
    G.GC_PINNED_CAP = cap * MIB + 64
    G.CPU_BUFFERS = [] if cap == 24 else [G._new_host_buffer(16, torch.float32)]
    pin_requests.clear()
    original = G._new_host_buffer

    def replace(numel, dtype):
        assert tail() is None
        return original(numel, dtype)

    for i, size in enumerate((20, 20, 12, 20, 24, 24, 32)):
        G.FIRST_PASS = True
        x = torch.randn(size, 256, 1024, requires_grad = True)
        if i == 4: monkeypatch.setattr(G, "_new_host_buffer", replace)
        if i == 5: x = x.transpose(1, 2).detach().requires_grad_()
        out = G.UnslothCheckpointFunction.apply(torch.square, True, x)
        out.sum().backward()
        assert torch.equal(x.grad, x.detach() * 2)
        slot = G.CPU_BUFFERS[0]
        if cap == 0:
            assert pin_requests == [False]
            assert slot.numel() == x.numel()
            break
        if i == 0:
            assert G._storage_bytes(slot) == 16 * MIB
            tail = weakref.ref(slot._gc_tail)
            assert G._storage_bytes(tail()) == 4 * MIB
            assert getattr(tail(), G.HOST_PINNED_ATTR) == (cap == 24)
            assert sum(sum(blocks) for blocks in G._PINNED_LIVE.values()) == min(20, cap) * MIB
        elif i < 4:
            assert slot._gc_tail is tail()
        elif i == 4:
            assert G._storage_bytes(slot._gc_tail) == 8 * MIB
            assert getattr(slot._gc_tail, G.HOST_PINNED_ATTR) == (cap == 24)
        else:
            assert not hasattr(slot, "_gc_tail")
    G._release_pool_pinned()
    assert not G._PINNED_LIVE


def test_growth_past_the_cap_swaps_to_pageable(monkeypatch, gc_module, pin_requests):
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", str(3000 / (1 << 30)))
    a = gc_module._new_host_buffer(1000, torch.float16)
    assert gc_module.GC_PINNED_BYTES == 2048
    grown = gc_module._grow_host_buffer(a, 4000)          # 8000 bytes would exceed 3000
    assert grown.numel() == 4000
    assert not getattr(grown, gc_module.HOST_PINNED_ATTR)
    # The given up block stays in torch's host cache, so it stays charged.
    assert gc_module.GC_PINNED_BYTES == 2048 and gc_module._PINNED_CACHED == {2048: 1}


def test_growth_within_the_cap_stays_pinned(monkeypatch, gc_module, pin_requests):
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", "1")
    a = gc_module._new_host_buffer(1000, torch.float16)
    grown = gc_module._grow_host_buffer(a, 4000)
    assert grown is a and getattr(grown, gc_module.HOST_PINNED_ATTR)
    # New 8192 block plus the old 2048 block resize_ returned to the host cache.
    assert gc_module.GC_PINNED_BYTES == 8192 + 2048


def test_pageable_slot_is_pinned_again_when_it_grows_after_ram_frees(monkeypatch, gc_module, pin_requests):
    # A low-RAM moment sends one growth pageable; the next growth must not stay pageable for good.
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    gib = 1 << 30
    host = _fake_host(monkeypatch, total_gib = 12, available_gib = 8)
    a = gc_module._new_host_buffer(1000, torch.float16)
    host.available = 0
    b = gc_module._grow_host_buffer(a, 4000)
    assert not getattr(b, gc_module.HOST_PINNED_ATTR)
    host.available = 8 * gib
    c = gc_module._grow_host_buffer(b, 8000)
    assert c.numel() == 8000 and getattr(c, gc_module.HOST_PINNED_ATTR)
    assert pin_requests == [True, False, True]


def test_cap_is_free_ram_minus_reserve_split_by_local_ranks(monkeypatch, gc_module):
    gib = 1 << 30
    fake = types.SimpleNamespace(
        virtual_memory = lambda: types.SimpleNamespace(total = 100 * gib, available = 60 * gib),
    )
    monkeypatch.setitem(__import__("sys").modules, "psutil", fake)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    # Reserve is max(4 GiB, 15% of 100 GiB) = 15 GiB, so (60 - 15) / 4 ranks.
    assert gc_module._compute_pinned_cap() == (45 * gib) // 4


def test_unmeasurable_host_ram_keeps_the_pool_uncapped(monkeypatch, gc_module, pin_requests):
    monkeypatch.setitem(__import__("sys").modules, "psutil", None)  # import raises
    assert gc_module._compute_pinned_cap() == -1
    for _ in range(3):
        gc_module._new_host_buffer(1 << 20, torch.float16)
    assert pin_requests == [True, True, True]


def test_failed_pin_releases_its_reservation(monkeypatch, gc_module):
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", "1")
    real_empty = torch.empty

    def refuse_pinned(*args, pin_memory = False, **kwargs):
        if pin_memory: raise RuntimeError("CUDA error: out of memory")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", refuse_pinned)
    buffer = gc_module._new_host_buffer(1000, torch.float16)
    assert buffer.numel() == 1000
    assert not gc_module.PINNED_MEMORY_AVAILABLE


def test_rounded_block_counts_against_the_cap(monkeypatch, gc_module):
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", str(6000 / (1 << 30)))
    assert gc_module._reserve_pinned(2049)          # 4096 block
    assert not gc_module._reserve_pinned(2049)      # 8192 > 6000, though 4098 requested bytes fit
    assert gc_module.GC_PINNED_BYTES == 4096


def test_released_blocks_stay_charged_and_are_reused(monkeypatch, gc_module):
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", str(10000 / (1 << 30)))
    monkeypatch.setattr(gc_module, "_empty_host_cache", lambda: False)  # no flush available
    assert gc_module._reserve_pinned(3000)          # 4096 block
    gc_module._release_pinned(3000)
    assert gc_module.GC_PINNED_BYTES == 4096
    assert not gc_module._reserve_pinned(7000)      # 4096 cached + 8192 > 10000
    # The same size class takes the cached block back without a new charge.
    assert gc_module._reserve_pinned(4000)
    assert gc_module.GC_PINNED_BYTES == 4096 and gc_module._PINNED_CACHED == {4096: 0}


def test_emptied_host_cache_drops_the_cached_charge(monkeypatch, gc_module):
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", str(10000 / (1 << 30)))
    held = {"bytes": 0}
    monkeypatch.setattr(gc_module, "_host_allocator_held_bytes", lambda: held["bytes"])
    assert gc_module._reserve_pinned(3000)
    held["bytes"] = 4096
    gc_module._release_pinned(3000)
    held["bytes"] = 0                               # torch.cuda.empty_host_cache()
    assert gc_module._reserve_pinned(7000)          # 8192 fits once the 4096 is gone
    assert gc_module.GC_PINNED_BYTES == 8192 and gc_module._PINNED_CACHED == {}


def test_allocator_growth_beyond_our_charge_counts(monkeypatch, gc_module):
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", str(10000 / (1 << 30)))
    held = {"bytes": 1000}                          # someone else's, before the cap was computed
    monkeypatch.setattr(gc_module, "_host_allocator_held_bytes", lambda: held["bytes"])
    assert gc_module._reserve_pinned(4096)
    held["bytes"] = 1000 + 4096 + 4096              # a cached block of ours was taken by another user
    assert not gc_module._reserve_pinned(4096)      # 8192 already held past the baseline


def test_cached_block_taken_by_another_user_is_not_reused_past_the_cap(monkeypatch, gc_module):
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", str(6000 / (1 << 30)))
    held = {"bytes": 0}
    free = {"bytes": 0}
    monkeypatch.setattr(gc_module, "_host_allocator_held_bytes", lambda: held["bytes"])
    monkeypatch.setattr(gc_module, "_host_allocator_free_bytes", lambda: free["bytes"])
    # Draining torch's event queue finds no free block of this size: the other user has it.
    monkeypatch.setattr(gc_module, "_host_cache_reuses_block", lambda block: False, raising = False)
    assert gc_module._reserve_pinned(4096)
    held["bytes"] = 4096
    gc_module._release_pinned(4096)                 # cached, but a pinned DataLoader takes it
    free["bytes"] = 0
    # A new 4096 block would make 8192 pinned, past the 6000 cap.
    assert not gc_module._reserve_pinned(4096)
    gc_module._release_pinned(4096)
    free["bytes"] = 4096
    assert gc_module._reserve_pinned(4096)


def test_regrowth_within_retained_storage_reserves_nothing(monkeypatch, gc_module, pin_requests):
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", "1")
    a = gc_module._new_host_buffer(4000, torch.float16)   # 8000 bytes, 8192 block
    a.resize_(1000)                                         # reset shrinks numel, keeps storage
    grown = gc_module._grow_host_buffer(a, 3000)            # 6000 bytes fit the 8000 storage
    assert grown is a and getattr(grown, gc_module.HOST_PINNED_ATTR)
    assert gc_module.GC_PINNED_BYTES == 8192 and gc_module._PINNED_CACHED == {}


def _fake_host(monkeypatch, total_gib, available_gib):
    gib = 1 << 30
    host = types.SimpleNamespace(total = int(total_gib * gib), available = int(available_gib * gib))
    fake = types.SimpleNamespace(virtual_memory = lambda: host)
    monkeypatch.setitem(__import__("sys").modules, "psutil", fake)
    return host


def test_single_rank_low_ram_host_still_pins_what_fits(monkeypatch, gc_module, pin_requests):
    # 8 GiB host with 3 GiB available: the 4 GiB reserve meant for other ranks must not force a single process to pageable copies.
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    _fake_host(monkeypatch, total_gib = 8, available_gib = 3)
    for _ in range(8):
        gc_module._new_host_buffer(16 << 20, torch.float16)   # 32 MiB each
    assert pin_requests == [True] * 8


def test_single_rank_refuses_a_block_that_does_not_fit_now(monkeypatch, gc_module, pin_requests):
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    gib = 1 << 30
    host = _fake_host(monkeypatch, total_gib = 12, available_gib = 3)
    assert gc_module._reserve_pinned(1 * gib)
    # Available RAM is re-read per new block: the host filled up since the first one.
    host.available = int(1.5 * gib)
    assert not gc_module._reserve_pinned(1 * gib)
    host.available = 4 * gib
    assert gc_module._reserve_pinned(1 * gib)


def test_several_local_ranks_keep_the_split_cap(monkeypatch, gc_module):
    _fake_host(monkeypatch, total_gib = 8, available_gib = 3)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    assert gc_module._compute_pinned_cap() == 0
    assert not gc_module._reserve_pinned(32 << 20)


def test_single_rank_frees_dead_cached_blocks_before_going_pageable(monkeypatch, gc_module):
    # A grown pinned buffer leaves its old block in torch's host cache; under low RAM those dead blocks are released to the OS before going pageable.
    gib = 1 << 30
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    monkeypatch.setattr(gc_module, "DEVICE_TYPE", "cuda", raising = False)
    host = _fake_host(monkeypatch, total_gib = 8, available_gib = 3)
    half = gib // 2
    assert gc_module._reserve_pinned(half)
    gc_module._release_pinned(half)                  # 512 MiB block now dead in the host cache
    emptied = []

    def empty_host_cache():
        emptied.append(True)
        host.available += half

    monkeypatch.setattr(torch._C, "_host_emptyCache", empty_host_cache, raising = False)
    # 1 GiB + 0.8 GiB headroom does not fit in 1.5 GiB, but does once the dead block is freed.
    host.available = int(1.5 * gib)
    assert gc_module._reserve_pinned(1 * gib)
    assert emptied == [True]
    assert gc_module.GC_PINNED_BYTES == 1 * gib and gc_module._PINNED_CACHED == {}
    # Nothing cached any more: a block that still does not fit goes pageable without a flush.
    host.available = int(1.5 * gib)
    assert not gc_module._reserve_pinned(1 * gib)
    assert emptied == [True]


def test_baseline_is_taken_once_host_stats_appear(monkeypatch, gc_module):
    # Cap may be computed before CUDA init (host_memory_stats() is empty then), so the foreign-bytes baseline must latch at the first reading, not stay unset.
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", str(10000 / (1 << 30)))
    held = {"bytes": None}
    monkeypatch.setattr(gc_module, "_host_allocator_held_bytes", lambda: held["bytes"])
    assert gc_module._reserve_pinned(4096)
    held["bytes"] = 1000 + 4096                     # 1000 bytes pinned by someone else
    assert gc_module._reserve_pinned(1024)
    held["bytes"] = 1000 + 5120 + 4096              # a cached block of ours was taken by another user
    assert not gc_module._reserve_pinned(2048)      # 9216 past the baseline + 2048 > 10000


def test_cap_flushes_our_released_blocks_before_going_pageable(monkeypatch, gc_module):
    # Dead old blocks count against the cap; at the cap they are returned to the OS once.
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", str(10000 / (1 << 30)))
    monkeypatch.setattr(gc_module, "DEVICE_TYPE", "cuda", raising = False)
    monkeypatch.setattr(gc_module, "_synchronize_used_devices", lambda: None)
    emptied = []
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: emptied.append(True), raising = False)
    assert gc_module._reserve_pinned(3000)          # 4096 block
    gc_module._release_pinned(3000)                 # the slot grew: 4096 is dead in the host cache
    assert gc_module._reserve_pinned(7000)          # 8192 fits once the 4096 is gone
    assert emptied == [True]
    assert gc_module.GC_PINNED_BYTES == 8192 and gc_module._PINNED_CACHED == {}
    # Nothing of ours cached: at the cap it goes pageable without a flush.
    assert not gc_module._reserve_pinned(7000)
    assert emptied == [True]


def test_cap_flush_counts_only_blocks_the_allocator_released(monkeypatch, gc_module):
    # Another pinned user (a DataLoader) took our released 4096 block; flush cannot free it.
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", str(10000 / (1 << 30)))
    monkeypatch.setattr(gc_module, "DEVICE_TYPE", "cuda", raising = False)
    monkeypatch.setattr(gc_module, "_synchronize_used_devices", lambda: None)
    monkeypatch.setattr(gc_module, "_host_allocator_free_bytes", lambda: 0)
    held = {"bytes": 0}
    monkeypatch.setattr(gc_module, "_host_allocator_held_bytes", lambda: held["bytes"])
    emptied = []
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: emptied.append(True), raising = False)
    assert gc_module._reserve_pinned(3000)          # 4096 block
    held["bytes"] = 4096
    gc_module._release_pinned(3000)                 # cached, then reused by another pinned user
    assert not gc_module._reserve_pinned(7000)
    assert emptied == [True]
    held["bytes"] = 0
    assert gc_module._reserve_pinned(7000)


# torch 2.13+: above pinned_max_round_threshold_mb (or pinned_max_cached_size_mb) a pinned block is
# the exact request; above pinned_max_cached_size_mb a freed block goes to the OS, not the cache.
MIB = 1 << 20


@pytest.fixture
def host_alloc_conf(monkeypatch, gc_module):
    def set_conf(settings, knobs = True):
        monkeypatch.setattr(torch._C, "_accelerator_getAllocatorSettings", lambda: settings, raising = False)
        monkeypatch.setattr(gc_module, "_HOST_ALLOC_KNOBS", knobs, raising = False)
        monkeypatch.setattr(gc_module, "_HOST_ALLOC_POLICY", (None, None, None), raising = False)
        monkeypatch.setattr(gc_module, "_WARNED_SHORT_BLOCK", True, raising = False)
    return set_conf


def test_round_threshold_charges_the_exact_request(host_alloc_conf, gc_module):
    host_alloc_conf("expandable_segments:True,pinned_max_round_threshold_mb:1")
    assert gc_module._pinned_block_bytes(3 * MIB + 5) == 3 * MIB + 5
    assert gc_module._pinned_block_bytes(MIB - 7) == MIB      # at or below: still a power of two
    assert gc_module._pinned_block_bytes(3000) == 4096


def test_round_threshold_lets_more_buffers_pin_under_the_cap(monkeypatch, host_alloc_conf, gc_module, pin_requests):
    host_alloc_conf("pinned_max_round_threshold_mb:1")
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", str(7 * MIB / (1 << 30)))
    gc_module._new_host_buffer(3 * MIB // 2, torch.float16)
    gc_module._new_host_buffer(3 * MIB // 2, torch.float16)
    assert pin_requests == [True, True]
    assert gc_module.GC_PINNED_BYTES == 6 * MIB


def test_block_above_max_cached_size_is_not_kept_charged(host_alloc_conf, gc_module):
    host_alloc_conf("pinned_max_cached_size_mb:2")
    assert gc_module._reserve_pinned(3 * MIB)
    assert gc_module.GC_PINNED_BYTES == 3 * MIB
    gc_module._release_pinned(3 * MIB)
    assert gc_module.GC_PINNED_BYTES == 0 and not any(gc_module._PINNED_CACHED.values())
    assert gc_module._reserve_pinned(3000)
    gc_module._release_pinned(3000)
    assert gc_module.GC_PINNED_BYTES == 4096 and gc_module._PINNED_CACHED == {4096: 1}


def test_unset_or_unsupported_settings_keep_power_of_two(host_alloc_conf, gc_module):
    host_alloc_conf("")
    assert gc_module._pinned_block_bytes(3 * MIB + 5) == 4 * MIB
    # torch 2.12 accepts the key but ignores it.
    host_alloc_conf("pinned_max_round_threshold_mb:1", knobs = False)
    assert gc_module._pinned_block_bytes(3 * MIB + 5) == 4 * MIB


def test_settings_change_is_picked_up(host_alloc_conf, gc_module):
    host_alloc_conf("pinned_max_round_threshold_mb:1")
    assert gc_module._pinned_block_bytes(3 * MIB) == 3 * MIB
    host_alloc_conf("pinned_max_round_threshold_mb:8")
    assert gc_module._pinned_block_bytes(3 * MIB) == 4 * MIB


def test_release_uses_the_block_charged_at_allocation(monkeypatch, host_alloc_conf, gc_module):
    host_alloc_conf("pinned_max_round_threshold_mb:1")
    monkeypatch.setenv("UNSLOTH_GC_PINNED_MAX_GB", str(4 * MIB / (1 << 30)))
    flushes = []
    monkeypatch.setattr(gc_module, "_empty_host_cache", lambda: flushes.append(1) or False)
    assert gc_module._reserve_pinned(3 * MIB)       # exact 3 MiB block above the threshold
    assert gc_module._reserve_pinned(MIB)
    assert gc_module.GC_PINNED_BYTES == 4 * MIB
    host_alloc_conf("pinned_max_round_threshold_mb:8")
    gc_module._release_pinned(3 * MIB)
    gc_module._release_pinned(MIB)
    assert gc_module._PINNED_CACHED == {3 * MIB: 1, MIB: 1}
    assert gc_module.GC_PINNED_BYTES == 4 * MIB and not gc_module._PINNED_LIVE
    # No cached 4 MiB block: the request must not take the cached-block shortcut past the cap.
    assert not gc_module._reserve_pinned(4 * MIB)
    assert flushes and gc_module.GC_PINNED_BYTES == 4 * MIB


def test_concurrent_releases_keep_the_cap_bookkeeping_consistent(gc_module, monkeypatch):
    # Autograd threads release concurrently; a lost cap-counter update leaks charged bytes.
    import sys, threading
    MIB = 1 << 20
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        leaked = errors = 0
        for _ in range(20):
            gc_module.GC_PINNED_BYTES, gc_module._PINNED_CACHED, gc_module._PINNED_LIVE = 0, {}, {}
            for _ in range(400): assert gc_module._reserve_pinned(MIB)
            bad = []
            def release():
                for _ in range(200):
                    try: gc_module._release_pinned(MIB)
                    except Exception as e: bad.append(e)
            threads = [threading.Thread(target = release) for _ in range(2)]
            for t in threads: t.start()
            for t in threads: t.join()
            cached = sum(k * v for k, v in gc_module._PINNED_CACHED.items())
            leaked += (gc_module.GC_PINNED_BYTES - cached) // MIB
            errors += len(bad)
    finally:
        sys.setswitchinterval(old)
    assert errors == 0
    assert leaked == 0


# torch 2.13+ counted path, against test_gc_pinned_counted's model of torch's CachingHostAllocator.
from test_gc_pinned_counted import allocator, pin, unpin  # noqa: E402,F401


@pytest.fixture
def counted(monkeypatch, gc_module, allocator):
    monkeypatch.setattr(gc_module, "DEVICE_TYPE", "cuda", raising = False)
    monkeypatch.setattr(gc_module, "_PINNED_RELEASED", 0, raising = False)
    monkeypatch.setattr(gc_module, "_WARNED_ABOUT_PINNED_CAP", True, raising = False)
    return allocator


def _auto_cap(monkeypatch, cap_bytes):
    """Free host RAM worth `cap_bytes` per rank over two local ranks (reserve: 15% of 100 GiB)."""
    gib = 1 << 30
    _fake_host(monkeypatch, total_gib = 100, available_gib = 15 + 2 * cap_bytes / gib)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")


def test_freed_baseline_pin_cannot_hide_our_cached_blocks(gc_module, counted):
    # A user cap bounds pinned bytes, including a 6 MiB foreign pin; nothing pins past 10 MiB.
    fake = counted("pinned_max_cached_size_mb:4", cap_bytes = 10 * MIB)
    foreign = fake.allocate(6 * MIB)
    live = [(n, pin(gc_module, fake, n)) for n in (3 * MIB, 3 * MIB)]
    live = [(n, block) for n, block in live if block]
    assert live
    unpin(gc_module, fake, *live.pop())
    fake.release(foreign)                        # above the cached max: returned to the OS
    pin(gc_module, fake, 5 * MIB)
    assert fake.peak <= 10 * MIB


@pytest.mark.parametrize("user_cap", [True, False])
def test_reused_larger_cached_block_cannot_lift_the_cap(monkeypatch, gc_module, counted, user_cap):
    # Codex 4406863867, torch 2.14: a 3 MiB request reuses a cached 3.5 MiB block, so our own count runs
    # 0.5 MiB short. Once the 6 MiB foreign pin is gone, 3 + 0.5 MiB more must still respect the cap.
    if not user_cap: _auto_cap(monkeypatch, 10 * MIB)
    fake = counted("pinned_max_round_threshold_mb:1", cap_bytes = 10 * MIB if user_cap else None)
    foreign = fake.allocate(6 * MIB)
    live = [(n, pin(gc_module, fake, n)) for n in (int(3.5 * MIB), int(3.5 * MIB))]
    live = [(n, block) for n, block in live if block]
    unpin(gc_module, fake, *live.pop())
    live.append((3 * MIB, pin(gc_module, fake, 3 * MIB)))
    fake.release(foreign)
    fake.empty_cache()
    live += [(n, pin(gc_module, fake, n)) for n in (3 * MIB, MIB // 2)]
    assert fake.held() <= gc_module.GC_PINNED_CAP   # all ours now: 10.5 MiB before the fix
    assert fake.peak <= gc_module.GC_PINNED_CAP
    if user_cap: assert gc_module.GC_PINNED_CAP == 10 * MIB


def test_auto_cap_is_not_reduced_by_foreign_pins_present_when_computed(monkeypatch, gc_module, counted):
    # Free RAM already excludes the 6 MiB pinned, so the auto cap adds it back.
    _auto_cap(monkeypatch, 10 * MIB)
    fake = counted("pinned_max_round_threshold_mb:1")
    fake.allocate(6 * MIB)
    ours = [pin(gc_module, fake, 3 * MIB) for _ in range(4)]
    assert all(ours[:3]) and ours[3] is None
    assert gc_module.GC_PINNED_CAP == 16 * MIB and fake.peak == 15 * MIB


def test_concurrent_reservations_cannot_spend_the_same_headroom(monkeypatch, gc_module, counted):
    # Reservations racing: A stalls before pinning 2 MiB, so B must not reuse the stale count.
    import threading
    fake = counted("pinned_max_round_threshold_mb:1", cap_bytes = 11 * MIB)
    live = gc_module._new_host_buffer(3 * MIB, torch.uint8)
    fake.allocate(5 * MIB)
    assert fake.held() == 8 * MIB
    real_empty = torch.empty                    # the model's pinned allocation
    inside, go = threading.Event(), threading.Event()

    def stalled_empty(*args, pin_memory = False, **kwargs):
        if pin_memory and threading.current_thread().name == "A":
            inside.set()
            go.wait(10)
        return real_empty(*args, pin_memory = pin_memory, **kwargs)

    monkeypatch.setattr(torch, "empty", stalled_empty)
    out = {}
    a = threading.Thread(target = lambda: out.update(a = gc_module._new_host_buffer(2 * MIB, torch.uint8)), name = "A")
    b = threading.Thread(target = lambda: out.update(b = gc_module._new_host_buffer(3 * MIB, torch.uint8)), name = "B")
    a.start()
    assert inside.wait(10)
    b.start()
    b.join(1)                                    # unfixed: B passes the check and pins while A stalls
    go.set()
    a.join(10)
    b.join(10)
    assert "a" in out and "b" in out and live is not None
    assert fake.peak <= 11 * MIB


@pytest.mark.parametrize("available_gib, flushes_expected", [(2, 1), (8, 0)])
def test_a_new_block_size_on_a_tight_host_frees_the_idle_cached_blocks_first(
    monkeypatch, gc_module, pin_requests, available_gib, flushes_expected
):
    """Offload buffers of every size a run used stay pinned in torch's host cache after release. When a new block
    size comes while host RAM is short (under max(2 GiB, 20%) left), the idle cached blocks go back first; with room
    to spare nothing is flushed, so runs with enough RAM keep their cache."""
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    _fake_host(monkeypatch, total_gib = 12, available_gib = available_gib)
    flushes = []
    monkeypatch.setattr(gc_module, "_empty_host_cache", lambda: flushes.append(1) or False)
    a = gc_module._new_host_buffer(1000, torch.float16)
    assert getattr(a, gc_module.HOST_PINNED_ATTR)
    assert len(flushes) == flushes_expected


def test_counted_tight_host_keeps_reusing_cached_blocks_of_the_same_size(monkeypatch, gc_module, counted):
    """torch 2.14+ routes every request through the counted path. On a tight host the next step's blocks of the same
    size must come back from torch's cache, not be flushed and pinned again every step."""
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    _fake_host(monkeypatch, total_gib = 12, available_gib = 2)
    fake = counted("pinned_max_round_threshold_mb:1")
    step = [pin(gc_module, fake, 3 * MIB) for _ in range(4)]
    assert all(step)
    for block in step: unpin(gc_module, fake, 3 * MIB, block)
    assert sorted(pin(gc_module, fake, 3 * MIB) for _ in range(4)) == sorted(step)


def test_counted_tight_host_frees_idle_cached_blocks_for_a_new_size(monkeypatch, gc_module, counted):
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    _fake_host(monkeypatch, total_gib = 12, available_gib = 2)
    fake = counted("pinned_max_round_threshold_mb:1")
    step = [pin(gc_module, fake, 3 * MIB) for _ in range(4)]
    for block in step: unpin(gc_module, fake, 3 * MIB, block)
    assert fake.held() == 12 * MIB
    assert pin(gc_module, fake, 6 * MIB) and fake.held() == 6 * MIB


def test_counted_tight_host_never_trial_pins_a_block_that_does_not_fit(monkeypatch, gc_module, counted):
    # Two cached 32 MiB blocks cannot serve a 64 MiB request, and a fresh 64 MiB pin would not fit: no probe pin.
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    host = _fake_host(monkeypatch, total_gib = 12, available_gib = 2)
    fake = counted("pinned_max_round_threshold_mb:1")
    step = [pin(gc_module, fake, 32 * MIB) for _ in range(2)]
    for block in step: unpin(gc_module, fake, 32 * MIB, block)
    host.available = (1 << 30) + 48 * MIB
    assert pin(gc_module, fake, 64 * MIB) is None
    assert fake.peak == 64 * MIB and fake.held() == 0


def test_counted_tight_host_reuses_blocks_released_after_completed_copies(monkeypatch, gc_module, counted):
    # Blocks freed after a non_blocking copy read as in use until an allocation drains their completed events.
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    _fake_host(monkeypatch, total_gib = 12, available_gib = 2)
    fake = counted("pinned_max_round_threshold_mb:1")
    step = [pin(gc_module, fake, 3 * MIB) for _ in range(4)]
    for block in step: unpin(gc_module, fake, 3 * MIB, block, copy_event = True)
    fake.events_done = True
    assert sorted(pin(gc_module, fake, 3 * MIB) for _ in range(4)) == sorted(step)


def test_tight_host_reuses_a_block_released_after_a_completed_copy_without_counting(monkeypatch, gc_module, counted):
    # Before torch 2.13 (no allocator knobs) the cached-block path must also drain completed events before trimming.
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    _fake_host(monkeypatch, total_gib = 12, available_gib = 2)
    fake = counted("")
    assert not gc_module._host_alloc_settings_active()
    step = [pin(gc_module, fake, 4 * MIB) for _ in range(4)]
    for block in step: unpin(gc_module, fake, 4 * MIB, block, copy_event = True)
    fake.events_done = True
    assert sorted(pin(gc_module, fake, 4 * MIB) for _ in range(4)) == sorted(step)
