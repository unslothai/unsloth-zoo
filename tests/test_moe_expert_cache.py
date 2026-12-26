# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
import pytest
import torch

from unsloth_zoo.temporary_patches import moe_expert_cache as ec

GiB = 2**30


class FakeParam:
    requires_grad = False

    def __init__(self):
        self.t = torch.empty(4, dtype = torch.uint8)

    def data_ptr(self):
        return self.t.data_ptr()


@pytest.fixture
def mem(monkeypatch):
    state = {"total": 40 * GiB, "peak": 20 * GiB, "free_base": 20 * GiB}

    def fake_mem(device):
        return state["free_base"] - ec._cached_bytes(), state["total"], state["peak"]

    monkeypatch.setattr(ec, "_mem", fake_mem)
    monkeypatch.setattr(ec, "_CHECK_EVERY_S", 0.0)
    monkeypatch.setenv("UNSLOTH_MOE_EXPERT_CACHE", "1")
    monkeypatch.setenv("UNSLOTH_MOE_EXPERT_CACHE_QUIET", "1")
    monkeypatch.delenv("UNSLOTH_MOE_EXPERT_CACHE_ARM_STEPS", raising = False)
    ec.clear_expert_cache()
    for k in ec.EXPERT_CACHE_STATS:
        ec.EXPERT_CACHE_STATS[k] = 0
    yield state
    ec.clear_expert_cache()


def stack(gib):
    # expand fakes the size: the element count encodes GiB while storage stays tiny.
    t = torch.zeros(1, dtype = torch.bfloat16).expand(int(gib * GiB // 2))
    return t


def steps(n = None):
    for _ in range(ec.ARM_AFTER_STEPS if n is None else n):
        ec.note_training_step()


def run(params, stacks, measured_calls = None):
    for i, (p, w) in enumerate(zip(params, stacks)):
        for _ in range(1 if measured_calls is None else measured_calls[i]):
            ec.expert_cache_offer(p, w)
    steps()
    for p, w in zip(params, stacks):
        ec.expert_cache_offer(p, w)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_EXPERT_CACHE", raising = False)
    assert not ec.expert_cache_enabled()
    p = FakeParam()
    for _ in range(10):
        ec.expert_cache_offer(p, stack(1))
        ec.note_training_step()
    assert ec.expert_cache_lookup(p) is None


def test_kill_switch_beats_the_class_default(mem, monkeypatch):
    p = FakeParam()
    p._unsloth_expert_cache_default = True
    monkeypatch.setattr(ec, "default_allowed", lambda device: True)
    monkeypatch.setenv("UNSLOTH_MOE_EXPERT_CACHE", "0")
    assert not ec.default_requested(p) and ec._mode(p) is None
    run([p], [stack(1)])
    assert ec.expert_cache_lookup(p) is None and not ec._SIZES
    monkeypatch.delenv("UNSLOTH_MOE_EXPERT_CACHE")
    assert ec.default_requested(p) and ec._mode(p) == float("inf")
    assert ec._mode(FakeParam()) is None


def test_class_default_needs_a_large_linux_cuda_card(monkeypatch):
    ec._DEFAULT_OK.clear()
    assert not ec.default_allowed(torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for total_gib, release, hip, want in [
        (80, "6.8.0-generic", None, True),
        (32, "6.8.0-generic", None, True),
        (24, "6.8.0-generic", None, False),
        (22, "6.8.0-generic", None, False),
        (32, "6.6.87.2-microsoft-standard-WSL2", None, False),
        (80, "6.8.0-generic", "6.4", False),
    ]:
        ec._DEFAULT_OK.clear()
        monkeypatch.setattr(torch.cuda, "get_device_properties",
                            lambda i, t = total_gib: type("P", (), {"total_memory": int(t * GiB) - 300 * 2**20})())
        monkeypatch.setattr("platform.release", lambda r = release: r)
        monkeypatch.setattr("sys.platform", "linux")
        monkeypatch.setattr(torch.version, "hip", hip)
        assert ec.default_allowed(torch.device("cuda", 0)) is want, (total_gib, release, hip)
    ec._DEFAULT_OK.clear()


def test_nothing_cached_while_measuring(mem):
    mem["free_base"] = 40 * GiB
    p = FakeParam()
    w = stack(1)
    for _ in range(10):
        ec.expert_cache_offer(p, w)
        assert ec.expert_cache_lookup(p) is None
    steps(ec.ARM_AFTER_STEPS - 1)
    ec.expert_cache_offer(p, w)
    assert ec.expert_cache_lookup(p) is None and not ec._PLAN
    steps(1)
    ec.expert_cache_offer(p, w)
    assert ec.expert_cache_lookup(p) is w
    assert ec.EXPERT_CACHE_STATS["admits"] == 1


def test_arm_steps_env(mem, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_EXPERT_CACHE_ARM_STEPS", "4")
    p = FakeParam()
    ec.expert_cache_offer(p, stack(1))
    steps(3)
    assert not ec._PLAN
    steps(1)
    assert ec._PLAN


def test_budget_is_capacity_minus_measured_peak_minus_margin_and_slack(mem):
    params = [FakeParam() for _ in range(7)]
    stacks = [stack(3) for _ in params]
    mem["free_base"] = 40 * GiB
    run(params, stacks)
    plan = ec._PLAN[-1]
    assert plan["budget"] == 17 * GiB and len(plan["keys"]) == 5
    mem["peak"] = 20 * GiB + ec._cached_bytes()      # Later peaks include the cache.
    steps(1)
    hits = [ec.expert_cache_lookup(p) is not None for p in params]
    assert hits == [True] * 5 + [False] * 2
    assert ec._PLAN[-1]["budget"] == 17 * GiB


def test_peak_of_the_kept_step_is_what_counts(mem):
    p = FakeParam()
    ec.expert_cache_offer(p, stack(3))
    steps(1)
    mem["peak"] = 36 * GiB
    steps(1)
    ec.expert_cache_offer(p, stack(3))
    assert ec.expert_cache_lookup(p) is None and ec._PLAN[-1]["keys"] == frozenset()


def test_no_free_memory_means_cache_off(mem):
    mem["total"] = int(23.5 * GiB)
    mem["peak"] = 22 * GiB
    mem["free_base"] = int(1.5 * GiB)
    params = [FakeParam() for _ in range(3)]
    run(params, [stack(1) for _ in params], [3, 3, 3])
    assert all(ec.expert_cache_lookup(p) is None for p in params)
    assert ec._cached_bytes() == 0 and ec.EXPERT_CACHE_STATS["admits"] == 0


def test_most_decoded_stacks_are_planned_first(mem):
    mem["free_base"] = 40 * GiB
    mem["peak"] = 30 * GiB
    params = [FakeParam() for _ in range(4)]
    run(params, [stack(3) for _ in params], [1, 3, 1, 3])
    assert [ec.expert_cache_lookup(p) is not None for p in params] == [False, True, False, True]


def test_smaller_stacks_fill_the_rest(mem):
    mem["free_base"] = 40 * GiB
    mem["peak"] = 30 * GiB
    params = [FakeParam() for _ in range(3)]
    run(params, [stack(4), stack(4), stack(2)], [2, 2, 1])
    assert [ec.expert_cache_lookup(p) is not None for p in params] == [True, False, True]


def test_gib_cap(mem, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_EXPERT_CACHE", "5")
    mem["free_base"] = 40 * GiB
    params = [FakeParam() for _ in range(3)]
    run(params, [stack(2) for _ in params])
    assert sum(ec.expert_cache_lookup(p) is not None for p in params) == 2


def test_new_peak_inside_the_margin_gives_memory_back(mem):
    mem["free_base"] = 40 * GiB
    params = [FakeParam() for _ in range(4)]
    run(params, [stack(2) for _ in params])
    assert ec._cached_bytes() == 8 * GiB
    budget = ec._PLAN[-1]["budget"]
    mem["peak"] = 39 * GiB
    steps(1)
    assert ec._cached_bytes() == 6 * GiB and ec.expert_cache_lookup(params[0]) is None
    assert ec._PLAN[-1]["budget"] == budget - 2 * GiB
    ec.expert_cache_offer(params[0], stack(2))
    assert ec.expert_cache_lookup(params[0]) is None
    steps(1)
    assert ec._cached_bytes() == 6 * GiB


def test_readmitted_stack_after_invalidation_still_gives_memory_back(mem):
    mem["free_base"] = 40 * GiB
    params = [FakeParam() for _ in range(4)]
    run(params, [stack(2) for _ in params])
    params[0].t = torch.empty(8, dtype = torch.uint8)
    assert ec.expert_cache_lookup(params[0]) is None
    ec.expert_cache_offer(params[0], stack(2))
    assert ec.expert_cache_lookup(params[0]) is not None and ec._cached_bytes() == 8 * GiB
    for p in params[1:]:
        ec.expert_cache_lookup(p)                     # params[0] is now the least recently used
    mem["peak"] = 39 * GiB
    steps(1)
    assert ec._cached_bytes() == 6 * GiB and ec.expert_cache_lookup(params[0]) is None


def test_eviction_when_free_memory_drops(mem):
    mem["free_base"] = 30 * GiB
    params = [FakeParam() for _ in range(4)]
    run(params, [stack(2) for _ in params])
    assert ec._cached_bytes() == 8 * GiB
    mem["free_base"] = int(4.5 * GiB)
    assert ec.expert_cache_lookup(params[3]) is not None
    assert ec._cached_bytes() == 2 * GiB
    assert ec.EXPERT_CACHE_STATS["evictions"] == 3
    assert ec.expert_cache_lookup(params[0]) is None


def test_stale_param_is_dropped(mem):
    mem["free_base"] = 40 * GiB
    p = FakeParam()
    run([p], [stack(1)])
    assert ec.expert_cache_lookup(p) is not None
    p.t = torch.empty(8, dtype = torch.uint8)
    assert ec.expert_cache_lookup(p) is None


def test_trainable_param_never_cached(mem):
    mem["free_base"] = 40 * GiB
    p = FakeParam()
    p.requires_grad = True
    run([p], [stack(1)], [3])
    assert ec.expert_cache_lookup(p) is None


def test_clear_on_oom(mem):
    mem["free_base"] = 40 * GiB
    p = FakeParam()
    run([p], [stack(1)])
    ec.clear_expert_cache(oom = True)
    assert ec.expert_cache_lookup(p) is None and ec.EXPERT_CACHE_STATS["oom_clears"] == 1


def test_inkling2_class_default_reaches_the_decode_gate(monkeypatch):
    from unsloth_zoo.temporary_patches import moe_utils as mu
    from unsloth_zoo.temporary_patches import moe_utils_bnb4bit as mb
    from unsloth_zoo.temporary_patches import inkling2

    monkeypatch.delenv("UNSLOTH_MOE_EXPERT_CACHE", raising = False)
    monkeypatch.setattr(mb, "_is_bnb4bit_param", lambda p: isinstance(p, FakeParam))
    monkeypatch.setattr(ec, "default_allowed", lambda device: True)

    class Experts(torch.nn.Module):
        _unsloth_expert_cache_default = inkling2.INKLING2_EXPERT_CACHE_DEFAULT

    class Other(torch.nn.Module):
        pass

    flagged, other = Experts(), Other()
    for m in (flagged, other):
        m.gate_up_proj, m.down_proj = FakeParam(), FakeParam()
        mb._tag_expert_cache_default(m)
    assert flagged.gate_up_proj._unsloth_expert_cache_default and flagged.down_proj._unsloth_expert_cache_default
    assert not hasattr(other.gate_up_proj, "_unsloth_expert_cache_default")
    for p in (flagged.gate_up_proj, flagged.down_proj):
        p.device = torch.device("cpu")
        assert mu._expert_cache_module(p) is ec
    other.gate_up_proj.device = torch.device("cpu")
    assert mu._expert_cache_module(other.gate_up_proj) is None
    assert mu._expert_cache_module() is None
    monkeypatch.setenv("UNSLOTH_MOE_EXPERT_CACHE", "0")
    assert mu._expert_cache_module(flagged.gate_up_proj) is None
    monkeypatch.delenv("UNSLOTH_MOE_EXPERT_CACHE")
    from unsloth_zoo.temporary_patches import moe_nf4_grouped as nf
    assert not nf._dequant_policy_explicit()


def test_a_real_optimizer_step_arms_the_cache(mem):
    mem["free_base"] = 40 * GiB
    p = FakeParam()
    w = stack(1)
    ec.expert_cache_offer(p, w)
    lora = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([lora], lr = 1e-3)
    for _ in range(ec.ARM_AFTER_STEPS):
        lora.grad = torch.ones(2)
        opt.step()
    assert ec._STEPS[0] >= ec.ARM_AFTER_STEPS and -1 in ec._PLAN
    ec.expert_cache_offer(p, w)
    assert ec.expert_cache_lookup(p) is w
