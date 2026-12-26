# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The shmem estimate scaled with num_stages, so sm10x-sm12x undercounted at num_stages=1."""

from __future__ import annotations

import pytest


flex = pytest.importorskip("unsloth_zoo.temporary_patches.flex_attention_bwd")
torch = pytest.importorskip("torch")


def _dtypes():
    out = [torch.bfloat16, torch.float16, torch.float32]
    for name in ("float8_e4m3fn", "float8_e5m2"):
        dt = getattr(torch, name, None)
        if dt is not None:
            out.append(dt)
    return out


def _staged(block, stages, head_dim, dtype):
    size = 2 if dtype in (torch.bfloat16, torch.float16) else 4
    return stages * block * head_dim * size * 2 + flex._SHMEM_OVERHEAD


class TestTheEstimateIsNeverLowerThanItWas:
    """Never below the shipped formula: float8 at 1 byte would close a gate that opens today."""

    @pytest.mark.parametrize("block", [16, 32, 64, 128])
    @pytest.mark.parametrize("stages", [1, 2, 3])
    @pytest.mark.parametrize("head_dim", [64, 128, 192, 256])
    @pytest.mark.parametrize("dtype", _dtypes(), ids = lambda d: str(d).replace("torch.", ""))
    def test_it_never_drops_below_the_original_formula(self, block, stages, head_dim, dtype):
        got = flex._estimate_shmem(block, stages, head_dim, dtype)
        assert got >= _staged(block, stages, head_dim, dtype), (
            "an estimate below the original one would close the gate on a GPU where it "
            "fires today, which is a silent failure to compile"
        )


class TestTheMeasuredRequirementIsCovered:

    # (block, num_stages, what Triton said it Required)
    MEASURED = [(64, 1, 114688), (64, 2, 114688), (128, 1, 229376)]

    @pytest.mark.parametrize("block, stages, required", MEASURED)
    def test_the_estimate_reaches_the_real_requirement(self, block, stages, required):
        got = flex._estimate_shmem(block, stages, 256, torch.bfloat16)
        assert got >= required, (
            f"block {block}/stages {stages} really needs {required}; estimating {got} "
            "leaves the gate shut and the config is returned as-is"
        )

    def test_the_stage_one_case_that_slipped_through(self):
        assert flex._estimate_shmem(64, 1, 256, torch.bfloat16) > 101376
        assert _staged(64, 1, 256, torch.bfloat16) == 75776

    def test_a_head_dim_that_fits_still_fits(self):
        assert flex._estimate_shmem(64, 1, 128, torch.bfloat16) <= 101376

    def test_a_large_shared_memory_gpu_is_untouched(self):
        """A100 opt-in limit is 166,912 bytes."""
        assert flex._estimate_shmem(64, 2, 256, torch.bfloat16) <= 166912


class TestTheLimitIsTheOneTritonEnforces:
    def test_the_smaller_of_the_two_is_taken(self, monkeypatch):
        class Props:
            shared_memory_per_block_optin = 101376
            shared_memory_per_multiprocessor = 102400

        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: Props())
        assert flex._shmem_limit(0) == 101376, (
            "Triton refuses on the per-block opt-in maximum; the 1KB above it is enough "
            "to bless a config it then rejects"
        )

    def test_an_older_torch_without_the_optin_attribute_still_answers(self, monkeypatch):
        class Props:
            shared_memory_per_multiprocessor = 102400

        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: Props())
        assert flex._shmem_limit(0) == 102400

    def test_no_usable_attribute_reports_zero_rather_than_guessing(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: object())
        assert flex._shmem_limit(0) == 0


class TestTheFallbackLadder:
    """Estimate gates intervention only; Inductor drops an unfit candidate (OutOfResources)."""

    class FakeConfig:
        def __init__(self, bm1, bn1, bm2, bn2, num_stages, num_warps):
            self.block_m1, self.block_n1 = bm1, bn1
            self.block_m2, self.block_n2 = bm2, bn2
            self.num_stages, self.num_warps = num_stages, num_warps

        def __eq__(self, other):
            return vars(self) == vars(other)

    def _blocks(self, configs):
        return sorted({c.block_m1 for c in configs}, reverse = True)

    def test_every_block_below_the_offending_one_is_offered(self):
        configs = flex._generate_safe_configs(
            self.FakeConfig, 101376, 256, torch.bfloat16, worst_block = 64,
        )
        assert self._blocks(configs) == [32, 16], (
            "the offending block was 64, so 32 and 16 are the candidates that remain"
        )

    def test_a_larger_offending_block_yields_a_longer_ladder(self):
        configs = flex._generate_safe_configs(
            self.FakeConfig, 101376, 256, torch.bfloat16, worst_block = 128,
        )
        assert self._blocks(configs) == [64, 32, 16]

    def test_the_smallest_fallback_is_always_present(self):
        for worst in (0, 32, 64, 128):
            configs = flex._generate_safe_configs(
                self.FakeConfig, 101376, 256, torch.bfloat16, worst_block = worst,
            )
            assert any(c.block_m1 == 16 and c.num_stages == 1 for c in configs), (
                f"worst_block={worst} produced no 16/1 fallback"
            )


class TestFewConfigsInsteadOfTheLadder:

    LIMIT = 101376
    C = TestTheFallbackLadder.FakeConfig

    def _pick(self, head_dim, block, stages, limit = LIMIT):
        given = self.C(block, block, block, block, stages, 4)
        out = flex._few_configs(self.C, [given], limit, head_dim, torch.bfloat16, block)
        return given, out

    def test_a_config_that_cannot_compile_is_replaced(self):
        _, out = self._pick(256, 64, 2)
        assert out == [self.C(32, 32, 32, 32, 1, 4)]

    @pytest.mark.parametrize("head_dim, stages", [(128, 3), (192, 2)])
    def test_a_config_that_may_compile_is_timed_against_two_safe_blocks(self, head_dim, stages):
        given, out = self._pick(head_dim, 64, stages)
        assert out == [given, self.C(64, 64, 64, 64, 1, 4), self.C(32, 32, 32, 32, 1, 4)]

    def test_the_smallest_block_is_not_halved(self):
        given, out = self._pick(256, 16, 8, limit = 65536)
        assert out == [given, self.C(16, 16, 16, 16, 1, 4)]

    @pytest.mark.parametrize("head_dim", [64, 128, 192, 256, 512])
    @pytest.mark.parametrize("limit", [65536, 101376, 166912])
    def test_the_added_configs_always_fit(self, head_dim, limit):
        for block in (32, 64, 128):
            given, out = self._pick(head_dim, block, 3, limit)
            added = [c for c in out if c != given]
            assert added
            for c in added:
                assert flex._estimate_shmem(c.block_m1, 1, head_dim, torch.bfloat16) <= limit

    def test_nothing_fits_leaves_the_ladder(self):
        assert self._pick(4096, 64, 2)[1] is None

    def test_the_heuristic_returns_one_config(self, monkeypatch):
        triton = pytest.importorskip("torch._inductor.template_heuristics.triton")
        if not hasattr(triton, "FlexBwDConfig"):
            pytest.skip(reason = "FlexBwDConfig only exists on torch >= 2.10")
        Config = triton.FlexBwDConfig

        class Heuristic:
            def get_flex_attn_bwd_configs(self, head_dim, dtype):
                return [Config(64, 64, 64, 64, 2, 4)]

        import torch._inductor.config as inductor_config

        for name in [n for n in dir(triton) if hasattr(getattr(triton, n), "get_flex_attn_bwd_configs")]:
            monkeypatch.setattr(triton, name, Heuristic)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(flex, "_shmem_limit", lambda device: self.LIMIT)
        monkeypatch.delenv("UNSLOTH_FLEX_BWD_FULL_SEARCH", raising = False)
        assert flex.patch_flex_attention_bwd_configs()
        pick = lambda: Heuristic().get_flex_attn_bwd_configs(256, torch.bfloat16)  # noqa: E731
        assert pick() == [Config(32, 32, 32, 32, 1, 4)]
        monkeypatch.setenv("UNSLOTH_FLEX_BWD_FULL_SEARCH", "1")
        assert len(pick()) == 9
        monkeypatch.delenv("UNSLOTH_FLEX_BWD_FULL_SEARCH")
        monkeypatch.setattr(inductor_config, "max_autotune", True)
        assert len(pick()) == 9

    @pytest.mark.parametrize("extra", [{}, {"v_head_dim": 256}], ids = ["positional", "keyword"])
    def test_extra_arguments_reach_torch(self, monkeypatch, extra):
        triton = pytest.importorskip("torch._inductor.template_heuristics.triton")
        if not hasattr(triton, "FlexBwDConfig"):
            pytest.skip(reason = "FlexBwDConfig only exists on torch >= 2.10")
        Config, seen = triton.FlexBwDConfig, []

        class Heuristic:
            def get_flex_attn_bwd_configs(self, head_dim, dtype, v_head_dim = None):
                seen.append(v_head_dim)
                return [Config(64, 64, 64, 64, 2, 4)]

        for name in [n for n in dir(triton) if hasattr(getattr(triton, n), "get_flex_attn_bwd_configs")]:
            monkeypatch.setattr(triton, name, Heuristic)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(flex, "_shmem_limit", lambda device: self.LIMIT)
        monkeypatch.delenv("UNSLOTH_FLEX_BWD_FULL_SEARCH", raising = False)
        assert flex.patch_flex_attention_bwd_configs()
        args = () if extra else (256,)
        out = Heuristic().get_flex_attn_bwd_configs(256, torch.bfloat16, *args, **extra)
        assert out == [Config(32, 32, 32, 32, 1, 4)] and seen == [256]

    def test_the_lowering_call_of_the_installed_torch_works(self, monkeypatch):
        import importlib.util
        import inspect
        import sys

        triton = pytest.importorskip("torch._inductor.template_heuristics.triton")
        if importlib.util.find_spec("torch._inductor.heuristics") is not None:
            monkeypatch.setitem(sys.modules, "torch._inductor.template_heuristics.triton", None)
        choices = pytest.importorskip("torch._inductor.choices").InductorChoices()
        if not hasattr(choices, "get_flex_attention_bwd_configs"):
            pytest.skip(reason = "no flex backward configs on this torch")
        for cls in {c for c in vars(triton).values() if isinstance(c, type) and hasattr(c, "get_flex_attn_bwd_configs")}:
            original = cls.get_flex_attn_bwd_configs
            monkeypatch.setattr(cls, "get_flex_attn_bwd_configs", original)  # no-op set: monkeypatch restores the original at teardown
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 9))
        monkeypatch.setattr(flex, "_shmem_limit", lambda device: self.LIMIT)
        assert flex.patch_flex_attention_bwd_configs()
        assert triton.CUDAConfigHeuristic.get_flex_attn_bwd_configs._unsloth_flex_bwd
        args = [256, torch.bfloat16, "cuda", 256]
        args = args[:len(inspect.signature(choices.get_flex_attention_bwd_configs).parameters)]
        assert choices.get_flex_attention_bwd_configs(*args)


class TestThePatchIsSafeToApplyTwice:
    def test_a_second_call_does_not_wrap_the_wrapper(self):
        if not torch.cuda.is_available():
            pytest.skip("the patch returns early without CUDA")
        from torch._inductor.template_heuristics import triton as th  # noqa: PLC0415

        flex.patch_flex_attention_bwd_configs()
        first = th.CUDAConfigHeuristic().get_flex_attn_bwd_configs(256, torch.bfloat16)
        flex.patch_flex_attention_bwd_configs()
        second = th.CUDAConfigHeuristic().get_flex_attn_bwd_configs(256, torch.bfloat16)
        assert len(first) == len(second), (
            "the second call wrapped the wrapper, so the ladder is being appended twice"
        )
