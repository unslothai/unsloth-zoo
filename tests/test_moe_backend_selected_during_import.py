# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import sys
import types

import unsloth_zoo.temporary_patches.moe_utils as M


def test_backend_chosen_during_unsloth_import_is_chosen_again(monkeypatch):
    spec = types.SimpleNamespace(_initializing = True)
    fake = types.ModuleType("unsloth")
    fake.__spec__ = spec
    monkeypatch.setitem(sys.modules, "unsloth", fake)
    # Mid-import, kernels an earlier test imported are absent.
    for name in [name for name in sys.modules if name.startswith("unsloth.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setenv("UNSLOTH_MOE_BACKEND", "unsloth_triton")
    monkeypatch.setattr(M, "_GROUPED_GEMM_AVAILABLE", None)
    monkeypatch.setattr(M, "_check_torch_grouped_mm_supported", lambda: False)
    monkeypatch.setattr(M, "is_mlx_available", lambda: False)
    monkeypatch.setattr(M.torch.cuda, "is_available", lambda: True)
    M.select_moe_backend.cache_clear()
    try:
        assert M.select_moe_backend() == "native_torch"
        assert M._GROUPED_GEMM_AVAILABLE is None
        spec._initializing = False
        monkeypatch.setattr(M, "_check_grouped_gemm_available", lambda: True)
        assert M.select_moe_backend() == "unsloth_triton"
        monkeypatch.setattr(M, "_check_grouped_gemm_available", lambda: False)
        assert M.select_moe_backend() == "unsloth_triton"
    finally:
        M.select_moe_backend.cache_clear()
