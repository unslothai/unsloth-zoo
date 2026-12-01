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

"""UNSLOTH_MOE_CUBLASLT_GROUPED_GEMM=1 turns on torch's prefer_cublaslt_grouped_gemm when the MoE backend is
selected; unset leaves torch's default (off) alone."""

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_utils as M

matmul = torch.backends.cuda.matmul
try:
    _HAS_FLAG = isinstance(matmul.prefer_cublaslt_grouped_gemm, bool)
except Exception:
    _HAS_FLAG = False


@pytest.fixture
def fresh(monkeypatch):
    before = matmul.prefer_cublaslt_grouped_gemm if _HAS_FLAG else None
    monkeypatch.setattr(M, "_SELECTED_MOE_BACKEND", None)
    monkeypatch.setattr(M, "_select_moe_backend", lambda: "grouped_mm")
    monkeypatch.setattr(M, "_unsloth_importing", lambda: False)
    if hasattr(M, "CUBLASLT_GROUPED_GEMM_STATE"):
        monkeypatch.setitem(M.CUBLASLT_GROUPED_GEMM_STATE, "applied", False)
    if _HAS_FLAG:
        matmul.prefer_cublaslt_grouped_gemm = False
    yield
    if _HAS_FLAG:
        matmul.prefer_cublaslt_grouped_gemm = before


@pytest.mark.skipif(not _HAS_FLAG, reason = "torch < 2.14 has no prefer_cublaslt_grouped_gemm")
def test_opt_in_sets_flag(fresh, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_CUBLASLT_GROUPED_GEMM", "1")
    assert M.select_moe_backend() == "grouped_mm"
    assert matmul.prefer_cublaslt_grouped_gemm is True
    assert M.CUBLASLT_GROUPED_GEMM_STATE["applied"] is True


@pytest.mark.skipif(not _HAS_FLAG, reason = "torch < 2.14 has no prefer_cublaslt_grouped_gemm")
@pytest.mark.parametrize("value", [None, "0", "off"])
def test_default_leaves_flag_off(fresh, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("UNSLOTH_MOE_CUBLASLT_GROUPED_GEMM", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_MOE_CUBLASLT_GROUPED_GEMM", value)
    M.select_moe_backend()
    assert matmul.prefer_cublaslt_grouped_gemm is False
    assert M.CUBLASLT_GROUPED_GEMM_STATE["applied"] is False


def test_old_torch_is_a_no_op(fresh, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_CUBLASLT_GROUPED_GEMM", "1")

    class _NoFlag:
        def __getattr__(self, name):
            raise AttributeError(name)

        def __setattr__(self, name, value):
            raise AttributeError(name)

    monkeypatch.setattr(torch.backends.cuda, "matmul", _NoFlag())
    assert M.apply_cublaslt_grouped_gemm_preference() is False
    assert M.CUBLASLT_GROUPED_GEMM_STATE["applied"] is False
