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

"""A compile report reads the source of the architecture it is about, not of every installed one."""

import pytest

pytest.importorskip("mlx.core")
from mlx_simulation import mlx_is_simulated

if mlx_is_simulated():
    pytest.skip("Requires native MLX", allow_module_level = True)
pytest.importorskip("mlx_vlm")
mc = pytest.importorskip("unsloth_zoo.mlx.compile")


def test_reports_read_only_their_own_architecture(monkeypatch):
    read, source = [], mc._read_architecture_source
    monkeypatch.setattr(mc, "_read_architecture_source", lambda arch: read.append(arch) or source(arch))
    everything, reports = mc.build_compile_qualifications(), mc.build_compile_trait_reports()
    assert {"qwen2_vl", "gemma3"} <= everything.keys() == reports.keys()
    mc._invalidate_qualification_cache()
    try:
        for arch in ("qwen2_vl", "gemma3"):
            read.clear()
            assert mc.get_compile_qualification(arch) == everything[arch]
            assert mc.get_compile_trait_report(arch) == reports[arch]
            assert set(read) == {arch}
        assert mc.get_compile_qualification("no_such_model") is None
        assert mc.get_compile_trait_report("no_such_model") is None
    finally:
        mc._invalidate_qualification_cache()


def test_a_load_builds_no_diagnostics():
    import inspect
    from unsloth_zoo.mlx import loader
    source = inspect.getsource(loader)
    assert not any(name in source for name in ("trace_compile_application", "explain_compile_support", "get_compile_trait_report"))
