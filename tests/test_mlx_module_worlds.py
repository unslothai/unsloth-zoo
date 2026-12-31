# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One pytest session must match one per file with real mlx (unslothai/unsloth#8138)."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent


def test_installing_a_world_undoes_the_shim_and_puts_it_back():
    script = textwrap.dedent("""
        import platform, sys
        import conftest
        real = (platform.system, platform.machine)
        had_mlx = sys.modules.get("mlx")
        worlds = conftest._MlxModuleWorlds()
        from mlx_simulation import simulate_mlx_on_torch, mlx_is_simulated
        simulate_mlx_on_torch()
        assert mlx_is_simulated()
        shim = worlds._capture()
        worlds._install(worlds.base)
        assert sys.modules.get("mlx") is had_mlx and "mlx_simulation" not in sys.modules
        assert (platform.system, platform.machine) == real
        assert not any(conftest._is_shim(f) for f in sys.meta_path)
        worlds._install(shim)
        import mlx.core as mx
        assert "mlx_simulation" in mx.__name__ and platform.system() == real[0]()
        worlds._install(worlds.base)
        print("OK")
    """)
    out = subprocess.run(
        [sys.executable, "-c", script], cwd = _TESTS, capture_output = True, text = True, timeout = 600,
    )
    assert out.returncode == 0 and "OK" in out.stdout, out.stderr[-2000:]


def test_a_function_named_like_its_submodule_survives_the_swap(tmp_path):
    """mlx_lm.generate is a function and a submodule: `from mlx_lm import generate` must keep giving the function."""
    for package in ("mlx", "mlx_lm"):
        (tmp_path / package).mkdir()
    (tmp_path / "mlx" / "__init__.py").write_text("")
    (tmp_path / "mlx" / "core.py").write_text("")
    (tmp_path / "mlx_lm" / "__init__.py").write_text("from .generate import generate\n")
    (tmp_path / "mlx_lm" / "generate.py").write_text("def generate(): return 'text'\n")
    script = textwrap.dedent("""
        import sys
        import conftest
        import mlx_simulation
        for name in [n for n in sys.modules if n.partition(".")[0] in ("mlx", "mlx_lm", "mlx_vlm")]:
            del sys.modules[name]
        sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, conftest._RealMlxKeeper)]
        sys.path.insert(0, sys.argv[1])
        worlds = conftest._MlxModuleWorlds()
        import mlx.core, mlx_lm
        assert mlx_lm.generate() == "text"
        seen = worlds._capture()
        for world in (worlds.base, seen, worlds.base):
            worlds._install(world)
            from mlx_lm import generate
            import mlx_lm.generate
            assert generate() == "text" and sys.modules["mlx_lm"].generate is generate, world is seen
            assert "mlx_lm.generate" in sys.modules
        owned = lambda name: name.partition(".")[0] == "mlx_lm"
        mlx_simulation.restore_modules({n: m for n, m in sys.modules.items() if owned(n)}, owned)
        from mlx_lm import generate
        assert generate() == "text"
        print("OK")
    """)
    out = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], cwd = _TESTS, capture_output = True, text = True, timeout = 600,
    )
    assert out.returncode == 0 and "OK" in out.stdout, out.stderr[-2000:]


def test_a_zoo_mlx_module_is_registered_when_a_test_imports_it(tmp_path):
    """`from unsloth_zoo.mlx import x` must register x and the modules x holds in sys.modules."""
    script = textwrap.dedent("""
        import sys, types
        import conftest
        for name in [n for n in sys.modules if conftest._in_mlx_world(n)]:
            del sys.modules[name]
        worlds = conftest._MlxModuleWorlds()
        package = types.ModuleType("unsloth_zoo.mlx"); package.__path__ = [sys.argv[1]]
        sys.modules["unsloth_zoo.mlx"] = worlds.base["modules"]["unsloth_zoo.mlx"] = package
        from unsloth_zoo.mlx import part
        worlds._install(worlds.base)
        from unsloth_zoo.mlx import part as again
        assert again is part and sys.modules.get("unsloth_zoo.mlx.part") is part
        worlds._install(worlds.base)
        from unsloth_zoo.mlx import whole
        assert whole.part is part and sys.modules.get("unsloth_zoo.mlx.part") is part
        worlds._install(worlds.base)
        from unsloth_zoo.mlx import whole as again
        assert again is whole and sys.modules.get("unsloth_zoo.mlx.part") is part
        assert package.part is part  # monkeypatch.setattr("unsloth_zoo.mlx.part.x", ...) looks there
        print("OK")
    """)
    (tmp_path / "part.py").write_text("")
    (tmp_path / "whole.py").write_text("from . import part\n")
    out = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], cwd = _TESTS, capture_output = True, text = True, timeout = 600,
    )
    assert out.returncode == 0 and "OK" in out.stdout, out.stderr[-2000:]


def test_shim_and_real_mlx_modules_pass_in_one_session(request):
    if not request.config.pluginmanager.has_plugin("unsloth-mlx-module-worlds"):
        pytest.skip("needs real mlx: without it the shim is the only mlx and nothing collides")
    files = ["test_mlx_gated_delta.py", "test_mlx_gated_delta_batch_grad.py"]
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *files],
        cwd = _TESTS, capture_output = True, text = True, timeout = 1800,
    )
    assert out.returncode == 0, out.stdout[-4000:]
