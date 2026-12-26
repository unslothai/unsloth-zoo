# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""torch >= 2.10 isinstance()s triton's JITFunction, so stub class names must be real classes."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
import textwrap

import pytest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
STUB_PATH = REPO_ROOT / "unsloth_zoo" / "stubs" / "triton_stub.py"


def _load_stub_module():
    spec = importlib.util.spec_from_file_location("_triton_stub_under_test", STUB_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_TRITON_CLASSES = {
    "triton.runtime.jit": ["JITFunction", "JITCallable", "KernelInterface",
                           "KernelParam", "MockTensor", "TensorWrapper"],
    "triton.runtime.autotuner": ["Autotuner", "Heuristics", "Config",
                                 "OutOfResources", "PTXASError"],
    "triton.runtime.errors": ["TritonError", "InterpreterError", "OutOfResources",
                              "PTXASError", "AutotunerError", "IntelGPUError"],
    "triton.runtime.interpreter": ["InterpretedFunction"],
    "triton.errors": ["TritonError"],
    "triton.compiler": ["CompiledKernel", "ASTSource", "IRSource", "LazyDict",
                        "CompilationError"],
    "triton.compiler.compiler": ["CompiledKernel", "ASTSource", "IRSource", "LazyDict"],
    "triton.compiler.errors": ["CompilationError", "CompileTimeAssertionFailure",
                               "UnsupportedLanguageConstruct"],
    "triton.backends.compiler": ["GPUTarget", "BaseBackend"],
    "triton.tools.tensor_descriptor": ["TensorDescriptor"],
    "triton.language": ["constexpr", "dtype", "tensor", "block_type", "pointer_type"],
    "triton.language.core": ["constexpr", "dtype", "tensor", "block_type", "pointer_type"],
}

# Exceptions must be catchable: `except <non-class>` raises TypeError too.
_TRITON_EXCEPTIONS = ["TritonError", "InterpreterError", "OutOfResources",
                      "PTXASError", "AutotunerError", "CompilationError",
                      "IntelGPUError"]


@pytest.mark.parametrize("module_path,names", sorted(_TRITON_CLASSES.items()))
def test_seeded_symbols_are_real_classes(module_path, names):
    stub = _load_stub_module()
    module = stub
    for part in module_path.split(".")[1:]:
        module = getattr(module, part)
    for name in names:
        attr = getattr(module, name)
        assert isinstance(attr, type), f"{module_path}.{name} is {attr!r}, not a class"
        assert isinstance(object(), attr) is False


@pytest.mark.parametrize("name", _TRITON_EXCEPTIONS)
def test_error_symbols_are_catchable(name):
    stub = _load_stub_module()
    error = getattr(stub, name)
    assert issubclass(error, Exception)
    with pytest.raises(error):
        raise error("stub")


def test_stub_classes_stay_permissive():
    stub = _load_stub_module()
    assert isinstance(stub.JITFunction.anything_unknown, stub._Noop)
    assert isinstance(stub.JITFunction().anything_unknown, stub._Noop)


_SUBPROCESS = textwrap.dedent(
    """
    import importlib.util, sys
    sys.path.insert(0, {tests!r})
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()          # spoof Darwin/arm64, as on a Mac host

    spec = importlib.util.spec_from_file_location("triton_stub", {stub!r})
    stub = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = stub
    spec.loader.exec_module(stub)
    stub.inject_into_sys_modules()

    from triton.runtime.jit import JITFunction
    assert isinstance(JITFunction, type), JITFunction
    import torch.utils.flop_counter          # crashed here pre-fix
    import torch.utils._runtime_estimation   # the import unsloth.save reaches
    print("OK")
    """
)


# These are inductor's class-sensitive uses, verbatim from torch main.
_INDUCTOR_SUBPROCESS = textwrap.dedent(
    """
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("triton_stub", {stub!r})
    stub = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = stub
    spec.loader.exec_module(stub)
    stub.inject_into_sys_modules()

    try:
        from triton.runtime.errors import IntelGPUError
    except ImportError:
        class IntelGPUError(Exception): pass
    from triton.runtime.errors import OutOfResources, PTXASError
    try:
        raise RuntimeError("compile failed")
    except (OutOfResources, PTXASError, IntelGPUError):
        raise AssertionError("stub error classes must not swallow RuntimeError")
    except RuntimeError:
        pass

    from triton.runtime.interpreter import InterpretedFunction
    assert isinstance(object(), InterpretedFunction) is False
    print("OK")
    """
)


def test_inductor_error_and_interpreter_symbols():
    code = _INDUCTOR_SUBPROCESS.format(stub=str(STUB_PATH))
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, cwd=str(REPO_ROOT))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout


def _torch_flop_counter_imports_jitfunction() -> bool:
    spec = importlib.util.find_spec("torch.utils.flop_counter")
    if spec is None or spec.origin is None:
        return False
    # Read the source rather than import it: importing is what used to crash.
    return "from triton.runtime.jit import JITFunction" in \
        pathlib.Path(spec.origin).read_text(encoding="utf-8")


def test_flop_counter_imports_under_the_stub():
    pytest.importorskip("torch")
    if not _torch_flop_counter_imports_jitfunction():
        pytest.skip("this torch does not import triton.runtime.jit.JITFunction")
    code = _SUBPROCESS.format(tests=str(REPO_ROOT / "tests"), stub=str(STUB_PATH))
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, cwd=str(REPO_ROOT))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout


def test_triton_key_is_a_string():
    stub = _load_stub_module()
    for module in (stub.runtime.cache, stub.compiler.compiler):
        key = module.triton_key()
        assert isinstance(key, str) and key


_COMPILE_SUBPROCESS = textwrap.dedent(
    """
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("triton_stub", {stub!r})
    stub = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = stub
    spec.loader.exec_module(stub)
    stub.inject_into_sys_modules()

    import torch
    fn = torch.compile(lambda x: torch.nn.functional.silu(x) * 2)
    x = torch.linspace(-4, 4, 64)
    assert torch.allclose(fn(x), torch.nn.functional.silu(x) * 2)
    linear = torch.nn.Linear(16, 16)
    inputs = torch.randn(4, 16, requires_grad=True)
    torch.compile(linear)(inputs).square().mean().backward()
    assert inputs.grad is not None
    print("OK")
    """
)


@pytest.mark.skipif(sys.platform == "win32", reason="Inductor CPU needs MSVC on PATH on Windows")
def test_torch_compile_on_cpu_under_the_stub():
    pytest.importorskip("torch")
    import shutil
    if not any(shutil.which(cc) for cc in ("g++", "clang++", "c++")):
        pytest.skip(reason="Inductor builds CPU kernels with a C++ compiler (g++ / clang++); none on PATH")
    code = _COMPILE_SUBPROCESS.format(stub=str(STUB_PATH))
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, cwd=str(REPO_ROOT), timeout=900)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    assert "OK" in proc.stdout


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
