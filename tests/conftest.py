# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""pytest conftest: GPU-free harness + MLX simulation suite path.

Combines two pieces of test setup:

1. GPU-free harness for the CPU-only tests already in this directory
   (LoRA extractor shape parity, registration coverage, dtype helpers).
   ``unsloth_zoo.__init__`` calls ``device_type.get_device_type()`` at
   import time, which raises ``NotImplementedError`` on CI runners
   without CUDA / XPU / HIP visible. We pre-load the real
   ``unsloth_zoo.device_type`` under a temporarily-True
   ``torch.cuda.is_available()`` so the @cache permanently captures
   ``"cuda"`` and the package import chain succeeds. When a real
   accelerator IS available the pre-load is skipped and the real
   detection runs.

2. ``tests/`` is added to ``sys.path`` so the bundled MLX-on-torch
   simulation suite can ``from mlx_simulation import ...``. The shim is
   opt-in test infrastructure: it activates only when a test calls
   ``simulate_mlx_on_torch()`` and never touches production imports of
   ``unsloth_zoo``.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

# fp32 bounds assume IEEE fp32 matmuls; mlx reads this once, and its own test suite disables TF32 the same way.
os.environ["MLX_ENABLE_TF32"] = "0"
# A test worker runs thousands of unrelated workloads in one process. glibc heap reuse (fit_cpu_allocator, set by
# install_cpu_training_defaults and on `import unsloth` on CPU) never trims or mmaps, so every size a test ever
# freed stays resident and the worker grows far past any one test's peak: 11.9 GB against 3.5 GB over this suite,
# which runs a 16 GB CI runner out of memory. tests/test_cpu_heap_reuse.py checks the allocator in subprocesses.
os.environ.setdefault("UNSLOTH_CPU_HEAP_REUSE", "0")


def _has_real_accelerator() -> bool:
    try:
        import torch
    except Exception:
        return False
    try:
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            return True
    except Exception:
        pass
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return True
    except Exception:
        pass
    try:
        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            return True
    except Exception:
        pass
    return False


def _preload_real_device_type(
    package: str = "unsloth_zoo",
    prereqs: tuple = ("utils",),
) -> bool:
    """Pre-load the REAL ``<package>.device_type`` module under a
    temporarily-mocked ``torch.cuda.is_available()`` so its
    ``DEVICE_TYPE = get_device_type()`` initialization succeeds without
    a real accelerator. Returns True on success; returns False if
    torch is not importable at all (the security-audit CI job runs
    tests/security/ without installing torch, and those tests don't
    need the preload), or if the target package isn't installed.

    Parameterised so the same harness works for both ``unsloth_zoo``
    (where ``utils.py`` defines ``Version`` before ``device_type``
    consumes it) and ``unsloth`` (which has no such prereq).
    """
    target = f"{package}.device_type"
    if target in sys.modules:
        return True
    pkg_spec = importlib.util.find_spec(package)
    if pkg_spec is None or not pkg_spec.submodule_search_locations:
        return False
    pkg_path = pkg_spec.submodule_search_locations[0]

    import os

    skeleton_already = package in sys.modules
    if not skeleton_already:
        pkg_mod = types.ModuleType(package)
        pkg_mod.__path__ = [pkg_path]
        pkg_mod.__spec__ = pkg_spec
        pkg_mod.__package__ = package
        sys.modules[package] = pkg_mod

    try:
        for prereq in prereqs:
            full = f"{package}.{prereq}"
            if full in sys.modules:
                continue
            prereq_path = os.path.join(pkg_path, f"{prereq}.py")
            prereq_spec = importlib.util.spec_from_file_location(full, prereq_path)
            prereq_mod = importlib.util.module_from_spec(prereq_spec)
            sys.modules[full] = prereq_mod
            try:
                prereq_spec.loader.exec_module(prereq_mod)
            except ModuleNotFoundError as exc:
                # Tests that don't need torch (e.g. the tests/security
                # subtree which only exercises scanner regex tables and
                # subprocess invocations) shouldn't be blocked by the
                # device-type preload when torch isn't installed. Pop
                # the half-built modules and bail out gracefully.
                if "torch" in str(exc):
                    sys.modules.pop(full, None)
                    if not skeleton_already:
                        sys.modules.pop(package, None)
                    return False
                raise

        device_type_path = os.path.join(pkg_path, "device_type.py")
        dt_spec = importlib.util.spec_from_file_location(target, device_type_path)
        dt_mod = importlib.util.module_from_spec(dt_spec)
        sys.modules[target] = dt_mod

        import torch
        _orig_is_avail = torch.cuda.is_available
        torch.cuda.is_available = lambda: True  # type: ignore[assignment]
        try:
            dt_spec.loader.exec_module(dt_mod)
        finally:
            torch.cuda.is_available = _orig_is_avail
    finally:
        if not skeleton_already:
            sys.modules.pop(package, None)

    return True


def _install_device_type_stub(name: str) -> None:
    """Last-resort stub when the real preload cannot run (no torch or package); matches the surface unsloth and unsloth_zoo read at import time."""
    stub = types.ModuleType(name)
    stub.DEVICE_TYPE = "cuda"
    stub.DEVICE_TYPE_TORCH = "cuda"
    stub.DEVICE_COUNT = 1
    stub.ALLOW_PREQUANTIZED_MODELS = False
    stub.is_hip = lambda: False
    stub.get_device_type = lambda: "cuda"
    stub.get_device_count = lambda: 1
    stub.device_synchronize = lambda *a, **k: None
    stub.device_empty_cache = lambda *a, **k: None
    stub.device_is_bf16_supported = lambda *a, **k: False
    sys.modules[name] = stub


def _patch_torch_cuda_for_import() -> None:
    """Stub torch.cuda calls made at import on CPU-only CI (mem_get_info, get_device_capability, get_device_properties);
    capability (8, 0) lets Ampere-gated imports proceed; cut_cross_entropy import is try/except wrapped."""
    try:
        import torch  # type: ignore
        import torch.cuda.memory as _cuda_memory  # type: ignore
        _cuda_memory.mem_get_info = lambda *a, **k: (0, 80 * 1024 ** 3)
    except Exception:
        return
    try:
        torch.cuda.get_device_capability = lambda *a, **k: (8, 0)  # type: ignore[assignment]
    except Exception:
        pass
    try:
        class _StubDeviceProps:
            major = 8
            minor = 0
            total_memory = 80 * 1024 ** 3
            multi_processor_count = 108
            name = "stub"
            # Inductor's cache key reads gcnArchName whenever torch.version.cuda is None (CPU wheels included).
            gcnArchName = "stub"
        torch.cuda.get_device_properties = lambda *a, **k: _StubDeviceProps()  # type: ignore[assignment]
    except Exception:
        pass


if not _has_real_accelerator():
    if not _preload_real_device_type("unsloth_zoo", prereqs=("utils",)):
        _install_device_type_stub("unsloth_zoo.device_type")
    # NOTE: we deliberately do NOT stub ``unsloth.device_type`` here.
    # Doing so makes ``import unsloth`` succeed on CPU-only CI, which
    # then runs ``unsloth/_gpu_init.py:_patch_trl_trainer()`` and
    # rebinds ``trl.trainer.sft_trainer.SFTTrainer`` /
    # ``transformers.models.ministral.MinistralAttention`` to Unsloth's
    # compiled wrappers. ``inspect.getsource(...)`` on those classes
    # then returns the wrapper source, which masks upstream and causes
    # zoo's drift detectors (test_MinistralAttention_forward_signature,
    # test_unsloth_rl_trainer_*) to fail. The cost is that the
    # ``test_unsloth_trainer_exec_marker`` smoke test fails on CPU-only
    # runners; that failure exists on main too and tracks a separate
    # ``unsloth.device_type`` consumer that needs its own CPU fallback.
    _patch_torch_cuda_for_import()
elif sys.platform == "darwin" and os.environ.get("UNSLOTH_FORCE_GPU_PATH", "0") == "1":
    # A Mac has an accelerator (MPS), but on the GPU path without MLX these tests run as "cuda" (UNSLOTH_ALLOW_CPU below).
    _patch_torch_cuda_for_import()


_TESTS_DIR = pathlib.Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))


# 3. Apply upstream-drift fixes (triton CompiledKernel attrs, vLLM rename,
#    peft transformers_weight_conversion shim, etc.) by triggering
#    ``import unsloth``. Fixes live on ``unsloth/import_fixes.py`` and run
#    at unsloth import time; zoo no longer carries a copy. Security-only
#    test suites without unsloth installed keep passing -- ImportError is
#    swallowed below.

def _apply_upstream_import_fixes_for_tests() -> None:
    # Let `import unsloth` succeed on a CPU-only CI runner. The flag is
    # honoured by unsloth's get_device_type (returns "cuda" sentinel) and
    # by PatchFastRL / _patch_trl_trainer (early-return so trl.SFTTrainer
    # stays pristine for downstream inspect.getsource drift detectors).
    # Production hosts with a real accelerator skip both branches.
    import os
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    try:
        import unsloth  # noqa: F401  # runs unsloth/import_fixes.py
    except Exception:
        # unsloth missing (security-only suites) or import failed; drift detectors will surface any pathology the patches would mask.
        pass


_apply_upstream_import_fixes_for_tests()


# Xet verdicts persist beside HF cache; fake failures would demote the real machine to HTTP.

import pytest as _pytest


@_pytest.fixture(autouse = True)
def _isolate_xet_health_state(tmp_path_factory, monkeypatch):
    state_dir = tmp_path_factory.mktemp("xet_health_home")
    monkeypatch.setenv("HF_HOME", str(state_dir))
    try:
        from unsloth_zoo import hf_xet_health

        hf_xet_health.clear_xet_health()
        yield
        hf_xet_health.clear_xet_health()
    except Exception:
        # Module absent (partial checkout / security-only suite): nothing to isolate.
        yield


# pytest >= 9.2 records an attribute's old value from the target's __dict__, where torch's config keys never live, so
# undo() deletes the key. torch then hides it for good, and every later torch.compile in this process fails with
# "torch._dynamo.config.suppress_errors does not exist". Record the value that was read instead, as older pytest does.
def _record_torch_config_values(patch):
    import functools

    @functools.wraps(patch)
    def setattr_(self, target, *args, **kwargs):
        config, name = target, args[0] if args else kwargs.get("name")
        if isinstance(target, str):
            module, _, name = target.rpartition(".")
            config = sys.modules.get(module)
        if type(config).__module__ != "torch.utils._config_module":
            return patch(self, target, *args, **kwargs)
        missing = object()
        before = getattr(config, name, missing)
        patch(self, target, *args, **kwargs)
        if before is not missing:
            self._setattr[-1] = (config, name, before)

    return setattr_


_pytest.MonkeyPatch.setattr = _record_torch_config_values(_pytest.MonkeyPatch.setattr)


def _remote_code_modules():
    return {n: m for n, m in sys.modules.items() if n.partition(".")[0] == "transformers_modules"}


@_pytest.fixture
def own_remote_code_cache(tmp_path, monkeypatch):
    """Transformers reads HF_MODULES_CACHE once at import, so patch the module attribute as well as the env var."""
    from transformers import dynamic_module_utils
    cache = tmp_path / "modules"
    cache.mkdir()
    monkeypatch.setenv("HF_MODULES_CACHE", str(cache))
    monkeypatch.setattr(dynamic_module_utils, "HF_MODULES_CACHE", str(cache))
    monkeypatch.syspath_prepend(str(cache))  # transformers appends, so a folder leaked by another test would win
    before = _remote_code_modules()
    for name in before: del sys.modules[name]
    yield str(cache)
    for name in _remote_code_modules(): del sys.modules[name]
    sys.modules.update(before)


# grpo_accumulated_loss sets UNSLOTH_RETURN_HIDDEN_STATES=1 and resets it only on exit, so a test stopping early
# (test_grpo_autotune_per_step) leaks it to its xdist worker; patched causal LM forwards then return hidden states and
# loss=None, breaking test_gpt_oss_router_logits_capture.
import os as _os

_HIDDEN_STATES_FLAG = "UNSLOTH_RETURN_HIDDEN_STATES"
# Library code sets these process-wide; Gemma 3 patches and subprocess tests read them later.
_RESTORED_ENV = (_HIDDEN_STATES_FLAG, "UNSLOTH_MODEL_NAME")


@_pytest.fixture(autouse = True)
def _restore_hidden_states_flag():
    before = {name: _os.environ.get(name) for name in _RESTORED_ENV}
    yield
    for name, value in before.items():
        if value is None:
            _os.environ.pop(name, None)
        else:
            _os.environ[name] = value


# TrainingArguments(bf16=True) exports ACCELERATE_MIXED_PRECISION process-wide; reset it per test or later fp32 trainers get autocast.
_SESSION_ACCELERATE_ENV = {k: v for k, v in _os.environ.items() if k.startswith("ACCELERATE_")}


def _reset_accelerate_env():
    for key in [k for k in _os.environ if k.startswith("ACCELERATE_")]:
        del _os.environ[key]
    _os.environ.update(_SESSION_ACCELERATE_ENV)


@_pytest.fixture(autouse = True)
def _isolate_accelerate_env():
    _reset_accelerate_env()
    yield
    _reset_accelerate_env()


@_pytest.fixture(autouse = True)
def _isolate_model_marker_requirement():
    """import unsloth (GPU backend) calls require_model_marker(), which makes the fused forward and the mask patch
    skip every model not passed to mark_model (#2768). One test importing unsloth would leave that on for its xdist
    worker, and later tests on plain models would silently take the stock path. Each test starts with zoo's own
    default (off) and gets back whatever it found."""
    marker = sys.modules.get("unsloth_zoo.model_marker")
    if marker is None:
        try:
            from unsloth_zoo import model_marker as marker
        except Exception:
            yield
            return
    before = marker.model_marker_required()
    marker.require_model_marker(False)
    yield
    marker.require_model_marker(before)


_MOE_UTILS = "unsloth_zoo.temporary_patches.moe_utils"


@_pytest.fixture(autouse = True)
def _restore_selected_moe_backend():
    """Cached per process, so forcing UNSLOTH_MOE_BACKEND or CUDA spoofing leaks to CPU tests."""
    module = sys.modules.get(_MOE_UTILS)
    before = getattr(module, "_SELECTED_MOE_BACKEND", None)
    yield
    module = sys.modules.get(_MOE_UTILS)
    if module is not None and hasattr(module, "_SELECTED_MOE_BACKEND"):
        module._SELECTED_MOE_BACKEND = before


_PATCH_UTILS = "unsloth_zoo.temporary_patches.utils"
# Per-step state: a checkpointed compiled forward + backward with no optimizer step after it (most model tests) leaves
# the packed marker set and its labels compiled-ok / pending eager, as it should mid-step. Nothing ends that step in a
# test, so on the same xdist worker a later eager-fallback test saw a live compiled pack (_give_up re-raised instead of
# falling back) or applied the previous test's pending latches.
_STEP_MARKERS = ("_PACKED_COMPILED_IN_CHECKPOINT", "_RAISED_INSIDE_CHECKPOINT")
_STEP_LABEL_SETS = ("_COMPILED_OK_LABELS", "_PENDING_EAGER_LABELS")


def _end_the_step():
    module = sys.modules.get(_PATCH_UTILS)
    if module is None:
        return
    for name in _STEP_MARKERS:
        if hasattr(module, name):
            setattr(module, name, False)
    for name in _STEP_LABEL_SETS:
        labels = getattr(module, name, None)
        if isinstance(labels, set):
            labels.clear()


@_pytest.fixture(autouse = True)
def _each_test_starts_a_new_step():
    """Each test starts at a step boundary, as apply_pending_eager_fallbacks() leaves it, and ends its own step."""
    _end_the_step()
    yield
    _end_the_step()


# UNSLOTH_COMPILE_DISABLE only stops torch.compile, but since PR/issue 1866 fused losses and maybe_compile honour it
# too; compile-path tests opt in via pytest.mark.usefixtures('compile_enabled'), which clears it and re-enables frozen
# flags in every loaded module for the test.
_COMPILE_SWITCH_FLAGS = {
    "UNSLOTH_COMPILE_DISABLE": False,
    "UNSLOTH_COMPILE_DISABLE_PARTIAL": False,
    "_COMPILE": True,  # fused_losses.chunked_logprob keeps the inverse
}
_COMPILE_SWITCH_MODULES = (
    "unsloth_zoo.temporary_patches.common",
    "unsloth_zoo.temporary_patches.utils",
    "unsloth_zoo.compiler",
    "unsloth_zoo.fused_losses.cross_entropy_loss",
    "unsloth_zoo.fused_losses.chunked_logprob",
)


@_pytest.fixture
def triton_moe_on_cpu(monkeypatch):
    """Let forward_triton_grouped_gemm take its Triton branch with CPU tensors. Tests that fake the grouped-GEMM kernels
    (or stop at the autotune step) check that branch's own logic on CPU CI; without this the device gate (#2864) sends
    CPU tensors to the eager loop and they test something else, or nothing."""
    from unsloth_zoo.temporary_patches import moe_utils

    monkeypatch.setattr(moe_utils, "_triton_moe_tensors_on_gpu", lambda module, hidden_states: True)


@_pytest.fixture
def compile_enabled(monkeypatch):
    _enable_compile(monkeypatch)


def _enable_compile(monkeypatch):
    import importlib
    import sys

    # Import modules first: if imported after the switch is cleared, flags freeze compile-on.
    for name in _COMPILE_SWITCH_MODULES:
        importlib.import_module(name)
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    for name, module in list(sys.modules.items()):
        if module is None or not (name == "unsloth_zoo" or name.startswith("unsloth_zoo.")):
            continue
        for flag, enabled in _COMPILE_SWITCH_FLAGS.items():
            if isinstance(getattr(module, flag, None), bool):
                monkeypatch.setattr(module, flag, enabled)
    # common picks its compile wrappers once at import: under the switch they are frozen as noop.
    import functools
    common = sys.modules["unsloth_zoo.temporary_patches.common"]
    if common._torch_compile is common.noop:
        options = common.torch_compile_options
        monkeypatch.setattr(common, "torch_compile", functools.partial(common._compile_or_fall_back, options = options))
        monkeypatch.setattr(common, "_raw_torch_compile", functools.partial(common.torch.compile, options = options))
        monkeypatch.setattr(common, "_torch_compile", functools.partial(common._compile_or_fall_back))


# A sys.modules swap left unrestored breaks later imports (bitsandbytes.functional stub, -n 4); only
# swapped names are checked, since reloads are legitimate; use monkeypatch.setitem.
_GUARDED_MODULES = ("bitsandbytes", "bitsandbytes.functional", "bitsandbytes.nn")

# Top-level moe_utils resolves only via a compile-cache dir on sys.path; flagged only from pytest temp dirs, since a
# leftover copy shadows the swallowed bare import while real cache copies stay valid.
_GUARDED_BARE_MODULES = ("moe_utils",)


def _is_from_pytest_tmp(mod):
    import pathlib

    path = getattr(mod, "__file__", None)
    if not path:
        return False
    # Match the pytest-of-<user> element tmp_path_factory makes, not the --basetemp config.
    return any(
        part.startswith("pytest-of-") for part in pathlib.Path(path).parts
    )
_MODULE_SNAPSHOT_KEY = "_unsloth_guarded_module_snapshot"


def _is_module_stub(mod):
    """Real modules have a __file__; these substitutes are bare ModuleType, which is why the ImportError says (unknown location)."""
    return mod is not None and getattr(mod, "__file__", None) is None


def _is_unsloth_stub(mod):
    """unsloth_zoo's bitsandbytes stub (stubs/bitsandbytes_stub.py) is process-wide by design, so it
    is not a leak; all stub modules carry IS_UNSLOTH_STUB, finder-minted ones included."""
    return bool(getattr(mod, "IS_UNSLOTH_STUB", False))


def pytest_runtest_setup(item):
    import sys as _sys

    setattr(item, _MODULE_SNAPSHOT_KEY, {
        n: _sys.modules.get(n)
        for n in _GUARDED_MODULES + _GUARDED_BARE_MODULES
    })
    setattr(item, _CHECKPOINT_SNAPSHOT_KEY, _checkpoint_snapshot())
    # get_peft_model numbers its calls to pick the default LoRA init, so a test's weights depended on the tests before it.
    seeds = _sys.modules.get("unsloth_zoo.lora_init_seed")
    if hasattr(seeds, "reset_default_lora_seed_counter"):
        seeds.reset_default_lora_seed_counter()


# patch_unsloth_*_gradient_checkpointing swap process-wide; each test restores its checkpoint.
_CHECKPOINT_SNAPSHOT_KEY = "_unsloth_checkpoint_snapshot"
_CHECKPOINT_ATTRS = (
    "checkpoint", "CheckpointFunction", "_old_checkpoint", "_old_CheckpointFunction", "_unsloth_pristine_checkpoint",
)


def _checkpoint_snapshot():
    import sys as _sys

    ckpt = _sys.modules.get("torch.utils.checkpoint")
    modeling_utils = _sys.modules.get("transformers.modeling_utils")
    return (
        {n: getattr(ckpt, n, _MISSING) for n in _CHECKPOINT_ATTRS} if ckpt is not None else None,
        getattr(modeling_utils, "checkpoint", _MISSING) if modeling_utils is not None else _MISSING,
    )


def _restore_checkpoint(snapshot):
    import sys as _sys

    before, before_mu = snapshot
    ckpt = _sys.modules.get("torch.utils.checkpoint")
    if before is not None and ckpt is not None:
        for name, value in before.items():
            if value is _MISSING:
                if hasattr(ckpt, name):
                    delattr(ckpt, name)
            elif getattr(ckpt, name, _MISSING) is not value:
                setattr(ckpt, name, value)
    modeling_utils = _sys.modules.get("transformers.modeling_utils")
    if before_mu is not _MISSING and modeling_utils is not None and getattr(modeling_utils, "checkpoint", None) is not before_mu:
        modeling_utils.checkpoint = before_mu


@_pytest.hookimpl(trylast = True)
def pytest_runtest_teardown(item, nextitem):
    """Trylast hook, not a fixture: teardown runs after monkeypatch restores sys.modules."""
    import sys as _sys

    # After every fixture, including monkeypatch, has finalized, so its own undo of these attributes is not disturbed.
    snapshot = getattr(item, _CHECKPOINT_SNAPSHOT_KEY, None)
    if snapshot is not None:
        _restore_checkpoint(snapshot)
    before = getattr(item, _MODULE_SNAPSHOT_KEY, None)
    if before is None:
        return
    leaked = []
    for name, was in before.items():
        now = _sys.modules.get(name)
        if now is was:
            continue
        if name in _GUARDED_BARE_MODULES:
            # The import may itself be the swap; no exemption, flag only stale copies.
            if _is_from_pytest_tmp(now):
                leaked.append(name)
            continue
        if was is None and (not _is_module_stub(now) or _is_unsloth_stub(now)):
            # Nothing was there before: an import of the real package or zoo stub, not a swap.
            continue
        leaked.append(name)
    if leaked:
        # Naming the source file is the whole diagnosis for bare names: a leak and the compile folder doing its job differ only in where the copy was read from.
        where = ", ".join(
            f"{n} from {getattr(_sys.modules.get(n), '__file__', None)!r}"
            for n in leaked
        )
        raise AssertionError(
            f"{item.nodeid} replaced {leaked} in sys.modules and did not put it back "
            f"({where}), "
            f"so every later test in this process imports the substitute. Use "
            f"monkeypatch.setitem(sys.modules, ...), which restores on teardown, or"
            f"save and restore the entry by hand where the import itself installs it."
        )


# Real mlx would share sys.modules with the torch shim, so results depend on collection order
# (unslothai/unsloth PR/issue 8138); each module gets its own mlx modules; inert without real mlx.
_PLATFORM_ATTRS = ("system", "machine", "_orig_system_for_mlx_shim", "_orig_machine_for_mlx_shim")
_MISSING = object()


def _in_mlx_world(name):
    top, _, rest = name.partition(".")
    if top in ("mlx", "mlx_lm", "mlx_vlm", "mlx_simulation") or name == "unsloth_zoo.gated_delta_vjp":
        return True
    return top in ("unsloth", "unsloth_zoo") and "mlx" in rest


def _is_shim(obj):
    if not isinstance(obj, types.ModuleType):
        return type(obj).__module__.startswith("mlx_simulation.")
    return "mlx_simulation" in f"{obj.__name__} {getattr(obj, '__file__', '') or ''}"


class _RealMlxKeeper:
    """Hands back real mlx modules a world hid instead of re-importing: a second mlx.core import aborts (nanobind
    refuses double registration) and a second unsloth_zoo.mlx.utils re-patches mlx_vlm; never under the shim."""

    def __init__(self):
        self.modules = {}

    def find_spec(self, name, path = None, target = None):
        if name not in self.modules or _is_shim(sys.modules.get("mlx.core")):
            return None
        return importlib.util.spec_from_loader(name, self)

    def create_module(self, spec):
        return self.modules[spec.name][0]

    def exec_module(self, module):
        module.__spec__ = self.modules[module.__name__][1]


class _MlxModuleWorlds:
    def __init__(self):
        self.keeper = _RealMlxKeeper()
        sys.meta_path.insert(0, self.keeper)
        self.base = self._capture()
        self.worlds = {}
        self.active = None

    def _capture(self):
        import platform

        return {
            "modules": {n: m for n, m in sys.modules.items() if _in_mlx_world(n)},
            "finders": [f for f in sys.meta_path if _is_shim(f)],
            "platform": {a: getattr(platform, a, _MISSING) for a in _PLATFORM_ATTRS},
        }

    def _install(self, world):
        import platform

        if not _is_shim(sys.modules.get("mlx.core")):
            for name, module in list(sys.modules.items()):
                if _in_mlx_world(name) and module is not None and not _is_shim(module):
                    self.keeper.modules.setdefault(name, (module, module.__spec__))
        current = [n for n in sys.modules if _in_mlx_world(n)]
        for name in current:
            del sys.modules[name]
        sys.modules.update(world["modules"])
        simulated = _is_shim(sys.modules.get("mlx.core"))
        # Parent attributes too, or `import a.b as m` and `from a.b import x` see two copies.
        for name in sorted(set(current) | set(world["modules"]), key = lambda n: n.count(".")):
            parent_name, _, child = name.rpartition(".")
            parent = sys.modules.get(parent_name)
            if parent is None:
                continue
            if name in sys.modules:
                setattr(parent, child, sys.modules[name])
            elif name in self.keeper.modules and not simulated:
                setattr(parent, child, self.keeper.modules[name][0])
            elif child in vars(parent):
                delattr(parent, child)
        sys.meta_path[:] = world["finders"] + [f for f in sys.meta_path if not _is_shim(f)]
        for attr, value in world["platform"].items():
            if value is not _MISSING:
                setattr(platform, attr, value)
            elif hasattr(platform, attr):
                delattr(platform, attr)

    def _world_for(self, module, world):
        """Modules that never install the shim also see every real mlx, mlx_lm and mlx_vlm module loaded so far, since
        zoo caches sys.modules lookups in _resolved_bindings; hiding them would decide differently."""
        try:
            installs_shim = "simulate_mlx_on_torch(" in module.path.read_text(encoding = "utf-8")
        except (AttributeError, OSError):
            installs_shim = True
        if installs_shim:
            return world
        shared = {
            name: kept for name, (kept, _) in self.keeper.modules.items()
            if name.partition(".")[0] in ("mlx", "mlx_lm", "mlx_vlm")
        }
        return {**world, "modules": {**shared, **world["modules"]}}

    @_pytest.hookimpl(hookwrapper = True)
    def pytest_make_collect_report(self, collector):
        if not isinstance(collector, _pytest.Module):
            yield
            return
        self._install(self._world_for(collector, self.base))
        try:
            yield
        finally:
            self.worlds[collector.nodeid] = self._capture()
            self._install(self.base)

    @_pytest.hookimpl(tryfirst = True)
    def pytest_runtest_setup(self, item):
        module = item.getparent(_pytest.Module)
        key = module.nodeid if module is not None else None
        if key != self.active:
            self._install(self._world_for(module, self.worlds.get(key, self.base)))
            self.active = key

    @_pytest.hookimpl(trylast = True)
    def pytest_runtest_teardown(self, item, nextitem):
        # trylast: after module-scoped fixtures are finalised (see the leak guard above).
        if nextitem is None or nextitem.getparent(_pytest.Module) is not item.getparent(_pytest.Module):
            # Save the world for a later visit (interleaved node IDs): a session fixture that installed the shim here will not run again.
            if self.active is not None:
                self.worlds[self.active] = self._capture()
            self._install(self.base)
            self.active = None


def pytest_configure(config):
    if importlib.util.find_spec("mlx") is not None:
        config.pluginmanager.register(_MlxModuleWorlds(), "unsloth-mlx-module-worlds")


@_pytest.fixture(autouse = True)
def _cpu_backend_compiles_only_when_asked(monkeypatch):
    """Tests turn CPU compile off unless set: a build per test would dominate the suite."""
    if "UNSLOTH_CPU_COMPILE" not in _os.environ:
        monkeypatch.setenv("UNSLOTH_CPU_COMPILE", "0")
