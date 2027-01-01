# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

# fp32 test bounds assume IEEE matmuls.
os.environ["MLX_ENABLE_TF32"] = "0"
# Heap reuse grows test workers until out of memory.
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
            gcnArchName = "stub"
        torch.cuda.get_device_properties = lambda *a, **k: _StubDeviceProps()  # type: ignore[assignment]
    except Exception:
        pass


if not _has_real_accelerator():
    if not _preload_real_device_type("unsloth_zoo", prereqs=("utils",)):
        _install_device_type_stub("unsloth_zoo.device_type")
    # Do not stub unsloth.device_type: import unsloth would wrap TRL.
    _patch_torch_cuda_for_import()
elif sys.platform == "darwin" and os.environ.get("UNSLOTH_FORCE_GPU_PATH", "0") == "1":
    # GPU path on a Mac without MLX runs as "cuda".
    _patch_torch_cuda_for_import()


_TESTS_DIR = pathlib.Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))


def _apply_upstream_import_fixes_for_tests() -> None:
    import os
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    try:
        import unsloth  # noqa: F401  # runs unsloth/import_fixes.py
    except Exception:
        # unsloth missing or import failed.
        pass


_apply_upstream_import_fixes_for_tests()


import pytest as _pytest


_DYNAMO_RULES = [None]


@_pytest.fixture(autouse = True)
def _dynamo_rules_come_from_the_real_torch():
    """Built under a mocked torch function, the rules keep the mock as a torch op for every later test."""
    rules = getattr(sys.modules.get("torch._dynamo.trace_rules"), "get_torch_obj_rule_map", None)
    if hasattr(rules, "cache_clear") and rules() is not _DYNAMO_RULES[0]:
        rules.cache_clear()
        _DYNAMO_RULES[0] = rules()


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
        yield


# pytest >= 9.2 undo deletes torch config keys, which then "does not exist"; record the value read.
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
    from transformers import dynamic_module_utils
    cache = tmp_path / "modules"
    cache.mkdir()
    monkeypatch.setenv("HF_MODULES_CACHE", str(cache))
    monkeypatch.setattr(dynamic_module_utils, "HF_MODULES_CACHE", str(cache))
    monkeypatch.syspath_prepend(str(cache))  # transformers appends, so a leaked folder would win
    before = _remote_code_modules()
    for name in before: del sys.modules[name]
    yield str(cache)
    for name in _remote_code_modules(): del sys.modules[name]
    sys.modules.update(before)


import os as _os

_HIDDEN_STATES_FLAG = "UNSLOTH_RETURN_HIDDEN_STATES"
# Left offline, a later test's subprocess cannot download; importing unsloth_zoo spreads any one of the three.
_OFFLINE_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
_RESTORED_ENV = (_HIDDEN_STATES_FLAG, "UNSLOTH_MODEL_NAME", *_OFFLINE_ENV)


@_pytest.fixture(autouse = True)
def _restore_hidden_states_flag():
    before = {name: _os.environ.get(name) for name in _RESTORED_ENV}
    yield
    for name, value in before.items():
        if value is None:
            _os.environ.pop(name, None)
        else:
            _os.environ[name] = value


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
    module = sys.modules.get(_MOE_UTILS)
    before = getattr(module, "_SELECTED_MOE_BACKEND", None)
    yield
    module = sys.modules.get(_MOE_UTILS)
    if module is not None and hasattr(module, "_SELECTED_MOE_BACKEND"):
        module._SELECTED_MOE_BACKEND = before


_CPU_EXPERT_PATCHES = ("get_param", "_activate_lora", "merge")


@_pytest.fixture(autouse = True)
def _cpu_backend_expert_patches_end_with_the_test():
    """They refuse a merge into 4-bit experts, also for the tests that merge without the CPU backend."""
    module = sys.modules.get("peft.tuners.lora.layer")
    wrapper = getattr(module, "ParamWrapper", None)
    before = {name: getattr(wrapper, name, None) for name in _CPU_EXPERT_PATCHES}
    patched = getattr(wrapper, "_unsloth_cpu_4bit_stacks", False)
    yield
    if wrapper is not None and not patched and getattr(wrapper, "_unsloth_cpu_4bit_stacks", False):
        for name, method in before.items():
            setattr(wrapper, name, method)
        del wrapper._unsloth_cpu_4bit_stacks


_PATCH_UTILS = "unsloth_zoo.temporary_patches.utils"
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
    _end_the_step()
    yield
    _end_the_step()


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
    from unsloth_zoo.temporary_patches import moe_utils

    monkeypatch.setattr(moe_utils, "_triton_moe_tensors_on_gpu", lambda module, hidden_states: True)


@_pytest.fixture
def compile_enabled(monkeypatch):
    _enable_compile(monkeypatch)


def _enable_compile(monkeypatch):
    import importlib
    import sys

    # Modules imported after the switch is cleared freeze compile-on.
    for name in _COMPILE_SWITCH_MODULES:
        importlib.import_module(name)
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    for name, module in list(sys.modules.items()):
        if module is None or not (name == "unsloth_zoo" or name.startswith("unsloth_zoo.")):
            continue
        for flag, enabled in _COMPILE_SWITCH_FLAGS.items():
            if isinstance(getattr(module, flag, None), bool):
                monkeypatch.setattr(module, flag, enabled)
    import functools
    common = sys.modules["unsloth_zoo.temporary_patches.common"]
    if common._torch_compile is common.noop:
        options = common.torch_compile_options
        monkeypatch.setattr(common, "torch_compile", functools.partial(common._compile_or_fall_back, options = options))
        monkeypatch.setattr(common, "_raw_torch_compile", functools.partial(common.torch.compile, options = options))
        monkeypatch.setattr(common, "_torch_compile", functools.partial(common._compile_or_fall_back))


_GUARDED_MODULES = ("bitsandbytes", "bitsandbytes.functional", "bitsandbytes.nn")

_GUARDED_BARE_MODULES = ("moe_utils",)


def _is_from_pytest_tmp(mod):
    import pathlib

    path = getattr(mod, "__file__", None)
    if not path:
        return False
    return any(
        part.startswith("pytest-of-") for part in pathlib.Path(path).parts
    )
_MODULE_SNAPSHOT_KEY = "_unsloth_guarded_module_snapshot"


def _is_module_stub(mod):
    return mod is not None and getattr(mod, "__file__", None) is None


def _is_unsloth_stub(mod):
    return bool(getattr(mod, "IS_UNSLOTH_STUB", False))


def pytest_runtest_setup(item):
    import sys as _sys

    setattr(item, _MODULE_SNAPSHOT_KEY, {
        n: _sys.modules.get(n)
        for n in _GUARDED_MODULES + _GUARDED_BARE_MODULES
    })
    setattr(item, _CHECKPOINT_SNAPSHOT_KEY, _checkpoint_snapshot())
    # Reset LoRA seed counter so weights ignore test order.
    seeds = _sys.modules.get("unsloth_zoo.lora_init_seed")
    if hasattr(seeds, "reset_default_lora_seed_counter"):
        seeds.reset_default_lora_seed_counter()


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
    """trylast, so teardown runs after monkeypatch restores sys.modules."""
    import sys as _sys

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
            if _is_from_pytest_tmp(now):
                leaked.append(name)
            continue
        if was is None and (not _is_module_stub(now) or _is_unsloth_stub(now)):
            continue
        leaked.append(name)
    if leaked:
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


_PLATFORM_ATTRS = ("system", "machine", "_orig_system_for_mlx_shim", "_orig_machine_for_mlx_shim")
_MISSING = object()


def _in_mlx_world(name):
    top, _, rest = name.partition(".")
    if top in ("mlx", "mlx_lm", "mlx_vlm", "mlx_simulation") or name == "unsloth_zoo.gated_delta_vjp":
        return True
    return top in ("unsloth", "unsloth_zoo") and "mlx" in rest


_REAL_MLX_PACKAGES = ("mlx", "mlx_lm", "mlx_vlm")


def _is_shim(obj):
    if not isinstance(obj, types.ModuleType):
        return type(obj).__module__.startswith("mlx_simulation.")
    return "mlx_simulation" in f"{obj.__name__} {getattr(obj, '__file__', '') or ''}"


class _RealMlxKeeper:
    """Re-import can cause an import abort; never reuse under the shim."""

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
        # The body does not run again, so register what it imported. Importing mlx_lm.generate again
        # would also replace the function mlx_lm.generate by the module.
        top, _, rest = module.__name__.partition(".")
        if top in _REAL_MLX_PACKAGES:
            package = None if rest else top
        else:
            package = module.__name__.rpartition(".")[0]
        for name, (kept, _) in self.modules.items():
            if package and name.startswith(f"{package}."):
                sys.modules.setdefault(name, kept)
                # An import of a registered module does not set it on its package.
                parent, _, child = name.rpartition(".")
                if parent in sys.modules:
                    vars(sys.modules[parent]).setdefault(child, sys.modules[name])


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
        # Set parents too, or imports see two copies.
        for name in sorted(set(current) | set(world["modules"]), key = lambda n: n.count(".")):
            parent_name, _, child = name.rpartition(".")
            parent = sys.modules.get(parent_name)
            if parent is None:
                continue
            if not isinstance(vars(parent).get(child, parent), types.ModuleType):
                continue  # a package may export a function named like its submodule
            if name in sys.modules:
                setattr(parent, child, sys.modules[name])
            elif name in self.keeper.modules and not simulated and name.partition(".")[0] in _REAL_MLX_PACKAGES:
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
        """zoo caches sys.modules lookups, so shimless modules see real mlx."""
        try:
            installs_shim = "simulate_mlx_on_torch(" in module.path.read_text(encoding = "utf-8")
        except (AttributeError, OSError):
            installs_shim = True
        if installs_shim:
            return world
        shared = {
            name: kept for name, (kept, _) in self.keeper.modules.items()
            if name.partition(".")[0] in _REAL_MLX_PACKAGES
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
        if nextitem is None or nextitem.getparent(_pytest.Module) is not item.getparent(_pytest.Module):
            # A session fixture's shim is not reinstalled.
            if self.active is not None:
                self.worlds[self.active] = self._capture()
            self._install(self.base)
            self.active = None


def pytest_configure(config):
    if importlib.util.find_spec("mlx") is not None:
        config.pluginmanager.register(_MlxModuleWorlds(), "unsloth-mlx-module-worlds")


@_pytest.fixture(autouse = True)
def _cpu_backend_compiles_only_when_asked(monkeypatch):
    if "UNSLOTH_CPU_COMPILE" not in _os.environ:
        monkeypatch.setenv("UNSLOTH_CPU_COMPILE", "0")
