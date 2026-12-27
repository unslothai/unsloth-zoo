# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import ast
import functools
import os
import sys
import types
from pathlib import Path

import pytest
import torch

MISC = Path(__file__).resolve().parents[1] / "unsloth_zoo" / "temporary_patches" / "misc.py"
_SRC = MISC.read_text(encoding = "utf-8")


_NAMES = (
    "_MAMBA_SM75_MIN_TRITON", "_weakest_cuda_capability", "_mamba_ssm_fast_path_blocker",
    "_single_mamba_ssm_autotune_config", "_retrim_mamba_ssm_autotune",
    "_resolves_to_mamba_ssm", "_hub_func_factory_patched", "_bind_mamba_ssm_to_torch_reference",
    "_force_slow_path_on_raising_mamba_mixers", "patch_mamba_ssm_pre_ampere_fallback",
    "_mamba_fast_kernels_missing", "patch_mamba_kernels_missing_fallback",
)


def _load():
    ns = {"torch": torch, "os": os, "functools": functools}
    for node in ast.parse(_SRC).body:
        names = [node.name] if isinstance(node, ast.FunctionDef) else [
            t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)]
        if any(name in _NAMES for name in names):
            exec(ast.get_source_segment(_SRC, node), ns)
    missing = [name for name in _NAMES if name not in ns]
    assert not missing, f"not found in misc.py: {missing}"
    return ns


_NS = _load()
patch = _NS["patch_mamba_ssm_pre_ampere_fallback"]
missing_patch = _NS["patch_mamba_kernels_missing_fallback"]

MODEL_MOD = "transformers.models.granitemoehybrid.modeling_granitemoehybrid"

CONFIG_MODS = (
    "transformers.models.jamba.configuration_jamba",
    "transformers.models.zamba.configuration_zamba",
)


class _FakeCuda:
    def __init__(self, available = True, capability = (7, 5), others = ()):
        self._available, self._capabilities = available, [capability, *others]
    def is_available(self): return self._available
    def device_count(self): return len(self._capabilities)
    def get_device_capability(self, device = 0, **k): return self._capabilities[device]


def _set_triton(monkeypatch, version):
    if version is None:
        monkeypatch.setitem(sys.modules, "triton", None)
    else:
        monkeypatch.setitem(sys.modules, "triton", types.SimpleNamespace(__version__ = version))


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(torch, "cuda", _FakeCuda(), raising = False)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", str(torch.__version__).split("+")[0] + ("+rocm7.13.0" if None else "+cu130"))
    monkeypatch.delenv("UNSLOTH_MAMBA_PRE_AMPERE_FAST", raising = False)
    # Triton 3.3 is a version where the sm_75 compile fails.
    _set_triton(monkeypatch, "3.3.1")

    saved = {k: sys.modules.get(k) for k in ("mamba_ssm", MODEL_MOD,
                                             "transformers.utils.import_utils")}
    sys.modules["mamba_ssm"] = types.ModuleType("mamba_ssm")

    model_mod = types.ModuleType(MODEL_MOD)
    model_mod.is_fast_path_available = True
    model_mod.selective_state_update = lambda *a, **k: None
    model_mod.mamba_chunk_scan_combined = lambda *a, **k: None
    model_mod.mamba_split_conv1d_scan_combined = lambda *a, **k: None
    sys.modules[MODEL_MOD] = model_mod

    # transformers 5 also loads these via lazy_load_kernel, which asks no availability predicate.
    hk = types.ModuleType("transformers.integrations.hub_kernels")
    hk._HUB_KERNEL_MAPPING = {
        "causal-conv1d": {"repo_id": "kernels-community/causal-conv1d"},
        "mamba-ssm": {"repo_id": "kernels-community/mamba-ssm"},
        "falcon_mamba-ssm": {"repo_id": "kernels-community/mamba-ssm"},
        "deep-gemm": {"repo_id": "kernels-community/deep-gemm"},
    }
    hk._KERNEL_MODULE_MAPPING = {"mamba-ssm": types.ModuleType("already_loaded")}
    for name in ("transformers.integrations", "transformers.integrations.hub_kernels"):
        saved[name] = sys.modules.get(name)
    integrations = types.ModuleType("transformers.integrations")
    integrations.__path__ = []
    integrations.hub_kernels = hk
    sys.modules["transformers.integrations"] = integrations
    sys.modules["transformers.integrations.hub_kernels"] = hk

    # Empty stubs stop tests rewriting the real ZambaConfig.__init__.
    for cfg_mod_name in CONFIG_MODS:
        saved[cfg_mod_name] = sys.modules.get(cfg_mod_name)
        sys.modules[cfg_mod_name] = types.ModuleType(cfg_mod_name)

    iu = types.ModuleType("transformers.utils.import_utils")
    iu.is_mamba_ssm_available = lambda: True
    iu.is_mamba_2_ssm_available = lambda: True
    sys.modules["transformers.utils.import_utils"] = iu
    for parent in ("transformers", "transformers.utils"):
        if parent not in sys.modules:
            m = types.ModuleType(parent)
            m.__path__ = []
            sys.modules[parent] = m
            saved.setdefault(parent, None)
    sys.modules["transformers"].utils = sys.modules["transformers.utils"]
    # `import a.b.c as x` uses getattr, so restore the attribute or later tests get a stub.
    utils_mod = sys.modules["transformers.utils"]
    had_attr = hasattr(utils_mod, "import_utils")
    saved_attr = getattr(utils_mod, "import_utils", None)
    utils_mod.import_utils = iu

    yield model_mod, iu, hk

    if had_attr: utils_mod.import_utils = saved_attr
    elif hasattr(utils_mod, "import_utils"): del utils_mod.import_utils
    for k, v in saved.items():
        if v is None: sys.modules.pop(k, None)
        else: sys.modules[k] = v


def _no_local_wheel():
    """Assign None; monkeypatch would re-add the fake after env teardown."""
    sys.modules["mamba_ssm"] = None


def test_pre_ampere_disables_fast_path(env):
    model_mod, iu, _hk = env
    assert patch() is True
    assert model_mod.is_fast_path_available is False
    assert model_mod.selective_state_update is None
    assert model_mod.mamba_chunk_scan_combined is None
    assert model_mod.mamba_split_conv1d_scan_combined is None
    assert iu.is_mamba_ssm_available() is False
    assert iu.is_mamba_2_ssm_available() is False


def _fake_mixer_module(mod_name, cls_name, weight_attr):
    """jamba and zamba raise, not fall back, when use_fast_kernels is False."""
    mod = types.ModuleType(mod_name)
    mod.is_fast_path_available = True
    mod.selective_scan_fn = lambda *a, **k: None

    class Mixer:
        def __init__(self):
            self.use_fast_kernels = True
            setattr(self, weight_attr,
                    types.SimpleNamespace(device = types.SimpleNamespace(type = "cuda")))
        def forward(self, *args, **kwargs):
            if self.use_fast_kernels:
                if not mod.is_fast_path_available:
                    raise ValueError("Fast Mamba kernels are not available.")
                return "FAST PATH"
            return "SLOW PATH"

    Mixer.__name__ = cls_name
    setattr(mod, cls_name, Mixer)
    sys.modules[mod_name] = mod
    return mod, Mixer


@pytest.mark.parametrize("mod_name, cls_name, weight_attr", [
    ("transformers.models.jamba.modeling_jamba", "JambaMambaMixer", "x_proj"),
    ("transformers.models.zamba.modeling_zamba", "ZambaMambaMixer", "x_proj_weight"),
])
def test_jamba_and_zamba_reach_the_slow_path_not_a_valueerror(
    env, mod_name, cls_name, weight_attr,
):
    saved = sys.modules.get(mod_name)
    mod, Mixer = _fake_mixer_module(mod_name, cls_name, weight_attr)
    try:
        mixer = Mixer()
        assert mixer.forward() == "FAST PATH"
        assert patch() is True
        assert mod.is_fast_path_available is False
        assert mixer.forward() == "SLOW PATH"
        assert Mixer().forward() == "SLOW PATH", "instances built later too"
    finally:
        if saved is None: sys.modules.pop(mod_name, None)
        else: sys.modules[mod_name] = saved


def test_the_mixer_wrapper_is_applied_once(env):
    mod_name = "transformers.models.zamba.modeling_zamba"
    saved = sys.modules.get(mod_name)
    mod, Mixer = _fake_mixer_module(mod_name, "ZambaMambaMixer", "x_proj_weight")
    try:
        assert patch() is True
        first = Mixer.forward
        mod.is_fast_path_available = True
        assert patch() is True
        assert Mixer.forward is first, "must not stack on every phase"
    finally:
        if saved is None: sys.modules.pop(mod_name, None)
        else: sys.modules[mod_name] = saved


def _lazy_flag_mixer_module(mod_name, cls_name, weight_attr, hk):
    """transformers 5.3+ sets is_fast_path_available only once a mixer __init__ runs."""
    mod = types.ModuleType(mod_name)

    def _kernels_available():
        return "mamba-ssm" in hk._HUB_KERNEL_MAPPING

    class Mixer:
        def __init__(self):
            self.use_fast_kernels = True
            setattr(self, weight_attr,
                    types.SimpleNamespace(device = types.SimpleNamespace(type = "cuda")))
            mod.is_fast_path_available = _kernels_available()

        def forward(self, *args, **kwargs):
            is_fast_path_available = _kernels_available()
            if self.use_fast_kernels:
                if not is_fast_path_available:
                    raise ValueError("Fast Mamba kernels are not available.")
                return "FAST PATH"
            return "SLOW PATH"

    Mixer.__name__ = cls_name
    setattr(mod, cls_name, Mixer)
    sys.modules[mod_name] = mod
    return mod, Mixer


@pytest.mark.parametrize("mod_name, cls_name, weight_attr", [
    ("transformers.models.jamba.modeling_jamba", "JambaMambaMixer", "x_proj"),
    ("transformers.models.zamba.modeling_zamba", "ZambaMambaMixer", "x_proj_weight"),
])
def test_the_mixer_is_wrapped_before_any_mixer_exists(
    env, mod_name, cls_name, weight_attr,
):
    """The wrapper must not gate on is_fast_path_available, absent on 5.3+ until a mixer exists."""
    _model_mod, _iu, hk = env
    saved = sys.modules.get(mod_name)
    mod, Mixer = _lazy_flag_mixer_module(mod_name, cls_name, weight_attr, hk)
    try:
        assert "is_fast_path_available" not in mod.__dict__, "the 5.3+ shape"
        patch()
        assert Mixer.__dict__.get("_unsloth_slow_only", False) is True
        mixer = Mixer()
        assert mod.is_fast_path_available is False, "step 0 removed the kernels"
        assert mixer.forward() == "SLOW PATH"
    finally:
        if saved is None: sys.modules.pop(mod_name, None)
        else: sys.modules[mod_name] = saved


def test_the_mixer_is_wrapped_without_a_local_mamba_ssm_wheel(env):
    """Unregistering Hub kernels makes Zamba raise, so wrap before the local-wheel early return."""
    _model_mod, _iu, hk = env
    mod_name = "transformers.models.zamba.modeling_zamba"
    saved = sys.modules.get(mod_name)
    mod, Mixer = _lazy_flag_mixer_module(
        mod_name, "ZambaMambaMixer", "x_proj_weight", hk)
    try:
        _no_local_wheel()
        assert patch() is None
        assert Mixer().forward() == "SLOW PATH"
    finally:
        if saved is None: sys.modules.pop(mod_name, None)
        else: sys.modules[mod_name] = saved


def test_the_lazy_flag_wrapper_is_applied_once(env):
    _model_mod, _iu, hk = env
    mod_name = "transformers.models.zamba.modeling_zamba"
    saved = sys.modules.get(mod_name)
    _mod, Mixer = _lazy_flag_mixer_module(
        mod_name, "ZambaMambaMixer", "x_proj_weight", hk)
    try:
        patch()
        first = Mixer.forward
        patch()
        assert Mixer.forward is first, "must not stack on every phase"
    finally:
        if saved is None: sys.modules.pop(mod_name, None)
        else: sys.modules[mod_name] = saved


def test_the_config_flag_is_cleared_for_jamba_5_5(env):
    _model_mod, _iu, _hk = env
    mod_name = "transformers.models.jamba.modeling_jamba"
    saved = sys.modules.get(mod_name)
    mod = types.ModuleType(mod_name)

    class JambaMambaMixer:
        def __init__(self):
            self.config = types.SimpleNamespace(use_mamba_kernels = True)
        def forward(self, *args, **kwargs):
            return "FAST PATH" if self.config.use_mamba_kernels else "SLOW PATH"

    mod.JambaMambaMixer = JambaMambaMixer
    sys.modules[mod_name] = mod
    try:
        assert JambaMambaMixer().forward() == "FAST PATH"
        patch()
        mixer = JambaMambaMixer()
        assert mixer.forward() == "SLOW PATH"
        assert mixer.config.use_mamba_kernels is False
    finally:
        if saved is None: sys.modules.pop(mod_name, None)
        else: sys.modules[mod_name] = saved


def _fake_config_module(mod_name, cls_name):
    mod = types.ModuleType(mod_name)

    class Config:
        def __init__(self, use_mamba_kernels = True, **kwargs):
            self.use_mamba_kernels = use_mamba_kernels

    Config.__name__ = cls_name
    setattr(mod, cls_name, Config)
    sys.modules[mod_name] = mod
    return mod, Config


class _ConfigBoundMixer:
    def __init__(self, config):
        self.use_fast_kernels = config.use_mamba_kernels
    def forward(self, *args, **kwargs):
        if self.use_fast_kernels:
            raise ValueError("Fast Mamba kernels are not available.")
        return "SLOW PATH"


@pytest.mark.parametrize("cfg_mod_name, cls_name, modeling", [
    (CONFIG_MODS[0], "JambaConfig", "transformers.models.jamba.modeling_jamba"),
    (CONFIG_MODS[1], "ZambaConfig", "transformers.models.zamba.modeling_zamba"),
])
def test_the_config_flag_is_cleared_when_modeling_is_imported_later(
    env, cfg_mod_name, cls_name, modeling,
):
    """With trust_remote_code, modeling is imported after the patch, so clear the config flag."""
    saved = sys.modules.get(modeling)
    sys.modules.pop(modeling, None)
    _mod, Config = _fake_config_module(cfg_mod_name, cls_name)
    try:
        with pytest.raises(ValueError):
            _ConfigBoundMixer(Config()).forward()
        patch()
        assert Config().use_mamba_kernels is False
        assert Config(use_mamba_kernels = True).use_mamba_kernels is False, \
            "a checkpoint's config.json spells the flag out"
        assert _ConfigBoundMixer(Config()).forward() == "SLOW PATH"
        assert modeling not in sys.modules, "and without importing modeling"
    finally:
        if saved is None: sys.modules.pop(modeling, None)
        else: sys.modules[modeling] = saved


def test_the_config_wrapper_is_applied_once(env):
    _mod, Config = _fake_config_module(CONFIG_MODS[1], "ZambaConfig")
    patch()
    first = Config.__init__
    patch()
    assert Config.__init__ is first, "must not stack on every phase"
    assert Config().use_mamba_kernels is False


def test_the_config_step_leaves_no_attribute_on_the_config_class(env):
    """transformers 5 configs are strict dataclasses, so the marker goes on the wrapper function."""
    _mod, Config = _fake_config_module(CONFIG_MODS[1], "ZambaConfig")
    before = set(Config.__dict__)
    patch()
    assert set(Config.__dict__) == before, "no new class attribute"
    assert Config.__init__._unsloth_slow_only is True, "the marker rides the wrapper"


def test_the_config_step_does_not_walk_sys_modules(env):
    assert _SRC.count("for _name, _mod in list(sys.modules.items()):") == 1


def test_the_mixer_scan_does_not_walk_sys_modules(env):
    assert 'sys.modules.get(_name, None)' in _SRC
    assert _SRC.count("for _name, _mod in list(sys.modules.items()):") == 1


def test_alias_modules_are_not_probed_through_getattr():
    """transformers 5 alias modules raise ImportError from __getattr__."""
    assert '_mod.__dict__.get("is_fast_path_available", False)' in _SRC
    assert 'getattr(_mod, "is_fast_path_available", False)' not in _SRC


def test_ampere_keeps_fast_path(env, monkeypatch):
    model_mod, iu, _hk = env
    monkeypatch.setattr(torch, "cuda", _FakeCuda(capability = (8, 0)), raising = False)
    assert patch() is None
    assert model_mod.is_fast_path_available is True
    assert iu.is_mamba_ssm_available() is True


def test_hopper_keeps_fast_path(env, monkeypatch):
    model_mod, _, _hk = env
    monkeypatch.setattr(torch, "cuda", _FakeCuda(capability = (9, 0)), raising = False)
    assert patch() is None
    assert model_mod.is_fast_path_available is True


def test_rocm_is_untouched(env, monkeypatch):
    model_mod, iu, _hk = env
    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising = False)
    monkeypatch.setattr(torch, "__version__", str(torch.__version__).split("+")[0] + ("+rocm7.13.0" if "6.2.0" else "+cu130"))
    assert patch() is None
    assert model_mod.is_fast_path_available is True
    assert iu.is_mamba_ssm_available() is True


def test_no_cuda_is_untouched(env, monkeypatch):
    model_mod, _, _hk = env
    monkeypatch.setattr(torch, "cuda", _FakeCuda(available = False), raising = False)
    assert patch() is None
    assert model_mod.is_fast_path_available is True


def test_no_mamba_ssm_is_untouched(env):
    model_mod, iu, _hk = env
    _no_local_wheel()
    assert patch() is None
    assert model_mod.is_fast_path_available is True
    assert iu.is_mamba_ssm_available() is True


def test_pre_ampere_unregisters_the_hub_kernels(env):
    _model_mod, _iu, hk = env
    patch()
    for name in ("mamba-ssm", "falcon_mamba-ssm", "causal-conv1d"):
        assert name not in hk._HUB_KERNEL_MAPPING
        assert hk._KERNEL_MODULE_MAPPING[name] is None


def test_unrelated_hub_kernels_are_left_registered(env):
    _model_mod, _iu, hk = env
    patch()
    assert "deep-gemm" in hk._HUB_KERNEL_MAPPING


def test_hub_kernels_go_even_without_the_local_wheel(env):
    _model_mod, _iu, hk = env
    _no_local_wheel()
    assert patch() is None
    assert "mamba-ssm" not in hk._HUB_KERNEL_MAPPING


def test_ampere_keeps_the_hub_kernels(env, monkeypatch):
    _model_mod, _iu, hk = env
    monkeypatch.setattr(torch, "cuda", _FakeCuda(capability = (8, 0)), raising = False)
    assert patch() is None
    assert "mamba-ssm" in hk._HUB_KERNEL_MAPPING


def test_non_transformers_modules_are_left_alone(env):
    vllm = types.ModuleType("vllm.model_executor.layers.mamba")
    vllm.is_fast_path_available = True
    sys.modules["vllm.model_executor.layers.mamba"] = vllm
    try:
        patch()
        assert vllm.is_fast_path_available is True
    finally:
        sys.modules.pop("vllm.model_executor.layers.mamba", None)


@pytest.mark.parametrize("name", ["lfm2", "qwen3_next"])
def test_models_without_mamba_kernels_keep_their_fast_path(env, name):
    mod_name = f"transformers.models.{name}.modeling_{name}"
    mod = types.ModuleType(mod_name)
    mod.is_fast_path_available = True
    mod.causal_conv1d_fn = lambda *a, **k: None
    sys.modules[mod_name] = mod
    try:
        patch()
        assert mod.is_fast_path_available is True
        assert mod.causal_conv1d_fn is not None
    finally:
        sys.modules.pop(mod_name, None)


def test_registered_as_a_temporary_patch():
    assert "TEMPORARY_PATCHES.append(patch_mamba_ssm_pre_ampere_fallback)" in _SRC


@pytest.mark.parametrize("version", ["3.4.0", "3.4rc1", "3.5.1", "3.6.0", "3.10.0", "4.0.0+git1234"])
def test_t4_with_a_new_triton_keeps_fast_path(env, monkeypatch, capsys, version):
    model_mod, iu, hk = env
    _set_triton(monkeypatch, version)
    assert patch() is None
    assert model_mod.is_fast_path_available is True
    assert iu.is_mamba_ssm_available() is True
    assert capsys.readouterr().out == ""


def test_t4_fast_path_takes_mamba_ssm_from_the_local_package(env, monkeypatch):
    """Only the local package's autotune configs can be trimmed, so the Hub mamba-ssm goes."""
    _model_mod, _iu, hk = env
    _set_triton(monkeypatch, "3.6.0")
    assert patch() is None
    assert "mamba-ssm" not in hk._HUB_KERNEL_MAPPING
    assert hk._KERNEL_MODULE_MAPPING["mamba-ssm"] is None
    for name in ("falcon_mamba-ssm", "causal-conv1d", "deep-gemm"):
        assert name in hk._HUB_KERNEL_MAPPING


@pytest.mark.parametrize("version", ["3.2.0", "3.3.1", "3.3rc2", None])
def test_t4_with_an_old_or_missing_triton_falls_back(env, monkeypatch, capsys, version):
    model_mod, iu, _hk = env
    _set_triton(monkeypatch, version)
    patch()
    assert model_mod.is_fast_path_available is False
    assert iu.is_mamba_ssm_available() is False
    out = capsys.readouterr().out
    assert "Triton 3.4+" in out and "7.5" in out
    assert ("is missing" if version is None else version) in out


@pytest.mark.parametrize("capability", [(6, 1), (6, 0), (5, 2)])
def test_older_than_v100_falls_back_whatever_the_triton(env, monkeypatch, capsys, capability):
    model_mod, _iu, _hk = env
    monkeypatch.setattr(torch, "cuda", _FakeCuda(capability = capability), raising = False)
    _set_triton(monkeypatch, "3.6.0")
    patch()
    assert model_mod.is_fast_path_available is False
    assert "compute capability 7.0+" in capsys.readouterr().out


@pytest.mark.parametrize("version", ["3.4.0", "3.6.0"])
def test_v100_with_a_new_triton_keeps_fast_path_and_trims(env, monkeypatch, capsys, version):
    model_mod, iu, hk = env
    monkeypatch.setattr(torch, "cuda", _FakeCuda(capability = (7, 0)), raising = False)
    kernel, cheapest = _autotuned_mamba_module(monkeypatch)
    sys.modules["triton"].__version__ = version
    assert patch() is None
    assert model_mod.is_fast_path_available is True
    assert iu.is_mamba_ssm_available() is True
    assert "mamba-ssm" not in hk._HUB_KERNEL_MAPPING
    assert kernel.configs == [cheapest]
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("version", ["3.3.1", None])
def test_v100_with_an_old_or_missing_triton_falls_back(env, monkeypatch, capsys, version):
    model_mod, _iu, _hk = env
    monkeypatch.setattr(torch, "cuda", _FakeCuda(capability = (7, 0)), raising = False)
    _set_triton(monkeypatch, version)
    patch()
    assert model_mod.is_fast_path_available is False
    out = capsys.readouterr().out
    assert "Triton 3.4+" in out and "7.0" in out


def test_env_forces_the_fast_path_on(env, monkeypatch):
    model_mod, _iu, _hk = env
    monkeypatch.setenv("UNSLOTH_MAMBA_PRE_AMPERE_FAST", "1")
    assert patch() is None
    assert model_mod.is_fast_path_available is True


def test_env_forces_the_slow_path(env, monkeypatch, capsys):
    model_mod, _iu, _hk = env
    _set_triton(monkeypatch, "3.6.0")
    monkeypatch.setenv("UNSLOTH_MAMBA_PRE_AMPERE_FAST", "0")
    patch()
    assert model_mod.is_fast_path_available is False
    assert "UNSLOTH_MAMBA_PRE_AMPERE_FAST=0" in capsys.readouterr().out


def test_env_does_not_touch_ampere(env, monkeypatch):
    model_mod, _iu, _hk = env
    monkeypatch.setattr(torch, "cuda", _FakeCuda(capability = (8, 0)), raising = False)
    monkeypatch.setenv("UNSLOTH_MAMBA_PRE_AMPERE_FAST", "0")
    assert patch() is None
    assert model_mod.is_fast_path_available is True


def test_local_kernel_fallback_follows_the_same_rule():
    seg = None
    for node in ast.parse(_SRC).body:
        if isinstance(node, ast.FunctionDef) and node.name == "_local_kernel_fallback_allowed":
            seg = ast.get_source_segment(_SRC, node)
    assert seg is not None
    assert "_mamba_ssm_fast_path_blocker(" in seg and "(8, 0)" not in seg


# On sm_75 every autotune config compiles up front, so one per mamba_ssm kernel is kept.

class _FakeAutotuner:
    def __init__(self, configs):
        self.configs = list(configs)


def _config(stages, **blocks):
    return types.SimpleNamespace(num_stages = stages, kwargs = dict(blocks))


def _autotuned_mamba_module(monkeypatch, mod_name = "mamba_ssm.ops.triton.ssd_chunk_scan"):
    autotuner_mod = types.ModuleType("triton.runtime.autotuner")
    autotuner_mod.Autotuner = _FakeAutotuner
    triton_mod = types.ModuleType("triton")
    triton_mod.__version__ = "3.6.0"
    triton_mod.__path__ = []
    runtime_mod = types.ModuleType("triton.runtime")
    runtime_mod.__path__ = []
    runtime_mod.autotuner = autotuner_mod
    triton_mod.runtime = runtime_mod
    monkeypatch.setitem(sys.modules, "triton", triton_mod)
    monkeypatch.setitem(sys.modules, "triton.runtime", runtime_mod)
    monkeypatch.setitem(sys.modules, "triton.runtime.autotuner", autotuner_mod)
    cheapest = _config(2, BLOCK_SIZE_M = 32, BLOCK_SIZE_N = 64)
    kernel = _FakeAutotuner([
        _config(3, BLOCK_SIZE_M = 128, BLOCK_SIZE_N = 256),
        cheapest,
        _config(4, BLOCK_SIZE_M = 64, BLOCK_SIZE_N = 64),
    ])
    mod = types.ModuleType(mod_name)
    mod._chunk_scan_fwd_kernel = kernel
    monkeypatch.setitem(sys.modules, mod_name, mod)
    return kernel, cheapest


def test_t4_fast_path_keeps_one_autotune_config(env, monkeypatch):
    kernel, cheapest = _autotuned_mamba_module(monkeypatch)
    assert patch() is None
    assert kernel.configs == [cheapest]


def test_ampere_keeps_every_autotune_config(env, monkeypatch):
    monkeypatch.setattr(torch, "cuda", _FakeCuda(capability = (8, 0)), raising = False)
    kernel, _ = _autotuned_mamba_module(monkeypatch)
    patch()
    assert len(kernel.configs) == 3


def test_autotune_trim_leaves_other_packages_alone(env, monkeypatch):
    kernel, _ = _autotuned_mamba_module(monkeypatch, mod_name = "fla.ops.gated_delta_rule.chunk")
    patch()
    assert len(kernel.configs) == 3


def test_slow_path_does_not_trim(env, monkeypatch):
    kernel, _ = _autotuned_mamba_module(monkeypatch)
    monkeypatch.setenv("UNSLOTH_MAMBA_PRE_AMPERE_FAST", "0")
    patch()
    assert len(kernel.configs) == 3


def test_retrim_after_reload_on_the_t4_fast_path(env, monkeypatch):
    """fix_mamba_ssm_float32 reloads ssd_chunk_scan, which recreates every config."""
    kernel, cheapest = _autotuned_mamba_module(monkeypatch)
    assert _NS["_retrim_mamba_ssm_autotune"]() == 1
    assert kernel.configs == [cheapest]


@pytest.mark.parametrize("capability, forced", [((8, 0), None), ((7, 5), "0")])
def test_retrim_leaves_ampere_and_the_slow_path_alone(env, monkeypatch, capability, forced):
    monkeypatch.setattr(torch, "cuda", _FakeCuda(capability = capability), raising = False)
    if forced is not None:
        monkeypatch.setenv("UNSLOTH_MAMBA_PRE_AMPERE_FAST", forced)
    kernel, _ = _autotuned_mamba_module(monkeypatch)
    assert _NS["_retrim_mamba_ssm_autotune"]() == 0
    assert len(kernel.configs) == 3


def test_every_ssd_chunk_scan_reload_is_followed_by_a_retrim():
    for node in ast.parse(_SRC).body:
        if isinstance(node, ast.FunctionDef) and node.name == "fix_mamba_ssm_float32":
            seg = ast.get_source_segment(_SRC, node)
            break
    else:
        raise AssertionError("fix_mamba_ssm_float32 not found")
    lines = seg.splitlines()
    reloads = [i for i, l in enumerate(lines) if "importlib.reload(" in l]
    assert len(reloads) == 2
    for i in reloads:
        assert "_retrim_mamba_ssm_autotune()" in "\n".join(lines[i + 1:i + 4]), lines[i]


def test_a_late_local_mamba_ssm_import_is_trimmed_too():
    seg = None
    for node in ast.parse(_SRC).body:
        if isinstance(node, ast.FunctionDef) and node.name == "patch_lazy_load_kernel_local_packages":
            seg = ast.get_source_segment(_SRC, node)
    assert seg is not None
    local = seg[seg.index("def _import_local"):seg.index("def lazy_load_kernel")]
    assert "_retrim_mamba_ssm_autotune()" in local


def test_an_already_resolved_hub_kernel_is_trimmed_too(env, monkeypatch):
    _model_mod, _iu, hk = env
    local_kernel, local_cheapest = _autotuned_mamba_module(monkeypatch)
    hub_name = "kernels_hub_mamba_ssm_abc123"
    hub_pkg = types.ModuleType(hub_name)
    hk._KERNEL_MODULE_MAPPING["mamba-ssm"] = hub_pkg
    monkeypatch.setitem(sys.modules, hub_name, hub_pkg)
    hub_kernel, hub_cheapest = _autotuned_mamba_module(monkeypatch, mod_name = f"{hub_name}.ops.triton.ssd_chunk_scan")
    assert patch() is None
    assert local_kernel.configs == [local_cheapest]
    assert hub_kernel.configs == [hub_cheapest]
    assert hk._KERNEL_MODULE_MAPPING["mamba-ssm"] is None


def test_a_t4_beside_an_ampere_gpu_decides_the_fast_path(env, monkeypatch, capsys):
    model_mod, _iu, _hk = env
    monkeypatch.setattr(torch, "cuda", _FakeCuda(capability = (8, 0), others = [(7, 5)]), raising = False)
    _set_triton(monkeypatch, "3.3.1")
    patch()
    assert model_mod.is_fast_path_available is False
    assert "compute capability 7.5" in capsys.readouterr().out


def test_two_ampere_gpus_keep_the_fast_path(env, monkeypatch):
    model_mod, _iu, _hk = env
    monkeypatch.setattr(torch, "cuda", _FakeCuda(capability = (8, 0), others = [(9, 0)]), raising = False)
    _set_triton(monkeypatch, "3.3.1")
    assert patch() is None
    assert model_mod.is_fast_path_available is True


# Keep last: it checks what the `env` fixture left behind after teardown.
def test_the_fixture_leaves_no_stub_bound_on_transformers_utils():
    utils_mod = sys.modules.get("transformers.utils")
    if utils_mod is None or getattr(utils_mod, "__file__", None) is None:
        pytest.skip("real transformers.utils was never imported in this session")
    import importlib
    real = importlib.import_module("transformers.utils.import_utils")
    assert getattr(utils_mod, "import_utils", real) is real
    import transformers.utils.import_utils as reimported
    assert reimported is real


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def _set_specs(monkeypatch, present):
    import importlib.util
    real = importlib.util.find_spec
    def find_spec(name, *a, **k):
        if name in ("mamba_ssm", "causal_conv1d", "kernels"):
            return object() if name in present else None
        return real(name, *a, **k)
    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


@pytest.mark.parametrize("present", [(), ("mamba_ssm",), ("causal_conv1d",)])
@pytest.mark.parametrize("cfg_mod_name, cls_name", [
    (CONFIG_MODS[0], "JambaConfig"), (CONFIG_MODS[1], "ZambaConfig"),
])
@pytest.mark.parametrize("capability", [(8, 0), (9, 0), (10, 0), (7, 5)])
def test_missing_kernels_take_the_slow_path_on_any_gpu(
    env, monkeypatch, present, cfg_mod_name, cls_name, capability,
):
    monkeypatch.setattr(torch, "cuda", _FakeCuda(capability = capability), raising = False)
    _set_triton(monkeypatch, "3.5.1")
    _set_specs(monkeypatch, present)
    _mod, Config = _fake_config_module(cfg_mod_name, cls_name)
    with pytest.raises(ValueError):
        _ConfigBoundMixer(Config()).forward()
    missing_patch()
    assert Config(use_mamba_kernels = True).use_mamba_kernels is False
    assert _ConfigBoundMixer(Config()).forward() == "SLOW PATH"


@pytest.mark.parametrize("hip", [None, "6.4"])
def test_missing_kernels_take_the_slow_path_without_cuda_or_on_rocm(env, monkeypatch, hip):
    monkeypatch.setattr(torch, "cuda", _FakeCuda(available = hip is not None), raising = False)
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(torch, "__version__", str(torch.__version__).split("+")[0] + ("+rocm7.13.0" if hip else "+cu130"))
    _set_specs(monkeypatch, ())
    _mod, Config = _fake_config_module(CONFIG_MODS[0], "JambaConfig")
    missing_patch()
    assert Config().use_mamba_kernels is False


def test_installed_kernels_keep_the_fast_path(env, monkeypatch):
    _set_specs(monkeypatch, ("mamba_ssm", "causal_conv1d"))
    _mod, Config = _fake_config_module(CONFIG_MODS[0], "JambaConfig")
    before = Config.__init__
    missing_patch()
    assert Config.__init__ is before
    assert Config().use_mamba_kernels is True


@pytest.mark.parametrize("available", [True, False])
def test_hub_kernels_on_5_2_to_5_10_follow_kernels_available(env, monkeypatch, available):
    _set_specs(monkeypatch, ("kernels",))
    env[2]._kernels_available = available
    _mod, Config = _fake_config_module(CONFIG_MODS[1], "ZambaConfig")
    missing_patch()
    assert Config().use_mamba_kernels is available


@pytest.mark.parametrize("compatible, enabled, fast", [
    (True, True, True), (False, True, False), (True, False, False),
])
def test_hub_kernels_on_5_14_follow_its_loader_gate(env, monkeypatch, compatible, enabled, fast):
    _set_specs(monkeypatch, ("kernels",))
    env[2].is_kernels_available = lambda: compatible
    env[2]._kernels_enabled = enabled
    _mod, Config = _fake_config_module(CONFIG_MODS[1], "ZambaConfig")
    missing_patch()
    assert Config().use_mamba_kernels is fast


def test_no_mamba_hub_entry_still_falls_back(env, monkeypatch):
    _set_specs(monkeypatch, ("kernels",))
    env[2]._kernels_available = True
    env[2]._HUB_KERNEL_MAPPING.pop("mamba-ssm")
    _mod, Config = _fake_config_module(CONFIG_MODS[0], "JambaConfig")
    missing_patch()
    assert Config().use_mamba_kernels is False


def test_unknown_spec_keeps_upstream_behaviour(env, monkeypatch):
    import importlib.util
    def find_spec(name, *a, **k):
        raise ValueError(f"{name}.__spec__ is None")
    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    _mod, Config = _fake_config_module(CONFIG_MODS[0], "JambaConfig")
    missing_patch()
    assert Config().use_mamba_kernels is True


def test_missing_kernels_wrapper_is_applied_once(env, monkeypatch):
    _set_specs(monkeypatch, ())
    _mod, Config = _fake_config_module(CONFIG_MODS[1], "ZambaConfig")
    missing_patch()
    first = Config.__init__
    missing_patch()
    patch()
    assert Config.__init__ is first


def test_missing_kernels_fallback_is_registered():
    assert "TEMPORARY_PATCHES.append(patch_mamba_kernels_missing_fallback)" in _SRC


def _scan_args():
    return torch.ones(1, 4, 2, 4), torch.full((1, 4, 2), 0.1), -torch.ones(2), torch.ones(1, 4, 1, 2)


def test_the_forced_reference_refuses_packed_calls(monkeypatch):
    hk = pytest.importorskip("transformers.integrations.hub_kernels")
    if getattr(hk, "use_kernel_func_from_hub_with_fallback", None) is None:
        pytest.skip("transformers < 5.15 has no use_kernel_func_from_hub_with_fallback")
    integrations = sys.modules["transformers.integrations"]
    monkeypatch.setattr(hk, "use_kernel_func_from_hub_with_fallback", hk.use_kernel_func_from_hub_with_fallback)
    monkeypatch.setattr(integrations, "use_kernel_func_from_hub_with_fallback", hk.use_kernel_func_from_hub_with_fallback)
    monkeypatch.setitem(sys.modules, "mamba_ssm", None)

    def kernel(*args, **kwargs):
        raise AssertionError("the mamba_ssm kernel must not run")
    kernel.__module__ = "mamba_ssm.ops.triton.ssd_combined"
    def reference(x, *args, **kwargs):
        return x.cumsum(1)
    def bind(fn):
        @functools.wraps(reference)
        def bound(*args, **kwargs):
            return fn(*args, **kwargs)
        return bound
    early = types.ModuleType("transformers.models.unsloth_test_mamba.modeling_unsloth_test_mamba")
    early.mamba2_chunk_scan = bind(kernel)
    monkeypatch.setitem(sys.modules, early.__name__, early)

    _NS["_bind_mamba_ssm_to_torch_reference"]()

    @hk.use_kernel_func_from_hub_with_fallback("mamba_chunk_scan_combined", "mamba_ssm")
    def later(x, *args, **kwargs):
        return x.cumsum(1)

    q, dt, A, B = _scan_args()
    packed = {"seq_idx": torch.tensor([[0, 0, 1, 1]], dtype = torch.int32)}
    for fn in (later, early.mamba2_chunk_scan):
        assert torch.equal(fn(q, dt, A, B, B, chunk_size = 2), q.cumsum(1))
        with pytest.raises(ValueError, match = "packed sequences"):
            fn(q, dt, A, B, B, chunk_size = 2, **packed)
        with pytest.raises(ValueError, match = "packed sequences"):
            fn(q, dt, A, B, B, chunk_size = 2, cu_seqlens = torch.tensor([0, 2, 4]))
