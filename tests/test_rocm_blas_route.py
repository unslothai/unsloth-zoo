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

"""UNSLOTH_ROCM_PREFER_ROCBLAS is honoured both ways; hipBLASLt is the training default on gfx1151 Linux 16-bit LoRA
with HIP >= 7.13 only."""

import ast
import importlib.util
import pathlib
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("_rocm_blas_under_test", ROOT / "unsloth_zoo" / "rocm_blas.py")
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)


@pytest.mark.parametrize("value, want", [
    (None, None), ("1", True), ("on", True), (" TRUE ", True), ("0", False), ("off", False), ("No", False), ("maybe", None),
])
def test_flag_parsing(value, want):
    env = {} if value is None else {"UNSLOTH_ROCM_PREFER_ROCBLAS": value}
    assert rb.prefer_rocblas_flag(env) is want


@pytest.mark.parametrize("env, imp, train", [
    ({}, "rocblas", "hipblaslt"),
    ({"UNSLOTH_ROCM_PREFER_ROCBLAS": "1"}, "rocblas", None),
    ({"UNSLOTH_ROCM_PREFER_ROCBLAS": "0"}, "hipblaslt", "hipblaslt"),
    ({"TORCH_BLAS_PREFER_HIPBLASLT": "0"}, None, None),
    ({"TORCH_BLAS_PREFER_HIPBLASLT": "1"}, None, None),
    ({"TORCH_BLAS_PREFER_CUBLASLT": "1", "UNSLOTH_ROCM_PREFER_ROCBLAS": "1"}, None, None),
])
def test_gfx1151_both_ways(env, imp, train):
    assert rb.import_backend("gfx1151", env) == imp
    assert rb.training_backend("gfx1151", env, hip_version = "7.13.99004", platform = "linux") == train


@pytest.mark.parametrize("hip, want", [
    ("7.13.99004", "hipblaslt"), ("7.14.0", "hipblaslt"), ("8.0", "hipblaslt"),
    ("7.12.60000", None), ("6.4.1", None), (None, None), ("garbage", None),
])
def test_gfx1151_default_needs_measured_rocm(hip, want):
    assert rb.training_backend("gfx1151", {}, hip_version = hip, platform = "linux") == want
    # An explicit =0 is honoured on any ROCm.
    assert rb.training_backend("gfx1151", {"UNSLOTH_ROCM_PREFER_ROCBLAS": "0"}, hip_version = hip, platform = "linux") == "hipblaslt"


@pytest.mark.parametrize("kw", [{"platform": "win32"}, {"full_finetuning": True}, {"quantized": True}])
def test_gfx1151_default_scope(kw):
    base = dict(hip_version = "7.13.99004", platform = "linux")
    assert rb.training_backend("gfx1151", {}, **{**base, **kw}) is None
    assert rb.training_backend("gfx1151", {"UNSLOTH_ROCM_PREFER_ROCBLAS": "0"}, **{**base, **kw}) == "hipblaslt"


def test_import_setdefaults_are_not_a_user_pin():
    # The import block writes TORCH_BLAS_PREFER_HIPBLASLT=0 itself; training reads the pin state recorded before that.
    env = {"TORCH_BLAS_PREFER_HIPBLASLT": "0", "TORCH_BLAS_PREFER_CUBLASLT": "0", "DISABLE_ADDMM_HIP_LT": "1"}
    kw = dict(hip_version = "7.13.99004", platform = "linux")
    assert rb.training_backend("gfx1151", env, user_pinned = False, **kw) == "hipblaslt"
    assert rb.training_backend("gfx1151", env, user_pinned = True, **kw) is None


@pytest.mark.parametrize("arch", sorted(rb.RDNA_ARCHES - rb.HIPBLASLT_TRAINING_ARCHES))
def test_other_rdna_keep_rocblas_unless_asked(arch):
    assert rb.import_backend(arch, {}) == "rocblas"
    assert rb.training_backend(arch, {}) is None
    assert rb.training_backend(arch, {"UNSLOTH_ROCM_PREFER_ROCBLAS": "0"}) == "hipblaslt"
    assert rb.training_backend(arch, {"UNSLOTH_ROCM_PREFER_ROCBLAS": "1"}) is None


@pytest.mark.parametrize("arch", ["gfx90a", "gfx942", "gfx950", "", "sm_90"])
def test_cdna_and_non_rocm_untouched(arch):
    for env in ({}, {"UNSLOTH_ROCM_PREFER_ROCBLAS": "0"}, {"UNSLOTH_ROCM_PREFER_ROCBLAS": "1"}):
        assert rb.import_backend(arch, env) is None
        assert rb.training_backend(arch, env) is None


class _Pref:
    """preferred_blas_library stand-in: records sets, reads back the last one (or ignores sets, like Windows)."""

    def __init__(self, sticky = True):
        self.calls, self.sticky, self.value = [], sticky, "cublas"

    def __call__(self, backend = None):
        if backend is not None:
            self.calls.append(backend)
            if self.sticky:
                self.value = backend
        return "_BlasBackend." + ("Cublaslt" if self.value == "cublaslt" else "Cublas")


def _fake_torch(arch, hip = "7.13.99004", version = "2.11.0+rocm7.13.0", sticky = True):
    pref = _Pref(sticky)
    calls = pref.calls
    archs = (arch,) if isinstance(arch, str) else tuple(arch)
    torch = types.SimpleNamespace(
        __version__ = version,
        version = types.SimpleNamespace(hip = hip),
        cuda = types.SimpleNamespace(
            device_count = lambda: len(archs),
            get_device_properties = lambda i: types.SimpleNamespace(gcnArchName = archs[i] + ":sramecc-:xnack-"),
        ),
        backends = types.SimpleNamespace(cuda = types.SimpleNamespace(preferred_blas_library = pref)),
    )
    return torch, calls


@pytest.mark.parametrize("env, arch, want", [
    ({}, "gfx1151", ["cublaslt"]),
    ({"UNSLOTH_ROCM_PREFER_ROCBLAS": "1"}, "gfx1151", []),
    ({"UNSLOTH_ROCM_PREFER_ROCBLAS": "0"}, "gfx1100", ["cublaslt"]),
    ({}, "gfx1100", []),
    ({}, "gfx942", []),
    ({"TORCH_BLAS_PREFER_HIPBLASLT": "0"}, "gfx1151", []),
])
def test_apply_training_calls_setter(monkeypatch, env, arch, want):
    monkeypatch.setattr(rb.sys, "platform", "linux")
    for k in ("UNSLOTH_ROCM_PREFER_ROCBLAS", "TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT"):
        monkeypatch.delenv(k, raising = False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(rb, "ROCM_BLAS_STATE", {})
    torch, calls = _fake_torch(arch)
    rb.apply_training_blas_backend(torch)
    assert calls == want


def test_apply_training_after_import_setdefaults(monkeypatch):
    monkeypatch.setattr(rb.sys, "platform", "linux")
    # What the import block leaves behind on gfx1151 with no user setting: env pins it wrote, user_pinned False.
    for k in ("UNSLOTH_ROCM_PREFER_ROCBLAS",):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setenv("TORCH_BLAS_PREFER_HIPBLASLT", "0")
    monkeypatch.setenv("TORCH_BLAS_PREFER_CUBLASLT", "0")
    monkeypatch.setattr(rb, "ROCM_BLAS_STATE", {"arch": "gfx1151", "user_pinned": False, "import": "rocblas"})
    torch, calls = _fake_torch("gfx1151")
    assert rb.apply_training_blas_backend(torch) == "hipblaslt" and calls == ["cublaslt"]
    monkeypatch.setattr(rb, "ROCM_BLAS_STATE", {"arch": "gfx1151", "user_pinned": True, "import": None})
    torch, calls = _fake_torch("gfx1151")
    assert rb.apply_training_blas_backend(torch) is None and calls == []


def test_apply_training_noop_on_cuda(monkeypatch):
    monkeypatch.delenv("UNSLOTH_ROCM_PREFER_ROCBLAS", raising = False)
    monkeypatch.setattr(rb, "ROCM_BLAS_STATE", {})
    torch, calls = _fake_torch("gfx1151", hip = None, version = "2.11.0+cu130")
    assert rb.apply_training_blas_backend(torch) is None and calls == []


def test_init_and_training_utils_are_wired():
    init = (ROOT / "unsloth_zoo" / "__init__.py").read_text(encoding = "utf-8")
    ast.parse(init)
    assert "_rocm_blas.import_backend(" in init
    # The pin state is recorded before the block's own setdefaults.
    assert init.index('ROCM_BLAS_STATE["user_pinned"]') < init.index('os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")')
    # The old kill switch skipped the whole block, so =0 could not select hipBLASLt.
    assert '"UNSLOTH_ROCM_PREFER_ROCBLAS", "1"' not in init
    tu = (ROOT / "unsloth_zoo" / "training_utils.py").read_text(encoding = "utf-8")
    fn = next(n for n in ast.walk(ast.parse(tu)) if isinstance(n, ast.FunctionDef) and n.name == "prepare_model_for_training")
    assert "apply_training_blas_backend" in ast.unparse(fn)


def test_apply_training_skips_full_finetune_and_quantized(monkeypatch):
    monkeypatch.setattr(rb.sys, "platform", "linux")
    monkeypatch.delenv("UNSLOTH_ROCM_PREFER_ROCBLAS", raising = False)
    for k in ("TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT"):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(rb, "ROCM_BLAS_STATE", {})
    torch, calls = _fake_torch("gfx1151")
    assert rb.apply_training_blas_backend(torch, full_finetuning = True) is None
    q = types.SimpleNamespace(is_loaded_in_4bit = True, config = types.SimpleNamespace())
    assert rb.apply_training_blas_backend(torch, model = q) is None
    assert calls == []
    plain = types.SimpleNamespace(config = types.SimpleNamespace(quantization_config = None))
    assert rb.apply_training_blas_backend(torch, model = plain) == "hipblaslt" and calls == ["cublaslt"]


def test_setter_ignored_is_not_applied_and_warns(monkeypatch):
    # Windows ROCm torch: the setter returns without changing preferred_blas_library().
    monkeypatch.setattr(rb.sys, "platform", "linux")
    monkeypatch.setenv("UNSLOTH_ROCM_PREFER_ROCBLAS", "0")
    monkeypatch.setattr(rb, "ROCM_BLAS_STATE", {"arch": "gfx1151", "user_pinned": False})
    torch, calls = _fake_torch("gfx1151", sticky = False)
    with pytest.warns(UserWarning, match = "TORCH_BLAS_PREFER_HIPBLASLT=1"):
        assert rb.apply_training_blas_backend(torch) is None
    assert calls == ["cublaslt"] and rb.ROCM_BLAS_STATE["applied"] is False


def test_out_of_scope_training_restores_rocblas_after_default_switch(monkeypatch):
    monkeypatch.setattr(rb.sys, "platform", "linux")
    for k in ("UNSLOTH_ROCM_PREFER_ROCBLAS", "TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT"):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(rb, "ROCM_BLAS_STATE", {"arch": "gfx1151", "user_pinned": False, "import": "rocblas"})
    torch, calls = _fake_torch("gfx1151")
    pref = torch.backends.cuda.preferred_blas_library
    assert rb.apply_training_blas_backend(torch) == "hipblaslt"
    assert rb.apply_training_blas_backend(torch, full_finetuning = True) is None
    assert calls == ["cublaslt", "cublas"] and pref().endswith("Cublas")
    # Nothing left to undo: a second out-of-scope call does not touch the backend.
    assert rb.apply_training_blas_backend(torch, full_finetuning = True) is None and len(calls) == 2


def test_explicit_hipblaslt_is_not_undone_by_out_of_scope_training(monkeypatch):
    monkeypatch.setattr(rb.sys, "platform", "linux")
    monkeypatch.setenv("UNSLOTH_ROCM_PREFER_ROCBLAS", "0")
    monkeypatch.setattr(rb, "ROCM_BLAS_STATE", {"arch": "gfx1151", "user_pinned": False, "import": "hipblaslt"})
    torch, calls = _fake_torch("gfx1151")
    assert rb.apply_training_blas_backend(torch) == "hipblaslt"
    assert rb.apply_training_blas_backend(torch, full_finetuning = True) == "hipblaslt"
    assert "cublas" not in calls


def test_sdk_wheel_without_version_hip_is_rocm(monkeypatch):
    # A ROCm build that leaves torch.version.hip unset still carries the +rocm tag: a bare hip read missed it.
    monkeypatch.setattr(rb.sys, "platform", "linux")
    for k in ("UNSLOTH_ROCM_PREFER_ROCBLAS", "TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT"):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(rb, "ROCM_BLAS_STATE", {})
    torch, calls = _fake_torch("gfx1151", hip = None, version = "2.11.0+rocm7.13.0")
    assert rb.rocm_arch(torch) == "gfx1151"
    assert rb.apply_training_blas_backend(torch) == "hipblaslt" and calls == ["cublaslt"]


@pytest.mark.parametrize("archs, arch, imp, train", [
    (("gfx1151", "gfx1151"), "gfx1151", "rocblas", "hipblaslt"),
    # iGPU first, unmeasured dGPU second (or the reverse): rocBLAS for both, no hipBLASLt training default.
    (("gfx1151", "gfx1100"), "gfx1100", "rocblas", None),
    (("gfx1100", "gfx1151"), "gfx1100", "rocblas", None),
    # Any non-RDNA device: leave torch's choice alone.
    (("gfx1151", "gfx942"), "", None, None),
    (("gfx942", "gfx1151"), "", None, None),
    # The graphics of an older Ryzen does not count beside a Radeon card.
    (("gfx1201", "gfx90c"), "gfx1201", "rocblas", None),
    (("gfx90c", "gfx1151"), "gfx1151", "rocblas", "hipblaslt"),
    (("gfx90c",), "gfx90c", None, None),
])
def test_mixed_arch_host_decides_for_every_device(monkeypatch, archs, arch, imp, train):
    monkeypatch.setattr(rb.sys, "platform", "linux")
    for k in ("UNSLOTH_ROCM_PREFER_ROCBLAS", "TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT"):
        monkeypatch.delenv(k, raising = False)
    torch, calls = _fake_torch(archs)
    assert rb.rocm_arch(torch) == arch
    assert rb.import_backend(arch) == imp
    monkeypatch.setattr(rb, "ROCM_BLAS_STATE", {})
    assert rb.apply_training_blas_backend(torch) == train


@pytest.mark.parametrize("second, cards, train", [
    ("gfx1036", (0,), "hipblaslt"),   # the second card is only visible
    ("gfx1036", (0,) * 32, "hipblaslt"),
    ("gfx1036", (1,), None),
    ("gfx1036", (0, 1), None),
    ("gfx1036", (), None),            # nothing on a card yet: every visible card counts
    ("gfx90c", (0,), "hipblaslt"),
    ("gfx90c", (0, 1), None),         # layers on the Ryzen graphics: it counts
])
def test_the_cards_of_the_model_decide_for_training(monkeypatch, second, cards, train):
    monkeypatch.setattr(rb.sys, "platform", "linux")
    for k in ("UNSLOTH_ROCM_PREFER_ROCBLAS", "TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT"):
        monkeypatch.delenv(k, raising = False)
    torch, calls = _fake_torch(("gfx1151", second))
    monkeypatch.setattr(rb, "ROCM_BLAS_STATE", {"arch": rb.rocm_arch(torch), "user_pinned": False})
    weights = [types.SimpleNamespace(device = types.SimpleNamespace(type = kind, index = index))
               for kind, index in [("cpu", None), *(("cuda", i) for i in cards)]]
    model = types.SimpleNamespace(parameters = lambda: iter(weights))
    assert rb.apply_training_blas_backend(torch, model = model) == train
    assert calls == (["cublaslt"] if train else [])


def test_a_later_model_does_not_reuse_the_cards_of_the_first(monkeypatch):
    monkeypatch.setattr(rb.sys, "platform", "linux")
    for k in ("UNSLOTH_ROCM_PREFER_ROCBLAS", "TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT"):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(rb, "ROCM_BLAS_STATE", {})
    torch, calls = _fake_torch(("gfx1151", "gfx1036"))
    weight = types.SimpleNamespace(device = types.SimpleNamespace(type = "cuda", index = 0))
    first = types.SimpleNamespace(parameters = lambda: iter([weight]))
    assert rb.apply_training_blas_backend(torch, model = first) == "hipblaslt"
    assert rb.apply_training_blas_backend(torch) is None
    assert calls == ["cublaslt", "cublas"]


def _gfx1151(monkeypatch, wired = True):
    monkeypatch.setattr(rb.sys, "platform", "linux")
    for k in ("UNSLOTH_ROCM_PREFER_ROCBLAS", "TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT"):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(rb, "ROCM_BLAS_STATE", {})
    monkeypatch.setattr(rb.generation_blas, "wired", wired)
    torch, calls = _fake_torch("gfx1151")
    monkeypatch.setitem(rb.sys.modules, "torch", torch)
    return torch, calls


@pytest.mark.parametrize("wired", [False, True])
def test_quantized_training_switches_only_when_generation_is_scoped(monkeypatch, wired):
    torch, calls = _gfx1151(monkeypatch, wired)
    q = types.SimpleNamespace(is_loaded_in_4bit = True, config = types.SimpleNamespace())
    assert rb.apply_training_blas_backend(torch, model = q) == ("hipblaslt" if wired else None)
    assert calls == (["cublaslt"] if wired else [])


def test_generation_runs_on_rocblas_and_training_gets_hipblaslt_back(monkeypatch):
    torch, calls = _gfx1151(monkeypatch)
    pref = torch.backends.cuda.preferred_blas_library
    with rb.generation_blas():
        assert calls == []  # nothing was switched for training: nothing to do
    rb.apply_training_blas_backend(torch)
    with rb.generation_blas():
        assert calls == ["cublaslt"]  # a 16-bit model generates on the library it trains on
    q = types.SimpleNamespace(is_loaded_in_4bit = True, config = types.SimpleNamespace())
    rb.apply_training_blas_backend(torch, model = q)
    with rb.generation_blas():
        with rb.generation_blas():
            assert pref().endswith("Cublas")
        assert pref().endswith("Cublas")  # the inner scope does not end the outer one
    assert pref().endswith("Cublaslt")
    with pytest.raises(ValueError), rb.generation_blas():
        raise ValueError
    assert pref().endswith("Cublaslt")
    assert calls == ["cublaslt", "cublaslt", "cublas", "cublaslt", "cublas", "cublaslt"]


def test_generation_leaves_an_explicit_choice_alone(monkeypatch):
    torch, calls = _gfx1151(monkeypatch)
    monkeypatch.setenv("UNSLOTH_ROCM_PREFER_ROCBLAS", "0")
    q = types.SimpleNamespace(is_loaded_in_4bit = True, config = types.SimpleNamespace())
    rb.apply_training_blas_backend(torch, model = q)
    with rb.generation_blas():
        pass
    assert calls == ["cublaslt"]
