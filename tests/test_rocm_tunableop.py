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

"""UNSLOTH_ROCM_TUNABLEOP: off by default, a no-op without ROCm torch >= 2.15 or with a user PYTORCH_TUNABLEOP_* pin;
when on, step 1 is tuned and step 2 onwards runs on the table plus wildcard twins of the token dimension."""

import ast
import importlib.util
import pathlib
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("_rocm_tunableop_under_test", ROOT / "unsloth_zoo" / "rocm_tunableop.py")
rt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rt)

V = "GemmTunableOp_BFloat16_TN"


def test_wildcard_rows_token_dim_only():
    rows = [
        (V, "tn_2048_4000_1024_ld_1024_1024_2048", "Gemm_Hipblaslt_850", "1.08"),   # forward: N = tokens
        ("GemmTunableOp_BFloat16_NT", "nt_1024_2048_4000_ld_1024_2048_1024", "Gemm_Rocblas_-11", "0.9"),  # dW: K
        (V, "tn_16_4000_1024_ld_1024_1024_16", "Default", "0.01"),
        (V, "tn_4000_4000_16_ld_16_16_4000", "Gemm_Hipblaslt_1", "0.1"),     # two dims equal: ambiguous, skipped
        (V, "tn_2048_3000_1024_ld_1024_1024_2048", "Gemm_Hipblaslt_2", "0.5"),  # another length: no twin
        ("GemmStridedBatchedTunableOp_BFloat16_TN", "tn_64_4000_64_ld_64_64_64_B_8", "Gemm_Hipblaslt_3", "0.1"),
        (V, "tn_2048_*_1024_ld_1024_1024_2048", "Gemm_Hipblaslt_850", "1.08"),  # twin already present
    ]
    out = rt.wildcard_rows(rows, 4000)
    assert [r[1] for r in out] == ["nt_1024_2048_*_ld_1024_2048_1024", "tn_16_*_1024_ld_1024_1024_16"]
    assert out[0][2:] == ("Gemm_Rocblas_-11", "0.9")
    assert rt.wildcard_rows(rows[:1], 4000 + 1) == []


def test_table_text_round_trip_format():
    text = rt.table_text([("PT_VERSION", "2.15.0"), ("ROCM_VERSION", "7.14")], [(V, "tn_1_*_2_ld_2_2_1", "Default", "0.1")])
    assert text == "Validator,PT_VERSION,2.15.0\nValidator,ROCM_VERSION,7.14\n" + f"{V},tn_1_*_2_ld_2_2_1,Default,0.1\n"


class FakeTunable:
    def __init__(self, results = (), readable = True):
        self.calls = []
        self.results = list(results)
        self.readable = readable

    def __getattr__(self, name):
        if name in rt._API:
            return lambda *a, **k: self._call(name, a)
        raise AttributeError(name)

    def _call(self, name, a):
        self.calls.append((name, a))
        if name == "get_results":
            return tuple(self.results)
        if name == "get_validators":
            return (("PT_VERSION", "2.15.0"),)
        if name == "read_file":
            return self.readable
        return True


def fake_torch(hip = "7.14.60850", tunable = None, version = "2.15.0+rocm7.14"):
    t = types.SimpleNamespace(__version__ = version, version = types.SimpleNamespace(hip = hip))
    t.cuda = types.SimpleNamespace(tunable = tunable if tunable is not None else FakeTunable())
    return t


class FakeModel:
    def __init__(self):
        self.hooks = []

    def register_forward_pre_hook(self, fn, with_kwargs = False):
        assert with_kwargs
        self.hooks.append(fn)
        model = self
        return types.SimpleNamespace(remove = lambda: model.hooks.remove(fn))

    def __call__(self, **kwargs):
        for fn in list(self.hooks):
            fn(self, (), kwargs)


class Ids:
    def __init__(self, *shape):
        self.shape = shape

    def dim(self):
        return len(self.shape)

    def numel(self):
        n = 1
        for s in self.shape:
            n *= s
        return n


@pytest.mark.parametrize("env", [{}, {"UNSLOTH_ROCM_TUNABLEOP": "0"}, {"UNSLOTH_ROCM_TUNABLEOP": "maybe"}])
def test_off_by_default_is_a_no_op(env, tmp_path):
    torch = fake_torch()
    env = dict(env, UNSLOTH_ROCM_TUNABLEOP_FILE = str(tmp_path / "t.csv"))
    model = FakeModel()
    assert rt.install_tunableop(torch, model, env) is None
    assert torch.cuda.tunable.calls == [] and model.hooks == []


@pytest.mark.parametrize("torch_factory", [
    lambda: fake_torch(hip = None, version = "2.15.0+cu132"),               # CUDA torch
    lambda: types.SimpleNamespace(__version__ = "2.14.1+rocm7.13", version = types.SimpleNamespace(hip = "7.13"),
                                  cuda = types.SimpleNamespace(tunable = types.SimpleNamespace(enable = lambda *a: None))),
])
def test_needs_rocm_torch_with_wildcard_api(torch_factory, monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_ROCM_TUNABLEOP_FILE", str(tmp_path / "t.csv"))
    torch = torch_factory()
    assert rt.available(torch) is False
    assert rt.install_tunableop(torch, FakeModel(), {"UNSLOTH_ROCM_TUNABLEOP": "1"}) is None


def test_user_tunableop_env_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_ROCM_TUNABLEOP_FILE", str(tmp_path / "t.csv"))
    torch = fake_torch()
    env = {"UNSLOTH_ROCM_TUNABLEOP": "1", "PYTORCH_TUNABLEOP_ENABLED": "1"}
    assert rt.install_tunableop(torch, FakeModel(), env) is None
    assert torch.cuda.tunable.calls == []


def test_tune_first_step_then_wildcard(tmp_path, monkeypatch):
    path = tmp_path / "sub" / "table.csv"
    monkeypatch.setenv("UNSLOTH_ROCM_TUNABLEOP_FILE", str(path))
    tun = FakeTunable([(V, "tn_2048_4000_1024_ld_1024_1024_2048", "Gemm_Hipblaslt_850", "1.08")])
    torch = fake_torch(tunable = tun)
    model = FakeModel()
    assert rt.install_tunableop(torch, model, {"UNSLOTH_ROCM_TUNABLEOP": "1", "UNSLOTH_ROCM_TUNABLEOP_FILE": str(path)}) == str(path)
    names = [c[0] for c in tun.calls]
    assert names[:2] == ["set_filename", "enable"] and "read_file" not in names  # no table yet
    assert ("tuning_enable", (True,)) in tun.calls and ("set_max_tuning_duration", (rt.MAX_TUNING_MS,)) in tun.calls
    assert _tuning_file(tun) == str(path) + ".partial"
    model(input_ids = Ids(2, 2000))          # step 1: tuned, nothing switched yet
    assert ("wildcard_fallback_enable", (True,)) not in tun.calls
    model(input_ids = Ids(1, 3333))          # step 2: table written, tuning off, wildcard on
    tail = tun.calls[-4:]
    assert tail == [("tuning_enable", (False,)), ("set_filename", (str(path), False)), ("read_file", (str(path),)),
                    ("wildcard_fallback_enable", (True,))]
    text = path.read_text(encoding = "utf-8")
    assert "Validator,PT_VERSION,2.15.0" in text and f"{V},tn_2048_*_1024_ld_1024_1024_2048,Gemm_Hipblaslt_850,1.08" in text
    assert model.hooks == [] and rt.TUNABLEOP_STATE["phase"] == "wildcard" and rt.TUNABLEOP_STATE["tokens"] == 4000
    n = len(tun.calls)
    model(input_ids = Ids(1, 10))
    assert len(tun.calls) == n


def _tuning_file(tun):
    return [a for n, a in tun.calls if n == "set_filename"][-1][0]


def test_rejected_table_is_retuned(tmp_path, monkeypatch):
    # torch rejects a table whose validators (hipBLASLt / rocBLAS version, GPU arch) differ: tune instead of using it.
    path = tmp_path / "table.csv"
    path.write_text("Validator,PT_VERSION,2.15.0\n", encoding = "utf-8")
    monkeypatch.setenv("UNSLOTH_ROCM_TUNABLEOP_FILE", str(path))
    tun = FakeTunable(readable = False)
    rt.install_tunableop(fake_torch(tunable = tun), FakeModel(), {"UNSLOTH_ROCM_TUNABLEOP": "1", "UNSLOTH_ROCM_TUNABLEOP_FILE": str(path)})
    assert tun.calls[-1] == ("tuning_enable", (True,)) and _tuning_file(tun) == str(path) + ".partial"
    assert ("wildcard_fallback_enable", (True,)) not in tun.calls and rt.TUNABLEOP_STATE["phase"] == "tuning"


def test_interrupted_tuning_is_not_cached(tmp_path, monkeypatch):
    # TunableOp appends tuned rows to its filename while tuning; a run stopped after step 1 must not leave them
    # where the next run would load them as a finished table and skip tuning.
    path = tmp_path / "table.csv"
    monkeypatch.setenv("UNSLOTH_ROCM_TUNABLEOP_FILE", str(path))
    env = {"UNSLOTH_ROCM_TUNABLEOP": "1", "UNSLOTH_ROCM_TUNABLEOP_FILE": str(path)}
    tun = FakeTunable()
    rt.install_tunableop(fake_torch(tunable = tun), FakeModel(), env)
    pathlib.Path(_tuning_file(tun)).write_text("Validator,PT_VERSION,2.15.0\n" + f"{V},tn_1_2_3_ld_3_3_1,Default,0.1\n")
    assert not path.exists()
    tun2 = FakeTunable()
    rt.install_tunableop(fake_torch(tunable = tun2), FakeModel(), env)
    assert ("tuning_enable", (True,)) in tun2.calls and rt.TUNABLEOP_STATE["phase"] == "tuning"


def test_no_grad_forwards_do_not_advance_tuning(tmp_path, monkeypatch):
    path = tmp_path / "table.csv"
    monkeypatch.setenv("UNSLOTH_ROCM_TUNABLEOP_FILE", str(path))
    tun = FakeTunable([(V, "tn_2048_4000_1024_ld_1024_1024_2048", "Gemm_Hipblaslt_850", "1.08")])
    torch = fake_torch(tunable = tun)
    grad = {"on": False}
    torch.is_grad_enabled = lambda: grad["on"]
    model = FakeModel()
    rt.install_tunableop(torch, model, {"UNSLOTH_ROCM_TUNABLEOP": "1", "UNSLOTH_ROCM_TUNABLEOP_FILE": str(path)})
    model(input_ids = Ids(1, 50))            # no-grad warm-up / generation
    model(input_ids = Ids(1, 60))
    assert rt.TUNABLEOP_STATE["phase"] == "tuning" and not path.exists()
    grad["on"] = True
    model(input_ids = Ids(1, 4000))          # first training step
    model(input_ids = Ids(1, 3000))
    assert rt.TUNABLEOP_STATE["phase"] == "wildcard" and rt.TUNABLEOP_STATE["tokens"] == 4000


class FakeParam:
    requires_grad = True

    def __init__(self):
        self.hooks = []

    def register_hook(self, fn):
        self.hooks.append(fn)
        return types.SimpleNamespace(remove = lambda: self.hooks.remove(fn))

    def backward(self):
        for fn in list(self.hooks):
            fn(None)


def test_finalizes_only_after_a_backward(tmp_path, monkeypatch):
    # Chunked GRPO runs several gradient-enabled forwards before its backward: those must not end tuning.
    path = tmp_path / "table.csv"
    monkeypatch.setenv("UNSLOTH_ROCM_TUNABLEOP_FILE", str(path))
    tun = FakeTunable([(V, "tn_2048_4000_1024_ld_1024_1024_2048", "Gemm_Hipblaslt_850", "1.08")])
    model, param = FakeModel(), FakeParam()
    model.parameters = lambda: iter([param])
    rt.install_tunableop(fake_torch(tunable = tun), model, {"UNSLOTH_ROCM_TUNABLEOP": "1", "UNSLOTH_ROCM_TUNABLEOP_FILE": str(path)})
    model(input_ids = Ids(1, 4000))
    model(input_ids = Ids(1, 4000))
    model(input_ids = Ids(1, 4000))
    assert rt.TUNABLEOP_STATE["phase"] == "tuning" and not path.exists()
    param.backward()
    assert param.hooks == []
    model(input_ids = Ids(1, 3000))
    assert rt.TUNABLEOP_STATE["phase"] == "wildcard" and rt.TUNABLEOP_STATE["tokens"] == 4000


def test_finalizes_when_the_first_trainable_parameter_gets_no_gradient(tmp_path, monkeypatch):
    # A VLM lists its vision tower first: on a text-only batch its LoRA weights get no gradient, yet the step ran a
    # backward. Watching only the first trainable parameter left TunableOp tuning for the whole run.
    torch = pytest.importorskip("torch")

    class VisionFirst(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = torch.nn.Linear(4, 4)
            self.text = torch.nn.Linear(4, 4)

        def forward(self, input_ids = None, pixel_values = None):
            h = input_ids.float()
            if pixel_values is not None:
                h = h + self.vision(pixel_values)
            return self.text(h).sum()

    path = tmp_path / "table.csv"
    monkeypatch.setenv("UNSLOTH_ROCM_TUNABLEOP_FILE", str(path))
    tun = FakeTunable([(V, "tn_2048_4000_1024_ld_1024_1024_2048", "Gemm_Hipblaslt_850", "1.08")])
    model = VisionFirst()
    rt.install_tunableop(fake_torch(tunable = tun), model, {"UNSLOTH_ROCM_TUNABLEOP": "1", "UNSLOTH_ROCM_TUNABLEOP_FILE": str(path)})
    model(input_ids = torch.ones(1, 4)).backward()
    assert rt.TUNABLEOP_STATE["phase"] == "tuning"
    model(input_ids = torch.ones(1, 4)).backward()
    assert rt.TUNABLEOP_STATE["phase"] == "wildcard" and path.exists()
    assert all(not p._backward_hooks for p in model.parameters())


def test_existing_table_is_loaded(tmp_path, monkeypatch):
    path = tmp_path / "table.csv"
    path.write_text("Validator,PT_VERSION,2.15.0\n", encoding = "utf-8")
    monkeypatch.setenv("UNSLOTH_ROCM_TUNABLEOP_FILE", str(path))
    tun = FakeTunable()
    model = FakeModel()
    rt.install_tunableop(fake_torch(tunable = tun), model, {"UNSLOTH_ROCM_TUNABLEOP": "1", "UNSLOTH_ROCM_TUNABLEOP_FILE": str(path)})
    assert tun.calls[-3:] == [("tuning_enable", (False,)), ("read_file", (str(path),)), ("wildcard_fallback_enable", (True,))]
    assert ("tuning_enable", (True,)) not in tun.calls and model.hooks == [] and rt.TUNABLEOP_STATE["phase"] == "cached"


def test_default_path_keyed_by_versions_and_shapes(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    # Windows expands "~" from USERPROFILE, not HOME.
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("UNSLOTH_ROCM_TUNABLEOP_FILE", raising = False)
    def model_with(*shapes, dtype = "torch.bfloat16"):
        m = FakeModel()
        m.modules = lambda: [types.SimpleNamespace(weight = types.SimpleNamespace(shape = s, dtype = dtype)) for s in shapes]
        return m
    torch = fake_torch()
    a = rt._table_path(torch, model_with((16, 1024), (2048, 1024)), {})
    b = rt._table_path(torch, model_with((2048, 1024), (16, 1024)), {})
    c = rt._table_path(torch, model_with((32, 1024), (2048, 1024)), {})
    d = rt._table_path(torch, model_with((16, 1024), (2048, 1024), dtype = "torch.float16"), {})
    assert a == b != c and a != d and a.startswith(str(tmp_path / ".cache" / "unsloth" / "tunableop" / "tunableop_2.15.0+rocm7.14_7.14.60850_"))


def test_prepare_model_for_training_calls_it():
    src = (ROOT / "unsloth_zoo" / "training_utils.py").read_text(encoding = "utf-8")
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "prepare_model_for_training")
    assert "install_tunableop(torch, model)" in ast.unparse(fn)
