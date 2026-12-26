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

"""Opt-in merged-weight GRPO rollouts (UNSLOTH_VLLM_MERGED_ROLLOUT), CPU only: HF base weights alias a fake fused vLLM
qkv tensor and the stub engine records weights during generate; no vLLM engine is built."""

import copy
import inspect
import sys
import threading
import time
import types

import pytest
import torch
import torch.nn as nn

peft = pytest.importorskip("peft")
from peft import LoraConfig, get_peft_model

from unsloth_zoo import vllm_utils
from unsloth_zoo.vllm_utils import (
    _MergedLoRARequest,
    _MergedRolloutState,
    _merged_rollout_targets,
    install_merged_rollout_engine_wrapper,
    load_lora,
    merged_rollout,
    prepare_merged_rollout,
)

H, Q, KV, I = 64, 64, 32, 96
_ADAPTER_DIR = None
DTYPE = torch.bfloat16


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(H, Q, bias = False)
        self.k_proj = nn.Linear(H, KV, bias = False)
        self.v_proj = nn.Linear(H, KV, bias = False)
        self.o_proj = nn.Linear(Q, H, bias = False)


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_proj = nn.Linear(I, H, bias = False)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attn()
        self.mlp = _Mlp()


class _Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(50, H)
        self.layers = nn.ModuleList([_Layer(), _Layer()])


class _Config(types.SimpleNamespace):
    # PEFT 0.18.0 calls model.config.to_dict().get(...).
    def to_dict(self): return dict(vars(self))


class _Tiny(nn.Module):
    def __init__(self, extra = None):
        super().__init__()
        self.config = _Config(model_type = "tiny", tie_word_embeddings = False)
        self.model = _Inner()
        self.lm_head = nn.Linear(H, 50, bias = False)
        if extra == "visual":
            self.visual = nn.Module()
            self.visual.proj = nn.Linear(H, H, bias = False)
        if extra == "experts":
            self.model.layers[0].mlp.experts = nn.ModuleList([nn.Linear(H, I, bias = False)])

    def forward(self, x):
        return x


class _FakeVllmModel(nn.Module):
    """vLLM's own parameters: fused qkv, o_proj and down_proj per layer."""
    def __init__(self, n_layers):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.qkv = nn.ParameterList([
            nn.Parameter((torch.randn(Q + 2 * KV, H, generator = g) * 0.02).to(DTYPE), requires_grad = False)
            for _ in range(n_layers)
        ])
        self.o = nn.ParameterList([
            nn.Parameter((torch.randn(H, Q, generator = g) * 0.02).to(DTYPE), requires_grad = False)
            for _ in range(n_layers)
        ])
        self.down = nn.ParameterList([
            nn.Parameter((torch.randn(H, I, generator = g) * 0.02).to(DTYPE), requires_grad = False)
            for _ in range(n_layers)
        ])


class _FakeLLM:
    """Stands in for vllm.LLM: generate / chat record the live weights they would read."""
    def __init__(self, vllm_model, fail = False):
        runner = types.SimpleNamespace(model = vllm_model)
        worker = types.SimpleNamespace(model_runner = runner)
        self.llm_engine = types.SimpleNamespace(model_executor = types.SimpleNamespace(driver_worker = worker))
        self.vllm_model = vllm_model
        self.fail = fail
        self.calls = []
        self.resets = []

    def reset_prefix_cache(self):
        # Record whether the weights were folded when the cache was dropped.
        self.resets.append([p.detach().clone() for p in self.vllm_model.parameters()])
        return True

    def generate(self, prompts, sampling_params = None, *, use_tqdm = True, lora_request = None):
        self.calls.append(("generate", lora_request, [p.detach().clone() for p in self.vllm_model.parameters()]))
        if self.fail: raise RuntimeError("engine died mid-generate")
        return ["out"]

    def chat(self, messages, sampling_params = None, use_tqdm = True, lora_request = None):
        self.calls.append(("chat", lora_request, [p.detach().clone() for p in self.vllm_model.parameters()]))
        return self.generate(messages, sampling_params, lora_request = lora_request)


def _make_model(
    target_modules = ("q_proj", "k_proj", "v_proj", "o_proj", "down_proj"),
    extra = None, alias = True, wrap = True, base_dtype = DTYPE, adapter_name = "default",
    fail = False, randomize_B = True, device = "cpu", **lora_kwargs,
):
    torch.manual_seed(0)
    base = _Tiny(extra = extra)
    n_layers = len(base.model.layers)
    vllm_model = _FakeVllmModel(n_layers).to(device)
    for i, layer in enumerate(base.model.layers):
        a = layer.self_attn
        if alias:
            qkv = vllm_model.qkv[i]
            a.q_proj.weight = nn.Parameter(qkv[:Q], requires_grad = False)
            a.k_proj.weight = nn.Parameter(qkv[Q:Q + KV], requires_grad = False)
            a.v_proj.weight = nn.Parameter(qkv[Q + KV:], requires_grad = False)
            a.o_proj.weight = nn.Parameter(vllm_model.o[i], requires_grad = False)
            layer.mlp.down_proj.weight = nn.Parameter(vllm_model.down[i], requires_grad = False)
        else:
            for lin in (a.q_proj, a.k_proj, a.v_proj, a.o_proj, layer.mlp.down_proj):
                lin.weight = nn.Parameter(lin.weight.detach().to(base_dtype).clone(), requires_grad = False)
    for module in base.modules():
        if isinstance(module, nn.Linear) and module.weight.dtype != base_dtype:
            module.weight = nn.Parameter(module.weight.detach().to(base_dtype), requires_grad = False)

    config = LoraConfig(r = 8, lora_alpha = 16, target_modules = list(target_modules), lora_dropout = 0.0, **lora_kwargs)
    model = get_peft_model(base, config, adapter_name = adapter_name)
    if randomize_B:
        g = torch.Generator().manual_seed(1)
        for module in model.modules():
            lora_B = getattr(module, "lora_B", None)
            if isinstance(lora_B, nn.ModuleDict):
                for lin in lora_B.values():
                    lin.weight.data = torch.randn(lin.weight.shape, generator = g) * 0.05
    # Only the adapters move: model.to(device) would copy the base weights off the vLLM storage.
    for module in _lora_modules(model):
        module.lora_A.to(device); module.lora_B.to(device)
    llm = _FakeLLM(vllm_model, fail = fail)
    if wrap: install_merged_rollout_engine_wrapper(llm)
    model.vllm_engine = llm
    return model, llm, vllm_model


@pytest.fixture(autouse = True)
def _isolate(monkeypatch, tmp_path):
    # load_lora writes the adapter config on its first call: keep it out of the CWD.
    monkeypatch.setattr(sys.modules[__name__], "_ADAPTER_DIR", str(tmp_path / "adapter"))
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", "1")
    monkeypatch.setattr(vllm_utils, "_MERGED_ROLLOUT_LOGGED", set())
    monkeypatch.setattr(vllm_utils, "LORA_REQUEST_ID", None, raising = False)

    class LoRARequest:
        def __init__(self, lora_name, lora_int_id, lora_path = "", lora_tensors = None, lora_config = None):
            self.lora_name, self.lora_int_id, self.lora_path = lora_name, lora_int_id, lora_path
            self.lora_tensors, self.lora_config = lora_tensors, lora_config

    fake = types.ModuleType("vllm.lora.request")
    fake.LoRARequest = LoRARequest
    monkeypatch.setitem(sys.modules, "vllm.lora.request", fake)
    monkeypatch.setattr(vllm_utils, "get_peft_config", lambda d: {"r": 8})
    monkeypatch.setenv("UNSLOTH_DISABLE_LORA_NAME_CHECK", "1")
    yield fake


def _lora_modules(model):
    return [m for m in model.modules() if isinstance(getattr(m, "lora_A", None), nn.ModuleDict) and len(m.lora_A)]


def _snapshot(vllm_model):
    return [p.detach().clone() for p in vllm_model.parameters()]


def _assert_bitwise(before, vllm_model):
    for a, b in zip(before, vllm_model.parameters()):
        assert torch.equal(a.view(torch.int16), b.detach().view(torch.int16))


def _perturb_adapter(model, step):
    g = torch.Generator().manual_seed(100 + step)
    for m in _lora_modules(model):
        for d in (m.lora_A, m.lora_B):
            w = d["default"].weight
            w.data += (torch.randn(w.shape, generator = g) * 0.02).to(w.device)


def _naive_cycle(model):
    """PEFT merge/unmerge style: W += sBA, then W -= sBA, both in bf16."""
    with torch.no_grad():
        for m in _lora_modules(model):
            W = m.base_layer.weight
            delta = (m.lora_B["default"].weight @ m.lora_A["default"].weight * m.scaling["default"]).to(W.dtype)
            W += delta
            W -= delta


def _safe_cycle(model):
    state = prepare_merged_rollout(model)
    assert state is not None
    with merged_rollout(state):
        pass


def _run_cycles(model, vllm_model, cycle, n = 100):
    before = _snapshot(vllm_model)
    for step in range(n):
        _perturb_adapter(model, step)
        cycle(model)
    _assert_bitwise(before, vllm_model)


# 1. Restore is bit-exact over many cycles; the naive fold control must fail the same check.
def test_fold_restore_is_bit_exact_over_100_cycles():
    model, llm, vllm_model = _make_model()
    _run_cycles(model, vllm_model, _safe_cycle)


def test_naive_inplace_fold_control_drifts():
    model, llm, vllm_model = _make_model()
    with pytest.raises(AssertionError):
        _run_cycles(model, vllm_model, _naive_cycle)


# 2. The folded value is one rounding of P + s * B @ A, with rsLoRA scaling read off PEFT.
def test_folded_value_matches_single_rounding_with_rslora():
    model, llm, vllm_model = _make_model(use_rslora = True)
    module = _lora_modules(model)[0]
    s = module.scaling["default"]
    assert s == pytest.approx(16 / 8 ** 0.5)
    state = prepare_merged_rollout(model)
    P = module.base_layer.weight.detach().clone()
    A = module.lora_A["default"].weight.detach().to(DTYPE).float()
    B = module.lora_B["default"].weight.detach().to(DTYPE).float()
    expected = (P.float() + s * (B @ A)).to(DTYPE)
    with merged_rollout(state):
        got = module.base_layer.weight.detach().clone()
    ulp = (expected.float().abs() * 2 ** -7).clamp_min(2 ** -133)
    assert ((got.float() - expected.float()).abs() <= ulp).all()
    assert not torch.equal(got, P)
    assert torch.equal(module.base_layer.weight, P)


def _small_update_model(device = "cpu"):
    # Updates of about 5% of a bf16 step, as after a few steps of RL.
    model, llm, vllm_model = _make_model(device = device)
    for module in _lora_modules(model): module.lora_B["default"].weight.data *= 2e-4
    return model, vllm_model


def _kept(model):
    """Share of the LoRA update that the weights of a rollout carry."""
    state = prepare_merged_rollout(model)
    before = [W.detach().float().clone() for _, W, _ in state.entries]
    got = want = 0.0
    with merged_rollout(state):
        for (module, W, _), base in zip(state.entries, before):
            A, B = (getattr(module, n)["default"].weight.detach().to(DTYPE).float() for n in ("lora_A", "lora_B"))
            d = module.scaling["default"] * (B @ A)
            got, want = got + ((W.float() - base) * d).sum().item(), want + d.square().sum().item()
    return got / want


def check_small_updates_reach_the_rollout(monkeypatch, device):
    model, vllm_model = _small_update_model(device)
    before = _snapshot(vllm_model)
    kept = []
    for step in range(40):
        trainer = types.SimpleNamespace(state = types.SimpleNamespace(global_step = step))
        model._unsloth_rollout_trainer = lambda: trainer
        kept.append(_kept(model))
    assert abs(sum(kept) / len(kept) - 1) < 0.15, kept
    assert vllm_utils.merged_rollout_keeps_lora(model) is True
    _assert_bitwise(before, vllm_model)
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    assert _kept(model) < 0.5
    assert vllm_utils.merged_rollout_keeps_lora(model) is False
    _assert_bitwise(before, vllm_model)


def check_folds_repeat(device):
    # Another process, another rank or a resumed run: the same weight at the same step rounds alike.
    def fold(step):
        model, vllm_model = _small_update_model(device)
        trainer = types.SimpleNamespace(state = types.SimpleNamespace(global_step = step))
        model._unsloth_rollout_trainer = lambda: trainer
        with merged_rollout(prepare_merged_rollout(model)): return _snapshot(vllm_model)
    one, two, other = fold(3), fold(3), fold(4)
    assert all(torch.equal(a, b) for a, b in zip(one, two))
    assert not all(torch.equal(a, b) for a, b in zip(one, other))


def test_small_updates_reach_the_rollout(monkeypatch):
    check_small_updates_reach_the_rollout(monkeypatch, "cpu")


def test_folds_repeat():
    check_folds_repeat("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
@pytest.mark.parametrize("restore", ["copy", "auto"])
def test_cuda_small_updates_reach_the_rollout(monkeypatch, restore):
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT_RESTORE", restore)
    check_small_updates_reach_the_rollout(monkeypatch, "cuda")
    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING")
    check_folds_repeat("cuda")


# 3. Folding q only leaves the k / v rows of the fused vLLM tensor untouched.
def test_q_fold_leaves_fused_kv_rows_untouched():
    model, llm, vllm_model = _make_model(target_modules = ("q_proj",))
    before = [t.clone() for t in vllm_model.qkv]
    request = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    assert isinstance(request, _MergedLoRARequest)
    llm.generate(["hi"], lora_request = request)
    seen = llm.calls[-1][2][:len(before)]
    for b, s in zip(before, seen):
        assert torch.equal(s[Q:], b[Q:])
        assert not torch.equal(s[:Q], b[:Q])
    for b, t in zip(before, vllm_model.qkv):
        assert torch.equal(t, b)


# 4. Eligibility matrix: every case returns a reason and load_lora returns a real request.
def _ineligible_cases():
    def bnb(m): m.base_model.model.is_loaded_in_4bit = True
    def fp8(m): m.base_model.model.config.quantization_config = {"quant_method": "fp8"}
    def fan(m): _lora_modules(m)[0].fan_in_fan_out = True
    def merged(m): _lora_modules(m)[0].merged_adapters = ["default"]
    def second(m): m.add_adapter("other", LoraConfig(r = 4, target_modules = ["q_proj"]))
    return {
        "bitsandbytes": (dict(), bnb, "is quantized"),
        "fp8_quant_config": (dict(), fp8, "is quantized"),
        "moe_experts": (dict(extra = "experts", target_modules = ("q_proj", "experts.0")), None, "is a MoE expert LoRA"),
        "vision_tower": (dict(extra = "visual", target_modules = ("q_proj", "proj")), None, "vision / audio tower"),
        "embed_tokens": (dict(target_modules = ("q_proj", "embed_tokens")), None, "has an embedding LoRA"),
        "lm_head": (dict(target_modules = ("q_proj", "lm_head")), None, "is an embedding or lm_head"),
        "modules_to_save": (dict(modules_to_save = ["lm_head"]), None, "modules_to_save"),
        "dora": (dict(use_dora = True), None, "uses DoRA"),
        "lora_bias": (dict(lora_bias = True), None, "uses lora_bias"),
        "fan_in_fan_out": (dict(), fan, "uses fan_in_fan_out"),
        "already_merged": (dict(), merged, "already has a PEFT-merged adapter"),
        "two_adapters": (dict(), second, "the adapters are ['default', 'other']"),
        "non_default_adapter": (dict(adapter_name = "other"), None, "the adapters are ['other']"),
        "fp32_base": (dict(alias = False, base_dtype = torch.float32), None, "not 16-bit"),
        "not_aliased": (dict(alias = False), None, "does not share storage with the vLLM engine"),
        "adapters_disabled": (dict(), lambda m: setattr(_lora_modules(m)[0], "_disable_adapters", True), "has its adapters disabled"),
        "trainable_base": (dict(), lambda m: _lora_modules(m)[0].base_layer.weight.requires_grad_(True), "base weight is trainable"),
        "tensor_scaling": (dict(), lambda m: _lora_modules(m)[0].scaling.__setitem__("default", torch.tensor(2.0)), "non-scalar LoRA scaling"),
        "custom_lora_A": (dict(), lambda m: _lora_modules(m)[0].lora_A.__setitem__("default", type("L", (nn.Linear,), {})(H, 8, bias = False)), "not a plain Linear LoRA"),
        "trainable_tokens": (dict(), lambda m: setattr(m.peft_config["default"], "trainable_token_indices", [1]), "trainable_token_indices"),
        "target_parameters": (dict(), lambda m: setattr(m.peft_config["default"], "target_parameters", ["x"]), "target_parameters"),
        "engine_not_wrapped": (dict(wrap = False), None, "not wrapped"),
        "engine_unreachable": (dict(), lambda m: setattr(m, "vllm_engine", types.SimpleNamespace(_unsloth_merged_rollout_wrapped = True)), "could not be inspected"),
    }


def _load_lora_outcome(model):
    try:
        request = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    except Exception as error:
        return ("raises", type(error), str(error)), None
    tensors = getattr(request, "lora_tensors", None)
    return ("returns", type(request), sorted(tensors) if tensors is not None else None), request


@pytest.mark.parametrize("case", sorted(_ineligible_cases()))
def test_ineligible_falls_back_to_todays_path(case, capsys, monkeypatch):
    kwargs, mutate, needle = _ineligible_cases()[case]
    if case == "target_parameters":
        # Refused on the copy path only; the exact fold handles real expert LoRA (section 15).
        monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT_RESTORE", "copy")
    model, llm, vllm_model = _make_model(**kwargs)
    if mutate is not None: mutate(model)
    before = _snapshot(vllm_model)

    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", "0")
    today, _ = _load_lora_outcome(model)
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", "1")
    capsys.readouterr()
    outcome, request = _load_lora_outcome(model)
    assert outcome == today
    assert outcome[1] is not _MergedLoRARequest
    out = capsys.readouterr().out
    assert "falling back to vLLM LoRA (punica)" in out and needle in out, out
    assert prepare_merged_rollout(model) is None
    assert "falling back" not in capsys.readouterr().out   # logged once
    if request is not None:
        assert request.lora_tensors and all(".lora_" in k for k in request.lora_tensors)
        llm.generate(["hi"], lora_request = request)
        assert llm.calls[-1][1] is request
    _assert_bitwise(before, vllm_model)


def test_eligible_baseline_has_no_reason():
    model, llm, vllm_model = _make_model()
    assert _merged_rollout_targets(model)[1] is None
    assert isinstance(load_lora(model, _ADAPTER_DIR, load_tensors = True), _MergedLoRARequest)


def test_flag_values(monkeypatch):
    # "1" forces it, "0" (and any other value) is off, unset / "auto" follows the platform gate.
    for platform_reason in (None, "this is ROCm"):
        monkeypatch.setattr(vllm_utils, "_merged_rollout_auto_platform", lambda r = platform_reason: r)
        automatic = platform_reason is None
        for value, on in (("1", True), ("0", False), ("", automatic), ("true", False), ("auto", automatic), ("off", False)):
            monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", value)
            assert vllm_utils._merged_rollout_enabled() is on, (value, platform_reason)
            assert vllm_utils._merged_rollout_automatic() is (value in ("", "auto"))
        monkeypatch.delenv("UNSLOTH_VLLM_MERGED_ROLLOUT")
        assert vllm_utils._merged_rollout_enabled() is automatic


# 5. An exception inside generate still restores the weights.
def test_exception_during_generate_restores():
    model, llm, vllm_model = _make_model(fail = True)
    before = _snapshot(vllm_model)
    request = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    with pytest.raises(RuntimeError, match = "mid-generate"):
        llm.generate(["hi"], lora_request = request)
    seen = llm.calls[-1][2]
    assert any(not torch.equal(a, b) for a, b in zip(before, seen))
    _assert_bitwise(before, vllm_model)
    assert model._unsloth_merged_rollout_state.depth == 0


# 6. The wrapper: sentinel -> lora_request = None inside a fold; real requests pass through.
def test_wrapper_folds_for_sentinel_and_passes_real_requests_through():
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    request = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    llm.generate(["hi"], lora_request = request)
    kind, seen_request, seen = llm.calls[-1]
    assert seen_request is None
    assert any(not torch.equal(a, b) for a, b in zip(before, seen))
    _assert_bitwise(before, vllm_model)

    real = object()
    llm.generate(["hi"], lora_request = real)
    assert llm.calls[-1][1] is real
    assert all(torch.equal(a, b) for a, b in zip(before, llm.calls[-1][2]))

    # chat: positional sentinel, and the nested generate must not restore early
    llm.calls.clear()
    llm.chat(["hi"], None, True, request)
    (_, chat_req, chat_seen), (_, gen_req, gen_seen) = llm.calls
    assert chat_req is None and gen_req is None
    assert all(torch.equal(a, b) for a, b in zip(chat_seen, gen_seen))
    assert any(not torch.equal(a, b) for a, b in zip(before, gen_seen))
    _assert_bitwise(before, vllm_model)


def test_prefix_cache_is_reset_before_the_fold_and_after_restore():
    """Merged generate hashes its KV as base blocks: stale prefixes must not survive."""
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    request = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    llm.chat(["hi"], None, True, request)
    assert len(llm.resets) == 2
    folded = llm.calls[-1][2]
    assert any(not torch.equal(a, b) for a, b in zip(before, folded))
    # Reset 0 runs on the base just before the fold, reset 1 after the restore.
    assert all(torch.equal(a, b) for a, b in zip(before, llm.resets[0]))
    assert all(torch.equal(a, b) for a, b in zip(before, llm.resets[1]))
    llm.generate(["hi"], lora_request = object())
    assert len(llm.resets) == 2


def test_wrapper_keeps_the_real_signature_for_unsloth_binding_check():
    model, llm, vllm_model = _make_model()
    sig = inspect.signature(llm.chat)
    assert "lora_request" in sig.bind_partial(["m"], None, True, "x").arguments
    install_merged_rollout_engine_wrapper(llm)
    assert not hasattr(llm.generate.__wrapped__, "__wrapped__")


def test_kill_switch_off_returns_a_real_lora_request(monkeypatch, _isolate):
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", "0")
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    r1 = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    r2 = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    assert type(r1) is _isolate.LoRARequest and type(r2) is _isolate.LoRARequest
    assert (r1.lora_int_id, r2.lora_int_id) == (1, 2)
    expected = {k.replace(".default", "") for k in model.state_dict() if ".lora_A." in k or ".lora_B." in k}
    assert set(r1.lora_tensors) == expected
    assert getattr(model, "_unsloth_merged_rollout_state", None) is None
    _assert_bitwise(before, vllm_model)


def test_kill_switch_zero_is_off(monkeypatch, _isolate):
    monkeypatch.setattr(vllm_utils, "_merged_rollout_auto_platform", lambda: None)
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", "0")
    assert not vllm_utils._merged_rollout_enabled()
    model, llm, vllm_model = _make_model()
    assert type(load_lora(model, _ADAPTER_DIR, load_tensors = True)) is _isolate.LoRARequest


def test_unset_off_where_the_platform_gate_refuses(monkeypatch, _isolate):
    monkeypatch.setattr(vllm_utils, "_merged_rollout_auto_platform", lambda: "this is ROCm")
    monkeypatch.delenv("UNSLOTH_VLLM_MERGED_ROLLOUT", raising = False)
    assert not vllm_utils._merged_rollout_enabled()
    model, llm, vllm_model = _make_model()
    assert type(load_lora(model, _ADAPTER_DIR, load_tensors = True)) is _isolate.LoRARequest


def test_nested_contexts_restore_only_at_the_outermost_exit():
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    state = prepare_merged_rollout(model)
    with merged_rollout(state):
        folded = _snapshot(vllm_model)
        with merged_rollout(state):
            pass
        assert all(torch.equal(a, b) for a, b in zip(folded, vllm_model.parameters()))
    _assert_bitwise(before, vllm_model)


def test_state_is_cached_and_rebuilt_when_adapters_change():
    model, llm, vllm_model = _make_model()
    s1 = prepare_merged_rollout(model)
    assert prepare_merged_rollout(model) is s1
    model.add_adapter("other", LoraConfig(r = 4, target_modules = ["q_proj"]))
    assert prepare_merged_rollout(model) is None


# 7. Compatibility refusals (PEFT variants, shared base weights, MLA, multimodal, vLLM 0.11).
def test_compat_lora_variant_refused():
    # aLoRA is a PEFT lora_variant (0.18+): the adapter is only live after the invocation tokens.
    model, llm, _ = _make_model(target_modules = ("q_proj",), alora_invocation_tokens = [1, 2])
    reason = _merged_rollout_targets(model)[1]
    assert reason is not None and "variant" in reason, reason


def test_compat_shared_base_weight_refused():
    model, llm, vm = _make_model(target_modules = ("q_proj", "o_proj"))
    layers = model.base_model.model.model.layers
    # layer_replication style: layer 1's o_proj base is layer 0's.
    layers[1].self_attn.o_proj.base_layer.weight = layers[0].self_attn.o_proj.base_layer.weight
    reason = _merged_rollout_targets(model)[1]
    assert reason is not None and "shares its base weight" in reason, reason


# MLA: vLLM decodes through W_UK_T / W_UV split off kv_b_proj.weight (views when unquantized).
L_RANK, N_HEADS, NOPE, V_DIM = 32, 2, 8, 8


class _FakeMLAImpl:
    pass


class _FakeMLAAttention(nn.Module):
    """vLLM's MLAAttention after process_weights_after_loading, one of four layouts."""
    def __init__(self, kv_b_weight, layout):
        super().__init__()
        self.kv_lora_rank = L_RANK
        self.kv_b_proj = nn.Module()
        self.kv_b_proj.weight = kv_b_weight
        W = kv_b_weight.T.view(L_RANK, N_HEADS, NOPE + V_DIM)
        W_UK, W_UV = W.split([NOPE, V_DIM], dim = -1)
        W_UV, W_UK_T = W_UV.transpose(0, 1), W_UK.permute(1, 2, 0)
        if layout == "views":            # vLLM >= 0.13: replace_parameter wraps the views
            self.W_UV = nn.Parameter(W_UV, requires_grad = False)
            self.W_UK_T = nn.Parameter(W_UK_T, requires_grad = False)
        elif layout == "impl_views":     # vLLM 0.11: plain attributes on the impl
            self.impl = _FakeMLAImpl()
            self.impl.kv_lora_rank = L_RANK
            self.impl.kv_b_proj = self.kv_b_proj
            self.impl.W_UV, self.impl.W_UK_T = W_UV, W_UK_T
        elif layout == "copies":         # dequantized / repacked copies
            self.W_UV = nn.Parameter(W_UV.contiguous().clone(), requires_grad = False)
            self.W_UK_T = nn.Parameter(W_UK_T.contiguous().clone(), requires_grad = False)
        elif layout == "aiter_fp8":      # ROCm AITER: quantized W_K / W_V, no W_UK_T
            self.W_K = W_UK.transpose(0, 1).contiguous().clone()
            self.W_V = W_UV.permute(1, 2, 0).contiguous().clone()


def _make_mla_model(layout = "views", target_modules = ("kv_b_proj",)):
    torch.manual_seed(0)
    base = _Tiny()
    vllm_model = _FakeVllmModel(len(base.model.layers))
    g = torch.Generator().manual_seed(2)
    vllm_model.kv_b = nn.ParameterList([
        nn.Parameter((torch.randn(N_HEADS * (NOPE + V_DIM), L_RANK, generator = g) * 0.02).to(DTYPE), requires_grad = False)
        for _ in base.model.layers
    ])
    vllm_model.mla = nn.ModuleList()
    for i, layer in enumerate(base.model.layers):
        a = layer.self_attn
        a.o_proj.weight = nn.Parameter(vllm_model.o[i], requires_grad = False)
        a.kv_b_proj = nn.Linear(L_RANK, N_HEADS * (NOPE + V_DIM), bias = False)
        a.kv_b_proj.weight = nn.Parameter(vllm_model.kv_b[i], requires_grad = False)
        if layout is not None: vllm_model.mla.append(_FakeMLAAttention(vllm_model.kv_b[i], layout))
    for module in base.modules():
        if isinstance(module, nn.Linear) and module.weight.dtype != DTYPE:
            module.weight = nn.Parameter(module.weight.detach().to(DTYPE), requires_grad = False)
    config = LoraConfig(r = 8, lora_alpha = 16, target_modules = list(target_modules), lora_dropout = 0.0)
    model = get_peft_model(base, config)
    g = torch.Generator().manual_seed(1)
    for module in _lora_modules(model):
        module.lora_B["default"].weight.data = torch.randn(module.lora_B["default"].weight.shape, generator = g) * 0.05
    llm = _FakeLLM(vllm_model)
    install_merged_rollout_engine_wrapper(llm)
    model.vllm_engine = llm
    return model, llm, vllm_model


def test_mla_kv_b_proj_folds_when_decode_weights_are_views():
    model, llm, vm = _make_mla_model("views")
    targets, reason = _merged_rollout_targets(model)
    assert reason is None, reason
    assert sorted(n.rsplit(".", 2)[-2] + "." + n.rsplit(".", 1)[-1] for n, _, _ in targets) == \
        ["self_attn.kv_b_proj"] * 2
    mla = vm.mla[0]
    before_uk, before_uv = mla.W_UK_T.detach().clone(), mla.W_UV.detach().clone()
    request = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    assert isinstance(request, _MergedLoRARequest)
    seen = {}
    def generate(prompts, sampling_params = None, *, use_tqdm = True, lora_request = None):
        seen["uk"], seen["uv"] = mla.W_UK_T.detach().clone(), mla.W_UV.detach().clone()
        seen["lora_request"] = lora_request
        return ["out"]
    llm.generate = vllm_utils._wrap_merged_rollout_call(generate, llm)
    llm.generate(["hi"], lora_request = request)
    assert seen["lora_request"] is None
    assert not torch.equal(seen["uk"], before_uk) and not torch.equal(seen["uv"], before_uv)
    module = model.base_model.model.model.layers[0].self_attn.kv_b_proj
    s = module.scaling["default"]
    A = module.lora_A["default"].weight.detach().to(DTYPE).float()
    B = module.lora_B["default"].weight.detach().to(DTYPE).float()
    folded = (vm.kv_b[0].detach().float() + s * (B @ A)).to(DTYPE)
    expect_uk = folded.T.view(L_RANK, N_HEADS, NOPE + V_DIM)[..., :NOPE].permute(1, 2, 0)
    ulp = (expect_uk.float().abs() * 2 ** -7).clamp_min(2 ** -133)
    assert ((seen["uk"].float() - expect_uk.float()).abs() <= ulp).all()
    assert torch.equal(mla.W_UK_T, before_uk) and torch.equal(mla.W_UV, before_uv)


def test_mla_kv_b_proj_folds_with_impl_views_vllm_011():
    model, llm, vm = _make_mla_model("impl_views")
    assert _merged_rollout_targets(model)[1] is None


@pytest.mark.parametrize("layout, expect", [
    ("copies", "separate copy"),
    ("aiter_fp8", "not W_UK_T / W_UV"),
    (None, "could be confirmed"),
])
def test_mla_kv_b_proj_refused_unless_views(layout, expect):
    model, llm, vm = _make_mla_model(layout)
    reason = _merged_rollout_targets(model)[1]
    assert reason is not None and "kv_b_proj" in reason and expect in reason, reason
    assert prepare_merged_rollout(model) is None


def test_mla_view_of_another_tensor_is_not_an_alias():
    model, llm, vm = _make_mla_model("views")
    # Same shapes, but the decode weights read layer 1's kv_b_proj: layer 0's fold would be unseen.
    other = _FakeMLAAttention(vm.kv_b[1], "views")
    vm.mla[0].W_UK_T, vm.mla[0].W_UV = other.W_UK_T, other.W_UV
    reason = _merged_rollout_targets(model)[1]
    assert reason is not None and "separate copy" in reason, reason


def test_tensor_within():
    W = torch.zeros(6, 4)
    assert vllm_utils._tensor_within(W.T, W)
    assert vllm_utils._tensor_within(W[2:, 1:3], W)
    assert not vllm_utils._tensor_within(W.clone(), W)
    big = torch.zeros(12, 4)
    assert not vllm_utils._tensor_within(big[6:], big[:6])
    assert not vllm_utils._tensor_within(big[5:7], big[:6])


@pytest.mark.parametrize("layout", ["views", "copies", None])
def test_mla_kv_b_proj_lora_refused_for_vllm_lora(monkeypatch, layout):
    monkeypatch.delenv("UNSLOTH_DISABLE_LORA_NAME_CHECK", raising = False)
    monkeypatch.setattr(vllm_utils, "_unmatched_lora_keys", lambda model, keys: [])
    model, llm, vm = _make_mla_model(layout, target_modules = ("kv_b_proj", "o_proj"))
    kv_b = ["base_model.model.model.layers.0.self_attn.kv_b_proj.lora_A.weight",
            "base_model.model.model.layers.0.self_attn.kv_b_proj.lora_B.weight"]
    o = ["base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight"]
    check = vllm_utils._check_lora_is_servable
    check(model, o, "the training model", {"r": 8})
    if layout is None:   # no absorbed MLA: vLLM runs kv_b_proj as a Linear
        check(model, kv_b + o, "the training model", {"r": 8})
        return
    with pytest.raises(NotImplementedError, match = "kv_b_proj"):
        check(model, kv_b + o, "the training model", {"r": 8})
    monkeypatch.setenv("UNSLOTH_DISABLE_LORA_NAME_CHECK", "1")
    check(model, kv_b + o, "the training model", {"r": 8})


def test_mla_fold_off_sends_kv_b_proj_to_vllm_lora_and_refuses(monkeypatch):
    monkeypatch.delenv("UNSLOTH_DISABLE_LORA_NAME_CHECK", raising = False)
    monkeypatch.setattr(vllm_utils, "_unmatched_lora_keys", lambda model, keys: [])
    monkeypatch.setattr(vllm_utils, "_live_lora_config", lambda model, d: {"r": 8}, raising = False)
    model, llm, vm = _make_mla_model("copies")
    with pytest.raises(NotImplementedError, match = "MLA kv_b_proj"):
        load_lora(model, _ADAPTER_DIR, load_tensors = True)


def test_compat_storage_limited_to_language_model():
    model, llm, vm = _make_model(target_modules = ("q_proj",))
    # A multimodal vLLM model whose language model holds none of the HF storages.
    vm.get_language_model = lambda: nn.Linear(2, 2)
    reason = _merged_rollout_targets(model)[1]
    assert reason is not None and "does not share storage" in reason, reason
    vm.get_language_model = lambda: vm
    assert _merged_rollout_targets(model)[1] is None


def test_compat_state_invalidated_when_base_becomes_trainable():
    model, llm, vm = _make_model(target_modules = ("q_proj",))
    state = prepare_merged_rollout(model)
    assert state is not None
    _lora_modules(model)[0].base_layer.weight.requires_grad_(True)
    assert not state.is_valid_for(model)


def test_compat_reset_none_falls_back_to_scheduler():
    calls = []
    class Sched:
        def __init__(self, result): self.result = result
        def reset_prefix_cache(self):
            calls.append(1); return self.result
    class OldLLM:  # vLLM 0.11.x: LLM.reset_prefix_cache returns None
        def __init__(self, result):
            core = types.SimpleNamespace(engine_core = types.SimpleNamespace(scheduler = Sched(result)))
            self.llm_engine = types.SimpleNamespace(engine_core = core)
        def reset_prefix_cache(self): return None
    assert vllm_utils._reset_merged_rollout_prefix_cache(OldLLM(False)) is False
    assert vllm_utils._reset_merged_rollout_prefix_cache(OldLLM(True)) is True
    assert calls == [1, 1]


def test_unconfirmed_reset_counts_as_failure():
    # None from LLM.reset_prefix_cache and no reachable scheduler: never assume it reset.
    class OldLLMNoScheduler:
        def reset_prefix_cache(self): return None
    assert vllm_utils._reset_merged_rollout_prefix_cache(OldLLMNoScheduler()) is False


def test_synchronize_uses_the_weight_device_backend(monkeypatch):
    # NPU / XPU / CUDA all sync through torch.<device type>.synchronize(device).
    synced = []
    fake_npu = types.SimpleNamespace(synchronize = lambda device: synced.append(device))
    monkeypatch.setattr(torch, "npu", fake_npu, raising = False)
    W = types.SimpleNamespace(device = types.SimpleNamespace(type = "npu"))
    vllm_utils._merged_rollout_synchronize(types.SimpleNamespace(entries = [(None, W, None)]))
    assert synced == [W.device]
    cpu = types.SimpleNamespace(device = torch.device("cpu"))
    vllm_utils._merged_rollout_synchronize(types.SimpleNamespace(entries = [(None, cpu, None)]))
    assert synced == [W.device]


# 8. Prefix-cache reset failures: before the fold -> this call takes the LoRA path, no fold.
def _failing_reset(llm, how, when):
    real, n = llm.reset_prefix_cache, {"n": 0}
    def reset():
        n["n"] += 1
        if n["n"] in when:
            if how == "raise": raise RuntimeError("engine busy")
            return False
        return real()
    llm.reset_prefix_cache = reset
    return n


@pytest.mark.parametrize("how", ["false", "raise"])
def test_reset_failure_before_fold_uses_a_real_lora_request(how, capsys, _isolate):
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    request = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    assert isinstance(request, _MergedLoRARequest)
    _failing_reset(llm, how, when = {1, 4})   # call 2 resets twice (before + after)
    capsys.readouterr()
    for _ in range(2):
        llm.generate(["hi"], lora_request = request)
        kind, seen_request, seen = llm.calls[-1]
        assert type(seen_request) is _isolate.LoRARequest
        expected = {k.replace(".default", "") for k in model.state_dict() if ".lora_A." in k or ".lora_B." in k}
        assert set(seen_request.lora_tensors) == expected
        assert all(torch.equal(a, b) for a, b in zip(before, seen))   # never folded
        _assert_bitwise(before, vllm_model)
        # Recovered on the next call: reset works again, so it folds.
        llm.generate(["hi"], lora_request = request)
        assert llm.calls[-1][1] is None
        assert any(not torch.equal(a, b) for a, b in zip(before, llm.calls[-1][2]))
    # Fresh LoRA ids each fallback, like load_lora today.
    ids = [c[1].lora_int_id for c in llm.calls if c[1] is not None]
    assert len(set(ids)) == len(ids) == 2
    assert capsys.readouterr().out.count("did not reset its prefix cache before the fold") == 1
    _assert_bitwise(before, vllm_model)


@pytest.mark.parametrize("how", ["false", "raise"])
def test_reset_failure_after_restore_logs_once_and_next_call_resets(how, capsys):
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    request = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    n = _failing_reset(llm, how, when = {2, 4})
    capsys.readouterr()
    llm.generate(["hi"], lora_request = request)
    _assert_bitwise(before, vllm_model)
    llm.generate(["hi"], lora_request = request)
    assert n["n"] == 4   # the second call reset again before folding
    assert all(c[1] is None for c in llm.calls)
    assert any(not torch.equal(a, b) for a, b in zip(before, llm.calls[-1][2]))
    _assert_bitwise(before, vllm_model)
    assert capsys.readouterr().out.count("after a merged rollout") == 1


def test_missing_reset_takes_the_lora_path(_isolate):
    model, llm, vllm_model = _make_model()
    request = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    llm.reset_prefix_cache = None
    llm.generate(["hi"], lora_request = request)
    assert type(llm.calls[-1][1]) is _isolate.LoRARequest


# 9. Ineligible verdicts are cached and invalidated by the same checks as the fold state.
def test_ineligible_verdict_is_cached_until_a_layer_changes(monkeypatch):
    model, llm, vllm_model = _make_model()
    module = _lora_modules(model)[0]
    module.merged_adapters = ["default"]
    calls = {"n": 0}
    real = vllm_utils._merged_rollout_targets
    def counting(m):
        calls["n"] += 1
        return real(m)
    monkeypatch.setattr(vllm_utils, "_merged_rollout_targets", counting)
    for _ in range(5): assert prepare_merged_rollout(model) is None
    assert calls["n"] == 1
    module.merged_adapters = []
    assert isinstance(prepare_merged_rollout(model), _MergedRolloutState)
    assert calls["n"] == 2
    for _ in range(3): prepare_merged_rollout(model)
    assert calls["n"] == 2   # eligible state is cached too
    module.base_layer.weight.requires_grad_(True)
    assert prepare_merged_rollout(model) is None
    assert calls["n"] == 3


@pytest.mark.parametrize("change", ["data_ptr", "dtype", "shape", "stride", "version", "requires_grad", "disabled", "merged"])
def test_state_invalidated_by_each_layer_check(change):
    model, llm, vllm_model = _make_model()
    state = prepare_merged_rollout(model)
    assert state.is_valid_for(model)
    module = _lora_modules(model)[0]
    W = module.base_layer.weight
    if change == "data_ptr": W.data = W.data.clone()
    if change == "dtype": W.data = W.data.view(torch.float16)   # same bytes and address
    if change == "shape": W.data = W.data[:-1]
    if change == "stride": W.data = W.data.t()   # square q_proj: same address and shape
    if change == "version":
        with torch.no_grad(): W.add_(0)
    if change == "requires_grad": W.requires_grad_(True)
    if change == "disabled": module._disable_adapters = True
    if change == "merged": module.merged_adapters = ["default"]
    assert not state.is_valid_for(model)


def test_state_stays_valid_across_rollouts():
    # The restore itself bumps _version: it is re-recorded, so P is not rebuilt every step.
    model, llm, vllm_model = _make_model()
    request = _req(model)
    for _ in range(3):
        llm.generate(["hi"], lora_request = request)
        assert request.state.is_valid_for(model)
        assert prepare_merged_rollout(model) is request.state


def test_non_linear_base_layer_refused():
    model, llm, vllm_model = _make_model(target_modules = ("q_proj",))
    _lora_modules(model)[0].base_layer.__class__ = type("NotLinear", (nn.Module,), {})
    reason = _merged_rollout_targets(model)[1]
    assert reason is not None and "is not a dense Linear" in reason, reason


def test_direct_merged_rollout_is_locked():
    model, llm, vllm_model = _make_model()
    state = prepare_merged_rollout(model)
    inside, release, entered = threading.Event(), threading.Event(), []
    def outer():
        with merged_rollout(state):
            inside.set(); release.wait(5)
    def other():
        with merged_rollout(state):
            entered.append(state.depth)
    ta = threading.Thread(target = outer); ta.start(); inside.wait(5)
    tb = threading.Thread(target = other); tb.start(); time.sleep(0.3)
    assert entered == []   # waits for the first thread's restore
    release.set(); ta.join(); tb.join()
    assert entered == [1] and state.depth == 0


# 10. Safety: lock, restore retry, unusable state, stale sentinels.
def _req(model):
    return load_lora(model, _ADAPTER_DIR, load_tensors = True)


def _folded(before, seen):
    return any(not torch.equal(a, b) for a, b in zip(before, seen))


def test_concurrent_generate_serialises():
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    release_a, in_a, release_b = threading.Event(), threading.Event(), threading.Event()
    seen = {}

    class SlowLLM(_FakeLLM):
        def generate(self, prompts, sampling_params = None, *, use_tqdm = True, lora_request = None):
            if prompts[0] == "A": in_a.set(); release_a.wait(5)
            if prompts[0] == "B": release_b.wait(5)
            seen[prompts[0]] = _snapshot(vllm_model)
            return ["out"]
    llm = SlowLLM(vllm_model)
    install_merged_rollout_engine_wrapper(llm)
    model.vllm_engine = llm
    req = _req(model)
    ta = threading.Thread(target = lambda: llm.generate(["A"], lora_request = req)); ta.start(); in_a.wait(5)
    tb = threading.Thread(target = lambda: llm.generate(["B"], lora_request = req)); tb.start(); time.sleep(0.3)
    assert "B" not in seen
    release_a.set(); ta.join(); release_b.set(); tb.join()
    assert _folded(before, seen["A"]) and _folded(before, seen["B"])
    assert req.state.depth == 0
    # Each thread ran as its own outermost fold: 2 resets each.
    assert len(llm.resets) == 4
    _assert_bitwise(before, vllm_model)


def test_interrupted_restore_is_redone(monkeypatch):
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    req = _req(model)
    real_im, n = torch.inference_mode, {"n": 0}
    def im(*a, **k):
        n["n"] += 1
        if n["n"] == 2: raise KeyboardInterrupt()
        return real_im(*a, **k)
    monkeypatch.setattr(vllm_utils.torch, "inference_mode", im)
    with pytest.raises(KeyboardInterrupt):
        llm.generate(["hi"], lora_request = req)
    monkeypatch.setattr(vllm_utils.torch, "inference_mode", real_im)
    _assert_bitwise(before, vllm_model)
    assert req.state.depth == 0 and req.state.poisoned is None
    llm.generate(["hi"], lora_request = _req(model))
    assert _folded(before, llm.calls[-1][2])


def test_persistent_restore_failure_is_loud(monkeypatch):
    model, llm, vllm_model = _make_model()
    req = _req(model)
    real_im, n = torch.inference_mode, {"n": 0}
    def im(*a, **k):
        n["n"] += 1
        if n["n"] >= 2: raise RuntimeError("CUDA error: an illegal memory access")
        return real_im(*a, **k)
    monkeypatch.setattr(vllm_utils.torch, "inference_mode", im)
    with pytest.raises(RuntimeError, match = "could not restore"):
        llm.generate(["hi"], lora_request = req)
    assert n["n"] == 3   # fold, restore, one retry
    monkeypatch.setattr(vllm_utils.torch, "inference_mode", real_im)
    assert req.state.depth == 0
    with pytest.raises(RuntimeError, match = "could not restore"):
        _req(model)
    with pytest.raises(RuntimeError, match = "unusable"):
        llm.generate(["hi"], lora_request = req)


def test_nested_depth_counts_down_and_only_outermost_restores():
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    state = prepare_merged_rollout(model)
    with merged_rollout(state):
        with merged_rollout(state):
            with merged_rollout(state):
                assert state.depth == 3
            assert state.depth == 2
        assert state.depth == 1
        assert _folded(before, _snapshot(vllm_model))
    assert state.depth == 0
    _assert_bitwise(before, vllm_model)


def test_merge_adapter_detected():
    model, llm, vllm_model = _make_model()
    _req(model)
    class _Cfg(dict):
        def __getattr__(self, k):
            if k in self: return self[k]
            raise AttributeError(k)
    model.base_model.model.config = _Cfg(model_type = "tiny", tie_word_embeddings = False)
    model.merge_adapter()
    assert prepare_merged_rollout(model) is None


def test_inplace_base_reload_rebuilds_P():
    model, llm, vllm_model = _make_model()
    req = _req(model)
    with torch.no_grad():
        for p in vllm_model.parameters(): p.add_(1.0)
    new_base = _snapshot(vllm_model)
    # The held sentinel is re-validated at generate time: no fold from the stale P.
    llm.generate(["hi"], lora_request = req)
    assert llm.calls[-1][1] is None
    _assert_bitwise(new_base, vllm_model)
    assert model._unsloth_merged_rollout_state is not req.state


def test_stale_sentinel_uses_the_lora_path_when_no_longer_eligible(_isolate):
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    req = _req(model)
    _lora_modules(model)[0].base_layer.weight.requires_grad_(True)
    llm.generate(["hi"], lora_request = req)
    assert type(llm.calls[-1][1]) is _isolate.LoRARequest
    assert all(torch.equal(a, b) for a, b in zip(before, llm.calls[-1][2]))
    _assert_bitwise(before, vllm_model)


def test_synchronize_runs_after_fold_and_before_restore(monkeypatch):
    model, llm, vllm_model = _make_model()
    events = []
    monkeypatch.setattr(vllm_utils, "_merged_rollout_synchronize", lambda state: events.append("sync"))
    state = prepare_merged_rollout(model)
    with merged_rollout(state):
        events.append("generate")
    # No host sync after the restore: it is ordered by wait_stream (see the CUDA tests).
    assert events == ["sync", "generate", "sync"]


def test_pristine_copy_is_a_separate_host_tensor():
    model, llm, vllm_model = _make_model()
    state = prepare_merged_rollout(model)
    for _, W, P in state.entries:
        assert P.device.type == "cpu" and torch.equal(W, P)
        assert P.untyped_storage().data_ptr() != W.untyped_storage().data_ptr()


_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


@_cuda
def test_cuda_pristine_copy_is_pinned_host_memory_not_gpu(monkeypatch):
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT_RESTORE", "copy")
    model, llm, vllm_model = _make_model(device = "cuda")
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    state = prepare_merged_rollout(model)
    assert state is not None
    assert torch.cuda.memory_allocated() == before
    for _, W, P in state.entries:
        assert W.device.type == "cuda" and P.device.type == "cpu" and P.is_pinned()
        assert torch.equal(W.cpu(), P)


@_cuda
def test_cuda_fold_restore_is_bit_exact_over_100_cycles():
    model, llm, vllm_model = _make_model(device = "cuda")
    _run_cycles(model, vllm_model, _safe_cycle)
    assert model._unsloth_merged_rollout_state.stream is not None


@_cuda
@pytest.mark.parametrize("restore", ["copy", "auto"])
def test_cuda_folded_value_matches_single_rounding(monkeypatch, restore):
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT_RESTORE", restore)
    model, llm, vllm_model = _make_model(device = "cuda")
    state = prepare_merged_rollout(model)
    bases = [W.detach().clone() for _, W, _ in state.entries]
    expected = []
    for module, W, P in state.entries:
        A = module.lora_A["default"].weight.to(DTYPE).float()
        B = module.lora_B["default"].weight.to(DTYPE).float()
        expected.append((W.detach().float() + module.scaling["default"] * (B @ A)).to(DTYPE))
    for _ in range(3):
        with merged_rollout(state):
            for (module, W, P), want, base in zip(state.entries, expected, bases):
                ulp = (want.float().abs() * 2 ** -7).clamp_min(2 ** -133)
                assert ((W.float() - want.float()).abs() <= ulp).all()
                assert not torch.equal(W, base)
        # Read on the current stream with no host sync: it must see the restored weights.
        for (_, W, _), base in zip(state.entries, bases):
            assert torch.equal(W, base)


@_cuda
def test_cuda_falls_back_when_host_ram_is_short(monkeypatch, capsys):
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT_RESTORE", "copy")
    import unsloth_zoo.block_swap as block_swap
    monkeypatch.setattr(block_swap, "_pin_budget", lambda: 0)
    model, llm, vllm_model = _make_model(device = "cuda")
    assert prepare_merged_rollout(model) is None
    assert "does not fit in free host RAM" in capsys.readouterr().out


def test_sentinel_keeps_the_probe_marker():
    model, llm, vllm_model = _make_model()
    assert getattr(_req(model), "_unsloth_merged", False) is True


# 11. Kill switch "0": load_lora and load_vllm behave exactly as before the feature.
def test_kill_switch_zero_matches_build_lora_request(monkeypatch, _isolate):
    monkeypatch.setattr(vllm_utils, "_merged_rollout_auto_platform", lambda: None)
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", "0")
    model, llm, vllm_model = _make_model(wrap = False)
    real_generate = llm.generate
    r1 = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    r2 = load_lora(model, _ADAPTER_DIR)
    assert (type(r1), type(r2)) == (_isolate.LoRARequest, _isolate.LoRARequest)
    assert (r1.lora_int_id, r2.lora_int_id, vllm_utils.LORA_REQUEST_ID) == (1, 2, 3)
    assert r2.lora_path == _ADAPTER_DIR
    assert getattr(model, "_unsloth_merged_rollout_state", None) is None
    assert not getattr(llm, "_unsloth_merged_rollout_wrapped", False)
    assert llm.generate == real_generate


def test_load_vllm_only_wraps_when_enabled():
    import ast
    source = inspect.getsource(vllm_utils.load_vllm)
    guards = [
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.If) and any(
            isinstance(n, ast.Call) and getattr(n.func, "id", None) == "install_merged_rollout_engine_wrapper"
            for n in ast.walk(node)
        )
    ]
    assert any(
        isinstance(n.test, ast.BoolOp) and isinstance(n.test.op, ast.And) and
        # Expert parallel (#3072) and tensor parallel (#3155) never take merged rollout; unparse, since those
        # conjuncts are not Calls.
        [ast.unparse(v).split("(")[0] for v in n.test.values]
        == ["not expert_parallel", "tensor_parallel_size == 1", "_merged_rollout_enabled", "_merged_rollout_auto_engine_ok"] and
        getattr(n.body[-1].value.func, "id", None) == "install_merged_rollout_engine_wrapper"
        for n in guards
    )
    assert source.count("install_merged_rollout_engine_wrapper") == 1
    # The only other touch: attention mode restricts vLLM's LoRA modules, nothing else.
    mode_guards = [
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.If) and "_merged_rollout_mode" in ast.unparse(node.test)
    ]
    assert len(mode_guards) == 1 and ast.unparse(mode_guards[0].test) == (
        "enable_lora and (not use_async) and (not use_engine) and (not use_bitsandbytes) and (not is_fp8) and "
        "(not expert_parallel) and (int(tensor_parallel_size or 1) == 1) and (_merged_rollout_mode() == 'attention')"
    )
    assert [ast.unparse(t) for t in mode_guards[0].body] == ["engine_args['lora_target_modules'] = list(_MERGED_ROLLOUT_PUNICA_MODULES)"]
    # Tensor parallel (#3155) adds one more touch: a log-only note that merged rollout is off for that engine.
    tp_notes = [
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.If) and "_merged_rollout_automatic" in ast.unparse(node.test)
    ]
    assert len(tp_notes) == 1 and ast.unparse(tp_notes[0].test) == (
        "_merged_rollout_enabled() and (not _merged_rollout_automatic())"
    )
    assert [type(t.value).__name__ for t in tp_notes[0].body] == ["Call"]
    assert tp_notes[0].body[0].value.func.id == "_merged_rollout_log_once"
    assert source.count("_merged_rollout") == 7


# 12. Round 2: untracked reloads, per-prompt lists, one lock, current modules, engine, dirty cache.
def _expected_fold(module, base):
    A = module.lora_A["default"].weight.to(DTYPE)
    B = module.lora_B["default"].weight.to(DTYPE)
    return torch.addmm(base, B, A, alpha = module.scaling["default"])


def test_untracked_base_reload_refreshes_P(capsys, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    model, llm, vllm_model = _make_model(target_modules = ("q_proj",))
    req = _req(model)
    module = _lora_modules(model)[0]
    # vLLM load_weights / .data writes do not bump the view's _version.
    with torch.no_grad():
        for p in vllm_model.parameters(): p.data.add_(1.0)
    assert req.state.is_valid_for(model)
    new_base = _snapshot(vllm_model)
    new_q = module.base_layer.weight.detach().clone()
    llm.generate(["hi"], lora_request = req)
    assert llm.calls[-1][1] is None
    folded_q = llm.calls[-1][2][0][:Q]
    assert torch.equal(folded_q, _expected_fold(module, new_q))
    _assert_bitwise(new_base, vllm_model)
    assert "refreshed the merged-rollout pristine copy" in capsys.readouterr().out


def test_refresh_check_is_a_no_op_when_unchanged(monkeypatch):
    model, llm, vllm_model = _make_model()
    state = prepare_merged_rollout(model)
    copies = []
    real = vllm_utils._merged_rollout_refresh_pristine
    monkeypatch.setattr(vllm_utils, "_merged_rollout_refresh_pristine", lambda s: copies.append(real(s)))
    for _ in range(3):
        with merged_rollout(state): pass
    assert copies == [False, False, False]


def test_per_prompt_list_of_one_state_folds_once(_isolate):
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    req = _req(model)
    llm.generate(["a", "b"], lora_request = [req, _req(model)])
    kind, seen_request, seen = llm.calls[-1]
    assert seen_request is None and _folded(before, seen)
    assert len(llm.resets) == 2
    _assert_bitwise(before, vllm_model)


@pytest.mark.parametrize("container", [list, tuple])
def test_per_prompt_mixed_list_converts_sentinels(container, _isolate):
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    req = _req(model)
    other = _isolate.LoRARequest("x", 99)
    llm.generate(["a", "b", "c"], lora_request = container([req, None, other]))
    kind, seen_request, seen = llm.calls[-1]
    assert type(seen_request) is container
    assert type(seen_request[0]) is _isolate.LoRARequest and seen_request[0].lora_tensors
    assert seen_request[1] is None and seen_request[2] is other
    assert not any(isinstance(x, _MergedLoRARequest) for x in seen_request)
    assert not _folded(before, seen)
    _assert_bitwise(before, vllm_model)


def test_plain_call_waits_for_a_fold_on_another_thread():
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    in_a, release_a, seen = threading.Event(), threading.Event(), {}

    class SlowLLM(_FakeLLM):
        def generate(self, prompts, sampling_params = None, *, use_tqdm = True, lora_request = None):
            if prompts[0] == "A": in_a.set(); release_a.wait(5)
            seen[prompts[0]] = _snapshot(vllm_model)
            return ["out"]
    llm = SlowLLM(vllm_model)
    install_merged_rollout_engine_wrapper(llm)
    model.vllm_engine = llm
    req = _req(model)
    ta = threading.Thread(target = lambda: llm.generate(["A"], lora_request = req)); ta.start(); in_a.wait(5)
    tb = threading.Thread(target = lambda: llm.generate(["B"], lora_request = None)); tb.start(); time.sleep(0.3)
    assert "B" not in seen
    release_a.set(); ta.join(); tb.join()
    assert _folded(before, seen["A"])
    assert not _folded(before, seen["B"])


def test_prepare_never_snapshots_folded_weights():
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    state = prepare_merged_rollout(model)
    inside, release, built = threading.Event(), threading.Event(), {}
    def outer():
        with merged_rollout(state):
            inside.set(); release.wait(5)
    def other():
        model._unsloth_merged_rollout_state = None
        built["state"] = prepare_merged_rollout(model)
    ta = threading.Thread(target = outer); ta.start(); inside.wait(5)
    tb = threading.Thread(target = other); tb.start(); time.sleep(0.3)
    assert "state" not in built
    release.set(); ta.join(); tb.join()
    _assert_bitwise(before, vllm_model)
    for _, W, P in built["state"].entries:
        assert torch.equal(W, P)


def test_replaced_lora_layer_invalidates_the_state(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    model, llm, vllm_model = _make_model(target_modules = ("q_proj",))
    state = prepare_merged_rollout(model)
    attn = model.base_model.model.model.layers[0].self_attn
    old = attn.q_proj
    # A new LoRA layer object on the same base weight, with a new B.
    new = copy.copy(old)
    new._modules = dict(old._modules)
    new.lora_B = nn.ModuleDict({"default": nn.Linear(8, Q, bias = False)})
    nn.init.normal_(new.lora_B["default"].weight, std = 0.5)
    attn.q_proj = new
    assert not state.is_valid_for(model)
    base_q = new.base_layer.weight.detach().clone()
    llm.generate(["hi"], lora_request = _MergedLoRARequest(state, _ADAPTER_DIR))
    assert llm.calls[-1][1] is None
    assert torch.equal(llm.calls[-1][2][0][:Q], _expected_fold(new, base_q))


def test_replaced_lora_B_parameter_invalidates_the_state():
    model, llm, vllm_model = _make_model(target_modules = ("q_proj",))
    state = prepare_merged_rollout(model)
    _lora_modules(model)[0].lora_B["default"] = nn.Linear(8, Q, bias = False)
    assert not state.is_valid_for(model)


def test_sentinel_on_another_engine_uses_a_real_lora_request(_isolate):
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    req = _req(model)
    other_model = _FakeVllmModel(2)
    other = install_merged_rollout_engine_wrapper(_FakeLLM(other_model))
    other.generate(["hi"], lora_request = req)
    assert type(other.calls[-1][1]) is _isolate.LoRARequest
    assert llm.calls == [] and llm.resets == []
    _assert_bitwise(before, vllm_model)


@pytest.mark.parametrize("how", ["false", "raise"])
def test_failed_reset_after_restore_blocks_plain_calls_until_it_resets(how):
    model, llm, vllm_model = _make_model()
    req = _req(model)
    n = _failing_reset(llm, how, when = {2, 3})
    llm.generate(["hi"], lora_request = req)
    assert n["n"] == 2
    calls = len(llm.calls)
    with pytest.raises(RuntimeError, match = "prefix cache still holds"):
        llm.generate(["plain"], lora_request = None)
    assert len(llm.calls) == calls and n["n"] == 3
    # The retry works: the plain call runs after the reset, with no extra one.
    llm.generate(["plain"], lora_request = None)
    assert n["n"] == 4
    assert llm.calls[-1][1] is None
    llm.generate(["plain"], lora_request = None)
    assert n["n"] == 4


def test_async_engine_is_not_wrapped_and_keeps_vllm_lora(monkeypatch, _isolate):
    # AsyncLLMEngine.generate is an async generator: a fold around the call would be restored before inference, so such engines stay on vLLM LoRA.
    model, llm, vllm_model = _make_model(wrap = False)

    async def generate(prompts, sampling_params = None, *, lora_request = None):
        yield prompts

    llm.generate = generate
    install_merged_rollout_engine_wrapper(llm)
    assert llm.generate is generate
    assert not getattr(llm, "_unsloth_merged_rollout_wrapped", False)
    assert type(load_lora(model, _ADAPTER_DIR, load_tensors = True)) is _isolate.LoRARequest


def test_engine_without_generate_or_chat_is_not_marked_wrapped(_isolate):
    # load_vllm(use_engine = True) returns an LLMEngine (add_request / step): nothing to wrap.
    model, llm, vllm_model = _make_model(wrap = False)
    class _Engine:
        def add_request(self, *args, **kwargs): pass
        def step(self): return []
    engine = _Engine()
    model.vllm_engine = engine
    install_merged_rollout_engine_wrapper(engine)
    assert not getattr(engine, "_unsloth_merged_rollout_wrapped", False)
    assert type(load_lora(model, _ADAPTER_DIR, load_tensors = True)) is _isolate.LoRARequest


# 13. Attention-only mode: fold attention, keep the rest on vLLM LoRA, never send a folded layer twice.
@pytest.fixture
def _attention_mode(monkeypatch):
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", "attention")


def _is_attention(name):
    return ".self_attn." in name + "."


def test_mode_parsing(monkeypatch):
    monkeypatch.setattr(vllm_utils, "_merged_rollout_auto_platform", lambda: "CUDA is not available")
    for value, mode in (("1", "all"), ("attention", "attention"), ("ATTN", "attention"), ("0", None), ("", None), ("yes", None)):
        monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", value)
        assert vllm_utils._merged_rollout_mode() == mode
        assert vllm_utils._merged_rollout_enabled() == (mode is not None)


def test_attention_mode_folds_only_attention_and_sends_the_rest(_attention_mode, _isolate):
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    down_before = [layer.mlp.down_proj.base_layer.weight.detach().clone() for layer in model.base_model.model.model.layers]
    state = prepare_merged_rollout(model)
    assert state is not None and state.rest
    assert {_is_attention(n) for n in state.folded} == {True}
    assert len(state.entries) == 2 * 4   # 2 layers x q, k, v, o
    llm.generate(["hi"], lora_request = load_lora(model, _ADAPTER_DIR, load_tensors = True))
    kind, sent, seen = llm.calls[-1]
    assert type(sent) is _isolate.LoRARequest
    keys = list(sent.lora_tensors)
    assert keys and all(".mlp.down_proj." in k for k in keys)
    assert not any("self_attn" in k for k in keys)
    # Attention was folded while vLLM ran, down_proj was not; everything is restored after.
    assert not all(torch.equal(a, b) for a, b in zip(before, seen))
    assert all(
        torch.equal(layer.mlp.down_proj.base_layer.weight, d)
        for layer, d in zip(model.base_model.model.model.layers, down_before)
    )
    _assert_bitwise(before, vllm_model)


def test_attention_mode_bit_exact_over_cycles(_attention_mode):
    model, llm, vllm_model = _make_model()
    _run_cycles(model, vllm_model, _safe_cycle, n = 30)


def test_attention_mode_with_only_mlp_lora_uses_plain_lora(_attention_mode, _isolate):
    model, llm, vllm_model = _make_model(target_modules = ("down_proj",))
    request = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    assert type(request) is _isolate.LoRARequest
    assert all(".mlp.down_proj." in k for k in request.lora_tensors)


def test_attention_mode_with_only_attention_lora_sends_no_request(_attention_mode):
    model, llm, vllm_model = _make_model(target_modules = ("q_proj", "o_proj"))
    state = prepare_merged_rollout(model)
    assert state is not None and not state.rest
    llm.generate(["hi"], lora_request = load_lora(model, _ADAPTER_DIR, load_tensors = True))
    assert llm.calls[-1][1] is None


@pytest.mark.parametrize("cause", ["refused", "reset_failed", "mixed_list"])
@pytest.mark.parametrize("name_check", ["on", "off"])
def test_attention_engine_never_gets_attention_lora_it_cannot_serve(cause, name_check, monkeypatch, _attention_mode):
    # vLLM has no attention LoRA: a refused model, failed pre-fold cache reset or mixed per-prompt list must raise, not
    # be dropped, even with name check disabled.
    if name_check == "off": monkeypatch.setenv("UNSLOTH_DISABLE_LORA_NAME_CHECK", "1")
    model, llm, vllm_model = _make_model(lora_bias = True) if cause == "refused" else _make_model()
    llm._unsloth_lora_without_attention = True
    before = _snapshot(vllm_model)
    with pytest.raises(RuntimeError, match = "without LoRA on attention"):
        if cause == "refused":
            load_lora(model, _ADAPTER_DIR, load_tensors = True)
        else:
            request = load_lora(model, _ADAPTER_DIR, load_tensors = True)
            assert isinstance(request, _MergedLoRARequest)
            if cause == "reset_failed":
                _failing_reset(llm, "false", when = {1})
                llm.generate(["hi"], lora_request = request)
            else:
                llm.generate(["hi", "ho"], lora_request = [request, None])
    _assert_bitwise(before, vllm_model)


def test_attention_engine_still_serves_the_unfolded_rest(_attention_mode, _isolate):
    model, llm, vllm_model = _make_model()
    llm._unsloth_lora_without_attention = True
    llm.generate(["hi"], lora_request = load_lora(model, _ADAPTER_DIR, load_tensors = True))
    sent = llm.calls[-1][1]
    assert type(sent) is _isolate.LoRARequest and all(".mlp.down_proj." in k for k in sent.lora_tensors)


def test_target_parameters_refused_only_when_folding_everything(monkeypatch):
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT_RESTORE", "copy")
    model, llm, vllm_model = _make_model()
    model.peft_config["default"].target_parameters = ["mlp.experts.gate_up_proj"]
    targets, reason = _merged_rollout_targets(model)
    assert targets is None and "target_parameters" in reason
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", "attention")
    targets, reason = _merged_rollout_targets(model)
    assert reason is None and {_is_attention(n) for n, _, _ in targets} == {True}


# 14. Exact fold / unfold (default on CUDA): no pristine copy, bit-exact restore, streamed fix-up store.
@_cuda
def test_cuda_exact_mode_keeps_no_pristine_copy():
    model, llm, vllm_model = _make_model(device = "cuda")
    state = prepare_merged_rollout(model)
    assert state is not None and all(P is None for _, _, P in state.entries) and state.host is None


@_cuda
def test_cuda_exact_generate_folds_then_restores_bit_exact(_isolate):
    model, llm, vllm_model = _make_model(device = "cuda")
    before = _snapshot(vllm_model)
    for step in range(20):
        _perturb_adapter(model, step)
        llm.generate(["hi"], lora_request = load_lora(model, _ADAPTER_DIR, load_tensors = True))
        assert llm.calls[-1][1] is None
        assert not all(torch.equal(a, b) for a, b in zip(before, llm.calls[-1][2]))
        state = model._unsloth_merged_rollout_state
        assert state.exact_targets is None and 0 <= state.fixup["bad"] < state.fixup["elements"]
    _assert_bitwise(before, vllm_model)


@_cuda
def test_cuda_exact_attention_mode(monkeypatch, _isolate):
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", "attention")
    model, llm, vllm_model = _make_model(device = "cuda")
    before = _snapshot(vllm_model)
    llm.generate(["hi"], lora_request = load_lora(model, _ADAPTER_DIR, load_tensors = True))
    sent = llm.calls[-1][1]
    assert type(sent) is _isolate.LoRARequest and not any("self_attn" in k for k in sent.lora_tensors)
    _assert_bitwise(before, vllm_model)


@_cuda
def test_cuda_exact_failed_unfold_poisons(monkeypatch):
    model, llm, vllm_model = _make_model(device = "cuda")
    state = prepare_merged_rollout(model)
    import unsloth_zoo.merged_rollout_exact as ex
    def broken(targets, stream = None): raise RuntimeError("Unsloth: exact LoRA unfold checksum mismatch")
    monkeypatch.setattr(ex, "exact_unfold", broken)
    with pytest.raises(RuntimeError, match = "could not restore"):
        with merged_rollout(state): pass
    assert state.poisoned is not None
    with pytest.raises(RuntimeError):
        prepare_merged_rollout(model)


@_cuda
def test_cuda_exact_failed_target_build_keeps_state_usable(monkeypatch):
    # E.g. an OOM casting the adapter factors: nothing was folded, so the original error surfaces, weights stay untouched and the next rollout works.
    import unsloth_zoo.vllm_utils as vu
    model, llm, vllm_model = _make_model(device = "cuda")
    state = prepare_merged_rollout(model)
    before = _snapshot(vllm_model)
    real = vu._merged_rollout_exact_target
    def oom(*args, **kwargs): raise torch.OutOfMemoryError("CUDA out of memory")
    monkeypatch.setattr(vu, "_merged_rollout_exact_target", oom)
    with pytest.raises(torch.OutOfMemoryError):
        with merged_rollout(state): pass
    assert state.poisoned is None
    _assert_bitwise(before, vllm_model)
    monkeypatch.setattr(vu, "_merged_rollout_exact_target", real)
    with merged_rollout(state): pass
    _assert_bitwise(before, vllm_model)


# 15. MoE expert LoRA (PEFT target_parameters) folded by the exact kernel.
class _Experts(nn.Module):
    def __init__(self, E, H, I, transposed):
        super().__init__()
        self.is_transposed = transposed
        shape_gu, shape_d = ((E, H, 2 * I), (E, I, H)) if transposed else ((E, 2 * I, H), (E, H, I))
        self.gate_up_proj = nn.Parameter(torch.randn(shape_gu) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(shape_d) * 0.02)


class _MoeBlock(nn.Module):
    def __init__(self, E, H, I, transposed):
        super().__init__()
        self.experts = _Experts(E, H, I, transposed)


class _MoeLayer(nn.Module):
    def __init__(self, E, H, I, transposed):
        super().__init__()
        self.self_attn = _Attn()
        self.mlp = _MoeBlock(E, H, I, transposed)


class _MoeTiny(nn.Module):
    def __init__(self, transposed):
        super().__init__()
        self.config = _Config(model_type = "tiny_moe", tie_word_embeddings = False)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_MoeLayer(4, H, 32, transposed) for _ in range(2)])


def _make_moe(transposed = False):
    torch.manual_seed(0)
    base = _MoeTiny(transposed).cuda()
    for p in base.parameters():
        p.data = p.data.to(DTYPE); p.requires_grad_(False)
    shared = [p for p in base.parameters()]
    config = LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "o_proj"],
                        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"], lora_dropout = 0.0)
    model = get_peft_model(base, config)
    g = torch.Generator().manual_seed(1)
    for name, p in model.named_parameters():
        if "lora_B" in name:
            p.data = (torch.randn(p.shape, generator = g) * 0.05).to(p.device, p.dtype)
    vllm_model = nn.Module()
    vllm_model.weights = nn.ParameterList([nn.Parameter(t, requires_grad = False) for t in shared])
    llm = _FakeLLM(vllm_model)
    install_merged_rollout_engine_wrapper(llm)
    model.vllm_engine = llm
    return model, llm, vllm_model


def _expert_oracle(module, W0, grouped = False):
    # PEFT's own per-expert delta formula, fp64, from the W-dtype-cast factors the fold uses.
    E = W0.shape[0]
    A = module.lora_A["default"].weight.to(W0.dtype).double()
    B = module.lora_B["default"].weight.to(W0.dtype).double()
    A = A.reshape(E, -1, A.shape[-1])
    # grouped_by_expert (UNSLOTH_MOE_LORA_B_LAYOUT): B_e is the e-th block of r columns.
    B = B.reshape(B.shape[0], E, -1).permute(0, 2, 1) if grouped else B.reshape(B.shape[0], -1, E)
    # PEFT 0.18 has no swap flag: its param is always [E, in, out].
    eq = "o r e, e r i -> e o i" if getattr(module, "_did_swap_in_out_features", False) else "o r e, e r i -> e i o"
    delta = torch.einsum(eq.replace(" ", ""), B, A) * module.scaling["default"]
    return (W0.float() + delta.float()).to(W0.dtype)


@_cuda
@pytest.mark.parametrize("layout", ["rank_major", "grouped_by_expert"])
@pytest.mark.parametrize("transposed", [False, True])
def test_cuda_exact_folds_moe_experts(transposed, layout, monkeypatch):
    from unsloth_zoo.temporary_patches import moe_utils
    monkeypatch.setattr(moe_utils, "moe_lora_b_layout_for_wrapper", lambda wrapper, adapter_name = None: layout)
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    model, llm, vllm_model = _make_moe(transposed)
    state = prepare_merged_rollout(model)
    assert state is not None, model._unsloth_merged_rollout_state.reason
    experts = [(m, W) for m, W, _ in state.entries if vllm_utils._merged_rollout_is_param_wrapper(m)]
    assert len(experts) == 4   # 2 layers x gate_up, down
    before = _snapshot(vllm_model)
    W0 = [W.detach().clone() for _, W in experts]
    with merged_rollout(state):
        for (m, W), w0 in zip(experts, W0):
            want = _expert_oracle(m, w0, grouped = layout == "grouped_by_expert")
            assert (W.view(torch.int16).int() - want.view(torch.int16).int()).abs().max().item() <= 1
            assert not torch.equal(W, w0)
    _assert_bitwise(before, vllm_model)


@_cuda
def test_moe_experts_refused_when_exact_mode_is_off_for_the_targets(monkeypatch):
    # e.g. folded weights on two devices: the copy fold is 2-D only, so experts stay on vLLM LoRA.
    model, llm, vllm_model = _make_moe()
    monkeypatch.setattr(vllm_utils, "_merged_rollout_use_exact", lambda targets: False)
    assert prepare_merged_rollout(model) is None
    assert "exact fold" in model._unsloth_merged_rollout_state.reason


@_cuda
def test_moe_experts_refused_without_the_exact_fold(monkeypatch):
    model, llm, vllm_model = _make_moe()
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT_RESTORE", "copy")
    targets, reason = _merged_rollout_targets(model)
    assert targets is None and "exact fold" in reason


@_cuda
def test_cuda_failed_self_check_falls_back_to_copy(monkeypatch, capsys):
    import unsloth_zoo.merged_rollout_exact as ex
    monkeypatch.setattr(ex, "_SELF_CHECK", {})
    monkeypatch.setattr(ex, "_self_check", lambda device, dtype: "fold is 3 ulp from the reference")
    model, llm, vllm_model = _make_model(device = "cuda")
    state = prepare_merged_rollout(model)
    assert state is not None and all(P is not None for _, _, P in state.entries)
    assert "self-check failed" in capsys.readouterr().out


def test_exact_mode_needs_one_device(monkeypatch):
    # Targets split across devices (a model-parallel training model) take the copy path.
    import unsloth_zoo.merged_rollout_exact as ex
    monkeypatch.setattr(ex, "exact_merge_available", lambda device, dtype = None: True)
    one = [(None, None, torch.empty(2, dtype = DTYPE)), (None, None, torch.empty(2, dtype = DTYPE))]
    two = [one[0], (None, None, torch.empty(2, dtype = DTYPE, device = "meta"))]
    assert vllm_utils._merged_rollout_use_exact(one) is True
    assert vllm_utils._merged_rollout_use_exact(two) is False


# Automatic default (variable unset): only the exact fold, never the pinned copy; no MoE experts; an engine the load-time gate declined stays silent.
@pytest.fixture
def _automatic(monkeypatch):
    monkeypatch.setattr(vllm_utils, "_merged_rollout_auto_platform", lambda: None)
    monkeypatch.delenv("UNSLOTH_VLLM_MERGED_ROLLOUT", raising = False)


def test_automatic_refuses_the_pinned_copy(_automatic, _isolate, monkeypatch, capsys):
    monkeypatch.setattr(vllm_utils, "_merged_rollout_use_exact", lambda targets: False)
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    request = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    assert type(request) is _isolate.LoRARequest
    out = capsys.readouterr().out
    assert "(automatic) are not used" in out and "does not pin a host copy" in out
    assert getattr(model._unsloth_merged_rollout_state, "reason", "").startswith("the exact in-place fold is unavailable")
    _assert_bitwise(before, vllm_model)


def test_forced_still_uses_the_pinned_copy(_isolate, monkeypatch):
    monkeypatch.setattr(vllm_utils, "_merged_rollout_use_exact", lambda targets: False)
    model, llm, vllm_model = _make_model()
    assert isinstance(load_lora(model, _ADAPTER_DIR, load_tensors = True), _MergedLoRARequest)


def test_automatic_silent_when_the_engine_was_not_wrapped(_automatic, _isolate, capsys):
    model, llm, vllm_model = _make_model(wrap = False)
    request = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    assert type(request) is _isolate.LoRARequest
    assert "merged" not in capsys.readouterr().out.lower()


def test_automatic_refuses_moe_expert_lora(_automatic, _isolate, monkeypatch):
    model, llm, vllm_model = _make_model()
    real = vllm_utils._merged_rollout_targets
    def with_expert(m):
        targets, reason = real(m)
        name, module, W = targets[0]
        monkeypatch.setattr(module, "parameter_name", "gate_up_proj", raising = False)
        monkeypatch.setattr(module, "get_param", lambda: W, raising = False)
        return targets, reason
    monkeypatch.setattr(vllm_utils, "_merged_rollout_targets", with_expert)
    assert type(load_lora(model, _ADAPTER_DIR, load_tensors = True)) is _isolate.LoRARequest
    assert "does not fold MoE expert LoRA" in model._unsloth_merged_rollout_state.reason


def test_automatic_folds_with_the_exact_fold(_automatic, _isolate, monkeypatch):
    # CPU stand-in: the exact path is only on CUDA, so the eligibility verdict is checked here
    # and the real fold / restore is in test_merged_rollout_auto_gpu.py.
    calls = []
    monkeypatch.setattr(vllm_utils, "_merged_rollout_use_exact", lambda targets: calls.append(len(targets)) or True)
    model, llm, vllm_model = _make_model()
    state = vllm_utils.prepare_merged_rollout(model)
    assert state is not None and state.entries[0][2] is None and calls


@_cuda
def test_cuda_automatic_default_engages_exact_fold_and_kill_switch_stops_it(monkeypatch, _isolate):
    # The real platform gate (Linux, NVIDIA CUDA, Triton); only a missing vLLM is stood in for.
    uname = getattr(vllm_utils.os, "uname", None)  # not on native Windows
    if torch.version.hip is not None or not sys.platform.startswith("linux") \
            or (uname is not None and "microsoft" in uname().release.lower()):
        pytest.skip("the automatic default is off on ROCm, Windows and WSL")
    if "vllm_version" not in vars(vllm_utils):
        monkeypatch.setattr(vllm_utils, "vllm_version", "0.19.1", raising = False)
    vllm_utils._merged_rollout_auto_platform.cache_clear()
    monkeypatch.delenv("UNSLOTH_VLLM_MERGED_ROLLOUT", raising = False)
    assert vllm_utils._merged_rollout_auto_platform() is None
    assert vllm_utils._merged_rollout_mode() == "all"
    model, llm, vllm_model = _make_model(device = "cuda")
    before = _snapshot(vllm_model)
    folds = vllm_utils._MERGED_ROLLOUT_STATS["folds"]
    for step in range(5):
        _perturb_adapter(model, step)
        llm.generate(["hi"], lora_request = load_lora(model, _ADAPTER_DIR, load_tensors = True))
        assert llm.calls[-1][1] is None and _folded(before, llm.calls[-1][2])
    assert vllm_utils._MERGED_ROLLOUT_STATS["folds"] == folds + 5
    assert all(P is None for _, _, P in model._unsloth_merged_rollout_state.entries)
    _assert_bitwise(before, vllm_model)
    # Kill switch: "0" on the same engine sends a real LoRARequest and folds nothing.
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", "0")
    request = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    assert type(request) is _isolate.LoRARequest
    llm.generate(["hi"], lora_request = request)
    assert vllm_utils._MERGED_ROLLOUT_STATS["folds"] == folds + 5
    assert not _folded(before, llm.calls[-1][2])
    _assert_bitwise(before, vllm_model)
    vllm_utils._merged_rollout_auto_platform.cache_clear()


# vllm_rollout_scope: one fold / one LoRA request for every call of a multi-turn rollout.
def _turns(llm, model, n = 3):
    for _ in range(n):
        llm.generate(["turn"], lora_request = load_lora(model, _ADAPTER_DIR, load_tensors = True))


def test_rollout_scope_folds_once_and_resets_twice_over_three_turns():
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    folds = vllm_utils._MERGED_ROLLOUT_STATS["folds"]
    _turns(llm, model)
    assert vllm_utils._MERGED_ROLLOUT_STATS["folds"] - folds == 3 and len(llm.resets) == 6
    per_call = [c[2] for c in llm.calls]
    llm.calls.clear(); llm.resets.clear()

    folds = vllm_utils._MERGED_ROLLOUT_STATS["folds"]
    with vllm_utils.vllm_rollout_scope(llm):
        _turns(llm, model)
        # Held between turns: the training base still carries the fold until the scope closes.
        assert any(not torch.equal(a, b) for a, b in zip(before, vllm_model.parameters()))
    assert vllm_utils._MERGED_ROLLOUT_STATS["folds"] - folds == 1
    assert len(llm.resets) == 2
    assert all(torch.equal(a, b) for a, b in zip(before, llm.resets[0]))   # before the fold
    assert all(torch.equal(a, b) for a, b in zip(before, llm.resets[1]))   # after the restore
    # Every turn sampled the same folded weights as the per-call path, bit for bit.
    for (_, req, seen), ref in zip(llm.calls, per_call):
        assert req is None
        assert all(torch.equal(a, b) for a, b in zip(seen, ref))
    _assert_bitwise(before, vllm_model)
    assert model._unsloth_merged_rollout_state.depth == 0
    assert getattr(llm, "_unsloth_rollout_scope", None) is None


def test_rollout_scope_base_call_inside_releases_the_fold():
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    with vllm_utils.vllm_rollout_scope(llm):
        _turns(llm, model, 1)
        real = object()
        llm.generate(["base"], lora_request = real)
        assert llm.calls[-1][1] is real
        assert all(torch.equal(a, b) for a, b in zip(before, llm.calls[-1][2]))   # base weights
        assert len(llm.resets) == 2
        _turns(llm, model, 1)   # folds again
        assert any(not torch.equal(a, b) for a, b in zip(before, llm.calls[-1][2]))
    assert len(llm.resets) == 4
    _assert_bitwise(before, vllm_model)


def test_rollout_scope_keeps_chat_nested_generate_folded():
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    with vllm_utils.vllm_rollout_scope(llm):
        for _ in range(2):
            llm.chat(["hi"], None, True, load_lora(model, _ADAPTER_DIR, load_tensors = True))
        assert len(llm.resets) == 1
    for _, req, seen in llm.calls:
        assert req is None
        assert any(not torch.equal(a, b) for a, b in zip(before, seen))
    assert len(llm.resets) == 2
    _assert_bitwise(before, vllm_model)


def test_rollout_scope_exception_restores_and_resets():
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    with pytest.raises(ValueError):
        with vllm_utils.vllm_rollout_scope(llm):
            _turns(llm, model, 2)
            raise ValueError("tool crashed")
    assert len(llm.resets) == 2
    _assert_bitwise(before, vllm_model)
    assert getattr(llm, "_unsloth_rollout_scope", None) is None
    # The next rollout starts clean.
    _turns(llm, model, 1)
    _assert_bitwise(before, vllm_model)


def test_rollout_scope_is_reentrant():
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    with vllm_utils.vllm_rollout_scope(llm):
        with vllm_utils.vllm_rollout_scope(llm):
            _turns(llm, model, 2)
        assert any(not torch.equal(a, b) for a, b in zip(before, vllm_model.parameters()))
        _turns(llm, model, 1)
    assert len(llm.resets) == 2
    _assert_bitwise(before, vllm_model)


def test_rollout_scope_reuses_one_lora_request_on_the_vllm_lora_path(monkeypatch, _isolate):
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", "0")
    model, llm, vllm_model = _make_model()
    outside = [load_lora(model, _ADAPTER_DIR, load_tensors = True) for _ in range(2)]
    assert outside[0].lora_int_id != outside[1].lora_int_id
    with vllm_utils.vllm_rollout_scope(llm):
        inside = [load_lora(model, _ADAPTER_DIR, load_tensors = True) for _ in range(3)]
    assert all(type(r) is _isolate.LoRARequest for r in inside)
    assert inside[0] is inside[1] is inside[2]
    after = load_lora(model, _ADAPTER_DIR, load_tensors = True)
    assert after.lora_int_id not in {inside[0].lora_int_id} | {r.lora_int_id for r in outside}


def test_rollout_scope_reuses_the_rest_request_in_attention_mode(monkeypatch, _isolate):
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", "attention")
    model, llm, vllm_model = _make_model()
    llm._unsloth_lora_without_attention = True
    with vllm_utils.vllm_rollout_scope(llm):
        _turns(llm, model, 3)
    rest = [c[1] for c in llm.calls]
    assert type(rest[0]) is _isolate.LoRARequest
    assert rest[0] is rest[1] is rest[2]
    assert not any(".self_attn." in k for k in rest[0].lora_tensors)


# A mixed per-prompt list, another engine's request or a base call after a held fold: release it before the call.
_SECOND_MODELS = []


def _second_engine_req():
    model2, _, _ = _make_model()
    _SECOND_MODELS.append(model2)   # the request holds the model weakly
    return _req(model2)


@pytest.mark.parametrize("shape", ["sentinel_none", "none_sentinel", "other_state", "other_engine"])
def test_rollout_scope_lora_fallback_paths_release_the_fold(shape, _isolate):
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    with vllm_utils.vllm_rollout_scope(llm):
        _turns(llm, model, 1)
        assert _folded(before, llm.calls[-1][2])
        req = _req(model)
        if shape == "sentinel_none": request = [req, None]
        elif shape == "none_sentinel": request = (None, req)
        elif shape == "other_state": request = [req, _second_engine_req()]
        else: request = _second_engine_req()
        llm.generate(["a", "b"], lora_request = request)
        kind, seen_request, seen = llm.calls[-1]
        # The adapter prompts carry the full vLLM LoRA, so the weights under them must be the base.
        seen_list = seen_request if isinstance(seen_request, (list, tuple)) else [seen_request]
        assert any(type(x) is _isolate.LoRARequest and x.lora_tensors for x in seen_list)
        assert not _folded(before, seen)
        assert len(llm.resets) == 2   # before the fold, after the release
        _turns(llm, model, 1)   # folds again
        assert _folded(before, llm.calls[-1][2])
    assert len(llm.resets) == 4
    _assert_bitwise(before, vllm_model)


def test_rollout_scope_mixed_chat_releases_and_nested_generate_stays_base(_isolate):
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    with vllm_utils.vllm_rollout_scope(llm):
        llm.chat(["hi"], None, True, _req(model))
        n = len(llm.calls)
        llm.chat(["a", "b"], None, True, [_req(model), None])
        assert len(llm.calls) == n + 2   # chat + its nested generate
        for kind, seen_request, seen in llm.calls[n:]:
            assert type(seen_request[0]) is _isolate.LoRARequest and seen_request[1] is None
            assert not _folded(before, seen)
    _assert_bitwise(before, vllm_model)


@pytest.mark.parametrize("how", ["false", "raise"])
@pytest.mark.parametrize("call", ["base", "mixed", "other_engine"])
def test_rollout_scope_release_refuses_when_the_reset_fails_twice(call, how, _isolate):
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    with vllm_utils.vllm_rollout_scope(llm):
        _turns(llm, model, 1)
        n_calls = len(llm.calls)
        other = _second_engine_req()
        _failing_reset(llm, how, when = {1, 2})   # the release's reset and the retry
        with pytest.raises(RuntimeError, match = "prefix cache"):
            if call == "base": llm.generate(["base"])
            elif call == "mixed": llm.generate(["a", "b"], lora_request = [_req(model), None])
            else: llm.generate(["a"], lora_request = other)
        # Refused: nothing ran on a cache holding the fold's KV under base hashes.
        assert len(llm.calls) == n_calls
        _assert_bitwise(before, vllm_model)
        assert llm._unsloth_merged_rollout_dirty
        # The next call resets first, then runs on the base weights.
        llm.generate(["base"])
        assert not _folded(before, llm.calls[-1][2])
        assert not llm._unsloth_merged_rollout_dirty
    _assert_bitwise(before, vllm_model)


@pytest.mark.parametrize("how", ["false", "raise"])
def test_rollout_scope_release_retries_a_failed_reset_before_the_base_call(how):
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    with vllm_utils.vllm_rollout_scope(llm):
        _turns(llm, model, 1)
        n = _failing_reset(llm, how, when = {1})   # only the release's reset fails
        llm.generate(["base"])
        assert n["n"] == 2   # retried before the call
        assert not _folded(before, llm.calls[-1][2])
        assert not llm._unsloth_merged_rollout_dirty
    _assert_bitwise(before, vllm_model)


# load_lora(path) after save_lora(path), as the GRPO notebooks do: the folder holding the live adapter is served
# from the fold; any difference (or a change after load_lora) keeps vLLM LoRA on the folder.
def _save_adapter(model, directory, lora_alpha = 16, nudge = 0.0):
    import json, os
    from safetensors.torch import save_file
    os.makedirs(directory, exist_ok = True)
    state = {
        k.replace(".default", ""): v.detach().to(torch.bfloat16).clone()
        for k, v in model.state_dict().items() if ".lora_A." in k or ".lora_B." in k
    }
    if nudge:
        key = next(k for k in state if ".lora_B." in k)
        state[key] = state[key] + nudge
    save_file(state, os.path.join(directory, "adapter_model.safetensors"))
    with open(os.path.join(directory, "adapter_config.json"), "w") as f:
        json.dump({"r": 8, "lora_alpha": lora_alpha, "peft_type": "LORA"}, f)


@pytest.fixture
def _saved_dir(monkeypatch, tmp_path):
    import json, os
    monkeypatch.setattr(vllm_utils, "_SAVED_ADAPTER_MATCH", {}, raising = False)
    monkeypatch.setattr(vllm_utils, "_saved_adapter_lora_keys", lambda d: [])
    monkeypatch.setattr(
        vllm_utils, "get_peft_config",
        lambda d: json.load(open(os.path.join(d, "adapter_config.json"))),
    )
    return str(tmp_path / "grpo_saved_lora")


def test_saved_live_adapter_path_is_served_folded(_saved_dir):
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    _save_adapter(model, _saved_dir)
    request = load_lora(model, _saved_dir)
    assert isinstance(request, vllm_utils._SavedAdapterMergedRequest)
    llm.generate(["hi"], lora_request = request)
    _, seen_request, seen = llm.calls[-1]
    assert seen_request is None
    assert any(not torch.equal(a, b) for a, b in zip(before, seen))
    _assert_bitwise(before, vllm_model)
    # Same result as the load_tensors = True request GRPO uses.
    llm.generate(["hi"], lora_request = load_lora(model, _saved_dir, load_tensors = True))
    assert all(torch.equal(a, b) for a, b in zip(seen, llm.calls[-1][2]))


@pytest.mark.parametrize("change", ["nudge", "alpha"])
def test_saved_adapter_that_differs_uses_vllm_lora(_saved_dir, _isolate, change):
    model, llm, vllm_model = _make_model()
    _save_adapter(model, _saved_dir, **({"nudge": 1.0} if change == "nudge" else {"lora_alpha": 32}))
    request = load_lora(model, _saved_dir)
    assert type(request) is _isolate.LoRARequest
    assert request.lora_path == _saved_dir


def test_adapter_changed_after_load_lora_serves_the_folder(_saved_dir, _isolate):
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    _save_adapter(model, _saved_dir)
    request = load_lora(model, _saved_dir)
    assert isinstance(request, vllm_utils._SavedAdapterMergedRequest)
    with torch.no_grad():   # more training after load_lora: optimizer steps update the parameters in place
        for m in _lora_modules(model):
            m.lora_B["default"].weight.add_(0.02)
    for _ in range(2):
        llm.generate(["hi"], lora_request = request)
        _, seen_request, seen = llm.calls[-1]
        assert type(seen_request) is _isolate.LoRARequest and seen_request.lora_path == _saved_dir
        assert all(torch.equal(a, b) for a, b in zip(before, seen))
    assert llm.calls[-1][1] is llm.calls[-2][1]   # one request id for the folder
    # A new load_lora sees the mismatch; saving again brings the fold back.
    assert type(load_lora(model, _saved_dir)) is _isolate.LoRARequest
    _save_adapter(model, _saved_dir)
    assert isinstance(load_lora(model, _saved_dir), vllm_utils._SavedAdapterMergedRequest)


def test_folder_rewritten_after_load_lora_serves_the_folder(_saved_dir, _isolate):
    import os, time
    model, llm, vllm_model = _make_model()
    _save_adapter(model, _saved_dir)
    request = load_lora(model, _saved_dir)
    time.sleep(0.01)
    _save_adapter(model, _saved_dir, nudge = 1.0)
    os.utime(os.path.join(_saved_dir, "adapter_model.safetensors"))
    llm.generate(["hi"], lora_request = request)
    assert type(llm.calls[-1][1]) is _isolate.LoRARequest


def test_saved_adapter_kill_switch_keeps_vllm_lora(monkeypatch, _saved_dir, _isolate):
    monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", "0")
    model, llm, vllm_model = _make_model()
    _save_adapter(model, _saved_dir)
    assert type(load_lora(model, _saved_dir)) is _isolate.LoRARequest


@pytest.mark.parametrize("held", [False, True])
def test_rescaled_adapter_serves_the_folder(_saved_dir, _isolate, held):
    # set_scale changes the fold's scaling but not the tensors or peft_config.
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    _save_adapter(model, _saved_dir)
    request = load_lora(model, _saved_dir)
    assert isinstance(request, vllm_utils._SavedAdapterMergedRequest)
    for m in _lora_modules(model):
        m.scaling["default"] *= 2.0
    if not held:
        assert type(load_lora(model, _saved_dir)) is _isolate.LoRARequest
        return
    llm.generate(["hi"], lora_request = request)
    _, seen_request, seen = llm.calls[-1]
    assert type(seen_request) is _isolate.LoRARequest and seen_request.lora_path == _saved_dir
    assert all(torch.equal(a, b) for a, b in zip(before, seen))


@pytest.mark.parametrize("held", [False, True])
def test_replaced_adapter_parameter_serves_the_folder(_saved_dir, _isolate, held):
    # The replacement carries the same _version as the one it replaces, so only its identity tells them apart.
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    _save_adapter(model, _saved_dir)
    request = load_lora(model, _saved_dir)
    assert isinstance(request, vllm_utils._SavedAdapterMergedRequest)
    m = _lora_modules(model)[0]
    old = m.lora_B["default"].weight
    new = nn.Parameter(torch.ones_like(old))
    # peft 0.19 initialises lora_B in place (_version 2), peft 0.22 does not (0): match whichever it is.
    while new._version < old._version:
        torch.autograd.graph.increment_version(new)
    m.lora_B["default"].weight = new
    assert m.lora_B["default"].weight._version == old._version
    if not held:
        assert type(load_lora(model, _saved_dir)) is _isolate.LoRARequest
        return
    llm.generate(["hi"], lora_request = request)
    _, seen_request, seen = llm.calls[-1]
    assert type(seen_request) is _isolate.LoRARequest and seen_request.lora_path == _saved_dir
    assert all(torch.equal(a, b) for a, b in zip(before, seen))


@pytest.mark.parametrize("call", ["attention_rest", "mixed_list"])
def test_saved_adapter_folder_is_never_written(monkeypatch, _saved_dir, _isolate, call):
    # Tensor requests (attention-mode rest, mixed-list fallback) must not write the user's (read-only) folder.
    import os, stat
    if call == "attention_rest": monkeypatch.setenv("UNSLOTH_VLLM_MERGED_ROLLOUT", "attention")
    model, llm, vllm_model = _make_model()
    before = _snapshot(vllm_model)
    _save_adapter(model, _saved_dir)
    config_path = os.path.join(_saved_dir, "adapter_config.json")
    with open(config_path, "rb") as f: config_bytes = f.read()
    stamp = vllm_utils._saved_adapter_stamp(_saved_dir)
    request = load_lora(model, _saved_dir)
    assert isinstance(request, vllm_utils._SavedAdapterMergedRequest)
    os.chmod(_saved_dir, stat.S_IRUSR | stat.S_IXUSR)
    try:
        for _ in range(2):
            if call == "mixed_list":
                llm.generate(["a", "b"], lora_request = [request, None])
                sent = llm.calls[-1][1][0]
                assert type(sent) is _isolate.LoRARequest and sent.lora_tensors
            llm.generate(["hi"], lora_request = request)
            _, sent, seen = llm.calls[-1]
            if call == "attention_rest":
                assert type(sent) is _isolate.LoRARequest
                assert sent.lora_tensors and all(".mlp.down_proj." in k for k in sent.lora_tensors)
            else:
                assert sent is None
            assert _folded(before, seen)
        assert request.path_request is None
    finally:
        os.chmod(_saved_dir, stat.S_IRWXU)
    with open(config_path, "rb") as f: assert f.read() == config_bytes
    assert vllm_utils._saved_adapter_stamp(_saved_dir) == stamp
    _assert_bitwise(before, vllm_model)


def test_saved_adapter_that_differs_prepares_no_fold(_saved_dir, _isolate):
    # Another adapter's folder is served by vLLM LoRA, with no fold prepared.
    model, llm, vllm_model = _make_model()
    _save_adapter(model, _saved_dir, lora_alpha = 32)
    assert type(load_lora(model, _saved_dir)) is _isolate.LoRARequest
    assert getattr(model, "_unsloth_merged_rollout_state", None) is None
    _save_adapter(model, _saved_dir)
    assert isinstance(load_lora(model, _saved_dir), vllm_utils._SavedAdapterMergedRequest)
    assert isinstance(model._unsloth_merged_rollout_state, _MergedRolloutState)
