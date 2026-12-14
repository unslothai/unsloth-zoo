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

"""CPU torch.compile default: selection, the step-count gate, eager fallback, parity."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


_TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"


def _tiny_model():
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(_TINY, dtype = torch.float32, attn_implementation = "sdpa")
    except Exception as error:  # offline without the tiny model cached
        pytest.skip(f"{_TINY} unavailable: {error}")


def test_cpu_compile_auto_selection(monkeypatch):
    from unsloth_zoo.cpu import loader
    import transformers
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE", raising = False)
    monkeypatch.setattr(loader, "_windows_host", lambda: False)
    dense = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4, vocab_size = 64))
    assert loader._cpu_compile_wanted(dense) == "auto"
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE", "0")
    assert loader._cpu_compile_wanted(dense) is None
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE", "1")
    assert loader._cpu_compile_wanted(dense) == "explicit"
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE")
    dense.config.quantization_config = {"quant_method": "bitsandbytes"}
    assert loader._cpu_compile_wanted(dense) is None  # quantized: eager
    moe = transformers.MixtralForCausalLM(transformers.MixtralConfig(
        hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 4, vocab_size = 64,
        num_local_experts = 2, num_key_value_heads = 2))
    assert loader._cpu_compile_wanted(moe) is None  # not on the allowlist


def _tiny(cls, config_cls, **extra):
    return cls(config_cls(**{**dict(hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
                                    num_key_value_heads = 2, vocab_size = 64, head_dim = 8), **extra}))


def test_cpu_compile_auto_admits_gemma3_text_only_where_it_pays(monkeypatch):
    """Gemma 3 text (7% less per LoRA step on x86 / Arm) is auto; families that matched eager but saved less stay
    eager; a dropout config stays eager (compiled and eager draw different masks); Windows stays eager."""
    from unsloth_zoo.cpu import loader
    import transformers
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE", raising = False)
    monkeypatch.setattr(loader, "_windows_host", lambda: False)
    gemma3 = _tiny(transformers.Gemma3ForCausalLM, transformers.Gemma3TextConfig)
    assert loader._cpu_compile_wanted(gemma3) == "auto"
    for cls, config_cls in ((transformers.Gemma2ForCausalLM, transformers.Gemma2Config),
                            (transformers.GraniteForCausalLM, transformers.GraniteConfig)):
        assert loader._cpu_compile_wanted(_tiny(cls, config_cls)) is None
    dropout = _tiny(transformers.LlamaForCausalLM, transformers.LlamaConfig, attention_dropout = 0.1)
    assert loader._cpu_compile_wanted(dropout) is None
    monkeypatch.setattr(loader, "_windows_host", lambda: True)
    assert loader._cpu_compile_wanted(gemma3) is None
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE", "1")
    assert loader._cpu_compile_wanted(gemma3) == "explicit"


@pytest.mark.parametrize("build, eager", [("win-amd64", True), ("win32", True), ("win-arm64", False)])
def test_windows_x64_stays_eager_windows_on_arm_takes_the_gate(monkeypatch, build, eager):
    """Windows x64 measured slower compiled, Windows on Arm faster: auto mode and its gate run there as on Linux."""
    import functools
    import platform
    import sysconfig
    from unsloth_zoo.cpu import loader, runtime
    import transformers
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE", raising = False)
    monkeypatch.setattr(loader.sys, "platform", "win32")
    monkeypatch.setattr(runtime, "cpu_machine", functools.cache(runtime.cpu_machine.__wrapped__))
    monkeypatch.setattr(sysconfig, "get_platform", lambda: build)
    # Emulated x64 Python on an Arm laptop: platform.machine() names the CPU, the build decides.
    monkeypatch.setattr(platform, "machine", lambda: "ARM64")
    assert loader._windows_host() is eager
    qwen3 = _tiny(transformers.Qwen3ForCausalLM, transformers.Qwen3Config)
    assert loader._cpu_compile_wanted(qwen3) == (None if eager else "auto")


def test_compile_layers_finds_gemma3_text_decoder(monkeypatch):
    """transformers 4.x Gemma3ForCausalLM declares base_model_prefix "language_model" but keeps its decoder in
    `model`: compile_cpu_layers compiled 0 layers there, even under UNSLOTH_CPU_COMPILE=1."""
    from unsloth_zoo.cpu import loader
    import transformers
    model = _tiny(transformers.Gemma3ForCausalLM, transformers.Gemma3TextConfig)
    compiled = []
    monkeypatch.setattr(torch.nn.Module, "compile", lambda self, *a, **k: compiled.append(self))
    monkeypatch.setattr(loader, "_fall_back_to_eager_on_compile_error", lambda layers: None)
    assert loader._compile_layers(model) == len(model.model.layers) == 2
    assert compiled == list(model.model.layers)


def _tiny_gemma3():
    import transformers
    return _tiny(transformers.Gemma3ForCausalLM, transformers.Gemma3TextConfig, vocab_size = 1000, sliding_window = 8,
                 attn_implementation = "sdpa").float()


@pytest.mark.parametrize("build", [_tiny_model, _tiny_gemma3], ids = ["llama", "gemma3_text"])
def test_cpu_compile_auto_compiles_and_matches_eager(monkeypatch, build):
    """Default (unset) marks a dense model for compile; compiled fp32 loss / grads equal eager."""
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(loader, "_windows_host", lambda: False)
    if loader._cpu_compile_unavailable() is not None:
        pytest.skip("no C++ toolchain for Inductor here")
    from peft import LoraConfig, get_peft_model
    results = []
    for value in ("0", None):
        if value is None:
            monkeypatch.delenv("UNSLOTH_CPU_COMPILE", raising = False)
        else:
            monkeypatch.setenv("UNSLOTH_CPU_COMPILE", value)
        torch.manual_seed(0)
        model = build()
        loader.FastCPUModel._prepare(model, False)
        # Auto mode only marks the model; the trainer's gate compiles once it has timed an eager step.
        assert not getattr(model, "_unsloth_cpu_compiled", False)
        assert bool(vars(model).get("_unsloth_cpu_compile_pending", False)) is (value is None)
        if value is None:
            assert loader.compile_cpu_layers(model) == len(model.model.layers)
        torch.manual_seed(1)
        lora = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "up_proj"], init_lora_weights = False))
        ids = torch.randint(3, 1000, (2, 17), generator = torch.Generator().manual_seed(0))
        loss = lora(input_ids = ids, labels = ids, use_cache = False).loss
        loss.backward()
        grad = torch.cat([p.grad.flatten() for p in lora.parameters() if p.requires_grad])
        results.append((loss.detach(), grad))
        torch._dynamo.reset()
    torch.testing.assert_close(results[0][0], results[1][0], rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(results[0][1], results[1][1], rtol = 1e-4, atol = 1e-6)


def test_compile_error_on_a_layer_falls_back_to_eager(monkeypatch, capsys):
    from unsloth_zoo.cpu import loader
    model = _tiny_model()
    model.config.use_cache = False
    ids = torch.randint(3, 1000, (1, 9), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        reference = model(input_ids = ids, use_cache = False).logits
    BackendCompilerFailed = type("BackendCompilerFailed", (RuntimeError,), {"__module__": "torch._dynamo.exc"})
    calls = []

    def broken_compile(self, *args, **kwargs):
        def fail(*a, **k):
            calls.append(1)
            raise BackendCompilerFailed("C++ build failed")
        self._compiled_call_impl = fail
    monkeypatch.setattr(torch.nn.Module, "compile", broken_compile)
    assert loader._compile_layers(model) == len(model.model.layers)
    with torch.no_grad():
        out = model(input_ids = ids, use_cache = False).logits
    torch.testing.assert_close(out, reference)
    assert len(calls) == 1  # only the first layer tried; the rest run eagerly
    assert all(layer._compiled_call_impl is None for layer in model.model.layers)
    assert "training eagerly" in capsys.readouterr().out
    # A genuine model error is not swallowed: the eager rerun raises it.
    def model_bug(self, *args, **kwargs):
        def fail(*a, **k):
            raise ValueError("shape bug")
        self._compiled_call_impl = fail
    monkeypatch.setattr(torch.nn.Module, "compile", model_bug)
    loader._compile_layers(model)
    layer_cls = type(model.model.layers[0])

    def eager_bug(self, *a, **k):
        raise ValueError("shape bug")
    monkeypatch.setattr(layer_cls, "forward", eager_bug)
    with pytest.raises(ValueError, match = "shape bug"):
        with torch.no_grad():
            model(input_ids = ids, use_cache = False)


def test_compile_fallback_lets_checkpoint_control_flow_through(monkeypatch):
    """Non-reentrant checkpointing stops recomputation with _StopRecomputationError: never a reason to go eager."""
    import torch.utils.checkpoint as checkpoint
    from unsloth_zoo.cpu import loader
    stop = getattr(checkpoint, "_StopRecomputationError", None)
    if stop is None:
        pytest.skip("this torch has no _StopRecomputationError")
    model = _tiny_model()

    def raises_stop(self, *args, **kwargs):
        def fail(*a, **k):
            raise stop()
        self._compiled_call_impl = fail
    monkeypatch.setattr(torch.nn.Module, "compile", raises_stop)
    loader._compile_layers(model)
    with pytest.raises(stop):
        model.model.layers[0](torch.zeros(1, 2, model.config.hidden_size))
    assert all(layer._compiled_call_impl is not None for layer in model.model.layers)


def test_compiled_layers_survive_checkpointed_training(monkeypatch, capsys):
    """Compile + non-reentrant checkpointing + backward: no fallback message, layers stay compiled, grads = eager."""
    from unsloth_zoo.cpu import loader
    if loader._cpu_compile_unavailable() is not None:
        pytest.skip("no C++ toolchain for Inductor here")
    from peft import LoraConfig, get_peft_model
    grads = []
    for value in ("0", "1"):
        monkeypatch.setenv("UNSLOTH_CPU_COMPILE", value)
        torch.manual_seed(0)
        model = _tiny_model()
        model.config.use_cache = False
        loader.FastCPUModel._prepare(model, True)  # checkpointing on, then compile (explicit: no gate)
        torch.manual_seed(1)
        lora = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj"], init_lora_weights = False))
        lora.enable_input_require_grads()
        lora.train()
        ids = torch.randint(3, 1000, (2, 17), generator = torch.Generator().manual_seed(0))
        for _ in range(2):
            lora.zero_grad()
            lora(input_ids = ids, labels = ids, use_cache = False).loss.backward()
        grads.append(torch.cat([p.grad.flatten() for p in lora.parameters() if p.requires_grad]))
        if value == "1":
            assert all(layer._compiled_call_impl is not None for layer in model.model.layers)
        torch._dynamo.reset()
    assert "training eagerly" not in capsys.readouterr().out
    torch.testing.assert_close(grads[0], grads[1], rtol = 1e-4, atol = 1e-6)


def test_compile_probe_reports_dynamo_disabled(monkeypatch):
    from unsloth_zoo.cpu import loader
    loader._cpu_compile_unavailable.cache_clear()
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    try:
        assert loader._cpu_compile_unavailable() == "TORCHDYNAMO_DISABLE=1"
    finally:
        loader._cpu_compile_unavailable.cache_clear()


def _host(monkeypatch, apple):
    import platform
    monkeypatch.setattr(sys, "platform", "darwin" if apple else "linux")
    monkeypatch.setattr(platform, "machine", lambda: "arm64" if apple else "x86_64")


@pytest.mark.parametrize("step_s, steps_left, expected", [
    (8.0, 58, False),     # Qwen3-0.6B notebook (60 steps): 32 s saved < 45 s
    (30.0, 98, True),     # slow steps repay the cold compile within 98 steps: 206 s saved > 45 s
    (1.5, 400, False),    # Qwen3-0.6B on a 2 vCPU runner: 42 s saved < 45 s
    (1.5, 500, True),     # 52.5 s saved
    (2.0, 28, False),     # a 30-step smoke test
    (30.0, 0, False),     # nothing left
])
def test_compile_gate_arithmetic(monkeypatch, step_s, steps_left, expected):
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_COST_MODEL", raising = False)
    from unsloth_zoo.cpu import trainer
    _host(monkeypatch, apple = False)
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_COST_S", raising = False)
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_SAVING", raising = False)
    worth, saved, cost = trainer._compile_worth_it(step_s, steps_left)
    assert worth is expected and cost == 45.0 and saved == pytest.approx(0.07 * step_s * max(0, steps_left))
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE_COST_S", "10")
    assert trainer._compile_worth_it(step_s, steps_left)[0] is (0.07 * step_s * steps_left > 10)
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE_COST_MODEL", "0")  # kill switch: the fixed 100-step floor again
    assert trainer._compile_worth_it(step_s, steps_left)[0] is (steps_left >= 100 and 0.07 * step_s * steps_left > 10)


@pytest.mark.parametrize("step_s, steps_left, apple, expected", [
    (0.76, 298, True, True),      # Qwen3-0.6B, M5 Max: compile measured faster
    (0.38, 298, True, True),      # Gemma 3 270M: 7.9 s saved > 7 s
    (0.76, 58, True, False),      # 3.1 s saved < 7 s
    (0.38, 58, True, False),
    (0.38, 200, True, False),     # 5.3 s saved < 7 s
    (0.76, 298, False, False),    # off Apple Silicon: 45 s
])
def test_compile_gate_apple_silicon_cost(monkeypatch, step_s, steps_left, apple, expected):
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_COST_MODEL", raising = False)
    from unsloth_zoo.cpu import trainer
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_COST_S", raising = False)
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_SAVING", raising = False)
    _host(monkeypatch, apple)
    worth, saved, cost = trainer._compile_worth_it(step_s, steps_left)
    assert worth is expected and cost == (7.0 if apple else 45.0)
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE_COST_S", "100")
    assert trainer._compile_worth_it(step_s, steps_left)[0] is False


@pytest.mark.parametrize("apple, record, cost_env, kill, expected", [
    (True, False, None, False, False),    # Apple, nothing measured: the 100-step floor keeps 20 steps eager
    (True, False, "bad", False, False),   # an unparseable override is no override
    (True, True, None, False, True),      # a measured record decides
    (True, False, "1", False, True),      # so does an explicit cost
    (False, True, None, True, False),     # kill switch: the floor everywhere
    (False, True, None, False, True),     # off Apple: no floor
])
def test_compile_gate_apple_floor_until_measured(monkeypatch, apple, record, cost_env, kill, expected):
    from unsloth_zoo.cpu import trainer
    for name in ("UNSLOTH_CPU_COMPILE_COST_MODEL", "UNSLOTH_CPU_COMPILE_COST_S", "UNSLOTH_CPU_COMPILE_SAVING"):
        monkeypatch.delenv(name, raising = False)
    if cost_env is not None:
        monkeypatch.setenv("UNSLOTH_CPU_COMPILE_COST_S", cost_env)
    if kill:
        monkeypatch.setenv("UNSLOTH_CPU_COMPILE_COST_MODEL", "0")
    _host(monkeypatch, apple)
    record = {"cost_s": 1.0, "cold": False, "saving": 0.07} if record else None
    assert trainer._compile_worth_it(10.0, 20, record = record)[0] is expected  # 14 s saved beats a 1-7 s cost


def test_compile_gate_saving_shrinks_with_width(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_COST_MODEL", raising = False)
    from types import SimpleNamespace
    from unsloth_zoo.cpu import trainer
    _host(monkeypatch, apple = False)
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_SAVING", raising = False)
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_COST_S", raising = False)
    model = lambda hidden: SimpleNamespace(config = SimpleNamespace(hidden_size = hidden))  # noqa: E731
    assert trainer._compile_saving(model(640)) == pytest.approx(0.07)
    assert trainer._compile_saving(model(1024)) == pytest.approx(0.07)
    assert trainer._compile_saving(model(4096)) == pytest.approx(0.0175)
    assert trainer._compile_worth_it(8.0, 300, model(4096))[0] is False
    assert trainer._compile_worth_it(8.0, 300, model(1024))[0] is True
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE_SAVING", "0.2")
    assert trainer._compile_saving(model(4096)) == pytest.approx(0.2)


def _gate_run(monkeypatch, tmp_path, max_steps, cost, min_steps = 0, slow = None, tracker = None):
    from datasets import Dataset
    from transformers import TrainingArguments
    from unsloth_zoo.cpu import loader, trainer
    monkeypatch.setattr(trainer, "_COMPILE_MIN_STEPS", min_steps)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    if min_steps:
        monkeypatch.setenv("UNSLOTH_CPU_COMPILE_COST_MODEL", "0")
    else:
        monkeypatch.delenv("UNSLOTH_CPU_COMPILE_COST_MODEL", raising = False)
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE", raising = False)
    monkeypatch.setattr(loader, "_windows_host", lambda: False)  # the gate itself is what is tested
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE_COST_S", str(cost))
    compiled = []
    monkeypatch.setattr(loader, "compile_cpu_layers", lambda model, explicit = False: compiled.append(model) or 1)
    model = _tiny_model()
    loader.FastCPUModel._prepare(model, False)
    assert vars(model).get("_unsloth_cpu_compile_pending")
    from transformers import Trainer
    ids = [list(range(5, 21))] * 8
    data = Dataset.from_dict({"input_ids": ids, "labels": ids})
    args = TrainingArguments(output_dir = str(tmp_path), max_steps = max_steps, per_device_train_batch_size = 2,
                             report_to = "none", use_cpu = True, save_strategy = "no", logging_strategy = "no")
    t = Trainer(model = model, args = args, train_dataset = data)
    assert trainer._install_compile_gate(t) is True
    if slow or tracker is not None:
        import time
        from transformers import TrainerCallback

        class _Steps(TrainerCallback):  # runs after the gate's step begin: inside its timed window
            def on_step_begin(self, args, state, control, **kwargs):
                if tracker is not None:
                    tracker["step"] = state.global_step + 1
                time.sleep((slow or {}).get(state.global_step + 1, 0))
        t.add_callback(_Steps())
    t.train()
    return compiled, model


def test_compile_gate_short_run_stays_eager(monkeypatch, tmp_path, capsys):
    compiled, model = _gate_run(monkeypatch, tmp_path, max_steps = 4, cost = 150)
    assert compiled == [] and not vars(model).get("_unsloth_cpu_compile_pending")
    assert "staying eager" in capsys.readouterr().out


def test_compile_gate_floor_keeps_short_run_eager_even_when_free(monkeypatch, tmp_path, capsys):
    compiled, model = _gate_run(monkeypatch, tmp_path, max_steps = 4, cost = 0, min_steps = 100)
    assert compiled == [] and not vars(model).get("_unsloth_cpu_compile_pending")
    assert "too short" in capsys.readouterr().out


def test_compile_gate_long_enough_run_compiles(monkeypatch, tmp_path):
    compiled, model = _gate_run(monkeypatch, tmp_path, max_steps = 4, cost = 0)
    assert compiled == [model]


def test_compile_gate_record_round_trip(monkeypatch, tmp_path):
    """A record written next to the Inductor cache replaces the default cost and saving for the same model only."""
    import transformers
    from unsloth_zoo.cpu import trainer
    _host(monkeypatch, apple = False)
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_COST_S", raising = False)
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_SAVING", raising = False)
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_COST_MODEL", raising = False)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    path = trainer._compile_record_path()
    if path is None:
        pytest.skip(reason = "no FX graph cache in this torch, so there is nothing for a record to describe")
    assert os.path.dirname(path) == str(tmp_path)
    model = _tiny(transformers.LlamaForCausalLM, transformers.LlamaConfig)
    other = _tiny(transformers.LlamaForCausalLM, transformers.LlamaConfig, num_hidden_layers = 3)
    key = trainer._compile_key(model, 512)
    assert key != trainer._compile_key(model, 1024) and key != trainer._compile_key(other, 512)
    assert trainer._compile_key(model, 512, 1) != trainer._compile_key(model, 512, 2)
    assert trainer._compile_key(model, 512, 1, "bf16") != trainer._compile_key(model, 512, 1)
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE_DYNAMIC", "0")
    assert trainer._compile_record_path() is None  # static shapes recompile per length: nothing to predict
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_DYNAMIC")
    attention = model.config._attn_implementation
    model.config._attn_implementation = "sdpa" if attention == "eager" else "eager"
    assert trainer._compile_key(model, 512) != key
    model.config._attn_implementation = attention
    frozen = _tiny(transformers.LlamaForCausalLM, transformers.LlamaConfig)
    next(frozen.parameters()).requires_grad_(False)  # another adapter rank / target set trains other weights
    assert trainer._compile_key(frozen, 512) != key
    dropped = _tiny(transformers.LlamaForCausalLM, transformers.LlamaConfig)
    dropped.model.layers[0].dropout = torch.nn.Dropout(0.1)  # another lora_dropout rebuilds the graphs
    assert trainer._compile_key(dropped, 512) != key
    assert trainer._read_compile_record(path, key) is None
    trainer._write_compile_record(path, key, {"cost_s": 14.0, "cold": True, "saving": 0.19})
    record = trainer._read_compile_record(path, key)
    assert record["cost_s"] == 14.0 and trainer._read_compile_record(path, trainer._compile_key(other, 512)) is None
    # 20-step run at 2.4 s / step: 18 steps left save 8.2 s; the cached kernels make it a ~4.2 s warm compile.
    worth, saved, cost = trainer._compile_worth_it(2.4, 18, model, record)
    assert worth and cost == pytest.approx(14.0 * trainer._COMPILE_WARM_FRACTION) and saved == pytest.approx(0.19 * 2.4 * 18)
    assert trainer._compile_worth_it(2.4, 18, model, None)[0] is False  # no record: the 45 s default
    warm = {"cost_s": 3.0, "cold": False, "saving": 0.19}
    assert trainer._compile_worth_it(2.4, 18, model, warm)[2] == 3.0
    slower = {"cost_s": 3.0, "cold": False, "saving": -0.05}  # measured slower compiled: stays eager however long
    assert trainer._compile_worth_it(2.4, 10_000, model, slower)[0] is False
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE_COST_S", "")  # an empty override does not hide the record
    assert trainer._compile_worth_it(2.4, 18, model, record)[0]
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE_COST_S", "100")  # explicit overrides still win over a record
    assert trainer._compile_worth_it(2.4, 18, model, record)[0] is False
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_COST_S")
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE_COST_MODEL", "0")  # kill switch: records ignored, floor back
    assert trainer._compile_worth_it(2.4, 18, model, record)[0] is False
    with open(path, "w") as file:
        file.write("not json")
    assert trainer._read_compile_record(path, key) is None
    if hasattr(getattr(torch.compiler, "config", None), "force_disable_caches"):
        with torch.compiler.config.patch(force_disable_caches = True):
            assert trainer._compile_record_path() is None  # nothing reusable: every compile is cold


def test_compile_gate_measures_and_records(monkeypatch, tmp_path):
    """After compiling, the gate times the compiled steps and records cost and saving for the next run."""
    from unsloth_zoo.cpu import trainer
    monkeypatch.delenv("UNSLOTH_CPU_COMPILE_COST_MODEL", raising = False)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    if trainer._compile_record_path() is None:
        pytest.skip(reason = "no FX graph cache in this torch, so there is nothing for a record to describe")
    # Graphs after each step: three eager steps, then two steps that add graphs (first compile, one dynamic-shape
    # recompile), then steady compiled steps. The eager steps and the compiling steps are made slow.
    tracker = {"step": 0}
    monkeypatch.setattr(trainer, "_graph_count", lambda: min(2, max(0, tracker["step"] - 3)))
    monkeypatch.setattr(trainer, "_layers_compiled", lambda model: still_compiled)
    path = trainer._compile_record_path()
    max_steps = trainer._COMPILE_DECIDE_STEP + 2 + trainer._COMPILE_RECORD_STEPS
    slow = {2: 1.0, 3: 1.0, 4: 2.0, 5: 2.0}

    def run(**kwargs):
        tracker["step"] = 0
        return _gate_run(monkeypatch, tmp_path, max_steps = max_steps, cost = 0, tracker = tracker, **kwargs)
    still_compiled = False  # the loader fell back to eager after a compile error: nothing to record
    compiled, model = run(slow = slow)
    assert compiled == [model] and not os.path.exists(path)
    still_compiled = True
    compiled, model = run(slow = slow)
    assert compiled == [model]
    with open(path) as file:
        records = json.load(file)
    (entry,) = records.values()
    assert entry["cold"] is True and entry["cost_s"] >= 3.0 and entry["saving"] > 0  # two compiling steps of ~2 s
    assert entry["eager_us_per_token"] > entry["compiled_us_per_token"] > 0  # per token: batch lengths may differ
    # Same process again: Dynamo reuses its graphs (none added), so the recorded compile cost is kept, not zeroed.
    monkeypatch.setattr(trainer, "_graph_count", lambda: 2)
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE_SAVING", "0.5")  # whatever the first run measured
    _write_compile_record = trainer._write_compile_record
    written = []
    monkeypatch.setattr(trainer, "_write_compile_record", lambda *a: written.append(a[2]) or _write_compile_record(*a))
    run(slow = {2: 1.0, 3: 1.0})
    assert written and written[0]["cost_s"] == entry["cost_s"] and written[0]["cold"] is entry["cold"]
    # A measured slowdown is not persisted: the record goes and the defaults decide the next run.
    monkeypatch.setattr(trainer, "_graph_count", lambda: min(2, max(0, tracker["step"] - 3)))
    run(slow = {step: 1.0 for step in range(4, max_steps + 1)})
    with open(path) as file:
        assert json.load(file) == {}


def test_compile_gate_kill_switch_decides_at_step_two(monkeypatch, tmp_path):
    """UNSLOTH_CPU_COMPILE_COST_MODEL=0 keeps the old decision after step 2."""
    from unsloth_zoo.cpu import trainer
    seen = []
    monkeypatch.setattr(trainer, "_compile_worth_it", lambda seconds, left, *a: seen.append(left) or (False, 0, 0))
    _gate_run(monkeypatch, tmp_path, max_steps = 4, cost = 0, min_steps = 100)
    assert seen == [2]


def test_compile_gate_not_installed_when_overridden(monkeypatch):
    from unsloth_zoo.cpu import loader, trainer
    for value in ("0", "1"):
        monkeypatch.setenv("UNSLOTH_CPU_COMPILE", value)
        model = _tiny_model()
        monkeypatch.setattr(loader, "_compile_layers", lambda m: 0)
        loader.FastCPUModel._prepare(model, False)
        assert not vars(model).get("_unsloth_cpu_compile_pending")

        class T:
            pass
        t = T()
        t.model = model
        assert trainer._install_compile_gate(t) is None


def test_backward_only_compile_error_falls_back_to_eager(monkeypatch, capsys):
    """Backward-only compile errors would escape the fallback; lower the backward in forward."""
    import torch._functorch.config as functorch_config
    from unsloth_zoo.cpu import loader
    if not hasattr(functorch_config, "force_non_lazy_backward_lowering"):
        pytest.skip("this torch always lowers the backward lazily")
    if loader._cpu_compile_unavailable() is not None:
        pytest.skip("no C++ toolchain for Inductor here")
    import torch._inductor.compile_fx as compile_fx
    original = compile_fx._compile_fx_inner

    def backward_fails(*args, **kwargs):
        if kwargs.get("is_backward"):
            raise RuntimeError("backward lowering failed")
        return original(*args, **kwargs)
    monkeypatch.setattr(compile_fx, "_compile_fx_inner", backward_fails)
    # Importing GPU utils sets suppress_errors True, so Dynamo swallows the injected failure.
    monkeypatch.setattr(torch._dynamo.config, "suppress_errors", False, raising = False)  # gone from newer torch
    from peft import LoraConfig, get_peft_model
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = _tiny_model()
    model.config.use_cache = False
    assert loader._compile_layers(model) == len(model.model.layers)
    lora = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj"]))
    ids = torch.randint(3, 1000, (2, 11), generator = torch.Generator().manual_seed(0))
    try:
        lora(input_ids = ids, labels = ids, use_cache = False).loss.backward()
    finally:
        torch._dynamo.reset()
    assert all(layer._compiled_call_impl is None for layer in model.model.layers)
    out = capsys.readouterr().out
    assert "training eagerly" in out and "backward lowering failed" in out


def test_compile_error_on_a_later_layer_keeps_checkpoint_recompute_compiled(monkeypatch, capsys):
    """Non-reentrant checkpoint: when the last layer fails to compile, layer 0 recomputes compiled,
    since eager saves different tensors (CheckpointError); grads equal an all-eager run."""
    from unsloth_zoo.cpu import loader
    if loader._cpu_compile_unavailable() is not None:
        pytest.skip("no C++ toolchain for Inductor here")
    monkeypatch.setattr(torch._dynamo.config, "suppress_errors", False, raising = False)  # gone from newer torch
    BackendCompilerFailed = type("BackendCompilerFailed", (RuntimeError,), {"__module__": "torch._dynamo.exc"})
    real_compile = torch.nn.Module.compile
    ids = torch.randint(3, 1000, (2, 17), generator = torch.Generator().manual_seed(0))
    grads = []
    for compile_layers in (False, True):
        torch.manual_seed(0)
        model = _tiny_model()
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
        model.enable_input_require_grads()
        model.train()
        layers = list(model.model.layers)
        if compile_layers:
            def compile_all_but_last(self, *args, **kwargs):
                if self is layers[-1]:
                    def fail(*a, **k):
                        raise BackendCompilerFailed("C++ build failed")
                    self._compiled_call_impl = fail
                else:
                    real_compile(self, *args, **kwargs)
            monkeypatch.setattr(torch.nn.Module, "compile", compile_all_but_last)
            loader._compile_layers(model)
            monkeypatch.setattr(torch.nn.Module, "compile", real_compile)
        try:
            for _ in range(2):  # the failing step, then a fully eager one
                model.zero_grad()
                model(input_ids = ids, labels = ids, use_cache = False).loss.backward()
        finally:
            torch._dynamo.reset()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]))
        if compile_layers:
            assert all(layer._compiled_call_impl is None for layer in layers)
    assert "training eagerly" in capsys.readouterr().out
    torch.testing.assert_close(grads[0], grads[1], rtol = 1e-4, atol = 1e-6)


def test_compile_error_after_a_graph_break_restarts_the_checkpoint_eagerly(monkeypatch, capsys):
    """After a graph break, the failing second segment restarts the whole non-reentrant checkpoint
    eagerly: a partial rerun keeps the first segment's saved tensors (CheckpointError)."""
    from functools import partial
    from transformers.modeling_layers import GradientCheckpointingLayer
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(torch._dynamo.config, "suppress_errors", False, raising = False)  # gone from newer torch

    class Block(GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.up, self.down = torch.nn.Linear(8, 16), torch.nn.Linear(16, 8)

        def forward(self, x):
            x = torch.nn.functional.gelu(self.up(x))
            torch._dynamo.graph_break()
            return self.down(x) * 2.0

    if loader._checkpoints_inside_forward(Block()):
        # transformers >= 5.23 checkpoints inside forward: Dynamo can't split at a graph break.
        pytest.skip("this transformers checkpoints inside forward; no compiled segment precedes the graph break")

    graphs = []

    def first_segment_only(gm, example_inputs):
        graphs.append(gm)
        if len(graphs) > 1:
            raise RuntimeError("C++ build failed")
        return gm.forward

    x = torch.randn(4, 8, generator = torch.Generator().manual_seed(0))
    grads = []
    for compiled in (False, True):
        torch.manual_seed(0)
        blocks = torch.nn.ModuleList([Block(), Block()]).train()
        for block in blocks:
            block.gradient_checkpointing = True
            block._gradient_checkpointing_func = partial(torch.utils.checkpoint.checkpoint, use_reentrant = False)
        if compiled:
            for block in blocks:
                block.compile(backend = first_segment_only)
            loader._fall_back_to_eager_on_compile_error(blocks)
        try:
            for _ in range(2):  # the failing step, then a fully eager one
                blocks.zero_grad()
                h = x.clone().requires_grad_(True)
                for block in blocks:
                    h = block(h)
                h.square().sum().backward()
        finally:
            torch._dynamo.reset()
        grads.append(torch.cat([p.grad.flatten() for p in blocks.parameters()]))
        if compiled:
            assert len(graphs) >= 2  # the first segment really ran compiled before the second failed
            assert all(block._compiled_call_impl is None for block in blocks)
    assert "training eagerly" in capsys.readouterr().out
    torch.testing.assert_close(grads[0], grads[1])


def test_cached_forward_never_appends_twice_after_a_compile_failure(monkeypatch, capsys):
    """Cached calls run eagerly: a retry after a compile failure would append KV tokens twice."""
    from transformers.modeling_layers import GradientCheckpointingLayer
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(torch._dynamo.config, "suppress_errors", False, raising = False)  # gone from newer torch

    class Block(GradientCheckpointingLayer):
        def __init__(self, index):
            super().__init__()
            self.index = index
            self.up, self.down = torch.nn.Linear(8, 16), torch.nn.Linear(16, 8)

        def forward(self, x, past_key_values = None):
            x = torch.nn.functional.gelu(self.up(x))
            if past_key_values is not None:
                past_key_values[self.index].append(x.detach())
            torch._dynamo.graph_break()
            return self.down(x) * 2.0

    graphs = []

    def first_segment_only(gm, example_inputs):
        graphs.append(gm)
        if len(graphs) > 1:
            raise RuntimeError("C++ build failed")
        return gm.forward

    x = torch.randn(1, 3, 8, generator = torch.Generator().manual_seed(0))
    outs = []
    for compiled in (False, True):
        torch.manual_seed(0)
        blocks = torch.nn.ModuleList([Block(0), Block(1)]).eval()
        if compiled:
            for block in blocks:
                block.compile(backend = first_segment_only)
            loader._fall_back_to_eager_on_compile_error(blocks)
        cache = [[], []]
        try:
            with torch.no_grad():
                h = x
                for block in blocks:
                    h = block(h, past_key_values = cache)
        finally:
            torch._dynamo.reset()
        assert [len(c) for c in cache] == [1, 1], [len(c) for c in cache]
        outs.append(h)
    torch.testing.assert_close(outs[0], outs[1])


@pytest.mark.parametrize("reentrant", [False, True])
def test_two_outstanding_checkpoints_of_one_layer_replay_in_their_own_mode(monkeypatch, capsys, reentrant):
    """Each checkpoint recomputes in its own mode: eager never retries the compile in backward."""
    from functools import partial
    from transformers.modeling_layers import GradientCheckpointingLayer
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(torch._dynamo.config, "suppress_errors", False, raising = False)  # gone from newer torch

    class Block(GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.up, self.down = torch.nn.Linear(8, 16), torch.nn.Linear(16, 8)

        def forward(self, x):
            return self.down(torch.nn.functional.gelu(self.up(x)))

    def first_shape_only(gm, example_inputs):
        if any(isinstance(t, torch.Tensor) and t.shape[0] == 3 for t in example_inputs):
            raise RuntimeError("C++ build failed")
        return gm.forward

    g = torch.Generator().manual_seed(0)
    xs = [torch.randn(4, 8, generator = g), torch.randn(3, 8, generator = g)]
    grads = []
    for compiled in (False, True):
        torch.manual_seed(0)
        block = Block().train()
        block.gradient_checkpointing = True
        block._gradient_checkpointing_func = partial(torch.utils.checkpoint.checkpoint, use_reentrant = reentrant)
        if compiled:
            block.compile(backend = first_shape_only, dynamic = False)
            loader._fall_back_to_eager_on_compile_error([block])
        try:
            outs = [block(x.clone().requires_grad_(True)) for x in xs]
            sum(o.square().sum() for o in outs).backward()
        finally:
            torch._dynamo.reset()
        grads.append(torch.cat([p.grad.flatten() for p in block.parameters()]))
        if compiled:
            assert block._compiled_call_impl is None
    assert "training eagerly" in capsys.readouterr().out
    torch.testing.assert_close(grads[0], grads[1])
