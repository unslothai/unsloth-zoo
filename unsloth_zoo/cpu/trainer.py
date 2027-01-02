# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

__all__ = ["install_cpu_training_defaults", "normalize_cpu_training_arguments", "cpu_packing_supported"]

import contextlib
import functools
import inspect
import json
import math
import os
import sys

import torch
from unsloth_zoo.utils import is_activation_checkpointing as _is_activation_checkpointing, _config_get

from .runtime import available_ram, cpu_bf16_crashes, cpu_bf16_supported, cpu_fp16_supported

# bitsandbytes 8-bit / paged optimizers have no CPU kernels.
_GPU_ONLY_OPTIMIZERS = (
    "adamw_8bit", "adamw_bnb_8bit", "paged_adamw_8bit", "paged_adamw_32bit", "paged_adamw",
    "adamw_apex_fused", "adafactor_8bit", "lion_8bit", "paged_lion_8bit",
    "paged_lion_32bit", "ademamix_8bit", "paged_ademamix_8bit", "paged_ademamix_32bit",
)


_CPU_8BIT_ADAMW = ("adamw_8bit", "adamw_bnb_8bit")


@functools.cache
def _cpu_8bit_adamw_works():
    """Needs >= 4096 elements: smaller tensors get no 8-bit state, so the uint8 check below fails."""
    try:
        import bitsandbytes as bnb
        weight = torch.nn.Parameter(torch.zeros(4096))
        weight.grad = torch.ones(4096)
        optimizer = bnb.optim.AdamW8bit([weight], lr = 1e-3)
        optimizer.step()
        state = optimizer.state[weight].get("state1", None)
        return bool(state is not None and state.dtype == torch.uint8 and torch.isfinite(weight).all()
                    and weight.lt(0).all())
    except Exception as exc:  # noqa: BLE001
        print(f"Unsloth (CPU): UNSLOTH_CPU_8BIT_OPTIMIZER=1 needs bitsandbytes >= 0.50 with CPU 8-bit optimizers "
              f"({type(exc).__name__}: {str(exc).strip().splitlines()[-1] if str(exc).strip() else ''}).")
        return False


@functools.cache
def _cpu_torchao_8bit_adamw_works():
    """transformers' adamw_torch_8bit is torchao's AdamW8bit."""
    try:
        import importlib.metadata
        from packaging.version import Version
        if Version(importlib.metadata.version("torchao")) >= Version("0.11.0"):
            from torchao.optim import AdamW8bit
        else:
            from torchao.prototype.low_bit_optim import AdamW8bit
        weight = torch.nn.Parameter(torch.zeros(4096))
        weight.grad = torch.ones(4096)
        optimizer = AdamW8bit([weight], lr = 1e-3)
        optimizer.step()
        state = optimizer.state[weight].get("exp_avg", None)
        return bool(state is not None and type(state).__name__ == "OptimState8bit" and torch.isfinite(weight).all()
                    and weight.lt(0).all())
    except Exception as exc:  # noqa: BLE001
        print(f"Unsloth (CPU): UNSLOTH_CPU_8BIT_OPTIMIZER=1 with adamw_torch_8bit needs torchao >= 0.4 "
              f"({type(exc).__name__}: {str(exc).strip().splitlines()[-1] if str(exc).strip() else ''}).")
        return False


@functools.cache
def _note_cpu_8bit_adamw(optim):
    backend = "torchao" if optim == "adamw_torch_8bit" else "bitsandbytes"
    print(f"Unsloth (CPU): keeping optim = {optim!r} (UNSLOTH_CPU_8BIT_OPTIMIZER=1): AdamW states take about "
          f"2 bytes per parameter instead of 8, but each {backend} CPU step is slower.")


@functools.cache
def _cpu_adamw():
    """Fused AdamW has CPU kernels from torch 2.4; foreach is far slower over LoRA's many small tensors."""
    from packaging.version import Version
    return "adamw_torch_fused" if Version(torch.__version__.split("+")[0]) >= Version("2.4.0") else "adamw_torch"


def _name(value):
    return getattr(value, "value", value)


# TRL's SFTTrainer makes its collator padding-free for packing with these strategies.
_PADDING_FREE_STRATEGIES = ("bfd", "bfd_split")


def _packing_strategy(args):
    return str(_name(getattr(args, "packing_strategy", "bfd")) or "bfd").lower()


def _cpu_activation_offloading_off(args):
    if getattr(args, "activation_offloading", False):
        print("Unsloth (CPU): activation_offloading moves activations to host RAM, where they already are on CPU; "
              "turning it off.")
        args.activation_offloading = False


def normalize_cpu_training_arguments(args):
    args.use_cpu = True
    _cpu_activation_offloading_off(args)
    if getattr(args, "fp16", False):
        # bf16 needs no loss scaling, so it wins whenever it is native.
        if cpu_bf16_supported():
            args.fp16, args.bf16 = False, True
        elif not cpu_fp16_supported():
            args.fp16, args.bf16 = False, False
    elif getattr(args, "bf16", None) and not cpu_bf16_supported():
        # bf16 autocast without AMX / AVX512-BF16 / Arm BF16 is emulated and several times slower.
        args.bf16 = False
    if getattr(args, "bf16_full_eval", False) and cpu_bf16_crashes():
        args.bf16_full_eval = False
    optim = str(_name(getattr(args, "optim", "")) or "").lower()
    cpu_8bit = os.environ.get("UNSLOTH_CPU_8BIT_OPTIMIZER", "0") == "1"
    if cpu_8bit and optim in _CPU_8BIT_ADAMW and _cpu_8bit_adamw_works():
        _note_cpu_8bit_adamw(optim)
    elif cpu_8bit and optim == "adamw_torch_8bit" and _cpu_torchao_8bit_adamw_works():
        _note_cpu_8bit_adamw(optim)
    elif optim in _GPU_ONLY_OPTIMIZERS or any(tag in optim for tag in ("8bit", "paged", "bnb", "npu", "xla")):
        print(f"Unsloth (CPU): optim = {optim!r} needs a GPU, using {_cpu_adamw()!r}.")
        args.optim = _cpu_adamw()
    elif optim in ("adamw_torch", "adamw_torch_fused"):
        args.optim = _cpu_adamw()
    if getattr(args, "tf32", None):
        args.tf32 = None
    if hasattr(args, "dataloader_pin_memory"):
        args.dataloader_pin_memory = False
    # TRL's "wrapped" strategy has no position_ids resets, so its packed examples attend to each other.
    supported = cpu_packing_supported()
    wrapped = _packing_strategy(args) == "wrapped"
    if getattr(args, "padding_free", False) and not supported:
        print("Unsloth (CPU): padding_free needs transformers >= 4.53 and torch >= 2.6 to keep examples apart, "
              "turning it off.")
        args.padding_free = False
    for key in ("packing", "eval_packing"):
        if getattr(args, key, False) and (not supported or wrapped):
            reason = "the 'wrapped' packing strategy attends across examples without FlashAttention" if supported \
                else "keeping packed examples apart needs transformers >= 4.53 and torch >= 2.6 (or FlashAttention)"
            print(f"Unsloth (CPU): {key}: {reason}, turning it off.")
            setattr(args, key, False)
    # Eval batches share the train collator, which is padding-free only for padding_free or bfd train packing.
    padding_free_collator = getattr(args, "padding_free", False) or (
        getattr(args, "packing", False) and _packing_strategy(args) in _PADDING_FREE_STRATEGIES)
    if getattr(args, "eval_packing", False) and not padding_free_collator:
        print("Unsloth (CPU): eval_packing without packing / padding_free gives eval batches no position_ids "
              "resets, so packed examples would attend across each other; turning it off.")
        args.eval_packing = False
    if getattr(args, "gradient_checkpointing", False):
        kwargs = getattr(args, "gradient_checkpointing_kwargs", None) or {}
        if isinstance(kwargs, str):
            # The CLI / JSON form, which TrainingArguments decodes only after this runs.
            kwargs = json.loads(kwargs)
        kwargs = dict(kwargs)
        kwargs.setdefault("use_reentrant", False)
        args.gradient_checkpointing_kwargs = kwargs
    return args


@functools.cache
def cpu_packing_supported():
    """transformers detects packed position_ids only when the collator leaves attention_mask out."""
    if os.environ.get("UNSLOTH_CPU_PACKING", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        from transformers import masking_utils
        if not hasattr(masking_utils, "find_packed_sequence_indices"):
            return False
        torch_2_6 = getattr(masking_utils, "_is_torch_greater_or_equal_than_2_6", None)
        if torch_2_6 is None:
            from packaging.version import Version
            torch_2_6 = Version(torch.__version__.split("+")[0]) >= Version("2.6.0")
        if not torch_2_6:
            return False
        from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
        batch = DataCollatorForLanguageModeling(pad_token_id = 0, padding_free = True)(
            [{"input_ids": [5, 6, 7]}, {"input_ids": [8, 9]}]
        )
        return "attention_mask" not in batch and torch.equal(batch["position_ids"][0], torch.tensor([0, 1, 2, 0, 1]))
    except Exception:
        return False


def _packed_examples_isolated(model):
    """True when a packed forward gives the same logits as the examples alone."""
    try:
        from .loader import _disable_bnb_cpu_weight_packing
        # bitsandbytes repacks 4-bit weights on a no-grad eval forward, which breaks their backward.
        _disable_bnb_cpu_weight_packing(model)
        config = getattr(model, "config", None)
        vocab = getattr(getattr(config, "get_text_config", lambda: config)(), "vocab_size", None) or 32
        device = next(model.parameters()).device
        generator = torch.Generator().manual_seed(0)
        a = torch.randint(1, max(2, min(vocab, 1000)), (1, 3), generator = generator).to(device)
        b = torch.randint(1, max(2, min(vocab, 1000)), (1, 4), generator = generator).to(device)
        position_ids = torch.tensor([[0, 1, 2, 0, 1, 2, 3]], device = device)
        was_training = model.training
        model.eval()
        import contextlib
        set_stance = getattr(torch.compiler, "set_stance", None)
        # Compiled training layers would build an extra no-grad graph for these 3 calls.
        eager = set_stance("force_eager") if set_stance is not None else contextlib.nullcontext()
        try:
            with torch.no_grad(), eager:
                run = lambda **kw: model(use_cache = False, **kw).logits.float()  # noqa: E731
                separate = torch.cat([run(input_ids = a), run(input_ids = b)], dim = 1)
                packed = run(input_ids = torch.cat([a, b], dim = 1), position_ids = position_ids)
        finally:
            model.train(was_training)
        # Relative to the logits' own scale: small-logit models must not get an absolute pass.
        from .loader import _model_dtype
        compute = _model_dtype(model) or torch.float32
        tolerance = 1e-3 if compute in (torch.float32, torch.float64) else 2e-2
        scale = separate.abs().amax().clamp(min = torch.finfo(torch.float32).tiny)
        return bool(torch.isfinite(packed).all()) and float((packed - separate).abs().amax() / scale) < tolerance
    except Exception:
        return False


def _check_cpu_packing(model, training_args):
    keys = [key for key in ("packing", "eval_packing", "padding_free") if getattr(training_args, key, False)]
    if not keys or model is None:
        return None
    if not isinstance(model, torch.nn.Module):
        # TRL loads a model id / path after the dataset is packed, too late to probe its attention.
        print(f"Unsloth (CPU): cannot check a model passed as {type(model).__name__} for packed-example isolation, "
              f"turning {', '.join(keys)} off. Pass the loaded model to keep them.")
        for key in keys:
            setattr(training_args, key, False)
        return False
    if _packed_examples_isolated(model):
        # A KV cache disables transformers' packed-sequence detection.
        config = getattr(model, "config", None)
        if config is not None:
            config.use_cache = False
        return True
    print(f"Unsloth (CPU): {type(model).__name__} attends across packed examples on CPU, turning {', '.join(keys)} off.")
    for key in keys:
        setattr(training_args, key, False)
    return False


# Default when no compile record exists, calibrated on 2-4 vCPU GitHub runners (SFT LoRA).
_COMPILE_COLD_SECONDS = 45.0


# Apple Silicon default, calibrated on M5 Max.
_COMPILE_COLD_SECONDS_APPLE = 7.0


_COMPILE_SAVING = 0.07  # scaled by _COMPILE_SAVING_HIDDEN / hidden above it


_COMPILE_SAVING_HIDDEN = 1024


_COMPILE_MIN_STEPS = 100  # only with UNSLOTH_CPU_COMPILE_COST_MODEL=0


_COMPILE_DECIDE_STEP = 3  # step 1 also pays for dataloader / allocator warm-up


_COMPILE_RECORD = "unsloth_cpu_compile.json"


_COMPILE_RECORD_STEPS = 6  # compiled steps after the last new graph before the record is written


_COMPILE_WARM_FRACTION = 0.3  # of a recorded cold compile, for the first run that finds its kernels cached


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_set(name):
    """An empty or invalid override must not hide a measured record."""
    try:
        return math.isfinite(float(os.environ[name]))
    except (KeyError, ValueError):
        return False


def _cost_model():
    return os.environ.get("UNSLOTH_CPU_COMPILE_COST_MODEL", "1").strip().lower() not in ("0", "false", "no", "off")


def _compile_saving(model = None):
    """Fused elementwise work grows with hidden, matmuls with hidden squared, so the saving shrinks with width."""
    if _env_set("UNSLOTH_CPU_COMPILE_SAVING"):
        return _env_float("UNSLOTH_CPU_COMPILE_SAVING", _COMPILE_SAVING)
    config = getattr(model, "config", None)
    text = getattr(config, "get_text_config", lambda: config)()
    hidden = getattr(text, "hidden_size", None)
    if not isinstance(hidden, int) or hidden <= _COMPILE_SAVING_HIDDEN:
        return _COMPILE_SAVING
    return _COMPILE_SAVING * _COMPILE_SAVING_HIDDEN / hidden


def _apple_silicon():
    import platform
    import sys
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _compile_cold_seconds():
    return _COMPILE_COLD_SECONDS_APPLE if _apple_silicon() else _COMPILE_COLD_SECONDS


def _compile_record_path():
    """In the Inductor cache dir, so clearing the kernels clears it. None without an FX graph cache."""
    try:
        import torch._inductor.config as inductor_config
        if not getattr(inductor_config, "fx_graph_cache", False) or getattr(inductor_config, "force_disable_caches", False):
            return None
        if os.environ.get("UNSLOTH_CPU_COMPILE_DYNAMIC", "1") != "1":
            return None  # static shapes: every new batch length compiles, a record cannot predict that
        try:
            from torch._inductor.runtime.cache_dir_utils import cache_dir
        except ImportError:
            from torch._inductor.utils import cache_dir
        return os.path.join(cache_dir(), _COMPILE_RECORD)
    except Exception:
        return None


def _compile_key(model, seq_len = None, batch = None, autocast = None, layout = None):
    """Must cover everything that decides whether a compile can reuse the cached kernels."""
    import platform
    import sys
    config = getattr(model, "config", None)
    text = getattr(config, "get_text_config", lambda: config)()
    parts = [getattr(text, name, None) for name in ("model_type", "hidden_size", "intermediate_size",
                                                     "num_hidden_layers", "num_attention_heads", "num_key_value_heads")]
    try:
        import hashlib
        dtype = ",".join(sorted({str(p.dtype) for p in model.parameters()}))  # frozen bf16 storage included
        names = ",".join(f"{n}:{tuple(p.shape)}:{p.dtype}" for n, p in model.named_parameters() if p.requires_grad)
        names += "|" + ",".join(sorted({str(m.p) for m in model.modules() if isinstance(m, torch.nn.Dropout)}))
        trainable = hashlib.sha1(names.encode()).hexdigest()[:12]  # LoRA rank, targets and dropout
    except Exception:
        dtype = trainable = None
    try:
        checkpointed = sum(1 for m in model.modules() if getattr(m, "gradient_checkpointing", False)) or \
            _is_activation_checkpointing(model)
    except Exception:
        checkpointed = None
    parts += [dtype, checkpointed, layout, autocast, getattr(text, "_attn_implementation", None), trainable, seq_len, batch, torch.__version__, sys.platform, platform.machine(), torch.get_num_threads()]
    return "|".join(str(part) for part in parts)


def _read_compile_record(path, key):
    if path is None:
        return None
    try:
        from filelock import FileLock
        with FileLock(path + ".lock", timeout = 10), open(path, "r", encoding = "utf-8") as file:  # Windows replace
            entry = json.load(file).get(key)
        if isinstance(entry, dict) and all(
                type(entry.get(name)) in (int, float) and math.isfinite(entry[name]) for name in ("cost_s", "saving")):
            return entry
    except Exception:
        pass
    return None


def _write_compile_record(path, key, entry):
    if path is None:
        return
    try:
        import tempfile
        from filelock import FileLock
        folder = os.path.dirname(path)
        os.makedirs(folder, exist_ok = True)
        with FileLock(path + ".lock", timeout = 10):  # concurrent runs sharing the cache dir keep each other's keys
            records = {}
            try:
                with open(path, "r", encoding = "utf-8") as file:
                    records = json.load(file)
            except Exception:
                pass
            if not isinstance(records, dict):
                records = {}
            if entry is None:
                records.pop(key, None)
            else:
                records[key] = entry
            fd, temporary = tempfile.mkstemp(dir = folder, prefix = ".unsloth_cpu_compile_")
            try:
                with os.fdopen(fd, "w", encoding = "utf-8") as file:
                    json.dump(records, file)
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
    except Exception:
        pass


def _compile_worth_it(eager_step_seconds, steps_left, model = None, record = None):
    """(compile?, seconds saved, compile cost); env overrides beat the record, which beats defaults."""
    if not _cost_model():
        record = None
    if _env_set("UNSLOTH_CPU_COMPILE_COST_S") or record is None:
        cost = _env_float("UNSLOTH_CPU_COMPILE_COST_S", _compile_cold_seconds())
    else:
        cost = max(0.0, float(record["cost_s"])) * (_COMPILE_WARM_FRACTION if record.get("cold") else 1.0)
    if _env_set("UNSLOTH_CPU_COMPILE_SAVING") or record is None:
        saving = _compile_saving(model)
    else:
        saving = min(0.5, float(record["saving"]))
    saved = max(0, steps_left) * eager_step_seconds * saving
    return steps_left >= _compile_min_steps(record) and saved > cost, saved, cost


def _compile_min_steps(record = None):
    """Apple Silicon without a record or set cost keeps the 100-step floor: the 7 s default holds on M5 Max only."""
    if not _cost_model():
        return _COMPILE_MIN_STEPS
    if record is None and not _env_set("UNSLOTH_CPU_COMPILE_COST_S") and _apple_silicon():
        return _COMPILE_MIN_STEPS
    return 1


def _compile_target(model):
    for candidate in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
        if candidate is not None and vars(candidate).get("_unsloth_cpu_compile_pending", False):
            return candidate
    return None


def _graph_count():
    try:
        from torch._dynamo.utils import counters
        return int(counters["stats"]["unique_graphs"])
    except Exception:
        return 0


def _fx_cache_counts():
    try:
        from torch._dynamo.utils import counters
        return int(counters["inductor"]["fxgraph_cache_hit"]), int(counters["inductor"]["fxgraph_cache_miss"])
    except Exception:
        return 0, 0


def _dynamo_compile_seconds():
    try:
        from torch._dynamo.utils import compilation_time_metrics
        return float(sum(compilation_time_metrics.get("_compile.compile_inner", ())))
    except Exception:
        return None


def _layers_compiled(model):
    """False once the loader dropped the layers back to eager after a compile error."""
    from .loader import _inner_model_name
    name = _inner_model_name(model)
    layers = getattr(getattr(model, name, None), "layers", None) if name is not None else None
    return bool(layers) and all(getattr(layer, "_compiled_call_impl", None) is not None for layer in layers)


def _install_compile_gate(trainer):
    """Auto CPU compile: time eager steps, compile only if the rest of the run repays it, then record the result."""
    target = _compile_target(getattr(trainer, "model", None))
    if target is None:
        return None
    import time
    from transformers import TrainerCallback
    args = getattr(trainer, "args", None)
    seq_len = getattr(args, "max_length", None) or getattr(args, "max_seq_length", None) or \
        getattr(getattr(trainer, "model", None), "max_seq_length", None) or getattr(target, "max_seq_length", None)
    batch = getattr(args, "per_device_train_batch_size", None)
    layout = "packed" if getattr(args, "packing", False) else "padding_free" if getattr(args, "padding_free", False) else None
    autocast = "bf16" if getattr(args, "bf16", False) else "fp16" if getattr(args, "fp16", False) else None
    decide_step = _COMPILE_DECIDE_STEP if _cost_model() else 2
    evaluates = str(getattr(getattr(args, "eval_strategy", None), "value", getattr(args, "eval_strategy", "no"))) != "no"

    class _UnslothCPUCompileGate(TrainerCallback):
        def __init__(self):
            self.started = None
            self.graphs = 0
            self.eager_seconds = None
            self.eager = []
            self.cold = True
            self.setup_seconds = 0.0
            self.fx_counts = (0, 0)
            self.steps = None  # [(seconds, new graphs)] of the compiled steps, while measuring
            self.path = self.key = None
            self.ended = None
            self.end_graphs = 0
            self.end_compile = None
            self.between_graphs = False
            self.seen = 0  # steps of this train() call: a resumed run starts at a later global_step
            self.tokens = 0  # input positions this step: batches of other lengths compare per token
            self.hook = None

        def on_train_begin(self, args, state, control, **kwargs):
            self.seen, self.eager, self.started, self.ended, self.steps = 0, [], None, None, None
            self.between_graphs, self.setup_seconds = False, 0.0
            if self.hook is None and vars(target).get("_unsloth_cpu_compile_pending", False):
                try:
                    self.hook = target.register_forward_pre_hook(self._count, with_kwargs = True)
                except Exception:
                    self.hook = None

        def on_train_end(self, args, state, control, **kwargs):
            self._unhook()

        def _unhook(self):
            if self.hook is not None:
                self.hook.remove()
                self.hook = None

        def _count(self, module, args, kwargs):
            x = kwargs.get("input_ids")
            if x is None:
                x = kwargs.get("inputs_embeds")
            if x is None and args:
                x = args[0]
            if isinstance(x, torch.Tensor) and x.dim() >= 2:
                self.tokens += x.shape[0] * x.shape[1]

        def on_step_begin(self, args, state, control, **kwargs):
            self.tokens = 0
            self.graphs = _graph_count()
            self.started = time.perf_counter()
            # An evaluation between steps compiles too.
            if self.steps is not None and self.ended is not None and self.graphs > self.end_graphs:
                compiled = _dynamo_compile_seconds()
                gap = self.started - self.ended
                if compiled is not None and self.end_compile is not None and compiled > self.end_compile:
                    gap = min(gap, compiled - self.end_compile)  # compiler time, not the evaluation itself
                self.setup_seconds += gap
                self.between_graphs = True

        def on_step_end(self, args, state, control, **kwargs):
            if self.started is None:
                return
            self._step_end(state)
            if self.steps is not None:
                self.ended, self.end_graphs, self.end_compile = time.perf_counter(), _graph_count(), _dynamo_compile_seconds()

        def _step_end(self, state):
            seconds = time.perf_counter() - self.started
            self.seen += 1
            if self.steps is not None:
                self._measure(seconds, _graph_count() > self.graphs, self.tokens)
                return
            if (self.seen if _cost_model() else state.global_step) < 2 or not vars(target).get("_unsloth_cpu_compile_pending", False):
                return
            # The fastest timed eager step: noise only makes the saving look smaller, never larger.
            self.eager.append((seconds, self.tokens))
            if (self.seen if _cost_model() else state.global_step) < decide_step and state.global_step < (state.max_steps or 0) - 1:
                return
            seconds = min(s for s, _ in self.eager)
            # The fastest eager step per input position, and its size; None when the batch size was not seen.
            rate = min(((s / t, t) for s, t in self.eager if t > 0), default = None)
            target._unsloth_cpu_compile_pending = False
            steps_left = (state.max_steps or 0) - state.global_step
            record = None
            if _cost_model() and not evaluates:  # evaluation compiles its own graphs at times no window can catch
                self.path, self.key = _compile_record_path(), _compile_key(target, seq_len, batch, autocast, layout)
                record = _read_compile_record(self.path, self.key)
                self.cold = record is None
            worth, saved, cost = _compile_worth_it(seconds, steps_left, target, record)
            if worth:
                from .loader import compile_cpu_layers
                started = time.perf_counter()
                if compile_cpu_layers(target) and self.path is not None and rate is not None:
                    self.setup_seconds = time.perf_counter() - started  # toolchain probe
                    self.fx_counts = _fx_cache_counts()  # the model's own graphs, not the probe kernel
                    self.eager_seconds, self.steps = rate, []
            if self.steps is None:
                self._unhook()
            if worth:
                return
            if steps_left < _compile_min_steps(record):
                print(f"Unsloth (CPU): staying eager: {steps_left} steps left is too short to repay torch.compile. "
                      "UNSLOTH_CPU_COMPILE=1 compiles anyway.")
            elif record is not None and saved <= 0:
                print("Unsloth (CPU): staying eager: torch.compile measured no faster for this model on this host. "
                      "UNSLOTH_CPU_COMPILE=1 compiles anyway.")
            else:
                print(f"Unsloth (CPU): staying eager: {steps_left} steps left at {seconds:.1f} s would save about "
                      f"{saved:.0f} s with torch.compile, under its ~{cost:.0f} s compile. "
                      "UNSLOTH_CPU_COMPILE=1 compiles anyway.")

        def _measure(self, seconds, new_graphs, tokens):
            """Cost = compiling steps over the steady compiled median; saving = that median vs the fastest eager step."""
            if tokens <= 0:
                self.steps = None
                self._unhook()
                return
            self.steps.append((seconds, new_graphs, tokens))
            last = max((i for i, (_, new, _) in enumerate(self.steps) if new), default = -1)
            steady = self.steps[last + 1:]
            if len(steady) < _COMPILE_RECORD_STEPS:
                return
            self.steps, measured = None, self.steps
            self._unhook()
            if not _layers_compiled(target):
                return
            eager_rate, eager_tokens = self.eager_seconds
            # Per-step overheads do not scale with tokens: compare only steps near the eager step's size.
            similar = sorted(s / t for s, _, t in steady if 0.8 * eager_tokens <= t <= 1.25 * eager_tokens)
            if len(similar) < _COMPILE_RECORD_STEPS // 2:
                return
            step = similar[len(similar) // 2]
            cost = self.setup_seconds + sum(max(0.0, s - step * t) for s, new, t in measured if new)
            saving = 1.0 - step / eager_rate if eager_rate > 0 else 0.0
            hits, misses = (now - before for now, before in zip(_fx_cache_counts(), self.fx_counts))
            cold = misses > 0 if hits + misses else self.cold  # what Inductor actually rebuilt
            if not any(new for _, new, _ in measured):
                # Dynamo reused this process's graphs; a fresh process would still compile, so keep the recorded cost.
                previous = _read_compile_record(self.path, self.key)
                if previous is not None:
                    cost, cold = float(previous["cost_s"]), bool(previous.get("cold"))
                elif not self.between_graphs:
                    return
            saving = round(saving, 4)
            if saving <= 0:
                # Too few samples to trust a slowdown: forget the record so the defaults decide.
                _write_compile_record(self.path, self.key, None)
                return
            _write_compile_record(self.path, self.key, {"cost_s": round(cost, 2), "cold": cold, "saving": saving,
                                                        "eager_us_per_token": round(1e6 * eager_rate, 2),
                                                        "compiled_us_per_token": round(1e6 * step, 2)})

    trainer.add_callback(_UnslothCPUCompileGate())
    return True


def _layer_widths(text, hidden, heads, layers):
    """(kv width, MLP width) per decoder layer, as transformers builds them, including Gemma-3n / Gemma-4 variants."""
    intermediate = _config_get(text, "intermediate_size") or 4 * hidden
    per_layer_mlp = list(intermediate) if isinstance(intermediate, (list, tuple)) else None
    if per_layer_mlp is not None:
        intermediate = max((int(x) for x in per_layer_mlp if x), default = 4 * hidden)
    head_dim = _config_get(text, "head_dim") or hidden // heads
    kv_heads = _config_get(text, "num_key_value_heads") or heads
    try:
        per_layer = list(text.per_layer_config) if getattr(text, "per_layer_attributes", None) else None
        if per_layer is not None and len(per_layer) != layers:
            per_layer = None
    except Exception:
        per_layer = None
    try:
        layer_types = list(getattr(text, "layer_types", None) or ())
    except Exception:
        layer_types = []
    global_head_dim = _config_get(text, "global_head_dim")
    global_kv_heads = _config_get(text, "num_global_key_value_heads") if _config_get(text, "attention_k_eq_v") else None
    shared = int(_config_get(text, "num_kv_shared_layers") or 0) if _config_get(text, "use_double_wide_mlp") else 0
    widths = []
    for i in range(layers):
        if per_layer is not None:
            layer = per_layer[i]
            dim = getattr(layer, "head_dim", None) or head_dim
            kv = getattr(layer, "num_key_value_heads", None) or kv_heads
        else:
            full = i < len(layer_types) and layer_types[i] == "full_attention"
            dim = (global_head_dim if full and global_head_dim else None) or head_dim
            kv = (global_kv_heads if full and global_kv_heads else None) or kv_heads
        width = per_layer_mlp[i] if per_layer_mlp is not None and i < len(per_layer_mlp) and per_layer_mlp[i] \
            else intermediate
        mlp = int(width) * (2 if shared and i >= layers - shared else 1)
        widths.append((int(kv) * int(dim), int(mlp)))
    return widths


def _activation_bytes_without_checkpointing(model, batch, length, chunked = False, parts = False, ce_floor = None):
    """Upper estimate in bytes without checkpointing: activations (doubled for fp32 and LoRA), loss, attention scores."""
    config = getattr(model, "config", None)
    text = getattr(config, "get_text_config", lambda: config)()
    hidden = getattr(text, "hidden_size", None)
    layers = getattr(text, "num_hidden_layers", None)
    if not hidden or not layers:
        return None
    heads = _config_get(text, "num_attention_heads") or 1
    try:
        streams = max(1, int(_config_get(text, "altup_num_inputs") or 1))
    except (TypeError, ValueError):
        streams = 1
    widths = [9 * hidden * streams + 3 * kv + 4 * mlp for kv, mlp in _layer_widths(text, hidden, heads, layers)]
    from .loader import _model_dtype
    dtype = _model_dtype(model)
    element = dtype.itemsize if isinstance(dtype, torch.dtype) and dtype.is_floating_point else 4
    element = max(element, 2)
    needed = 2 * sum(widths) * element * batch * length
    widest = 2 * max(widths) * element * batch * length
    vocab = getattr(text, "vocab_size", None) or 0
    if chunked:
        from .ops import _CE_MIN_ROWS, _ce_chunk_rows
        rows = _ce_chunk_rows(vocab, _CE_MIN_ROWS if (element == 4 if ce_floor is None else ce_floor) else 16)
        loss = min(rows, batch * length) * vocab * (4 + element)
    else:
        loss = batch * length * vocab * (element + 12)
    needed += loss
    attention = getattr(text, "_attn_implementation", None) or getattr(config, "_attn_implementation", None)
    dropout = 0.0
    for name in ("attention_dropout", "attn_pdrop", "attention_probs_dropout_prob", "attn_dropout"):
        try:
            dropout = max(dropout, float(_config_get(text, name, 0.0) or 0.0))
        except (TypeError, ValueError):
            pass
    # Eager attention and SDPA with dropout (CPU math path) keep B x H x L x L for backward.
    quadratic = isinstance(attention, str) and not any(fast in attention for fast in ("sdpa", "flash", "flex"))
    if quadratic or dropout > 0:
        scores = 2 * (4 + element) * heads * batch * length * length
        needed += scores * layers
        widest += scores
    if parts:
        # (total, loss part, layers, bytes a checkpointed layer still keeps, widest layer)
        return needed, loss, layers, hidden * streams * element * batch * length, widest
    return needed


def _args_checkpointing(training_args):
    # transformers >= 5.24 reads activation_checkpointing; gradient_checkpointing is its deprecated alias.
    return bool(getattr(training_args, "gradient_checkpointing", False) or getattr(training_args, "activation_checkpointing", False))


def _args_checkpointing_off(training_args):
    training_args.gradient_checkpointing = False
    if hasattr(training_args, "activation_checkpointing"):
        training_args.activation_checkpointing = False


def _trl_flattens_batch(model, training_args):
    if getattr(training_args, "padding_free", False):
        return True
    if not getattr(training_args, "packing", False) or _packing_strategy(training_args) not in _PADDING_FREE_STRATEGIES:
        return False
    try:
        from importlib.metadata import version
        from packaging.version import Version
        if Version(version("trl")) < Version("1.19.0"):
            return True
    except Exception:
        return True
    config = getattr(model, "config", None)
    text = getattr(config, "get_text_config", lambda: config)()
    return bool(set(getattr(text, "layer_types", None) or []) - {"full_attention", "sliding_attention"})


def _chunked_ce_candidates(model):
    base = getattr(model, "base_model", None)
    return [m for m in (model, base, getattr(base, "model", None)) if isinstance(m, torch.nn.Module)]


@functools.lru_cache(maxsize = 1)
def _checkpoint_interval_supported():
    import inspect
    from transformers import PreTrainedModel
    for name in ("activation_checkpointing_enable", "gradient_checkpointing_enable"):
        try:
            enable = getattr(PreTrainedModel, name)
            # Core's wrapper keeps the old signature (wraps), so its marker is checked too.
            if getattr(enable, "_unsloth_gc_kwargs", False) or "every_n_layers" in inspect.signature(enable).parameters:
                return True
        except (AttributeError, TypeError, ValueError):
            pass
    return False


def _optimizer_bytes(model):
    """Not yet allocated: a gradient plus autocast copy and two fp32 AdamW moments per trainable weight."""
    return sum(p.numel() * (2 * p.element_size() + 8) for p in model.parameters() if p.requires_grad)


def _local_ranks():
    try:
        return max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    except ValueError:
        return 1


def _auto_cpu_gradient_checkpointing(model, training_args, custom_loss = False, shape = None, chunked = None):
    """On CPU "unsloth" checkpointing is plain recomputation, so train without it when activations fit in RAM."""
    if not isinstance(model, torch.nn.Module) or not _args_checkpointing(training_args):
        return None
    # Each trainer decides partial checkpointing and CE chunk rows for its own lengths.
    restore_partial_checkpointing(model)
    for candidate in _chunked_ce_candidates(model):
        vars(candidate).pop("_unsloth_cpu_ce_chunk_rows", None)
    if (getattr(training_args, "gradient_checkpointing_kwargs", None) or {}).get("selective"):
        return None  # TRL's selective checkpointing wraps every layer and needs gradient_checkpointing kept on
    choice = getattr(model, "_unsloth_cpu_gradient_checkpointing", None)
    if choice is False:
        # TRL's SFTConfig turns checkpointing on by default, overriding use_gradient_checkpointing = False.
        _args_checkpointing_off(training_args)
        return True
    if choice != "unsloth" or os.environ.get("UNSLOTH_CPU_AUTO_GC", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    length = getattr(training_args, "max_length", None) or getattr(model, "max_seq_length", None)
    batch = getattr(training_args, "per_device_train_batch_size", None) or 1
    if shape is not None:
        batch, length = shape
    if not isinstance(length, int) or length <= 0:
        return None
    # Label smoothing or a compute_loss_func pops labels, so the chunked CE does not run and logits are full.
    from .ops import chunked_ce_head_ready
    if chunked is None:
        chunked = not custom_loss and not (getattr(training_args, "label_smoothing_factor", 0) or 0) and \
            str(_name(getattr(training_args, "loss_type", None) or "nll")) == "nll" and any(
            candidate is not None and vars(candidate).get("_unsloth_cpu_chunked_ce", False) and chunked_ce_head_ready(candidate)
            for candidate in _chunked_ce_candidates(model))
    # Flattened into one row, eager / math-path scores scale with (batch x length)^2, not batch x length^2.
    if _trl_flattens_batch(model, training_args):
        batch, length = 1, batch * length
    multiple = getattr(training_args, "pad_to_multiple_of", None)
    if multiple == "auto":
        # TRL >= 1.20 resolves "auto" in SFTTrainer.__init__, after this runs.
        config = getattr(model, "config", None)
        text = getattr(config, "get_text_config", lambda: config)()
        attention = getattr(text, "_attn_implementation", None) or getattr(config, "_attn_implementation", None)
        multiple = 128 if attention == "sdpa" else None
    if isinstance(multiple, int) and not isinstance(multiple, bool) and multiple > 1:
        length = -(-length // multiple) * multiple
    # bf16 / fp16 autocast and packed heads never take the fp32 chunk floor.
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    from .ops import _plain_head_weight
    amp = bool(getattr(training_args, "bf16", False) or getattr(training_args, "fp16", False))
    ce_floor = False if amp or _plain_head_weight(head) is None else None
    estimate = _activation_bytes_without_checkpointing(model, batch, length, chunked, parts = True, ce_floor = ce_floor)
    if sys.platform == "win32":
        # Windows counts a still mapped checkpoint as used RAM, though it can reclaim the pages at any time.
        from .runtime import release_checkpoint_pages
        release_checkpoint_pages(model)
    available = available_ram()
    if estimate is None or available is None:
        return None
    ranks = _local_ranks()
    states = _optimizer_bytes(model)
    if chunked and ce_floor is None and shape is None:
        # Checkpointing cannot shrink the loss: keep small CE chunks when 1024-row fp32 chunks would not fit.
        small = _activation_bytes_without_checkpointing(model, batch, length, chunked, parts = True, ce_floor = False)
        _, loss, layers, kept_input, widest = estimate
        if small is not None and loss > small[1] and \
                loss + layers * kept_input + widest > (available - states * ranks) // 2 // ranks:
            from .ops import _ce_chunk_rows
            vocab = getattr(getattr(getattr(model, "config", None), "get_text_config", lambda: None)(), "vocab_size", 0)
            for candidate in _chunked_ce_candidates(model):
                candidate._unsloth_cpu_ce_chunk_rows = _ce_chunk_rows(vocab or 0, 16)
            estimate = small
    # Keep the CE chunk limit above; a supported explicit every_n_layers is left to Trainer.
    if _checkpoint_interval_supported():
        for attr in ("gradient_checkpointing_kwargs", "activation_checkpointing_kwargs"):
            if (getattr(training_args, attr, None) or {}).get("every_n_layers") is not None:
                return None
    needed = estimate[0]
    if needed * ranks > (available - states * ranks) // 2:
        if shape is not None:
            return False  # TRL's reference forward checkpoints every layer again afterwards: no partial choice survives
        return _partial_cpu_gradient_checkpointing(model, training_args, estimate, (available - states * ranks) // 2 // ranks)
    _args_checkpointing_off(training_args)
    if _is_activation_checkpointing(model) and hasattr(model, "gradient_checkpointing_disable"):
        # Input require-grads hooks stay: they are a no-op without checkpointing.
        model.gradient_checkpointing_disable()
    print(f"Unsloth (CPU): activations for {batch} x {length} tokens (~{needed / 1024 ** 3:.2f} GB) fit in RAM "
          f"({available / 1024 ** 3:.0f} GB free), so gradient checkpointing is off (one less forward per step). "
          "Pass use_gradient_checkpointing = True or set UNSLOTH_CPU_AUTO_GC=0 to keep it.")
    return True


def _decoder_layers(model, count):
    """Self-checkpointing decoder layers in order, or None when their number differs from count."""
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:
        return None
    found = [module for module in model.modules() if isinstance(module, GradientCheckpointingLayer)]
    return found if len(found) == count else None


def _checkpointed_decoder_layers(model, count):
    found = _decoder_layers(model, count)
    if found is None or not all(getattr(module, "gradient_checkpointing", False) for module in found):
        return None
    return found


def restore_partial_checkpointing(model):
    """Checkpoint again the decoder layers a previous partial selection left out."""
    span = getattr(model, "_unsloth_cpu_partial_checkpointing", None)
    if span is None:
        return
    try:
        del model._unsloth_cpu_partial_checkpointing
    except AttributeError:
        pass
    if not _is_activation_checkpointing(model):
        return
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:
        return
    found = [module for module in model.modules() if isinstance(module, GradientCheckpointingLayer)]
    if len(found) == span[1]:
        for module in found[span[0]:]:
            module.gradient_checkpointing = True


def _eager_layers(estimate, budget):
    needed, loss, layers, kept_input, per_layer = estimate
    if needed <= budget:
        return layers
    if layers < 2 or budget <= 0 or per_layer <= kept_input:
        return 0
    return max(0, min(layers - 1, int((budget - loss - layers * kept_input - per_layer) // (per_layer - kept_input))))


def _partial_cpu_gradient_checkpointing(model, training_args, estimate, budget):
    """Recompute only as many decoder layers as needed; False means checkpointing stays on, wholly or partly."""
    if os.environ.get("UNSLOTH_CPU_PARTIAL_GC", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    needed, _, layers, _, _ = estimate
    from .loader import _non_reentrant_checkpointing_on
    if not _non_reentrant_checkpointing_on(model):
        return False  # reentrant checkpointing needs the trainer's input require-grads setup: leave it alone
    eager = _eager_layers(estimate, budget)
    if eager < 1:
        return False
    found = _checkpointed_decoder_layers(model, layers)
    if found is None:
        return False
    # The last layers run backward first; which layers are left out does not change the peak.
    for module in found[layers - eager:]:
        module.gradient_checkpointing = False
    # The trainer would re-enable checkpointing on every layer at train(); layers keep their own setting.
    _args_checkpointing_off(training_args)
    model._unsloth_cpu_partial_checkpointing = (layers - eager, layers)
    print(f"Unsloth (CPU): activations for every layer (~{needed / 1024 ** 3:.2f} GB) do not fit in RAM, so gradient "
          f"checkpointing recomputes {layers - eager} of {layers} layers (one less forward on the other {eager}). "
          "Set UNSLOTH_CPU_PARTIAL_GC=0 to checkpoint every layer.")
    return False


def _patch_post_init(cls):
    original = cls.__post_init__
    if getattr(original, "_unsloth_cpu", False):
        return

    @functools.wraps(original)
    def __post_init__(self, *args, **kwargs):
        # TRL resolves bf16=None to not-fp16 first, so normalize fp16/optim before, bf16 after.
        normalize_cpu_training_arguments(self)
        result = original(self, *args, **kwargs)
        if getattr(self, "bf16", False) and not cpu_bf16_supported():
            self.bf16 = False
        return result

    __post_init__._unsloth_cpu = True
    cls.__post_init__ = __post_init__


def _patch_cpu_fp16_accelerator(trainer_cls):
    """accelerate silently runs fp16 on CPU as fp32, so enable CPU autocast and GradScaler before prepare()."""
    original = trainer_cls.create_accelerator_and_postprocess
    if getattr(original, "_unsloth_cpu", False):
        return

    @functools.wraps(original)
    def create_accelerator_and_postprocess(self, *args, **kwargs):
        # Also covers activation_offloading set on the config after it was built.
        _cpu_activation_offloading_off(self.args)
        result = original(self, *args, **kwargs)
        accelerator = getattr(self, "accelerator", None)
        # transformers 5.2 to 5.5.3 builds accelerate with num_steps = GA, so backward would divide by GA twice.
        if accelerator is not None and getattr(accelerator, "gradient_accumulation_steps", 1) > 1:
            accelerator.gradient_accumulation_steps = 1
        if (
            accelerator is not None
            and getattr(self.args, "fp16", False)
            and accelerator.device.type == "cpu"
            and accelerator.state.mixed_precision == "fp16"
            and not accelerator.native_amp
        ):
            import torch
            accelerator.native_amp = True
            accelerator.scaler = torch.amp.GradScaler("cpu")
        if accelerator is not None and accelerator.device.type == "cpu" and accelerator.native_amp:
            _disable_cpu_autocast_cache(accelerator)
        return result

    create_accelerator_and_postprocess._unsloth_cpu = True
    trainer_cls.create_accelerator_and_postprocess = create_accelerator_and_postprocess


def _disable_cpu_autocast_cache(accelerator):
    """autocast caches LoRA adapter casts even under no_grad, so KTO's policy pass gets no adapter gradient."""
    from accelerate.utils import AutocastKwargs
    handler = accelerator.autocast_handler
    accelerator.autocast_handler = AutocastKwargs(enabled = handler.enabled if handler is not None else True,
                                                  cache_enabled = False)


def _patch_cpu_autocast_cache(trainer_cls):
    """4.x: own CPU autocast in compute_loss (cache on); 5.x: accelerate's, covered by handler."""
    original = getattr(trainer_cls, "autocast_smart_context_manager", None)
    if original is None or getattr(original, "_unsloth_cpu", False):
        return

    @functools.wraps(original)
    def autocast_smart_context_manager(self, cache_enabled = True):
        return original(self, cache_enabled = False)

    autocast_smart_context_manager._unsloth_cpu = True
    trainer_cls.autocast_smart_context_manager = autocast_smart_context_manager


def _float32_lora_without_sr(model, optimizer):
    """bf16 adapters go back to float32 when the optimizer cannot round stochastically and holds no state yet."""
    target = None
    for candidate in (model, getattr(model, "base_model", None)):
        if candidate is not None and vars(candidate).get("_unsloth_cpu_lora_dtype", None) == torch.bfloat16:
            target = candidate
            break
    if target is None or getattr(optimizer, "state", None):
        return 0
    from .loader import _cast_lora_adapters
    count = _cast_lora_adapters(model, torch.float32)
    target._unsloth_cpu_lora_dtype = None
    if count:
        print(f"Unsloth (CPU): {type(optimizer).__name__} cannot round bfloat16 updates stochastically here, so the "
              f"{count} LoRA weights train in float32 (lora_dtype = torch.bfloat16 needs torch AdamW, Muon, or AdamW4bit).")
    return count


def _unwrap_optimizer(optimizer):
    inner, seen = optimizer, set()
    while hasattr(getattr(inner, "optimizer", None), "param_groups") and id(inner) not in seen:
        seen.add(id(inner))
        inner = inner.optimizer
    return inner


def _has_own_bf16_stochastic_rounding(optimizer, seed):
    """True if the optimizer rounds bfloat16 itself; for Muon this also installs the rounding."""
    modules = {getattr(cls, "__module__", "") or "" for cls in type(optimizer).__mro__}
    if "unsloth.optimizers.adamw_4bit" in modules:
        return True
    if "unsloth.optimizers.muon" in modules:
        try:
            from unsloth.optimizers.bf16_stochastic_rounding import enable_bf16_stochastic_rounding
        except Exception:
            return False
        return bool(enable_bf16_stochastic_rounding(optimizer, seed = seed))
    return False


def _patch_cpu_bf16_stochastic_rounding(trainer_cls):
    """Round to nearest drops small bfloat16 AdamW updates, for example in full finetuning."""
    original = trainer_cls.create_optimizer
    if getattr(original, "_unsloth_cpu", False):
        return

    @functools.wraps(original)
    def create_optimizer(self, *args, **kwargs):
        optimizer = original(self, *args, **kwargs)
        from .stochastic_rounding import cpu_bf16_stochastic_rounding_enabled, enable_cpu_bf16_stochastic_rounding
        inner = _unwrap_optimizer(optimizer)
        sr_enabled = cpu_bf16_stochastic_rounding_enabled()
        seed = getattr(self.args, "seed", 3407)
        installed = sr_enabled and enable_cpu_bf16_stochastic_rounding(inner, seed = seed)
        if installed:
            if not getattr(type(self), "_unsloth_cpu_sr_printed", False):
                type(self)._unsloth_cpu_sr_printed = True
                print("Unsloth (CPU): bfloat16 weights take stochastically rounded AdamW updates, so updates "
                      "below a weight's bfloat16 spacing are kept on average. "
                      "UNSLOTH_BF16_STOCHASTIC_ROUNDING=0 rounds to nearest.")
        elif not (sr_enabled and _has_own_bf16_stochastic_rounding(inner, seed)):
            _float32_lora_without_sr(getattr(self, "model", None), inner)
        return optimizer

    create_optimizer._unsloth_cpu = True
    trainer_cls.create_optimizer = create_optimizer


def _patch_cpu_heap_reuse(trainer_cls):
    """glibc heap reuse only while train() runs: then glibc's defaults return and the freed heap goes to the OS."""
    original = getattr(trainer_cls, "train", None)
    if original is None or getattr(original, "_unsloth_cpu", False):
        return

    @functools.wraps(original)
    def train(self, *args, **kwargs):
        from .kept_weights import kept_training_weights
        from .runtime import cpu_heap_reuse, trim_heap_when_freed
        _auto_preference_gradient_checkpointing(self)
        with _checkpointing_by_batch(self), cpu_heap_reuse() as (engaged, _), \
                kept_training_weights(getattr(self, "model", None), self):
            try:
                return original(self, *args, **kwargs)
            finally:
                # The trainer keeps the optimizer state it allocated in the heap; trim once it is freed.
                if engaged:
                    optimizer = getattr(self, "optimizer", None)
                    for obj in (self, optimizer, getattr(optimizer, "optimizer", None)):
                        trim_heap_when_freed(obj)

    train._unsloth_cpu = True
    trainer_cls.train = train


def _patch_cpu_num_items(trainer_cls):
    """transformers 4.x counts num_items_in_batch over unshifted labels, which can exceed the shifted targets."""
    original = getattr(trainer_cls, "get_batch_samples", None)
    if original is None or getattr(original, "_unsloth_cpu", False) \
            or getattr(original, "__name__", "") == "_unsloth_get_batch_samples":
        return False

    # loss_utils imports fused_losses, so import it at the first batch, not during `import unsloth`.
    def causal_head(trainer, model, evaluating = False):
        """Masked LM, classification, QA and encoder-decoder heads keep transformers' count."""
        from unsloth_zoo.loss_utils import (
            NON_CAUSAL_HEADS, _loss_shifts_labels, _unwrap_training_wrappers, counts_unshifted_labels,
            num_items_labels_convention,
        )

        m = _unwrap_training_wrappers(model)
        if hasattr(m, "get_base_model"):
            m = m.get_base_model()
        if m is None or any(head in type(m).__name__ for head in NON_CAUSAL_HEADS):
            return False
        convention = num_items_labels_convention(model)
        if convention is not None or counts_unshifted_labels(m):
            return not evaluating or convention == "shifted"
        return _loss_shifts_labels(trainer, m, bool(getattr(getattr(m, "config", None), "is_encoder_decoder", False)))

    @functools.wraps(original)
    def get_batch_samples(self, *args, **kwargs):
        if not causal_head(self, getattr(self, "model", None)):
            return original(self, *args, **kwargs)
        from unsloth_zoo.loss_utils import _unsloth_get_batch_samples

        return _unsloth_get_batch_samples(self, *args, **kwargs)

    get_batch_samples._unsloth_cpu = True
    trainer_cls.get_batch_samples = get_batch_samples

    counter = getattr(trainer_cls, "_get_num_items_in_batch", None)
    if counter is None or "_loss_shifts_labels" in inspect.unwrap(counter).__code__.co_names:
        return True

    def predicted(batch):
        if not hasattr(batch, "get"):
            return batch
        labels = batch.get("shift_labels")
        if labels is None and getattr(batch.get("labels"), "ndim", 0) == 2:
            # The first column is no target, but a batch without any other keeps it: 0 / 0 is nan.
            labels = batch["labels"]
            if (labels[:, 1:] != -100).any():
                labels = labels[:, 1:]
        return batch if labels is None else {"labels": labels}

    @functools.wraps(counter)
    def _get_num_items_in_batch(self, batch_samples, *args, **kwargs):
        if causal_head(self, getattr(self, "model", None), evaluating = True):
            batch_samples = [predicted(batch) for batch in batch_samples]
        return counter(self, batch_samples, *args, **kwargs)

    trainer_cls._get_num_items_in_batch = _get_num_items_in_batch
    return True


@functools.lru_cache(maxsize = None)
def _forward_returns_token_mean(head):
    if not head.__name__.endswith(("ForCausalLM", "ForConditionalGeneration")):
        return False
    try:
        source = inspect.getsource(inspect.unwrap(head.forward))
    except (OSError, TypeError):
        return False
    shifted = "self.loss_function(" in source or ("CrossEntropyLoss()" in source and "1:" in source)
    return shifted and "reduction" not in source


def _patch_cpu_own_mean_loss(trainer_cls):
    """Heads that average per micro-batch: Trainer averages those too, so weigh them by tokens."""
    get_batch_samples, original = trainer_cls.get_batch_samples, trainer_cls.compute_loss
    if getattr(original, "_unsloth_cpu_own_mean", False):
        return

    def averages_itself(trainer):
        from unsloth_zoo.loss_utils import _unwrap_training_wrappers
        head = _unwrap_training_wrappers(trainer.model)
        head = head.get_base_model() if hasattr(head, "get_base_model") else head
        return (
            _forward_returns_token_mean(type(head))
            and not getattr(getattr(head, "config", None), "is_encoder_decoder", False)
            and getattr(trainer, "model_accepts_loss_kwargs", True) is False
            and getattr(trainer, "compute_loss_func", None) is None
            and trainer.label_smoother is None
        )

    @functools.wraps(get_batch_samples)
    def counted_batch_samples(self, epoch_iterator, num_batches, *args, **kwargs):
        self._cpu_step_tokens = None
        world = self.accelerator.num_processes if self.args.average_tokens_across_devices else 1
        if num_batches * world == 1 or not averages_itself(self):
            return get_batch_samples(self, epoch_iterator, num_batches, *args, **kwargs)
        from unsloth_zoo.loss_utils import _unsloth_get_batch_samples
        self.model_accepts_loss_kwargs = True  # else no token count is returned
        try:
            batches, tokens = _unsloth_get_batch_samples(self, epoch_iterator, num_batches, *args, **kwargs)
        finally:
            self.model_accepts_loss_kwargs = False
        if tokens is not None:
            self._cpu_step_tokens = tokens.clamp(min = 1) / (len(batches) * world)  # 0 / 0 would give a router loss NaN gradients
        return batches, None

    @functools.wraps(original)
    def compute_loss(self, model, inputs, return_outputs = False, *args, **kwargs):
        average, share = getattr(self, "_cpu_step_tokens", None), None
        if average is not None and torch.is_grad_enabled() and "labels" in inputs:
            from unsloth_zoo.loss_utils import count_batch_items
            tokens, short, degenerate = count_batch_items(
                inputs["labels"], inputs.get("attention_mask"), inputs.get("input_ids"),
                inputs.get("packed_seq_lengths"), shift_labels = inputs.get("shift_labels"),
            )
            share = None if short or degenerate else tokens / average
        result = original(self, model, inputs, return_outputs, *args, **kwargs)
        if share is None:
            return result
        loss = result[0] if return_outputs else result
        # The mean over no labels is NaN, which Trainer logs as the running average.
        loss = (loss if tokens else loss.nan_to_num(0.0)) * share
        return (loss, result[1]) if return_outputs else loss

    counted_batch_samples._unsloth_cpu = True
    compute_loss._unsloth_cpu_own_mean = True
    trainer_cls.get_batch_samples = counted_batch_samples
    trainer_cls.compute_loss = compute_loss


def _chunked_ce_model(trainer, model):
    """The model whose forward patch_chunked_causal_lm_loss patched, behind accelerate / PEFT wrappers."""
    unwrapped = trainer.accelerator.unwrap_model(model) if getattr(trainer, "accelerator", None) is not None else model
    for candidate in (unwrapped, getattr(unwrapped, "base_model", None), getattr(getattr(unwrapped, "base_model", None), "model", None)):
        # vars(), not getattr: PEFT forwards attribute reads to the inner model, but writes stay on the wrapper.
        if candidate is not None and vars(candidate).get("_unsloth_cpu_chunked_ce", False):
            return candidate
    return None


def _chunked_head_target(trainer, model):
    """The patched CPU model whose plain lm_head can score from the last hidden state, or None."""
    from .ops import _plain_head_weight
    target = _chunked_ce_model(trainer, model)
    head = _plain_head_weight(target.get_output_embeddings()) if target is not None else None
    # A CPU-patched model moved to an accelerator keeps TRL's forward: the chunked scorer is CPU-only.
    if head is None or head.device.type != "cpu" or getattr(trainer, "is_encoder_decoder", False) \
            or getattr(trainer, "aux_loss_enabled", False):
        return None
    return target


def _chunked_token_logps(target, model, input_ids, attention_mask, targets, log_sum_sq = False, score_mask = None):
    """Per-token log-probs and mean logits (0 outside score_mask), or None if a wrapper replaced the forward."""
    target._unsloth_cpu_logps_targets = targets
    if score_mask is not None:
        target._unsloth_cpu_logps_mask = score_mask
    if log_sum_sq:
        target._unsloth_cpu_logps_sq = True
    try:
        outputs = model(input_ids, attention_mask = attention_mask, use_cache = False)
    finally:
        target.__dict__.pop("_unsloth_cpu_logps_targets", None)
        target.__dict__.pop("_unsloth_cpu_logps_sq", None)
        target.__dict__.pop("_unsloth_cpu_logps_mask", None)
    if not isinstance(outputs, dict) or "log_probs" not in outputs:
        return None
    return outputs


def _orpo_chunked_forward(trainer, original):
    """TRL's ORPO concatenated_forward without the [2B, L, V] logits; unsupported cases run TRL's own forward."""

    def concatenated_forward(model, batch):
        target = _chunked_head_target(trainer, model)
        if target is None or getattr(trainer, "label_pad_token_id", -100) != -100 \
                or any(key in batch for key in ("pixel_values", "pixel_attention_mask", "image_sizes")):
            return original(model, batch)
        concatenated = trainer.concatenated_inputs(
            batch, is_encoder_decoder = False, padding_value = trainer.padding_value, device = trainer.accelerator.device,
        )
        input_ids = concatenated["concatenated_input_ids"]
        attention_mask = concatenated["concatenated_attention_mask"]
        labels = concatenated["concatenated_labels"][:, 1:]
        targets = input_ids[:, 1:]
        label_mask = labels != -100
        if labels.shape != targets.shape or not torch.equal(labels[label_mask], targets[label_mask]):
            return original(model, batch)  # labels that are not the next input token: TRL's two targets differ
        len_chosen = batch["chosen_labels"].shape[0]
        outputs = _chunked_token_logps(target, model, input_ids, attention_mask, targets)
        if outputs is None:
            return original(model, batch)
        log_probs, mean_logits = outputs["log_probs"], outputs["mean_logits"]
        # TRL's ORPO nll covers the chosen rows' attended next tokens, prompt and response.
        nll_mask = attention_mask[:len_chosen, 1:] == 1
        chosen_nll_loss = -log_probs[:len_chosen][nll_mask].sum() / nll_mask.sum()
        # get_batch_logps(average_log_prob = True)
        all_logps = (log_probs * label_mask).sum(-1) / label_mask.sum(-1)
        # TRL only takes .mean() of these logits, so per-token vocabulary means suffice.
        return (all_logps[:len_chosen], all_logps[len_chosen:], mean_logits[:len_chosen], mean_logits[len_chosen:],
                chosen_nll_loss)

    concatenated_forward._unsloth_cpu = True
    return concatenated_forward


def _cpo_chunked_forward(trainer, original):
    """TRL's CPO / SimPO concatenated_forward without the [2B, L, V] logits, for plain decoders only."""

    def concatenated_forward(model, batch):
        target = _chunked_head_target(trainer, model)
        if target is None or getattr(trainer, "label_pad_token_id", -100) != -100 \
                or any(key in batch for key in ("pixel_values", "pixel_attention_mask", "image_sizes")):
            return original(model, batch)
        padding_value = getattr(trainer, "padding_value", None)
        if padding_value is None:
            padding_value = trainer.pad_token_id
        concatenated = trainer.concatenated_inputs(
            batch, is_encoder_decoder = False, padding_value = padding_value, device = trainer.accelerator.device,
        )
        input_ids = concatenated["concatenated_input_ids"]
        attention_mask = concatenated["concatenated_attention_mask"]
        labels = concatenated["concatenated_labels"][:, 1:]
        label_mask = labels != -100
        if labels.shape != input_ids[:, 1:].shape or not torch.equal(labels[label_mask], input_ids[:, 1:][label_mask]):
            return original(model, batch)
        # Dummy last target so mean_logits covers every position of TRL's logits.
        targets = torch.cat([input_ids[:, 1:], torch.zeros_like(input_ids[:, :1])], dim = 1)
        len_chosen = batch["chosen_labels"].shape[0]
        outputs = _chunked_token_logps(target, model, input_ids, attention_mask, targets)
        if outputs is None:
            return original(model, batch)
        log_probs, mean_logits = outputs["log_probs"][:, :-1], outputs["mean_logits"]
        if trainer.cpo_alpha == 0:
            nll_loss = torch.tensor(0.0).to(trainer.accelerator.device)
        else:
            nll_loss = -log_probs[:len_chosen][label_mask[:len_chosen]].sum() / label_mask[:len_chosen].sum()
        all_logps = (log_probs * label_mask).sum(-1)
        if trainer.loss_type in ["ipo", "simpo"]:
            all_logps = all_logps / label_mask.sum(-1)
        # TRL only takes .mean() of these logits, so per-position means suffice.
        return (all_logps[:len_chosen], all_logps[len_chosen:], mean_logits[:len_chosen], mean_logits[len_chosen:],
                nll_loss)

    concatenated_forward._unsloth_cpu = True
    return concatenated_forward


def _dpo_flush_and_truncate(trainer, attention_mask, input_ids, loss_mask):
    """TRL 0.2x DPOTrainer.concatenated_forward's flush / truncation, without token_type_ids."""
    from trl.trainer.utils import flush_left, flush_right
    max_length = trainer.max_length
    if max_length is not None and max_length < attention_mask.size(1):
        if trainer.truncation_mode == "keep_start":
            attention_mask, input_ids, loss_mask = flush_left(attention_mask, input_ids, loss_mask)
            return attention_mask[:, :max_length], input_ids[:, :max_length], loss_mask[:, :max_length]
        if trainer.truncation_mode == "keep_end":
            attention_mask, input_ids, loss_mask = flush_right(attention_mask, input_ids, loss_mask)
            attention_mask, input_ids, loss_mask = (
                attention_mask[:, -max_length:], input_ids[:, -max_length:], loss_mask[:, -max_length:])
            return flush_left(attention_mask, input_ids, loss_mask)
        return None  # TRL raises on an unknown mode: let it
    return flush_left(attention_mask, input_ids, loss_mask)


def _dpo_chunked_forward(trainer, original):
    """TRL 0.2x DPO concatenated_forward without [2B, L, V] logits; unsupported cases run TRL's own forward."""
    from .ops import _plain_head_weight

    def concatenated_forward(model, batch, is_ref_model = False):
        target = _chunked_head_target(trainer, model)
        if target is None or getattr(trainer, "padding_free", False):
            return original(model, batch, is_ref_model = is_ref_model)
        num_examples = batch["prompt_input_ids"].shape[0]
        padding_value = getattr(trainer, "pad_token_id", None)
        if padding_value is None:
            padding_value = trainer.padding_value
        concatenated_batch = trainer.concatenated_inputs(batch, padding_value = padding_value)
        if any(key in concatenated_batch for key in ("pixel_values", "pixel_attention_mask", "image_sizes", "token_type_ids")):
            return original(model, batch, is_ref_model = is_ref_model)
        prompt_attention_mask = concatenated_batch["prompt_attention_mask"]
        input_ids = torch.cat((concatenated_batch["prompt_input_ids"], concatenated_batch["completion_input_ids"]), dim = 1)
        attention_mask = torch.cat((prompt_attention_mask, concatenated_batch["completion_attention_mask"]), dim = 1)
        loss_mask = torch.cat((torch.zeros_like(prompt_attention_mask), concatenated_batch["completion_attention_mask"]), dim = 1)
        flushed = _dpo_flush_and_truncate(trainer, attention_mask, input_ids, loss_mask)
        if flushed is None:
            return original(model, batch, is_ref_model = is_ref_model)
        attention_mask, input_ids, loss_mask = flushed
        logits_to_keep = None
        if getattr(trainer, "use_logits_to_keep", False):
            # TRL keeps the logits from the first completion position on (+1 for the first label).
            logits_to_keep = (loss_mask.shape[1] - loss_mask.nonzero(as_tuple = True)[1].min()).item() + 1

        labels = torch.roll(input_ids, shifts = -1, dims = 1)
        loss_mask = torch.roll(loss_mask, shifts = -1, dims = 1).bool()
        labels = labels.masked_fill(~loss_mask, 0)  # TRL's dummy token on ignored positions
        use_weighting = bool(getattr(trainer, "use_weighting", False))
        # A trainable head keeps every row because its gradient sums over rows.
        frozen_head = not _plain_head_weight(target.get_output_embeddings()).requires_grad
        outputs = _chunked_token_logps(target, model, input_ids, attention_mask, labels, log_sum_sq = use_weighting,
                                       score_mask = loss_mask if frozen_head else None)
        if outputs is None:
            return original(model, batch, is_ref_model = is_ref_model)
        token_logps, mean_logits, log_sum_sq = outputs["log_probs"], outputs["mean_logits"], outputs.get("log_sum_sq_probs")
        if logits_to_keep is not None:
            labels, loss_mask = labels[:, -logits_to_keep:], loss_mask[:, -logits_to_keep:]
            token_logps, mean_logits = token_logps[:, -logits_to_keep:], mean_logits[:, -logits_to_keep:]
            log_sum_sq = log_sum_sq[:, -logits_to_keep:] if log_sum_sq is not None else None

        per_token_logps = token_logps.masked_fill(~loss_mask, 0)
        per_token_logps = torch.roll(per_token_logps, shifts = 1, dims = 1)
        all_logps = per_token_logps[:, 1:].sum(-1)
        output = {}
        if use_weighting:
            with torch.no_grad():
                # Eq (2) of the WPO paper, as TRL computes it from the full logits.
                per_token_logps_adjusted = per_token_logps - log_sum_sq
                all_weights = (per_token_logps_adjusted * loss_mask).sum(-1) / loss_mask.sum(-1)
                output["policy_weights"] = torch.clamp(
                    torch.exp(all_weights[:num_examples] + all_weights[num_examples:]), max = 1)
        loss_type = trainer.loss_type
        if trainer.args.rpo_alpha is not None or "sft" in loss_type:
            # Mean over the completion mask: legacy ignore_index = 0 dropped real completion tokens with id 0.
            keep = loss_mask[:num_examples, :-1]
            output["nll_loss"] = -token_logps[:num_examples, :-1][keep].sum() / keep.sum()
        if "ipo" in loss_type:
            all_logps = all_logps / loss_mask.sum(-1)
        ld_alpha = getattr(trainer.args, "ld_alpha", None)
        if ld_alpha is not None and not is_ref_model:
            # LD-DPO split counts from the first completion token (TRL 1.x), not absolute sequence position.
            comp_mask = loss_mask[:, :-1]
            comp_pos = comp_mask.cumsum(dim = 1)
            comp_lens = comp_mask.sum(dim = 1)
            public_lengths = torch.minimum(comp_lens[:num_examples], comp_lens[num_examples:])
            public_lengths = torch.cat([public_lengths, public_lengths], dim = 0).unsqueeze(1)
            ld_logps = per_token_logps[:, 1:]
            front_logps = (ld_logps * (comp_mask & (comp_pos <= public_lengths))).sum(dim = 1)
            rear_logps = (ld_logps * (comp_mask & (comp_pos > public_lengths))).sum(dim = 1)
            all_logps = front_logps + ld_alpha * rear_logps
        output["chosen_logps"] = all_logps[:num_examples]
        output["rejected_logps"] = all_logps[num_examples:]
        # Every position has V logits, so the mean of per-position means equals TRL's mean over all logits.
        output["mean_chosen_logits"] = mean_logits[:num_examples][loss_mask[:num_examples]].mean()
        output["mean_rejected_logits"] = mean_logits[num_examples:][loss_mask[num_examples:]].mean()
        return output

    concatenated_forward._unsloth_cpu = True
    return concatenated_forward


def _kto_chunked_forward(trainer, original):
    """TRL only takes .nansum() of the returned logits, so per-position vocabulary sums ([B, L]) stand in for them."""
    from .ops import _plain_head_weight

    def scores(target, model, input_ids, attention_mask, labels, logps_only = False):
        pad = getattr(trainer, "label_pad_token_id", -100)  # TRL 0.27+ (trl.experimental.kto) hardcodes -100
        shifted = labels[:, 1:]
        loss_mask = shifted != pad
        # One target per position (the last a dummy) so every position's logits sum is scored, as TRL sums them.
        targets = torch.cat((shifted.masked_fill(~loss_mask, 0), shifted.new_zeros(shifted.shape[0], 1)), dim = 1)
        keep = torch.cat((loss_mask, loss_mask.new_zeros(loss_mask.shape[0], 1)), dim = 1) if logps_only else None
        outputs = _chunked_token_logps(target, model, input_ids, attention_mask, targets, score_mask = keep)
        if outputs is None:
            return None
        logps = (outputs["log_probs"][:, :-1] * loss_mask).sum(-1)
        if logps_only:
            return logps, None
        vocab = _plain_head_weight(target.get_output_embeddings()).shape[0]
        return logps, outputs["mean_logits"] * float(vocab)

    def forward(model, batch):
        target = _chunked_head_target(trainer, model)
        if target is None or batch["completion_input_ids"].shape != batch["completion_labels"].shape:
            return original(model, batch)
        KL_logps = None
        if trainer.calculate_KL:
            with torch.no_grad():
                kl = scores(target, model, batch["KL_completion_input_ids"], batch["KL_completion_attention_mask"],
                            batch["KL_completion_labels"], logps_only = True)
            if kl is None:
                return original(model, batch)
            KL_logps = kl[0]
        completion = scores(target, model, batch["completion_input_ids"], batch["completion_attention_mask"],
                            batch["completion_labels"])
        if completion is None:
            return original(model, batch)
        completion_logps, completion_logit_sums = completion
        if completion_logps.shape[0] != len(batch["label"]):
            raise ValueError(
                "There is a mismatch between the number of examples in this batch and the number of "
                "examples for which an output sequence was predicted."
            )
        chosen_idx = [i for i in range(completion_logps.shape[0]) if batch["label"][i] is True]
        rejected_idx = [i for i in range(completion_logps.shape[0]) if batch["label"][i] is False]
        return (completion_logps[chosen_idx, ...], completion_logps[rejected_idx, ...],
                completion_logit_sums[chosen_idx, ...], completion_logit_sums[rejected_idx, ...], KL_logps)

    forward._unsloth_cpu = True
    _install_kto_chunked_reference(trainer, scores)
    return forward


def _install_kto_chunked_reference(trainer, scores):
    module = type(trainer).get_batch_loss_metrics.__module__
    original = getattr(trainer, "compute_reference_log_probs", None)
    if original is None or (getattr(type(trainer).compute_reference_log_probs, "__module__", "") or "") != module \
            or getattr(original, "_unsloth_cpu", False):
        return

    @functools.wraps(original)
    def compute_reference_log_probs(padded_batch):
        from contextlib import nullcontext
        ref_model = getattr(trainer, "ref_model", None)
        model = trainer.model if ref_model is None else ref_model
        prefixes = ("", "KL_") if trainer.calculate_KL else ("",)
        out = []
        # Encoder-decoder batches carry no completion_input_ids: TRL's method.
        if not getattr(trainer, "is_encoder_decoder", False) and all(
                p + "completion_input_ids" in padded_batch and
                padded_batch[p + "completion_input_ids"].shape == padded_batch[p + "completion_labels"].shape
                for p in prefixes):
            with torch.no_grad(), (trainer.null_ref_context() if ref_model is None else nullcontext()):
                target = _chunked_head_target(trainer, model)
                for p in prefixes if target is not None else ():
                    result = scores(target, model, padded_batch[p + "completion_input_ids"],
                                    padded_batch[p + "completion_attention_mask"], padded_batch[p + "completion_labels"],
                                    logps_only = True)
                    if result is None:
                        break
                    out.append(result[0])
        if len(out) != len(prefixes):
            return original(padded_batch)
        return out[0], (out[1] if trainer.calculate_KL else None)

    compute_reference_log_probs._unsloth_cpu = True
    trainer.compute_reference_log_probs = compute_reference_log_probs


# trainer module suffix -> (the method replaced per instance, the methods it relies on / feeds, factory)
_CHUNKED_PREFERENCE_FORWARDS = {
    "orpo_trainer": ("concatenated_forward", ("concatenated_inputs", "get_batch_logps", "get_batch_loss_metrics"),
                     _orpo_chunked_forward),
    "cpo_trainer": ("concatenated_forward", ("concatenated_inputs", "get_batch_logps", "get_batch_loss_metrics"),
                    _cpo_chunked_forward),
    "dpo_trainer": ("concatenated_forward", ("concatenated_inputs", "get_batch_loss_metrics", "compute_ref_log_probs"),
                    _dpo_chunked_forward),
    "kto_trainer": ("forward", ("get_batch_logps", "get_batch_loss_metrics", "_compute_kl_logps"),
                    _kto_chunked_forward),
}


_GRPO_SCORER_ARGS = ("model", "input_ids", "attention_mask", "logits_to_keep", "batch_size", "compute_entropy")


def _grpo_chunked_scorer(trainer, original, arity):
    """TRL's dense GRPO scorer without the [B, T, V] logits, in row chunks."""
    from .ops import _plain_head_weight

    @functools.wraps(original)
    def score(model, input_ids, attention_mask, logits_to_keep, batch_size = None, compute_entropy = False, *args, **kwargs):
        target = _chunked_head_target(trainer, model)
        head = _plain_head_weight(target.get_output_embeddings()) if target is not None else None
        temperature = getattr(trainer, "temperature", None)
        # With autocast or a trainable head, per-chunk fp32 softmax in the grad pass costs more than TRL's bf16 logits.
        if (head is None or head.requires_grad or head.dtype != torch.float32 or torch.is_autocast_enabled("cpu") or args or any(v is not None and v is not False for v in kwargs.values())
                or not isinstance(logits_to_keep, int) or not 0 < logits_to_keep < input_ids.shape[1]
                or not isinstance(temperature, (int, float)) or temperature <= 0
                or (compute_entropy and getattr(trainer, "_entropy_bonus_enabled", False))):
            return original(model, input_ids, attention_mask, logits_to_keep, batch_size, compute_entropy, *args, **kwargs)
        size = batch_size or input_ids.shape[0]
        all_logps, all_entropies, outputs = [], [], None
        target._unsloth_cpu_logps_rollout = (float(temperature), bool(compute_entropy))
        try:
            for start in range(0, input_ids.shape[0], size):
                ids = input_ids[start:start + size]
                outputs = _chunked_token_logps(target, model, ids, attention_mask[start:start + size], ids[:, -logits_to_keep:])
                if outputs is None:
                    break
                all_logps.append(outputs["log_probs"])
                if compute_entropy:
                    all_entropies.append(outputs["entropy"])
        finally:
            target.__dict__.pop("_unsloth_cpu_logps_rollout", None)
        if outputs is None:  # a wrapper replaced the patched forward
            return original(model, input_ids, attention_mask, logits_to_keep, batch_size, compute_entropy, *args, **kwargs)
        result = (torch.cat(all_logps, dim = 0), torch.cat(all_entropies, dim = 0) if compute_entropy else None)
        return result + (None,) * (arity - 2)

    score._unsloth_cpu = True
    return score


def _install_grpo_chunked_scorer(trainer):
    import inspect
    name = "_get_per_token_logps_and_entropies"
    method = getattr(type(trainer), name, None)
    if method is None or (getattr(method, "__module__", "") or "") != "trl.trainer.grpo_trainer" or name in vars(trainer):
        return False
    try:
        func = inspect.unwrap(method)
        params = tuple(inspect.signature(func).parameters)[1:]
        source = inspect.getsource(func)
    except (TypeError, ValueError, OSError):
        return False
    if params[:len(_GRPO_SCORER_ARGS)] != _GRPO_SCORER_ARGS or "selective_log_softmax" not in func.__code__.co_names \
            or "fused_lm_head" in source:
        return False
    if "return logps, entropies, aux_loss" in source:
        arity = 3
    elif "return logps, entropies\n" in source:
        arity = 2
    else:
        return False
    setattr(trainer, name, _grpo_chunked_scorer(trainer, getattr(trainer, name), arity))
    return True


def _install_chunked_preference_forward(trainer):
    """Skips subclasses that override the replaced method or what it relies on / feeds."""
    if os.environ.get("UNSLOTH_CPU_CHUNKED_PREFERENCE", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if _install_grpo_chunked_scorer(trainer):
        return True
    module = getattr(getattr(type(trainer), "get_batch_loss_metrics", None), "__module__", "") or ""
    if not module.startswith("trl."):
        return False
    spec = _CHUNKED_PREFERENCE_FORWARDS.get(module.rsplit(".", 1)[-1])
    if spec is None:
        return False
    method, relies_on, factory = spec
    for name in (method, *relies_on):
        if (getattr(getattr(type(trainer), name, None), "__module__", "") or "") != module:
            return False
    bound = getattr(trainer, method)
    if getattr(bound, "_unsloth_cpu", False):
        return True
    setattr(trainer, method, factory(trainer, bound))
    return True


_PACKED_HEAD_TRAINER_MODULES = ("trl.trainer.sft_trainer", "trl.trainer.iterative_sft_trainer")


def _densify_packed_heads(trainer):
    """A packed lm_head falls back to full logits or whole decodes in preference, distillation and RL losses."""
    owner = next((c for c in type(trainer).__mro__ if (c.__module__ or "").startswith("trl.")), None)
    if owner is None or owner.__module__ in _PACKED_HEAD_TRAINER_MODULES:
        return 0
    decoded = 0
    for name in ("model", "ref_model", "teacher_model"):
        model = vars(trainer).get(name)
        get_head = getattr(model, "get_output_embeddings", None)
        head = get_head() if callable(get_head) else None
        densify = getattr(head, "unsloth_densify", None)
        if callable(densify) and getattr(head, "_unsloth_packed_lm_head", False):
            decoded += bool(densify(reason = f"the {owner.__name__} loss scores a dense lm_head"))
    return decoded


def _install_cpu_rollout_cache(trainer):
    # TRL 0.x has no generation_kwargs, and its GKD samples inside training_step.
    if not getattr(trainer.args, "gradient_checkpointing", False):
        return
    for method, suffix in (
        ("_generate", ".online_dpo_trainer"), ("_maybe_generate", ".gkd_trainer"), ("training_step", ".gkd_trainer"),
    ):
        original = getattr(trainer, method, None)
        module = getattr(original, "__module__", "") or ""
        if not module.startswith("trl.") or not module.endswith(suffix):
            continue
        if getattr(original, "_unsloth_cpu_rollout_cache", False):
            return

        @functools.wraps(original)
        def generate(*args, **kwargs):
            config = getattr(trainer, "generation_config", None)
            has_settings = "generation_kwargs" in vars(trainer)
            settings = vars(trainer).get("generation_kwargs")
            if (
                os.environ.get("UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE", "1") == "0"
                or getattr(trainer, "use_vllm", False)
                or not hasattr(trainer.model, "_unsloth_cpu_load_mode")
                or "use_cache" in (getattr(trainer.args, "generation_kwargs", None) or {})
                or getattr(config, "use_cache", None) is not False
                or (has_settings and (not isinstance(settings, dict) or settings.get("use_cache") is not False))
            ):
                return original(*args, **kwargs)
            from copy import copy
            try:
                trainer.generation_config = copy(config)
                trainer.generation_config.use_cache = True
                if has_settings:
                    trainer.generation_kwargs = dict(settings, use_cache = True)
                return original(*args, **kwargs)
            finally:
                trainer.generation_config = config
                if has_settings:
                    trainer.generation_kwargs = settings

        generate._unsloth_cpu_rollout_cache = True
        setattr(trainer, method, generate)
        return


def _preserve_cpu_rollout_checkpointing(trainer):
    # TRL re-checkpoints every layer after generation and no-grad scoring, dropping a per-layer selection.
    generate = getattr(trainer, "_generate_and_score_completions", None)
    if getattr(generate, "__module__", None) not in ("trl.trainer.grpo_trainer", "trl.trainer.rloo_trainer"):
        return
    if getattr(generate, "_unsloth_cpu_restore_gc", False):
        return

    @functools.wraps(generate)
    def generate_and_score_completions(*args, **kwargs):
        model = trainer.model
        if not hasattr(model, "_unsloth_cpu_load_mode") or not _is_activation_checkpointing(model):
            return generate(*args, **kwargs)
        # Only the modules that own the checkpoint function, not forwarding PEFT wrappers.
        active = [m for m in model.modules() if "_gradient_checkpointing_func" in vars(m)
                  and getattr(m, "gradient_checkpointing", False) is True]
        try:
            for m in active:
                m.gradient_checkpointing = False
            return generate(*args, **kwargs)
        finally:
            for m in active:
                m.gradient_checkpointing = True

    generate_and_score_completions._unsloth_cpu_restore_gc = True
    trainer._generate_and_score_completions = generate_and_score_completions


def _rope_cache_key(model):
    """The config fields that set the rotary frequencies, or None for a model without RoPE."""
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    config = getattr(model, "config", None)
    config = getattr(config, "text_config", None) or config
    fields = ("rope_parameters", "rope_scaling", "rope_theta", "max_position_embeddings")
    key = tuple((name, repr(getattr(config, name, None))) for name in fields)
    return key if any(name != "max_position_embeddings" and value != "None" for name, value in key) else None


def _sync_reference_rope(model, ref):
    """Share the policy's rotary modules and RoPE config with the reference: TRL's reload drops load-time scaling."""
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    while hasattr(ref, "_orig_mod"):
        ref = ref._orig_mod

    def frequencies(module):
        # Substring match: Gemma 3 names its buffers per layer type (sliding_attention_inv_freq).
        return {k: v for k, v in getattr(module, "_buffers", {}).items() if "inv_freq" in k and v is not None}

    pairs, differs = [], False
    for name, module in model.named_modules(remove_duplicate = False):
        source = frequencies(module)
        if not source or not name or next(module.parameters(), None) is not None:
            continue
        try:
            target = ref.get_submodule(name)
        except AttributeError:
            continue
        current = frequencies(target)
        if not current or target is module:
            continue
        pairs.append(name)
        differs = differs or type(module) is not type(target) or source.keys() != current.keys() or any(
            v.shape != current[k].shape or not torch.equal(v.detach().cpu(), current[k].detach().cpu())
            for k, v in source.items()
        )
    configs = [(getattr(model, "config", None), getattr(ref, "config", None))]
    if all(hasattr(c, "get_text_config") for c in configs[0]):
        text = (configs[0][0].get_text_config(), configs[0][1].get_text_config())
        if text[0] is not configs[0][0]:
            configs.append(text)
    fields = (
        "rope_parameters", "rope_scaling", "rope_theta", "max_position_embeddings", "original_max_position_embeddings",
    )
    changes = [
        (dst, field, getattr(src, field))
        for src, dst in configs
        if src is not None and dst is not None
        for field in fields
        if hasattr(src, field) and repr(getattr(src, field)) != repr(getattr(dst, field, None))
    ]
    if not pairs or not (differs or changes):
        return False
    import copy
    for name in pairs:
        parent, _, child = name.rpartition(".")
        setattr(ref.get_submodule(parent) if parent else ref, child, model.get_submodule(name))
    for dst, field, value in changes:
        try:
            setattr(dst, field, copy.deepcopy(value))
        except Exception:
            pass
    return True


def _complete_reference_adapter(model):
    """TRL matches ".default." when copying to "ref", missing PEFT ParameterDict entries that end in ".default"."""
    if model is None or "ref" not in (getattr(model, "peft_config", None) or {}):
        return
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not name.endswith(".default"):
                continue
            try:
                ref = model.get_parameter(name[:-len("default")] + "ref")
            except AttributeError:
                continue
            if ref is not param and ref.shape == param.shape:
                ref.copy_(param)


def _resize_reference_vocab(model, ref, policy, target):
    """TRL reloads the original checkpoint for the reference, with the row count from before resize_model_vocab."""
    pairs = []
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        left = getattr(model, getter, lambda: None)()
        right = getattr(ref, getter, lambda: None)()
        if left is None and right is None:
            continue
        if type(left) is not type(right) or getattr(left, "weight", None) is None:
            return False
        pairs.append((left.weight, right.weight))
        if getattr(left, "bias", None) is not None and getattr(right, "bias", None) is not None:
            pairs.append((left.bias, right.bias))
    if not pairs:
        return False
    allowed = {(a.data_ptr(), b.data_ptr()) for a, b in pairs}
    rows = {a.shape[0] for a, _ in pairs}
    for key, src in policy.items():
        dst = target[key]
        if src.shape == dst.shape:
            continue
        if (
            (src.data_ptr(), dst.data_ptr()) not in allowed
            or src.ndim != dst.ndim or src.shape[1:] != dst.shape[1:]
        ):
            return False
    if len(rows) != 1 or not callable(getattr(ref, "resize_token_embeddings", None)):
        return False
    # Every row is overwritten by the policy's next: keep the new-row init off the training RNG.
    with torch.random.fork_rng(devices = []):
        ref.resize_token_embeddings(rows.pop(), mean_resizing = False)
    return True


def _honour_cpu_gradient_checkpointing_off(trainer):
    """Non-SFT TRL configs default gradient_checkpointing to True, and train() re-enables it on the model."""
    training_args = getattr(trainer, "args", None)
    model = getattr(trainer, "model", None)
    if training_args is None or not isinstance(model, torch.nn.Module) or not _args_checkpointing(training_args):
        return
    if not any(klass.__module__.startswith("trl.") for klass in type(trainer).__mro__):
        return
    # Outermost wins: for_training on a PeftModel records the choice there.
    choice = next((vars(candidate)["_unsloth_cpu_gradient_checkpointing"] for candidate in _chunked_ce_candidates(model)
                   if "_unsloth_cpu_gradient_checkpointing" in vars(candidate)), None)
    if choice is not False:
        return
    _args_checkpointing_off(training_args)
    if _is_activation_checkpointing(model) and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()


# TRL trainers whose policy forward is [rows per example x batch, longest row].
_AUTO_GC_ROWS = {"dpo_trainer": 2, "orpo_trainer": 2, "cpo_trainer": 2, "reward_trainer": 2, "kto_trainer": 1}
# These can keep a long prompt whole, so max_length does not bound their rows (KTO: unless its collator truncates).
_AUTO_GC_ROW_COLUMNS = {
    "orpo_trainer": ("chosen_input_ids", "rejected_input_ids"), "cpo_trainer": ("chosen_input_ids", "rejected_input_ids"),
    "kto_trainer": ("completion_input_ids",),
}


def _longest_preference_row(trainer, name):
    length = getattr(trainer.args, "max_length", None)
    if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
        return None
    columns = _AUTO_GC_ROW_COLUMNS.get(name)
    if columns is None or getattr(getattr(trainer, "data_collator", None), "max_length", None):
        return length
    try:
        import pyarrow.compute as pc
        table = trainer.train_dataset.data
        return max(length, *(pc.max(pc.list_value_length(table.column(column))).as_py() or 0 for column in columns))
    except Exception:
        return None  # streamed or custom dataset


def _auto_preference_gradient_checkpointing(trainer):
    """Runs at train(): TRL 0.29+ loads the reference model after Trainer.__init__."""
    import sys
    if os.environ.get("UNSLOTH_CPU_PREFERENCE_AUTO_GC", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    training_args, model = getattr(trainer, "args", None), getattr(trainer, "model", None)
    owner = next((klass for klass in type(trainer).__mro__ if klass.__module__.startswith("trl.")), None)
    name = owner.__module__.rsplit(".", 1)[-1] if owner is not None else ""
    if name not in _AUTO_GC_ROWS or not isinstance(model, torch.nn.Module) or getattr(trainer, "is_encoder_decoder", False):
        return None
    length = _longest_preference_row(trainer, name)
    if length is None:
        return None
    # No full logits: Unsloth's chunked forward, a reward head, or TRL 1.x's fused LM head.
    method = _CHUNKED_PREFERENCE_FORWARDS.get(name, (None,))[0]
    chunked = name == "reward_trainer" or hasattr(sys.modules.get(owner.__module__), "add_fused_lm_head") or \
        (method is not None and getattr(getattr(trainer, method, None), "_unsloth_cpu", False)
         and _chunked_head_target(trainer, model) is not None)  # else the chunked forward runs TRL's, with full logits
    batch = getattr(training_args, "per_device_train_batch_size", None) or 1
    return _auto_cpu_gradient_checkpointing(
        model, training_args, shape = (_AUTO_GC_ROWS[name] * batch, length), chunked = bool(chunked),
    )


class _checkpointing_by_batch:
    """Picks layers to recompute per forward: GRPO / RLOO know row length only then; TRL re-enables checkpointing."""

    def __init__(self, trainer):
        self.trainer, self.budget = trainer, None
        self.off, self.call, self.said, self.installed = [], {}, False, False
        self.used = 0  # by earlier forwards of the same loss: TRL < 0.24 scores chosen and rejected rewards apart

    def __enter__(self):
        try:
            found = self._find()
        except Exception:
            found = None
        if found is not None:
            self._wrap_compute_loss(*found)
        return self

    def __exit__(self, *exc):
        if self.installed:
            self.installed = False
            if self.own is None:
                vars(self.trainer).pop("compute_loss", None)
            else:
                self.trainer.compute_loss = self.own
        return False

    def _wrap_compute_loss(self, owner, backbone):
        original, self.own, self.owner = self.trainer.compute_loss, vars(self.trainer).get("compute_loss"), owner

        @functools.wraps(original)
        def compute_loss(*args, **kwargs):
            self.used = 0
            handles = [backbone.register_forward_pre_hook(self._before, with_kwargs = True),
                       backbone.register_forward_hook(self._after, always_call = True)]
            if owner is not None:
                handles.append(owner.register_forward_pre_hook(self._note_call, with_kwargs = True))
            try:
                return original(*args, **kwargs)
            finally:
                for handle in handles:
                    handle.remove()
                self._after()
        self.trainer.compute_loss, self.installed = compute_loss, True

    def _find(self):
        trainer, model = self.trainer, getattr(self.trainer, "model", None)
        if getattr(trainer, "model_init", None) is not None:
            return None
        owner = next((klass for klass in type(trainer).__mro__ if klass.__module__.startswith("trl.")), None)
        name = owner.__module__.rsplit(".", 1)[-1] if owner is not None else ""
        if name in _AUTO_GC_ROWS:
            if os.environ.get("UNSLOTH_CPU_PREFERENCE_AUTO_GC", "1").strip().lower() in ("0", "false", "no", "off"):
                return None
        elif name not in ("grpo_trainer", "rloo_trainer"):
            return None
        if not isinstance(model, torch.nn.Module) or getattr(trainer, "is_encoder_decoder", False) \
                or getattr(model, "_unsloth_cpu_gradient_checkpointing", None) != "unsloth" \
                or not _args_checkpointing(trainer.args) \
                or (getattr(trainer.args, "gradient_checkpointing_kwargs", None) or {}).get("selective") \
                or os.environ.get("UNSLOTH_CPU_AUTO_GC", "1").strip().lower() in ("0", "false", "no", "off"):
            return None
        config = getattr(model, "config", None)
        text = getattr(config, "get_text_config", lambda: config)()
        # Trainer.train switches checkpointing on later, so the flags are read at each forward.
        layers = _decoder_layers(model, getattr(text, "num_hidden_layers", None))
        if not layers:
            return None
        inner = {id(layer) for layer in layers}
        backbone = next((m for m in model.modules() if any(
            isinstance(child, torch.nn.ModuleList) and any(id(layer) in inner for layer in child) for child in m.children())), None)
        if backbone is None:
            return None
        self.model, self.layers, self.headless = model, layers, name == "reward_trainer"
        return next((m for m in model.modules() if m is not backbone and callable(getattr(m, "get_output_embeddings", None))
                     and any(child is backbone for child in m.children())), None), backbone

    def _note_call(self, module, args, kwargs):
        self.call = kwargs

    def _loss_rows(self, length):
        owner = vars(self.owner if self.owner is not None else self.model)
        chunked = self.headless or self.call.get("fused_lm_head") is True or any(
            owner.get(key) is not None for key in ("_unsloth_cpu_logps_targets", "_unsloth_cpu_logps_rollout"))
        keep = self.call.get("logits_to_keep")
        return (min(keep, length) if isinstance(keep, int) and not isinstance(keep, bool) and keep > 0 else length), chunked

    def _before(self, module, args, kwargs):
        self._restore()
        if not torch.is_grad_enabled() or not module.training \
                or not all(getattr(layer, "gradient_checkpointing", False) for layer in self.layers):
            return
        rows = kwargs.get("input_ids", args[0] if args else None)
        rows = rows if rows is not None else kwargs.get("inputs_embeds")
        if not isinstance(rows, torch.Tensor) or rows.dim() < 2:
            return
        batch, length = rows.shape[:2]
        kept, chunked = self._loss_rows(length)
        estimate = _activation_bytes_without_checkpointing(self.model, batch, length, chunked, parts = True)
        if estimate is None:
            return
        needed, loss, count, kept_input, widest = estimate
        if not chunked and kept < length:
            needed, loss = needed - loss + loss * kept // length, loss * kept // length
        if self.budget is None:
            available, ranks = available_ram(), _local_ranks()
            self.budget = 0 if available is None else (available - _optimizer_bytes(self.model) * ranks) // 2 // ranks
        eager = _eager_layers((needed, loss, count, kept_input, widest), self.budget - self.used)
        if eager < count:
            from .loader import _non_reentrant_checkpointing_on
            if os.environ.get("UNSLOTH_CPU_PARTIAL_GC", "1").strip().lower() in ("0", "false", "no", "off") \
                    or not _non_reentrant_checkpointing_on(self.model):
                eager = 0
        self.used += needed if eager == count else loss + (count - eager) * kept_input + eager * widest
        if eager < 1:
            return
        self.off = self.layers[count - eager:]
        for layer in self.off:
            layer.gradient_checkpointing = False
        if not self.said:
            self.said = True
            print(f"Unsloth (CPU): activations for {batch} x {length} tokens take ~{needed / 1024 ** 3:.2f} GB, so gradient "
                  f"checkpointing recomputes {count - eager} of {count} layers (decided for each batch). "
                  "Pass use_gradient_checkpointing = True or set UNSLOTH_CPU_AUTO_GC=0 to recompute all of them.")

    def _restore(self):
        for layer in self.off:
            layer.gradient_checkpointing = True
        self.off = []

    def _after(self, *args):
        self._restore()
        self.call = {}


def _patch_cpu_preference_trainers(trainer_cls):
    """Hooks the accelerator setup in Trainer.__init__: sees every TRL trainer without importing trl.experimental."""
    original = trainer_cls.create_accelerator_and_postprocess
    if getattr(original, "_unsloth_cpu_preference", False):
        return

    @functools.wraps(original)
    def create_accelerator_and_postprocess(self, *args, **kwargs):
        # Also covers activation_offloading set on the config after it was built.
        _cpu_activation_offloading_off(self.args)
        _honour_cpu_gradient_checkpointing_off(self)
        # TRL added its "ref" adapter before this, and hashes / scores it after.
        _complete_reference_adapter(vars(self).pop("_unsloth_new_ref_adapter", None))
        result = original(self, *args, **kwargs)
        _densify_packed_heads(self)
        _preserve_cpu_rollout_checkpointing(self)
        _install_cpu_rollout_cache(self)
        # TRL's score cache key hashes only reference weights, but ld_alpha and RoPE settings change the scores too.
        scorer = getattr(getattr(type(self), "_precompute_ref_logps", None), "__module__", "") or ""
        if (
            scorer.startswith("trl.") and scorer.endswith(("dpo_trainer", "kto_trainer"))
            and getattr(self.args, "precompute_ref_log_probs", False)
        ):
            precompute = getattr(self, "_precompute_ref_logps", None)
            if callable(precompute) and not getattr(precompute, "_unsloth_ld_alpha_key", False):
                from copy import copy
                from datasets.fingerprint import Hasher

                @functools.wraps(precompute)
                def precompute_ld(dataset, *args, **kwargs):
                    # TRL 0.29 - 1.9 DPO scores a reloaded implicit reference here, inside its __init__.
                    policy = vars(self).get("_unsloth_implicit_ref_policy")
                    ref = getattr(self, "ref_model", None)
                    if (
                        policy is not None and ref is not None and self.model is policy
                        and not self.is_deepspeed_enabled and not self.is_fsdp_enabled
                    ):
                        _sync_reference_rope(policy, ref)
                    fingerprint = getattr(dataset, "_fingerprint", None)
                    if isinstance(fingerprint, str):
                        extra = []
                        if getattr(self.args, "ld_alpha", None) is not None:
                            extra.append(("unsloth_ld_alpha", float(self.args.ld_alpha)))
                        ref = getattr(self, "ref_model", None)
                        rope = _rope_cache_key(self.model if ref is None else ref)
                        if rope is not None:
                            extra.append(("unsloth_rope", rope))
                        if extra:
                            dataset = copy(dataset)
                            for item in extra:
                                fingerprint = Hasher.hash((fingerprint, *item))
                            dataset._fingerprint = fingerprint
                    return precompute(dataset, *args, **kwargs)

                precompute_ld._unsloth_ld_alpha_key = True
                self._precompute_ref_logps = precompute_ld
        try:
            _install_chunked_preference_forward(self)
        except Exception:
            pass
        return result

    create_accelerator_and_postprocess._unsloth_cpu = getattr(original, "_unsloth_cpu", False)
    create_accelerator_and_postprocess._unsloth_cpu_preference = True
    trainer_cls.create_accelerator_and_postprocess = create_accelerator_and_postprocess


def _count_sft_tokens(trainer, model, inputs):
    """TRL's num_tokens bookkeeping from SFTTrainer.compute_loss, which the chunked path bypasses."""
    metrics = getattr(trainer, "_metrics", None)
    if metrics is None or not hasattr(trainer, "_total_train_tokens"):
        return
    mode = "train" if model.training else "eval"
    if mode == "train":
        mask = inputs.get("attention_mask", None)
        if mask is not None:
            trainer._total_train_tokens += trainer.accelerator.gather_for_metrics(mask.sum()).sum().item()
        elif inputs.get("position_ids", None) is not None:
            # mrope ids are [planes, batch, seq]: count one plane so each position counts once.
            position_ids = inputs["position_ids"]
            count = position_ids[0].numel() if position_ids.ndim == 3 else position_ids.numel()
            local = torch.tensor(count, device = position_ids.device)
            trainer._total_train_tokens += trainer.accelerator.gather_for_metrics(local).sum().item()
    metrics[mode]["num_tokens"] = [trainer._total_train_tokens]


def _trl_fused_lm_head_available():
    try:
        import trl.trainer.utils as trl_utils
    except Exception:
        return False
    return hasattr(trl_utils, "add_fused_lm_head")


def _cpu_sft_token_metrics(trainer, model, inputs, num_items, target_entropy = False):
    """Row-chunked SFT metrics, or None for the dense path; target_entropy: over shifted targets (TRL 1.3 - 1.14)."""
    from .ops import _plain_lm_head, sft_scoring_rows
    from trl.trainer import sft_trainer

    labels = inputs.get("labels")
    mask = inputs.get("attention_mask")
    loss_type = str(_name(getattr(trainer.args, "loss_type", None) or "nll"))
    dft = loss_type == "dft"
    if (not isinstance(labels, torch.Tensor) or labels.ndim != 2 or "input_ids" not in inputs
            or (mask is None and "position_ids" not in inputs) or (mask is not None and mask.shape != labels.shape)
            or getattr(trainer, "num_virtual_tokens", 0) or getattr(trainer.args, "use_liger_kernel", False)
            or trainer.label_smoother is not None or torch.is_autocast_enabled("cpu")
            or trainer.compute_loss_func is not (getattr(sft_trainer, "dft_loss", False) if dft else None)
            or (dft and "shift_labels" in inputs) or loss_type not in ("nll", "dft")
            or inputs["input_ids"].shape != labels.shape or inputs.get("logits_to_keep") is not None
            or "num_logits_to_keep" in inputs
            or not hasattr(trainer, "_total_train_tokens") or not hasattr(trainer, "_metrics")
            or getattr(trainer, "_tp_size", 1) not in (1, None)
            # The route is chosen per rank from local shapes, and its metric gathers differ in order from TRL's.
            or getattr(getattr(trainer, "accelerator", None), "num_processes", 1) != 1):
        return None
    target = _chunked_head_target(trainer, model)
    if target is None or not _plain_lm_head(target):
        return None
    from transformers.loss.loss_utils import ForCausalLMLoss
    hooks = torch.nn.modules.module
    # A custom model loss (NLL reads it) or a global hook (sees the lm_head call) needs the stock forward.
    if ((not dft and (hasattr(target, "_loss_function") or target.loss_function is not ForCausalLMLoss))
            or hooks._global_forward_hooks or hooks._global_forward_pre_hooks or hooks._global_backward_hooks
            or getattr(hooks, "_global_backward_pre_hooks", None)):
        return None
    weight = target.get_output_embeddings().weight
    # Skip the checkpointed trainable head and batches under two chunks (no saving over dense).
    if (weight.dtype != torch.float32 or hasattr(weight, "placements") or (torch.is_grad_enabled() and weight.requires_grad)
            or labels.numel() < 2 * sft_scoring_rows(weight.size(0))):
        return None
    kwargs = dict(inputs, use_cache = False)
    kwargs.pop("labels")
    kwargs.pop("_prediction_loss_only", None)  # TRL >= 0.29 prediction_step marker, popped by its compute_loss
    shifted = kwargs.pop("shift_labels", None)
    if shifted is None:
        shifted = torch.nn.functional.pad(labels, (0, 1), value = -100)[:, 1:]
    if shifted.shape != labels.shape:
        return None
    valid = shifted != -100
    if not bool(valid.any()):
        return None  # TRL's own 0 / 0 handling differs by version
    target._unsloth_cpu_sft_targets = shifted.masked_fill(~valid, 0)
    try:
        out = model(**kwargs)
    finally:
        target.__dict__.pop("_unsloth_cpu_sft_targets", None)
    if not isinstance(out, dict) or "correct" not in out:
        return None  # a wrapper replaced the patched forward
    lp = out["log_probs"]
    terms = -lp.exp().detach() * lp if dft else -lp
    loss = terms.masked_fill(~valid, 0).sum()
    counted = num_items is not None and (dft or trainer.model_accepts_loss_kwargs)
    loss = loss / (num_items if counted else valid.sum())
    if counted and getattr(trainer.args, "average_tokens_across_devices", False):
        loss *= trainer.accelerator.num_processes // getattr(trainer, "get_tp_size", lambda: 1)()
    entropy = out["entropy"]
    gather = trainer.accelerator.gather_for_metrics
    metrics = trainer._metrics["train" if trainer.model.training else "eval"]
    total = gather(valid.sum()).sum()
    if target_entropy:
        entropy_sum = gather(entropy.masked_fill(~valid, 0).sum()).sum()
        metrics["entropy"].append((entropy_sum / total).item() if total > 0 else 0.0)
    else:
        entropy = entropy.mean() if mask is None else (entropy * mask).sum() / mask.sum()
        metrics["entropy"].append(gather(entropy).mean().item())
    _count_sft_tokens(trainer, model, inputs)
    correct = gather((out["correct"] & valid).sum()).sum()
    metrics["mean_token_accuracy"].append((correct / total.clamp_min(1)).item())
    return loss


def _cp_eval_sft_metrics(trainer, model, inputs, num_items, group):
    """Reduce sums over the CP group: per-rank means give 0 / 0 on padding-only shards and misweight uneven ones."""
    from transformers import Trainer
    from trl.trainer.sft_trainer import entropy_from_logits

    inputs["use_cache"] = False
    mask, shifted = inputs["attention_mask"], inputs["shift_labels"]
    loss, outputs = Trainer.compute_loss(trainer, model, inputs, return_outputs = True, num_items_in_batch = num_items)
    logits = outputs.logits
    valid = shifted != -100
    entropy = entropy_from_logits(logits)
    totals = torch.stack((
        (entropy * mask).sum().double(), mask.sum().double(),
        ((logits.argmax(-1) == shifted) & valid).sum().double(), valid.sum().double(),
    ))
    torch.distributed.all_reduce(totals, group = group)
    entropy_sum, attended, correct, total = totals
    # CP ranks hold identical totals, so gathering over all ranks keeps TRL's DP weighting.
    gather = trainer.accelerator.gather_for_metrics
    metrics = trainer._metrics["eval"]
    metrics["entropy"].append(gather((entropy_sum / attended).float()).mean().item())
    _count_sft_tokens(trainer, model, inputs)
    correct, total = gather(correct).sum(), gather(total).sum()
    metrics["mean_token_accuracy"].append((correct / total).item() if total > 0 else 0.0)
    return loss


def _patch_sft_compute_loss(sft_trainer_cls):
    """Chunked CE returns no logits, which TRL's entropy / token-accuracy metrics need: skip those."""
    original = sft_trainer_cls.compute_loss
    if getattr(original, "_unsloth_cpu", False):
        return
    from transformers import Trainer
    import inspect
    stock = inspect.unwrap(original)
    code = getattr(stock, "__code__", None)
    legacy = (getattr(stock, "__module__", "") == "trl.trainer.sft_trainer"
              and "entropy_from_logits" in getattr(code, "co_names", ()))
    target_entropy = "entropy_sum" in getattr(code, "co_varnames", ())

    @functools.wraps(original)
    def compute_loss(self, model, inputs, return_outputs = False, num_items_in_batch = None, **kwargs):
        # return_outputs: only our own prediction_step, not a subclass compute_loss reading outputs.logits.
        if legacy and not kwargs and (not return_outputs or (getattr(self, "_cpu_loss_only", False)
                                                             and getattr(type(self).compute_loss, "_unsloth_cpu", False))):
            manager = getattr(self, "_context_parallel_manager", None)
            if (manager is not None and not target_entropy and not return_outputs and not model.training
                    and not torch.is_grad_enabled() and getattr(manager, "mesh", None) is not None
                    and isinstance(inputs.get("attention_mask"), torch.Tensor) and isinstance(inputs.get("shift_labels"), torch.Tensor)
                    and inputs["attention_mask"].shape == inputs["shift_labels"].shape
                    and not getattr(self, "num_virtual_tokens", 0) and not getattr(self, "aux_loss_enabled", False)
                    and not getattr(self.args, "use_liger_kernel", False)):
                return _cp_eval_sft_metrics(self, model, inputs, num_items_in_batch, manager.mesh.get_group())
            if not torch.is_grad_enabled() or str(_name(getattr(self.args, "loss_type", None) or "nll")) == "dft":
                loss = _cpu_sft_token_metrics(self, model, inputs, num_items_in_batch, target_entropy)
                if loss is not None:
                    return (loss, {"loss": loss}) if return_outputs else loss
        chunked = None
        unwrapped = self.accelerator.unwrap_model(model) if getattr(self, "accelerator", None) is not None else model
        for candidate in (unwrapped, getattr(unwrapped, "base_model", None), getattr(getattr(unwrapped, "base_model", None), "model", None)):
            # vars(), not getattr: PEFT forwards attribute reads to the inner model, but writes stay on the wrapper.
            if candidate is not None and vars(candidate).get("_unsloth_cpu_chunked_ce", False):
                chunked = candidate
                break
            if (candidate is not None and vars(candidate).get("_unsloth_cpu_moe_ce")
                    and not return_outputs and not inputs.get("output_router_logits")
                    and "logits_to_keep" not in inputs and "num_logits_to_keep" not in inputs
                    and "labels" in inputs and not hasattr(candidate, "_loss_function")
                    and not candidate.config.output_router_logits and not getattr(self, "aux_loss_enabled", False)
                    and getattr(self, "compute_loss_func", None) is None and getattr(self, "label_smoother", None) is None
                    # TRL's fused LM head, when present, skips full logits, keeps metrics and casts mixed head dtypes.
                    and not _trl_fused_lm_head_available()):
                from .ops import _plain_head_weight
                from transformers.loss.loss_utils import ForCausalLMLoss
                weight = _plain_head_weight(candidate.get_output_embeddings())
                hooks = torch.nn.modules.module
                if (weight is not None and weight.device.type == "cpu" and candidate.loss_function is ForCausalLMLoss
                        and not (hooks._global_forward_hooks or hooks._global_forward_pre_hooks
                                 or hooks._global_backward_hooks or getattr(hooks, "_global_backward_pre_hooks", None))):
                    chunked = candidate
                    break
        if chunked is None:
            return original(self, model, inputs, return_outputs = return_outputs, num_items_in_batch = num_items_in_batch, **kwargs)
        if not torch.is_grad_enabled():
            # The stock forward returns logits here, which keeps TRL's entropy and accuracy metrics.
            return original(self, model, inputs, return_outputs = return_outputs, num_items_in_batch = num_items_in_batch, **kwargs)
        if str(_name(getattr(self.args, "loss_type", None) or "nll")) != "nll":
            # TRL's other SFT objectives (dft, ...) weight per-token logits: stock forward.
            return original(self, model, inputs, return_outputs = return_outputs, num_items_in_batch = num_items_in_batch, **kwargs)
        # Only this SFT step turns the chunked loss on; DPO / KTO / ORPO and plain forwards keep logits.
        inputs["use_cache"] = False
        chunked._unsloth_cpu_chunked_ce_active = True
        chunked._unsloth_cpu_grad_scaler = getattr(getattr(self, "accelerator", None), "scaler", None)
        try:
            result = Trainer.compute_loss(self, model, inputs, return_outputs = return_outputs, num_items_in_batch = num_items_in_batch)
        finally:
            chunked._unsloth_cpu_chunked_ce_active = False
            chunked._unsloth_cpu_grad_scaler = None
        _count_sft_tokens(self, model, inputs)
        return result

    compute_loss._unsloth_cpu = True
    sft_trainer_cls.compute_loss = compute_loss


# Notebooks still pass these to SFTTrainer; stock TRL (CPU backend) moved them to SFTConfig.
_LEGACY_SFT_KWARGS = {
    "dataset_text_field": "dataset_text_field",
    "max_seq_length": "max_length",
    "packing": "packing",
    "dataset_num_proc": "dataset_num_proc",
}


def _patch_max_seq_length_alias(config_cls):
    """TRL >= 0.20 dropped SFTConfig(max_seq_length), which notebooks and Studio pass: map it to max_length."""
    fields = getattr(config_cls, "__dataclass_fields__", {})
    if "max_seq_length" in fields or "max_length" not in fields:
        return
    original = config_cls.__init__
    if getattr(original, "_unsloth_cpu", False):
        return

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        if "max_seq_length" in kwargs:
            max_seq_length = kwargs.pop("max_seq_length")
            if max_seq_length is not None:
                kwargs["max_length"] = max_seq_length
        return original(self, *args, **kwargs)

    __init__._unsloth_cpu = True
    config_cls.__init__ = __init__


def _patch_note_unset_max_length(config_cls):
    """TRL's default looks like a chosen 1024: mark configs whose length was never set."""
    original = config_cls.__init__
    if getattr(original, "_unsloth_cpu_notes_length", False):
        return
    original_setattr = config_cls.__setattr__

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        unset = "max_length" not in kwargs and kwargs.get("max_seq_length") is None
        original(self, *args, **kwargs)
        if unset:
            vars(self)["_unsloth_cpu_length_unset"] = True

    def __setattr__(self, name, value):
        if name == "max_length":
            vars(self).pop("_unsloth_cpu_length_unset", None)
        original_setattr(self, name, value)

    __init__._unsloth_cpu_notes_length = True
    config_cls.__init__ = __init__
    config_cls.__setattr__ = __setattr__


def _default_sft_output_dir(model):
    config = getattr(model, "config", None)
    names = (model, getattr(config, "_name_or_path", None), getattr(getattr(config, "text_config", None), "_name_or_path", None))
    name = next((name.rstrip("/") for name in names if isinstance(name, str) and name.strip("/")), None)
    return f"{name.split('/')[-1]}-SFT" if name else "outputs"


def _default_max_length_to_model(model, training_args):
    """As on GPU: a max_length the caller did not set is the load's max_seq_length, not TRL's 1024."""
    length = getattr(model, "max_seq_length", None)
    if isinstance(length, int) and length > 0 and vars(training_args).get("_unsloth_cpu_length_unset", False):
        vars(training_args)["max_length"] = length


def _sft_loss_takes_num_items(trainer):
    """The CPU SFT loss divides by num_items_in_batch itself, whatever the model's accepts_loss_kwargs says."""
    if getattr(trainer, "compute_loss_func", None) is not None or getattr(trainer, "label_smoother", None) is not None:
        return False
    loss_type = str(_name(getattr(trainer.args, "loss_type", None) or "nll"))
    model = trainer.model
    for candidate in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
        if candidate is not None and vars(candidate).get("_unsloth_cpu_chunked_ce", False) and loss_type == "nll":
            return True
    try:
        import trl.trainer.utils as trl_utils
    except Exception:
        return False
    return hasattr(trl_utils, "add_fused_lm_head") and loss_type in ("nll", "dft")


def _count_items_for_sft_loss(trainer):
    """Without the count each micro-batch loss is its own mean, so accumulation / DDP weight rows wrongly."""
    if getattr(trainer, "model_accepts_loss_kwargs", True) or not _sft_loss_takes_num_items(trainer):
        return False
    trainer.model_accepts_loss_kwargs = True
    return True


def _text_row_input(text, bos, eos, ends, auto_eos):
    add_special_tokens = not (bos and text.startswith(bos))
    # A tokenizer appending EOS itself only does so with add_special_tokens on.
    if eos and not (auto_eos and add_special_tokens) and not text.rstrip().endswith(ends):
        text = text + eos
    return text, add_special_tokens


def _tokenize_text_row(example, tokenizer, field, eos, ends, auto_eos):
    text, add_special_tokens = _text_row_input(example[field], tokenizer.bos_token, eos, ends, auto_eos)
    return {"input_ids": tokenizer(text, add_special_tokens = add_special_tokens)["input_ids"]}


# A bigger batch of long documents would hold every row's offsets and strings at once.
_TEXT_BATCH_CHARS = 1_000_000


def _tokenize_text_batch(batch, tokenizer, field, eos, ends, auto_eos):
    texts, bos = batch[field], tokenizer.bos_token
    rows = [None] * len(texts)

    def flush(group, add_special_tokens):
        ids = tokenizer([text for _, text in group], add_special_tokens = add_special_tokens)["input_ids"]
        if len(ids) != len(group):
            raise ValueError("the tokenizer returned a different number of rows")
        for (i, _), row in zip(group, ids):
            rows[i] = row

    try:
        groups, chars = {True: [], False: []}, {True: 0, False: 0}
        for i, text in enumerate(texts):
            text, add_special_tokens = _text_row_input(text, bos, eos, ends, auto_eos)
            groups[add_special_tokens].append((i, text))
            chars[add_special_tokens] += len(text)
            if chars[add_special_tokens] >= _TEXT_BATCH_CHARS:
                flush(groups[add_special_tokens], add_special_tokens)
                groups[add_special_tokens], chars[add_special_tokens] = [], 0
        for add_special_tokens, group in groups.items():
            if group:
                flush(group, add_special_tokens)
    except Exception:
        # Row by row, so a bad row raises its own error.
        rows = [_tokenize_text_row({field: text}, tokenizer, field, eos, ends, auto_eos)["input_ids"] for text in texts]
    return {"input_ids": rows}


def _batches_like_rows(tokenizer):
    """CodeLlama splits a lone text at fill_token, so its batches differ from rows."""
    return (bool(getattr(tokenizer, "is_fast", False)) and type(tokenizer).__module__.split(".")[0] == "transformers"
            and getattr(tokenizer, "fill_token", None) is None)


def _warn_first_text_without_bos(dataset, processing_class, args, formatting_func, dataset_name):
    from unsloth_zoo.dataset_utils import _response_tokenizer
    from unsloth_zoo.plain_text_bos import _warn_plain_text_without_bos
    first = next(iter(dataset), None) or {}
    if "input_ids" in first or "messages" in first or (getattr(args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset"):
        return
    if formatting_func is not None:
        turns = first.get("conversations")
        if isinstance(turns, list) and turns and isinstance(turns[0], dict) and "from" in turns[0]: return
        text = formatting_func(first)
    elif "completion" in first: text = first.get("prompt")
    else: text = first.get(getattr(args, "dataset_text_field", None) or "text")
    _warn_plain_text_without_bos(processing_class, _response_tokenizer(processing_class)[0], text, dataset_name)


def _drop_prompt_without_completion(dataset, processing_class, args, formatting_func):
    """TRL would read an unpaired `prompt` beside messages/text as half a pair (KeyError 'completion')."""
    from transformers import PreTrainedTokenizerBase
    field = getattr(args, "dataset_text_field", None) or "text"
    if (
        formatting_func is not None
        or not isinstance(processing_class, PreTrainedTokenizerBase)
        or (getattr(args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset")
        or field == "prompt"
    ):
        return dataset
    first = next(iter(dataset), {})
    if "prompt" not in first or "completion" in first or "input_ids" in first:
        return dataset
    messages = first.get("messages")
    if not (
        isinstance(messages, list) and messages and isinstance(messages[0], dict) and "role" in messages[0]
        or "messages" not in first and isinstance(first.get(field), str)
    ):
        return dataset
    return dataset.remove_columns("prompt")


def _format_row(example, formatting_func, field):
    return {field: formatting_func(example)}


def _conversations_beside_trl(dataset, args, formatting_func):
    """TRL prefers `from` / `value` turns to any other column or formatter, and keeps names like human and gpt,
    whose turns most templates leave out. Returns the dataset and the formatting_func that is still to run."""
    from datasets import Dataset
    from unsloth_zoo.dataset_utils import (
        _conversations_as_messages, _first_conversation_turn, _has_other_role_names, _standardize_named_turns,
        _without_empty_columns,
    )
    field = getattr(args, "dataset_text_field", None) or "text"
    if formatting_func is None and not (getattr(args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset"):
        dataset = _without_empty_columns(dataset, field)
    unchanged = dataset, formatting_func
    if (getattr(args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset"):
        return unchanged
    first = next(iter(dataset), {})
    turns = first.get("messages") if field == "messages" and "input_ids" not in first else None
    if isinstance(turns, list) and turns and isinstance(turns[0], dict):
        # TRL trains `conversations` before these, and looks for the formatter's text in this column.
        pair = "prompt" in first and "completion" in first
        if formatting_func is not None and not pair and turns[0].get("role") is None and "from" in turns[0]:
            map_kwargs = {"num_proc": args.dataset_num_proc} if isinstance(dataset, Dataset) else {}
            return dataset.map(_format_row, fn_kwargs = {"formatting_func": formatting_func, "field": field},
                               remove_columns = list(first), **map_kwargs), None
        return dataset.remove_columns("conversations") if "conversations" in first else dataset, formatting_func
    turn = _first_conversation_turn(first)
    if turn is None or "input_ids" in first:
        return unchanged
    reads = "from" in turn and "value" in turn
    named = field == "conversations"  # as chats, not as text
    if reads and not _has_other_role_names(dataset, "from"):
        if isinstance(dataset, Dataset) or formatting_func is not None:
            return unchanged
        return dataset.map(_standardize_named_turns), None
    # As on the GPU route, every other source of text wins.
    pair = "prompt" in first and "completion" in first
    if formatting_func is not None and not pair and (named or field == "text" or field not in first):
        if not reads and not named:
            return unchanged
        map_kwargs = {"num_proc": args.dataset_num_proc} if isinstance(dataset, Dataset) else {}
        return dataset.map(_format_row, fn_kwargs = {"formatting_func": formatting_func, "field": field},
                           remove_columns = list(first), **map_kwargs), None
    if pair or "messages" in first or field in first and not named:
        return (dataset.remove_columns("conversations"), None) if reads else unchanged
    return _conversations_as_messages(dataset, args.dataset_num_proc), None


def _read_row(row, columns, read, renamed):
    if len(columns) == 2:
        from unsloth_zoo.sharegpt_turns import _read_pair
        return dict(zip(columns, _read_pair(lambda turns: read(turns, renamed, row), *(row[name] for name in columns))))
    return {name: read(row[name], renamed, row) if isinstance(row[name], list) else row[name] for name in columns}


def _check_row(row, columns, read, renamed):
    from unsloth_zoo.sharegpt_turns import _role_and_content
    for name in columns:
        if isinstance(row[name], list):
            read([_role_and_content(turn) if isinstance(turn, dict) else turn for turn in row[name]], renamed, row)
    return {}


def _role_names(dataset, column):
    import pyarrow as pa
    import pyarrow.compute as pc
    try:
        names = set()
        for rows in dataset.data.column(column).chunks:
            turns = rows.flatten()
            for key in ("role", "from"):
                known = turns.type.get_field_index(key) >= 0
                found = pc.unique(turns.field(key)).to_pylist() if known else [None]
                names.update(name for name in found if name is not None or key == "role")
        return names
    except (AttributeError, KeyError, TypeError, pa.ArrowException):
        return {turn.get(key) for turns in dataset[column] for turn in turns or () if isinstance(turn, dict)
                for key in ("role", "from") if key == "role" or turn.get(key) is not None}


def _read_features(dataset, columns, names):
    from datasets import Features, Value
    from unsloth_zoo.sharegpt_turns import _TOOL_ROLE_NAMES, _normalize_role_alias
    features, text = dataset.features.copy(), Value("string")
    for column in columns:
        turns = features[column]
        turn = turns[0] if isinstance(turns, list) else getattr(turns, "feature", None)
        if not isinstance(turn, dict): return None
        turn = dict(turn)
        value = next((turn.pop(key) for key in ("value", "text") if "content" not in turn and key in turn), None)
        if value is not None: turn["content"] = value
        turn.pop("from", None)
        turn["role"] = text
        if any(type(name) is str and _normalize_role_alias(name) in _TOOL_ROLE_NAMES for name in names):
            turn.setdefault("tool_calls", [{"id": text, "type": text, "function": {"name": text, "arguments": text}}])
            turn.setdefault("tool_call_id", text)
        features[column] = [turn]
    return Features(features)


def _read_chats_before_trl(dataset, processing_class, args, formatting_func, template, from_other_keys):
    from datasets import IterableDataset
    from unsloth_zoo.dataset_utils import _row_tools
    from unsloth_zoo.sharegpt_turns import _TEMPLATE_ROLES, _ChatReader
    first = next(iter(dataset), {})
    if (
        formatting_func is not None or "input_ids" in first or not hasattr(processing_class, "apply_chat_template")
        or (getattr(args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset")
    ):
        return dataset
    columns = ["prompt", "completion"] if "prompt" in first and "completion" in first else \
        [name for name in ("messages", "conversations") if name in first][:1]
    if not columns or not all(isinstance(first[name], list) and first[name] and isinstance(first[name][0], dict) for name in columns):
        return dataset
    # TRL reads `conversations` with these keys only, else it trains the text column.
    if columns == ["conversations"] and not {"from", "value"} <= first["conversations"][0].keys(): return dataset
    options = {} if template is None else {"chat_template": template}
    read = _ChatReader(lambda turns, row: processing_class.apply_chat_template(
        [{k: v for k, v in turn.items() if v is not None} for turn in turns],
        **{**options, **(row.get("chat_template_kwargs") or {}), "tools": _row_tools(row) or None, "tokenize": False},
    ), template or getattr(processing_class, "chat_template", None))
    row = _check_row if columns == ["conversations"] else _read_row
    settings = {"columns": columns, "read": read, "renamed": from_other_keys}
    if isinstance(dataset, IterableDataset): return dataset.map(row, fn_kwargs = settings)
    names = set().union(*(_role_names(dataset, name) for name in columns))
    if row is _check_row: names.discard(None)
    row(first, **settings)
    if names <= set(_TEMPLATE_ROLES): return dataset
    for example in dataset:
        new = row(example, **settings)
        if any(new[name] is not example[name] for name in new):
            return dataset.map(_read_row, fn_kwargs = settings, num_proc = args.dataset_num_proc,
                               features = _read_features(dataset, columns, names))
    return dataset


_SFT_TOKEN_COLUMNS = ("input_ids", "attention_mask", "labels", "completion_mask", "assistant_masks",
                      "token_type_ids", "position_ids", "special_tokens_mask")


def _trim_sft_padding(row):
    """Trim to the single contiguous attended span; return {} to leave the row unchanged."""
    mask = row.get("attention_mask")
    if hasattr(mask, "tolist"):
        mask = mask.tolist()
    if not isinstance(mask, (list, tuple)) or not mask or len(mask) != len(row["input_ids"]):
        return {}
    if mask[0] == mask[-1] == 1 or 1 not in mask:
        return {}
    start, end = mask.index(1), len(mask) - mask[::-1].index(1)
    if any(value != int(start <= i < end) for i, value in enumerate(mask)):
        return {}
    trimmed = {}
    for key in _SFT_TOKEN_COLUMNS:
        value = row.get(key)
        if value is not None:
            if not hasattr(value, "__len__") or len(value) != len(mask):
                return {}
            trimmed[key] = value[start:end]
    return trimmed


def _unpad_sft_rows(dataset, args):
    from datasets import Dataset, IterableDataset
    if isinstance(dataset, IterableDataset):
        return dataset.map(_trim_sft_padding)
    if not isinstance(dataset, Dataset) or dataset.format["type"] == "custom":
        return dataset
    import pyarrow as pa
    import pyarrow.compute as pc
    masks = dataset.data.column("attention_mask")
    if pa.types.is_list(masks.type) or pa.types.is_large_list(masks.type) or pa.types.is_fixed_size_list(masks.type):
        if (pa.types.is_integer(masks.type.value_type) or pa.types.is_boolean(masks.type.value_type)) and all(
            pc.min(pc.list_flatten(chunk)).as_py() == 1 for chunk in masks.chunks
        ):
            return dataset
    # Fixed-width saved features need a variable-length output schema, even if the first batch is all full rows.
    from dataclasses import replace
    features = dataset.features.copy()
    for key in _SFT_TOKEN_COLUMNS:
        feature = features.get(key)
        if getattr(feature, "length", -1) > 0:
            features[key] = replace(feature, length = -1)
    result = dataset.with_format(None).map(
        _trim_sft_padding, features = features, num_proc = getattr(args, "dataset_num_proc", None),
    )
    return result.with_format(**dataset.format)


def _tokenize_text_rows(dataset, processing_class, args, formatting_func, packing = False, trim_padding = False):
    """As on the GPU route: no second BOS, and no EOS after a trailing special token."""
    from datasets import Dataset, IterableDataset
    from transformers import PreTrainedTokenizerBase
    from trl.data_utils import is_conversational
    field = getattr(args, "dataset_text_field", None) or "text"
    columns = getattr(dataset, "column_names", None)
    # IterableDataset.map often clears column_names, so take the keys from the first row.
    if columns is None and isinstance(dataset, IterableDataset):
        first = next(iter(dataset), {})
        columns = list(first)
    else:
        first = next(iter(dataset), {}) if isinstance(columns, list) else {}
    if columns is not None and "input_ids" in columns:
        # TRL's default collator attends every id, so strip padding before TRL builds labels, truncates or packs.
        if trim_padding and "attention_mask" in columns and "seq_lengths" not in columns:
            return _unpad_sft_rows(dataset, args)
        # A lazy map can drop the schema even for prepacked streams, so pass the columns.
        return _clip_packed_rows(dataset, args, packing, columns = columns)
    # TRL tokenizes prompt / completion and conversational columns ahead of `text`.
    if (
        formatting_func is not None
        or ("prompt" in first and ("completion" in first or "messages" in first or not isinstance(first["prompt"], str)))
        or is_conversational(first)
        or (getattr(args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset")
        or not isinstance(processing_class, PreTrainedTokenizerBase)
        or not isinstance(columns, list)
        or field not in columns
        or not isinstance(first.get(field), str)
    ):
        return dataset
    eos = processing_class.eos_token
    ends = tuple(t for t in processing_class.all_special_tokens if isinstance(t, str) and t)
    ends += tuple(str(t) for t in processing_class.added_tokens_decoder.values() if getattr(t, "special", False))
    auto_eos = False
    if eos:
        ends += (eos,)
        auto_eos = processing_class("a")["input_ids"][-1:] == [processing_class.eos_token_id]
    fn_kwargs = {"tokenizer": processing_class, "field": field, "eos": eos, "ends": ends, "auto_eos": auto_eos}
    map_kwargs = {"fn_kwargs": fn_kwargs}
    if not isinstance(dataset, Dataset):
        return dataset.map(_tokenize_text_row, **map_kwargs)
    from unsloth_zoo.dataset_utils import _batched_columns, _tokenizer_threads
    map_kwargs["num_proc"] = args.dataset_num_proc
    if not (_batched_columns(dataset) and _batches_like_rows(processing_class)):
        return dataset.map(_tokenize_text_row, **map_kwargs)
    with _tokenizer_threads(args.dataset_num_proc):
        return dataset.map(_tokenize_text_batch, batched = True, **map_kwargs)


def _append_completion_eos(example, eos):
    completion = example["completion"]
    if isinstance(completion, str) and not completion.endswith(eos):
        example["completion"] = completion + eos
    return example


def _completion_eos_beside_text(dataset, processing_class, args, formatting_func):
    """Drop the text column beside prompt/completion: TRL's add_eos would put EOS on it."""
    from transformers import PreTrainedTokenizerBase
    field = getattr(args, "dataset_text_field", None) or "text"
    columns = getattr(dataset, "column_names", None)
    if formatting_func is not None or not isinstance(processing_class, PreTrainedTokenizerBase):
        return dataset, args
    if isinstance(columns, list) and not ({"prompt", "completion"} <= set(columns) and {field, "text"} & set(columns)):
        return dataset, args
    first = next(iter(dataset), {})
    eos = processing_class.eos_token
    drop = sorted(({field, "text"} - {"prompt", "completion"}) & set(first))
    if (
        not eos
        or "input_ids" in first
        or not isinstance(first.get("prompt"), str)
        or not isinstance(first.get("completion"), str)
        or not drop and field != "prompt"
        or processing_class("a")["input_ids"][-1:] == [processing_class.eos_token_id]
    ):
        return dataset, args
    from copy import copy
    from datasets import Dataset
    map_kwargs = {"num_proc": args.dataset_num_proc} if isinstance(dataset, Dataset) else {}
    dataset = dataset.map(_append_completion_eos, fn_kwargs = {"eos": eos}, remove_columns = drop or None, **map_kwargs)
    # TRL >= 0.23 reads add_eos's field from args; set it on a copy, not the caller's.
    args = copy(args)
    args.dataset_text_field = "completion"
    return dataset, args


class _SingleBosPromptTokenizer:
    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_tokenizer"), name)

    def __call__(self, text = None, **kwargs):
        if isinstance(text, str) and text.startswith(self._tokenizer.bos_token):
            kwargs["add_special_tokens"] = False
        return self._tokenizer(text = text, **kwargs)


def _has_token_labels(rows):
    from datasets import Value
    names = getattr(rows, "column_names", None)
    if names is None:
        names = next(iter(rows), ())
    # An all-None or one-number column holds no label per token.
    feature = (getattr(rows, "features", None) or {}).get("labels")
    return "input_ids" in names and "labels" in names and not isinstance(feature, Value)


@contextlib.contextmanager
def _select_columns_keeps_labels():
    # TRL < 1.7 drops labels in select_columns for packing and Liger, so every token gets trained on.
    from datasets import Dataset, IterableDataset

    def keeping(original):
        @functools.wraps(original)
        def select_columns(self, column_names, *args, **kwargs):
            names = [column_names] if isinstance(column_names, str) else list(column_names)
            if "input_ids" in names and "labels" not in names:
                names.append("labels")
            return original(self, names, *args, **kwargs)
        return select_columns

    originals = {cls: cls.select_columns for cls in (Dataset, IterableDataset)}
    for cls, original in originals.items():
        cls.select_columns = keeping(original)
    try:
        yield
    finally:
        for cls, original in originals.items():
            cls.select_columns = original


def _check_label_length(row, name = "a row"):
    ids, labels = (0 if row[key] is None else len(row[key]) for key in ("input_ids", "labels"))
    if ids != labels:
        raise ValueError(
            f"Unsloth: `labels` needs one entry per token of `input_ids` to be packed, but {name} has "
            f"{ids} ids and {labels} labels."
        )
    return {}


def _check_label_lengths(rows):
    import pyarrow.compute as pc
    rows = rows.with_format("arrow", columns = ["input_ids", "labels"])
    for start in range(0, len(rows), 1000):
        table = rows[start : start + 1000]
        lengths = (pc.fill_null(pc.list_value_length(table[key]), 0) for key in ("input_ids", "labels"))
        i = pc.index(pc.not_equal(*lengths), True).as_py()
        if i >= 0:
            _check_label_length({key: table[key][i].as_py() for key in ("input_ids", "labels")}, f"row {start + i}")


@contextlib.contextmanager
def _same_rows_for_any_num_proc(rows = None):
    from datasets import Dataset
    from trl.trainer import sft_trainer
    from unsloth_zoo.dataset_utils import same_rows_when_packed
    original = getattr(sft_trainer, "pack_dataset", None)
    if original is None:
        yield
        return
    labelled = rows is not None and _has_token_labels(rows)

    @functools.wraps(original)
    def pack_dataset(dataset, *args, **kwargs):
        if labelled and isinstance(rows, Dataset):
            _check_label_lengths(rows)  # before TRL shuffles, so the row number is the user's
        elif labelled:
            dataset = dataset.map(_check_label_length, features = getattr(dataset, "features", None))
        return original(same_rows_when_packed(dataset), *args, **kwargs)

    sft_trainer.pack_dataset = pack_dataset
    try:
        with _select_columns_keeps_labels() if labelled else contextlib.nullcontext():
            yield
    finally:
        sft_trainer.pack_dataset = original


def _prompt_tokenizer(dataset, tokenizer, formatting_func):
    from transformers import PreTrainedTokenizerBase
    columns = getattr(dataset, "column_names", None)
    if formatting_func is not None or not isinstance(tokenizer, PreTrainedTokenizerBase) or not tokenizer.bos_token:
        return tokenizer
    if columns is not None and ("input_ids" in columns or not {"prompt", "completion"} <= set(columns)):
        return tokenizer
    # Wrap, don't mutate the live tokenizer: its post-processors (e.g. automatic EOS) stay intact.
    bos = tokenizer.bos_token_id
    probe = tokenizer(tokenizer.bos_token)["input_ids"]
    if probe and probe[-1] == tokenizer.eos_token_id:
        probe = probe[:-1]  # an automatic EOS suffix does not change the doubled-BOS prefix
    if bos is not None and bos != tokenizer.eos_token_id and probe == [bos, bos]:
        return _SingleBosPromptTokenizer(tokenizer)
    return tokenizer


def _clip_packed_lengths(example, limit, keep_end):
    lengths = example["seq_lengths"]
    lengths = lengths.tolist() if hasattr(lengths, "tolist") else lengths
    if not lengths or len(example["input_ids"]) <= limit or sum(lengths) != len(example["input_ids"]):
        return {"seq_lengths": lengths}
    kept, left = [], limit
    for n in (reversed(lengths) if keep_end else lengths):
        if left <= 0:
            break
        kept.append(min(n, left))
        left -= kept[-1]
    return {"seq_lengths": kept[::-1] if keep_end else kept}


@functools.lru_cache(maxsize = 1)
def _trl_collator_truncates():
    # TRL 1.0 - 1.7 keep rows whole and truncate them in the collator.
    try:
        from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    except Exception:
        return False
    return "max_length" in getattr(DataCollatorForLanguageModeling, "__dataclass_fields__", {})


def _clip_packed_rows(dataset, args, packing, columns = None):
    """TRL cuts a pre-packed row to max_length but keeps its seq_lengths, so position_ids would not match."""
    if columns is None:
        columns = getattr(dataset, "column_names", None) or ()
    limit = getattr(args, "max_length", None)
    if (
        packing
        or not limit
        or "seq_lengths" not in columns
        or "input_ids" not in columns
        or str((getattr(dataset, "format", None) or {}).get("type", "")).lower() == "custom"
        or _trl_collator_truncates()
    ):
        return dataset
    keep_end = getattr(args, "truncation_mode", "keep_start") == "keep_end"
    return dataset.map(_clip_packed_lengths, fn_kwargs = {"limit": limit, "keep_end": keep_end})


def _make_cpu_sft_trainer(base):
    if getattr(base, "_unsloth_cpu", False):
        return base

    class SFTTrainer(base):
        _unsloth_cpu = True

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys = None):
            self._cpu_loss_only = prediction_loss_only
            try:
                return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)
            finally:
                self._cpu_loss_only = False

        def _wrap_model(self, model, training = True, *args, **kwargs):
            wrapped = super()._wrap_model(model, training, *args, **kwargs)
            # Must be set after super()._wrap_model replaces the DDP handler and before Accelerate builds DDP.
            if (
                training
                and wrapped is model
                and "_unsloth_cpu_load_mode" in vars(model)
                and _name(self.accelerator.distributed_type) == "MULTI_CPU"
                and os.environ.get("UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW", "1") != "0"
                and self.args.gradient_accumulation_steps == 1
                and type(self.optimizer) in (torch.optim.AdamW, torch.optim.SGD)
                and not getattr(model, "peft_config", None)
                and all(p.requires_grad for p in model.parameters())
            ):
                handler = getattr(self.accelerator, "ddp_handler", None)
                if hasattr(handler, "gradient_as_bucket_view"):
                    handler.gradient_as_bucket_view = True
            return wrapped

        def __init__(self, *args, **kwargs):
            self._trim_sft_padding = kwargs.get("data_collator", args[2] if len(args) > 2 else None) is None
            tokenizer = kwargs.pop("tokenizer", None)
            if tokenizer is not None and kwargs.get("processing_class") is None:
                kwargs["processing_class"] = tokenizer
            legacy = {k: kwargs.pop(k) for k in list(kwargs) if k in _LEGACY_SFT_KWARGS}
            from transformers import TrainingArguments
            from trl import SFTConfig
            model = kwargs.get("model", args[0] if args else None)
            training_args = kwargs.get("args", args[1] if len(args) > 1 else None)
            if training_args is None or (
                not isinstance(training_args, SFTConfig) and (legacy or isinstance(training_args, TrainingArguments))
            ):
                # Built here: else TRL makes its SFTConfig after the defaults below and cuts rows to 1024 tokens.
                args = list(args)
                if training_args is None:
                    training_args = SFTConfig(output_dir = "outputs" if legacy else _default_sft_output_dir(model))
                else:
                    # TRL rebuilds a plain TrainingArguments from to_dict(), which drops attributes set here.
                    values = training_args.to_dict()
                    values["hub_token"] = getattr(training_args, "hub_token", None)
                    values.pop("push_to_hub_token", None)
                    training_args = SFTConfig(**values)
                if "args" in kwargs or len(args) <= 1:
                    kwargs["args"] = training_args
                else:
                    args[1] = training_args
            if legacy:
                for key, value in legacy.items():
                    setattr(training_args, _LEGACY_SFT_KWARGS[key], value)
                normalize_cpu_training_arguments(training_args)
            # datasets >= 4.1 builds a Pool(1) for dataset_num_proc = 1, so TRL must see None while it maps.
            if "max_seq_length" not in legacy:
                _default_max_length_to_model(model, training_args)
            _check_cpu_packing(model, training_args)
            _auto_cpu_gradient_checkpointing(model, training_args, kwargs.get("compute_loss_func") is not None)
            num_proc = getattr(training_args, "dataset_num_proc", None)
            serial = isinstance(num_proc, int) and not isinstance(num_proc, bool) and 0 <= num_proc <= 1
            if serial:
                training_args.dataset_num_proc = None
            try:
                super().__init__(*args, **kwargs)
            finally:
                if serial:
                    training_args.dataset_num_proc = num_proc
            from unsloth_zoo.tokenizer_utils import warn_shared_output_rows
            warn_shared_output_rows(self.model, self.processing_class, self.train_dataset, self)
            _count_items_for_sft_loss(self)
            _install_compile_gate(self)

        def _prepare_dataset(self, dataset, processing_class, args, packing, formatting_func, dataset_name):
            from unsloth_zoo.dataset_utils import rank_zero_first
            with rank_zero_first(dataset):
                first = next(iter(dataset), {})
                dataset, formatting_func = _conversations_beside_trl(dataset, args, formatting_func)
                dataset = _read_chats_before_trl(
                    dataset, processing_class, args, formatting_func, getattr(self, "chat_template", None),
                    first.get("messages") is None and first.get("prompt") is None,
                )
            _warn_first_text_without_bos(dataset, processing_class, args, formatting_func, dataset_name)
            with rank_zero_first(dataset):
                dataset = _drop_prompt_without_completion(dataset, processing_class, args, formatting_func)
                dataset = _tokenize_text_rows(dataset, processing_class, args, formatting_func, packing,
                                              trim_padding = self._trim_sft_padding)
                dataset, args = _completion_eos_beside_text(dataset, processing_class, args, formatting_func)
            processing_class = _prompt_tokenizer(dataset, processing_class, formatting_func)
            with _same_rows_for_any_num_proc(dataset if packing or getattr(args, "use_liger_kernel", False) else None):
                return super()._prepare_dataset(dataset, processing_class, args, packing, formatting_func, dataset_name)

    # Pickled by reference: by value fails on torch config modules when dataset_num_proc > 1.
    SFTTrainer.__module__ = __name__
    SFTTrainer.__qualname__ = "_CPUSFTTrainer"
    return SFTTrainer


def __getattr__(name):
    # Spawn workers unpickling the CPU class get it, not stock TRL's SFTTrainer.
    if name == "_CPUSFTTrainer":
        install_cpu_training_defaults()
        if name in globals():
            return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def patch_cpu_preference_references():
    """Keep the implicit DPO / KTO / GRPO / RLOO reference the in-memory policy, as the GPU route does."""
    import inspect

    try:
        import trl
    except Exception:
        return
    for name in ("DPOTrainer", "KTOTrainer", "GRPOTrainer", "RLOOTrainer"):
        try:
            cls = getattr(trl, name, None)
        except Exception:  # Optional trainer dependencies may be absent.
            continue
        if not isinstance(cls, type):
            continue
        # TRL 0.26 - 1.7: trl.KTOTrainer subclasses the experimental one, whose __init__ builds the reference.
        for klass in cls.__mro__:
            if not klass.__module__.startswith("trl.") or "__init__" not in vars(klass):
                continue
            init = vars(klass)["__init__"]
            code = getattr(inspect.unwrap(init), "__code__", None)
            if getattr(init, "_unsloth_cpu_reference", False) or (
                code is not None and {"create_model_from_path", "from_pretrained", "add_adapter"} & set(code.co_names)
            ):
                _patch_cpu_preference_reference(klass)
                break


def _patch_cpu_preference_reference(cls):
    """TRL reloads model.config._name_or_path for a dense implicit reference, losing earlier SFT steps."""
    import inspect

    init = cls.__init__
    if getattr(init, "_unsloth_cpu_reference", False):
        return
    code = getattr(inspect.unwrap(init), "__code__", None)
    # GRPO / RLOO before TRL 0.26 / 0.27 reload through architecture.from_pretrained.
    if code is None or not {"create_model_from_path", "from_pretrained", "add_adapter"} & set(code.co_names):
        return

    @functools.wraps(init)
    def wrapped(self, *args, **kwargs):
        model = args[0] if args else kwargs.get("model")
        # TRL adds a missing "ref" adapter as a copy of "default"; an existing "ref" is the caller's.
        adapters = getattr(model, "peft_config", None)
        if (
            "add_adapter" in code.co_names
            and hasattr(model, "_unsloth_cpu_load_mode")
            and isinstance(adapters, dict) and "default" in adapters and "ref" not in adapters
        ):
            self._unsloth_new_ref_adapter = model
        # GRPO / RLOO take reward_funcs second and have no ref_model parameter.
        explicit = kwargs.get("ref_model")
        if len(args) > 1 and code.co_varnames[2:3] == ("ref_model",):
            explicit = args[1]
        if explicit is None:
            self._unsloth_implicit_ref_policy = model
        try:
            init(self, *args, **kwargs)
        finally:
            vars(self).pop("_unsloth_new_ref_adapter", None)
            vars(self).pop("_unsloth_implicit_ref_policy", None)
        ref = getattr(self, "ref_model", None)
        if (
            explicit is not None
            or ref is None
            or self.model is not model
            or self.is_deepspeed_enabled
            or self.is_fsdp_enabled
        ):
            return
        while hasattr(ref, "_orig_mod"):
            ref = ref._orig_mod
        _sync_reference_rope(model, ref)
        if (
            getattr(model, "_unsloth_cpu_load_mode", None) != "16bit"
            or getattr(self.args, "precompute_ref_log_probs", False)
        ):
            return
        policy, target = model.state_dict(), ref.state_dict()
        if policy.keys() != target.keys():
            return
        if any(
            isinstance(src, torch.Tensor) and isinstance(target[key], torch.Tensor) and src.shape != target[key].shape
            for key, src in policy.items()
        ):
            # resize_model_vocab: only the vocabulary tables may differ, else keep TRL's reference.
            if not _resize_reference_vocab(model, ref, policy, target):
                return
            target = ref.state_dict()
        # A tied reference cannot take two different policy rows.
        policy_first, ref_first, recast = {}, {}, []
        for key, src in policy.items():
            dst = target[key]
            if (
                type(src) is not torch.Tensor or type(dst) is not torch.Tensor
                    or src.device.type != "cpu" or dst.device.type != "cpu"
                    or src.shape != dst.shape
                    or (src.dtype != dst.dtype and not (src.is_floating_point() and dst.is_floating_point()))
                    or src.layout != torch.strided or dst.layout != torch.strided
                or policy_first.setdefault(src.data_ptr(), key) != ref_first.setdefault(dst.data_ptr(), key)
            ):
                return
            if src.dtype != dst.dtype:
                recast.append((key, src.dtype))
        if recast:
            # TRL reloads the reference in model_init_kwargs' dtype when set: take the policy's.
            ref_tensors = {
                **dict(ref.named_parameters(remove_duplicate = False)),
                **dict(ref.named_buffers(remove_duplicate = False)),
            }
            to_cast, seen = [], set()
            for key, src_dtype in recast:
                tensor = ref_tensors.get(key)
                if tensor is None:
                    return
                if id(tensor) not in seen:
                    seen.add(id(tensor))
                    to_cast.append((tensor, src_dtype))
            for tensor, src_dtype in to_cast:
                tensor.data = tensor.data.to(src_dtype)
        ref.load_state_dict(policy)

    wrapped._unsloth_cpu_reference = True
    cls.__init__ = wrapped


def install_cpu_training_defaults():
    """Idempotent; call only from a CPU-backend process."""
    import sys
    from .runtime import fit_cpu_threads
    # Before any kernel runs: the pool size is read on first use by every op.
    fit_cpu_threads()
    if os.environ.get("UNSLOTH_CPU_SDPA_GQA", "1") != "0":
        from .ops import patch_cpu_sdpa_gqa
        patch_cpu_sdpa_gqa()
    from .block_attention import patch_cpu_block_attention
    from .ops import patch_cpu_bf16_sdpa_fp32, patch_cpu_sdpa_causal_right_pad, patch_cpu_sdpa_packed_documents
    patch_cpu_bf16_sdpa_fp32()
    patch_cpu_block_attention()  # what it does not take falls through to the wrapper above
    patch_cpu_sdpa_causal_right_pad()  # drops the mask before the fp32 wrapper upcasts the call
    patch_cpu_sdpa_packed_documents()  # outermost: splits a packed row into per-document causal calls
    if os.environ.get("UNSLOTH_CPU_GRAD_NORM", "1") != "0":
        from .ops import patch_cpu_grad_total_norm
        patch_cpu_grad_total_norm()
    if os.environ.get("UNSLOTH_CPU_LORA_INPUT_CAST", "0") != "1":
        from .ops import patch_peft_lora_autocast_input
        patch_peft_lora_autocast_input()
    if os.environ.get("UNSLOTH_CPU_LORA_RANK_SCALING", "1") != "0":
        from .ops import patch_peft_lora_rank_side_scaling
        patch_peft_lora_rank_side_scaling()
    from transformers import Trainer, TrainingArguments
    from .runtime import apply_cpu_security_patches
    apply_cpu_security_patches()  # Trainer imported modeling_utils, which fp8_unscaled_guard patches
    _patch_post_init(TrainingArguments)
    if hasattr(Trainer, "create_accelerator_and_postprocess"):
        _patch_cpu_fp16_accelerator(Trainer)
        _patch_cpu_preference_trainers(Trainer)
    _patch_cpu_autocast_cache(Trainer)
    _patch_cpu_bf16_stochastic_rounding(Trainer)
    _patch_cpu_heap_reuse(Trainer)
    if os.environ.get("UNSLOTH_CPU_NUM_ITEMS", "1") != "0":
        _patch_cpu_num_items(Trainer)
        _patch_cpu_own_mean_loss(Trainer)
    try:
        import trl
        from trl.trainer import sft_trainer
    except Exception:
        return
    from unsloth_zoo.datasets_video_reader import patch_datasets_missing_video_reader
    patch_datasets_missing_video_reader()
    for name in ("SFTConfig", "DPOConfig", "GRPOConfig", "ORPOConfig", "KTOConfig", "RewardConfig"):
        cls = getattr(trl, name, None)
        if cls is not None and "__post_init__" in vars(cls):
            _patch_post_init(cls)
    if getattr(trl, "SFTConfig", None) is not None:
        _patch_max_seq_length_alias(trl.SFTConfig)
        _patch_note_unset_max_length(trl.SFTConfig)
    _patch_sft_compute_loss(sft_trainer.SFTTrainer)
    from .ops import patch_trl_fused_lm_head
    patch_trl_fused_lm_head()
    patch_cpu_preference_references()
    trainer = _make_cpu_sft_trainer(sft_trainer.SFTTrainer)
    globals()["_CPUSFTTrainer"] = trainer
    for module in (sft_trainer, trl, sys.modules.get("trl.trainer")):
        if module is not None:
            setattr(module, "SFTTrainer", trainer)
