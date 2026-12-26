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

"""
MLXTrainer — drop-in trainer for Apple Silicon, mirroring SFTTrainer's API.

Usage mirrors TRL notebooks:

    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    trainer = MLXTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=MLXTrainingConfig(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            max_steps=60,
            learning_rate=2e-4,
            use_cce=True,
        ),
    )
    trainer.train()
"""

from contextlib import contextmanager
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass, replace
import collections
import copy
import concurrent.futures
import contextlib
import hashlib
import inspect
import json
import math
import numbers
import os
from pathlib import Path
import random
import re
import socket
import time
import types
import unicodedata
import warnings
import weakref

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_reduce, tree_unflatten
import numpy as np

_PAD_MULTIPLE = 32
SUPPORTED_MLX_OPTIMIZERS = (
    "adafactor", "adamw", "adam", "sgd", "muon", "lion",
    # First moment only; see unsloth_zoo/mlx/optimizers_quantized.py.
    "adamw_8bit", "adam_8bit",
    # Coupled (non-decoupled) L2 weight decay; see _build_optimizer.
    "rmsprop", "adamax", "adagrad", "adadelta",
)
_MLX_ADAM_FAMILY_OPTIMIZERS = ("adamw", "adam", "adamw_8bit", "adam_8bit", "adamax")
SUPPORTED_MLX_LR_SCHEDULERS = (
    "linear",
    "cosine",
    "constant",
    "cosine_with_restarts",
    "polynomial",
    "constant_with_warmup",
    "inverse_sqrt",
    "warmup_stable_decay",
    "cosine_warmup_with_min_lr",
)


def _mlx_distributed_backend_from_env():
    """Return an explicit distributed backend implied by MLX launch env."""
    if os.environ.get("MLX_JACCL_COORDINATOR") and os.environ.get("MLX_IBV_DEVICES"):
        return "jaccl"
    return None


def _mlx_rank0_resolve_int(comm_group, resolver, context):
    """Resolve source metadata on rank 0 and synchronize its value or failure."""
    rank, world_size = _distributed_rank_size(comm_group)
    if world_size <= 1:
        return int(resolver())

    status = 0
    value = 0
    owner_error = None
    if rank == 0:
        try:
            value = int(resolver())
            status = 1
        except BaseException as exc:
            # Sync failures (interrupts too); peers hang in the collective if rank 0 unwinds.
            owner_error = exc
            status = -1
    metadata = mx.array(
        [status, value] if rank == 0 else [0, 0], dtype=mx.int64,
    )
    metadata = mx.distributed.all_sum(metadata, group=comm_group)
    mx.eval(metadata)
    status, value = (int(item) for item in metadata.tolist())
    if status < 0:
        if owner_error is not None:
            raise owner_error
        raise RuntimeError(f"Unsloth MLX: rank 0 failed while {context}.")
    if status != 1:
        raise RuntimeError(
            f"Unsloth MLX: invalid rank-0 metadata status while {context}."
        )
    return value


class MLXTrainOutput(dict):
    """Dict-compatible train() result with HF Trainer-style attributes."""

    @property
    def metrics(self):
        return self

    @property
    def global_step(self):
        return self.get("train_steps", 0)

    @property
    def training_loss(self):
        return self.get("train_loss", 0.0)


@dataclass
class _MLXTrainerControl:
    """Torch-free subset of Hugging Face TrainerControl used by callbacks."""

    should_training_stop: bool = False
    should_epoch_stop: bool = False
    should_save: bool = False
    should_evaluate: bool = False
    should_log: bool = False


@dataclass
class _MLXTrainerState:
    """Torch-free subset of Hugging Face TrainerState used by callbacks."""

    epoch: float | None = None
    global_step: int = 0
    max_steps: int = 0
    logging_steps: int = 500
    eval_steps: int = 500
    save_steps: int = 500
    train_batch_size: int | None = None
    num_train_epochs: int = 0
    num_input_tokens_seen: int = 0
    total_flos: float = 0
    log_history: list = field(default_factory=list)
    best_metric: float | None = None
    best_global_step: int | None = None
    best_model_checkpoint: str | None = None
    is_local_process_zero: bool = True
    is_world_process_zero: bool = True
    is_hyper_param_search: bool = False
    trial_name: str | None = None
    trial_params: dict | None = None
    stateful_callbacks: dict = field(default_factory=dict)


# Probed once from the installed DefaultFlowCallback; None until first asked.
_DEFAULT_FLOW_FINAL_STEP_EVAL = None


def _default_flow_evaluates_final_step():
    """Whether the installed transformers DefaultFlowCallback forces a final-step eval (5.x does, 4.x does not); probed
    on the real callback, not pinned, so with-flow and without-flow runs always agree; no transformers or failing
    probe keeps 4.x; the probe adds no import to the module."""
    global _DEFAULT_FLOW_FINAL_STEP_EVAL
    if _DEFAULT_FLOW_FINAL_STEP_EVAL is None:
        _DEFAULT_FLOW_FINAL_STEP_EVAL = False
        try:
            from transformers.trainer_callback import DefaultFlowCallback

            class _FlowProbeArgs:
                eval_strategy = "steps"
                eval_delay = 0
                logging_strategy = "no"
                logging_first_step = False
                save_strategy = "no"

            # 6 % 4 != 0, so only the final-step block can raise the request.
            control = _MLXTrainerControl()
            DefaultFlowCallback().on_step_end(
                _FlowProbeArgs(),
                _MLXTrainerState(
                    global_step=6, max_steps=6,
                    logging_steps=4, eval_steps=4, save_steps=4,
                ),
                control,
            )
            _DEFAULT_FLOW_FINAL_STEP_EVAL = bool(control.should_evaluate)
        except Exception:
            pass
    return _DEFAULT_FLOW_FINAL_STEP_EVAL


def _resolve_interval_steps(value, total_steps):
    """Count, or (0, 1) ratio of total steps; int(0.1) == 0 disables it and divides by zero."""
    try:
        value = float(value or 0)
    except (TypeError, ValueError):
        return 0
    if value <= 0:
        return 0
    if value < 1:
        # max(1, ...) only guards total_steps == 0; ceil is already >= 1 otherwise.
        return max(1, math.ceil(float(total_steps) * value))
    return int(value)


# HF's bare loss-suffix rule is affordable only because HF never emits perplexity; this trainer emits perplexity for every token objective.
_LOWER_IS_BETTER_SUFFIXES = ("loss", "perplexity")


def _resolve_greater_is_better(args):
    """Name-based inference like HF when unset; False would keep the worst non-loss checkpoint."""
    explicit = getattr(args, "greater_is_better", None)
    if explicit is not None:
        return bool(explicit)
    metric = getattr(args, "metric_for_best_model", None) or "eval_loss"
    return not str(metric).endswith(_LOWER_IS_BETTER_SUFFIXES)


class _MLXCallbackHandler:
    """Small HF-compatible callback dispatcher that keeps MLX imports Torch-free."""

    def __init__(self, callbacks, model, processing_class, optimizer, lr_scheduler):
        self.callbacks = []
        for callback in callbacks:
            self.add_callback(callback)
        self.model = model
        self.processing_class = processing_class
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.train_dataloader = None
        self.eval_dataloader = None

    @property
    def callback_list(self):
        """Return callback class names for diagnostics."""
        return "\n".join(cb.__class__.__name__ for cb in self.callbacks)

    def add_callback(self, callback):
        """Add a callback class or instance."""
        self.callbacks.append(callback() if isinstance(callback, type) else callback)

    def pop_callback(self, callback):
        """Remove and return a callback class or instance."""
        if isinstance(callback, type):
            for cb in self.callbacks:
                if isinstance(cb, callback):
                    self.callbacks.remove(cb)
                    return cb
        else:
            for cb in self.callbacks:
                if cb == callback:
                    self.callbacks.remove(cb)
                    return cb
        return None

    def remove_callback(self, callback):
        """Remove a callback class or instance."""
        self.pop_callback(callback)

    def call_event(self, event, args, state, control, **kwargs):
        """Dispatch one callback event and return the latest control object."""
        for callback in self.callbacks:
            method = getattr(callback, event, None)
            if method is None:
                continue
            result = method(
                args,
                state,
                control,
                model=self.model,
                processing_class=self.processing_class,
                optimizer=self.optimizer,
                lr_scheduler=self.lr_scheduler,
                train_dataloader=self.train_dataloader,
                eval_dataloader=self.eval_dataloader,
                **kwargs,
            )
            if result is not None:
                control = result
        return control


class _MLXTokenizedDatasetView:
    """Lazy public dataset view that adds input_ids for SFTTrainer parity."""

    def __init__(
        self,
        dataset,
        tokenizer,
        max_seq_length,
        formatting_func=None,
        dataset_text_field="text",
        chat_template=None,
        model_name=None,
        model_type=None,
        append_eos=True,
    ):
        self._dataset = dataset
        self._tokenizer = normalize_mlx_chat_template(
            tokenizer,
            chat_template=chat_template,
            model_name=model_name,
            model_type=model_type,
            is_vlm=False,
            strict=False,
        )
        self._max_seq_length = max_seq_length
        self._formatting_func = formatting_func
        self._dataset_text_field = dataset_text_field
        self._append_eos = append_eos

    def __getattr__(self, name):
        return getattr(self._dataset, name)

    def __len__(self):
        return len(self._dataset)

    def __iter__(self):
        for item in self._dataset:
            yield self._with_input_ids(item)

    def __getitem__(self, key):
        if isinstance(key, str):
            if key in ("input_ids", "attention_mask"):
                return [self._with_input_ids(self._dataset[idx])[key] for idx in range(len(self))]
            try:
                return self._dataset[key]
            except (KeyError, TypeError):
                values = []
                for idx in range(len(self)):
                    item = self._dataset[idx]
                    if not isinstance(item, dict) or key not in item:
                        raise
                    values.append(item[key])
                return values
        if not isinstance(key, int):
            return self._dataset[key]
        return self._with_input_ids(self._dataset[key])

    def _with_input_ids(self, item):
        if not isinstance(item, dict) or "input_ids" in item:
            return item

        source = self._formatting_func(item) if self._formatting_func is not None else item
        texts = collect_mlx_texts(
            self._tokenizer,
            source,
            dataset_text_field=self._dataset_text_field,
            is_vlm=False,
        )
        if not texts:
            return item

        encoded = encode_mlx_text(self._tokenizer, texts[0])
        eos_id = getattr(self._tokenizer, "eos_token_id", None)
        if self._append_eos and eos_id is not None and (not encoded or encoded[-1] != eos_id):
            encoded = list(encoded) + [eos_id]
        if self._max_seq_length and len(encoded) > self._max_seq_length:
            encoded = encoded[:self._max_seq_length]

        item = dict(item)
        item["input_ids"] = encoded
        item["attention_mask"] = [1] * len(encoded)
        return item

    def _warn_plain_text_without_bos(self):
        from unsloth_zoo.plain_text_bos import _warn_plain_text_without_bos
        try:
            row = self._dataset[0]
            if isinstance(row, dict) and "input_ids" in row: return
            if self._formatting_func is not None: row = self._formatting_func(row)
            texts = collect_mlx_texts(self._tokenizer, row, dataset_text_field = self._dataset_text_field)
        except Exception:
            return
        _warn_plain_text_without_bos(self._tokenizer, self._tokenizer, texts[0] if texts else None, "train")


class _PeekedBatchStream:
    """Yields pending batches first; close is forwarded since itertools.chain has no close."""

    def __init__(self, source, pending = ()):
        self._pending = list(pending)
        self._source = source

    def __iter__(self):
        return self

    def __next__(self):
        if self._pending:
            return self._pending.pop(0)
        return next(self._source)

    def close(self):
        self._pending.clear()
        close = getattr(self._source, "close", None)
        if callable(close):
            close()


def _mlx_stream_declares_infinite(dataset):
    """Recognize explicit/common infinite iterable declarations without probing."""
    dataset = getattr(dataset, "_mlx_source_dataset", dataset)
    if bool(getattr(dataset, "_unsloth_mlx_infinite", False)):
        return True

    def _is_infinite(ex_iterable, seen):
        if ex_iterable is None or id(ex_iterable) in seen:
            return False
        seen = seen | {id(ex_iterable)}
        kind = type(ex_iterable).__name__
        if kind == "TakeExamplesIterable":
            return False
        if (
            kind == "RepeatExamplesIterable"
            and getattr(ex_iterable, "num_times", 0) is None
        ):
            return True
        # Private datasets internals are read defensively: a rename only loses detection instead of failing eval for every matching stream.
        if kind in (
            "VerticallyConcatenatedMultiSourcesExamplesIterable",
            "HorizontallyConcatenatedMultiSourcesExamplesIterable",
        ):
            # Both concats are infinite when any child is; horizontal drops exhausted children.
            return any(
                _is_infinite(child, seen)
                for child in getattr(ex_iterable, "ex_iterables", ())
            )
        if kind in (
            "CyclingMultiSourcesExamplesIterable",
            "RandomlyCyclingMultiSourcesExamplesIterable",
        ):
            children = getattr(ex_iterable, "ex_iterables", ())
            probabilities = getattr(ex_iterable, "probabilities", None)
            stopping_strategy = getattr(ex_iterable, "stopping_strategy", "")
            if probabilities is not None:
                if (
                    stopping_strategy.startswith("all_exhausted")
                    and any(probability <= 0 for probability in probabilities)
                ):
                    return True
                children = [
                    child for child, probability in zip(children, probabilities)
                    if probability > 0
                ]
            infinite = [_is_infinite(child, seen) for child in children]
            return (
                any(infinite)
                if stopping_strategy.startswith("all_exhausted")
                else bool(infinite) and all(infinite)
            )
        return _is_infinite(getattr(ex_iterable, "ex_iterable", None), seen)

    ex_iterable = getattr(dataset, "_ex_iterable", None)
    seen = set()
    return _is_infinite(ex_iterable, seen)


class _MLXLazyEvalBatchView:
    """Restartable eval batch surface that constructs one lazy pass per use."""

    def __init__(self, dataset, factory, max_batches=None, comm_group=None):
        self._dataset = dataset
        self._factory = factory
        self._max_batches = max_batches
        self._comm_group = comm_group

    def __iter__(self):
        declared_infinite = False
        if self._max_batches is None:
            declared_infinite = bool(_mlx_rank0_resolve_int(
                self._comm_group,
                lambda: _mlx_stream_declares_infinite(self._dataset),
                "checking whether the streaming eval source is infinite",
            ))
        if declared_infinite:
            raise ValueError(
                "Unsloth MLX: an infinite streaming eval_dataset must set "
                "max_eval_batches to a positive value (or apply dataset.take) "
                "so evaluation has an explicit boundary."
            )
        iterator = iter(self._factory())
        try:
            if self._max_batches is None:
                yield from iterator
                return
            for _ in range(self._max_batches):
                try:
                    yield next(iterator)
                except StopIteration:
                    return
        finally:
            # Truncation and early consumer exits must deterministically release the owned source cursors.
            close = getattr(iterator, "close", None)
            if callable(close):
                close()


def _mlx_declared_iterable_length(dataset):
    """Return a declared source length without probing a truly unsized source."""
    source = getattr(dataset, "_mlx_source_dataset", dataset)
    if not any("__len__" in cls.__dict__ for cls in type(source).__mro__):
        return None
    try:
        length = len(source)
    except (TypeError, AttributeError) as exc:
        raise ValueError(
            "Unsloth MLX: num_train_epochs requires a streaming text source "
            "whose declared __len__ returns the exact source row count. Use "
            "max_steps for a truly unsized iterable."
        ) from exc
    if length < 0:
        raise ValueError("Unsloth MLX: iterable dataset length cannot be negative.")
    return int(length)


from unsloth_zoo.datasets_video_reader import patch_datasets_missing_video_reader
from .utils import (
    live_state,
    _config_get,
    is_mlx_norm_parameter_path,
    _validate_output_token_mask,
    _model_carries_audio_modules,
    _vlm_batch_carries_audio,
    apply_gelu_approx_finite_grad,
    audio_merge_patch_needed,
    freeze_audio_modules,
    install_audio_merge_patch,
    remove_audio_merge_patch,
    make_cce_loss_fn,
    make_baseline_loss_fn,
    make_vlm_cce_loss_fn,
    make_vlm_baseline_loss_fn,
    FiniteTextBatchPlan,
    _FiniteTextRow,
    _compact_token_row,
    _create_text_batch_plan,
    _create_ordered_text_plan,
    _length_sorted_windows,
    _normalize_label_smoothing,
    create_batches,
    iterate_training_batches,
    _validate_streaming_length_window,
    _validate_streaming_prefetch,
    _is_mlx_lazy_text_source,
    _vlm_has_sized_index_space,
    _MLXIterableTokenizedDatasetView,
    create_vlm_batches,
    _create_vlm_batch_plan,
    _vlm_batch_family,
    _vlm_family_is_plannable,
    FiniteVLMBatchPlan,
    _compact_vlm_cce_batch,
    _preserved_preprocessing_rng,
    _mlx_rng_key,
    _restore_mlx_rng_key,
    _compile_state_snapshot,
    _restore_compile_state,
    recompute_in_backward,
    iterate_vlm_training_batches,
    normalize_mlx_chat_template,
    normalize_vlm_processor_chat_template,
    encode_mlx_text,
    _get_vlm_ignore_token_ids,
    collect_mlx_texts,
    save_lora_adapters,
    save_trainable_adapters,
    save_optimizer_state,
    load_optimizer_state,
    save_trainer_state,
    load_trainer_state,
    collect_mlx_lora_adapter_tensors,
    iter_mlx_lora_modules,
    _get_transformer_layers,
    apply_gradient_checkpointing,
    checkpointed_layers,
    gradient_checkpointing_applied,
    remove_gradient_checkpointing,
    install_padding_free,
    padding_free_mixer_classes,
    remove_padding_free,
    make_padding_free_loss_fn,
    _get_transformer_layers,
    _is_vlm_model,
    _mlx_norm_path_part_is_norm,
    iter_mlx_norm_output_cast_classes,
    acquire_mlx_training_patches,
    pause_mlx_training_patches,
    release_mlx_training_patches,
    _MLX_LOSS_SCALED_TRAINING,
    resume_mlx_training_patches,
    restore_mlx_norm_output_cast_state,
    set_mlx_norm_output_cast_to_input_dtype,
    snapshot_mlx_norm_output_cast_state,
    _get_processor_tokenizer,
    _get_text_model,
    _neftune_embed_scale,
    _probe_vlm_embedding_module,
    _vlm_compares_embedding_values,
    _distributed_rank_size,
    _distributed_global_batch_size,
    _rank_slice_distributed_batch,
)
from ._keep_layers import (
    _PEAK, KeepLayers, batch_shape, computes_in_fp32, keep_layers_setting, layer_sizes, memory_budget, shared_prompt_ratio,
    trained_bytes,
)
from .batch_rows import reads_batch_rows, tables_on_disk
from .preference import (
    FinitePreferenceBatchPlan,
    PreferenceRunContext,
    VisionPreferenceBatches,
    build_reference_policy,
    create_kto_batch_plan,
    create_preference_batch_plan,
    encode_generation_prompt_text,
    make_cpo_loss_fn,
    make_cpo_cce_loss_fn,
    make_dpo_loss_fn,
    make_dpo_cce_loss_fn,
    make_kto_loss_fn,
    make_kto_cce_loss_fn,
    make_orpo_loss_fn,
    make_orpo_cce_loss_fn,
    make_preference_eval_fn,
    precompute_reference_logps,
    shared_prompt_problem,
    _warn_shared_prompt,
    resolve_preference_objective,
    resolve_preference_length_policy,
    warn_kto_weight_balance,
)
from .grpo import (
    GRPOBatchPlan,
    create_grpo_batch_plan,
    create_grpo_eval_plan,
    format_completions,
    grpo_layout_options,
    grpo_objective,
    grpo_prefix_grouping,
    grpo_reward_funcs,
    grpo_sample_weighting,
    grpo_sampling,
    make_grpo_cce_loss_fn,
    make_grpo_eval_fn,
    make_grpo_loss_fn,
    resolve_grpo_config,
    vllm_rollout_params,
)
from .compile import (
    build_compile_policy,
    explain_compile_support,
    get_compile_qualification,
    model_has_gated_delta_layers,
    model_has_qwen35_attention_layers,
    normalize_mlx_patch_mode,
    resolve_training_compile,
    trace_compile_application,
)
from .shape_guard import (
    AUTOMATIC_TEXT_COMPILE_CEILING,
    DDP_LOCAL_GRAD_SCOPE,
    FULL_STEP_SCOPE,
    STREAM_GRID_FLOOR_WIDTH,
    STREAM_GRID_RATIO,
    StreamShapeGrid,
    StreamShapeGuardReport,
    TextShapeEvent,
    TextShapeGuardReport,
    build_text_shape_frontier,
    describe_stream_shape_grid,
    stream_exact_ceiling,
    stream_phase_count,
    materialize_text_shape_frontier,
    phase_for_microstep,
    plan_text_shape_buckets,
    resolve_compile_max_variants,
    select_text_shape_padding_budget,
)

# Finite CPU-backed batch plans sharing one protocol: visit mapping, __getitem__/materialize and __len__.
_FINITE_BATCH_PLAN_TYPES = (
    FiniteTextBatchPlan, FiniteVLMBatchPlan, FinitePreferenceBatchPlan, GRPOBatchPlan,
)
# Compile-failure fallback may refetch unpadded: text rebuilds from token ids (no RNG), GRPO reuses
# cached generation; VLM reruns processor, drawing RNG twice, so it reuses the masked batch.
_EAGER_REFETCHABLE_PLAN_TYPES = (FiniteTextBatchPlan, FinitePreferenceBatchPlan, GRPOBatchPlan)


def _eager_refetchable(batches):
    # A vision preference plan reruns the processor like the VLM plan.
    return isinstance(batches, _EAGER_REFETCHABLE_PLAN_TYPES) and not isinstance(
        batches, VisionPreferenceBatches,
    )


def _is_hf_tokenizer(tokenizer):
    """Check whether a wrapper has already resolved to an HF tokenizer."""
    try:
        from transformers import PreTrainedTokenizerBase
    except Exception:
        return False
    return isinstance(tokenizer, PreTrainedTokenizerBase)


def _resolve_response_mask_tokenizer(tokenizer):
    """Return a callable HF tokenizer for the CUDA response-mask helper."""
    for _ in range(3):
        if _is_hf_tokenizer(tokenizer):
            return tokenizer

        processor_tokenizer = getattr(tokenizer, "tokenizer", None)
        if processor_tokenizer is not None and processor_tokenizer is not tokenizer:
            tokenizer = processor_tokenizer
            continue

        # Wrapper's _tokenizer is the HF tokenizer; a fast one's _tokenizer is uncallable Rust.
        wrapped = getattr(tokenizer, "_tokenizer", None)
        if (
            wrapped is not None
            and wrapped is not tokenizer
            and (
                not hasattr(tokenizer, "convert_tokens_to_ids")
                or callable(wrapped)
            )
        ):
            tokenizer = wrapped
            continue

        break

    if not callable(tokenizer):
        raise TypeError(
            "Unsloth MLX: train_on_responses_only requires a callable "
            "Hugging Face tokenizer or a processor/tokenizer wrapper that "
            "contains one."
        )
    return tokenizer


def _looks_like_processor(obj):
    return obj is not None and (
        hasattr(obj, "image_processor")
        or (hasattr(obj, "tokenizer") and hasattr(obj, "apply_chat_template"))
    )


def _processor_ready_for_detect(obj):
    """Processor can drive detection: renders a template and has a callable inner tokenizer."""
    if not _looks_like_processor(obj):
        return False
    inner = getattr(obj, "tokenizer", None)
    if not _is_hf_tokenizer(inner):
        return False
    return (
        getattr(obj, "chat_template", None) is not None
        or getattr(inner, "chat_template", None) is not None
    )


def _model_type_of(trainer):
    config = getattr(getattr(trainer, "model", None), "_config", None)
    return config.get("model_type") if isinstance(config, dict) else None


def _clear_cached_marker_attrs(obj):
    """Clear cached instruction/response markers so a chat_template override re-detects them."""
    for target in (obj, getattr(obj, "tokenizer", None)):
        if target is None:
            continue
        for attr in ("_unsloth_input_part", "_unsloth_output_part"):
            if hasattr(target, attr):
                try: delattr(target, attr)
                except Exception: pass
    return obj


def _resolve_autodetect_template_source(trainer, source, resolved_tokenizer, return_function=False):
    """With return_function=False the processor that renders the batches drives detection, so a tokenizer= override
    cannot drive it; with return_function=True the explicit override is preferred; a chat_template override is
    applied with stale markers dropped; resolved_tokenizer is the fallback."""
    args = getattr(trainer, "args", None)
    model = getattr(trainer, "model", None)
    model_name = getattr(model, "_hf_repo", None)
    model_type = _model_type_of(trainer)

    if bool(getattr(trainer, "_is_vlm", False)):
        override = source if _looks_like_processor(source) else None
        trainer_tok = getattr(trainer, "tokenizer", None)
        # Mirror _resolve_vlm_processor's resolution (what batching renders through).
        batching = (
            getattr(trainer, "processor", None)
            or (trainer_tok if _looks_like_processor(trainer_tok) else None)
            or getattr(model, "_processor", None)
        )
        processor = (override or batching) if return_function else (batching or override)
        if processor is not None:
            try:
                if getattr(args, "vlm_chat_template", None) is not None:
                    _clear_cached_marker_attrs(processor)
                processor = normalize_vlm_processor_chat_template(
                    processor,
                    chat_template=getattr(args, "vlm_chat_template", None),
                    model_name=model_name,
                    model_type=model_type,
                    strict=False,
                )
            except Exception:
                pass
            if _processor_ready_for_detect(processor):
                return processor
        return resolved_tokenizer

    # Apply the chat_template override before detecting; clear stale markers before normalize: raw
    # Jinja supplies none (HF re-detects), an Unsloth template name or tuple sets fresh ones.
    if args is not None and getattr(args, "chat_template", None) is not None:
        try:
            _clear_cached_marker_attrs(resolved_tokenizer)
            return normalize_mlx_chat_template(
                resolved_tokenizer,
                chat_template=args.chat_template,
                model_name=model_name,
                model_type=model_type,
                is_vlm=False,
                strict=False,
            )
        except Exception:
            pass
    if _processor_ready_for_detect(source):
        return source
    return resolved_tokenizer


def _text_completion_only_loss_arg(args):
    """Resolve SFT-compatible completion-only loss defaults."""
    value = getattr(args, "completion_only_loss", None)
    if value is not None:
        return value
    if bool(getattr(args, "train_on_completions", False)):
        return True
    return None


def _text_assistant_only_loss_arg(args):
    """Resolve SFT-compatible assistant-only loss setting."""
    return bool(getattr(args, "assistant_only_loss", False))


def _normalize_mlx_optimizer_name(name):
    if hasattr(name, "value"):
        name = name.value
    opt_name = str(name or "adamw").strip().lower()
    opt_name = opt_name.rsplit(".", 1)[-1].replace("-", "_")
    # *_8bit names route to a real 8-bit optimizer; paged_* and *_bnb_* stay collapsed since they promise CPU offload or a library MLX does not use.
    if opt_name in (
        "paged_adamw_8bit",
        "adamw_bnb_8bit",
        "paged_adamw_32bit",
        "adamw_torch",
        "adamw_torch_fused",
        "paged_adamw",
        "adamw_32bit",
        "adamw_hf",
        "adamw_anyprecision",
        "adamw_apex_fused",
    ):
        opt_name = "adamw"
    elif opt_name in ("rmsprop_bnb", "rmsprop_bnb_8bit", "rmsprop_bnb_32bit"):
        opt_name = "rmsprop"
    if opt_name not in SUPPORTED_MLX_OPTIMIZERS:
        supported = ", ".join(SUPPORTED_MLX_OPTIMIZERS)
        raise ValueError(
            f"Unsloth: Unsupported MLX optimizer {name!r}. "
            f"Supported optimizers: {supported}."
        )
    return opt_name


def _packed_like(optimizer, new, old, shape):
    """``old`` repacked to ``new``'s layout: a resumed checkpoint may hold the moment unpacked or per-row packed."""
    if isinstance(old, mx.array):
        return optimizer._pack(old.reshape(shape))
    if len(old) != len(new) or any(n.shape != o.shape for n, o in zip(new, old)):
        return optimizer._pack(optimizer._unpack(old, shape))
    return old


def _donate_optimizer_state(optimizer):
    """Zero-copy reshape of each new state array splits mx.compile's multi-output update kernel, whose inputs MLX never donates, so p, m, v update in place."""
    apply_single = getattr(type(optimizer), "apply_single", None)
    if apply_single is None:
        return optimizer
    # Weak: a strong self-reference would hold the optimizer until a cyclic GC.
    owner = weakref.ref(optimizer)

    def _apply_single(gradient, parameter, state):
        before = dict(state)
        # Zero skipped grads so inf/nan never reach the optimizer math.
        gate = getattr(owner(), "_unsloth_update_gate", None)
        if gate is not None:
            gradient = mx.where(gate, gradient, mx.zeros_like(gradient))
        updated = apply_single(owner(), gradient, parameter, state)
        if gate is not None:
            updated = mx.where(gate, updated, parameter).astype(updated.dtype)
        for key, value in state.items():
            old = before.get(key)
            if gate is not None and isinstance(value, (list, tuple)) and old is not None:
                old = _packed_like(owner(), value, old, parameter.shape)
                state[key] = type(value)(mx.where(gate, n, o).astype(n.dtype) for n, o in zip(value, old))
            elif isinstance(value, mx.array) and value is not old:
                if gate is not None and isinstance(old, mx.array):
                    value = mx.where(gate, value, old).astype(value.dtype)
                state[key] = value.reshape((1, *value.shape)).reshape(value.shape)
        return updated

    _apply_single._unsloth_gated = True
    optimizer.apply_single = _apply_single
    return optimizer


def _attention_heads(model):
    config = getattr(model, "_config", None)
    config = config if isinstance(config, dict) else {}
    heads = (config.get("text_config") or config).get("num_attention_heads")
    return heads if isinstance(heads, int) else None


def _layer_path_prefix(model):
    """Parameter-name prefix of the transformer layers, e.g. ``model.layers.``."""
    layers = _get_transformer_layers(model)
    if not layers:
        return None
    for name, module in model.named_modules():
        if module is layers[0]:
            return name.rsplit(".", 1)[0] + "."
    return None


def _async_eval_by_layer(tree, prefix):
    """Eval a tree layer by layer, last layer first, then non-layer leaves, each group behind the previous so each
    layer's grad frees during backward; ascending order, leaves first, or no pacing lose that saving."""
    parent = prefix.rsplit(".", 2)[0] + "." if prefix.count(".") > 1 else ""
    layers, rest = {}, []
    for name, value in tree_flatten(tree):
        if name.startswith(prefix):
            index = int(name[len(prefix):].split(".", 1)[0])
            layers.setdefault(index, []).append(value)
        elif name.startswith(parent):
            rest.append([value])
    previous = None
    for group in [layers[i] for i in sorted(layers, reverse=True)] + rest[::-1]:
        mx.async_eval(group)
        if previous is not None:
            mx.eval(previous)
        previous = group


def _resolve_adam_epsilon(value):
    """Reject what torch.optim.Adam rejects (``not 0.0 <= eps``, including NaN); MLX adds eps to the denominator unchecked, so bad values train silently."""
    try:
        epsilon = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"Unsloth: adam_epsilon must be a number, got {value!r}."
        ) from None
    if not 0.0 <= epsilon:
        raise ValueError(
            f"Unsloth: adam_epsilon must be >= 0, got {value!r}. "
            "PyTorch rejects it too; MLX would silently produce NaN or "
            "sign-flipped updates."
        )
    return epsilon


def _hf_optim_args(args, allowed, unsupported):
    """Unsupported keys raise unless no-op; weight_decay is skipped, as HF groups override it."""
    raw = getattr(args, "optim_args", None)
    if not raw:
        return {}
    parsed = dict(kv.split("=", 1) for kv in raw.replace(" ", "").split(",") if kv)
    out = {}
    for key, value in parsed.items():
        if key in unsupported:
            if key == "centered":
                on = value.lower() in ("true", "1", "yes")
            else:
                on = float(value) != unsupported[key]
            if on:
                raise ValueError(
                    f"Unsloth: MLX does not support optim_args {key}={value} "
                    f"for optim={args.optim!r}."
                )
        elif key in allowed:
            out[key] = float(value)
    return out


class _BiasCorrectedAdamax(optim.Adamax):
    """Adamax plus torch's ``1 - beta1**t`` first-moment correction, which mlx.optimizers.Adamax hardcodes off."""

    def apply_single(self, gradient, parameter, state):
        lr = self.learning_rate.astype(gradient.dtype)
        b1, b2 = self.betas
        m = b1 * state["m"] + (1 - b1) * gradient
        v = mx.maximum(b2 * state["v"], mx.abs(gradient))
        state["m"] = m
        state["v"] = v
        clr = (lr / (1 - b1 ** self.step)).astype(gradient.dtype)
        return parameter - clr * m / (v + self.eps)


class _PerExpertMuon(optim.Muon):
    """MoE experts train as one [experts, out, in] array. mx.optim.Muon flattens it to one row per expert, which
    orthogonalizes the experts against each other. Step every expert as its own matrix, as CUDA's Muon does.
    Other 3-D weights, such as Conv1d kernels, keep the flattened step."""

    def apply_gradients(self, gradients, parameters):
        # update() passes the model. Its switch layers and their LoRA wrappers declare num_experts.
        self._expert_ids = {
            id(value) for module in parameters.modules() if hasattr(module, "num_experts") for value in module.values()
        }
        return super().apply_gradients(gradients, parameters)

    def apply_single(self, gradient, parameter, state):
        step = super().apply_single
        if gradient.ndim != 3 or id(parameter) not in self._expert_ids:
            return step(gradient, parameter, state)

        def one_expert(gradient, parameter, v):
            state = {"v": v}
            return step(gradient, parameter, state), state["v"]

        # In float16 the norm of a rarely routed expert's gradient underflows to 0, and the step divides by it.
        arrays = (gradient, parameter, state["v"])
        if gradient.dtype == mx.float16:
            arrays = tuple(array.astype(mx.float32) for array in arrays)
        updated, v = mx.vmap(one_expert)(*arrays)
        state["v"] = v.astype(state["v"].dtype)
        return updated.astype(parameter.dtype)


_part_is_norm = _mlx_norm_path_part_is_norm
_iter_norm_output_cast_classes = iter_mlx_norm_output_cast_classes
_set_norm_output_cast_to_input_dtype = set_mlx_norm_output_cast_to_input_dtype


def _canonical_mlx_scheduler_name(name):
    """Spelling-normalized scheduler name, before aliasing."""
    if hasattr(name, "value"):
        name = name.value
    sched_type = str(name or "linear").strip().lower()
    return sched_type.rsplit(".", 1)[-1].replace("-", "_")


def _normalize_mlx_scheduler_type(name):
    sched_type = _canonical_mlx_scheduler_name(name)
    sched_type = _MLX_LR_SCHEDULER_ALIASES.get(sched_type, sched_type)
    if sched_type not in SUPPORTED_MLX_LR_SCHEDULERS:
        supported = ", ".join(
            SUPPORTED_MLX_LR_SCHEDULERS + tuple(_MLX_LR_SCHEDULER_ALIASES)
        )
        raise ValueError(
            f"Unsloth: Unsupported MLX lr_scheduler_type {name!r}. "
            f"Supported schedulers: {supported}."
        )
    return sched_type


def _mlx_scheduler_kwargs(args):
    """Return HF `lr_scheduler_kwargs` as a plain dict."""
    raw = getattr(args, "lr_scheduler_kwargs", None)
    if raw is None:
        raw = getattr(args, "scheduler_specific_kwargs", None)
    if isinstance(raw, str):
        # Malformed JSON must raise like HF (transformers/training_args.py json.loads).
        if raw.strip():
            try:
                raw = json.loads(raw)
            except ValueError as error:
                raise ValueError(
                    f"Unsloth: lr_scheduler_kwargs is not valid JSON ({error}): "
                    f"{raw!r}."
                ) from None
        else:
            raw = None
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(
            "Unsloth: lr_scheduler_kwargs must be a dict (a JSON object when "
            f"given as a string), got {type(raw).__name__}: {raw!r}."
        )
    return dict(raw)


# cosine_with_min_lr = HF cosine lambda; cosine_warmup_with_min_lr is not aliased (off-by-one).
_MLX_LR_SCHEDULER_ALIASES = {
    "cosine_with_min_lr": "cosine",
}

# HF requires an explicit floor for these (optimization.py:374, :454).
_MLX_SCHEDULERS_REQUIRING_MIN_LR = frozenset(
    {"cosine_with_min_lr", "cosine_warmup_with_min_lr"}
)

# HF num_cycles default: 1 for hard restarts, 0.5 for cosine and WSD.
_HF_DEFAULT_NUM_CYCLES = {
    "cosine": 0.5,
    "cosine_with_restarts": 1.0,
    "warmup_stable_decay": 0.5,
    "cosine_warmup_with_min_lr": 0.5,
}

_MLX_SCHEDULER_SUPPORTED_KWARGS = {
    "linear": frozenset(),
    "cosine": frozenset({"num_cycles", "min_lr", "min_lr_rate"}),
    "cosine_with_restarts": frozenset({"num_cycles"}),
    "polynomial": frozenset({"lr_end", "power"}),
    "constant": frozenset(),
    "constant_with_warmup": frozenset(),
    "inverse_sqrt": frozenset({"timescale"}),
    "warmup_stable_decay": frozenset(
        {"num_decay_steps", "num_stable_steps", "min_lr_ratio", "num_cycles"}
    ),
    "cosine_warmup_with_min_lr": frozenset(
        {"num_cycles", "min_lr", "min_lr_rate", "warmup_lr_rate"}
    ),
}

_MLX_SCHEDULER_UNIMPLEMENTED_KWARGS = {
    "warmup_stable_decay": frozenset({"warmup_type", "decay_type"}),
}

_MLX_SCHEDULER_IGNORED_KWARGS = frozenset({"last_epoch"})


def _validate_mlx_scheduler_kwargs(sched_type, sched_kwargs):
    """Reject scheduler kwargs this port would otherwise silently ignore."""
    supported = _MLX_SCHEDULER_SUPPORTED_KWARGS.get(sched_type, frozenset())
    unimplemented = _MLX_SCHEDULER_UNIMPLEMENTED_KWARGS.get(sched_type, frozenset())
    for key in sorted(sched_kwargs):
        if key in supported or key in _MLX_SCHEDULER_IGNORED_KWARGS:
            continue
        if key in unimplemented:
            raise ValueError(
                f"Unsloth: lr_scheduler_kwargs[{key!r}] is not supported on MLX "
                f"for lr_scheduler_type={sched_type!r}. Supported keys: "
                f"{', '.join(sorted(supported)) or 'none'}."
            )
        raise ValueError(
            f"Unsloth: unknown lr_scheduler_kwargs[{key!r}] for "
            f"lr_scheduler_type={sched_type!r}. Supported keys: "
            f"{', '.join(sorted(supported)) or 'none'}."
        )


def _resolve_mlx_grad_clipping(args):
    """Exclusive knobs: value clamps elementwise; leaf norm caps per-leaf L2, no global norm."""
    max_grad_norm = float(getattr(args, "max_grad_norm", 0.0) or 0.0)
    raw_value = getattr(args, "max_grad_value", None)
    raw_leaf = getattr(args, "max_grad_leaf_norm", None)
    user_set_value = raw_value is not None
    user_set_leaf = raw_leaf is not None

    max_grad_value = float(raw_value or 0.0) if user_set_value else 0.0
    max_grad_leaf_norm = float(raw_leaf or 0.0) if user_set_leaf else 0.0

    if max_grad_value > 0:
        # Preserve the public meaning of max_grad_value as elementwise clamp.
        return 0.0, max_grad_value, 0.0, "value"

    if max_grad_leaf_norm > 0:
        return 0.0, 0.0, max_grad_leaf_norm, "leaf_norm"

    if max_grad_norm > 0:
        return max_grad_norm, 0.0, 0.0, "global_norm"

    if user_set_value or user_set_leaf:
        # Explicit 0.0 disables cheap clipping.
        return 0.0, 0.0, 0.0, "none"

    # MLX default: cheap proportional clipping without global norm memory cost.
    return 0.0, 0.0, 1.0, "leaf_norm"


def _too_large_for_this_mac(model, needed, recommended):
    """What a run that needs more memory than macOS recommends is told, with the part that is easiest to save."""
    experts, names = 0, set()
    for path, module in model.named_modules():
        if "SwitchLinear" in type(module).__name__ and (size := trained_bytes(module)):
            experts, names = experts + size, names | {path.rpartition(".")[2]}
    advice = "A smaller batch or max_seq_length needs less."
    if experts > 0.1 * needed:
        advice = (f"{experts / 1e9:.1f} GB of it are the adapters of the mixture's experts with their gradients and optimizer "
                  f"state: target_modules without {', '.join(sorted(names))} saves that.")
    return (f"Unsloth: this run needs {needed / 1e9:.1f} GB, and macOS recommends at most {recommended / 1e9:.1f} GB for the GPU "
            f"of this Mac. It can get slow or stop. {advice}")


_CACHE_SHARE = 0.2  # of RAM: freed buffers a run may always keep; at 0.1 image steps took 4% longer on an M1


class _Float16LossScaler:
    """Dynamic float16 loss scale, as torch.amp.GradScaler; the state is mx arrays so a compiled step carries it."""

    def __init__(self, init_scale=2.0 ** 16, growth_interval=2000, min_scale=2.0 ** -24, max_scale=2.0 ** 24):
        self.growth_interval = int(growth_interval)
        self.min_scale, self.max_scale = float(min_scale), float(max_scale)
        self.state = {
            "scale": mx.array(float(init_scale), dtype=mx.float32),
            "good_steps": mx.array(0, dtype=mx.int32),
            "skipped": mx.array(0, dtype=mx.int32),
        }

    def state_dict(self):
        return {"scale": float(self.state["scale"].item()), "good_steps": int(self.state["good_steps"].item()),
                "skipped": int(self.state["skipped"].item())}

    def load_state_dict(self, saved):
        self.state["scale"] = mx.array(float(saved["scale"]), dtype=mx.float32)
        self.state["good_steps"] = mx.array(int(saved.get("good_steps", 0)), dtype=mx.int32)
        self.state["skipped"] = mx.array(int(saved.get("skipped", 0)), dtype=mx.int32)

    @staticmethod
    def all_finite(grad):
        leaves = [mx.isfinite(mx.sum(g.astype(mx.float32))) for _, g in tree_flatten(grad)]
        return mx.all(mx.stack(leaves)) if leaves else mx.array(True)

    def advance(self, finite):
        s = self.state
        good = s["good_steps"] + 1
        grow = good >= self.growth_interval
        scale = mx.where(finite, mx.where(grow, s["scale"] * 2.0, s["scale"]), s["scale"] * 0.5)
        s["scale"] = mx.clip(scale, self.min_scale, self.max_scale)
        s["good_steps"] = mx.where(finite, mx.where(grow, 0, good), 0).astype(mx.int32)
        s["skipped"] = s["skipped"] + mx.where(finite, 0, 1).astype(mx.int32)


def _model_computes_in_float16(model):
    # A trained float32 embedding master of a float16 model still feeds the decoder float16 through its output cast.
    for _, m in model.named_modules():
        d = getattr(m, "_unsloth_full_module_dtype", None)
        if d is not None and d == mx.float16 and getattr(type(m).__call__, "_unsloth_output_cast", False):
            return True
    # Norms are excluded: training casts them to fp32 first, which would outvote MXFP4/MXFP8 models' fp16 weights.
    trainable = {name for name, _ in tree_flatten(model.trainable_parameters())}
    leaves = [(name, v) for name, v in tree_flatten(model.parameters())
              if isinstance(v, mx.array) and mx.issubdtype(v.dtype, mx.floating)
              and not is_mlx_norm_parameter_path(name)]
    frozen = [v for name, v in leaves if name not in trainable] or [v for _, v in leaves]
    counts = collections.Counter()
    for v in frozen:
        counts[v.dtype] += math.prod(v.shape)
    return bool(counts) and counts.most_common(1)[0][0] == mx.float16


def _shallow_tree_copy(tree):
    if isinstance(tree, dict):
        return {k: _shallow_tree_copy(v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return [_shallow_tree_copy(v) for v in tree]
    return tree


def _select_tree_inplace(keep_new, current, old, optimizer=None):
    """Write where(keep_new, current, old) into ``current``'s own containers (compile captures them)."""
    items = current.items() if isinstance(current, dict) else enumerate(current)
    for k, v in list(items):
        if isinstance(old, dict) and k not in old:
            continue
        o = old[k]
        if (isinstance(v, (list, tuple)) and hasattr(optimizer, "_pack") and isinstance(current, dict)
                and isinstance(current.get("v"), mx.array)):
            o = _packed_like(optimizer, v, o, current["v"].shape)
            current[k] = type(v)(mx.where(keep_new, n, p).astype(n.dtype) for n, p in zip(v, o))
        elif isinstance(v, (dict, list)):
            _select_tree_inplace(keep_new, v, o, optimizer)
        elif isinstance(v, mx.array) and isinstance(o, mx.array):
            current[k] = mx.where(keep_new, v, o).astype(v.dtype)


def _clip_grad_by_value(grad, max_grad_value):
    """Elementwise clamp; preserves the historical max_grad_value contract."""
    return tree_map(lambda g: mx.clip(g, -max_grad_value, max_grad_value), grad)


def _clip_grad_by_leaf_norm(grad, max_grad_leaf_norm):
    """Scale each gradient leaf to a max L2 norm, preserving leaf direction."""
    def _clip_leaf_norm(g):
        g_f = g.astype(mx.float32)
        norm = mx.sqrt(mx.sum(g_f * g_f))
        scale = mx.minimum(max_grad_leaf_norm / (norm + 1e-6), mx.array(1.0, dtype=mx.float32))
        # fp16 scale can underflow though the clipped gradient is representable.
        return (g_f * scale).astype(g.dtype)

    return tree_map(_clip_leaf_norm, grad)


def _build_generation_defaults(args):
    """Build SamplingParams at config time, uncoerced, so bad values fail as config errors."""
    from .generate import GenerationDefaults, SamplingParams

    try:
        sampling = SamplingParams(temperature=args.generation_temperature)
    except (TypeError, ValueError) as error:
        raise type(error)(
            f"Unsloth MLX preference: generation_temperature is invalid: {error}"
        ) from error
    try:
        return GenerationDefaults(max_tokens=args.generation_max_tokens,
                                  sampling=sampling)
    except (TypeError, ValueError) as error:
        raise type(error)(
            f"Unsloth MLX preference: generation_max_tokens is invalid: {error}"
        ) from error


def _escape_terminal_controls(text):
    """Escape untrusted Cc/Cf (ESC, BEL, joiners); split() keeps ESC/BEL; CJK/backslashes stay."""
    return "".join(
        (
            character
            if unicodedata.category(character) not in ("Cc", "Cf")
            else (
                f"\\x{ord(character):02x}"
                if ord(character) <= 0xFF
                else f"\\u{ord(character):04x}"
            )
        )
        for character in str(text)
    )


def _one_line(text, width):
    flat = _escape_terminal_controls(" ".join(str(text).split()))
    return flat if len(flat) <= width else flat[: width - 1] + "\u2026"


def _global_grad_norm_fp32(grad):
    """Fp32 L2 norm of a gradient tree (one cross-tree reduction)."""
    norm_squared = tree_reduce(
        lambda acc, g: acc + mx.sum(mx.square(g.astype(mx.float32))),
        grad,
        mx.array(0.0, dtype=mx.float32),
    )
    return mx.sqrt(norm_squared)


def _clip_grad_norm_fp32(grad, max_norm):
    """Norm in fp32, not mlx's storage dtype, so bf16/fp16 scales match HF; leaves keep dtype."""
    total_norm = _global_grad_norm_fp32(grad)
    scale = mx.minimum(
        mx.array(max_norm, dtype=mx.float32) / (
            total_norm + mx.array(1e-6, dtype=mx.float32)
        ),
        mx.array(1.0, dtype=mx.float32),
    )
    return tree_map(lambda g: (g.astype(mx.float32) * scale).astype(g.dtype), grad), total_norm


def _validate_label_smoothing(value, is_vlm):
    """Shared normalizer: domain (config errors raise, model-derived fall back); adds VLM rule."""
    eps = _normalize_label_smoothing(value)
    if is_vlm and eps > 0.0:
        raise ValueError(
            "label_smoothing_factor > 0 is not supported for VLM training on MLX."
        )
    return eps


def _resolve_sft_loss_type(args, *, fused):
    loss_type = getattr(args, "loss_type", "nll")
    if loss_type not in ("nll", "dft"):
        raise ValueError(
            f"Unsloth MLX: SFT loss_type must be 'nll' or 'dft' (got {loss_type!r})."
        )
    if loss_type == "dft" and not fused:
        raise ValueError(
            "Unsloth MLX: loss_type='dft' is implemented on the fused CCE loss "
            "only; this run uses a GKD, label-smoothed or standard cross-entropy "
            "loss, or a vision-language model whose text stack takes token ids "
            "only. Use loss_type='nll', or use_cce=True on a supported model."
        )
    return loss_type


def _require_complete_resume_checkpoint(resume_from):
    """Reject an incomplete resume dir (a saved adapter dir has only adapters.safetensors), naming
    the warm-start route; the streaming prefetch read raises this, not FileNotFoundError."""
    if not resume_from:
        return
    _missing_resume = [
        _f for _f in ("adapters.safetensors",
                      "optimizer_state.safetensors", "trainer_state.json")
        if not os.path.isfile(os.path.join(resume_from, _f))
    ]
    if _missing_resume:
        raise RuntimeError(
            f"Unsloth: resume_from_checkpoint={resume_from!r} is "
            f"missing resume state file(s) {_missing_resume}. Refusing "
            f"to silently restart from step 0. If this is a saved "
            f"adapter directory rather than a training checkpoint and "
            f"you meant to start a new run from it with a fresh "
            f"optimizer, load it with FastMLXModel.from_pretrained(<dir>) "
            f"and train without resume_from_checkpoint."
        )


def _prune_stale_checkpoints(output_dir, save_total_limit, keep_step=None):
    """Keep newest save_total_limit dirs, never pruning keep_step; -1, 0 or None: no limit."""
    if not save_total_limit or save_total_limit < 1:
        return
    import shutil
    from pathlib import Path

    checkpoints = []
    for child in Path(output_dir).glob("checkpoint-*"):
        # Only prune real step-checkpoint dirs the trainer created; never follow symlinks or touch user paths that merely share the checkpoint- prefix.
        if child.is_symlink() or not child.is_dir():
            continue
        try:
            step = int(child.name.removeprefix("checkpoint-"))
        except ValueError:
            continue
        checkpoints.append((step, child))
    if len(checkpoints) <= save_total_limit:
        return
    checkpoints.sort()
    # Protected entry goes last before slicing (as HF); else save_total_limit + 1 dirs survive.
    protected = None if keep_step is None else int(keep_step)
    limit = save_total_limit
    if limit == 1 and protected is not None and protected != checkpoints[-1][0]:
        # HF raises the limit to 2 here so the best and the latest both survive; one when they are the same.
        limit = 2
    ordered = [child for step, child in checkpoints if step != protected]
    ordered += [child for step, child in checkpoints if step == protected]
    for stale in ordered[:max(0, len(ordered) - limit)]:
        try:
            shutil.rmtree(stale)
        except Exception as exc:
            print(f"  Unsloth: failed to prune old checkpoint {stale}: {exc}")
            continue
        print(f"  Unsloth: pruned old checkpoint {stale} "
              f"(save_total_limit={save_total_limit})")


def _mlx_batch_input_token_count(batch_data, mode="all", pad_token_id=None):
    """HF num_input_tokens_seen positions in a microbatch: mode 'all' counts every forwarded position; 'non_padding'
    uses the mask or pad_token_id ladder (same in transformers 4.57.x and 5.x); tuple batches lack attention_mask, so
    the lengths column 1 sum stands in; 0 without input ids."""
    import math
    attention_mask = None
    lengths = None
    if isinstance(batch_data, dict):
        arr = batch_data.get("input_ids")
        attention_mask = batch_data.get("attention_mask")
    elif isinstance(batch_data, (tuple, list)) and batch_data:
        arr = batch_data[0]
        lengths = batch_data[1] if len(batch_data) > 1 else None
        if not (hasattr(lengths, "shape") and len(lengths.shape) == 2 and lengths.shape[1] == 2):
            lengths = None
        if isinstance(arr, dict):
            arr = arr.get("input_ids")
            # A vision preference dict may hold only some rows (vision KTO's KL rows come as a dict of their own).
            if lengths is not None and mode != "non_padding" and hasattr(arr, "shape"):
                return int(lengths.shape[0] * arr.shape[-1])
    else:
        arr = None
    if arr is None or not hasattr(arr, "shape"):
        return 0
    if mode != "non_padding":
        return int(math.prod(arr.shape))
    if attention_mask is not None and hasattr(attention_mask, "shape"):
        return int(attention_mask.sum().item())
    if lengths is not None:
        return int(lengths[:, 1].sum().item())
    if pad_token_id is not None:
        return int((arr != pad_token_id).sum().item())
    # HF's last rung: no mask and no pad id, so every position is counted.
    return int(math.prod(arr.shape))


def _reject_group_by_length(order, context):
    if order != "length_grouped":
        return
    if context == "vlm":
        raise ValueError(
            "Unsloth MLX: group_by_length=True is not supported for "
            "vision-language training yet; the sequence length does not "
            "account for image or audio tokens. Leave it unset."
        )
    if context == "streaming":
        raise ValueError(
            "Unsloth MLX: group_by_length=True requires a sized dataset and "
            "is not supported with streaming=True. Use "
            "streaming_text_length_window_batches to group lazily, or drop "
            "streaming."
        )
    if context == "preference":
        # CUDA fails too: TRL's LengthGroupedSampler cannot infer lengths without input_ids.
        raise ValueError(
            "Unsloth MLX preference: group_by_length=True is not supported for "
            "preference or RL training. Leave it unset."
        )
    raise ValueError(f"Unsloth MLX: unknown group_by_length context {context!r}.")


def _resolve_text_dataset_order(args, *, for_training=True):
    # Every plan must use this, or train_on_responses_only masks a different stream than it trains on.
    group_by_length = bool(getattr(args, "group_by_length", False))
    preserve = bool(getattr(args, "preserve_dataset_order", False))
    dataset_order = getattr(args, "dataset_order", "default")

    if group_by_length:
        if preserve:
            raise ValueError(
                "Unsloth MLX: group_by_length=True conflicts with "
                "preserve_dataset_order=True (which forces the original "
                "dataset order). Set only one."
            )
        if dataset_order not in (None, "default"):
            raise ValueError(
                "Unsloth MLX: group_by_length=True conflicts with "
                f"dataset_order={dataset_order!r}. Set only one."
            )
        return "length_grouped" if for_training else dataset_order

    return "sequential" if preserve else dataset_order


# DPO variants that sort scores across the micro-batch, so moving a row between micro-batches changes its loss.
_MICROBATCH_DEPENDENT_DPO_LOSSES = frozenset({"aot", "aot_pair"})


def _should_length_sort_windows(args, *, world_size=1, preference_kind=None):
    """Length re-cut is exact only where the step gradient is a token- or window-weighted row sum;
    KTO, GRPO, microbatch-dependent DPO, sequential, streaming and DDP keep their cut."""
    if not getattr(args, "length_sorted_microbatches", True):
        return False
    if int(args.gradient_accumulation_steps) <= 1 or world_size > 1:
        return False
    if getattr(args, "streaming", False) or preference_kind in ("kto", "grpo"):
        return False
    if _resolve_text_dataset_order(args) == "sequential":
        return False
    if preference_kind == "dpo":
        loss_types = args.loss_type
        loss_types = [loss_types] if isinstance(loss_types, str) else list(loss_types or ())
        if _MICROBATCH_DEPENDENT_DPO_LOSSES.intersection(loss_types):
            return False
    return True


# Append new fields at the end and list them here so positional copies from older configs map.
_MLX_CONFIG_OPTIONAL_COPY_FIELDS = (
    "max_eval_batches",
    "streaming_text_length_window_batches",
    "streaming_prefetch_batches",
    "logging_dir",
    "run_name",
    "adam_epsilon",
    "optim_args",
    "lr_scheduler_min_lr_rate",
    "lr_scheduler_num_cycles",
    "lr_scheduler_power",
    "lr_scheduler_kwargs",
    "teacher_model_name_or_path",
    "gkd_beta",
    "gkd_temperature",
    "gkd_lmbda",
    "gkd_chunk_size",
    "gkd_skip_memory_preflight",
    "group_by_length",
    "length_sorted_microbatches",
    "loss_type",
    "padding_free",
    "fp16_loss_scaling",
)


@dataclass
class MLXTrainingConfig:
    """Training configuration mirroring SFTConfig / TrainingArguments field names."""

    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    max_steps: int = 60
    num_train_epochs: int = -1  # -1 means use max_steps instead
    warmup_steps: int = 5
    warmup_ratio: float = 0.0
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "linear"  # see SUPPORTED_MLX_LR_SCHEDULERS

    optim: str = "adamw"  # see SUPPORTED_MLX_OPTIMIZERS
    weight_decay: float = 0.001
    adam_beta1: float | None = None
    adam_beta2: float | None = None
    # Global L2 clip (CUDA max_grad_norm), off by default on MLX for cross-tree memory; set for
    # CUDA-exact clipping; per-leaf differs only if a spike binds (can't see cross-tensor norms).
    max_grad_norm: float = 0.0
    # Elementwise clip to [-v, +v]; None means not requested; positive values override other clipping modes to preserve API meaning.
    max_grad_value: float | None = None
    # Per-leaf L2 norm cap (None uses the MLX default 1.0 unless another clip knob is set); keeps each tensor's
    # direction and avoids max_grad_norm's cross-tree memory cost, but is not a drop-in for global max_grad_norm.
    max_grad_leaf_norm: float | None = None
    seed: int = 3407
    lora_plus_ratio: float = 0.0  # 0 = disabled, 16.0 = recommended
    embedding_learning_rate: float = 0.0  # 0 = disabled, 5e-5 = recommended

    logging_steps: int = 1
    output_dir: str = "./outputs"
    report_to: str = "none"
    save_steps: int = 0  # 0 = only save at end
    save_total_limit: int = -1  # -1 = no limit

    eval_steps: int = 0  # 0 = disabled
    load_best_model_at_end: bool = False
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool | None = None  # None infers from the metric name
    early_stopping_patience: int = 0  # 0 = disabled
    neftune_noise_alpha: float = 0.0  # 0 = disabled

    # SFT-specific (from SFTConfig, for API compat)
    dataset_text_field: str = "text"
    max_seq_length: int = 2048
    packing: bool = False
    dataset_num_proc: int = 2
    chat_template: object = None  # Unsloth template name/tuple or raw Jinja string

    use_cce: bool = True
    compile: bool = True
    compile_mode: str = "best_effort"  # "best_effort", "strict", "eager"
    compile_max_variants: int | None = None
    compile_arch_overrides: dict[str, str] | None = None
    compile_backend_overrides: dict[str, str] | None = None
    patch_mode: str = "patched"  # "patched" runs the MLX compile monkey patches, "unpatched" forces eager baseline mode.
    compile_auto_tune: bool = True
    compile_trace: bool = True
    gradient_checkpointing: bool = True
    streaming: bool = False  # Lazily consume unsized text/VLM sources
    dataset_order: str = "default"  # "default", "sequential", or "torch_randperm"
    preserve_dataset_order: bool = False  # Match Unsloth CUDA SequentialSampler order
    memory_limit_gb: float | None = None  # None = auto Metal guard (~85% of recommended working set); <= 0 disables
    cache_limit_gb: float | None = None  # Freed Metal buffers to keep; None = what a step needs, at least 20% of RAM; <= 0 = MLX's own
    wired_limit_gb: float | None = None  # None = min(recommended working set, memory limit); <= 0 disables
    disable_memory_limits: bool = False
    cast_norm_output_to_input_dtype: bool = True  # fp32 norm storage/math, bf16/fp16 downstream activations
    append_eos: bool = True  # True = mlx-lm parity; Unsloth sets False (template owns EOS)

    train_on_completions: bool = False  # Mask prompt tokens in loss
    completion_only_loss: bool | None = None  # None = SFT/VLM default; False trains on prompt+completion
    assistant_only_loss: bool = False  # Mask non-assistant tokens with chat-template assistant masks
    assistant_token_id: int = 0  # Token ID marking start of assistant response
    vlm_chat_template: object = None  # Unsloth template name/tuple or raw Jinja string
    per_device_eval_batch_size: int | None = None
    image_size: object = None  # VLM image resize override from UnslothVisionDataCollator(resize=...)
    # Appended after image_size, before the streaming fields, so a positional copy from a main config still maps correctly.
    label_smoothing_factor: float = 0.0  # HF LabelSmoother epsilon (text models only)

    # Opt-in global grad_norm (appended for positional binding); no-op under global-norm clipping; off: grad_norm
    # absent, no reduction in graph; on: one cross-tree fp32 reduction per update; reports the pre-clip fp32 norm of the
    # token-normalized grad after accumulation and DDP; numerics unchanged.
    report_grad_norm: bool = False

    # Lazy-streaming fields, appended after all pre-existing fields so positional copies from older configs map; listed in _MLX_CONFIG_OPTIONAL_COPY_FIELDS.
    max_eval_batches: int | None = None  # Bound an explicitly infinite lazy text eval stream
    # Lazy default-order text streams pool this many global micro-batches, length-sort and emit seeded-permuted batches;
    # 1 keeps exact source order; memory scales with world size, and the DDP owner keeps one extra padding batch.
    streaming_text_length_window_batches: int = 8
    # Lazy text streams prefetch this many batches on a producer thread (0 = synchronous; single-process, host-valued
    # rows only); queued batches add to the window bound.
    streaming_prefetch_batches: int = 0

    # Declared last (positional binding); exact suffix of _MLX_CONFIG_OPTIONAL_COPY_FIELDS.
    logging_dir: str | None = None
    run_name: str | None = None

    # None keeps MLX's default 1e-8 (same as HF); Adam family only, since MLX Adafactor's eps is a 2-tuple.
    adam_epsilon: float | None = None
    # Must stay last (positional binding); HF k=v,... string, read for rmsprop/adagrad only, as in transformers' _get_rmsprop/_get_adagrad.
    optim_args: str | None = None

    # Declared LAST (positional binding); None = HF's per-scheduler default.
    lr_scheduler_min_lr_rate: float | None = None
    lr_scheduler_num_cycles: float | None = None
    lr_scheduler_power: float | None = None
    # HF's TrainingArguments.lr_scheduler_kwargs (dict or JSON string); wins over the three above.
    lr_scheduler_kwargs: dict | str | None = None

    # GKD fields, inert while teacher_model_name_or_path is None; last for positional binding.
    teacher_model_name_or_path: str | None = None
    gkd_beta: float = 0.5
    gkd_temperature: float = 1.0
    gkd_lmbda: float = 0.0
    gkd_chunk_size: int = 128
    gkd_skip_memory_preflight: bool = False
    # HF TrainingArguments.group_by_length; appended LAST (positional binding).
    group_by_length: bool = False
    # Longest-first within each accumulation window; unlike group_by_length, steps keep rows.
    length_sorted_microbatches: bool = True
    # loss_type nll or dft (fused CCE path only); subclasses keep this positional slot.
    loss_type: str = "nll"
    # TRL SFTConfig.padding_free: SFT runs per-token modules on the real tokens only; appended LAST. None: on for text
    # models it fits, in the batch shapes where it saves at least an eighth; UNSLOTH_MLX_PADDING_FREE=0 turns that off.
    padding_free: bool | None = None
    # Appended LAST (positional binding).
    fp16_loss_scaling: bool | None = None

    def __init__(self, *args, **kwargs):
        config_fields = [field for field in fields(type(self)) if field.init]
        positional_fields = [field for field in config_fields if not field.kw_only]
        if len(args) > len(positional_fields):
            raise TypeError(
                f"MLXTrainingConfig expected at most {len(positional_fields)} "
                f"positional arguments, got {len(args)}"
            )
        for field, value in zip(positional_fields, args):
            if field.name in kwargs:
                raise TypeError(
                    f"MLXTrainingConfig got multiple values for argument "
                    f"{field.name!r}"
                )
            kwargs[field.name] = value

        provided = set(kwargs)
        unknown = provided - {field.name for field in config_fields}
        if unknown:
            names = ", ".join(sorted(unknown))
            raise TypeError(f"MLXTrainingConfig got unexpected arguments: {names}")

        for field in config_fields:
            if field.name in kwargs:
                value = kwargs[field.name]
            elif field.default is not MISSING:
                value = field.default
            elif field.default_factory is not MISSING:
                value = field.default_factory()
            else:
                raise TypeError(
                    f"MLXTrainingConfig missing required argument: {field.name!r}"
                )
            setattr(self, field.name, value)

        warmup_steps_default = type(self).warmup_steps
        warmup_ratio_default = type(self).warmup_ratio
        # Older copied configs may omit later fields; treat them as a wholesale warmup copy, or a
        # copied default warmup_steps overrides non-default warmup_ratio; tolerate later fields.
        _appended_fields = set(_MLX_CONFIG_OPTIONAL_COPY_FIELDS) | {
            "compile_max_variants",
            "label_smoothing_factor",
            "report_grad_norm",
            "beta",
            "disable_dropout",
            "reference_free",
            "label_smoothing",
            "max_length",
            "max_prompt_length",
            "max_completion_length",
            "truncation_mode",
            "generate_during_eval",
            "num_generation_prompts",
            "generation_max_tokens",
            "generation_temperature",
            "loss_type",
            "loss_weights",
            "discopop_tau",
            "model_adapter_name",
            "ref_adapter_name",
            "force_use_ref_model",
            "sync_ref_model",
            "ref_model_mixup_alpha",
            "ref_model_sync_steps",
            "precompute_ref_log_probs",
            "precompute_ref_batch_size",
            "desirable_weight",
            "undesirable_weight",
            "num_generations",
            "generation_batch_size",
            "steps_per_generation",
            "num_iterations",
            "shuffle_dataset",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "generation_kwargs",
            "epsilon",
            "epsilon_high",
            "delta",
            "importance_sampling_level",
            "scale_rewards",
            "reward_weights",
            "mask_truncated_completions",
            "top_entropy_quantile",
            "log_completions",
            "num_completions_to_print",
            "use_vllm",
            "vllm_sampling_params",
            "use_liger_loss",
            "zero_variance_exclude",
            "loss_aggregation",
            "prefix_grouper",
            "rollout_logprobs_as_old",
            "cpo_alpha",
            "simpo_gamma",
            "alpha",
            "shared_prompt_forward",
            "shared_prompt_min_token_ratio",
        }
        _field_names = {field.name for field in config_fields}
        copied_all_fields = (_field_names - _appended_fields) <= set(provided)
        copied_default_warmup_with_ratio = (
            copied_all_fields
            and getattr(self, "warmup_steps", None) == warmup_steps_default
            and getattr(self, "warmup_ratio", None) != warmup_ratio_default
        )
        self._unsloth_mlx_warmup_steps_explicit = (
            "warmup_steps" in provided and not copied_default_warmup_with_ratio
        )
        # TRL's max_length default (1024) would narrow old runs; record whether caller set it.
        self._unsloth_mlx_max_length_explicit = "max_length" in provided
        if self.compile_max_variants is not None:
            resolve_compile_max_variants(self.compile_max_variants)

    def to_dict(self):
        """Return a TrainingArguments-style dict for integration callbacks."""
        output = {}
        for key, value in vars(self).items():
            if is_dataclass(value):
                value = asdict(value)
            elif hasattr(value, "to_dict"):
                value = value.to_dict()
            output[key] = value
        return output

    def to_json_string(self):
        """Serialize this config like TrainingArguments.to_json_string()."""
        return json.dumps(self.to_dict(), indent=2, default=str)

    def to_sanitized_dict(self):
        """HF's NeptuneCallback calls this unguarded (omitting it aborts on_train_begin); mirrors
        resolved batch sizes; stringifies untrackable values; Torch-free, so no torch.Tensor."""
        output = self.to_dict()
        output["train_batch_size"] = self.per_device_train_batch_size
        output["eval_batch_size"] = (
            getattr(self, "per_device_eval_batch_size", None)
            or self.per_device_train_batch_size
        )
        # HF compares the exact type, so bool stays bool instead of widening.
        valid_types = (bool, int, float, str)
        return {
            key: value if type(value) in valid_types else str(value)
            for key, value in output.items()
        }


@dataclass(init=False)
class MLXORPOConfig(MLXTrainingConfig):
    """max_completion_length is inert (encoder-decoder only); a prompt+answer overrun of max_length
    cuts the answer to max_length minus max_prompt_length, trimming its tail if negative."""

    beta: float = field(default=0.1, kw_only=True)
    disable_dropout: bool = field(default=True, kw_only=True)
    max_length: int | None = field(default=1024, kw_only=True)
    max_prompt_length: int | None = field(default=512, kw_only=True)
    max_completion_length: int | None = field(default=None, kw_only=True)
    truncation_mode: str = field(default="keep_end", kw_only=True)
    # Batched decoding is not batch-invariant, so a prompt can decode differently depending on what shares its batch.
    generate_during_eval: bool = field(default=False, kw_only=True)
    num_generation_prompts: int = field(default=8, kw_only=True)
    generation_max_tokens: int = field(default=128, kw_only=True)
    generation_temperature: float = field(default=0.0, kw_only=True)
    # Run each pair's shared prompt once for both rows (llama/qwen2/qwen3 text, Qwen3.5/Gemma 4 vision models, CCE head),
    # in the batches where that cuts the padded tokens by at least shared_prompt_min_token_ratio.
    shared_prompt_forward: bool = field(default=False, kw_only=True)
    shared_prompt_min_token_ratio: float = field(default=1.3, kw_only=True)


@dataclass(init=False)
class MLXDPOConfig(MLXTrainingConfig):
    """Configuration owned by MLXDPOTrainer."""

    beta: float = field(default=0.1, kw_only=True)
    reference_free: bool = field(default=False, kw_only=True)
    label_smoothing: float = field(default=0.0, kw_only=True)
    # A DPOConfig collapses a one-entry list back to a string, so both arrive.
    loss_type: str | list[str] = "sigmoid"
    loss_weights: list[float] | None = field(default=None, kw_only=True)
    discopop_tau: float = field(default=0.05, kw_only=True)
    # ref_adapter_name is a saved adapter directory: an MLX model has one unnamed adapter set.
    model_adapter_name: str | None = field(default=None, kw_only=True)
    ref_adapter_name: str | None = field(default=None, kw_only=True)
    force_use_ref_model: bool = field(default=False, kw_only=True)
    sync_ref_model: bool = field(default=False, kw_only=True)
    ref_model_mixup_alpha: float = field(default=0.6, kw_only=True)
    ref_model_sync_steps: int = field(default=512, kw_only=True)
    precompute_ref_log_probs: bool = field(default=False, kw_only=True)
    precompute_ref_batch_size: int | None = field(default=None, kw_only=True)
    disable_dropout: bool = field(default=True, kw_only=True)
    max_length: int | None = field(default=1024, kw_only=True)
    max_prompt_length: int | None = field(default=512, kw_only=True)
    max_completion_length: int | None = field(default=None, kw_only=True)
    truncation_mode: str = field(default="keep_end", kw_only=True)
    # As MLXORPOConfig; a referenced run also samples the frozen base policy.
    generate_during_eval: bool = field(default=False, kw_only=True)
    num_generation_prompts: int = field(default=8, kw_only=True)
    generation_max_tokens: int = field(default=128, kw_only=True)
    generation_temperature: float = field(default=0.0, kw_only=True)
    shared_prompt_forward: bool = field(default=False, kw_only=True)
    shared_prompt_min_token_ratio: float = field(default=1.3, kw_only=True)


@dataclass(init=False)
class MLXKTOConfig(MLXTrainingConfig):
    """Keep dataset order (KL pairs use neighbors); torch_randperm reorders whole batches."""

    beta: float = field(default=0.1, kw_only=True)
    loss_type: str = "kto"
    desirable_weight: float = field(default=1.0, kw_only=True)
    undesirable_weight: float = field(default=1.0, kw_only=True)
    precompute_ref_log_probs: bool = field(default=False, kw_only=True)
    precompute_ref_batch_size: int | None = field(default=None, kw_only=True)
    disable_dropout: bool = field(default=True, kw_only=True)
    max_length: int | None = field(default=1024, kw_only=True)
    max_prompt_length: int | None = field(default=512, kw_only=True)
    max_completion_length: int | None = field(default=None, kw_only=True)
    truncation_mode: str = field(default="keep_end", kw_only=True)
    generate_during_eval: bool = field(default=False, kw_only=True)
    num_generation_prompts: int = field(default=8, kw_only=True)
    generation_max_tokens: int = field(default=128, kw_only=True)
    generation_temperature: float = field(default=0.0, kw_only=True)


@dataclass(init=False)
class MLXGRPOConfig(MLXTrainingConfig):
    """TRL 0.24 GRPOConfig fields with CUDA Unsloth defaults; top_k/min_p None disable filters;
    max_prompt_length only warns; UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD=1 enables old-logps."""

    num_generations: int = field(default=8, kw_only=True)
    max_prompt_length: int | None = field(default=None, kw_only=True)
    max_completion_length: int = field(default=256, kw_only=True)
    generation_batch_size: int | None = field(default=None, kw_only=True)
    steps_per_generation: int | None = field(default=None, kw_only=True)
    num_iterations: int = field(default=1, kw_only=True)
    shuffle_dataset: bool = field(default=True, kw_only=True)
    temperature: float = field(default=1.0, kw_only=True)
    top_p: float = field(default=1.0, kw_only=True)
    top_k: int | None = field(default=None, kw_only=True)
    min_p: float | None = field(default=None, kw_only=True)
    repetition_penalty: float = field(default=1.0, kw_only=True)
    generation_kwargs: dict | None = field(default=None, kw_only=True)
    beta: float | None = field(default=None, kw_only=True)
    loss_type: str | None = None
    epsilon: float = field(default=0.2, kw_only=True)
    epsilon_high: float | None = field(default=None, kw_only=True)
    delta: float | None = field(default=None, kw_only=True)
    importance_sampling_level: str = field(default="token", kw_only=True)
    scale_rewards: str | bool | None = field(default="group", kw_only=True)
    reward_weights: list[float] | None = field(default=None, kw_only=True)
    mask_truncated_completions: bool | None = field(default=None, kw_only=True)
    sync_ref_model: bool = field(default=False, kw_only=True)
    ref_model_mixup_alpha: float = field(default=0.6, kw_only=True)
    ref_model_sync_steps: int = field(default=512, kw_only=True)
    disable_dropout: bool = field(default=False, kw_only=True)
    top_entropy_quantile: float = field(default=1.0, kw_only=True)
    log_completions: bool = field(default=False, kw_only=True)
    num_completions_to_print: int | None = field(default=None, kw_only=True)
    use_vllm: bool = field(default=False, kw_only=True)
    # vllm.SamplingParams overriding rollout sampling, as on CUDA Unsloth.
    vllm_sampling_params: object = field(default=None, kw_only=True)
    use_liger_loss: bool = field(default=False, kw_only=True)
    # ScaleRL options; None reads CUDA Unsloth's UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE / UNSLOTH_GRPO_LOSS_AGGREGATION.
    zero_variance_exclude: bool | None = field(default=None, kw_only=True)
    loss_aggregation: str | None = field(default=None, kw_only=True)
    # Shared-prompt training forward (CUDA Unsloth's PrefixGrouper); None reads UNSLOTH_GRPO_PREFIX_GROUPER; unset, on
    # for the text models it fits.
    prefix_grouper: bool | None = field(default=None, kw_only=True)
    rollout_logprobs_as_old: bool | None = field(default=None, kw_only=True)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        resolve_grpo_config(self)


@dataclass(init=False)
class MLXCPOConfig(MLXTrainingConfig):
    """CPO config: as in TRL's CPOConfig, loss_type="alphapo" is shorthand for loss_type="simpo" with cpo_alpha=0.0;
    max_prompt_length must stay below max_length; max_completion_length is inert, as for MLXORPOConfig."""

    beta: float = field(default=0.1, kw_only=True)
    label_smoothing: float = field(default=0.0, kw_only=True)
    loss_type: str = "sigmoid"
    disable_dropout: bool = field(default=True, kw_only=True)
    cpo_alpha: float = field(default=1.0, kw_only=True)
    simpo_gamma: float = field(default=0.5, kw_only=True)
    alpha: float = field(default=0.0, kw_only=True)
    max_length: int | None = field(default=1024, kw_only=True)
    max_prompt_length: int | None = field(default=512, kw_only=True)
    max_completion_length: int | None = field(default=None, kw_only=True)
    truncation_mode: str = field(default="keep_end", kw_only=True)
    # As MLXORPOConfig.
    generate_during_eval: bool = field(default=False, kw_only=True)
    num_generation_prompts: int = field(default=8, kw_only=True)
    generation_max_tokens: int = field(default=128, kw_only=True)
    generation_temperature: float = field(default=0.0, kw_only=True)
    shared_prompt_forward: bool = field(default=False, kw_only=True)
    shared_prompt_min_token_ratio: float = field(default=1.3, kw_only=True)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.loss_type == "alphapo":
            self.loss_type = "simpo"
            self.cpo_alpha = 0.0


def _shape_guard_report(
    action,
    reason,
    cap,
    compile_scope="none",
    *,
    lazy_batches=True,
    cap_selection="not_applicable",
):
    return TextShapeGuardReport(
        action=action,
        reason=reason,
        cap=cap,
        compile_scope=compile_scope,
        raw_signatures=0,
        planned_signatures=None,
        raw_widths=0,
        lazy_batches=lazy_batches,
        configured_cap=cap,
        effective_cap=cap,
        cap_selection=cap_selection,
        budget_satisfied=False,
    )


def _mlx_epoch_microbatches(args, batches, *, includes_epochs=False):
    """None for streaming, no declared epoch count, or max_steps runs with no exact one-pass length (flat accumulation);
    mirrors MLXTrainer._callback_batches_per_epoch; num_train_epochs is a float: truncating 0 < n < 1 sent it to the
    flat path; only the prebuilt-epochs split needs a whole number."""
    if batches is None:
        return None
    total = len(batches)
    if total <= 0:
        return None
    # Only an exact plan count qualifies; a dataset estimate cannot see what batching retained.
    plan_cycle = getattr(batches, "cycle_length", None)
    plan_cycle = max(1, int(plan_cycle)) if plan_cycle else None
    if int(getattr(args, "max_steps", 0) or 0) > 0:
        # HF's forced epoch-final update ignores max_steps (do_sync_step reads len(dataloader));
        # returning None left the tail pending across on_epoch_end, folding into the next epoch.
        return plan_cycle
    epochs = float(getattr(args, "num_train_epochs", 0) or 0)
    if epochs <= 0:
        return None
    if plan_cycle is not None:
        # Prebuilt fractional epochs break int(epochs) division: 1.5 epochs of 5 is 8 batches, and
        # reading it as one epoch drops the micro-batch-5 boundary (4 updates; HF takes 5).
        return plan_cycle
    whole_epochs = int(epochs)
    if includes_epochs and whole_epochs > 0 and total % whole_epochs == 0:
        return max(1, total // whole_epochs)
    return total


def _mlx_steps_per_epoch(epoch_microbatches, grad_accum):
    """Optimizer steps one epoch costs when its last micro-batch forces a step."""
    return max(1, math.ceil(
        int(epoch_microbatches) / max(1, int(grad_accum))
    ))


def _mlx_microstep_for_step(global_step, epoch_microbatches, grad_accum):
    """Micro-batches consumed once global_step optimizer steps have run; epochs close on a forced step, so the mapping
    is per-epoch, not flat (HF: epochs_trained * steps_in_epoch + global_step % updates_per_epoch * grad_accum);
    equals global_step * grad_accum for a divisible epoch."""
    epoch_microbatches = int(epoch_microbatches)
    grad_accum = max(1, int(grad_accum))
    per_epoch = _mlx_steps_per_epoch(epoch_microbatches, grad_accum)
    epochs_done, steps_into_epoch = divmod(int(global_step), per_epoch)
    return epochs_done * epoch_microbatches + min(
        steps_into_epoch * grad_accum, epoch_microbatches,
    )


def _mlx_resume_microstep(global_step, epoch_microbatches, grad_accum):
    """The first micro-batch a run resumed at ``global_step`` fetches."""
    if epoch_microbatches:
        return _mlx_microstep_for_step(global_step, epoch_microbatches, grad_accum)
    return global_step * grad_accum


def _mlx_microstep_phase(
    compile_scope, grad_accum, index, epoch_microbatches=None,
):
    """Compiled-argument phase; epoch's last micro-batch forces update once epoch size known."""
    if not epoch_microbatches:
        return phase_for_microstep(compile_scope, grad_accum, index)
    epoch_microbatches = int(epoch_microbatches)
    position = int(index) % epoch_microbatches
    phase = phase_for_microstep(compile_scope, grad_accum, position)
    if (
        compile_scope != FULL_STEP_SCOPE
        or position != epoch_microbatches - 1
    ):
        return phase
    # The epoch-final micro-batch traces the updating signature even when it is not the accumulation window's last position.
    if phase == "none_no_update":
        return "single"
    if phase == "tree_no_update":
        return "tree_update"
    return phase
class _VLMCompileDecisionError(RuntimeError):
    """Abort, never masked by best_effort; per-architecture strict overrides set should_raise."""


def _effective_compile_mode(compile_policy, compile_decision):
    """Compile mode in force after arch/backend overrides; strictness checks must use it, since resolve_training_compile
    can resolve strict under a best_effort policy; decisions predating policy_mode fall back to the policy mode."""
    mode = getattr(compile_decision, "policy_mode", None)
    return mode if mode else compile_policy.mode


class _StreamWidthPolicy:
    """Returns None while disarmed or holding; created disarmed and armed in place later so a running prefetch thread
    sees it; prefetch finalizers test the policy's presence, not armed, since they run before arming."""

    __slots__ = ("grid", "armed", "exact_ceiling", "observed", "gate_released")

    def __init__(self, grid):
        self.grid = grid
        self.armed = False
        self.exact_ceiling = None
        self.observed = None
        self.gate_released = False

    def arm(self, registry, phases_per_endpoint=1, in_flight=0):
        self.observed = registry.observed
        self.exact_ceiling = stream_exact_ceiling(
            self.grid, registry.cap, phases_per_endpoint, in_flight,
        )
        self.armed = True

    @property
    def holding(self):
        """True while the exact allowance still applies."""
        return (
            self.armed
            and self.exact_ceiling is not None
            and self.observed is not None
            and len(self.observed) <= self.exact_ceiling
        )

    def __call__(self, width):
        if not self.armed or self.holding:
            return None
        self.gate_released = True
        return self.grid.endpoint_for(width)


def _stream_execution_key():
    """Default device/stream pair the next compiled call keys on."""
    try:
        device = mx.default_device()
        return (str(device), str(mx.default_stream(device)))
    except (AttributeError, NotImplementedError):
        return ("default", "default")


def _stream_batch_signature(batch_data, phase, execution_key):
    """Conservative (finer than true) compile key for a streamed batch."""
    if isinstance(batch_data, dict):
        # Uncertifiable families may span several cache keys; never count them as one.
        family = _vlm_batch_family(batch_data)
        if not _vlm_family_is_plannable(family):
            return None, family
        return (phase, family, execution_key)
    leaves = []
    values = batch_data if isinstance(batch_data, (tuple, list)) else (batch_data,)
    for value in values:
        shape = getattr(value, "shape", None)
        if shape is None:
            leaves.append(repr(type(value)))
        else:
            leaves.append((tuple(int(extent) for extent in shape), str(value.dtype)))
    return (phase, tuple(leaves), execution_key)


class _StreamSignatureRegistry:
    """Compiled signatures one streaming run has paid for; the cap binds on these."""

    __slots__ = (
        "cap", "observed", "tripped", "trip_reason", "uncertified",
        "uncertified_family",
    )

    def __init__(self, cap):
        self.cap = int(cap)
        self.observed = set()
        self.tripped = False
        self.trip_reason = ""
        self.uncertified = 0
        self.uncertified_family = ""

    def would_trip(self, key):
        return key not in self.observed and len(self.observed) >= self.cap

    def record(self, key):
        self.observed.add(key)

    def trip(self, reason):
        self.tripped = True
        self.trip_reason = reason


def _stream_guard_report(policy, registry, compile_scope):
    """Final streaming-guard telemetry, built once the counts are settled."""
    grid = policy.grid
    return StreamShapeGuardReport(
        # Keyed on the policy's release, not per-batch widths.
        action="stream_grid" if policy.gate_released else "stream_exact",
        reason="streaming",
        cap=registry.cap,
        compile_scope=compile_scope,
        grid_ratio=str(STREAM_GRID_RATIO),
        grid_floor=STREAM_GRID_FLOOR_WIDTH,
        grid_anchor=grid.anchor,
        grid_endpoints=grid.endpoint_count,
        observed_signatures=len(registry.observed),
        tripped=registry.tripped,
        trip_reason=registry.trip_reason,
        exact_ceiling=policy.exact_ceiling,
        gate_released=policy.gate_released,
    )


def _plan_single_process_vlm_shapes(
    batches,
    batch_iter,
    *,
    args,
    total_steps,
    distributed_world_size,
    compile_policy,
    compile_decision,
    install_plan=True,
    carries_audio=None,
):
    """Runs after compile qualification, as the survey materializes each batch once; padable batches use the rounded
    width policy capped at the surveyed max final width (post-expansion widths exceed max_seq_length); declined
    batches keep exact raw widths; unplannable families force eager fallback."""
    configured_cap = getattr(args, "compile_max_variants", None)
    automatic = configured_cap is None
    cap = resolve_compile_max_variants(configured_cap)
    lazy = isinstance(batches, FiniteVLMBatchPlan)
    if compile_decision is not None and getattr(
        compile_decision, "should_raise", False,
    ):
        # Checked before every applicability class (including streaming) so the mandated abort surfaces inside the coordinated block, not rank-locally.
        raise _VLMCompileDecisionError(
            "Unsloth: strict mx.compile requested for VLM arch "
            f"'{getattr(compile_decision, 'arch', 'unknown')}', but compile "
            f"cannot be enabled "
            f"({getattr(compile_decision, 'reason', 'unqualified')})."
        )
    if carries_audio:
        if _effective_compile_mode(compile_policy, compile_decision) == "strict":
            raise RuntimeError(
                "Unsloth: strict mx.compile cannot plan audio training: audio "
                "feature shapes follow clip duration, so every distinct clip "
                "length would need its own compiled signature. Train audio "
                "with compile disabled."
            )
        print(
            "Unsloth: audio inputs detected; training runs eagerly because "
            "audio feature shapes cannot be compiled into fixed signatures."
        )
        return None, _shape_guard_report(
            "eager", "vlm_audio_inputs", cap, lazy_batches=lazy,
        ), False, None
    if batch_iter is not None:
        return None, _shape_guard_report(
            "not_applicable", "streaming", cap, lazy_batches=False,
        ), True, None
    if compile_policy.mode == "eager":
        return None, _shape_guard_report(
            "not_applicable", "compile_disabled", cap, lazy_batches=lazy,
        ), True, None
    if compile_decision is None or not getattr(
        compile_decision, "enabled", False,
    ):
        return None, _shape_guard_report(
            "not_applicable", "vlm_compile_unqualified", cap,
            lazy_batches=lazy,
        ), True, None
    # Strictness follows the resolved mode: an arch or backend override can select strict under a best_effort base policy, and that run must abort, not degrade.
    effective_mode = _effective_compile_mode(compile_policy, compile_decision)
    compile_scope = (
        DDP_LOCAL_GRAD_SCOPE
        if distributed_world_size > 1 else FULL_STEP_SCOPE
    )
    if not isinstance(batches, FiniteVLMBatchPlan):
        report = _shape_guard_report(
            "eager", "unsupported_batch_plan", cap, compile_scope,
            lazy_batches=False,
            cap_selection="not_applicable",
        )
        if effective_mode == "strict" and distributed_world_size <= 1:
            raise RuntimeError(
                "Unsloth: strict mx.compile requires a finite VLM batch plan."
            )
        return None, report, False, None

    batches.ensure_descriptors()
    # Admit only batches the loop visits, so a dropped accumulation tail cannot force eager or abort
    # strict; survey stays whole-schedule since planned_event_widths needs every batch
    grad_accum = args.gradient_accumulation_steps
    # Epoch-aware mapping as in runtime loop; flat-phase catalog left ragged tails unadmitted.
    epoch_microbatches = _mlx_epoch_microbatches(args, batches)
    total_microsteps = (
        _mlx_microstep_for_step(total_steps, epoch_microbatches, grad_accum)
        if epoch_microbatches else total_steps * grad_accum
    )
    executed = sorted({
        batches.batch_index_for_visit(microstep)
        for microstep in range(total_microsteps)
    })
    # Scoped to `executed`: audio in a dropped tail must not route eager or abort strict.
    if batches.carries_audio_in(executed):
        if effective_mode == "strict":
            raise RuntimeError(
                "Unsloth: strict mx.compile cannot plan audio training: audio "
                "feature shapes follow clip duration, so every distinct clip "
                "length would need its own compiled signature. Train audio "
                "with compile disabled."
            )
        print(
            "Unsloth: audio inputs detected; training runs eagerly because "
            "audio feature shapes cannot be compiled into fixed signatures."
        )
        return None, _shape_guard_report(
            "eager", "vlm_audio_inputs", cap, compile_scope,
            cap_selection="not_applicable",
        ), False, None
    unplannable = [
        index
        for index in executed
        if not _vlm_family_is_plannable(batches.batch_family(index))
    ]
    if unplannable:
        report = _shape_guard_report(
            "eager", "vlm_unplannable_family", cap, compile_scope,
            cap_selection="not_applicable",
        )
        if effective_mode == "strict":
            raise RuntimeError(
                "Unsloth: strict mx.compile cannot plan VLM batch "
                f"{unplannable[0]}: its compile-key family is not stable "
                "enough to group safely."
            )
        return None, report, False, None

    planned_widths = batches.planned_event_widths()

    event_counts = {}
    for microstep in range(total_microsteps):
        batch_index = batches.batch_index_for_visit(microstep)
        key = (
            batches.batch_family(batch_index),
            planned_widths[batch_index],
            _mlx_microstep_phase(
                compile_scope,
                grad_accum,
                microstep,
                epoch_microbatches,
            ),
            len(batches.schedule[batch_index]),
        )
        event_counts[key] = event_counts.get(key, 0) + 1
    events = tuple(
        TextShapeEvent(
            family=family,
            width=width,
            phase=phase,
            frequency=frequency,
            local_batch_size=batch_size,
        )
        for (family, width, phase, batch_size), frequency in event_counts.items()
    )
    frontier = None
    if automatic:
        frontier = build_text_shape_frontier(
            events, compile_scope=compile_scope,
        )
        # Media families get separate endpoints; stay exact until the signature cap binds.
        shape_plan = select_text_shape_padding_budget(
            frontier,
            exact_signature_threshold=AUTOMATIC_TEXT_COMPILE_CEILING,
        )
    else:
        shape_plan = plan_text_shape_buckets(
            events,
            cap=cap,
            compile_scope=compile_scope,
        )
    if shape_plan.report.action == "eager":
        if effective_mode == "strict":
            raise RuntimeError(
                "Unsloth: strict mx.compile finite VLM shape planning failed "
                f"({shape_plan.report.reason})."
            )
        return shape_plan, shape_plan.report, False, frontier
    # Only widening writes the tokenizer pad id into a tail, so the built plan (not the processor)
    # needs one; unwidened tails, built unpadded, must not demand it
    if batches.pad_token_id is None and any(
        shape_plan.endpoint_for(
            batches.batch_family(index), planned_widths[index],
        ) > batches.batch_width(index)
        for index in executed
    ):
        report = _shape_guard_report(
            "eager", "vlm_pad_token_unavailable", cap, compile_scope,
            cap_selection="not_applicable",
        )
        if effective_mode == "strict":
            raise RuntimeError(
                "Unsloth: strict mx.compile cannot plan VLM widths without "
                "a tokenizer pad id."
            )
        return None, report, False, None
    if install_plan:
        batches.set_shape_plan(shape_plan, planned_widths)
    return shape_plan, shape_plan.report, True, frontier


def _plan_single_process_text_shapes(batches, batch_iter, *, install_plan=True, **kwargs):
    """Plan finite text shapes before optimizer or compiled-callable setup; a plan offering length-sorted windows keeps
    them only when they plan no more compiled signatures than its original cut."""
    if not getattr(batches, "has_window_sort_choice", False):
        return _plan_text_shapes_for_cut(
            batches, batch_iter, install_plan=install_plan, **kwargs,
        )
    try:
        chosen = _plan_text_shapes_for_cut(
            batches, batch_iter, install_plan=False, **kwargs,
        )
    except RuntimeError:
        # Strict compile refused the sorted cut; the original decides, as without sorting.
        chosen = None
    batches.use_length_sorted_windows(False)
    original = _plan_text_shapes_for_cut(
        batches, batch_iter, install_plan=False, **kwargs,
    )
    # A not-applicable report (compile off, streaming) plans no signatures for either cut.
    keep_sorted = chosen is not None and (
        not original[2]
        or (
            chosen[2]
            and (chosen[1].planned_signatures or 0)
            <= (original[1].planned_signatures or 0)
        )
    )
    batches.use_length_sorted_windows(keep_sorted)
    batches.settle_window_sort()
    chosen = chosen if keep_sorted else original
    shape_plan = chosen[0]
    if install_plan and chosen[2] and shape_plan is not None:
        batches.set_shape_plan(shape_plan)
    return chosen


def _plan_text_shapes_for_cut(
    batches,
    batch_iter,
    *,
    args,
    total_steps,
    is_vlm,
    distributed_world_size,
    compile_policy,
    install_plan=True,
    includes_epochs=False,
    vlm_compile_decision=None,
):
    configured_cap = getattr(args, "compile_max_variants", None)
    automatic = configured_cap is None
    cap = resolve_compile_max_variants(configured_cap)
    vision_preference = isinstance(batches, VisionPreferenceBatches)
    vision_grpo = is_vlm and isinstance(batches, GRPOBatchPlan)
    strict = compile_policy.mode == "strict"
    if vision_preference:
        # The vision SFT planner's gates; the trainer reports an unqualified arch.
        if compile_policy.mode == "eager":
            return None, _shape_guard_report(
                "not_applicable", "compile_disabled", cap,
            ), True, None
        if not getattr(vlm_compile_decision, "enabled", False):
            return None, _shape_guard_report(
                "not_applicable", "vlm_compile_unqualified", cap,
            ), True, None
        strict = _effective_compile_mode(
            compile_policy, vlm_compile_decision,
        ) == "strict"
    elif vision_grpo:
        # A qualified arch on one process, its micro-steps' vision families surveyed ahead of the rollouts; a family that
        # drifts at runtime falls back to eager rather than aborting, so strict never raises here.
        if not (
            compile_policy.mode != "eager"
            and getattr(vlm_compile_decision, "enabled", False)
            and distributed_world_size <= 1
            and batches.ensure_descriptors()
        ):
            return None, _shape_guard_report(
                "not_applicable", "grpo_vision_eager", cap,
            ), False, None
        strict = False
    elif is_vlm:
        return _plan_single_process_vlm_shapes(
            batches,
            batch_iter,
            args=args,
            total_steps=total_steps,
            distributed_world_size=distributed_world_size,
            compile_policy=compile_policy,
            compile_decision=vlm_compile_decision,
            install_plan=install_plan,
        )
    if batch_iter is not None:
        return None, _shape_guard_report(
            "not_applicable", "streaming", cap, lazy_batches=False,
        ), True, None
    compile_scope = (
        DDP_LOCAL_GRAD_SCOPE
        if distributed_world_size > 1 else FULL_STEP_SCOPE
    )
    if compile_policy.mode == "eager":
        return None, _shape_guard_report(
            "not_applicable", "compile_disabled", cap,
        ), True, None
    if not isinstance(batches, (FiniteTextBatchPlan, FinitePreferenceBatchPlan, GRPOBatchPlan)):
        report = _shape_guard_report(
            "eager", "unsupported_batch_plan", cap, compile_scope,
            lazy_batches=False,
            cap_selection="not_applicable",
        )
        if compile_policy.mode == "strict" and distributed_world_size <= 1:
            raise RuntimeError(
                "Unsloth: strict mx.compile requires a finite CPU text batch plan."
            )
        return None, report, False, None

    grad_accum = args.gradient_accumulation_steps
    epoch_microbatches = _mlx_epoch_microbatches(
        args, batches, includes_epochs=includes_epochs,
    )
    if epoch_microbatches:
        # Epoch-count runs force an update at each epoch's last micro-batch, so the stream is shorter than total_steps *
        # accum; a fractional num_train_epochs stops part-way through the last epoch, whose micro-batches are fetched
        # and counted via the runtime mapping; whole counts are unchanged.
        total_microsteps = _mlx_microstep_for_step(
            total_steps, epoch_microbatches, grad_accum,
        )
    else:
        total_microsteps = total_steps * grad_accum
    if vision_preference:
        batches.ensure_descriptors()
        unplannable = sorted(
            index
            for index in {
                batches.batch_index_for_visit(microstep)
                for microstep in range(total_microsteps)
            }
            if not _vlm_family_is_plannable(batches.batch_family(index))
        )
        if unplannable:
            if strict:
                raise RuntimeError(
                    "Unsloth: strict mx.compile cannot plan VLM batch "
                    f"{unplannable[0]}: its compile-key family is not stable "
                    "enough to group safely."
                )
            return None, _shape_guard_report(
                "eager", "vlm_unplannable_family", cap, compile_scope,
            ), False, None
    event_counts = {}
    for microstep in range(total_microsteps):
        # Same visit mapping as the runtime fetch, so the enumerated catalog equals the visited (family, width, phase) sequence even for epoch-permuted plans.
        batch_index = batches.batch_index_for_visit(microstep)
        family = batches.batch_family(batch_index)
        phase = _mlx_microstep_phase(
            compile_scope,
            grad_accum,
            microstep,
            epoch_microbatches,
        )
        if isinstance(batches, GRPOBatchPlan):
            # A rollout's width is known only once sampled, so the visit is counted at every width its generation can reach.
            widths, rows = batches.width_rungs(batch_index), batches.batch_size
        else:
            widths = (batches.batch_width(batch_index),)
            rows = len(batches.schedule[batch_index])
        for width in widths:
            key = (family, width, phase, rows)
            event_counts[key] = event_counts.get(key, 0) + 1
    events = tuple(
        TextShapeEvent(
            family=family,
            width=width,
            phase=phase,
            frequency=frequency,
            local_batch_size=batch_size,
        )
        for (family, width, phase, batch_size), frequency in event_counts.items()
    )
    frontier = None
    if automatic:
        frontier = build_text_shape_frontier(
            events, compile_scope=compile_scope,
        )
        shape_plan = select_text_shape_padding_budget(
            frontier,
            # Media families keep their own endpoints, so padding buys no reuse.
            exact_signature_threshold=(
                AUTOMATIC_TEXT_COMPILE_CEILING if vision_preference or vision_grpo else None
            ),
        )
    else:
        shape_plan = plan_text_shape_buckets(
            events,
            cap=cap,
            compile_scope=compile_scope,
        )
    if shape_plan.report.action == "eager":
        if strict and distributed_world_size <= 1:
            raise RuntimeError(
                "Unsloth: strict mx.compile finite text shape planning failed "
                f"({shape_plan.report.reason})."
            )
        return shape_plan, shape_plan.report, False, frontier
    if install_plan:
        batches.set_shape_plan(shape_plan)
    return shape_plan, shape_plan.report, True, frontier


def _resolve_training_steps(args, batches, batch_iter, *, includes_epochs=False):
    if batches is not None and not batches:
        raise ValueError(
            "No training batches created. Check your dataset and batch_size."
        )
    grad_accum = args.gradient_accumulation_steps
    if args.max_steps > 0:
        return args.max_steps
    if batches is not None:
        n_batches = len(batches)
        epoch_microbatches = _mlx_epoch_microbatches(
            args, batches, includes_epochs=includes_epochs,
        )
        if epoch_microbatches:
            # Epochs cost ceil, not floor, since each last micro-batch forces an update;
            # num_train_epochs rounds up like set_initial_training_values, not truncated.
            steps_per_epoch = _mlx_steps_per_epoch(
                epoch_microbatches, grad_accum,
            )
            if includes_epochs:
                # A partial last epoch costs its own windows, not a pro-rata share, so n_batches /
                # epoch_microbatches over-counts (1.5 epochs of 3 at accum 2 is 3 updates, not 4).
                whole, tail = divmod(n_batches, epoch_microbatches)
                total_steps = whole * steps_per_epoch + math.ceil(
                    tail / grad_accum
                )
            else:
                total_steps = math.ceil(
                    float(args.num_train_epochs) * steps_per_epoch
                )
        else:
            total_steps = n_batches // grad_accum
        return max(1, total_steps)
    if args.num_train_epochs > 0:
        raise ValueError(
            "num_train_epochs requires a finite dataset (not streaming). "
            "Use max_steps instead, or disable streaming."
        )
    raise ValueError("max_steps must be > 0 when using streaming mode.")


def _preference_metric_values(names, denominators, summed):
    """``summed`` is every numerator then every denominator; the mean is exact."""
    values = {}
    for index, name in enumerate(names):
        divisor = summed[denominators[index]]
        values[name] = summed[index] / divisor if divisor > 0 else 0.0
    return values


def _preference_report(loss_fn, summed):
    """A loss function's own report of its summed stats, else one mean per metric."""
    report = getattr(loss_fn, "_unsloth_preference_report", None)
    if report is not None:
        return report(summed)
    return _preference_metric_values(
        loss_fn._unsloth_preference_metrics,
        loss_fn._unsloth_preference_denominators, summed,
    )


@contextmanager
def _training_patches_paused():
    # Rollouts sample as inference does, off the routers' training paths.
    paused = pause_mlx_training_patches()
    try:
        yield
    finally:
        resume_mlx_training_patches(paused)


def _warn_resume_adapter_mismatch(model, adapter_file):
    """Warn when the checkpoint misses LoRA modules now wrapped: resume loads with strict=False, leaving them at init
    while the restored optimizer state describes the smaller parameter tree."""
    import warnings
    if not os.path.exists(adapter_file):
        return
    try:
        saved = set(mx.load(adapter_file).keys())
        live = [name for name, _ in iter_mlx_lora_modules(model)]
    except Exception:
        return                              # never block a resume to report on it

    # Module-held adapters nest one level down; name.leaf and name.leaf.weight are equivalent.
    def covered(name, leaf):
        return (f"{name}.{leaf}" in saved
                or f"{name}.{leaf}.weight" in saved)

    uncovered = sorted(name for name in live
                       if not (covered(name, "lora_a") and covered(name, "lora_b")))
    if not uncovered:
        return
    warnings.warn(
        f"Unsloth: resuming from {adapter_file!r}, which has no weights for "
        f"{len(uncovered)} of the LoRA modules now attached "
        f"(for example {uncovered[:3]!r}). Those modules restart from their "
        "initialisation while the restored optimizer state describes the "
        "checkpoint's own module set. This happens when the checkpoint was "
        "written by a version that selected fewer modules. Pass the same "
        "target_modules the checkpoint was trained with to resume exactly.",
        stacklevel=2,
    )


def _padding_free_path_refusal(args, batches, loss_fn, is_vlm, world_size, preference_kind):
    if preference_kind:
        return "it is implemented for SFT only"
    if getattr(args, "teacher_model_name_or_path", None) or world_size > 1:
        return "GKD and distributed runs are not supported"
    if is_vlm and getattr(loss_fn, "_unsloth_cce_backend", None) != "runtime-cce":
        return "vision SFT needs the fused CCE loss"
    if not isinstance(batches, FiniteVLMBatchPlan if is_vlm else FiniteTextBatchPlan):
        return "it needs a sized dataset, not a stream or prebuilt batches"
    return None


_PADDING_FREE_HINT_SAMPLE = 64


def _padding_free_sample_packs(batches):
    """Whether padding-free would pack a strided sample of at most _PADDING_FREE_HINT_SAMPLE scheduled batches; an
    unsurveyed VLM plan answers no, so the hint never builds batches."""
    if isinstance(batches, FiniteVLMBatchPlan) and batches._descriptors is None:
        return False
    total = len(batches._schedule)
    stride = max(1, -(-total // _PADDING_FREE_HINT_SAMPLE))
    try:
        return batches.configure_padding_free(indices=range(0, total, stride))[0] > 0
    finally:
        batches.configure_padding_free(False)


class MLXTrainer:
    """MLX-native trainer for Apple Silicon, mirroring SFTTrainer's constructor API."""

    _default_memory_limit = None  # (default limit, what macOS recommends, whether the user was told), in bytes

    config_class = MLXTrainingConfig
    preference_kind = None


    def _preference_length_policy(self, args):
        """Resolved once per run so training and eval score the same token spans and warn once."""
        policy = getattr(self, "_resolved_preference_length_policy", None)
        if policy is None:
            tokenizer = None
            if self.preference_kind == "kto":
                tokenizer = (
                    _get_processor_tokenizer(self._resolve_vlm_processor())
                    if self._is_vlm else self.tokenizer
                )
            policy = resolve_preference_length_policy(
                self.preference_kind, args, max_seq_length=args.max_seq_length,
                tokenizer=tokenizer,
            )
            self._resolved_preference_length_policy = policy
        return policy

    def _kto_objective(self, args):
        return resolve_preference_objective(
            "kto", beta=args.beta, loss_type=args.loss_type,
            desirable_weight=args.desirable_weight,
            undesirable_weight=args.undesirable_weight,
        )

    def _uses_reference(self, args):
        return self.preference_kind == "kto" or (
            self.preference_kind == "dpo" and not bool(args.reference_free)
        )

    def _syncs_reference(self, args):
        return self._uses_reference(args) and bool(getattr(args, "sync_ref_model", False))

    def _reference_adapter_names(self, args):
        return (
            getattr(args, "model_adapter_name", None),
            getattr(args, "ref_adapter_name", None),
        )

    def _shared_prompt_ratio(self, args):
        """A pair plan's shared_prompt_ratio: None unless shared_prompt_forward is on and every forward that scores the
        pairs can run their prompts once exactly. Once per trainer it warns why not when the option is on, or prints
        that it would apply when off; with the option off, a model the gate cannot inspect gets no hint, no error."""
        notices, on = self._shared_prompt_notices, getattr(args, "shared_prompt_forward", False)
        try:
            if not args.use_cce:
                problem = "use_cce=False scores through full logits"
            elif getattr(self, "distributed_world_size", 1) > 1:
                problem = "distributed processes split each batch's rows"
            elif float(getattr(args, "neftune_noise_alpha", 0.0) or 0.0) > 0:
                problem = "NEFTune draws its noise per row"
            else:
                reference = getattr(self, "ref_model", None)
                dropout = not getattr(args, "disable_dropout", True)
                problem = next(filter(None, (
                    shared_prompt_problem(model, args.max_seq_length, lora_dropout=dropout)
                    for model in (self.model, *(() if reference is None else (reference,)))
                )), None)
        except Exception:
            if on:
                raise
            return None
        if on:
            if problem is None:
                return float(args.shared_prompt_min_token_ratio)
            # Every rank warns, so an "error" filter raises on all of them; noted once delivered; the hint is keyed None.
            if problem not in notices:
                kind = self.preference_kind.upper()
                _warn_shared_prompt(f"Unsloth MLX {kind}: shared_prompt_forward is off, since {problem}.")
                notices.add(problem)
        elif problem is None and None not in notices and self.is_main_process:
            measured = ("0.57-0.71x step time on Qwen3.5-0.8B and Gemma 4 E2B DPO, text and image rows" if self._is_vlm
                        else "0.63x step time on Qwen3 text DPO")
            print("Unsloth: shared_prompt_forward=True would run each pair's shared prompt once for both rows, in "
                  f"batches whose pairs share enough prompt (shared_prompt_min_token_ratio); measured: {measured}, at "
                  "batch size 4 with 600-word prompts and 40-160-word answers.")
            notices.add(None)
        return None

    def _preference_vision_options(self):
        """What a preference plan needs to encode rows for a vision-language model."""
        if not self._is_vlm:
            return {}
        return dict(
            processor=self._resolve_vlm_processor(),
            model_config=getattr(self.model, "_config", {}),
            image_size=getattr(self.args, "image_size", None),
        )

    def _build_reference(self, model, *, resume_provenance):
        args = self.args
        model_adapter_name, ref_adapter_name = self._reference_adapter_names(args)
        return build_reference_policy(
            model,
            reference_free=not self._uses_reference(args),
            resume_provenance=resume_provenance,
            neftune=(
                [self._neftune_emb]
                if getattr(self, "_neftune_emb", None) is not None else []
            ),
            ref_adapter_name=ref_adapter_name,
            model_adapter_name=model_adapter_name,
            ref_model=getattr(self, "ref_model", None),
            force_use_ref_model=bool(getattr(args, "force_use_ref_model", False)),
            sync_ref_model=self._syncs_reference(args),
            objective_name=self.preference_kind.upper(),
        )

    def __init__(
        self,
        model,
        tokenizer,
        train_dataset,
        eval_dataset=None,
        dataset_text_field=None,
        max_seq_length=None,
        packing=None,
        data_collator=None,
        args=None,
        formatting_func=None,
        processor=None,
        callbacks=None,
    ):
        # A caller-built model skips from_pretrained, which installs zoo's gelu_approx; training traces it first.
        apply_gelu_approx_finite_grad()
        patch_datasets_missing_video_reader()
        self.model = model
        self.tokenizer = tokenizer
        self.processor = processor
        self.train_dataset = train_dataset
        self._mlx_train_dataset_for_batches = train_dataset
        self.eval_dataset = eval_dataset
        self.formatting_func = formatting_func
        self.args = args or self.config_class()
        if self.preference_kind and not isinstance(self.args, self.config_class):
            raise TypeError(
                f"{type(self).__name__} requires {self.config_class.__name__}."
            )
        # EarlyStoppingCallback and friends read args.greater_is_better straight
        # off the arguments, so it has to be a real boolean before any callback
        # runs. Copy first, for every objective: this is a write, and `args` is
        # the object the caller still holds.
        if args is not None:
            self.args = copy.copy(self.args)
        self.args.greater_is_better = _resolve_greater_is_better(self.args)

        self._is_vlm = _is_vlm_model(model)

        if dataset_text_field is not None:
            self.args.dataset_text_field = dataset_text_field
        if max_seq_length is not None:
            self.args.max_seq_length = max_seq_length
        if packing is not None:
            self.args.packing = packing

        if self.preference_kind and self.args.packing:
            raise ValueError(
                "Unsloth MLX preference: packing is not supported."
            )
        if self.args.packing:
            print(
                "Unsloth: packing=True is not yet supported on MLX. "
                "Falling back to packing=False (standard padding)."
            )
            self.args.packing = False
        padding_free = getattr(self.args, "padding_free", None)
        self.args.padding_free = None if padding_free is None else bool(padding_free)

        if (
            not self._is_vlm
            and self.train_dataset is not None
            and self.tokenizer is not None
            and self.args.streaming
            and not self.preference_kind
            and _is_mlx_lazy_text_source(self.train_dataset)
        ):
            config = getattr(self.model, "_config", {})
            model_type = config.get("model_type") if isinstance(config, dict) else None
            self.tokenizer = normalize_mlx_chat_template(
                self.tokenizer,
                chat_template=getattr(self.args, "chat_template", None),
                model_name=getattr(self.model, "_hf_repo", None),
                model_type=model_type,
                is_vlm=False,
                strict=False,
            )
            self.train_dataset = _MLXIterableTokenizedDatasetView(
                self.train_dataset,
                self.tokenizer,
                dataset_text_field=self.args.dataset_text_field,
                formatting_func=self.formatting_func,
                append_eos=bool(getattr(self.args, "append_eos", True)),
                completion_only_loss=_text_completion_only_loss_arg(self.args),
                assistant_only_loss=_text_assistant_only_loss_arg(self.args),
                max_seq_length=self.args.max_seq_length,
            )
            self._mlx_train_dataset_for_batches = self.train_dataset
        elif (
            not self._is_vlm
            and not self.preference_kind
            and self.train_dataset is not None
            and self.tokenizer is not None
            and hasattr(self.train_dataset, "__getitem__")
            and hasattr(self.train_dataset, "__len__")
        ):
            config = getattr(self.model, "_config", {})
            model_type = config.get("model_type") if isinstance(config, dict) else None
            self.train_dataset = _MLXTokenizedDatasetView(
                self.train_dataset,
                self.tokenizer,
                self.args.max_seq_length,
                formatting_func=self.formatting_func,
                dataset_text_field=self.args.dataset_text_field,
                chat_template=getattr(self.args, "chat_template", None),
                model_name=getattr(self.model, "_hf_repo", None),
                model_type=model_type,
                append_eos=bool(getattr(self.args, "append_eos", True)),
            )
            self.train_dataset._warn_plain_text_without_bos()

        # Freeze non-LoRA params when LoRA is detected. Otherwise LayerNorm
        # weights stay trainable and adaptive optimizers NaN on step 1 (their
        # 1D second-moment init is numerically unstable).
        if not self.preference_kind:
            self._ensure_lora_frozen(model)

        # Training state. Per-run tracking lives in _reset_run_state (re-run at
        # each train() so a reused trainer starts clean); callbacks and
        # pre-created batches persist across runs and stay here.
        # stop_requested is cleared at train() entry, not in _reset_run_state, so
        # a cancel raised during THIS run's setup survives; set here so a trainer
        # inspected before train() has the attribute. _run_generation stamps each
        # request, so that clear only drops an EARLIER run's stop.
        self._run_generation = 0
        self.stop_requested = False
        self._reset_run_state()
        self._shared_prompt_notices = set()
        self._batches = None  # Pre-created batches (skips internal batch creation)
        self._step_callbacks = []  # Callbacks called after each logged step
        self._eval_callbacks = []  # Callbacks called after each eval

        # Hugging Face TrainerCallback support. The handler and TrainerState/
        # TrainerControl persist across train() runs (callbacks are not reset
        # in _reset_run_state); _init_callback_state re-seeds state at each run.
        self._ensure_callback_args_compat()
        self.callback_handler = _MLXCallbackHandler(
            callbacks or [],
            model=self.model,
            processing_class=self.processor or self.tokenizer,
            optimizer=None,
            lr_scheduler=None,
        )
        # Seed the real per-rank process-zero flags BEFORE on_init_end, as HF does.
        # Every rank constructs the trainer, so a callback gating file I/O on
        # is_world_process_zero would otherwise run once per rank: the defaults are
        # True everywhere and were corrected only later in _init_callback_state.
        # Each rank sets its own flag, so there is no lockstep concern.
        _is_main = bool(self.is_main_process)
        self.state = _MLXTrainerState(
            is_local_process_zero=_is_main,
            is_world_process_zero=_is_main,
        )
        self.control = _MLXTrainerControl()
        # Dispatch on_init_end under the same DDP failure consensus as _fire: now
        # that the flags are rank-specific, a callback raising on rank 0 only would
        # unwind that rank's __init__ while its peers proceed into train() and hang
        # at the next collective. OR-reduce so every rank aborts with the original
        # exception. on_init_end runs on all ranks, as in HF; single-process
        # re-raises unchanged.
        _init_error = None
        try:
            self.control = self.callback_handler.call_event(
                "on_init_end",
                self.args, self.state, self.control,
            )
        except BaseException as e:
            _init_error = e
        if self.distributed_world_size > 1:
            self._raise_distributed_failure(
                _init_error is not None, "on_init_end callback", _init_error,
            )
        elif _init_error is not None:
            raise _init_error

    @property
    def stop_requested(self):
        """True while an early stop is pending; externally owned, so a controller such as the Studio cancel button may set it at any time, even before train()."""
        return self._stop_requested

    @stop_requested.setter
    def stop_requested(self, value):
        self._stop_requested = value
        # Stamp the stop request with its run generation, bumped when a run finishes: a stop latched by run N stamps N,
        # a later cancel stamps N+1; train() clears only the former, so a pre-train() cancel survives.
        self._stop_requested_generation = getattr(self, "_run_generation", 0)

    def _stop_request_generation(self):
        """Generation the pending stop request was made in (0 when unset)."""
        return getattr(self, "_stop_requested_generation", 0)

    def _reset_run_state(self):
        """Per-run training/metric state. Reset from __init__ and inside
        _train_inner (after setup) so reusing a trainer for a second run starts
        clean; _early_stopped cleared so a run-1 early stop doesn't block run 2.
        stop_requested is deliberately NOT reset here: train() clears it once at
        entry (before any data prep / optimizer build), so an external cancel
        raised DURING this run's setup survives to the loop's top-of-loop
        _distributed_should_stop() check instead of being clobbered by this
        post-setup reset. Callbacks and pre-created batches persist across runs
        and aren't reset."""
        self._global_step = 0
        self._train_loss_history = []
        # Running token-weighted totals behind the returned train_loss.
        # _train_loss_history holds per-window means over unequal token counts, so
        # averaging those unweighted makes the result depend on the log cadence,
        # which any callback setting control.should_log can move.
        self._train_loss_token_sum = 0.0
        self._train_loss_token_total = 0
        self._train_loss_weighting_ok = True
        self._grad_norm_history = []
        self._tokens_per_second_history = []
        self._peak_memory_history = []
        self._step_times = []
        self._local_token_count_history = []
        self._global_token_count_history = []
        # Per-run eval metrics: cleared so a reused trainer that runs without
        # eval (eval_steps=0 or no eval dataset) does not report a prior run's
        # eval_loss/perplexity in its result. Repopulated by _evaluate.
        self._last_eval_metrics = {}
        self.last_generation_samples = []
        self._early_stopped = False
        self._best_metric = None
        self._best_step = None
        self._es_patience_counter = 0
        # Restored from a checkpoint's saved num_input_tokens_seen by the resume
        # block; 0 on a fresh run so a reused trainer starts the counter clean.
        self._resume_num_input_tokens_seen = 0
        # Same contract for the checkpoint's callback-visible epoch: None on a
        # fresh run, so a reused trainer opens at HF's unstarted-epoch value.
        self._resume_epoch = None
        # Same contract for the checkpoint's ExportableState callback states, so a
        # reused trainer does not re-expose run-1's bookkeeping. HF rebuilds these
        # from the LIVE callbacks each run, reading trainer_state.json only on resume.
        self._resume_stateful_callbacks = {}
        # Same for the callback-visible log history: restored by the resume
        # block, empty on a fresh run so a reused trainer carries nothing over.
        self._resume_log_history = []
        # Same for TrainerState.best_metric: restored by the resume block, None
        # on a fresh run so a reused trainer drops run-1's watermark.
        self._resume_callback_best_metric = None
        self._resume_callback_best_step = None
        self._distributed_world = None
        self._distributed_initialized = False
        self._distributed_rank = 0
        self._distributed_world_size = 1
        self._distributed_is_main_process = True

    def _resolved_best_metric_name(self):
        """None metric_for_best_model falls back to eval_loss; bare names get an eval_ prefix."""
        name = getattr(self.args, "metric_for_best_model", None) or "eval_loss"
        return name if name.startswith("eval_") else f"eval_{name}"

    def _train_dataset_for_batches(self):
        """Return the internal dataset used for MLX batch construction."""
        return getattr(self, "_mlx_train_dataset_for_batches", self.train_dataset)

    def _ensure_distributed(self):
        """Test shims' mx.distributed.init() returns None; keep a rank-0 world-size-1 fallback."""
        if getattr(self, "_distributed_initialized", False):
            return getattr(self, "_distributed_world", None)

        world = None
        rank = 0
        world_size = 1
        distributed = getattr(mx, "distributed", None)
        init = getattr(distributed, "init", None) if distributed is not None else None
        if callable(init):
            backend = _mlx_distributed_backend_from_env()
            if backend is None:
                world = init()
            else:
                world = init(backend=backend)
            if world is not None:
                rank = int(world.rank())
                world_size = int(world.size())

        self._distributed_world = world
        self._distributed_rank = rank
        self._distributed_world_size = world_size
        self._distributed_is_main_process = rank == 0
        self._distributed_initialized = True
        return world

    @property
    def distributed_world(self):
        """Return the cached MLX distributed group, initializing it if needed."""
        return self._ensure_distributed()

    @property
    def distributed_rank(self):
        """Return this process rank in the MLX distributed group."""
        self._ensure_distributed()
        return self._distributed_rank

    @property
    def distributed_world_size(self):
        """Return the number of processes in the MLX distributed group."""
        self._ensure_distributed()
        return self._distributed_world_size

    @property
    def is_main_process(self):
        """Return whether this process should own user-visible side effects."""
        self._ensure_distributed()
        return self._distributed_is_main_process

    def _distributed_result_fields(self):
        """Fields included in training results for DDP inspection."""
        self._ensure_distributed()
        return {
            "distributed_world_size": self._distributed_world_size,
            "distributed_rank": self._distributed_rank,
            "distributed_is_main_process": self._distributed_is_main_process,
        }

    def _distributed_rank_vector(self, value, *, as_int=False):
        """Collect one scalar per rank into a rank-indexed list."""
        world = self._ensure_distributed()
        if as_int:
            local_value = int(value)
            dtype = mx.int64
        else:
            local_value = float(value)
            dtype = mx.float32
        if world is None or self._distributed_world_size <= 1:
            return [local_value]
        values = [0 for _ in range(self._distributed_world_size)]
        values[self._distributed_rank] = local_value
        gathered = self._distributed_all_sum(
            mx.array(values, dtype=dtype), stream=mx.cpu,
        )
        mx.eval(gathered)
        if as_int:
            return [int(item) for item in gathered.tolist()]
        return [float(item) for item in gathered.tolist()]

    def _distributed_rank_history(self, values, *, as_int=False):
        """Collect a scalar history from every rank without string/object gather."""
        world = self._ensure_distributed()
        values = list(values or [])
        lengths = self._distributed_rank_vector(len(values), as_int=True)
        max_len = max(lengths) if lengths else len(values)
        sentinel = -1 if as_int else -1.0
        if world is None or self._distributed_world_size <= 1:
            history = [[int(value) if as_int else float(value)] for value in values]
            return {
                "lengths": lengths,
                "values": history,
            }

        padded = [
            values[index] if index < len(values) else sentinel
            for index in range(max_len)
        ]
        empty = [0 for _ in range(max_len)]
        rank_rows = [
            padded if rank == self._distributed_rank else empty
            for rank in range(self._distributed_world_size)
        ]
        dtype = mx.int64 if as_int else mx.float32
        gathered = self._distributed_all_sum(
            mx.array(rank_rows, dtype=dtype), stream=mx.cpu,
        )
        mx.eval(gathered)
        per_rank = gathered.tolist()
        history = [
            [
                None if per_rank[rank][index] == sentinel else per_rank[rank][index]
                for rank in range(self._distributed_world_size)
            ]
            for index in range(max_len)
        ]
        return {
            "lengths": lengths,
            "values": history,
        }

    def _distributed_training_diagnostics(
        self,
        *,
        total_time,
        trained_tokens,
        compile_scope,
        compile_fallback_reason,
    ):
        """Return DDP diagnostics after training while all ranks are still live."""
        self._ensure_distributed()
        hostname = socket.gethostname()
        host_digest = int.from_bytes(
            hashlib.blake2b(hostname.encode("utf-8"), digest_size=7).digest(),
            "little",
        )
        host_digests = self._distributed_rank_vector(host_digest, as_int=True)
        pids = self._distributed_rank_vector(os.getpid(), as_int=True)
        peak_memory = mx.get_peak_memory() / 1e9
        per_rank_peak_memory = self._distributed_rank_vector(peak_memory)
        per_rank_runtime = self._distributed_rank_vector(total_time)
        # Local tokens for per-rank: the all-reduced total, gathered, is world_size-inflated.
        local_trained_tokens = int(
            sum(getattr(self, "_local_token_count_history", []))
        )
        per_rank_tokens = self._distributed_rank_vector(
            local_trained_tokens, as_int=True,
        )
        host_rank_map = [
            {
                "rank": rank,
                "host_digest": digest,
                "hostname": hostname if digest == host_digest else None,
                "pid": pids[rank] if rank < len(pids) else None,
                "is_local_host": digest == host_digest,
            }
            for rank, digest in enumerate(host_digests)
        ]
        return {
            "distributed_local_hostname": hostname,
            "distributed_host_rank_map": host_rank_map,
            "distributed_train_runtime_per_rank": per_rank_runtime,
            "distributed_train_runtime_max": max(per_rank_runtime),
            "distributed_train_runtime_min": min(per_rank_runtime),
            "distributed_trained_tokens_per_rank": per_rank_tokens,
            "distributed_global_token_count_history": [
                int(value) for value in getattr(
                    self, "_global_token_count_history", []
                )
            ],
            "distributed_per_rank_token_count_history": (
                self._distributed_rank_history(
                    getattr(self, "_local_token_count_history", []),
                    as_int=True,
                )
            ),
            "distributed_tokens_per_second_history": [
                float(value) for value in getattr(
                    self, "_tokens_per_second_history", []
                )
            ],
            "distributed_per_rank_tokens_per_second_history": (
                self._distributed_rank_history(
                    getattr(self, "_tokens_per_second_history", []),
                )
            ),
            "distributed_step_time_history": [
                float(value) for value in getattr(self, "_step_times", [])
            ],
            "distributed_per_rank_step_time_history": (
                self._distributed_rank_history(
                    getattr(self, "_step_times", []),
                )
            ),
            "distributed_peak_memory_gb": max(per_rank_peak_memory),
            "distributed_peak_memory_gb_per_rank": per_rank_peak_memory,
            "eval_metrics": dict(getattr(self, "_last_eval_metrics", {})),
            "compile_fallback": compile_scope == "fallback_eager",
            "compile_fallback_reason": compile_fallback_reason or "",
        }

    def _distributed_all_sum(self, value, stream=None):
        """All-sum a scalar/array on the trainer's distributed group."""
        world = self._ensure_distributed()
        if world is None or self._distributed_world_size <= 1:
            return value
        return mx.distributed.all_sum(value, group=world, stream=stream)

    def _distributed_all_max(self, value, stream=None):
        """All-max a scalar/array on the trainer's distributed group."""
        world = self._ensure_distributed()
        if world is None or self._distributed_world_size <= 1:
            return value
        return mx.distributed.all_max(value, group=world, stream=stream)

    def _distributed_any_flag(self, flag):
        """Return whether any rank reported ``flag``."""
        return self._distributed_status_mask(int(bool(flag))) > 0

    def _coordinate_text_shape_guard(
        self,
        shape_plan,
        frontier,
        report,
        compile_allowed,
        compile_policy,
        *,
        automatic=False,
        local_error=None,
        keep_exact_local=False,
        compile_mode=None,
    ):
        """compile_mode is the resolved mode, so override-selected strict runs abort rather than degrade to eager;
        keep_exact_local keeps an exact automatic plan out of the shared-cap re-materialization, which would force
        compressed peers to decompress; those ranks still run every collective in order."""
        strict_mode = (compile_mode or compile_policy.mode) == "strict"
        if self.distributed_world_size <= 1:
            if local_error is not None:
                raise local_error
            return shape_plan, report, compile_allowed
        failed_any = self._distributed_any_flag(
            local_error is not None or not compile_allowed
        )
        if failed_any:
            if strict_mode:
                error = RuntimeError(
                    "Unsloth: strict mx.compile finite text shape planning "
                    "failed on at least one DDP rank."
                )
                if local_error is not None:
                    raise error from local_error
                raise error
            reason = (
                report.reason if not compile_allowed
                else "peer_planner_failure"
            )
            return None, replace(
                report,
                action="eager",
                reason=reason,
                planned_signatures=None,
                planned_endpoints=(),
                padding_tokens=0,
                cap_selection="not_applicable",
                padding_work_fraction=0.0,
                max_width_stretch=1.0,
                budget_satisfied=False,
            ), False
        if not automatic or frontier is None:
            return shape_plan, report, compile_allowed

        keep_local = keep_exact_local and report.action == "exact"
        shared_cap = self._distributed_max_int(
            1 if keep_local else report.effective_cap
        )
        final_plan = None
        final_error = None
        try:
            if not 1 <= shared_cap <= AUTOMATIC_TEXT_COMPILE_CEILING:
                raise RuntimeError(
                    "automatic finite text cap synchronization exceeded "
                    f"{AUTOMATIC_TEXT_COMPILE_CEILING}"
                )
            if not keep_local:
                final_plan = materialize_text_shape_frontier(
                    frontier,
                    cap=shared_cap,
                    cap_selection=report.cap_selection,
                )
                if final_plan.report.action == "eager":
                    raise RuntimeError(final_plan.report.reason)
        except Exception as exc:
            final_error = exc
        final_failed_any = self._distributed_any_flag(final_error is not None)
        if not final_failed_any:
            if keep_local:
                return shape_plan, report, True
            return final_plan, final_plan.report, True
        if strict_mode:
            error = RuntimeError(
                "Unsloth: strict mx.compile finite text shared-cap "
                "materialization failed on at least one DDP rank."
            )
            if final_error is not None:
                raise error from final_error
            raise error
        failure_cap = (
            shared_cap
            if 1 <= shared_cap <= AUTOMATIC_TEXT_COMPILE_CEILING
            else AUTOMATIC_TEXT_COMPILE_CEILING
        )
        return None, replace(
            report,
            action="eager",
            reason=(
                "shared_cap_materialization_failed"
                if final_error is not None else "peer_planner_failure"
            ),
            cap=failure_cap,
            effective_cap=failure_cap,
            planned_signatures=None,
            planned_endpoints=(),
            padding_tokens=0,
            cap_selection="not_applicable",
            padding_work_fraction=0.0,
            max_width_stretch=1.0,
            budget_satisfied=False,
        ), False

    def _distributed_status_mask(self, mask):
        """All-sum a small integer status code across ranks."""
        local = mx.array(int(mask), dtype=mx.int32)
        total = self._distributed_all_sum(local, stream=mx.cpu)
        mx.eval(total)
        return int(total.item())

    def _distributed_max_int(self, value):
        """All-max a bounded integer preflight value across ranks."""
        local = mx.array(int(value), dtype=mx.int32)
        maximum = self._distributed_all_max(local, stream=mx.cpu)
        mx.eval(maximum)
        return int(maximum.item())

    def _raise_distributed_failure_from_any(self, failed_any, context, exc=None):
        """Abort this rank after a rank-wide failure consensus."""
        if not failed_any:
            return
        if exc is not None and not isinstance(exc, Exception):
            # Re-raise interrupts unwrapped so a reused trainer does not inherit stop requests.
            raise exc
        self.stop_requested = True
        if exc is not None:
            raise RuntimeError(
                f"Unsloth MLX DDP: rank {self.distributed_rank} failed during "
                f"{context}: {exc}"
            ) from exc
        raise RuntimeError(
            f"Unsloth MLX DDP: a peer rank failed during {context}; "
            "aborting all ranks."
        )

    def _raise_distributed_failure(self, failed, context, exc=None):
        """Abort all ranks if any rank failed before the next collective section."""
        self._raise_distributed_failure_from_any(
            self._distributed_any_flag(failed),
            context,
            exc,
        )

    def _admit_stream_batch(self, registry, batch_data, compile_scope,
                            grad_accum, microstep, world_size):
        """Returns True to go eager for the run, or "eager_batch" for this batch only; one all-max per fetch (2 failed >
        1 trip > 0), even for batch_data=None, keeps ranks switching together, since a lone eager rank cannot replay
        the step's RNG."""
        key = None
        uncertifiable = False
        error = None
        try:
            if batch_data is not None:
                key = _stream_batch_signature(
                    batch_data,
                    phase_for_microstep(compile_scope, grad_accum, microstep),
                    _stream_execution_key(),
                )
                if isinstance(key, tuple) and key and key[0] is None:
                    registry.uncertified_family = repr(key[1])
                    key = None
                uncertifiable = key is None
        except BaseException as exc:
            error = exc
        signal = 2 if error is not None else (
            1 if key is not None and registry.would_trip(key) else 0
        )
        if world_size > 1:
            signal = self._distributed_max_int(signal)
            if signal >= 2:
                self._raise_distributed_failure_from_any(
                    True, "admitting a streaming batch shape", error,
                )
        elif error is not None:
            raise error
        if signal == 1:
            return True
        if key is not None:
            registry.record(key)
        elif uncertifiable:
            registry.uncertified += 1
            return "eager_batch"
        return False

    def _distributed_sum_gradient_tree(self, grad):
        """All-sum a gradient tree while preserving MLX's grouped all-reduce."""
        world = self._ensure_distributed()
        if world is None or self._distributed_world_size <= 1:
            return grad
        averaged = nn.average_gradients(grad, group=world)
        return tree_map(
            lambda value: value * mx.array(
                self._distributed_world_size, dtype=value.dtype,
            ),
            averaged,
        )

    def _distributed_should_stop(self):
        """Synchronize stop requests so all ranks leave loops together."""
        should_stop = self._distributed_any_flag(self.stop_requested)
        if should_stop:
            self.stop_requested = True
        return should_stop

    def _distributed_sync_control_actions(self):
        """OR log/eval/save flags across ranks: a flag set on a subset would deadlock peers."""
        world = self._ensure_distributed()
        if world is None or self._distributed_world_size <= 1:
            return
        base = self._distributed_world_size + 1
        code = (
            int(bool(self.control.should_log))
            + base * int(bool(self.control.should_evaluate))
            + base * base * int(bool(self.control.should_save))
        )
        total = self._distributed_status_mask(code)
        self.control.should_log = (total % base) > 0
        self.control.should_evaluate = ((total // base) % base) > 0
        self.control.should_save = ((total // (base * base)) % base) > 0

    def _distributed_eval_status(self, failed=False):
        """Synchronize eval stop/failure state with one rank-wide collective."""
        status_base = self.distributed_world_size + 1
        status = self._distributed_status_mask(
            int(bool(self.stop_requested)) + status_base * int(bool(failed))
        )
        should_stop = (status % status_base) > 0
        failed_any = (status // status_base) > 0
        if should_stop:
            self.stop_requested = True
        return should_stop, failed_any

    def _validate_distributed_resume_checkpoint(self, resume_path):
        """Ensure DDP ranks agree on a complete resume checkpoint."""
        world = self._ensure_distributed()
        if world is None or self._distributed_world_size <= 1:
            return resume_path

        local_resume = mx.array(int(bool(resume_path)), dtype=mx.int32)
        resume_count = self._distributed_all_sum(local_resume, stream=mx.cpu)
        mx.eval(resume_count)
        if int(resume_count.item()) == 0:
            return None
        if int(resume_count.item()) != self._distributed_world_size:
            raise RuntimeError(
                "Unsloth MLX DDP: all ranks must either resume from the same "
                "checkpoint or all start fresh."
            )

        path = Path(resume_path).expanduser().resolve(strict=False)
        digest = int.from_bytes(
            hashlib.blake2b(str(path).encode("utf-8"), digest_size=7).digest(),
            "little",
        )
        digests = self._distributed_rank_vector(digest, as_int=True)
        required = (
            "adapters.safetensors",
            "optimizer_state.safetensors",
            "trainer_state.json",
        )
        missing = sum(
            0 if (path / filename).is_file() else 1
            for filename in required
        )
        missing_total = self._distributed_all_sum(
            mx.array(missing, dtype=mx.int32), stream=mx.cpu,
        )
        mx.eval(missing_total)
        if any(int(item) != digest for item in digests):
            raise RuntimeError(
                "Unsloth MLX DDP: all ranks must use the same "
                "resume_from_checkpoint path."
            )
        if int(missing_total.item()) > 0:
            # All ranks enter together (missing_total all-reduced), so raising strands no peer.
            if (path / "adapters.safetensors").is_file():
                _require_complete_resume_checkpoint(str(path))
            raise RuntimeError(
                "Unsloth MLX DDP: resume checkpoint is incomplete or not "
                "visible on every rank. Expected adapters.safetensors, "
                "optimizer_state.safetensors, and trainer_state.json."
            )
        return str(path)

    def add_step_callback(self, fn):
        """Callback fn(step, total_steps, loss, lr, tokens_sec, peak_gb, elapsed, num_tokens, grad_norm=None) runs after
        each logged step; grad_norm is fp32 pre-clip, a float when global-norm clipping is active or
        report_grad_norm=True, else None."""
        self._step_callbacks.append(fn)

    def add_eval_callback(self, fn):
        """Callback fn(step, eval_loss, perplexity) runs after each evaluation; perplexity is None for a preference
        objective, which reports no token-level likelihood to exponentiate."""
        self._eval_callbacks.append(fn)

    def add_callback(self, callback):
        """Add a Hugging Face TrainerCallback class or instance."""
        self.callback_handler.add_callback(callback)
        self._ensure_callback_args_compat()

    def remove_callback(self, callback):
        """Remove a Hugging Face TrainerCallback class or instance."""
        self.callback_handler.remove_callback(callback)

    def pop_callback(self, callback):
        """Remove and return a Hugging Face TrainerCallback class or instance."""
        return self.callback_handler.pop_callback(callback)

    def _suppress_torch_only_final_artifacts(self):
        """Wandb and DVCLive on_train_end build a Torch Trainer that raises AttributeError here (full_determinism on
        5.x, batch_eval_metrics on 4.57.x), skipping DVCLive's live.end(); adapters are already saved and
        per-checkpoint artifacts are untouched; returns (callback, previous_mode) pairs."""
        suppressed = []
        for callback in getattr(self.callback_handler, "callbacks", ()):
            # Match the MRO, not just the concrete class: subclassing an integration callback to customise logging still inherits the same on_train_end.
            names = {base.__name__ for base in type(callback).__mro__}
            mode = getattr(callback, "_log_model", None)
            if "WandbCallback" in names:
                if mode is None or not getattr(mode, "is_enabled", False):
                    continue
                try:
                    # WandbLogModel is a str Enum, so the false member is reachable from the instance without importing transformers.
                    disabled = type(mode)("false")
                except Exception:
                    continue
                if getattr(disabled, "is_enabled", True):
                    continue
            elif "DVCLiveCallback" in names:
                # Mirror upstream's identity test, so the 'all' value keeps logging its per-checkpoint artifact (on_save, no Trainer) untouched.
                if mode is not True:
                    continue
                disabled = False
            else:
                continue
            callback._log_model = disabled
            suppressed.append((callback, mode))
        return suppressed

    def _restore_final_artifact_modes(self, suppressed):
        """Undo _suppress_torch_only_final_artifacts on the user's callbacks."""
        for callback, mode in suppressed:
            callback._log_model = mode

    def _suppress_torch_only_wandb_watch(self):
        """WANDB_WATCH gradients/parameters/all makes wandb.watch raise TypeError on mlx Modules;
        env var avoids a monkeypatch; returns prior value for _restore_wandb_watch or None."""
        previous = os.environ.get("WANDB_WATCH", "false")
        if previous not in ("all", "parameters", "gradients"):
            return None
        if not any(
            "WandbCallback" in {base.__name__ for base in type(callback).__mro__}
            for callback in getattr(self.callback_handler, "callbacks", ())
        ):
            return None
        os.environ["WANDB_WATCH"] = "false"
        return previous

    def _restore_wandb_watch(self, previous):
        """Undo _suppress_torch_only_wandb_watch."""
        if previous is not None:
            os.environ["WANDB_WATCH"] = previous

    def _ensure_callback_args_compat(self):
        """Populate TrainingArguments-style fields read by common callbacks."""
        args = self.args
        self._sync_synthesized_arg(
            "logging_strategy",
            "steps" if getattr(args, "logging_steps", 0) else "no",
        )
        self._sync_synthesized_arg(
            "eval_strategy", self._default_callback_eval_strategy(),
        )
        self._sync_synthesized_arg(
            "save_strategy",
            "steps" if getattr(args, "save_steps", 0) else "no",
        )
        if not hasattr(args, "logging_first_step"):
            args.logging_first_step = False
        if not hasattr(args, "eval_delay"):
            args.eval_delay = 0
        if not hasattr(args, "include_num_input_tokens_seen"):
            args.include_num_input_tokens_seen = False
        # Trackio/SwanLab read these in on_train_begin; a missing one aborts before step 1.
        if not hasattr(args, "project"):
            args.project = "huggingface"
        for _integration_arg in (
            "trackio_space_id", "trackio_bucket_id", "trackio_static_space_id",
            "hub_private_repo", "resume_from_checkpoint",
        ):
            if not hasattr(args, _integration_arg):
                setattr(args, _integration_arg, None)
        if getattr(args, "logging_dir", None) is None:
            args.logging_dir = os.path.join(args.output_dir, "runs")
        if getattr(args, "run_name", None) is None:
            args.run_name = args.output_dir

    def _sync_synthesized_arg(self, name, value):
        """Refresh a synthesized callback-compat arg each run: a stale eval_strategy="no" makes HF's
        EarlyStoppingCallback assert in on_train_begin; real fields and user overrides are never clobbered."""
        args = self.args
        synthesized = getattr(self, "_synthesized_callback_args", None)
        if synthesized is None:
            synthesized = self._synthesized_callback_args = {}
        current = getattr(args, name, None)
        if name in synthesized:
            # Someone changed our value by hand: theirs wins from now on.
            if current != synthesized[name]:
                del synthesized[name]
                return
        elif hasattr(args, name) and current is not None:
            return
        setattr(args, name, value)
        synthesized[name] = value

    def _default_callback_eval_strategy(self):
        """Return the MLX-derived eval strategy for callback compatibility."""
        return (
            "steps"
            if self.eval_dataset is not None and getattr(self.args, "eval_steps", 0)
            else "no"
        )

    def _static_cadence_enabled(self, name):
        """Mirrors HF's DefaultFlowCallback, which raises a step action only under STEPS: "no" and "epoch" must not add
        one; str-Enum values normalize; a missing field keeps the legacy interval-only cadence."""
        strategy = getattr(self.args, name, None)
        if strategy is None:
            return True
        strategy = getattr(strategy, "value", strategy)
        return str(strategy).lower() == "steps"

    def _static_eval_cadence_enabled(self):
        """Whether the loop's own eval_steps cadence applies."""
        return self._static_cadence_enabled("eval_strategy")

    def _static_log_cadence_enabled(self):
        """Whether the loop's own logging_steps cadence applies."""
        return self._static_cadence_enabled("logging_strategy")

    def _static_save_cadence_enabled(self):
        """Whether the loop's own save_steps cadence applies."""
        return self._static_cadence_enabled("save_strategy")

    def _best_save_strategy_enabled(self):
        """SaveStrategy.BEST (transformers >= 4.47) is never raised by DefaultFlowCallback; HF's Trainer core decides it
        right after the evaluation that produced the metric; a missing field is not best."""
        strategy = getattr(self.args, "save_strategy", None)
        if strategy is None:
            return False
        strategy = getattr(strategy, "value", strategy)
        return str(strategy).lower() == "best"

    def _epoch_cadence_enabled(self, name):
        """Mirror of _static_cadence_enabled for DefaultFlowCallback.on_epoch_end, which raises under
        IntervalStrategy/SaveStrategy.EPOCH; a missing field gains no epoch action and keeps the legacy interval
        cadence."""
        strategy = getattr(self.args, name, None)
        if strategy is None:
            return False
        strategy = getattr(strategy, "value", strategy)
        return str(strategy).lower() == "epoch"

    def _request_epoch_cadence_actions(self):
        """Raises the flags DefaultFlowCallback.on_epoch_end sets, just before it fires; deduped against an installed
        flow (one on_save and one eval_loss per boundary); repeats per on_epoch_end when an epoch is shorter than one
        accumulation window; DDP-safe as flags are OR-synced after."""
        if self._epoch_cadence_enabled("logging_strategy"):
            self.control.should_log = True
        if self._epoch_cadence_enabled("eval_strategy"):
            # eval_delay checks state.epoch, set by caller first; None means no epoch length.
            epoch = getattr(self.state, "epoch", None)
            if epoch is None or self._eval_delay_satisfied(epoch):
                self.control.should_evaluate = True
        if self._epoch_cadence_enabled("save_strategy"):
            self.control.should_save = True

    def _request_step_cadence_actions(self):
        """Raises DefaultFlowCallback.on_step_end's non-interval flags before it fires; save/eval
        forced at state.max_steps, not the live budget; deduped vs an installed flow."""
        args = self.args
        current_step = int(getattr(self.state, "global_step", 0) or 0)
        # Deliberately not gated on logging_strategy: HF raises the first-step log before testing the strategy, so 'no' and 'epoch' log step 1 too.
        if current_step == 1 and getattr(args, "logging_first_step", False):
            self.control.should_log = True
        max_steps = int(getattr(self.state, "max_steps", 0) or 0)
        if max_steps <= 0 or current_step < max_steps:
            return
        # HF forces the final save from the strategy alone with no save_steps guard, so an interval that does not divide the budget still saves at the end.
        if self._static_save_cadence_enabled():
            self.control.should_save = True
        eval_steps = int(getattr(self.state, "eval_steps", 0) or 0)
        if (
            _default_flow_evaluates_final_step()
            # HF skips the forced eval when the interval already evaluated here; its modulo has no zero guard, so a 0
            # interval keeps meaning never rather than raising.
            and eval_steps > 0
            and current_step % eval_steps != 0
            and self._static_eval_cadence_enabled()
            and self._eval_delay_satisfied(current_step)
        ):
            self.control.should_evaluate = True

    def _eval_delay_satisfied(self, current_step):
        """Whether HF's eval_delay allows the step cadence to evaluate yet.

        DefaultFlowCallback gates its step-strategy evaluation on
        `args.eval_delay <= state.global_step`, so the static cadence honors
        the same bound. _ensure_callback_args_compat defaults the field to 0,
        and an unparseable value falls back to "no delay" so a bad override
        cannot disable evaluation outright.
        """
        try:
            delay = float(getattr(self.args, "eval_delay", 0) or 0)
        except (TypeError, ValueError):
            return True
        return delay <= float(current_step)

    def _callback_num_train_epochs(self, total_steps, batches):
        """Return the epoch total HF's TrainerState reports for this run.

        Epoch-count runs use num_train_epochs directly. A max_steps run
        derives the total from the dataloader length as HF does: reporting 0
        while the loop dispatches epoch events contradicts state.epoch and
        divides by zero downstream.

        The count is CEILED, like HF's `num_train_epochs =
        math.ceil(args.num_train_epochs)` (transformers
        set_initial_training_values) and like the step budget, which already
        ceils. Truncating it reported 1 for num_train_epochs=1.5 while
        state.epoch still climbed to 1.5, so a callback normalizing progress by
        this total read 150 percent.
        """
        epochs = max(0, math.ceil(float(
            getattr(self.args, "num_train_epochs", 0) or 0
        )))
        # HF derives the total from max_steps whenever it is set, ignoring
        # num_train_epochs, which a real TrainingArguments leaves positive.
        if epochs > 0 and int(getattr(self.args, "max_steps", 0) or 0) <= 0:
            return epochs
        total_steps = int(total_steps or 0)
        if total_steps <= 0:
            return epochs
        micro_per_epoch = self._callback_batches_per_epoch(batches)
        if not micro_per_epoch:
            # Streaming: no known boundaries, so the loop fires no epoch events.
            return epochs
        grad_accum = max(1, int(getattr(self.args, "gradient_accumulation_steps", 1) or 1))
        updates_per_epoch = max(1, math.ceil(micro_per_epoch / grad_accum))
        return max(1, math.ceil(total_steps / updates_per_epoch))

    def _init_callback_state(self, total_steps, resume_step, batches=None):
        """Initialize TrainerState for HF callback lifecycle events."""
        args = self.args
        # Expand HF's fractional (ratio-of-total-steps) intervals to absolute counts before storing, as TrainerState.compute_steps does.
        eval_steps = _resolve_interval_steps(
            getattr(args, "eval_steps", 0), total_steps,
        )
        # Real MLX rank gates HF callback I/O; single-node MLX makes local and world rank 0.
        is_main_process = self.is_main_process
        self.state = _MLXTrainerState(
            global_step=int(resume_step),
            # Epoch as in trainer_state.json; 0.0 on fresh runs (None breaks int(state.epoch)).
            epoch=getattr(self, "_resume_epoch", None) or 0.0,
            max_steps=int(total_steps),
            logging_steps=_resolve_interval_steps(
                getattr(args, "logging_steps", 0), total_steps,
            ),
            eval_steps=eval_steps,
            save_steps=_resolve_interval_steps(
                getattr(args, "save_steps", 0), total_steps,
            ),
            train_batch_size=int(getattr(args, "per_device_train_batch_size", 0) or 0),
            num_train_epochs=self._callback_num_train_epochs(total_steps, batches),
            num_input_tokens_seen=int(
                getattr(self, "_resume_num_input_tokens_seen", 0) or 0
            ),
            # Continue the checkpoint's log history on resume (HF restores the whole TrainerState from trainer_state.json); empty on a fresh run.
            log_history=list(getattr(self, "_resume_log_history", None) or []),
            is_local_process_zero=is_main_process,
            is_world_process_zero=is_main_process,
        )
        # Seed callback best_metric from its restored value, else from the native best, or
        # EarlyStoppingCallback sees a new best.
        _cb_best_metric = getattr(self, "_resume_callback_best_metric", None)
        _cb_best_step = getattr(self, "_resume_callback_best_step", None)
        self.state.best_metric = (
            self._best_metric if _cb_best_metric is None else _cb_best_metric
        )
        self.state.best_global_step = (
            self._best_step if _cb_best_step is None else _cb_best_step
        )
        if self._best_step is not None:
            self.state.best_model_checkpoint = f"{args.output_dir}/best"
        self.control = _MLXTrainerControl()

    def _sync_callback_stop(self):
        """Mirror TrainerControl stop requests into MLXTrainer's loop flag."""
        if getattr(self.control, "should_training_stop", False):
            self.stop_requested = True

    def _call_callback_log(self, logs):
        """Record and dispatch a Hugging Face on_log callback event."""
        if self.state.epoch is not None:
            logs["epoch"] = self.state.epoch
        output = dict(logs)
        output["step"] = self.state.global_step
        self.state.log_history.append(output)
        self.control.should_log = False
        self.control = self.callback_handler.call_event(
            "on_log",
            self.args, self.state, self.control, logs=logs,
        )

    def _call_callback_evaluate(self, metrics):
        """Dispatch a Hugging Face on_evaluate callback event."""
        self._call_callback_log(dict(metrics))
        self.control.should_evaluate = False
        self.control = self.callback_handler.call_event(
            "on_evaluate",
            self.args, self.state, self.control, metrics=metrics,
        )

    def _call_callback_save(self):
        """Dispatch a Hugging Face on_save callback event."""
        self.control.should_save = False
        self.control = self.callback_handler.call_event(
            "on_save",
            self.args, self.state, self.control,
        )

    def _callback_batches_per_epoch(self, batches):
        """Return the finite micro-batch count for one callback epoch."""
        if batches is None:
            return None
        total = len(batches)
        if total <= 0:
            return None
        # Epoch-count runs share this length with the step budget and the forced epoch-final update, so both read it from one place.
        epoch_microbatches = _mlx_epoch_microbatches(
            self.args,
            batches,
            includes_epochs=getattr(
                self, "_prepared_batches_include_epochs", False,
            ),
        )
        if epoch_microbatches:
            return epoch_microbatches
        if getattr(self, "_prepared_batches_include_epochs", False):
            epochs = int(getattr(self.args, "num_train_epochs", 0) or 0)
            if epochs > 0 and total % epochs == 0:
                return max(1, total // epochs)
            return total
        # With max_steps>0 batches is the whole cycled run, not one pass, so its length would fire epoch events once;
        # approximate the per-epoch count from dataset size and global batch (as HF len(dataloader)); callback-visible
        # only; floored at 1, not clamped above.
        if int(getattr(self.args, "max_steps", 0) or 0) > 0:
            # Use plan's one-pass count; dataset estimate misses rows batching drops/expands.
            plan_cycle = getattr(batches, "cycle_length", None)
            if plan_cycle:
                return max(1, int(plan_cycle))
            per_device = int(getattr(self.args, "per_device_train_batch_size", 0) or 0)
            world = int(getattr(self, "_distributed_world_size", 1) or 1)
            ds = getattr(self, "_mlx_train_dataset_for_batches", None)
            if ds is None:
                ds = self.train_dataset
            try:
                n_examples = len(ds)
            except TypeError:
                n_examples = 0
            if per_device > 0 and n_examples > 0:
                one_pass = math.ceil(n_examples / (per_device * max(1, world)))
                return max(1, one_pass)
        return total

    def _metric_for_best_model_name(self, metrics=None, require=False):
        """Return the HF-normalized metric_for_best_model key."""
        metric_name = getattr(self.args, "metric_for_best_model", None)
        if not metric_name:
            return None
        metric_name = str(metric_name)
        if not metric_name.startswith("eval_"):
            metric_name = f"eval_{metric_name}"
        if metrics is not None and metric_name not in metrics:
            if require:
                raise ValueError(
                    f"metric_for_best_model={metric_name!r} not in eval "
                    f"metrics; available: {sorted(metrics)}"
                )
            return None
        return metric_name

    def _export_callback_states(self):
        """Fills state.stateful_callbacks from callbacks with a working state() method, as HF does;
        TrainerControl is skipped, since a restored should_training_stop would end a resume"""
        exported = {}
        for cb in self.callback_handler.callbacks:
            state_fn = getattr(cb, "state", None)
            if not callable(state_fn):
                continue
            try:
                cb_state = state_fn()
            except NotImplementedError:
                continue  # ExportableState base, or a non-exporting callback
            if not isinstance(cb_state, dict):
                continue
            name = type(cb).__name__
            if name in exported:
                # HF stores duplicate callbacks of one class as a list, positionally matched back to the callbacks on restore.
                if not isinstance(exported[name], list):
                    exported[name] = [exported[name]]
                exported[name].append(cb_state)
            else:
                exported[name] = cb_state
        self.state.stateful_callbacks = exported
        return exported

    def _restore_callback_states(self, stateful_callbacks):
        """Seeds state.stateful_callbacks from a checkpoint; live callbacks are not rehydrated."""
        if isinstance(stateful_callbacks, dict) and stateful_callbacks:
            self.state.stateful_callbacks = dict(stateful_callbacks)

    def _update_callback_best_metric(self, metrics):
        """Updates TrainerState.best_metric after eval callbacks inspect the prior state; returns whether this eval is a
        new best, as in HF _determine_best_metric; no metric or NaN means not a new best."""
        metric_name = self._metric_for_best_model_name(metrics, require=False)
        if metric_name is None:
            return False
        value = metrics[metric_name]
        if value != value:
            return False
        greater = _resolve_greater_is_better(self.args)
        improved = (
            self.state.best_metric is None
            or (value > self.state.best_metric if greater else value < self.state.best_metric)
        )
        if improved:
            self.state.best_metric = value
            self.state.best_global_step = self.state.global_step
        return improved

    @staticmethod
    def _apply_compile_recommendations(args, decision):
        """Apply safe compile setting recommendations to the active args object."""

        applied = []
        if decision is None:
            return applied
        for rec in getattr(decision, "setting_recommendations", ()):
            if rec.setting == "gradient_checkpointing" and args.compile_auto_tune:
                if bool(getattr(args, "gradient_checkpointing", True)) is False:
                    args.gradient_checkpointing = bool(rec.recommended_value)
                    applied.append((rec.setting, rec.recommended_value, rec.reason))
        return applied

    @staticmethod
    def _peek_stream_carries_audio(batch_iter):
        """Peeks one batch and chains it back; streaming plans cannot be surveyed for audio."""
        if batch_iter is None:
            return False, batch_iter
        try:
            first = next(batch_iter)
        except StopIteration:
            # Exhausted, but still the run's to close: the source may hold a file or worker open past its last batch.
            return False, _PeekedBatchStream(batch_iter)
        payload = first[0] if isinstance(first, tuple) else first
        return (
            _vlm_batch_carries_audio(payload),
            _PeekedBatchStream(batch_iter, (first,)),
        )

    @staticmethod
    def _streamed_audio_leaves_the_compiled_path(batch_data, batches):
        """Streams peek one batch, so audio in later batches must be caught to drop to eager."""
        if isinstance(batches, FiniteVLMBatchPlan):
            return False
        payload = batch_data[0] if isinstance(batch_data, tuple) else batch_data
        return _vlm_batch_carries_audio(payload)

    @staticmethod
    def _ensure_lora_frozen(model):
        """Freeze stray trainable norm params under LoRA: adaptive optimizers NaN on 1D norm weights at init (second
        moment starts at 0); only norms are frozen, other non-LoRA params are left alone."""
        trainable = dict(tree_flatten(model.trainable_parameters()))
        if not trainable:
            return  # nothing trainable; stub models may lack model.parameters().
        adapter_tensors = collect_mlx_lora_adapter_tensors(model)
        has_lora = any(name in trainable for name in adapter_tensors)
        if not has_lora:
            return  # Not a LoRA model — don't touch

        # Only freeze accidentally-unfrozen norms; leave components the user explicitly unfroze (train_projector, train_vision) alone.
        _NORM_FRAGMENTS = (".norm.", "norm.weight", "norm.bias",
                           ".ln_", "ln_f.weight", "ln_f.bias")
        _INTENTIONAL_COMPONENTS = (
            "multi_modal_projector", "mm_projector", "connector", "aligner",
            "vision_tower", "vision_model", "vision_encoder",
        )
        adapter_keys = set(adapter_tensors)
        # A reloaded PEFT adapter's modules_to_save norms are a choice, not an accident.
        full_state = getattr(model, "_unsloth_full_state_modules", None) or {}
        saved = tuple(f"{path}." for path, origin in full_state.items() if origin == "modules_to_save")
        suspect = [
            k for k in trainable
            if k not in adapter_keys
            and not k.startswith(saved)
            and any(frag in k for frag in _NORM_FRAGMENTS)
            and not any(comp in k for comp in _INTENTIONAL_COMPONENTS)
        ]
        if not suspect:
            return  # No accidental norms — nothing to fix

        for key in suspect:
            parts = key.split(".")
            obj = model
            for p in parts[:-1]:
                try:
                    obj = obj[int(p)]
                except (ValueError, TypeError):
                    obj = getattr(obj, p)
            obj.freeze(keys=[parts[-1]], recurse=False)

        print(
            f"Unsloth: Froze {len(suspect)} accidentally trainable norm "
            f"parameters to prevent optimizer NaN."
        )

    def _resolve_warmup_steps(self, total_steps):
        get_warmup_steps = getattr(self.args, "get_warmup_steps", None)
        if callable(get_warmup_steps):
            return max(0, int(get_warmup_steps(total_steps)))

        warmup_steps = getattr(self.args, "warmup_steps", 0) or 0
        if isinstance(warmup_steps, numbers.Real) and 0 < warmup_steps < 1:
            # Ratio warmup multiplies in its own type; float(np.float32(0.1))*100 ceils to 11.
            warmup_steps = math.ceil(max(0, int(total_steps)) * warmup_steps)
        warmup_steps = int(warmup_steps)
        warmup_ratio = getattr(self.args, "warmup_ratio", 0.0)
        if warmup_ratio is None:
            return max(0, warmup_steps)
        try:
            warmup_ratio = float(warmup_ratio)
        except (TypeError, ValueError):
            return max(0, warmup_steps)
        if warmup_ratio == 0.0:
            return max(0, warmup_steps)

        default_warmup_steps = getattr(type(self.args), "warmup_steps", 5)
        steps_explicit = getattr(
            self.args,
            "_unsloth_mlx_warmup_steps_explicit",
            warmup_steps != default_warmup_steps,
        )
        # warmup_steps 0 defers to warmup_ratio, as in HF; only a positive count overrides it.
        if steps_explicit and warmup_steps > 0:
            return max(0, warmup_steps)

        resolved = math.ceil(max(0.0, warmup_ratio) * max(0, int(total_steps)))
        return min(max(0, int(total_steps)), max(0, resolved))

    def _build_schedule(self, total_steps):
        """Build LR schedule from config. Returns a callable or float."""
        lr = self.args.learning_rate
        warmup = self._resolve_warmup_steps(total_steps)
        requested_type = self.args.lr_scheduler_type
        requested_name = _canonical_mlx_scheduler_name(requested_type)
        sched_type = _normalize_mlx_scheduler_type(requested_type)

        sched_kwargs = _mlx_scheduler_kwargs(self.args)
        _validate_mlx_scheduler_kwargs(sched_type, sched_kwargs)

        def knob(hf_name, attr_name, default):
            """`lr_scheduler_kwargs` wins, then the MLX attribute, then HF's default."""
            value = sched_kwargs.get(hf_name)
            if value is None and attr_name is not None:
                value = getattr(self.args, attr_name, None)
            return default if value is None else value

        power = float(knob("power", "lr_scheduler_power", 1.0))
        warmup_lr_rate = sched_kwargs.get("warmup_lr_rate")
        if warmup_lr_rate is not None:
            warmup_lr_rate = float(warmup_lr_rate)
        num_cycles = float(
            knob(
                "num_cycles",
                "lr_scheduler_num_cycles",
                _HF_DEFAULT_NUM_CYCLES.get(sched_type, 0.5),
            )
        )

        # HF polynomial decays to lr_end=1e-7 (optimization.py:241), i.e. rate lr_end/lr.
        min_lr = sched_kwargs.get("min_lr")
        min_lr_rate_kwarg = sched_kwargs.get("min_lr_rate")
        if sched_type == "warmup_stable_decay" and min_lr_rate_kwarg is None:
            min_lr_rate_kwarg = sched_kwargs.get("min_lr_ratio")
        if min_lr is not None and min_lr_rate_kwarg is not None:
            raise ValueError(
                "Unsloth: only one of lr_scheduler_kwargs['min_lr'] or "
                "['min_lr_rate'] may be set."
            )
        if (
            requested_name in _MLX_SCHEDULERS_REQUIRING_MIN_LR
            and min_lr is None
            and min_lr_rate_kwarg is None
            and getattr(self.args, "lr_scheduler_min_lr_rate", None) is None
        ):
            raise ValueError(
                f"Unsloth: lr_scheduler_type={requested_name!r} requires one of "
                "lr_scheduler_kwargs['min_lr'] or ['min_lr_rate'] (or the "
                "lr_scheduler_min_lr_rate config attribute) to be set."
            )
        if sched_type == "polynomial":
            lr_end = float(knob("lr_end", None, 1e-7))
            if lr and lr_end >= float(lr):
                raise ValueError(
                    f"Unsloth: lr_scheduler_kwargs['lr_end'] ({lr_end}) must be "
                    f"smaller than learning_rate ({lr})."
                )
            default_min_lr_rate = (lr_end / float(lr)) if lr else 0.0
        else:
            default_min_lr_rate = 0.0
        if min_lr is not None:
            min_lr_rate = (float(min_lr) / float(lr)) if lr else 0.0
        else:
            min_lr_rate = float(
                knob("min_lr_rate", "lr_scheduler_min_lr_rate", default_min_lr_rate)
                if min_lr_rate_kwarg is None
                else min_lr_rate_kwarg
            )

        # WSD in HF's step space (get_wsd_schedule): never clamp the windows to max_steps.
        wsd_stable_steps = wsd_decay_steps = 0.0
        if sched_type == "warmup_stable_decay":
            num_decay_steps = sched_kwargs.get("num_decay_steps")
            num_stable_steps = sched_kwargs.get("num_stable_steps")
            if num_decay_steps is None:
                raise ValueError(
                    "Unsloth: lr_scheduler_type='warmup_stable_decay' requires "
                    "lr_scheduler_kwargs['num_decay_steps'], as in Hugging Face."
                )
            wsd_decay_steps = float(num_decay_steps)
            wsd_stable_steps = (
                float(num_stable_steps) if num_stable_steps is not None
                else float(total_steps - warmup) - wsd_decay_steps
            )

        # HF's get_constant_schedule ignores warmup; only constant_with_warmup ramps.
        if sched_type == "constant" or (sched_type == "constant_with_warmup" and warmup == 0):
            return lr

        # HF cosine_warmup_with_min_lr uses (step + 1): optimization.py:400-406.
        step_offset = 1.0 if sched_type == "cosine_warmup_with_min_lr" else 0.0

        # Plain Python like HF's lambdas: an mx graph cost 20-40 dispatches per step, in float32.
        decay_span = max(total_steps - warmup, 1)
        timescale = shift = None
        if sched_type == "inverse_sqrt":
            # HF get_inverse_sqrt_schedule: timescale defaults to warmup, or 10_000 if 0.
            timescale = max(float(knob("timescale", None, warmup if warmup > 0 else 10000)), 1e-8)
            shift = timescale - warmup

        def factor(step):
            if step < warmup:
                if warmup_lr_rate is not None:
                    warm = warmup_lr_rate + (1.0 - warmup_lr_rate) * step / max(warmup - 1, 1)
                else:
                    warm = (step + step_offset) / max(warmup, 1)
                if sched_type == "warmup_stable_decay":
                    # HF get_wsd_schedule offsets the warmup ramp by min_lr_rate.
                    warm = warm * (1.0 - min_lr_rate) + min_lr_rate
                return warm
            progress = (step - warmup + step_offset) / decay_span
            if sched_type in ("cosine", "cosine_warmup_with_min_lr"):
                decay = 0.5 * (1.0 + math.cos(math.pi * num_cycles * 2.0 * progress))
            elif sched_type == "cosine_with_restarts":
                # HF returns 0 at progress 1 (optimization.py:181); a ragged last epoch reaches it.
                if progress >= 1.0:
                    decay = 0.0
                else:
                    cycle = num_cycles * progress
                    decay = 0.5 * (1.0 + math.cos(math.pi * (cycle - math.floor(cycle))))
            elif sched_type == "linear":
                decay = 1.0 - progress
            elif sched_type == "polynomial":
                decay = max(1.0 - progress, 0.0) ** power
            elif sched_type == "inverse_sqrt":
                decay = 1.0 / math.sqrt(max((step + shift) / timescale, 1e-8))
            elif sched_type == "warmup_stable_decay":
                # HF _get_wsd_scheduler_lambda: floor flat past the window, never re-enter the cosine.
                decay_start = warmup + wsd_stable_steps
                if step < decay_start:
                    decay = 1.0
                elif step < decay_start + wsd_decay_steps:
                    local = (step - decay_start) / max(1.0, wsd_decay_steps)
                    decay = 0.5 * (1.0 + math.cos(math.pi * num_cycles * 2.0 * local))
                else:
                    decay = 0.0
            else:  # constant / constant_with_warmup
                decay = 1.0
            return max(decay, 0.0) * (1.0 - min_lr_rate) + min_lr_rate

        def schedule(step):
            if not isinstance(step, (int, float)):
                step = step.item()
            return mx.array(lr * factor(float(step)), dtype=mx.float32)

        return schedule

    @staticmethod
    def _schedule_value(schedule, step):
        if callable(schedule):
            return schedule(int(step))
        return schedule

    def _set_optimizer_lr_for_step(self, optimizer, step):
        schedule = getattr(self, "_lr_schedule", None)
        if schedule is None:
            return
        optimizer.learning_rate = self._schedule_value(schedule, step)

    def _build_optimizer(self, total_steps):
        """MLX AdamW has no param groups: built-in decay is off; decay here skips bias/norm."""
        schedule = self._build_schedule(total_steps)
        initial_lr = self._schedule_value(schedule, 0)
        self._lr_schedule = schedule if callable(schedule) else None
        wd = self.args.weight_decay
        self._manual_weight_decay = 0.0
        self._coupled_weight_decay = 0.0
        opt_name = _normalize_mlx_optimizer_name(self.args.optim)
        if opt_name == "adafactor":
            unsupported = self._adafactor_unsupported_parameters(self.model)
            if unsupported:
                preview = ", ".join(
                    f"{name}{shape}" for name, shape in unsupported[:3]
                )
                if len(unsupported) > 3:
                    preview += f", +{len(unsupported) - 3} more"
                print(
                    "Unsloth: Adafactor does not support rank>2 trainable "
                    "parameters in MLX; using AdamW instead "
                    f"({preview})."
                )
                opt_name = "adamw"

        # Taken after the Adafactor->AdamW fallback so it carries betas/eps; non-Adam optimizers ignore them like HF, except Lion (trainer_optimizer.py).
        adam_kwargs = {}
        adam_beta1 = getattr(self.args, "adam_beta1", None)
        adam_beta2 = getattr(self.args, "adam_beta2", None)
        if opt_name in _MLX_ADAM_FAMILY_OPTIMIZERS:
            adam_epsilon = getattr(self.args, "adam_epsilon", None)
            if adam_beta1 is not None or adam_beta2 is not None:
                adam_kwargs["betas"] = (
                    float(0.9 if adam_beta1 is None else adam_beta1),
                    float(0.999 if adam_beta2 is None else adam_beta2),
                )
            if adam_epsilon is not None:
                adam_kwargs["eps"] = _resolve_adam_epsilon(adam_epsilon)

        if opt_name == "adafactor":
            self._manual_weight_decay = float(wd or 0.0)
            optimizer = optim.Adafactor(
                learning_rate=initial_lr,
                relative_step=False,
                scale_parameter=False,
                weight_decay=0.0,
            )
        elif opt_name == "adamw":
            # Match HF/PyTorch AdamW semantics; MLX defaults bias_correction to False, which makes early warmup updates much larger.
            self._manual_weight_decay = float(wd or 0.0)
            optimizer = optim.AdamW(
                learning_rate=initial_lr,
                weight_decay=0.0,
                bias_correction=True,
                **adam_kwargs,
            )
        elif opt_name == "adam":
            # torch Adam's weight_decay is coupled L2; MLX Adam has none.
            self._coupled_weight_decay = float(wd or 0.0)
            optimizer = optim.Adam(
                learning_rate=initial_lr,
                bias_correction=True,
                **adam_kwargs,
            )
        elif opt_name in ("adamw_8bit", "adam_8bit"):
            # Announce once per process, main process only: _build_optimizer runs per run and per rank, and this is the default optim in every example.
            from .optimizers_quantized import (
                QuantizedMomentAdam,
                QuantizedMomentAdamW,
                announce_quantized_optimizer,
            )
            announce_quantized_optimizer(opt_name, enabled=self.is_main_process)
            if opt_name == "adamw_8bit":
                self._manual_weight_decay = float(wd or 0.0)
                optimizer = QuantizedMomentAdamW(
                    learning_rate=initial_lr,
                    weight_decay=0.0,
                    bias_correction=True,
                    **adam_kwargs,
                )
            else:
                self._coupled_weight_decay = float(wd or 0.0)
                optimizer = QuantizedMomentAdam(
                    learning_rate=initial_lr,
                    bias_correction=True,
                    **adam_kwargs,
                )
        elif opt_name == "sgd":
            # SGD couples decay into the grad; applied here so bias/norm exemptions match HF.
            self._coupled_weight_decay = float(wd or 0.0)
            optimizer = optim.SGD(learning_rate=initial_lr, weight_decay=0.0)
        elif opt_name == "muon":
            self._manual_weight_decay = float(wd or 0.0)
            optimizer = _PerExpertMuon(learning_rate=initial_lr, weight_decay=0.0)
        elif opt_name == "lion":
            self._manual_weight_decay = float(wd or 0.0)
            # Unset betas keep MLX's Lion default (0.9, 0.99).
            lion_kwargs = {}
            if adam_beta1 is not None or adam_beta2 is not None:
                lion_kwargs["betas"] = (
                    float(0.9 if adam_beta1 is None else adam_beta1),
                    float(0.99 if adam_beta2 is None else adam_beta2),
                )
            optimizer = optim.Lion(
                learning_rate=initial_lr, weight_decay=0.0, **lion_kwargs,
            )
        elif opt_name == "rmsprop":
            # Coupled L2 decay (grad += wd * param), matching torch.
            extra = _hf_optim_args(
                self.args, ("alpha", "eps"), {"momentum": 0.0, "centered": False}
            )
            self._coupled_weight_decay = float(wd or 0.0)
            optimizer = optim.RMSprop(learning_rate=initial_lr, **extra)
        elif opt_name == "adamax":
            self._coupled_weight_decay = float(wd or 0.0)
            optimizer = _BiasCorrectedAdamax(
                learning_rate=initial_lr, **adam_kwargs
            )
        elif opt_name == "adagrad":
            extra = _hf_optim_args(self.args, ("eps",), {"lr_decay": 0.0})
            self._coupled_weight_decay = float(wd or 0.0)
            # HF Trainer passes no eps, so torch's 1e-10 (not MLX's 1e-8); step stays <= lr.
            optimizer = optim.Adagrad(
                learning_rate=initial_lr, eps=extra.get("eps", 1e-10)
            )
        elif opt_name == "adadelta":
            self._coupled_weight_decay = float(wd or 0.0)
            optimizer = optim.AdaDelta(learning_rate=initial_lr)
        self._resolved_optimizer_name = opt_name
        return _donate_optimizer_state(optimizer)

    @staticmethod
    def _should_apply_weight_decay(name, parameter=None):
        """HF-style AdamW decay filter: decay weights, skip bias and norms."""
        parts = [part.lower() for part in str(name).split(".") if part]
        leaf = parts[-1] if parts else str(name).lower()
        if leaf == "bias":
            return False
        # Cover RMSNorm/LayerNorm via "norm" + GPT-2 style ln_1/ln_2/ln_f.
        if any(_part_is_norm(part) for part in parts):
            return False
        return True

    @staticmethod
    def _is_norm_parameter_name(name):
        return any(
            _part_is_norm(part.lower())
            for part in str(name).split(".")
            if part
        )

    @staticmethod
    def _is_lora_parameter_name(name):
        return any(
            "lora" in part.lower()
            for part in str(name).split(".")
            if part
        )

    def _apply_manual_weight_decay(self, model, optimizer, grad):
        """Decoupled decay on trainable non-bias/non-norm leaves; AdamW, Adafactor, Muon and Lion are built with
        weight_decay=0.0 so this owns the decay, as HF's param_groups do; SGD and Adam use coupled decay."""
        wd = float(getattr(self, "_manual_weight_decay", 0.0) or 0.0)
        if wd <= 0:
            return

        flat_grad = dict(tree_flatten(grad))
        decayed = []
        for name, parameter in tree_flatten(model.trainable_parameters()):
            if name not in flat_grad:
                continue
            if not self._should_apply_weight_decay(name, parameter):
                continue
            if not mx.issubdtype(parameter.dtype, mx.floating):
                continue
            lr_value = optimizer.learning_rate
            if hasattr(lr_value, "astype"):
                lr = lr_value.astype(mx.float32)
            else:
                lr = mx.array(lr_value, dtype=mx.float32)
            scale = mx.array(1.0, dtype=mx.float32) - lr * mx.array(wd, dtype=mx.float32)
            gate = getattr(optimizer, "_unsloth_update_gate", None)
            if gate is not None:
                scale = mx.where(gate, scale, mx.array(1.0, dtype=mx.float32))
            decayed.append((name, (parameter.astype(mx.float32) * scale).astype(parameter.dtype)))
        if decayed:
            model.update(tree_unflatten(decayed))

    def _apply_coupled_weight_decay(self, model, grad):
        """Adds weight_decay*param to grad before momentum; keeps HF's bias/norm exemption."""
        wd = float(getattr(self, "_coupled_weight_decay", 0.0) or 0.0)
        if wd <= 0:
            return grad

        params = dict(tree_flatten(model.trainable_parameters()))
        wd_arr = mx.array(wd, dtype=mx.float32)
        updated = []
        changed = False
        for name, value in tree_flatten(grad):
            parameter = params.get(name)
            if (
                parameter is not None
                and self._should_apply_weight_decay(name, parameter)
                and mx.issubdtype(parameter.dtype, mx.floating)
            ):
                decayed = value + (parameter.astype(value.dtype) * wd_arr.astype(value.dtype))
                updated.append((name, decayed))
                changed = True
            else:
                updated.append((name, value))
        if not changed:
            return grad
        return tree_unflatten(updated)

    @staticmethod
    def _adafactor_unsupported_parameters(model):
        """Trainable params MLX Adafactor cannot update safely: it treats ndim >= 2 as factored, correct only for 2-D,
        so rank-3/4 tensors (patch embeddings, convs, some projectors) fail or broadcast wrong."""
        unsupported = []
        try:
            trainable = tree_flatten(model.trainable_parameters())
        except Exception:
            return unsupported

        for name, value in trainable:
            ndim = getattr(value, "ndim", None)
            if ndim is not None and ndim > 2:
                unsupported.append((name, tuple(getattr(value, "shape", ()))))
        return unsupported

    def _fire_prediction_step(self):
        """Fires HF on_prediction_step per eval batch for ProgressCallback; no-op without a handler
        or for __len__-less views, so evaluation never depends on the callback bridge."""
        handler = getattr(self, "callback_handler", None)
        if handler is None:
            return
        self.control = handler.call_event(
            "on_prediction_step", self.args, self.state, self.control,
        )

    def _close_split_prediction_bars(self):
        """Closes ProgressCallback's prediction bar at each eval split, since MLX reports all splits as one evaluation
        and the bar would count past its total; no-op for ranks or callbacks without a bar."""
        for callback in getattr(
            getattr(self, "callback_handler", None), "callbacks", ()
        ) or ():
            bar = getattr(callback, "prediction_bar", None)
            if bar is None:
                continue
            close = getattr(bar, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass  # a display failure must not abort the evaluation
            try:
                callback.prediction_bar = None
            except AttributeError:
                pass  # read-only attribute; the close above already ended it

    def _evaluate_batch_totals(self, eval_batches, loss_fn, is_vlm=False):
        """Accumulate weighted loss totals for one flat eval batch stream.

        Returns ``(all_losses, ntokens, stats)``; ``stats`` is None unless the
        loss function also reports per-batch metric sums.
        """
        compaction = getattr(loss_fn, "_unsloth_cce_compaction", False)
        compact_batches = (
            compaction and not is_vlm
            and isinstance(eval_batches, _FINITE_BATCH_PLAN_TYPES)
        )
        # Evaluation runs eager, so compacted VLM shapes cost no compiled
        # variants and the eager batch lists qualify as well as plans.
        compact_vlm = compaction and is_vlm
        small_capacity_limit = getattr(loss_fn, "_unsloth_cce_small_capacity_limit", 0)
        if compact_batches:
            if isinstance(eval_batches, FinitePreferenceBatchPlan):
                eval_batches.configure_cce_compaction(kind=loss_fn._unsloth_cce_kind)
            else:
                eval_batches.configure_cce_compaction()
        all_losses = mx.array(0.0)
        ntokens = mx.array(0)
        metric_names = getattr(loss_fn, "_unsloth_preference_metrics", None)
        # Opt-in by attribute: CCE, preference and user loss fns take no kwarg.
        score_kwargs = {}
        if metric_names:
            stats = mx.zeros((getattr(
                loss_fn, "_unsloth_preference_stats_width", len(metric_names),
            ),))
        elif getattr(loss_fn, "_unsloth_token_accuracy", False):
            score_kwargs = {"return_correct": True}
            stats = mx.zeros((1,))
        else:
            stats = None
        # A stop requested before evaluation must abort before the first pull:
        # an unsized source's next row can block, so cancellation could
        # otherwise never take effect. Rank-synchronized so peers return
        # together instead of diverging at the in-loop status collective.
        should_stop, _ = self._distributed_eval_status()
        if should_stop:
            return all_losses, ntokens, stats
        iterator = iter(eval_batches)
        batch_index = 0

        while True:
            failed = False
            error = None
            try:
                batch_data = next(iterator)
            except StopIteration:
                break
            except BaseException as exc:
                # Interrupts included: every rank must reach the eval status
                # collective below or the survivors hang in it.
                failed = True
                error = exc

            if not failed and not self.stop_requested:
                try:
                    if compact_batches:
                        batch_data = eval_batches.prepare_cce_batch(batch_index, batch_data)
                    elif compact_vlm and isinstance(batch_data, dict):
                        batch_data = _compact_vlm_cce_batch(
                            batch_data, small_capacity_limit,
                        ) or batch_data
                    if is_vlm:
                        scored = loss_fn(self.model, batch_data, **score_kwargs)
                    else:
                        scored = loss_fn(self.model, *batch_data, **score_kwargs)
                    loss, ntoks = scored[0], scored[1]
                    # Zero-token eval batches (distributed_pad_mode="empty" padding
                    # rows) make loss NaN; mask them so NaN * 0 does not poison the
                    # distributed all-sum. mx.where never selects the NaN branch.
                    all_losses += mx.where(ntoks > 0, loss * ntoks, 0.0)
                    ntokens += ntoks
                    if stats is None:
                        mx.eval(all_losses, ntokens)
                    else:
                        stats = stats + scored[2]
                        mx.eval(all_losses, ntokens, stats)
                    # HF dispatches on_prediction_step after each evaluation
                    # batch is folded into the running totals. Raised inside
                    # this try on purpose: a callback that fails on one rank
                    # then joins the same _distributed_eval_status consensus as
                    # a failed batch, so the peers abort together instead of
                    # hanging at the next collective.
                    self._fire_prediction_step()
                except BaseException as exc:
                    failed = True
                    error = exc

            batch_index += 1

            should_stop, failed_any = self._distributed_eval_status(failed)
            self._raise_distributed_failure_from_any(
                failed_any,
                "evaluation",
                error,
            )
            if should_stop:
                break

        return all_losses, ntokens, stats

    def _create_text_eval_batches(
        self,
        eval_dataset,
        eval_batch_size,
        completion_only_loss,
        assistant_only_loss,
    ):
        """Build eager or one-pass lazy text evaluation batches."""
        args = self.args
        config = getattr(self.model, "_config", {})
        model_type = config.get("model_type") if isinstance(config, dict) else None
        eval_tokenizer = getattr(
            self, "_mlx_response_mask_tokenizer", self.tokenizer,
        )
        common = dict(
            dataset=eval_dataset,
            tokenizer=eval_tokenizer,
            batch_size=eval_batch_size,
            max_seq_length=args.max_seq_length,
            seed=args.seed,
            dataset_text_field=args.dataset_text_field,
            formatting_func=self.formatting_func,
            chat_template=getattr(args, "chat_template", None),
            model_name=getattr(self.model, "_hf_repo", None),
            model_type=model_type,
            append_eos=bool(getattr(args, "append_eos", True)),
            completion_only_loss=completion_only_loss,
            assistant_only_loss=assistant_only_loss,
        )
        if args.streaming and _is_mlx_lazy_text_source(eval_dataset):
            max_batches = getattr(args, "max_eval_batches", None)
            if max_batches is not None:
                # Reject rather than truncate: silent coercion would change how much eval data is scored.
                coerced = None
                if not isinstance(max_batches, bool):
                    try:
                        coerced = int(max_batches)
                    except (TypeError, ValueError):
                        coerced = None
                if coerced is None or coerced != max_batches or coerced <= 0:
                    raise ValueError(
                        "Unsloth MLX: max_eval_batches must be a positive "
                        "integer when provided."
                    )
                max_batches = coerced

            def _factory():
                return iterate_training_batches(
                    **common,
                    response_mask_fn=getattr(self, "_mlx_response_mask_fn", None),
                    dataset_order="sequential",
                    comm_group=self.distributed_world,
                    require_replayable=True,
                    repeat=False,
                    distributed_pad_mode="empty",
                )

            return _MLXLazyEvalBatchView(
                eval_dataset,
                _factory,
                max_batches=max_batches,
                comm_group=self.distributed_world,
            )
        batch_factory = _create_text_batch_plan if args.use_cce else create_batches
        return batch_factory(
            **common,
            comm_group=self.distributed_world,
            distributed_pad_mode="empty",
        )

    def _evaluate(self, eval_batches, loss_fn, is_vlm=False):
        """Returns (avg_loss, perplexity), perplexity None for a preference objective; each batch is weighted by the
        second value its loss_fn returns (supervised tokens, or scored pairs for preference)."""
        self.model.eval()
        # Restored on every path: a raise here would leave the model in eval mode for the rest of training, silently disabling dropout and NEFTune noise.
        try:
            metrics = {}
            # Set by the preference scorer, which has no perplexity to report.
            metric_names = getattr(loss_fn, "_unsloth_preference_metrics", None)

            def _record(prefix, losses, weights, stats, batches=None):
                """Write one scope's metrics and return its mean loss."""
                pop_metrics = getattr(batches, "pop_metrics", None)
                if pop_metrics is not None:
                    metrics.update(
                        (f"{prefix}{name}", value) for name, value in pop_metrics().items()
                    )
                total = weights.item()
                value = (losses / weights).item() if total > 0 else 0.0
                metrics[f"{prefix}loss"] = value
                if metric_names is None:
                    # exp(JSD) is not a perplexity.
                    if not getattr(loss_fn, "_unsloth_gkd", False):
                        metrics[f"{prefix}perplexity"] = math.exp(min(value, 100))
                    if stats is not None and total > 0:
                        metrics[f"{prefix}mean_token_accuracy"] = (
                            stats[0].item() / total
                        )
                elif total > 0:
                    for name, metric in _preference_report(
                        loss_fn, stats.tolist(),
                    ).items():
                        metrics[f"{prefix}{name}"] = metric
                return value

            if isinstance(eval_batches, dict):
                all_losses = mx.array(0.0)
                ntokens = mx.array(0)
                all_stats = None
                # Pass the consumed split, not the dict: its len misleads the progress total.
                handler = getattr(self, "callback_handler", None)
                outer_dataloader = getattr(handler, "eval_dataloader", None)
                try:
                    for split_index, (split_name, split_batches) in enumerate(
                        eval_batches.items()
                    ):
                        if handler is not None:
                            if split_index:
                                self._close_split_prediction_bars()
                            handler.eval_dataloader = split_batches
                        split_losses, split_tokens, split_stats = (
                            self._evaluate_batch_totals(
                                split_batches, loss_fn, is_vlm=is_vlm,
                            )
                        )
                        split_losses = self._distributed_all_sum(split_losses, stream=mx.cpu)
                        split_tokens = self._distributed_all_sum(split_tokens, stream=mx.cpu)
                        all_losses += split_losses
                        ntokens += split_tokens
                        if split_stats is not None:
                            split_stats = self._distributed_all_sum(
                                split_stats, stream=mx.cpu,
                            )
                            all_stats = (
                                split_stats if all_stats is None
                                else all_stats + split_stats
                            )
                            mx.eval(all_stats)
                        mx.eval(all_losses, ntokens)
                        _record(f"eval_{split_name}_", split_losses, split_tokens,
                                split_stats, split_batches)
                        if self._distributed_should_stop():
                            break
                finally:
                    if handler is not None:
                        handler.eval_dataloader = outer_dataloader
            else:
                all_losses, ntokens, all_stats = self._evaluate_batch_totals(
                    eval_batches, loss_fn, is_vlm=is_vlm,
                )
                all_losses = self._distributed_all_sum(all_losses, stream=mx.cpu)
                ntokens = self._distributed_all_sum(ntokens, stream=mx.cpu)
                if all_stats is not None:
                    all_stats = self._distributed_all_sum(all_stats, stream=mx.cpu)

        finally:
            self.model.train()
        avg_loss = _record("eval_", all_losses, ntokens, all_stats, eval_batches)
        self._last_eval_metrics = metrics
        return avg_loss, metrics.get("eval_perplexity")

    @staticmethod
    def _bytes_to_gb(value):
        """Convert a byte count to decimal GB for user-facing memory logs."""
        try:
            return float(value) / 1e9
        except Exception:
            return None

    def _configure_memory_limits(self):
        """Apply conservative Metal memory caps so failed runs exit cleanly.

        Defaults to ~85% of Apple's recommended working-set size to avoid
        paging/kernel-panic on large multimodal runs. Disable shortcuts:
          - args.disable_memory_limits=True  ─► skip every cap (memory, cache, wired)
          - args.memory_limit_gb <= 0        ─► skip memory_limit AND wired_limit
          - args.wired_limit_gb  <= 0        ─► skip wired_limit only
          - args.cache_limit_gb  <= 0        ─► skip cache_limit only
        """
        self._cache_floor = self._default_memory_limit = None
        if not mx.metal.is_available():
            return {}

        args = self.args
        if getattr(args, "disable_memory_limits", False):
            return {}

        info = mx.device_info()
        recommended_gb = self._bytes_to_gb(
            info.get("max_recommended_working_set_size")
        )
        if recommended_gb is None or recommended_gb <= 0:
            return {}

        configured = {}
        # Prior values are restored after training; the cap is process-global.
        self._prior_metal_limits = {}

        # memory_limit_gb: None → 85% of recommended; <= 0 → disable BOTH this
        # and the wired cap (wired default is min(recommended, memory_limit)).
        memory_limit_gb = getattr(args, "memory_limit_gb", None)
        memory_disabled = memory_limit_gb is not None and memory_limit_gb <= 0
        if memory_limit_gb is None:
            memory_limit_gb = recommended_gb * 0.85
            self._default_memory_limit = 1e9 * memory_limit_gb, 1e9 * recommended_gb, False
        elif memory_disabled:
            memory_limit_gb = None
        if memory_limit_gb is not None:
            prev = mx.set_memory_limit(int(memory_limit_gb * 1e9))
            self._prior_metal_limits["memory"] = prev
            configured["memory_limit_gb"] = float(memory_limit_gb)

        cache_limit_gb = getattr(args, "cache_limit_gb", None)
        if cache_limit_gb is not None and cache_limit_gb > 0:
            prev = mx.set_cache_limit(int(cache_limit_gb * 1e9))
            self._prior_metal_limits["cache"] = prev
            configured["cache_limit_gb"] = float(cache_limit_gb)
        elif cache_limit_gb is None:
            self._cache_floor = int(_CACHE_SHARE * (info.get("memory_size") or 0))

        wired_limit_gb = getattr(args, "wired_limit_gb", None)
        if wired_limit_gb is None:
            # Inherit "disabled" from memory_limit so memory_limit_gb=-1
            # disables wired too.
            if memory_disabled:
                wired_limit_gb = None
            else:
                wired_limit_gb = min(
                    recommended_gb,
                    configured.get("memory_limit_gb", recommended_gb),
                )
        elif wired_limit_gb <= 0:
            wired_limit_gb = None
        if wired_limit_gb is not None:
            prev = mx.set_wired_limit(int(wired_limit_gb * 1e9))
            self._prior_metal_limits["wired"] = prev
            configured["wired_limit_gb"] = float(wired_limit_gb)

        configured["recommended_working_set_gb"] = float(recommended_gb)
        return configured

    def _lift_memory_limit(self, needed, report=None):
        """Give a run that needs more than the default limit the limit from before it: over its limit MLX waits for the GPU
        after every operation and keeps no freed buffer."""
        if self._default_memory_limit is None:
            return
        limit, recommended, told = self._default_memory_limit
        if limit and needed > limit:
            mx.set_memory_limit(int(max(limit, self._prior_metal_limits["memory"])))
            limit = 0
        if needed > recommended and not told and report is not None:
            told = True
            report(_too_large_for_this_mac(self.model, needed, recommended))
        self._default_memory_limit = limit, recommended, told

    def _tables_on_disk(self, report):
        if self.distributed_world_size > 1:
            return contextlib.nullcontext()
        return tables_on_disk(self.model, report, generates=self.preference_kind == "grpo")

    def _limit_buffer_cache(self):
        """Keep no more freed buffers than one step uses. MLX keeps up to its memory limit, which batches of many
        lengths fill within a few steps, and macOS then compresses memory the run or other apps still need."""
        if not getattr(self, "_cache_floor", None):
            return
        limit = max(self._cache_floor, mx.get_peak_memory() - mx.get_active_memory())
        if limit > self._cache_limit:
            before = mx.set_cache_limit(limit)
            prior = self._prior_metal_limits.setdefault("cache", before)
            if prior < limit:  # a lower limit someone set stays
                mx.set_cache_limit(prior)
            self._cache_limit = limit

    def _restore_memory_limits(self):
        prior = getattr(self, "_prior_metal_limits", None)
        if not prior or not mx.metal.is_available():
            return
        try:
            if "memory" in prior and prior["memory"] is not None:
                mx.set_memory_limit(int(prior["memory"]))
            if "cache" in prior and prior["cache"] is not None:
                mx.set_cache_limit(int(prior["cache"]))
            if "wired" in prior and prior["wired"] is not None:
                mx.set_wired_limit(int(prior["wired"]))
        except Exception:
            pass
        self._prior_metal_limits = {}

    def _setup_report_to_callbacks(self):
        """Auto-register W&B / TensorBoard callbacks from report_to, using the same log keys as Unsloth worker.py so notebook and Unsloth runs chart identically."""
        raw = getattr(self.args, "report_to", "none")
        if not raw or raw == "none":
            return
        targets = raw if isinstance(raw, (list, tuple)) else [raw]
        targets = {str(t).lower() for t in targets}
        # "all" mirrors HF: enable every backend we support on MLX.
        if "all" in targets:
            targets |= {"wandb", "tensorboard"}
        unsupported = targets - {"wandb", "tensorboard", "all", "none"}
        if unsupported:
            print(f"Unsloth: report_to target(s) {sorted(unsupported)} are not "
                  f"supported on MLX; only 'wandb' and 'tensorboard' are logged.")

        wandb_run = None
        if "wandb" in targets:
            try:
                import wandb
                # run_name defaults to output_dir; leave wandb to name the run then.
                run_name = getattr(self.args, "run_name", None)
                if run_name == getattr(self.args, "output_dir", None):
                    run_name = None
                wandb_run = wandb.init(
                    project=os.environ.get("WANDB_PROJECT", "unsloth-mlx"),
                    name=run_name,
                    config={k: v for k, v in vars(self.args).items()
                            if not k.startswith("_")},
                )
            except Exception as e:
                print(f"Unsloth: wandb init failed: {e}")
                wandb_run = None

        tb_writer = None
        if "tensorboard" in targets:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError:
                try:
                    from tensorboardX import SummaryWriter
                except ImportError:
                    SummaryWriter = None
            if SummaryWriter is not None:
                try:
                    tb_writer = SummaryWriter(
                        log_dir=getattr(self.args, "logging_dir", None)
                        or os.path.join(self.args.output_dir, "runs"))
                except Exception as e:
                    print(f"Unsloth: tensorboard init failed: {e}")
                    tb_writer = None

        if wandb_run is None and tb_writer is None:
            return

        def _on_step(step, total_steps, loss, lr, tokens_sec, peak_gb,
                     elapsed, num_tokens, grad_norm=None):
            if wandb_run is not None:
                try:
                    wandb_run.log({
                        "train/loss": loss,
                        "train/learning_rate": lr,
                        "train/tokens_per_sec": tokens_sec,
                        "train/peak_gb": peak_gb,
                        "train/num_tokens": num_tokens,
                        **({"train/grad_norm": grad_norm} if grad_norm is not None else {}),
                    }, step=step)
                except Exception:
                    pass
            if tb_writer is not None:
                try:
                    tb_writer.add_scalar("train/loss", loss, step)
                    tb_writer.add_scalar("train/learning_rate", lr, step)
                    tb_writer.add_scalar("train/tokens_per_sec", tokens_sec, step)
                    tb_writer.add_scalar("train/peak_gb", peak_gb, step)
                    if grad_norm is not None:
                        tb_writer.add_scalar("train/grad_norm", grad_norm, step)
                except Exception:
                    pass

        def _on_eval(step, eval_loss, perplexity):
            # Report every eval_* metric as eval/*, not only the two this callback receives.
            reported = {
                f"eval/{name[len('eval_'):]}": value
                for name, value in (self._last_eval_metrics or {}).items()
                # These two come from the arguments, so each value has one source.
                if name not in ("eval_loss", "eval_perplexity")
                and name.startswith("eval_") and isinstance(value, (int, float))
            }
            reported["eval/loss"] = eval_loss
            if perplexity is not None:
                reported["eval/perplexity"] = perplexity
            if wandb_run is not None:
                try:
                    wandb_run.log(reported, step=step)
                except Exception:
                    pass
            if tb_writer is not None:
                try:
                    for name, value in reported.items():
                        tb_writer.add_scalar(name, value, step)
                except Exception:
                    pass

        self.add_step_callback(_on_step)
        self.add_eval_callback(_on_eval)
        self._report_to_handles = (wandb_run, tb_writer)
        self._report_to_callbacks = (_on_step, _on_eval)

    def _install_neftune(self):
        """NEFTune noise on input embeddings, no-op in eval; VLM wrappers found by text-only embed;
        __class__ reassignment keeps .weight for tied heads; __call__ resolves on subtype."""
        alpha = float(getattr(self.args, "neftune_noise_alpha", 0.0) or 0.0)
        # Reject non-finite alpha: nan slips past `alpha <= 0` and would poison every embedding with nan/inf noise from step 0.
        if not math.isfinite(alpha) or alpha <= 0:
            return
        if self._is_vlm:
            if _vlm_compares_embedding_values(self.model):
                print("Unsloth: NEFTune (neftune_noise_alpha) is not supported "
                      "for this VLM on MLX: its forward identifies merged "
                      "positions by comparing embedding values, which noise "
                      "redrawn per call would defeat; ignoring.")
                return
            emb = _probe_vlm_embedding_module(self.model)
            if emb is None:
                print("Unsloth: NEFTune could not identify this VLM's token "
                      "embedding; ignoring.")
                return
        else:
            try:
                tm = _get_text_model(self.model)
                backbone = getattr(tm, "model", tm)
                emb = backbone.embed_tokens
            except Exception as e:
                print(f"Unsloth: NEFTune could not locate embed_tokens ({e}); ignoring.")
                return
        if getattr(emb, "_unsloth_neftune_active", False):
            return

        _Base = type(emb)
        _alpha = alpha
        # Divides noise by the embed scale to match transformers; unreadable config skips it.
        try:
            _embed_scale = _neftune_embed_scale(self.model) or 1.0
        except Exception as e:
            print(f"Unsloth: NEFTune could not resolve the embedding scale ({e}); "
                  f"injecting uncorrected noise.")
            _embed_scale = 1.0

        class _NEFTuneEmbed(_Base):
            _unsloth_neftune_active = True
            _neftune_noise_enabled = True
            # Takes *args/**kwargs: VLM probe may return a module needing more args on images.
            def __call__(self, *args, **kwargs):
                out = _Base.__call__(self, *args, **kwargs)
                if (
                    getattr(self, "training", False)
                    and getattr(self, "_neftune_noise_enabled", True)
                ):
                    dim = out.shape[-1] * out.shape[-2]
                    scale = _alpha / (dim ** 0.5) / _embed_scale
                    noise = mx.random.uniform(
                        low=-1.0, high=1.0, shape=out.shape
                    ).astype(out.dtype) * scale
                    return out + noise
                return out

        # Base class __name__ so is_mlx_dora_module sees through; a bare _NEFTuneEmbed name silently
        # demotes embed_tokens DoRA to LoRA on save; quantization scan keys on isinstance.
        _NEFTuneEmbed.__name__ = _Base.__name__
        _NEFTuneEmbed.__qualname__ = getattr(_Base, "__qualname__", _Base.__name__)

        self._neftune_emb = emb
        self._neftune_base_cls = _Base
        emb.__class__ = _NEFTuneEmbed
        # Divides noise by the post-embedding scale; on gemma3/gemma3n/gemma4 the same alpha perturbs sqrt(hidden_size) times less than before this correction.
        if _embed_scale != 1.0:
            print(f"Unsloth: NEFTune enabled (noise_alpha={alpha}, noise divided by "
                  f"the post-embedding scale {_embed_scale:.4f} to match transformers).")
        else:
            print(f"Unsloth: NEFTune enabled (noise_alpha={alpha}).")

    def _remove_neftune(self):
        emb = getattr(self, "_neftune_emb", None)
        base = getattr(self, "_neftune_base_cls", None)
        if emb is not None and base is not None:
            try:
                emb.__class__ = base
            except Exception:
                pass
        self._neftune_emb = None
        self._neftune_base_cls = None

    def _close_active_batch_iterator(self):
        """Best-effort release of an iterator owned by the training run."""
        batch_iter = getattr(self, "_active_batch_iter", None)
        self._active_batch_iter = None
        # Every exit path closes the producer and persists a live orphan so the next run's gate sees it.
        control = getattr(self, "_mlx_prefetch_control", None)
        prefetcher = control.get("prefetcher") if control else None
        try:
            close = getattr(batch_iter, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    # Cleanup errors must not mask an in-flight training error or diverge ranks after a final collective; a propagating signal is still honored.
                    pass
            if prefetcher is not None:
                try:
                    prefetcher.close()
                except Exception:
                    pass
        finally:
            if prefetcher is not None:
                # orphaned=True is preset, so unclean close or interrupt still persists it.
                if prefetcher.orphaned:
                    self._mlx_prefetch_orphan = prefetcher
                if control is not None:
                    control["prefetcher"] = None


    def _quiesce_prefetcher_for_save(self, terminal=False):
        """Serializes shared preprocessing objects; terminal=True closes the producer for good, else
        an active one pauses to resume after save; live persisted orphans always refuse."""
        orphan = getattr(self, "_mlx_prefetch_orphan", None)
        if orphan is not None:
            if orphan.orphan_alive():
                raise RuntimeError(
                    "Unsloth MLX: a prefetch producer is still blocked inside "
                    "its source and shares this trainer's tokenizer; refusing "
                    "to serialize concurrently. Wait for the thread to "
                    "terminate, then call save_model() again."
                )
            # A terminated orphan's close() drains its queued device tensors before this save, rather than waiting on the reference drop.
            orphan.close()
            self._mlx_prefetch_orphan = None
        control = getattr(self, "_mlx_prefetch_control", None)
        prefetcher = control.get("prefetcher") if control else None
        if prefetcher is None:
            return None
        if not terminal:
            prefetcher.quiesce()
            return prefetcher
        # Gate on close()'s return, not a fresh orphan_alive() read: close() drains the queue iff clean, so no save proceeds with staged device tensors queued.
        if not prefetcher.close():
            self._mlx_prefetch_orphan = prefetcher
            control["prefetcher"] = None
            raise RuntimeError(
                "Unsloth MLX: the prefetch producer is blocked inside its "
                "source and shares this trainer's tokenizer; refusing to "
                "serialize concurrently. Wait for the thread to terminate, "
                "then call save_model() again."
            )
        # Terminal close succeeded: drop the control reference so the save_model() wrapper gate becomes a no-op.
        control["prefetcher"] = None
        return None

    def train(self, resume_from_checkpoint: str | None = None):
        """Run MLX-native training loop following mlx-lm's compiled-step pattern
        with gradient accumulation. Returns a dict of training metrics."""
        # Clear a PRIOR run's stale stop at the EARLIEST point, before any setup,
        # so a reused trainer starts un-stopped. Only a stop stamped by an EARLIER
        # generation is cleared, so a cancel raised DURING this run's setup (a
        # Studio cancel while _prepare_data materializes) survives to the loop's
        # _distributed_should_stop(). Local assignment only, no DDP collective.
        if self._stop_request_generation() < getattr(self, "_run_generation", 0):
            self.stop_requested = False
        self._cache_limit = 0
        # Then release the previous run's iterator/prefetch producer. Ordered
        # after the stop clear because that clear is a local assignment that
        # cannot fail, while this can block or propagate an interrupt; running it
        # first would leave a stale stop latched for the next train() call.
        self._close_active_batch_iterator()
        # Stash for _train_inner. None = fresh start, a path = resume.
        self._resume_from_checkpoint = resume_from_checkpoint
        self._ensure_distributed()
        args = self.args
        model = self.model
        self._text_shape_guard_preflight = None
        _validate_output_token_mask(model)
        if (
            hasattr(self, "_batches")
            and not getattr(self, "_is_vlm", False)
            and not (
                getattr(self.args, "streaming", False)
                and self._batches is None
            )
        ):
            preflight_error = None
            try:
                if self._batches is None:
                    self._prepared_batches_include_epochs = False
                batches, batch_iter = self._prepare_data(False)
                total_steps = _resolve_training_steps(
                    args,
                    batches,
                    batch_iter,
                    includes_epochs=getattr(
                        self, "_prepared_batches_include_epochs", False,
                    ),
                )
                compile_policy = build_compile_policy(args=args)
            except BaseException as exc:
                preflight_error = exc
            if self.distributed_world_size > 1:
                self._raise_distributed_failure(
                    preflight_error is not None,
                    "preparing finite text shape guard",
                    preflight_error,
                )
            elif preflight_error is not None:
                raise preflight_error
            local_plan_error = None
            shape_plan = None
            frontier = None
            try:
                (
                    shape_plan,
                    report,
                    compile_allowed,
                    frontier,
                ) = _plan_single_process_text_shapes(
                    batches,
                    batch_iter,
                    args=args,
                    total_steps=total_steps,
                    is_vlm=False,
                    distributed_world_size=self.distributed_world_size,
                    compile_policy=compile_policy,
                    install_plan=False,
                    includes_epochs=getattr(
                        self, "_prepared_batches_include_epochs", False,
                    ),
                )
            except Exception as exc:
                local_plan_error = exc
                report = _shape_guard_report(
                    "eager",
                    "planner_error",
                    resolve_compile_max_variants(args.compile_max_variants),
                    (
                        DDP_LOCAL_GRAD_SCOPE
                        if self.distributed_world_size > 1
                        else FULL_STEP_SCOPE
                    ),
                    cap_selection="not_applicable",
                )
                compile_allowed = False
            (
                shape_plan,
                report,
                compile_allowed,
            ) = self._coordinate_text_shape_guard(
                shape_plan,
                frontier,
                report,
                compile_allowed,
                compile_policy,
                automatic=args.compile_max_variants is None,
                local_error=local_plan_error,
            )
            if compile_allowed and shape_plan is not None:
                batches.set_shape_plan(shape_plan)
            self._text_shape_guard_preflight = (
                batches, batch_iter, total_steps, report, compile_allowed,
            )

        self._install_neftune()
        is_main_process = self.is_main_process

        def _main_print(*print_args, **print_kwargs):
            if is_main_process:
                print(*print_args, **print_kwargs)

        cast_norm_output = bool(getattr(args, "cast_norm_output_to_input_dtype", True))
        _prev_norm_output_cast_state = snapshot_mlx_norm_output_cast_state(
            iter_mlx_norm_output_cast_classes(model)
        )
        _training_patches_held = False
        self._loss_scaled_token = None
        _unfused_projection_modules = []
        _unfused_mrope_modules = []
        # Save Qwen3-VL vision-block flag so finally restores it (not just False).
        _prev_qwen3_vision_cast = True
        try:
            from . import compile as _mlx_compile
            _prev_qwen3_vision_cast = bool(
                getattr(_mlx_compile, "_QWEN3_VISION_NORM_CAST_OUTPUT", True)
            )
        except Exception:
            pass
        # Patch INSIDE try/finally so any raise during setup still restores globals.
        try:
            from .loader import _keep_norm_parameters_float32
            _keep_norm_parameters_float32(model)
            _reference_model = (
                None if bool(getattr(args, "reference_free", False))
                else getattr(self, "ref_model", None)
            )
            if _reference_model is not None:
                _keep_norm_parameters_float32(_reference_model)
            _set_norm_output_cast_to_input_dtype(cast_norm_output, model)
            if cast_norm_output:
                _main_print("Unsloth: Casting MLX norm outputs back to activation dtype.")
            args.patch_mode = normalize_mlx_patch_mode(getattr(args, "patch_mode", "patched"))
            model._unsloth_patch_mode = args.patch_mode

            self._memory_limits_applied = self._configure_memory_limits()

            self._compile_decision = None
            self._compile_trace = None
            self._compile_auto_tune_applied = []
            if self._is_vlm and (args.compile or args.compile_trace):
                compile_policy = build_compile_policy(args=args)
                qual = getattr(model, "_unsloth_compile_qualification", None) or get_compile_qualification(model)
                if qual is not None:
                    model._unsloth_compile_qualification = qual
                self._compile_decision = resolve_training_compile(model, policy=compile_policy, args=args)
                model._unsloth_compile_decision = self._compile_decision
                if args.compile_trace:
                    self._compile_trace = trace_compile_application(model, policy=compile_policy, args=args)
                    model._unsloth_compile_trace = self._compile_trace
                    model._unsloth_compile_explain = explain_compile_support(model, policy=compile_policy, args=args)
                if args.compile_auto_tune:
                    self._compile_auto_tune_applied = self._apply_compile_recommendations(
                        args, self._compile_decision
                    )
                    for setting, value, reason in self._compile_auto_tune_applied:
                        _main_print(
                            f"Unsloth: Auto-tuned {setting}={value!r} for MLX compile "
                            f"({reason})"
                        )

            # Coordinated VLM shape-guard preflight. Runs AFTER compile
            # qualification (the survey materializes every batch) and after
            # auto-tuning (planning reads the tuned args), and BEFORE optimizer
            # or compiled-callable setup, so every rank agrees on failure, mode
            # and the shared cap while the run is still trivial to abort. The
            # setup in between is rank-deterministic and needs no collectives.
            # A strict abort here unwinds through train()'s finally, and the
            # state that persists is idempotent if train() is called again.
            if (
                self._is_vlm and not self.preference_kind
                and hasattr(self, "_batches")
            ):
                preflight_error = None
                batches = batch_iter = None
                total_steps = 0
                compile_policy = build_compile_policy(args=args)
                self._deferred_vlm_all_masked_check = None
                try:
                    if self._batches is None:
                        self._prepared_batches_include_epochs = False
                    # Deferred checker: preparation stays collective-free, so the
                    # status reduction below is the FIRST collective on every rank
                    # and the checker's all-reduce runs strictly after it.
                    batches, batch_iter = self._prepare_data(
                        True, defer_vlm_checker=True,
                    )
                    total_steps = _resolve_training_steps(
                        args,
                        batches,
                        batch_iter,
                        includes_epochs=getattr(
                            self, "_prepared_batches_include_epochs", False,
                        ),
                    )
                except BaseException as exc:
                    # why: an interrupt on one rank must join the consensus
                    # below, or its peers block in a collective it never
                    # reaches.
                    preflight_error = exc
                if self.distributed_world_size > 1:
                    self._raise_distributed_failure(
                        preflight_error is not None,
                        "preparing finite VLM shape guard",
                        preflight_error,
                    )
                elif preflight_error is not None:
                    raise preflight_error
                deferred_check = self._deferred_vlm_all_masked_check
                self._deferred_vlm_all_masked_check = None
                if deferred_check is not None:
                    # Global counts, so an all-masked dataset raises symmetrically.
                    deferred_check()
                # Strict asks for a guarantee an unsurveyable source cannot
                # give, so refuse before anything is applied: the per-batch
                # check in the loop only degrades best-effort runs to eager,
                # and by the time audio appears the run is partly done.
                # `batch_iter is not None` is the planner's own test for
                # unsurveyable, matched so the two cannot drift. Every operand
                # is rank-invariant, so ranks refuse together with no
                # collective -- not keyed on the peek, which is per-rank.
                if (
                    batch_iter is not None
                    and _effective_compile_mode(
                        compile_policy, self._compile_decision,
                    ) == "strict"
                    and _model_carries_audio_modules(self.model)
                ):
                    raise RuntimeError(
                        "Unsloth: strict mx.compile cannot be honored for a "
                        "streaming dataset on an audio-capable checkpoint: the "
                        "source cannot be surveyed, so audio may appear in any "
                        "later batch and audio feature shapes have no fixed "
                        "compiled signature. Use a finite dataset, or train "
                        "with compile disabled or in best-effort mode."
                    )
                stream_carries_audio, batch_iter = (
                    self._peek_stream_carries_audio(batch_iter)
                )
                self._stream_carries_audio = stream_carries_audio
                local_plan_error = None
                shape_plan = None
                frontier = None
                try:
                    (
                        shape_plan,
                        report,
                        compile_allowed,
                        frontier,
                    ) = _plan_single_process_vlm_shapes(
                        batches,
                        batch_iter,
                        args=args,
                        total_steps=total_steps,
                        distributed_world_size=self.distributed_world_size,
                        compile_policy=compile_policy,
                        compile_decision=self._compile_decision,
                        install_plan=False,
                        carries_audio=stream_carries_audio,
                    )
                except Exception as exc:
                    local_plan_error = exc
                    report = _shape_guard_report(
                        "eager",
                        "planner_error",
                        resolve_compile_max_variants(args.compile_max_variants),
                        (
                            DDP_LOCAL_GRAD_SCOPE
                            if self.distributed_world_size > 1
                            else FULL_STEP_SCOPE
                        ),
                        cap_selection="not_applicable",
                    )
                    compile_allowed = False
                # Synchronize the planning MODE before coordination: mixed
                # planning and benign non-planning ranks would run mismatched
                # collectives and diverge on compile eligibility later. Three
                # fixed reductions run on every rank; a genuinely MIXED state
                # discards plans and disables compile everywhere so downstream
                # participation stays symmetric. Uniform benign states are
                # args-derived, hence rank-identical, and keep legacy behavior.
                benign_not_planning = (
                    local_plan_error is None
                    and compile_allowed
                    and shape_plan is None
                )
                planning_locally = (
                    local_plan_error is None
                    and compile_allowed
                    and shape_plan is not None
                )
                decision_eligible = bool(
                    self._compile_decision is not None
                    and getattr(self._compile_decision, "enabled", False)
                )
                if self.distributed_world_size > 1:
                    # Three fixed reductions on every rank, always in this order.
                    # Eligibility divergence can hide inside ANY uniform
                    # applicability class, so it is synchronized directly: a mixed
                    # group disables compile everywhere and keeps later
                    # compiled-setup collectives symmetric.
                    any_ineligible = self._distributed_any_flag(
                        not decision_eligible,
                    )
                    any_benign = self._distributed_any_flag(
                        benign_not_planning,
                    )
                    any_planning = self._distributed_any_flag(
                        planning_locally,
                    )
                    mixed_eligibility = any_ineligible and decision_eligible
                    peer_split = any_benign and any_planning
                    if mixed_eligibility or peer_split:
                        if planning_locally:
                            report = _shape_guard_report(
                                "not_applicable",
                                "vlm_peer_not_planning",
                                resolve_compile_max_variants(
                                    args.compile_max_variants,
                                ),
                                lazy_batches=isinstance(
                                    batches, FiniteVLMBatchPlan,
                                ),
                            )
                            shape_plan = None
                            frontier = None
                        compile_allowed = False
                (
                    shape_plan,
                    report,
                    compile_allowed,
                ) = self._coordinate_text_shape_guard(
                    shape_plan,
                    frontier,
                    report,
                    compile_allowed,
                    compile_policy,
                    automatic=args.compile_max_variants is None,
                    local_error=local_plan_error,
                    keep_exact_local=True,
                    compile_mode=_effective_compile_mode(
                        compile_policy, self._compile_decision,
                    ),
                )
                # A should_raise decision must abort EVERY rank, not just the one
                # holding the error, or a lone exit strands peers at the next
                # training collective. One fixed reduction after coordination
                # keeps the schedule pairable in all states.
                decision_abort = isinstance(
                    local_plan_error, _VLMCompileDecisionError,
                )
                if self.distributed_world_size > 1:
                    any_decision_abort = self._distributed_any_flag(
                        decision_abort,
                    )
                else:
                    any_decision_abort = decision_abort
                if any_decision_abort:
                    if decision_abort:
                        raise local_plan_error
                    raise RuntimeError(
                        "Unsloth: a peer DDP rank's compile decision "
                        "mandates an abort for this VLM run."
                    )
                if (
                    compile_allowed
                    and shape_plan is not None
                    and isinstance(batches, FiniteVLMBatchPlan)
                ):
                    batches.set_shape_plan(
                        shape_plan, batches.planned_event_widths(),
                    )
                self._text_shape_guard_preflight = (
                    batches, batch_iter, total_steps, report, compile_allowed,
                )

            if self._memory_limits_applied:
                parts = []
                if "memory_limit_gb" in self._memory_limits_applied:
                    parts.append(
                        f"memory_limit={self._memory_limits_applied['memory_limit_gb']:.2f} GB"
                    )
                if "cache_limit_gb" in self._memory_limits_applied:
                    parts.append(
                        f"cache_limit={self._memory_limits_applied['cache_limit_gb']:.2f} GB"
                    )
                if "wired_limit_gb" in self._memory_limits_applied:
                    parts.append(
                        f"wired_limit={self._memory_limits_applied['wired_limit_gb']:.2f} GB"
                    )
                _main_print(
                    "Unsloth: MLX Metal memory guard enabled "
                    f"({', '.join(parts)})."
                )

            if args.gradient_checkpointing:
                apply_gradient_checkpointing(model)
                _main_print("Unsloth: Using gradient checkpointing to reduce memory.")

            # Keeps routers, gather-sort and sparse block selection differentiable,
            # and marks the process as inside a training run.
            acquire_mlx_training_patches()
            _training_patches_held = True
            # Routed by module tree, not model_type: qwen4_exp reuses the Qwen3.5
            # classes under its own name.
            config = getattr(model, "_config", {})
            model_type = config.get("model_type", "") if isinstance(config, dict) else ""
            if model_has_gated_delta_layers(model):
                from unsloth_zoo.gated_delta_vjp import (
                    patch_gated_delta, patch_gated_delta_vlm, patch_gated_delta_vlm_shared)
                # mlx-vlm's copies first, or patch_gated_delta's sweep warns about them.
                patch_gated_delta_vlm()
                patch_gated_delta_vlm_shared()
                patch_gated_delta()
            if model_has_qwen35_attention_layers(model):
                from .loader import _fix_qwen35_attention_cache, _disable_fused_mrope
                _fix_qwen35_attention_cache(model)
                _unfused_mrope_modules = _disable_fused_mrope(model)
            from .compile import prepare_sharded_ngram_tables
            prepare_sharded_ngram_tables(model)
            if _reference_model is not None:
                prepare_sharded_ngram_tables(_reference_model)
            # Full fine-tuning updates projections a fusion cached once.
            from .loader import _disable_fused_input_projections
            _unfused_projection_modules = _disable_fused_input_projections(model)
            if _reference_model is not None:
                _unfused_projection_modules += _disable_fused_input_projections(
                    _reference_model,
                )
            # Qwen2/2.5/3-VL language towers share the fused MRoPE kernel with
            # no VJP; flip it off so training takes the differentiable fallback.
            if any(t in model_type for t in ("qwen3_vl", "qwen2_vl", "qwen2_5_vl")):
                from .loader import _disable_fused_mrope
                _unfused_mrope_modules += _disable_fused_mrope(model)

            # Register W&B/TensorBoard reporters after arg auto-tuning so the
            # W&B config snapshot reflects the settings actually used (e.g. VLM
            # compile auto-tune can flip gradient_checkpointing before training).
            # Only rank 0 opens W&B / TensorBoard so DDP runs don't double-log.
            if self.is_main_process:
                self._setup_report_to_callbacks()
            with self._tables_on_disk(_main_print) as self._batch_rows:
                if self._default_memory_limit is not None:
                    _PEAK.mark()
                    self._lift_memory_limit(mx.get_active_memory())
                return self._train_inner()
        finally:
            # The correction belongs to this run only.
            if getattr(self, "_audio_merge_patched", False):
                remove_audio_merge_patch(self.model)
                self._audio_merge_patched = False
            self._close_active_batch_iterator()
            _handles = getattr(self, "_report_to_handles", (None, None))
            _wb, _tb = _handles
            if _tb is not None:
                try: _tb.close()
                except Exception: pass
            if _wb is not None:
                try: _wb.finish()
                except Exception: pass
            for _cb in getattr(self, "_report_to_callbacks", ()):
                if _cb in self._step_callbacks: self._step_callbacks.remove(_cb)
                if _cb in self._eval_callbacks: self._eval_callbacks.remove(_cb)
            self._report_to_handles = (None, None)
            self._report_to_callbacks = ()
            _preference_context = getattr(self, "_preference_run_context", None)
            if _preference_context is not None:
                try:
                    _preference_context.restore()
                finally:
                    self._preference_run_context = None
            self._remove_neftune()
            if args.gradient_checkpointing:
                try:
                    remove_gradient_checkpointing(model)
                except Exception:
                    pass
            try:
                self._restore_memory_limits()
            except Exception:
                pass
            # Restore the pre-run process-global norm patch state, even if setup failed mid-patch.
            try:
                restore_mlx_norm_output_cast_state(_prev_norm_output_cast_state)
            except Exception:
                pass
            # Each guarded like its neighbours above: a failure restoring an
            # optional fast path must not replace the exception that ended the run.
            try:
                if _training_patches_held:
                    release_mlx_training_patches()
            except Exception:
                pass
            if getattr(self, "_loss_scaled_token", None) is not None:
                _MLX_LOSS_SCALED_TRAINING.reset(self._loss_scaled_token)
                self._loss_scaled_token = None
            remove_padding_free(getattr(self, "_padding_free_classes", ()))
            self._padding_free_classes = ()
            for _module in _unfused_projection_modules:
                try:
                    _module.fuse_in = True
                except Exception:
                    pass
            for _module in _unfused_mrope_modules:
                try:
                    _module.fused_apply = True
                except Exception:
                    pass
            try:
                from . import compile as _mlx_compile
                _mlx_compile.set_qwen3_vision_norm_cast_output(
                    _prev_qwen3_vision_cast
                )
            except Exception:
                pass
            self._text_shape_guard_preflight = None
            # Close this run's generation: a stop still latched from it is now
            # stale, while any later request belongs to the next run.
            self._run_generation = getattr(self, "_run_generation", 0) + 1

    def _configure_padding_free(self, args, model, batches, loss_fn, is_vlm, world_size, main_print):
        """Padding-free loss setting for this run is decided only here. Unset, it is on for text and says nothing where
        it cannot run; on a vision model it prints that it would apply. Asked for, a refusal warns on every rank. Notes
        print on main once per trainer and kind, counted only once delivered."""
        refusal = padding_free_mixer_classes(model)[1] or _padding_free_path_refusal(
            args, batches, loss_fn, is_vlm, world_size, self.preference_kind)
        said = getattr(self, "_padding_free_said", None)
        if said is None:
            said = self._padding_free_said = set()
        # A reused plan may still hold an earlier run's packing.
        if callable(getattr(batches, "configure_padding_free", None)):
            batches.configure_padding_free(False)
        asked = getattr(args, "padding_free", None)
        if asked is False:
            return loss_fn
        # NEFTune scales its noise by the row length, which the flat stream changes, so a default leaves it alone.
        enabled = asked or (not is_vlm and refusal is None and os.environ.get("UNSLOTH_MLX_PADDING_FREE", "1") != "0"
                            and not float(getattr(args, "neftune_noise_alpha", 0.0) or 0.0))
        key = message = None
        if enabled and refusal is not None:
            if refusal not in said:
                # Every rank warns, so an error filter raises on all of them rather than leaving the others to hang
                # in a collective; a fresh registry leaves `said`, not Python's per-line filter, to dedup.
                caller = inspect.currentframe().f_back
                warnings.warn_explicit(
                    f"Unsloth: padding_free=True has no effect: {refusal}. Training runs padded.", UserWarning,
                    caller.f_code.co_filename, caller.f_lineno, module=caller.f_globals.get("__name__"), registry={})
                said.add(refusal)
        elif enabled:
            flat_shapes, all_shapes = batches.configure_padding_free()
            if not flat_shapes and not asked:
                pass
            elif not flat_shapes:
                key, message = "no_pack", ("Unsloth: padding_free=True is supported here, but no batch shape would "
                                           "save an eighth of its tokens, so every batch stays padded.")
            else:
                self._padding_free_classes = install_padding_free(model)
                loss_fn = make_padding_free_loss_fn(loss_fn)
                main_print(f"Unsloth: padding-free SFT runs {flat_shapes} of {all_shapes} batch shapes on real "
                           "tokens only; the rest stay padded.")
        elif refusal is None and is_vlm and "hint" not in said and _padding_free_sample_packs(batches):
            key, message = "hint", (
                "Unsloth: padding_free=True would pack some batches of this SFT run (judged from a sample of the "
                "schedule). On image SFT with Qwen3.5 2B at batch size 8 it gave 1.18x tokens/s; the gain depends on "
                "how much padding the batches carry.")
        if key is not None and key not in said:
            main_print(message)
            said.add(key)
        return loss_fn

    def _train_inner(self):
        """Inner training loop, separated for GC cleanup in finally block."""
        args = self.args
        model = self.model
        if getattr(model, "_unsloth_unread_modules", ()):
            from .loader import read_trained_weights
            read_trained_weights(model)
        is_vlm = self._is_vlm
        distributed_world_size = self.distributed_world_size
        is_main_process = self.is_main_process

        def _main_print(*print_args, **print_kwargs):
            if is_main_process:
                print(*print_args, **print_kwargs)

        # Pick loss function (returns (loss, ntoks)). Validate configuration
        # before any model-derived loss selection (config errors raise; model
        # properties fall back).
        use_cce = args.use_cce
        preference_kind = self.preference_kind
        if preference_kind:
            use_cce = False
        label_smoothing = 0.0 if preference_kind else _validate_label_smoothing(
            getattr(args, "label_smoothing_factor", 0.0), is_vlm,
        )
        sft_loss_type = "nll" if preference_kind else _resolve_sft_loss_type(
            args, fused=use_cce and label_smoothing == 0.0
            and not getattr(args, "teacher_model_name_or_path", None),
        )
        _vlm_ignore_token_ids = None

        if preference_kind:
            if getattr(args, "teacher_model_name_or_path", None):
                raise ValueError(
                    "Unsloth: teacher_model_name_or_path (GKD) cannot be combined "
                    "with a preference objective."
                )
            loss_fn = None
        elif getattr(args, "teacher_model_name_or_path", None):
            import psutil as _psutil
            from .distill import (
                _model_logits, assert_tokenizers_compatible, build_gkd_loss_fn, load_teacher,
            )
            if is_vlm:
                raise ValueError(
                    "Unsloth: GKD distillation is text-only on MLX; the teacher "
                    "would need the student's image preprocessing."
                )
            _teacher, _teacher_tok = load_teacher(args.teacher_model_name_or_path)
            _probe = mx.zeros((1, 8), dtype=mx.int32)
            _teacher_vocab = _model_logits(_teacher(_probe)).shape[-1]
            assert_tokenizers_compatible(
                self.tokenizer, _teacher_tok,
                _model_logits(model(_probe)).shape[-1], _teacher_vocab,
            )
            _gkd_batch_size = args.per_device_train_batch_size
            if self.eval_dataset is not None:
                _gkd_batch_size = max(
                    _gkd_batch_size,
                    getattr(args, "per_device_eval_batch_size", None) or 0,
                )
            # Allocated later: gradients (two live under accumulation) + two fp32 Adam moments.
            _live_grads = 2 if args.gradient_accumulation_steps > 1 else 1
            _trainable_bytes = sum(
                p.size * (_live_grads * p.itemsize + 8)
                for _, p in tree_flatten(model.trainable_parameters())
            )
            loss_fn = build_gkd_loss_fn(
                _teacher, args,
                vocab_size = _teacher_vocab,
                batch_size = _gkd_batch_size,
                resident_bytes = mx.get_active_memory() + _trainable_bytes,
                system_bytes = _psutil.virtual_memory().total,
                student_model = model,
            )
            use_cce = False
            _main_print(
                f"Unsloth: GKD off-policy distillation from "
                f"{args.teacher_model_name_or_path} "
                f"(beta={args.gkd_beta}, temperature={args.gkd_temperature})."
            )
        elif is_vlm:
            processor = self._resolve_vlm_processor()
            # Backstop only; VLM collation already owns label masking.
            _vlm_ignore_token_ids = _get_vlm_ignore_token_ids(
                processor=processor,
                config=getattr(model, "_config", {}),
            )
            _atid = args.assistant_token_id if args.train_on_completions else 0
            if use_cce:
                loss_fn = make_vlm_cce_loss_fn(
                    model,
                    assistant_token_id=_atid,
                    ignore_token_ids=_vlm_ignore_token_ids,
                    loss_type=sft_loss_type,
                )
                cce_backend = getattr(loss_fn, "_unsloth_cce_backend", "unknown")
                if sft_loss_type == "dft" and cce_backend != "runtime-cce":
                    _resolve_sft_loss_type(args, fused=False)
                if cce_backend == "baseline-fallback":
                    use_cce = False
                    _main_print(
                        "Unsloth: VLM CCE is unavailable for this model; using "
                        "standard cross-entropy loss.")
                else:
                    _main_print(
                        f"Unsloth: Using VLM CCE loss ({cce_backend}) "
                        "for memory-efficient training."
                    )
            else:
                loss_fn = make_vlm_baseline_loss_fn(
                    model,
                    assistant_token_id=_atid,
                    ignore_token_ids=_vlm_ignore_token_ids,
                )
                _main_print("Unsloth: Using VLM standard cross-entropy loss.")
        else:
            if use_cce:
                loss_fn = make_cce_loss_fn(
                    model, label_smoothing=label_smoothing, loss_type=sft_loss_type,
                )
                cce_backend = getattr(loss_fn, "_unsloth_cce_backend", "unknown")
                if sft_loss_type == "dft" and cce_backend != "runtime-cce":
                    _resolve_sft_loss_type(args, fused=False)
                if hasattr(loss_fn, "_unsloth_compiled_loss_fn"):
                    _main_print(
                        "Unsloth: LoRA head CCE is available for compiled steps; "
                        "eager steps use standard cross-entropy."
                    )
                elif cce_backend == "baseline-fallback":
                    use_cce = False
                    # The factory already printed the specific reason (topology,
                    # head eligibility, or logit transform); keep this generic.
                    _main_print(
                        "Unsloth: fused CCE is unavailable for this model; "
                        "using standard cross-entropy loss.")
                else:
                    _main_print(
                        f"Unsloth: Using CCE loss ({cce_backend}) "
                        "for memory-efficient training."
                    )
            else:
                loss_fn = make_baseline_loss_fn(label_smoothing=label_smoothing)
                _main_print("Unsloth: Using standard cross-entropy loss.")

        # Prepare data and total_steps first. Keep any prebuilt flag from
        # train_on_responses_only: _prepare_data returns self._batches early
        # and never re-derives it for the completion-only text path.
        previous_orphan = getattr(self, "_mlx_prefetch_orphan", None)
        if previous_orphan is not None:
            if previous_orphan.orphan_alive():
                raise RuntimeError(
                    "Unsloth MLX: a previous prefetch producer is still "
                    "blocked inside its source and shares this trainer's "
                    "preprocessing objects. Wait for that thread to terminate "
                    "before training with this trainer again."
                )
            # Terminated orphan: close() drains its queued batches before the
            # reference is dropped.
            previous_orphan.close()
            self._mlx_prefetch_orphan = None
        self._mlx_resume_step_for_prefetch = 0
        self._mlx_resume_state_cache = None
        _wants_prefetch = bool(
            _validate_streaming_prefetch(
                getattr(self.args, "streaming_prefetch_batches", 0)
            )
            and self.distributed_world_size == 1
            and getattr(self.args, "streaming", False)
        )
        if _wants_prefetch and getattr(self, "_resume_from_checkpoint", None):
            # Single authority: this validated load feeds the producer skip now
            # and the scalar restoration later. World size is 1 here, so no
            # duplicated collectives. Failures stay hard.
            _early_resume = self._validate_distributed_resume_checkpoint(
                self._resume_from_checkpoint
            )
            if _early_resume:
                # Same completeness gate as the main resume block below, which
                # this early read would otherwise pre-empt with a raw
                # FileNotFoundError for trainer_state.json.
                _require_complete_resume_checkpoint(_early_resume)
                _early_state = load_trainer_state(_early_resume)
                self._mlx_resume_state_cache = (_early_resume, _early_state)
                self._mlx_resume_step_for_prefetch = int(
                    _early_state.get("global_step", 0)
                )
        compile_policy = build_compile_policy(args=args)
        preflight = getattr(self, "_text_shape_guard_preflight", None)
        if preflight is not None:
            (
                batches,
                batch_iter,
                total_steps,
                _compile_shape_guard_report,
                _shape_guard_compile_allowed,
            ) = preflight
        else:
            # Keep prebuilt completion/assistant batches and epoch metadata.
            if self._batches is None:
                self._prepared_batches_include_epochs = False
            batches, batch_iter = self._prepare_data(is_vlm)
            _stream_epochs = getattr(self, "_streaming_epoch_batch_count", None)
            if (
                batches is None
                and _stream_epochs is not None
                and args.max_steps <= 0
                and args.num_train_epochs > 0
            ):
                # Declared-length streaming epochs: total micro-batches come
                # from the per-pass trainable-row count. The finite-plan
                # resolver rejects streaming, so resolve it here.
                total_steps = max(1, (
                    _stream_epochs * args.num_train_epochs
                ) // args.gradient_accumulation_steps)
            else:
                total_steps = _resolve_training_steps(
                    args,
                    batches,
                    batch_iter,
                    includes_epochs=getattr(
                        self, "_prepared_batches_include_epochs", False,
                    ),
                )
            (
                _,
                _compile_shape_guard_report,
                _shape_guard_compile_allowed,
                _,
            ) = _plan_single_process_text_shapes(
                batches,
                batch_iter,
                args=args,
                total_steps=total_steps,
                is_vlm=is_vlm,
                distributed_world_size=distributed_world_size,
                compile_policy=compile_policy,
                includes_epochs=getattr(
                    self, "_prepared_batches_include_epochs", False,
                ),
                vlm_compile_decision=getattr(self, "_compile_decision", None),
            )
            if isinstance(batches, GRPOBatchPlan):
                batches.release_unplanned_descriptors()
        if isinstance(batches, FiniteTextBatchPlan):
            batches.configure_cce_compaction(
                getattr(loss_fn, "_unsloth_cce_compaction", False),
            )
        loss_fn = self._configure_padding_free(
            args, model, batches, loss_fn, is_vlm, distributed_world_size, _main_print)
        if isinstance(batches, FiniteVLMBatchPlan):
            compaction_report = batches.configure_cce_compaction(
                getattr(loss_fn, "_unsloth_cce_compaction", False) and distributed_world_size == 1,
                max_variants=resolve_compile_max_variants(getattr(args, "compile_max_variants", None)),
                small_capacity_limit=getattr(loss_fn, "_unsloth_cce_small_capacity_limit", 0),
            )
            if compaction_report is not None:
                _compile_shape_guard_report = compaction_report
            if len(batches) and getattr(model, "_unsloth_unread_modules", ()):
                from .loader import read_trained_weights
                with _preserved_preprocessing_rng():
                    first = batches._build_batch(0)  # not cached: its random draws belong to the first step
                read_trained_weights(model, first)
                del first
        # Shared by the preflight and prepared paths: batch_iter is the
        # streaming producer when active, None otherwise.
        _prefetch_active = bool(
            getattr(self, "_mlx_prefetch_control", None)
            and self._mlx_prefetch_control.get("eligible")
        )
        self._active_batch_iter = batch_iter
        grad_accum = args.gradient_accumulation_steps
        # Conceptual total micro-batches for an epoch-count run, used to shrink
        # the step budget when should_epoch_stop skips an epoch's tail. None for
        # max_steps and single-pass runs. The default path holds ONE pass revisited
        # num_train_epochs times; the torch_randperm path already holds every
        # epoch. Ceiled, matching HF's range(ceil(num_train_epochs)): truncating
        # made 1.5 epochs stopped in epoch 1 see a one-pass horizon and drop its
        # budget to zero. The tail stays bounded by the clamp in
        # _honor_epoch_stop_skip, and whole counts are unchanged.
        _epoch_stop_total_microbatches = None
        if args.max_steps <= 0 and batches is not None:
            _n_batches = len(batches)
            if getattr(self, "_prepared_batches_include_epochs", False):
                _epoch_stop_total_microbatches = _n_batches
            elif args.num_train_epochs > 0:
                _epoch_stop_total_microbatches = (
                    _n_batches * math.ceil(float(args.num_train_epochs))
                )
        elif (
            args.max_steps <= 0
            and batch_iter is not None
            and args.num_train_epochs > 0
        ):
            # Declared-length streaming epochs: _prepare_data resolved the source
            # length into _streaming_epoch_batch_count, so the horizon is that
            # per-pass count times the ceiled epoch count, as on the materialized
            # path. Without it a skipped epoch tail kept the full budget and the run
            # made it up out of the next pass, overtraining past num_train_epochs.
            # An unsized stream leaves the count 0 and stays None.
            _stream_epoch_batches = int(
                getattr(self, "_streaming_epoch_batch_count", 0) or 0
            )
            if _stream_epoch_batches > 0:
                _epoch_stop_total_microbatches = (
                    _stream_epoch_batches
                    * math.ceil(float(args.num_train_epochs))
                )
        # Micro-batches in one epoch, where the epoch's last micro-batch forces an
        # optimizer step (HF's do_sync_step). Set for epoch-count runs and for
        # max_steps runs whose plan reports an exact one-pass length; None for
        # streaming and for max_steps runs left on the dataset-size
        # approximation, which keep the flat model.
        _epoch_flush_microbatches = _mlx_epoch_microbatches(
            args,
            batches,
            includes_epochs=getattr(
                self, "_prepared_batches_include_epochs", False,
            ),
        )
        self._compile_shape_guard_report = _compile_shape_guard_report

        if preference_kind:
            self._ensure_lora_frozen(model)

        # Whole run, not just when audio is spotted up front: audio-free
        # batches pass straight through, and audio may start in a later row.
        config = getattr(self.model, "config", None)
        if self._is_vlm and audio_merge_patch_needed(config):
            token_id = _config_get(config, "audio_token_id")
            if token_id is not None and install_audio_merge_patch(
                self.model, int(token_id),
            ):
                self._audio_merge_patched = True
                print(
                    "Unsloth: corrected this model's audio merge for training "
                    "(its own merge misplaces padded rows)."
                )
        if self._is_vlm:
            frozen_audio = freeze_audio_modules(self.model)
            if frozen_audio:
                print(
                    "Unsloth: audio modules kept frozen during training "
                    f"({', '.join(frozen_audio)})."
                )

        optimizer = self._build_optimizer(total_steps)

        # Resume: adapters were already loaded into the model before train(), so
        # only optimizer and trainer state (step counter + loss history) are handled
        # here. The step offset is applied at loop start so the LR scheduler and the
        # dataloader fast-forward together.
        # Reset per-run state so reusing a trainer for a second train() without
        # resume starts clean (else run-1's early-stop flag breaks the loop at
        # step 0). The resume block below re-seeds the persisted fields.
        self._reset_run_state()

        _resume_step = 0
        _resume_loss_scale = None
        _reference = None
        _sync_reference = self._syncs_reference(args)
        _sync_every = int(args.ref_model_sync_steps) if _sync_reference else 0
        _sync_alpha = float(args.ref_model_mixup_alpha) if _sync_reference else 0.0
        ts = {}
        _resume_from = getattr(self, "_resume_from_checkpoint", None)
        _resume_from = self._validate_distributed_resume_checkpoint(_resume_from)
        if _resume_from:
            # Up front: a missing file otherwise surfaces as a generic mx.load
            # RuntimeError that the handler below does not catch.
            _require_complete_resume_checkpoint(_resume_from)
            try:
                _cached = getattr(self, "_mlx_resume_state_cache", None)
                ts = (
                    _cached[1]
                    if _cached is not None and _cached[0] == _resume_from
                    else load_trainer_state(_resume_from)
                )
                if preference_kind:
                    resume_provenance = ts.get("preference_reference")
                    if not isinstance(resume_provenance, dict):
                        raise ValueError(
                            "Unsloth MLX preference: resume requires a checkpoint "
                            "from the same preference objective."
                        )
                if preference_kind in ("orpo", "cpo") and resume_provenance != {
                    "kind": f"{preference_kind}_no_reference"
                }:
                    raise ValueError(
                        f"Unsloth MLX {preference_kind.upper()}: checkpoint "
                        "objective does not match."
                    )
                if (
                    preference_kind == "dpo"
                    and bool(args.reference_free)
                    and resume_provenance != {"kind": "reference_free"}
                ):
                    raise ValueError(
                        "Unsloth MLX DPO: checkpoint reference mode does not match."
                    )
                if preference_kind in ("kto", "grpo"):
                    resume_provenance = dict(resume_provenance)
                    if resume_provenance.pop("objective", None) != preference_kind:
                        raise ValueError(
                            f"Unsloth MLX {preference_kind.upper()}: checkpoint "
                            "objective does not match."
                        )
                if (
                    preference_kind == "grpo" and not self._uses_reference(args)
                    and resume_provenance != {"kind": "reference_free"}
                ):
                    raise ValueError(
                        "Unsloth MLX GRPO: checkpoint reference mode does not match."
                    )
                if self._uses_reference(args):
                    # Built before the checkpoint hydrates the model.
                    _reference = self._build_reference(
                        model, resume_provenance=resume_provenance,
                    )

                # 1. Load trained adapter weights into the model. The model
                #    already has LoRA wrappers applied (Unsloth pipeline does
                #    get_peft_model before training); strict=False ensures
                #    only the LoRA params match and base weights are untouched.
                _warn_resume_adapter_mismatch(
                    model, f"{_resume_from}/adapters.safetensors",
                )
                model.load_weights(
                    f"{_resume_from}/adapters.safetensors", strict=False,
                )
                # 2. Restore optimizer state (Adam moments m,v, step counter).
                load_optimizer_state(optimizer, _resume_from)
                if _sync_reference:
                    _reference[0].load(_resume_from)
                # 3. Restore trainer scalars (step counter, loss history, and
                #    best-model / early-stopping tracking). .get defaults keep
                #    pre-fix SFT checkpoints resumable.
                _resume_step = int(ts.get("global_step", 0))
                _resume_loss_scale = ts.get("loss_scale")
                # Seed the live step counter from the checkpoint so a no-op
                # resume (checkpoint already at max_steps, loop body never runs)
                # still reports the reached step instead of the initial 0. The
                # loop overwrites this on every optimizer step of a real resume.
                self._global_step = _resume_step
                self._train_loss_history = list(ts.get("train_loss_history", []))
                # Restore the totals so a resumed run still spans both halves.
                # Older checkpoints carry the history but no weights: fall back to
                # the legacy mean rather than report only post-resume windows.
                if "train_loss_token_total" in ts:
                    self._train_loss_token_sum = float(
                        ts.get("train_loss_token_sum", 0.0) or 0.0
                    )
                    self._train_loss_token_total = int(
                        ts.get("train_loss_token_total", 0) or 0
                    )
                elif self._train_loss_history:
                    self._train_loss_weighting_ok = False
                self._best_metric = ts.get("best_metric", None)
                self._best_step = ts.get("best_step", None)
                self._es_patience_counter = int(ts.get("es_patience_counter", 0) or 0)
                # Restore the callback-visible input-token counter so a
                # token-budget stopping callback resumes from the accumulated
                # count rather than 0. .get default keeps pre-fix checkpoints
                # (no num_input_tokens_seen key) resumable.
                self._resume_num_input_tokens_seen = int(
                    ts.get("num_input_tokens_seen", 0) or 0
                )
                # Restore the callback-visible epoch so on_train_begin reports the
                # checkpoint's progress instead of None. Without it a no-op resume
                # (checkpoint already at max_steps, loop body never runs) leaves it
                # None through on_train_end, where HF's NotebookProgressCallback
                # does int(state.epoch). .get keeps pre-fix checkpoints resumable.
                _ckpt_epoch = ts.get("epoch", None)
                self._resume_epoch = (
                    None if _ckpt_epoch is None else float(_ckpt_epoch)
                )
                # Stash the checkpoint's ExportableState callback state; it is
                # applied after _init_callback_state, which rebuilds self.state.
                # The .get default keeps pre-fix checkpoints resumable.
                self._resume_stateful_callbacks = ts.get(
                    "stateful_callbacks", None
                ) or {}
                # Same for the callback-visible log history, which seeds
                # state.log_history. .get keeps pre-fix checkpoints resumable.
                self._resume_log_history = list(ts.get("log_history", None) or [])
                # best/ lives in output_dir, not in the checkpoint dir, so a
                # checkpoint resumed elsewhere (copied dir, new output_dir) can
                # carry best-model state whose weights aren't present. Keep the
                # state only when they are: an unloadable "best" would suppress
                # best-saves and early-stop against a model that
                # load_best_model_at_end can't restore.
                _best_path = f"{args.output_dir}/best/adapters.safetensors"
                _best_weights_missing = (
                    self._best_step is not None and not os.path.exists(_best_path)
                )
                if _best_weights_missing:
                    _main_print(
                        f"Unsloth: checkpoint carries best-model state (step "
                        f"{self._best_step}) but {args.output_dir}/best has no "
                        f"saved weights; restarting best-model tracking."
                    )
                    self._best_metric = None
                    self._best_step = None
                    self._es_patience_counter = 0
                # TrainerState.best_metric can be live while "best_metric" above
                # is null, so restore it from its own key, else
                # EarlyStoppingCallback calls the first post-resume eval a new
                # best. The restart above clears it too: HF keeps ONE watermark
                # for callbacks and best selection. Read after that branch so
                # pre-fix checkpoints keep the native fallback.
                self._resume_callback_best_metric = None if _best_weights_missing else ts.get(
                    "callback_best_metric", self._best_metric,
                )
                self._resume_callback_best_step = None if _best_weights_missing else ts.get(
                    "callback_best_step", self._best_step,
                )
                _main_print(
                    f"Unsloth: Resuming from {_resume_from} "
                    f"(step={_resume_step}, loss_history={len(self._train_loss_history)} entries)."
                )
            except FileNotFoundError as e:
                raise RuntimeError(
                    f"Unsloth: resume_from_checkpoint={_resume_from!r} but "
                    f"resume state files are missing ({e}). Refusing to "
                    f"silently restart from step 0."
                ) from e

        _sampling_reference = None
        preference_eval_fn = None
        _returns_step_logps = False
        if preference_kind:
            if preference_kind == "orpo":
                objective = resolve_preference_objective("orpo", beta=args.beta)
                loss_fn = (make_orpo_cce_loss_fn(model, objective)
                           if args.use_cce else make_orpo_loss_fn(objective))
                use_cce = hasattr(loss_fn, "_unsloth_cce_backend")
                self._preference_reference_provenance = {
                    "kind": "orpo_no_reference"
                }
                _main_print(f"Unsloth: Using ORPO loss (beta={args.beta}).")
            elif preference_kind == "kto":
                objective = self._kto_objective(args)
                if _reference is None:
                    _reference = self._build_reference(model, resume_provenance=None)
                reference_policy, provenance = _reference
                self._preference_reference_provenance = {**provenance, "objective": "kto"}
                _sampling_reference = reference_policy
                loss_fn = (
                    make_kto_cce_loss_fn(model, objective, reference_policy=reference_policy)
                    if args.use_cce else
                    make_kto_loss_fn(objective, reference_policy=reference_policy)
                )
                use_cce = hasattr(loss_fn, "_unsloth_cce_backend")
                warn_kto_weight_balance(
                    [row.label for row in batches.rows],
                    objective.desirable_weight, objective.undesirable_weight,
                )
                _main_print(
                    f"Unsloth: Using KTO loss (beta={args.beta}, "
                    f"loss_type={objective.loss_types[0]})."
                )
            elif preference_kind == "grpo":
                objective = grpo_objective(args)
                if _reference is None:
                    _reference = self._build_reference(model, resume_provenance=None)
                reference_policy, provenance = _reference
                self._preference_reference_provenance = {**provenance, "objective": "grpo"}
                _sampling_reference = reference_policy
                _returns_step_logps = batches.needs_step_logps
                loss_fn = (make_grpo_cce_loss_fn(model, objective, report_logps=_returns_step_logps)
                           if args.use_cce else make_grpo_loss_fn(objective, report_logps=_returns_step_logps))
                use_cce = hasattr(loss_fn, "_unsloth_cce_backend")
                _main_print(
                    f"Unsloth: Using GRPO loss (beta={objective.beta}, "
                    f"loss_type={objective.loss_type})."
                )
            elif preference_kind == "cpo":
                objective = resolve_preference_objective(
                    "cpo",
                    beta=args.beta,
                    label_smoothing=args.label_smoothing,
                    loss_type=args.loss_type,
                    cpo_alpha=args.cpo_alpha,
                    simpo_gamma=args.simpo_gamma,
                    alpha=args.alpha,
                )
                loss_fn = (make_cpo_cce_loss_fn(model, objective)
                           if args.use_cce else make_cpo_loss_fn(objective))
                use_cce = hasattr(loss_fn, "_unsloth_cce_backend")
                self._preference_reference_provenance = {
                    "kind": "cpo_no_reference"
                }
                _main_print(
                    f"Unsloth: Using CPO loss (beta={args.beta}, "
                    f"loss_type={objective.loss_types[0]}, "
                    f"cpo_alpha={objective.cpo_alpha})."
                )
            else:
                objective = resolve_preference_objective(
                    "dpo",
                    beta=args.beta,
                    label_smoothing=args.label_smoothing,
                    loss_type=args.loss_type,
                    loss_weights=args.loss_weights,
                    discopop_tau=args.discopop_tau,
                    reference_free=bool(args.reference_free),
                )
                if _reference is None:
                    _reference = self._build_reference(
                        model, resume_provenance=ts.get("preference_reference"),
                    )
                reference_policy, provenance = _reference
                self._preference_reference_provenance = provenance
                _sampling_reference = reference_policy
                loss_fn = (make_dpo_cce_loss_fn(model, objective, reference_policy=reference_policy)
                           if args.use_cce else make_dpo_loss_fn(objective, reference_policy=reference_policy))
                use_cce = hasattr(loss_fn, "_unsloth_cce_backend")
                _main_print(
                    f"Unsloth: Using DPO loss (beta={args.beta}, "
                    f"loss_type={list(objective.loss_types)})."
                )
            self._preference_run_context = PreferenceRunContext(
                model, enabled=bool(getattr(args, "disable_dropout", True)),
            )
            # Not the training loss: that one normalizes across a window.
            if preference_kind == "grpo":
                preference_eval_fn = make_grpo_eval_fn(
                    objective, scorer=loss_fn._unsloth_grpo_scorer,
                )
            else:
                preference_eval_fn = make_preference_eval_fn(
                    objective, reference_policy=_sampling_reference,
                    model=model if args.use_cce else None,
                )
            if isinstance(batches, FinitePreferenceBatchPlan):
                batches.configure_cce_compaction(
                    getattr(loss_fn, "_unsloth_cce_compaction", False), kind=preference_kind,
                )
            elif isinstance(batches, GRPOBatchPlan):
                batches.configure_cce_compaction(getattr(loss_fn, "_unsloth_cce_compaction", False))
        # GRPO scores its reference when it generates, outside the compiled step.
        _reference_compile_state = (
            [] if _sampling_reference is None or preference_kind == "grpo"
            else [_sampling_reference.state]
        )
        _computes_fp16 = _model_computes_in_float16(model)
        _fp16_loss_scaling = getattr(args, "fp16_loss_scaling", None)
        if _fp16_loss_scaling is None:
            _fp16_loss_scaling = _computes_fp16
        _loss_scaler = None
        if _fp16_loss_scaling:
            _loss_scaler = _Float16LossScaler()
            if _resume_loss_scale:
                _loss_scaler.load_state_dict(_resume_loss_scale)
        self._fp16_loss_scaler = _loss_scaler
        if _loss_scaler is not None and _computes_fp16:
            self._loss_scaled_token = _MLX_LOSS_SCALED_TRAINING.set(True)
        _extra_compile_state = [*_reference_compile_state, *([_loss_scaler.state] if _loss_scaler else [])]

        self.callback_handler.optimizer = optimizer
        self.callback_handler.lr_scheduler = getattr(self, "_lr_schedule", None)
        self.callback_handler.processing_class = self.processor or self.tokenizer
        self._ensure_callback_args_compat()
        self._init_callback_state(total_steps, _resume_step, batches)
        # _init_callback_state rebuilds self.state, so seed the callback-visible
        # stateful_callbacks after it.
        self._restore_callback_states(
            getattr(self, "_resume_stateful_callbacks", None) or {}
        )
        if preference_kind == "grpo":
            batches.bind(
                model, self.reward_funcs, trainer_state=self.state,
                reward_weights=args.reward_weights, reference_policy=_sampling_reference,
                rollout_context=_training_patches_paused,
                keep_completions=bool(args.log_completions),
                scorer=loss_fn._unsloth_grpo_scorer,
                step_compiled=lambda: _use_compile,
                vllm_params=self._grpo_vllm_params(batches),
            )

        _compiled_loss_fn = getattr(loss_fn, "_unsloth_compiled_loss_fn", None)

        lora_plus_ratio = args.lora_plus_ratio
        use_lora_plus = lora_plus_ratio > 0
        if use_lora_plus:
            _main_print(f"Unsloth: LoRA+ enabled (ratio={lora_plus_ratio}).")

        embedding_lr = args.embedding_learning_rate
        main_lr = args.learning_rate
        use_embedding_lr = embedding_lr > 0 and main_lr > 0
        embedding_lr_ratio = embedding_lr / main_lr if use_embedding_lr else 1.0
        if use_embedding_lr:
            _main_print(
                f"Unsloth: Embedding LR = {embedding_lr:.2e} "
                f"(ratio={embedding_lr_ratio:.3f} of main LR {main_lr:.2e})."
            )

        _scoped_lr_requested = use_lora_plus or use_embedding_lr

        # Per-group LR via post-update STEP rescale, not gradient scaling:
        # update-normalizing optimizers (AdamW/Lion/Adafactor, Muon rank>=2) are
        # invariant to a constant gradient scale. Rescaling the realized delta
        # (``param = pre + ratio*(post - pre)``) gives effective LR
        # ``ratio*base_lr`` for ANY optimizer, scales the decoupled decay with
        # the step, and adds no optimizer state. Scoped keys: LoRA+ -> lora_b;
        # embedding LR -> the CPT full-module keys, else a literal fallback.
        _cpt_full_keys = getattr(
            model, "_unsloth_cpt_full_module_weight_keys", None) or set()

        def _scoped_step_ratio(name):
            # mlx-lm may wrap the LoRA halves in nn.Linear children, flattening
            # lora_b to `...lora_b.weight`.
            if use_lora_plus and (
                name == "lora_b" or name.endswith(".lora_b")
                or name == "lora_b.weight" or name.endswith(".lora_b.weight")
            ):
                return lora_plus_ratio
            if use_embedding_lr:
                if name in _cpt_full_keys:
                    return embedding_lr_ratio
                _seg = name.split(".")
                if (len(_seg) >= 2 and _seg[-1] == "weight"
                        and _seg[-2] in ("embed_tokens", "lm_head")):
                    return embedding_lr_ratio
            return None

        # The trainable set is fixed after get_peft_model, so classify once.
        _scoped_ratios = {}
        if _scoped_lr_requested:
            for name, _value in tree_flatten(model.trainable_parameters()):
                r = _scoped_step_ratio(name)
                # ratio == 1.0 is a no-op; skip it so nothing large is snapshotted.
                if r is not None and r != 1.0:
                    _scoped_ratios[name] = r
        # A no-op ratio then neither snapshots anything nor disables the fast path.
        _needs_step_rescale = bool(_scoped_ratios)

        def _snapshot_scoped_params():
            """Pre-update values + ratio per scoped leaf, captured before
            decoupled decay so the rescale scales the decay too."""
            if not _scoped_ratios:
                return {}
            snap = {}
            for name, value in tree_flatten(model.trainable_parameters()):
                r = _scoped_ratios.get(name)
                if r is not None:
                    snap[name] = (value, r)
            return snap

        def _rescale_scoped_params(snap):
            if not snap:
                return
            live = dict(tree_flatten(model.trainable_parameters()))
            updates = []
            for name, (pre, ratio) in snap.items():
                post = live[name]
                r = mx.array(ratio, dtype=mx.float32).astype(post.dtype)
                updates.append((name, pre + r * (post - pre)))
            model.update(tree_unflatten(updates))

        (
            max_grad_norm,
            max_grad_value,
            max_grad_leaf_norm,
            _grad_clip_mode,
        ) = _resolve_mlx_grad_clipping(args)
        _raw_mgln = getattr(args, "max_grad_leaf_norm", None)
        if max_grad_value > 0:
            conflicts = []
            if float(getattr(args, "max_grad_norm", 0.0) or 0.0) > 0:
                conflicts.append("max_grad_norm")
            if _raw_mgln is not None and float(_raw_mgln or 0.0) > 0:
                conflicts.append("max_grad_leaf_norm")
            if conflicts:
                _main_print(
                    "Unsloth: max_grad_value is elementwise and overrides "
                    f"{', '.join(conflicts)}."
                )
        elif (
            max_grad_leaf_norm > 0
            and float(getattr(args, "max_grad_norm", 0.0) or 0.0) > 0
        ):
            _main_print(
                "Unsloth: max_grad_leaf_norm is enabled; ignoring "
                "max_grad_norm to avoid double clipping."
            )
        _clip_grad_value = max_grad_value > 0
        _clip_grad_leaf_norm = max_grad_leaf_norm > 0
        # Construction-time Python constant: selects one of two step-graph
        # shapes for the whole run. Never a runtime or mx.array condition —
        # that would add a report/no-report compile trace signature.
        _report_grad_norm = bool(getattr(args, "report_grad_norm", False))
        _compute_report_norm = _report_grad_norm and max_grad_norm <= 0
        state = [
            live_state(model), optimizer.state, mx.random.state,
            *_extra_compile_state,
        ]
        _layer_prefix = _layer_path_prefix(model)
        # State created lazily inside the first compiled step raises that step's peak;
        # init keeps resumed entries. On failure keep today's lazy init.
        try:
            optimizer.init(model.trainable_parameters())
            mx.eval(optimizer.state)
        except Exception:
            pass
        state[1] = optimizer.state
        # grad_accum==1 fast path: only for unclipped updates, since
        # clip_grad_norm can spike peak memory on bf16 VLM runs.
        _direct_single_step_update = (
            grad_accum == 1 and
            distributed_world_size <= 1 and
            not _needs_step_rescale and
            max_grad_norm <= 0 and
            not _clip_grad_value and
            not _clip_grad_leaf_norm
        )

        _restore_storage_after_norm_clip = max_grad_norm > 0
        _restorable_storage_names = (
            {
                name
                for name, _value in tree_flatten(model.trainable_parameters())
                if not self._is_norm_parameter_name(name)
                and not self._is_lora_parameter_name(name)
            }
            if _restore_storage_after_norm_clip
            else set()
        )

        def _trainable_storage_dtypes():
            # Per update, not once: a forward may widen a leaf (Gemma 3n AltUp coefs -> fp32); narrowing it drops updates.
            if not _restorable_storage_names:
                return None
            return {
                name: value.dtype
                for name, value in tree_flatten(model.trainable_parameters())
                if name in _restorable_storage_names
            }

        def _restore_trainable_storage_dtypes(storage_dtypes):
            """Keep norm-clipped MLX updates from promoting base params."""
            if not storage_dtypes:
                return
            recast = []
            needs_update = False
            for name, value in tree_flatten(model.trainable_parameters()):
                dtype = storage_dtypes.get(name)
                if dtype is not None and value.dtype != dtype:
                    value = value.astype(dtype)
                    needs_update = True
                recast.append((name, value))
            if needs_update:
                model.update(tree_unflatten(recast))

        def _grad_leaf_scale(name, safe_toks_f, clip_scale=None, dtype=None):
            """Return the scalar applied to one grad leaf before update.

            Pass ``dtype`` (the leaf grad's dtype) so an fp32 scale doesn't
            promote a bf16/fp16 grad tree to fp32 (which would force
            optimizer.update to promote params/m/v too).
            """
            scale = mx.array(1.0, dtype=mx.float32) / safe_toks_f
            # Scoped ratios are NOT applied here: gradient scaling is a near
            # no-op under update-normalizing optimizers (see the step rescale).
            if clip_scale is not None:
                scale = scale * clip_scale
            if dtype is not None and scale.dtype != dtype:
                scale = scale.astype(dtype)
            return scale

        # Gate inside the donated update; snapshot/restore if a scoped rescale follows or the optimizer is unwrapped.
        _ls_fused_gate = (
            _loss_scaler is not None
            and getattr(getattr(optimizer, "apply_single", None), "_unsloth_gated", False)
            and not _needs_step_rescale
        )

        def _loss_scale_finite(grad):
            """Check the raw grads before any clipping: value clipping would turn inf into a finite value."""
            return None if _loss_scaler is None else _Float16LossScaler.all_finite(grad)

        def _loss_scale_begin(finite):
            if finite is None:
                return None
            if _ls_fused_gate:
                optimizer._unsloth_update_gate = finite
                return finite, None, optimizer.state["step"]
            return finite, (_shallow_tree_copy(model.trainable_parameters()), _shallow_tree_copy(optimizer.state)), None

        def _loss_scale_commit(snap):
            if snap is None:
                return
            finite, before, step_before = snap
            if before is None:
                optimizer._unsloth_update_gate = None
                optimizer.state["step"] = mx.where(finite, optimizer.state["step"], step_before)
            else:
                params_before, opt_before = before
                model.update(tree_map(lambda n, o: mx.where(finite, n, o).astype(n.dtype),
                                      model.trainable_parameters(), params_before))
                _select_tree_inplace(finite, optimizer.state, opt_before, optimizer)
            _loss_scaler.advance(finite)

        def _apply_update(grad, toks_f):
            """Scale accumulated grads by supervised-token count, apply the
            selected clipping mode, and update. Global-norm clipping reports
            its pre-clip norm; other modes report the same norm only when
            ``report_grad_norm`` opts in (default: no reporting reduction).
            """
            if distributed_world_size > 1:
                grad = self._distributed_sum_gradient_tree(grad)
                toks_f = self._distributed_all_sum(toks_f)
                if int(toks_f.item()) == 0:
                    return None
            safe_toks_f = mx.maximum(
                toks_f, mx.array(1.0, dtype=mx.float32)
            )
            flat_grad = tree_flatten(grad)
            grad_norm = None
            final_items = []
            for name, value in flat_grad:
                scaled = value * _grad_leaf_scale(
                    name, safe_toks_f, None, value.dtype
                )
                final_items.append((name, scaled))
            final_grad = tree_unflatten(final_items)
            _ls_finite = _loss_scale_finite(final_grad)
            if max_grad_norm > 0:
                final_grad, grad_norm = _clip_grad_norm_fp32(
                    final_grad, max_norm=max_grad_norm
                )
            elif _compute_report_norm:
                grad_norm = _global_grad_norm_fp32(final_grad)
            if _clip_grad_value:
                final_grad = _clip_grad_by_value(final_grad, max_grad_value)
            if _clip_grad_leaf_norm:
                final_grad = _clip_grad_by_leaf_norm(final_grad, max_grad_leaf_norm)
            # Snapshot BEFORE decay so the rescale covers decay + optimizer step.
            _scoped_snap = _snapshot_scoped_params() if _needs_step_rescale else None
            _storage_dtypes = _trainable_storage_dtypes()
            _ls_snap = _loss_scale_begin(_ls_finite)
            # Coupled (SGD) decay folds into the post-clip grad so it feeds
            # momentum; decoupled (AdamW-family) decay shrinks params directly.
            final_grad = self._apply_coupled_weight_decay(model, final_grad)
            self._apply_manual_weight_decay(model, optimizer, final_grad)
            optimizer.update(model, final_grad)
            if _scoped_snap:
                _rescale_scoped_params(_scoped_snap)
            _loss_scale_commit(_ls_snap)
            _restore_trainable_storage_dtypes(_storage_dtypes)
            return grad_norm

        def _apply_update_direct(grad, toks_f):
            """Fast exact path for ``grad_accum == 1`` with no per-leaf scaling.

            The raw grads already are the per-token average, so skip the
            ``*ntoks`` then ``/ntoks`` round-trip (which only promotes the tree
            to float32 and spikes peak memory) and clip/update directly.
            """
            grad_norm = None
            _ls_finite = _loss_scale_finite(grad)
            if max_grad_norm > 0:
                grad, grad_norm = _clip_grad_norm_fp32(grad, max_norm=max_grad_norm)
            elif _compute_report_norm:
                # Report the exact value the accumulated path computes by
                # emulating its token multiply/divide round-trip on a copy
                # used only for the norm; the fast-path update itself stays on
                # the raw gradients (reporting must not change numerics).
                safe_toks_f = mx.maximum(toks_f, mx.array(1.0, dtype=mx.float32))
                inv_toks = mx.array(1.0, dtype=mx.float32) / safe_toks_f
                def _rounded_for_norm(g):
                    if g.dtype == mx.float16:
                        # fp16 cannot represent token counts >= 65520 (the
                        # cast turns inf, zero grads nan): weight fp16 leaves
                        # in fp32 — exact norm rather than a rounding match.
                        return g.astype(mx.float32) * toks_f * inv_toks
                    return (g * toks_f.astype(g.dtype)) * inv_toks.astype(g.dtype)

                rounded = tree_map(_rounded_for_norm, grad)
                grad_norm = _global_grad_norm_fp32(rounded)
            if _clip_grad_value:
                grad = _clip_grad_by_value(grad, max_grad_value)
            if _clip_grad_leaf_norm:
                grad = _clip_grad_by_leaf_norm(grad, max_grad_leaf_norm)
            _storage_dtypes = _trainable_storage_dtypes()
            _ls_snap = _loss_scale_begin(_ls_finite)
            grad = self._apply_coupled_weight_decay(model, grad)
            self._apply_manual_weight_decay(model, optimizer, grad)
            optimizer.update(model, grad)
            _loss_scale_commit(_ls_snap)
            _restore_trainable_storage_dtypes(_storage_dtypes)
            return grad_norm

        def _loss_and_grad(batch_data):
            compute = (
                _compiled_loss_fn
                if _use_compile and _compiled_loss_fn is not None
                else loss_fn
            )
            batch = (batch_data,) if isinstance(batch_data, dict) else batch_data
            # Only trainable parameters are traced: any array argument, the model's frozen weights or the batch, would
            # make mx.compile helpers in a frozen vision tower (Gemma 4's attention) skip their cached graphs, unlike
            # GRPO's old log-probs.
            if _loss_scaler is None:
                return nn.value_and_grad(model, lambda: compute(model, *batch))()
            scale = _loss_scaler.state["scale"]

            def _scaled():
                out = compute(model, *batch)
                return (out[0] * scale.astype(out[0].dtype),) + tuple(out[1:])

            out, grad = nn.value_and_grad(model, _scaled)()
            inv = 1.0 / scale
            grad = tree_map(lambda g: (g.astype(mx.float32) * inv).astype(g.dtype), grad)
            return (out[0] / scale.astype(out[0].dtype),) + tuple(out[1:]), grad

        def _accumulate_weighted_grad(grad, toks_f, prev_state):
            """Accumulate token-weighted grads without distributed collectives."""
            if prev_state is not None:
                prev_grad, prev_toks = prev_state
                # stop_gradient: accumulated grads are state, not something to
                # differentiate through; keeps CCE-style VJPs from corrupting
                # the carried bf16 accumulation graph.
                prev_grad = tree_map(mx.stop_gradient, prev_grad)
                prev_toks = mx.stop_gradient(prev_toks)
                grad = tree_map(
                    lambda g, p: p + g * toks_f.astype(g.dtype),
                    grad, prev_grad,
                )
                toks_f = toks_f + prev_toks
            else:
                grad = tree_map(
                    lambda g: g * toks_f.astype(g.dtype),
                    grad,
                )
            return grad, toks_f

        def _scored(batch_data):
            """``stats`` is None for every SFT and VLM loss, which report none."""
            scored, grad = _loss_and_grad(batch_data)
            stats = scored[2] if len(scored) > 2 else None
            return scored[0], scored[1], stats, grad

        def _local_grad_step(batch_data, prev_state):
            """Local loss/grad accumulation step, safe to compile under DDP."""
            lvalue, toks, stats, grad = _scored(batch_data)
            toks_f = toks.astype(mx.float32)
            grad, toks_f = _accumulate_weighted_grad(grad, toks_f, prev_state)
            # Carried as state across loop iterations, or reduced eagerly
            # outside mx.compile under DDP.
            grad = tree_map(mx.stop_gradient, grad)
            toks_f = mx.stop_gradient(toks_f)
            return lvalue, toks, stats, (grad, toks_f)

        _layers = _get_transformer_layers(model) or ()
        _num_layers = len(_layers)
        _keep_layers = None
        if _num_layers and distributed_world_size <= 1 and gradient_checkpointing_applied(model):
            _limit_gb = getattr(self, "_memory_limits_applied", {}).get("memory_limit_gb", 0.0)
            # Full logits, fp32 layers and compiled losses are measured, not estimated.
            _estimable = use_cce and _compiled_loss_fn is None and not computes_in_fp32(_layers[0])
            _keep_layers = KeepLayers(
                _num_layers, keep_layers_setting(), memory_budget(1e9 * _limit_gb), _attention_heads(model),
                layer_sizes(getattr(model, "_config", None)) if _estimable else None, trained_bytes(model),
            )
            if _keep_layers.fixed == 0:
                _keep_layers = None
        self._keep_layers = _keep_layers

        # `kept` is a constant of the compiled step, so each count compiles its own.
        def step_fn(batch_data, prev_state, do_update, kept=0):
            with checkpointed_layers(_num_layers - kept):
                lvalue, toks, stats, grad = _scored(batch_data)

            if _direct_single_step_update:
                grad_norm = _apply_update_direct(grad, toks.astype(mx.float32))
                return lvalue, toks, stats, None, grad_norm

            toks_f = toks.astype(mx.float32)
            grad_norm = mx.array(0.0, dtype=mx.float32)
            grad, toks_f = _accumulate_weighted_grad(grad, toks_f, prev_state)

            if do_update:
                grad_norm = _apply_update(grad, toks_f)
                return lvalue, toks, stats, None, grad_norm

            grad = tree_map(mx.stop_gradient, grad)
            toks_f = mx.stop_gradient(toks_f)
            return lvalue, toks, stats, (grad, toks_f), None

        def _skipped_grpo_step(stats, prev_state, do_update):
            """step_fn for a GRPO micro-step whose gradient is exactly zero: it still counts its one micro-step."""
            toks = mx.array(1, dtype=mx.int32)
            if prev_state is None:
                grad, toks_f = tree_map(mx.zeros_like, model.trainable_parameters()), toks.astype(mx.float32)
            else:
                grad, toks_f = prev_state[0], prev_state[1] + 1
            loss, stats = mx.array(0.0, dtype=mx.float32), mx.array(stats)
            if not do_update:
                return loss, toks, stats, (grad, toks_f), None
            update = _apply_update_direct if _direct_single_step_update else _apply_update
            return loss, toks, stats, None, update(grad, toks_f)

        _compile_decision = getattr(self, "_compile_decision", None)
        _use_compile = (
            compile_policy.mode != "eager"
            and _shape_guard_compile_allowed
        )
        _ddp_compile_local_grad = _use_compile and distributed_world_size > 1
        if is_vlm and _use_compile:
            qual = getattr(model, "_unsloth_compile_qualification", None) or get_compile_qualification(model)
            if qual is not None:
                model._unsloth_compile_qualification = qual
            # The loss factory can fall back from CCE after the decision was made.
            if _compile_decision is None or (
                _compile_decision.enabled and args.use_cce and not use_cce
            ):
                _compile_decision = resolve_training_compile(
                    model, policy=compile_policy, args=args, use_cce=bool(use_cce),
                )
            model._unsloth_compile_decision = _compile_decision
            if getattr(args, "compile_trace", True):
                self._compile_trace = getattr(self, "_compile_trace", None) or trace_compile_application(
                    model,
                    policy=compile_policy,
                    args=args,
                )
                model._unsloth_compile_trace = self._compile_trace
                model._unsloth_compile_explain = explain_compile_support(
                    model,
                    policy=compile_policy,
                    args=args,
                )
            if _compile_decision.should_raise:
                raise ValueError(
                    f"Unsloth: strict mx.compile requested for VLM arch "
                    f"'{_compile_decision.arch}', but compile cannot be enabled "
                    f"({_compile_decision.reason})."
                )
            if not _compile_decision.enabled:
                _main_print(
                    f"Unsloth: mx.compile disabled for VLM arch "
                    f"'{_compile_decision.arch}' during training; using eager mode "
                    f"({_compile_decision.reason})."
                )
                if getattr(model, "_unsloth_compile_explain", None):
                    _main_print("Unsloth: Compile trace summary:")
                    for line in model._unsloth_compile_explain.splitlines():
                        _main_print(f"  {line}")
                _use_compile = False
        _ddp_compile_local_grad = _use_compile and distributed_world_size > 1
        _shape_guard_eager = _compile_shape_guard_report.action == "eager"
        _compile_scope = "fallback_eager" if _shape_guard_eager else "none"
        _compile_fallback_reason = (
            f"shape_guard:{_compile_shape_guard_report.reason}"
            if _shape_guard_eager else None
        )
        _stream_policy = getattr(self, "_mlx_stream_width_policy", None)
        _stream_registry = None
        _stream_scope = "none"
        _stream_capture_stable = True
        if (
            _stream_policy is not None
            and batch_iter is not None
            and _use_compile
            and not _ddp_compile_local_grad
        ):
            # Lazy optimizer state would give one signature two cache entries;
            # init now (keeps resumed state) and refresh the captured, maybe replaced, entry.
            try:
                optimizer.init(model.trainable_parameters())
                state[1] = optimizer.state
            except Exception as _init_error:
                state[1] = optimizer.state
                # Unbounded state reshapes make the cache unboundable: go eager.
                _stream_capture_stable = False
                if _effective_compile_mode(
                    compile_policy, _compile_decision,
                ) == "strict":
                    raise RuntimeError(
                        "Unsloth: strict mx.compile cannot bound compiled "
                        "shapes for a streaming source with this optimizer, "
                        "because its captured state cannot be initialized "
                        f"before the first compiled step ({_init_error})."
                    ) from _init_error
                _main_print(
                    "Unsloth: compiling disabled for this streaming run — "
                    "this optimizer's captured state cannot be initialized "
                    "up front, so compiled shapes could not be bounded."
                )
                _use_compile = False
                _compile_fallback_reason = "stream_capture_unstable"
        _compile_state = state
        class _DDPCompiledLocalGradError(RuntimeError):
            """Marks failures from the compiled DDP local-gradient graph."""

        def _is_compile_exception(exc):
            msg = str(exc).lower()
            return (
                "compile" in msg
                or "primitive" in msg
                or "trace" in msg
            )

        def _compile_fallback_allowed():
            return (
                _compile_decision.fallback_allowed
                if _compile_decision is not None
                else compile_policy.mode != "strict"
            )

        def _strict_compile_error(exc=None, peer=False):
            peer_text = " on a peer rank" if peer else ""
            error = RuntimeError(
                "Unsloth: strict mx.compile was enabled "
                f"and runtime fallback is disabled{peer_text}."
            )
            if exc is not None:
                raise error from exc
            raise error

        _ddp_update_outside_step = distributed_world_size > 1

        def _ddp_eager_local_step_fn(batch_data, prev_state, do_update):
            lvalue, toks, stats, local_state = _local_grad_step(
                batch_data, prev_state,
            )
            return lvalue, toks, stats, local_state, None

        # ml-explore/mlx#4991; checkpointed layers leave it little to drop. Only the environment variable opts out: mlx
        # caches the default of a config read, so an in-process 0 cannot be told from unset.
        _compile_recompute = (
            tuple(map(int, mx.__version__.split(".")[:2])) >= (0, 33)
            and "MLX_COMPILE_RECOMPUTE" not in os.environ
            and not gradient_checkpointing_applied(model)
        )

        _recomputing = recompute_in_backward if _compile_recompute else (lambda fn, captured: fn)

        if _use_compile:
            _uncompiled_step_fn = step_fn
            if _ddp_compile_local_grad:
                _compile_state = [
                    live_state(model), mx.random.state, *_extra_compile_state,
                ]
                _main_print(
                    "Unsloth: mx.compile enabled for MLX DDP local "
                    "loss/gradient accumulation; distributed collectives "
                    "remain eager."
                )
                _compiled_local_grad_step = None
                _compile_setup_error = None
                _compile_setup_abort = None
                try:
                    _compiled_local_grad_step = reads_batch_rows(model, _recomputing(mx.compile(
                        _local_grad_step,
                        inputs=_compile_state,
                        outputs=_compile_state,
                    ), _compile_state))
                except BaseException as e:
                    # Ordinary failures fall back to eager, but an interrupt
                    # must abort through the consensus instead of silently
                    # downgrading the run.
                    if isinstance(e, Exception):
                        _compile_setup_error = e
                    else:
                        _compile_setup_abort = e
                _setup_base = distributed_world_size + 1
                _setup_status = self._distributed_status_mask(
                    (1 if _compile_setup_error is not None else 0)
                    + _setup_base * (1 if _compile_setup_abort is not None else 0)
                )
                self._raise_distributed_failure_from_any(
                    (_setup_status // _setup_base) > 0,
                    "compile setup",
                    _compile_setup_abort,
                )
                if (_setup_status % _setup_base) > 0:
                    if not _compile_fallback_allowed():
                        _strict_compile_error(
                            _compile_setup_error,
                            peer=_compile_setup_error is None,
                        )
                    _main_print(
                        "Unsloth: mx.compile failed during setup; "
                        "falling back to eager mode."
                    )
                    _use_compile = False
                    _compile_scope = "fallback_eager"
                    _compile_fallback_reason = "setup_error"
                    step_fn = _uncompiled_step_fn
                    _ddp_compile_local_grad = False
                    _compiled_local_grad_step = None

                def _ddp_compiled_step_fn(batch_data, prev_state, do_update):
                    try:
                        lvalue, toks, stats, local_state = (
                            _compiled_local_grad_step(batch_data, prev_state)
                        )
                        mx.eval(
                            _compile_state,
                            lvalue,
                            toks,
                            local_state[0],
                            local_state[1],
                            *(() if stats is None else (stats,)),
                        )
                    except Exception as e:
                        if _is_compile_exception(e):
                            raise _DDPCompiledLocalGradError(str(e)) from e
                        raise
                    return lvalue, toks, stats, local_state, None

                if _use_compile:
                    step_fn = _ddp_compiled_step_fn
                    _compile_scope = "ddp_local_grad"
            else:
                try:
                    step_fn = reads_batch_rows(model, _recomputing(mx.compile(step_fn, inputs=state, outputs=state), state))
                except (ValueError, RuntimeError, TypeError) as e:
                    if not _compile_fallback_allowed():
                        _strict_compile_error(e)
                    _main_print(
                        "Unsloth: mx.compile failed during setup; "
                        "falling back to eager mode."
                    )
                    step_fn = _uncompiled_step_fn
                    _use_compile = False
                    _compile_scope = "fallback_eager"
                    _compile_fallback_reason = "setup_error"
                else:
                    _compile_scope = "full_step"

        if _ddp_update_outside_step and not _ddp_compile_local_grad:
            step_fn = _ddp_eager_local_step_fn

        eval_batches = None
        # (split_name, prompt_text, prompt_token_ids), filled by the plan
        # builder's own pass so the eval dataset is never read twice.
        _generation_source = []

        _samples_prompts = bool(getattr(args, "generate_during_eval", False))
        _generation_budget = {}

        def _format_preference_split(split_name, split):
            """Format a preference split's rows here, so the plan is told not to.

            One call per row, whatever else reads the split: a formatting_func
            that varies between calls, or consumes what it is given, would
            otherwise have one example sampled and a different one scored. Only
            the preference plan hands its formatting over; every other eval path
            formats inside its own builder, so this wraps nothing they see --
            it would format their rows a second time and hide a sized dataset
            behind a generator.
            """
            if _samples_prompts:
                _generation_budget[split_name] = [
                    0, int(args.num_generation_prompts),
                ]
            # The plan builder iterates to exhaustion, so hold the split to the
            # length it declares: a longer one scores unvalidated rows, an
            # endless one hangs.
            try:
                expected = len(split)
            except (TypeError, AttributeError):
                expected = None
            seen = 0
            for raw in split:
                if expected is not None and seen >= expected:
                    raise ValueError(
                        "Unsloth MLX preference: the eval dataset yielded more "
                        f"rows than the {expected} it declares."
                    )
                seen += 1
                yield (
                    self.formatting_func(raw)
                    if self.formatting_func is not None else raw
                )
            if expected is not None and seen != expected:
                raise ValueError(
                    f"Unsloth MLX preference: the eval dataset yielded {seen} "
                    f"rows but declares {expected}."
                )

        def _capture_generation_prompt(split_name, prompt_text):
            """Keep a sampler prompt from the rendering the scorer already did.

            Rendering is not required to be a pure function of the row -- a chat
            template may carry state -- so the prompt that is sampled is the one
            the scorer rendered, not a second rendering of the same row. Keeping
            text and token ids rather than the row is what makes that safe: an
            iterable is free to yield one row object it rewrites every time, and
            sampling reads these only once the pass has finished.
            """
            budget = _generation_budget.get(split_name)
            if budget is None or budget[0] >= budget[1]:
                return
            budget[0] += 1
            try:
                encoded = encode_generation_prompt_text(
                    self.tokenizer, prompt_text,
                    max_seq_length=args.max_seq_length,
                    max_new_tokens=args.generation_max_tokens,
                )
            except ValueError:
                # An empty recovery still trains, so free the slot, do not fail.
                budget[0] -= 1
                return
            _generation_source.append((split_name,) + encoded)
        text_completion_only_loss = _text_completion_only_loss_arg(args)
        text_assistant_only_loss = _text_assistant_only_loss_arg(args)

        _precompute_reference = _sampling_reference is not None and bool(
            getattr(args, "precompute_ref_log_probs", False)
        )
        _precompute_chunk = (
            getattr(args, "precompute_ref_batch_size", None)
            if _precompute_reference else None
        )

        def _precompute_eval_reference(plans, eval_batch_size):
            plans = list(plans.values()) if isinstance(plans, dict) else [plans]
            paused = pause_mlx_training_patches()
            was_training = getattr(model, "training", True)
            model.eval()
            try:
                for plan in plans:
                    precompute_reference_logps(
                        plan, model, _sampling_reference,
                        batch_size=int(_precompute_chunk or eval_batch_size),
                        scorer=getattr(preference_eval_fn, "_unsloth_cce_reference_scorer", None),
                    )
            finally:
                model.train(was_training)
                resume_mlx_training_patches(paused)
            if not _samples_prompts:
                _sampling_reference.release()

        def _prepare_eval_batches():
            """Materialize eval batches the first time evaluation is requested.

            Deferred so a callback can request evaluation even when the static
            eval cadence is off. Every rank enters this together (the eval
            control flag is rank-synced), so the collective create_batches call
            stays in lockstep.
            """
            nonlocal eval_batches
            if eval_batches is not None or self.eval_dataset is None:
                return eval_batches
            eval_batch_size = (
                getattr(args, "per_device_eval_batch_size", None)
                or args.per_device_train_batch_size
            )
            _labeled_eval = getattr(self, '_eval_batches_labeled', None)
            if _labeled_eval is not None:
                eval_batches = _labeled_eval
            else:
                def _create_eval_batches(eval_dataset, _split_name=None):
                    """Build evaluation batches for one dataset split."""
                    if self.preference_kind == "grpo":
                        plan = create_grpo_eval_plan(
                            eval_dataset, self.tokenizer,
                            num_generations=args.num_generations, batch_size=eval_batch_size,
                            sampling=grpo_sampling(args), score_temperature=args.temperature,
                            max_seq_length=args.max_seq_length, scale_rewards=args.scale_rewards,
                            mask_truncated_completions=args.mask_truncated_completions,
                            with_reference=self._uses_reference(args),
                            max_prompt_length=args.max_prompt_length, seed=args.seed,
                            sample_weighting=grpo_sample_weighting(args), **self._grpo_vision_options(),
                        )
                        plan.bind(
                            model, self.reward_funcs, trainer_state=self.state,
                            reward_weights=args.reward_weights,
                            reference_policy=_sampling_reference,
                            rollout_context=_training_patches_paused,
                            keep_completions=bool(args.log_completions),
                            scorer=loss_fn._unsloth_grpo_scorer,
                            vllm_params=self._grpo_vllm_params(plan),
                        )
                        return plan
                    prompt_sink = (
                        (lambda text, _n=_split_name: _capture_generation_prompt(_n, text))
                        if _samples_prompts else None
                    )
                    if self.preference_kind == "kto":
                        # TRL pairs eval KL rows in chunks of the train batch size.
                        return create_kto_batch_plan(
                            _format_preference_split(_split_name, eval_dataset),
                            self.tokenizer,
                            batch_size=eval_batch_size,
                            kl_batch_size=args.per_device_train_batch_size,
                            length_policy=self._preference_length_policy(args),
                            with_kl=self._kto_objective(args).with_kl,
                            num_epochs=1,
                            grad_accum=1,
                            append_eos=bool(args.append_eos),
                            prompt_sink=prompt_sink,
                            images_from=(eval_dataset, self.formatting_func),
                            **self._preference_vision_options(),
                        )
                    if self.preference_kind:
                        # Sequential, so every evaluation scores the same
                        # batches in the declared order. grad_accum=1 leaves each
                        # batch's normalizers describing only itself.
                        return create_preference_batch_plan(
                            _format_preference_split(_split_name, eval_dataset),
                            self.tokenizer,
                            batch_size=eval_batch_size,
                            length_policy=self._preference_length_policy(args),
                            num_epochs=1,
                            grad_accum=1,
                            preserve_dataset_order=True,
                            seed=args.seed,
                            append_eos=bool(args.append_eos),
                            formatting_func=None,
                            prompt_sink=prompt_sink,
                            images_from=(eval_dataset, self.formatting_func),
                            shared_prompt_ratio=self._shared_prompt_ratio(args),
                            shared_prompt_notices=self._shared_prompt_notices,
                            **self._preference_vision_options(),
                        )
                    if is_vlm:
                        if not _vlm_has_sized_index_space(eval_dataset):
                            raise ValueError(
                                "Unsloth MLX VLM: unsized streaming eval "
                                "datasets are not supported yet. Provide a "
                                "sized (__len__ + __getitem__) eval dataset; "
                                "lazy VLM evaluation is a planned follow-up."
                            )
                        processor = self._resolve_vlm_processor()
                        config = getattr(self.model, "_config", {})
                        _vlm_mask_fn = getattr(self, '_vlm_response_mask_fn', None)
                        return create_vlm_batches(
                            dataset=eval_dataset,
                            processor=processor,
                            config=config,
                            batch_size=eval_batch_size,
                            max_seq_length=args.max_seq_length,
                            image_size=getattr(args, "image_size", None),
                            seed=args.seed,
                            response_mask_fn=_vlm_mask_fn,
                            formatting_func=self.formatting_func,
                            completion_only_loss=text_completion_only_loss,
                            comm_group=self.distributed_world,
                            distributed_pad_mode="empty",
                        )
                    return self._create_text_eval_batches(
                        eval_dataset,
                        eval_batch_size,
                        text_completion_only_loss,
                        text_assistant_only_loss,
                    )

                def _create_every_eval_split():
                    """Build every eval split, in the order the user declared."""
                    if isinstance(self.eval_dataset, dict):
                        return {
                            key: _create_eval_batches(self.eval_dataset[key], key)
                            for key in self.eval_dataset
                        }
                    return _create_eval_batches(self.eval_dataset, None)

                if is_vlm or self.preference_kind:
                    # A preference plan is built at the first evaluation, with
                    # training already running, so these builds would otherwise
                    # consume draws a training batch is owed. One preservation
                    # spans every split: one per split would restore the same
                    # snapshot before each and replay one draw sequence for all.
                    # Only the process-global RNGs are spanned, so state held
                    # privately -- by the processor, or a user's
                    # response_mask_fn -- still advances here.
                    with _preserved_preprocessing_rng():
                        eval_batches = _create_every_eval_split()
                else:
                    eval_batches = _create_every_eval_split()
                if _precompute_reference:
                    _precompute_eval_reference(eval_batches, eval_batch_size)
            self.callback_handler.eval_dataloader = eval_batches
            _eval_steps = int(getattr(self.state, "eval_steps", 0) or 0)
            if eval_batches and _eval_steps > 0:
                lazy_eval = isinstance(eval_batches, _MLXLazyEvalBatchView) or (
                    isinstance(eval_batches, dict)
                    and any(
                        isinstance(value, _MLXLazyEvalBatchView)
                        for value in eval_batches.values()
                    )
                )
                if lazy_eval:
                    # A lazy view has no length to report.
                    _main_print(
                        f"Unsloth: Eval enabled every {_eval_steps} steps "
                        "(lazy text batches)."
                    )
                else:
                    eval_batch_count = (
                        sum(len(value) for value in eval_batches.values())
                        if isinstance(eval_batches, dict) else len(eval_batches)
                    )
                    _main_print(
                        f"Unsloth: Eval enabled every {_eval_steps} steps "
                        f"({eval_batch_count} eval batches)."
                    )
            return eval_batches

        if _precompute_reference:
            _train_chunk = int(_precompute_chunk or args.per_device_train_batch_size)
            precompute_reference_logps(
                batches, model, _sampling_reference, batch_size=_train_chunk,
                scorer=getattr(loss_fn, "_unsloth_cce_reference_scorer", None),
            )
            if self.eval_dataset is None and not _samples_prompts:
                _sampling_reference.release()
            _main_print(
                "Unsloth: precomputed the reference log probabilities "
                f"({len(batches.rows)} training rows, {_train_chunk} "
                f"{'rows' if preference_kind == 'kto' else 'pairs'} per chunk)."
            )

        def _fire(event, **kwargs):
            """Dispatch an HF callback event on every rank, like HF Trainer.

            HF invokes callbacks per process and expects host I/O to self-gate
            on state.is_world_process_zero (seeded per rank in
            _init_callback_state, same as on_init_end). Dispatching on rank 0
            alone leaves the peers' process-local training state un-mutated: an
            on_pre_optimizer_step callback overriding optimizer.learning_rate
            would update rank 0 only, so the peers apply the same all-reduced
            gradient with a different LR and the replicas silently diverge.
            Control-flag divergence is reconciled by the caller (_sync_stop for
            the stop flag, _distributed_sync_control_actions for log/eval/save).

            A callback that raises on one rank must not unwind that rank alone:
            the peers would return here and hang at the next collective. Route
            the failure through the distributed consensus path (all ranks call
            _fire in lockstep) so every rank aborts with the original error
            surfaced. Single-process keeps re-raising the original exception
            unchanged.

            Interrupts (KeyboardInterrupt/SystemExit and any other
            BaseException) are captured for the same reason the evaluation,
            batch-fetch and checkpoint paths capture them: a rank-local Ctrl-C
            delivered while a rank is inside a callback -- ordinary with a
            stock host-I/O callback that self-gates on is_world_process_zero,
            so only one rank spends time in it -- would otherwise skip the
            consensus below and strand the peers inside it with no timeout and
            no way to signal them out. _raise_distributed_failure_from_any
            re-raises a non-Exception unwrapped and without mutating trainer
            state, so the interrupted rank still exits with the original
            interrupt.
            """
            call_error = None
            try:
                self.control = self.callback_handler.call_event(
                    event, args, self.state, self.control, **kwargs,
                )
            except BaseException as e:
                call_error = e
            if distributed_world_size > 1:
                self._raise_distributed_failure(
                    call_error is not None,
                    f"{event} callback",
                    call_error,
                )
            elif call_error is not None:
                raise call_error

        def _sync_stop():
            """Propagate a callback stop request to every rank in lockstep.

            _sync_callback_stop copies control.should_training_stop into
            stop_requested on rank 0; _distributed_should_stop all-reduces the
            OR of stop_requested so no rank is left spinning while rank 0 exits.
            """
            self._sync_callback_stop()
            return self._distributed_should_stop()

        def _sync_epoch_stop():
            """OR-reduce control.should_epoch_stop across ranks (the epoch-scoped
            analogue of _sync_stop). Every rank sees the same result, so when the
            honoring below skips the rest of the epoch each rank skips the same
            micro-batches and DDP stays in lockstep."""
            return self._distributed_any_flag(self.control.should_epoch_stop)

        self.callback_handler.train_dataloader = batches if batches is not None else batch_iter
        self.control.should_training_stop = False
        _watch_mode = self._suppress_torch_only_wandb_watch()
        if _watch_mode:
            _main_print(
                f"Unsloth: WANDB_WATCH={_watch_mode} needs a Torch module, so "
                "gradient/parameter watching is off for this MLX run."
            )
        try:
            _fire("on_train_begin")
        finally:
            self._restore_wandb_watch(_watch_mode)
        _sync_stop()

        features = []
        if is_vlm:
            features.append("VLM")
        if use_cce and (_compiled_loss_fn is None or _use_compile):
            features.append("CCE")
        if args.gradient_checkpointing:
            features.append("GC")
        if _use_compile:
            features.append(
                "compile"
                if _compile_scope == "full_step"
                else f"compile={_compile_scope}"
            )
            if _compile_recompute:
                features.append("recompute")
        elif _compile_decision is not None:
            features.append(f"compile={_compile_decision.support_state}")
        if use_lora_plus:
            features.append(f"LoRA+(r={lora_plus_ratio})")
        features.append(f"LR={args.lr_scheduler_type}")
        resolved_opt = getattr(self, "_resolved_optimizer_name", args.optim)
        if str(resolved_opt).lower() != str(args.optim).lower():
            features.append(f"opt={args.optim}->{resolved_opt}")
        else:
            features.append(f"opt={args.optim}")

        _main_print(
            f"Unsloth: Training for {total_steps} steps, "
            f"BS={args.per_device_train_batch_size}, "
            f"grad_accum={grad_accum}, "
            f"seq_len={args.max_seq_length}"
        )
        _main_print(f"Unsloth: Features: {', '.join(features)}")
        if _compile_decision is not None and _compile_decision.setting_recommendations:
            _main_print("Unsloth: Compile recommendations:")
            for rec in _compile_decision.setting_recommendations:
                _main_print(
                    f"  - {rec.setting}={rec.recommended_value!r}: {rec.reason}"
                )

        model.train()
        # HF's include_num_input_tokens_seen gate: "no"/False (its default, and the
        # one _ensure_callback_args_compat applies) skips input-token counting
        # entirely. The remaining values select the counting MODE ("non_padding"
        # vs "all"/True). Read once so the branch is identical on every rank.
        input_token_mode = getattr(args, "include_num_input_tokens_seen", False)
        # GRPO counts its prompt and completion tokens as it generates, as TRL does.
        track_input_tokens = input_token_mode not in ("no", False) and preference_kind != "grpo"
        # HF reads the pad id off self.processing_class for the "non_padding"
        # fallback; this trainer's processing class is processor-or-tokenizer.
        input_token_pad_id = getattr(
            self.processor or self.tokenizer, "pad_token_id", None,
        ) if track_input_tokens else None
        start_time = time.perf_counter()
        # Metric accumulators are split into a "committed" window (loss/tokens
        # from optimizer steps that have already been APPLIED to the model but not
        # yet logged) and a "pending" window (the micro-batches of the current
        # accumulation window, which have NOT yet updated the model). HF only ever
        # folds a completed optimizer step's loss into the logged tr_loss and never
        # logs a not-yet-applied partial window (_maybe_log_save_evaluate logs only
        # when state.global_step > _globalstep_last_logged, and its last epoch batch
        # is force-applied as an optimizer step). Mirroring that split keeps a forced
        # log (epoch-end / callback) and the post-loop flush emitting only committed
        # metrics, while an abandoned partial window drops only its pending part.
        losses = 0
        n_tokens = 0
        steps = 0
        pending_losses = 0
        pending_n_tokens = 0
        supervised_tokens = 0
        pending_supervised_tokens = 0
        pending_steps = 0
        # Preference metric sums, split like the loss counters; None for SFT/VLM.
        metric_stats = None
        pending_stats = None
        trained_tokens = 0
        train_time = 0
        # Wall clock for the PENDING window, split like the loss/token counters
        # above: charging a forced log the pending micro-batches' time would
        # understate its tokens/s and hide that time from the window that owns it.
        pending_time = 0
        grad_accum_state = None
        accum_progress = 0
        batches_per_epoch = self._callback_batches_per_epoch(batches)
        # A streaming source materializes no `batches`, but a supported streaming
        # num_train_epochs run still has a known epoch length: _prepare_data
        # resolved it into _streaming_epoch_batch_count and rejected any source
        # whose per-pass micro-batches are not divisible by grad_accum, so every
        # boundary lands on an optimizer step. HF drives the epoch lifecycle off
        # exactly this quantity whenever the dataloader reports a length, which an
        # IterableDataset with __len__ does. Without it the epoch events never
        # fired and state.epoch stayed None for the whole run.
        if batches is None and batch_iter is not None and not batches_per_epoch:
            batches_per_epoch = int(
                getattr(self, "_streaming_epoch_batch_count", 0) or 0
            ) or None
        # A length-less stream has no dataset boundaries, but HF still runs ONE
        # conceptual epoch over a synthetic horizon of max_steps * grad_accum, since
        # num_train_epochs = sys.maxsize only means "re-iterate as needed" and its
        # loop body runs once (measured identical on 4.x and 5.x). state.epoch needs
        # the same quantity anyway: WandbCallback.on_save does round(state.epoch, 2)
        # and raises TypeError on None.
        stream_epoch_microbatches = None
        if not batches_per_epoch and batch_iter is not None:
            _stream_max_steps = int(getattr(args, "max_steps", 0) or 0)
            if _stream_max_steps > 0:
                stream_epoch_microbatches = _stream_max_steps * grad_accum
        # Epoch length the CALLBACK lifecycle uses: the real dataset pass when there
        # is one, HF's synthetic horizon otherwise. Deliberately a separate name from
        # batches_per_epoch, because honoring should_epoch_stop skips to the next
        # boundary and for a length-less stream that would drain a producer that
        # cannot replay (HF restarts its iterator instead), so _honor_epoch_stop_skip
        # stays on batches_per_epoch. Equal to it whenever it is set.
        epoch_event_microbatches = batches_per_epoch or stream_epoch_microbatches

        def _run_callback_epoch_begin(epoch_value):
            """Dispatch one epoch-begin event at a dataset boundary (rank 0)."""
            self.state.epoch = epoch_value
            # HF resets should_epoch_stop at on_epoch_begin so a per-epoch stop
            # from a prior epoch does not leak into this one.
            self.control.should_epoch_stop = False
            _fire("on_epoch_begin")
            _sync_stop()

        def _maybe_callback_epoch_begin(microstep):
            """Dispatch epoch-begin at finite dataset boundaries."""
            if (not epoch_event_microbatches
                    or (microstep - 1) % epoch_event_microbatches != 0):
                return False
            _run_callback_epoch_begin(
                (microstep - 1) / epoch_event_microbatches
            )
            return True

        def _maybe_callback_epoch_end(microstep, current_step, grad_norm):
            """Dispatch epoch-end after an optimizer step at a dataset boundary."""
            if (not epoch_event_microbatches
                    or microstep % epoch_event_microbatches != 0):
                return
            self.state.epoch = microstep / epoch_event_microbatches
            # The loop's own "epoch" strategy cadence, raised where HF's flow
            # raises it and folded into the same control flags, so it is a no-op
            # when a DefaultFlowCallback is installed to raise it too.
            self._request_epoch_cadence_actions()
            _fire("on_epoch_end")
            # A rank-dependent on_epoch_end callback can request log/eval/save on
            # a subset; sync before the collective actions so peers stay in lockstep.
            self._distributed_sync_control_actions()
            if self.control.should_log or self.control.should_evaluate or self.control.should_save:
                _run_callback_control_actions(current_step, grad_norm)
            _sync_stop()

        def _run_training_log(current_step, grad_norm):
            """Emit one MLX/HF training log from accumulated loss counters.

            The loss/token totals are all-reduced so every rank logs the same
            global figures. Printing and the native step callbacks run on rank 0;
            on_log fires on every rank and self-gates on is_world_process_zero.
            """
            nonlocal losses, n_tokens, supervised_tokens, steps, train_time, trained_tokens
            nonlocal metric_stats
            # Nothing accumulated since the last log: a callback can force
            # should_log again on a step that already logged, and the accumulators
            # are plain-int 0 after a reset, so .item() below would raise and a real
            # log would divide by zero. Skip like HF, which guards on
            # global_step > _globalstep_last_logged. steps advances identically on
            # every rank, so no rank reaches the all-sum without the others.
            if steps == 0:
                self.control.should_log = False
                return
            metric_losses = self._distributed_all_sum(losses, stream=mx.cpu)
            metric_tokens = self._distributed_all_sum(n_tokens, stream=mx.cpu)
            metric_supervised = self._distributed_all_sum(
                supervised_tokens, stream=mx.cpu,
            )
            mx.eval(metric_losses, metric_tokens, metric_supervised)
            train_loss = (
                (metric_losses / metric_tokens).item()
                if metric_tokens.item() > 0 else 0.0
            )
            local_tok_count = int(supervised_tokens.item())
            tok_count = int(metric_supervised.item())
            optimization_count = int(metric_tokens.item())
            trained_tokens += tok_count
            lr_val = optimizer.learning_rate.item()
            tokens_sec = tok_count / train_time if train_time > 0 else 0
            peak_mem = mx.get_peak_memory() / 1e9

            self._train_loss_history.append(train_loss)
            # metric_losses is already sum(loss * tokens) over the window, so these
            # totals give the exact global mean whatever the boundaries were.
            self._train_loss_token_sum += float(metric_losses.item())
            self._train_loss_token_total += optimization_count
            grad_norm_val = (
                float(grad_norm.item())
                if grad_norm is not None else None
            )
            if grad_norm_val is not None:
                self._grad_norm_history.append(grad_norm_val)
            self._tokens_per_second_history.append(tokens_sec)
            self._peak_memory_history.append(peak_mem)
            self._step_times.append(train_time / steps if steps > 0 else 0)
            self._local_token_count_history.append(local_tok_count)
            self._global_token_count_history.append(tok_count)

            reset_after = getattr(self, '_benchmark_reset_peak_after_step', 0)
            if reset_after > 0 and current_step == reset_after:
                mx.synchronize()
                mx.reset_peak_memory()

            elapsed_total = time.perf_counter() - start_time
            grad_text = (
                f"Grad: {grad_norm_val:.4f} | "
                if grad_norm_val is not None else ""
            )
            scale_text = ""
            if _loss_scaler is not None:
                _ls_now = _loss_scaler.state_dict()
                scale_text = f"Scale: {_ls_now['scale']:g} | " + (
                    f"Skipped: {_ls_now['skipped']} | " if _ls_now["skipped"] else ""
                )
            _main_print(
                f"  Step {current_step}/{total_steps} | "
                f"Loss: {train_loss:.4f} | "
                f"{grad_text}"
                f"{scale_text}"
                f"LR: {lr_val:.2e} | "
                f"Tok/s: {tokens_sec:.0f} | "
                f"Peak: {peak_mem:.2f} GB"
            )

            if is_main_process:
                for cb in self._step_callbacks:
                    try:
                        cb(
                            current_step, total_steps, train_loss, lr_val,
                            tokens_sec, peak_mem, elapsed_total, trained_tokens,
                            grad_norm_val,
                        )
                    except Exception as e:
                        _main_print(f"Unsloth: step callback error: {e}")

            logs = {
                "loss": train_loss,
                "learning_rate": lr_val,
                "tokens_per_second": tokens_sec,
                "peak_memory_gb": peak_mem,
                "trained_tokens": trained_tokens,
            }
            if grad_norm_val is not None:
                logs["grad_norm"] = grad_norm_val
            if metric_stats is not None:
                summed_stats = self._distributed_all_sum(
                    metric_stats, stream=mx.cpu,
                )
                mx.eval(summed_stats)
                logs.update(_preference_report(loss_fn, summed_stats.tolist()))
            if isinstance(batches, GRPOBatchPlan):
                logs.update(batches.pop_metrics())
                if args.log_completions and batches.completions is not None:
                    _main_print(format_completions(
                        batches.completions, current_step, args.num_completions_to_print,
                    ))
            # HF's Trainer.log stamps the epoch onto every payload, so a persisted
            # log_history entry keeps it after state.epoch has moved on.
            if self.state.epoch is not None:
                logs["epoch"] = self.state.epoch
            self.control.should_log = False
            # Every rank appends, like HF Trainer.log: on_log now fires on all
            # ranks, so a peer callback must see the entry it is notified about.
            record = dict(logs)
            record["step"] = self.state.global_step
            self.state.log_history.append(record)
            _fire("on_log", logs=logs)
            # on_log may itself request an eval or save (HF checks
            # should_evaluate/should_save after logging in the same step). Sync now:
            # the caller's should_eval / should_save branches run collective eval +
            # rank-0-guarded saves, so a request raised on a subset of ranks would
            # make those ranks enter _run_eval/_run_checkpoint while the rest skip
            # them and hang at the collective. No-op at world 1.
            self._distributed_sync_control_actions()

            losses = 0
            n_tokens = 0
            supervised_tokens = 0
            steps = 0
            metric_stats = None
            train_time = 0

        def _sample_generations(current_step):
            from .generate import GenerationRequest, generate_batch

            # A temperature > 0 burst advances the global stream by a
            # token-count-dependent amount, which would move the NEFTune noise
            # the next steps draw. Rendering is not in here: the prompts were
            # built during the plan's pass, under the preservation that takes.
            with _preserved_preprocessing_rng():
                labels = [name for name, _text, _ids in _generation_source]
                prompts = [text for _name, text, _ids in _generation_source]
                requests = [
                    GenerationRequest(prompt_token_ids=ids)
                    for _name, _text, ids in _generation_source
                ]
                if not requests:
                    _main_print(
                        "  Gen   eval dataset has no rows to sample; skipping."
                    )
                    self.last_generation_samples = []
                    return

                defaults = self._generation_defaults
                started = time.perf_counter()
                def _decode(label, decode_model):
                    """Decode on every rank, or on none of them.

                    A rank that unwinds never reaches the
                    _distributed_should_stop() collective below and strands its
                    peers, so join a consensus first and skip together.
                    """
                    result = None
                    local_error = None
                    try:
                        result = generate_batch(
                            decode_model, self.tokenizer, requests,
                            defaults=defaults,
                        )
                    except BaseException as error:
                        local_error = error
                    failed_any = self._distributed_any_flag(local_error is not None)
                    if local_error is not None and not isinstance(
                        local_error, Exception
                    ):
                        # Captured only to join the consensus.
                        raise local_error
                    if failed_any:
                        detail = (
                            f"{local_error}" if local_error is not None
                            else "a peer rank failed"
                        )
                        _main_print(
                            f"  Gen   {label} generation failed ({detail}); "
                            "skipping samples for this evaluation."
                        )
                        return None
                    return result

                policy = _decode("policy", model)
                if policy is None:
                    self.last_generation_samples = []
                    return

                reference = None
                if (
                    _sampling_reference is not None
                    and not self._distributed_should_stop()
                ):
                    with _sampling_reference.activate(model) as reference_model:
                        reference = _decode("reference", reference_model)
                    if reference is None:
                        # The policy half alone is indistinguishable from what an
                        # unreferenced objective publishes, hiding the failure.
                        self.last_generation_samples = []
                        return
            elapsed = time.perf_counter() - started

            samples = [
                {
                    "split": labels[index],
                    "prompt": prompts[index],
                    "policy": item.text,
                    "reference": None if reference is None else reference[index].text,
                }
                for index, item in enumerate(policy)
            ]
            self.last_generation_samples = samples
            sampled = sum(len(item.token_ids) for item in policy)
            if reference is not None:
                sampled += sum(len(item.token_ids) for item in reference)
            _main_print(
                f"  Gen   {current_step}/{total_steps} | {len(policy)} prompts | "
                f"{sampled} tokens | {elapsed:.1f}s"
            )
            for index, sample in enumerate(samples):
                # A caller-supplied dict key, no more trusted than the prompt.
                tag = (
                    ""
                    if sample["split"] is None
                    else f" [{_one_line(sample['split'], 32)}]"
                )
                _main_print(f"    {index + 1}{tag} {_one_line(sample['prompt'], 96)}")
                _main_print(f"        policy    {_one_line(sample['policy'], 96)}")
                if sample["reference"] is not None:
                    _main_print(
                        f"        reference {_one_line(sample['reference'], 96)}"
                    )

        def _run_eval(current_step):
            """Run eval and dispatch MLX/HF eval callbacks in DDP lockstep."""
            current_eval_batches = _prepare_eval_batches()
            if not current_eval_batches:
                self.control.should_evaluate = False
                return False
            # Pause the training prefetch producer for the eval: it shares the
            # tokenizer/processor this eval pass re-enters.
            _pf = (
                self._mlx_prefetch_control.get("prefetcher")
                if getattr(self, "_mlx_prefetch_control", None) else None
            )
            if _pf is not None:
                _pf.quiesce()
            _metrics_before_eval = self._last_eval_metrics
            _paused_window = pause_mlx_training_patches()
            try:
                val_loss, ppl = self._evaluate(
                    current_eval_batches, preference_eval_fn or loss_fn,
                    # A preference batch is a tuple even when it carries pixels.
                    is_vlm=is_vlm and not preference_kind,
                )
            finally:
                resume_mlx_training_patches(_paused_window)
                if _pf is not None:
                    _pf.resume()
            model.train()
            # An external cancel makes _evaluate_batch_totals skip every remaining
            # batch, so eval_loss is 0.0 from an evaluation that never ran.
            # Dispatching it resets EarlyStoppingCallback's patience and latches a
            # best watermark no real evaluation can beat, both persisted by
            # _run_checkpoint. Drop it and restore the last real metrics. A
            # CALLBACK stop cannot reach here: it stays in should_training_stop
            # until after this step's actions, so it still gets its evaluation.
            # OR-reduced so a cancel landing on one rank cannot strand its peers
            # in _fire.
            if self._distributed_should_stop():
                self._last_eval_metrics = _metrics_before_eval
                self.control.should_evaluate = False
                return False
            if ppl is None and getattr(loss_fn, "_unsloth_gkd", False):
                _main_print(
                    f"  Eval  {current_step}/{total_steps} | "
                    f"Val Loss (GKD): {val_loss:.4f}"
                )
            elif preference_kind == "grpo":
                # One reward per split: eval_reward, or eval_<split>_reward.
                _rewards = " | ".join(
                    f"{key[len('eval_'):-len('reward')]}Reward: {value:.4f}"
                    for key, value in (self._last_eval_metrics or {}).items()
                    if key.startswith("eval_") and key.endswith("reward")
                )
                _main_print(
                    f"  Eval  {current_step}/{total_steps} | "
                    f"Val Loss: {val_loss:.4f} | {_rewards}"
                )
                if args.log_completions:
                    for _plan in (
                        current_eval_batches.values()
                        if isinstance(current_eval_batches, dict) else (current_eval_batches,)
                    ):
                        if _plan.completions is not None:
                            _main_print(format_completions(
                                _plan.completions, current_step,
                                args.num_completions_to_print,
                            ))
            elif ppl is None:
                # No per-token likelihood to exponentiate.
                _scores = self._last_eval_metrics or {}
                _margin = _scores.get("eval_rewards/margins", float("nan"))
                # KTO rows are unpaired, so there is no accuracy; TRL logs its KL.
                _signal = (
                    f"KL: {_scores.get('eval_kl', float('nan')):.4f}"
                    if preference_kind == "kto" else
                    f"Rewards Acc: {_scores.get('eval_rewards/accuracies', float('nan')):.4f}"
                )
                _main_print(
                    f"  Eval  {current_step}/{total_steps} | "
                    f"Val Loss: {val_loss:.4f} | {_signal} | "
                    f"Margin: {_margin:.4f}"
                )
            else:
                _main_print(
                    f"  Eval  {current_step}/{total_steps} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"Perplexity: {ppl:.2f}"
                )
            if preference_kind and bool(getattr(args, "generate_during_eval", False)):
                # model.train() has already run by here, so without this the
                # sampler decodes under NEFTune noise and dropout, printing text
                # the policy does not produce. TRL samples in its evaluation_loop.
                self.model.eval()
                try:
                    _sample_generations(current_step)
                except Exception as e:
                    # A diagnostic must not take the run down, nor discard the
                    # evaluation that succeeded but is logged only below.
                    _main_print(f"Unsloth: generate_during_eval failed: {e}")
                finally:
                    self.model.train()
            if is_main_process:
                for cb in self._eval_callbacks:
                    try:
                        cb(current_step, val_loss, ppl)
                    except Exception as e:
                        _main_print(f"Unsloth: eval callback error: {e}")

            metrics = self._last_eval_metrics or {}
            # Same epoch stamp. Rebound rather than mutated so the checkpoint's
            # eval_metrics payload stays exactly as evaluated.
            if self.state.epoch is not None:
                metrics = {**metrics, "epoch": self.state.epoch}
            record = dict(metrics)
            record["step"] = self.state.global_step
            self.state.log_history.append(record)
            _fire("on_log", logs=dict(metrics))
            # Clear AFTER the eval on_log and just before on_evaluate, where HF
            # clears it. Clearing earlier lets an on_log callback's fresh
            # should_evaluate=True survive, so a boundary step evaluates twice.
            self.control.should_evaluate = False
            _fire("on_evaluate", metrics=metrics)
            # on_log/on_evaluate may each request a log/eval/save, and HF checks
            # should_save after on_evaluate in the same step. Sync the flags first:
            # both branches run collective code, so a request raised on a subset of
            # ranks would strand the rest. Mirrors the on_log sync in
            # _run_training_log.
            self._distributed_sync_control_actions()
            improved = self._update_callback_best_metric(metrics)
            # save_strategy="best": DefaultFlowCallback never raises this one, so
            # HF's Trainer core decides it right after the evaluation and ASSIGNS
            # rather than ORs (_maybe_log_save_evaluate, 4.x and 5.x alike). The
            # assignment matters: an evaluation that did not improve also clears a
            # save another source requested for this step, which is how "best"
            # writes only improving checkpoints. Rank-consistent without a
            # collective: metrics are all-reduced and best_metric advances
            # identically everywhere.
            if self._best_save_strategy_enabled():
                self.control.should_save = improved
            # An external cancel is OR-reduced here so every rank agrees on
            # stop_requested before the divergent best-model / early-stopping
            # branch in _run_best_tracking, whose rank-0-guarded save would
            # otherwise hang peers. A callback stop from on_step_end / on_evaluate
            # is deliberately NOT latched yet: HF runs _determine_best_metric and
            # writes this step's checkpoint BEFORE honoring should_training_stop,
            # so latching here would make _run_best_tracking (gated on not
            # stop_requested) skip a valid, improving eval and leave
            # load_best_model_at_end restoring a stale model. The caller's tail
            # _sync_stop() applies it after best tracking and the same-step save.
            self._distributed_should_stop()
            return True

        def _run_best_tracking(current_step):
            """Update native best-model + early-stopping state in DDP lockstep."""
            _track = not self.stop_requested and (
                getattr(args, "load_best_model_at_end", False)
                or int(getattr(args, "early_stopping_patience", 0) or 0) > 0
            )
            if not _track:
                return
            _metric_name = self._resolved_best_metric_name()
            _em = self._last_eval_metrics or {}
            if _metric_name not in _em:
                raise ValueError(
                    f"metric_for_best_model={_metric_name!r} not in eval "
                    f"metrics; available: {sorted(_em)}"
                )
            _cur = _em[_metric_name]
            _greater = _resolve_greater_is_better(args)
            _improved = (
                _cur == _cur  # reject NaN: a diverged eval must never be "best"
                and (
                    self._best_metric is None
                    or (_cur > self._best_metric if _greater else _cur < self._best_metric)
                )
            )
            if _improved:
                self._best_metric = _cur
                self._best_step = current_step
                self.state.best_metric = _cur
                self.state.best_global_step = current_step
                self.state.best_model_checkpoint = f"{args.output_dir}/best"
                self._es_patience_counter = 0
                # Bookkeeping runs on every rank to keep early-stopping in
                # lockstep; only rank 0 writes output_dir/best. Sync save
                # failures so a rank-0 error does not hang peers at the next
                # collective.
                best_save_error = None
                if is_main_process:
                    try:
                        save_trainable_adapters(model, f"{args.output_dir}/best")
                    except ValueError as e:
                        _main_print(f"  Unsloth: skipped best-model save ({e})")
                    except BaseException as e:
                        best_save_error = e
                self._raise_distributed_failure(
                    best_save_error is not None,
                    "best-model save",
                    best_save_error,
                )
            else:
                self._es_patience_counter += 1
                _pat = int(getattr(args, "early_stopping_patience", 0) or 0)
                if _pat > 0 and self._es_patience_counter >= _pat:
                    _main_print(
                        f"Unsloth: early stopping at step {current_step} "
                        f"(no {_metric_name} improvement in {_pat} evals)."
                    )
                    self._early_stopped = True

        def _run_checkpoint(current_step):
            """Save a step checkpoint (rank 0) and dispatch HF on_save."""
            # Fold the committed-but-unlogged window into the totals WRITTEN to the
            # checkpoint, or a save cadence out of phase with the log cadence
            # persists totals covering fewer steps than its own global_step. Only
            # the payload is adjusted, so _run_training_log does not double count.
            # The all-sum runs on every rank before the rank-0 write guard, and is
            # skipped at steps == 0 where the accumulators are plain ints. The
            # pending window is excluded.
            ckpt_loss_sum = float(self._train_loss_token_sum)
            ckpt_loss_total = int(self._train_loss_token_total)
            ckpt_committed_steps = steps
            if ckpt_committed_steps > 0:
                _ckpt_losses = self._distributed_all_sum(losses, stream=mx.cpu)
                _ckpt_tokens = self._distributed_all_sum(n_tokens, stream=mx.cpu)
                mx.eval(_ckpt_losses, _ckpt_tokens)
                ckpt_loss_sum += float(_ckpt_losses.item())
                ckpt_loss_total += int(_ckpt_tokens.item())
            checkpoint_error = None
            checkpoint_written = False
            # Declared here too: the on_save guard below reads it on every rank,
            # and only rank 0 enters the write block that assigns it.
            checkpoint_complete = False
            if is_main_process:
                ckpt_dir = f"{args.output_dir}/checkpoint-{current_step}"
                try:
                    try:
                        save_trainable_adapters(model, ckpt_dir)
                    except ValueError as e:
                        _main_print(f"  Unsloth: skipped checkpoint ({e})")
                    else:
                        checkpoint_written = True
                        # Also write optimizer + trainer state so
                        # resume_from_checkpoint restores Adam moments, step
                        # counter, loss history, and best-model / early-stopping
                        # tracking. Best-effort: the adapter save already
                        # succeeded, so log failures but keep it.
                        try:
                            save_optimizer_state(optimizer, ckpt_dir)
                            if _sync_reference:
                                _sampling_reference.save(ckpt_dir)
                            save_trainer_state(
                                {
                                    "global_step": current_step,
                                    # HF checkpoints TrainerState wholesale, so
                                    # epoch travels with global_step and a resumed
                                    # run reports progress from on_train_begin.
                                    # Same key name as trainer_state.json.
                                    "epoch": self.state.epoch,
                                    "train_loss_history": list(
                                        self._train_loss_history
                                    ),
                                    "train_loss_token_sum": ckpt_loss_sum,
                                    "train_loss_token_total": ckpt_loss_total,
                                    "best_metric": self._best_metric,
                                    "best_step": self._best_step,
                                    "es_patience_counter": self._es_patience_counter,
                                    **(
                                        {"loss_scale": _loss_scaler.state_dict()}
                                        if _loss_scaler is not None else {}
                                    ),
                                    # Persist the callback-visible input-token
                                    # counter so a token-budget stopping callback
                                    # does not restart at 0 on resume (HF saves
                                    # num_input_tokens_seen in trainer_state.json).
                                    "num_input_tokens_seen": int(
                                        self.state.num_input_tokens_seen
                                    ),
                                    # HF's TrainerState watermark, persisted
                                    # wholesale by _save_checkpoint. It advances
                                    # on every eval, so it is non-null even when
                                    # "best_metric"/"best_step" above are null.
                                    "callback_best_metric": (
                                        None if self.state.best_metric is None
                                        else float(self.state.best_metric)
                                    ),
                                    "callback_best_step": (
                                        None if self.state.best_global_step is None
                                        else int(self.state.best_global_step)
                                    ),
                                    # HF writes this into every checkpoint;
                                    # without it the field stays permanently
                                    # empty and no later release can recover it.
                                    "stateful_callbacks":
                                        self._export_callback_states(),
                                    # HF's trainer_state.json carries the full
                                    # log_history; without it a resumed run
                                    # loses every pre-resume entry.
                                    "log_history": list(self.state.log_history),
                                    "preference_reference": getattr(
                                        self, "_preference_reference_provenance", None,
                                    ),
                                },
                                ckpt_dir,
                            )
                            checkpoint_complete = True
                        except Exception as e:
                            _main_print(
                                "  Unsloth: checkpoint saved without "
                                f"resume state ({e})"
                            )
                        _main_print(f"  Saved checkpoint to {ckpt_dir}")
                        if checkpoint_complete:
                            _prune_stale_checkpoints(
                                args.output_dir,
                                args.save_total_limit,
                                keep_step=self.state.best_global_step,
                            )
                except BaseException as e:
                    checkpoint_error = e
            self._raise_distributed_failure(
                checkpoint_error is not None,
                "checkpoint save",
                checkpoint_error,
            )
            self.control.should_save = False
            # HF fires on_save only after _save_checkpoint writes to disk. A fully
            # frozen model raises ValueError and skips the write, and a failed
            # optimizer/trainer-state write leaves a directory that cannot be
            # resumed from, so neither should be advertised to hub uploaders or
            # checkpoint trackers. The write is rank 0 only, so broadcast the
            # outcome and fire on_save on every rank together, or the rank that
            # skips it strands its peers at the _fire consensus collective.
            checkpoint_written_any = self._distributed_status_mask(
                1 if (is_main_process and checkpoint_written and checkpoint_complete)
                else 0
            ) > 0
            if checkpoint_written_any:
                # HF's _save_checkpoint records the best checkpoint's path on
                # every save, so on_save and on_train_end callbacks can find it.
                # Without this the field stayed None for the whole run whenever
                # best tracking is callback-side rather than native, and no
                # integration could locate a checkpoint that was on disk.
                _best_step = self.state.best_global_step
                if _best_step:
                    _best_dir = f"{args.output_dir}/checkpoint-{int(_best_step)}"
                    self.state.best_model_checkpoint = (
                        _best_dir if os.path.isdir(_best_dir) else None
                    )
                _fire("on_save")

        def _run_callback_control_actions(current_step, grad_norm):
            """Run log/eval/save actions requested by callback control flags.

            Callers sync the control action flags across ranks before invoking
            this so the collective log/eval/save paths run in lockstep.
            """
            if self.control.should_log:
                _run_training_log(current_step, grad_norm)
            if self.control.should_evaluate:
                if _run_eval(current_step):
                    _run_best_tracking(current_step)
            if self.control.should_save:
                _run_checkpoint(current_step)

        # When resuming, start batch_idx at the resume position so the visit
        # mapping (plan-provided for finite plans, modulo for eager lists)
        # lands on the same batch the original run would have seen next. Once an
        # epoch's tail forces a step, global_step no longer maps flatly onto
        # micro-batches, so rebuild the cursor per epoch like HF does; otherwise
        # the resume skips the next epoch's opening micro-batch and cycles into
        # a pass num_train_epochs never authorised.
        _resume_microstep = _mlx_resume_microstep(
            _resume_step, _epoch_flush_microbatches, grad_accum,
        )
        batch_idx = _resume_microstep

        # Streaming mode: fast-forward the iterator to the resume position.
        # The seed is the same and create_batches/iterate_*_batches is
        # deterministic, so consuming N batches gives us the same data
        # ordering the killed run would have produced.
        if _resume_step > 0 and batch_iter is not None and not _prefetch_active:
            for _ in range(_resume_microstep):
                fast_forward_error = None
                try:
                    next(batch_iter)
                except StopIteration:
                    fast_forward_error = RuntimeError(
                        f"Unsloth: streaming dataset exhausted while "
                        f"fast-forwarding to resume step {_resume_step}. "
                        f"Dataset may be shorter than the killed run consumed."
                    )
                except BaseException as e:
                    fast_forward_error = e
                if distributed_world_size > 1:
                    self._raise_distributed_failure(
                        fast_forward_error is not None,
                        "fast-forwarding training batch",
                        fast_forward_error,
                    )
                elif fast_forward_error is not None:
                    raise fast_forward_error

        # Finite VLM plans: replay the skipped micro-batches' preprocessing.
        # The eager builder produced every scheduled batch up front, so the
        # killed run had already run the processor over the skipped region and
        # a stochastic preprocessing pipeline was past it. Rebuilding (and
        # discarding) them here keeps the resumed run on the same augmentation
        # stream an uninterrupted run used, exactly as the streaming branch
        # above fast-forwards its iterator.
        if _resume_step > 0 and batch_iter is None and isinstance(
            batches, FiniteVLMBatchPlan,
        ):
            fast_forward_error = None
            try:
                # The same cursor the fetch and the streaming fast-forward use:
                # the flat product over-advances the augmentation stream once an
                # epoch's tail has forced a step.
                batches.advance_preprocessing(_resume_microstep)
            except BaseException as e:
                fast_forward_error = e
            if distributed_world_size > 1:
                self._raise_distributed_failure(
                    fast_forward_error is not None,
                    "fast-forwarding VLM preprocessing",
                    fast_forward_error,
                )
            elif fast_forward_error is not None:
                raise fast_forward_error

        def _run_ddp_local_step(batch_data, prev_state, do_update):
            """Run local DDP work, then synchronize failures before collectives."""
            nonlocal step_fn, _use_compile, _compile_scope, _ddp_compile_local_grad, state
            nonlocal _compile_fallback_reason

            def _eval_local_result(step_result):
                lvalue, toks, stats, local_state, _grad_norm = step_result
                extra = () if stats is None else (stats,)
                if local_state is not None:
                    mx.eval(lvalue, toks, local_state[0], local_state[1], *extra)
                else:
                    mx.eval(lvalue, toks, *extra)

            local_error = None
            compile_error = None
            result = None
            rng_state_before = None
            compile_state_before = ()
            if _ddp_compile_local_grad:
                rng_state_before = _mlx_rng_key()
                compile_state_before = _compile_state_snapshot(state)
            try:
                result = step_fn(batch_data, prev_state, do_update)
                _eval_local_result(result)
            except BaseException as e:
                if isinstance(e, _DDPCompiledLocalGradError):
                    compile_error = e
                else:
                    local_error = e

            status_base = distributed_world_size + 1
            status = self._distributed_status_mask(
                (1 if local_error is not None else 0)
                + status_base * (1 if compile_error is not None else 0)
            )
            local_error_any = (status % status_base) > 0
            compile_error_any = (status // status_base) > 0
            self._raise_distributed_failure_from_any(
                local_error_any,
                "training step",
                local_error,
            )

            if compile_error_any:
                if not _compile_fallback_allowed():
                    _strict_compile_error(
                        compile_error,
                        peer=compile_error is None,
                    )
                _restore_mlx_rng_key(rng_state_before)
                _restore_compile_state(compile_state_before)
                _main_print(
                    "Unsloth: mx.compile failed at runtime; "
                    "falling back to eager mode on all DDP ranks."
                )
                step_fn = _ddp_eager_local_step_fn
                _use_compile = False
                _compile_scope = "fallback_eager"
                _compile_fallback_reason = "runtime_error"
                _ddp_compile_local_grad = False
                if _stream_policy is not None:
                    _stream_policy.armed = False
                if _eager_refetchable(batches):
                    batch_data = batches[scheduled_index]
                state = [
                    live_state(model), optimizer.state, mx.random.state,
                    *_extra_compile_state,
                ]
                local_error = None
                try:
                    result = step_fn(batch_data, prev_state, do_update)
                    _eval_local_result(result)
                except BaseException as e:
                    local_error = e
                self._raise_distributed_failure(
                    local_error is not None,
                    "training step after compile fallback",
                    local_error,
                )

            return result

        def _honor_epoch_stop_skip(it_val, current_step, grad_norm):
            """End the current epoch early for a should_epoch_stop callback.

            Fires the truncated epoch's on_epoch_end plus any synced log/eval/save,
            fast-forwards the batch cursor to the next epoch boundary, and shrinks
            the optimizer-step budget so the loop does not cycle
            batches[batch_idx % len(batches)] into extra data passes. Caller has
            confirmed _sync_epoch_stop() and a mid-epoch position
            (it_val % batches_per_epoch != 0). Returns the new `it` at the boundary.
            All arithmetic is rank-consistent (it_val, batches_per_epoch, batch_idx
            and _epoch_stop_total_microbatches are identical on every rank) and the
            on_epoch_end path reuses the lockstep collectives, so DDP stays in step.
            """
            nonlocal batch_idx, total_steps
            # Keep the callback-visible epoch FRACTIONAL for this truncated epoch's
            # on_epoch_end, mirroring HF: state.epoch = epoch + (step+1)/steps_in_epoch
            # is set at the last optimizer step and stays fractional when a callback
            # breaks the epoch mid-way (transformers _inner_training_loop fires
            # on_epoch_end without snapping state.epoch to the next integer). Snapping
            # to ceil(it_val / batches_per_epoch) here would report a full epoch (e.g.
            # 1.0) for a truncated one, making epoch-based integrations treat a
            # partial epoch as completed. it_val / batches_per_epoch is the same
            # fractional value the per-microstep update already set.
            self.state.epoch = it_val / batches_per_epoch
            # HF fires on_epoch_end for a should_epoch_stop-truncated epoch too,
            # so its flow raises the epoch action here; raise ours on the same
            # terms rather than skipping the boundary the callback just closed.
            self._request_epoch_cadence_actions()
            _fire("on_epoch_end")
            self._distributed_sync_control_actions()
            if (self.control.should_log or self.control.should_evaluate
                    or self.control.should_save):
                _run_callback_control_actions(current_step, grad_norm)
            next_boundary = (
                (it_val // batches_per_epoch) + 1
            ) * batches_per_epoch
            if batch_iter is None:
                batch_idx += next_boundary - it_val
            else:
                # A streaming producer has no index to fast-forward, so discard
                # the epoch's remaining micro-batches instead. The producer replays
                # passes back to back, so this lands on the next pass's first batch,
                # where HF lands too: it rebuilds the iterator every epoch and a
                # should_epoch_stop break abandons the rest of the current one. Only
                # declared-length streams reach here, so the count is finite, and it
                # is rank-consistent, so DDP stays in lockstep; a producer failure
                # takes the same consensus path as the loop's own fetch. batch_idx
                # is unused when streaming, so park the cursor on it.
                _drain_error = None
                try:
                    for _ in range(next_boundary - it_val):
                        next(batch_iter)
                except StopIteration:
                    # Exhausted early: the loop's own fetch reports it.
                    pass
                except BaseException as _drain_exc:
                    _drain_error = _drain_exc
                if distributed_world_size > 1:
                    self._raise_distributed_failure(
                        _drain_error is not None,
                        "skipping to the next streaming epoch boundary",
                        _drain_error,
                    )
                elif _drain_error is not None:
                    raise _drain_error
                batch_idx = next_boundary
            # An epoch-count run must shrink its budget after a skip, or the loop
            # cycles into extra passes and overtrains past num_train_epochs.
            # Recompute from the micro-batches that remain.
            # _epoch_stop_total_microbatches covers both layouts, the default
            # cycled pass and the torch_randperm every-epoch plan; the earlier
            # flag-gated len(batches) form silently skipped the default one.
            # max_steps runs keep their fixed budget (the total is None).
            if _epoch_stop_total_microbatches is not None:
                _remaining = _epoch_stop_total_microbatches - batch_idx
                if _epoch_flush_microbatches:
                    # batch_idx now sits on an epoch boundary, so what remains is
                    # a whole number of epochs and each costs a ceil'd step
                    # count; flooring the micro-batches shortens the epochs that
                    # were never truncated.
                    _shrunk = self._global_step + (
                        (_remaining // _epoch_flush_microbatches)
                        * _mlx_steps_per_epoch(
                            _epoch_flush_microbatches, grad_accum,
                        )
                    )
                else:
                    _shrunk = self._global_step + _remaining // grad_accum
                # Never grow the budget. The horizon counts every epoch HF would
                # enter, but a fractional run's final epoch is cut short by the step
                # budget itself, as HF stops such a run mid-epoch on
                # should_training_stop. Whole counts never reach the clamp: each
                # skipped epoch costs at most steps_per_epoch.
                total_steps = min(total_steps, _shrunk)
            return next_boundary

        # DDP-lockstep microstep loop. global_step advances only on optimizer
        # updates; _distributed_should_stop() OR-reduces stop_requested at the
        # top so an early stop (external cancel or an HF stop callback that ran
        # on a subset of ranks) drains every rank together before the next collective.
        microstep = _resume_microstep
        self._global_step = _resume_step
        # Resuming mid-epoch re-enters an epoch whose boundary already passed, so
        # the loop's predicate never fires its begin and a fresh callback sees an
        # unpaired on_epoch_end. HF dispatches on_epoch_begin for the resumed
        # partial epoch too, before skipping its trained batches. A stop set here
        # is drained by the loop's first _distributed_should_stop().
        if epoch_event_microbatches and microstep % epoch_event_microbatches:
            _run_callback_epoch_begin(
                float(microstep // epoch_event_microbatches)
            )
        if (
            _stream_policy is not None
            and batch_iter is not None
            and _use_compile
            and _stream_capture_stable
            and _compile_scope in (FULL_STEP_SCOPE, DDP_LOCAL_GRAD_SCOPE)
        ):
            # Armed only after compile setup can no longer fall back to eager.
            _stream_registry = _StreamSignatureRegistry(
                resolve_compile_max_variants(args.compile_max_variants),
            )
            _stream_policy.arm(
                _stream_registry,
                stream_phase_count(_compile_scope, grad_accum),
                # Effective prefetch depth, not configured.
                getattr(args, "streaming_prefetch_batches", 0)
                if (getattr(self, "_mlx_prefetch_control", None)
                    and self._mlx_prefetch_control.get("eligible")) else 0,
            )
            _stream_scope = _compile_scope
            _main_print(describe_stream_shape_grid(
                _stream_policy.grid, _stream_registry.cap,
                _stream_policy.exact_ceiling,
            ))
        while self._global_step < total_steps:
            it = microstep + 1
            if self._distributed_should_stop() or self._early_stopped:
                if self.stop_requested:
                    _main_print("Unsloth: Stop requested - ending training early.")
                break

            if _maybe_callback_epoch_begin(it):
                if self.stop_requested:
                    _main_print("Unsloth: Stop requested - ending training early.")
                    break

            if accum_progress == 0:
                self.control.should_log = False
                self.control.should_evaluate = False
                self.control.should_save = False
                _fire("on_step_begin")
                if _sync_stop():
                    _main_print("Unsloth: Stop requested - ending training early.")
                    break

            tic = time.perf_counter()

            batch_error = None
            batch_data = None
            _grpo_skip = None
            _stream_eager_batch = False
            try:
                if batch_iter is not None:
                    batch_data = next(batch_iter)
                else:
                    # Resolve the absolute visit exactly once; compiled
                    # materialization, eager access, and both compile-failure
                    # retries all reuse this resolved stored index.
                    scheduled_index = (
                        batches.batch_index_for_visit(batch_idx)
                        if isinstance(batches, _FINITE_BATCH_PLAN_TYPES)
                        else batch_idx % len(batches)
                    )
                    if (
                        _use_compile
                        and _compile_scope in (
                            FULL_STEP_SCOPE, DDP_LOCAL_GRAD_SCOPE,
                        )
                        # Phase-aware admission through the shared finite-plan
                        # protocol; a plan with no shape plan materializes unpadded.
                        and isinstance(batches, _FINITE_BATCH_PLAN_TYPES)
                    ):
                        batch_data = batches.materialize(
                            scheduled_index,
                            phase=_mlx_microstep_phase(
                                _compile_scope,
                                grad_accum,
                                it - 1,
                                _epoch_flush_microbatches,
                            ),
                        )
                    else:
                        batch_data = batches[scheduled_index]
                    if isinstance(batches, (FiniteTextBatchPlan, FiniteVLMBatchPlan, FinitePreferenceBatchPlan)):
                        batch_data = batches.prepare_cce_batch(
                            scheduled_index, batch_data,
                        )
                    elif isinstance(batches, GRPOBatchPlan):
                        _grpo_skip = batches.skipped_stats(scheduled_index)
                        _stream_eager_batch = _use_compile and batches.runs_eager(scheduled_index)
                    batch_idx += 1
            except BaseException as e:
                batch_error = e
            if distributed_world_size > 1:
                self._raise_distributed_failure(
                    batch_error is not None,
                    "fetching training batch",
                    batch_error,
                )
            elif batch_error is not None:
                raise batch_error
            _drift = batches.pop_family_drift() if isinstance(batches, GRPOBatchPlan) else None
            if _drift is not None and _use_compile:
                # Single process only (the planner admits no other); the batch in hand is already at its planned width.
                _main_print(
                    f"Unsloth: a GRPO vision batch left its surveyed compile family ({_drift}); "
                    "training continues eagerly."
                )
                step_fn = _uncompiled_step_fn
                _use_compile = False
                _compile_scope = "fallback_eager"
                _compile_fallback_reason = "grpo_vision_family_drift"
                state = [
                    live_state(model), optimizer.state, mx.random.state,
                    *_extra_compile_state,
                ]

            # A stream is surveyed only by the one batch the peek looked at, so
            # audio appearing later must be caught here rather than at the
            # compiled call, which may or may not raise. Under DDP each rank
            # shards its own stream, so the verdict is agreed before anyone acts
            # on it: one rank's audio takes every rank off the compiled path.
            #
            # Every operand below must stay rank-invariant, or one rank enters
            # the collective alone and hangs its peers. It holds today: every
            # `_use_compile = False` a DDP run reaches is itself driven by a
            # collective. Do not add a rank-local term here.
            if _use_compile and self._is_vlm and not isinstance(
                batches, FiniteVLMBatchPlan,
            ):
                _late_audio = self._streamed_audio_leaves_the_compiled_path(
                    batch_data, batches,
                )
                if distributed_world_size > 1:
                    _late_audio = self._distributed_any_flag(_late_audio)
            else:
                _late_audio = False
            if _late_audio:
                if not _compile_fallback_allowed():
                    # Every rank reached the same verdict above, so this raises
                    # on all of them together rather than stranding peers.
                    raise RuntimeError(
                        "Unsloth: strict mx.compile cannot plan audio training: "
                        "audio feature shapes follow clip duration, so every "
                        "distinct clip length would need its own compiled "
                        "signature. This stream's first batch carried no audio, "
                        "so the shape guard could not see it up front. Train "
                        "audio with compile disabled."
                    )
                _main_print(
                    "Unsloth: audio inputs appeared later in the stream; "
                    "training continues eagerly because audio feature shapes "
                    "cannot be compiled into fixed signatures."
                )
                if _ddp_compile_local_grad:
                    # The DDP local-grad path has its own eager step_fn with a
                    # different signature; mirror its runtime fallback exactly.
                    step_fn = _ddp_eager_local_step_fn
                    _ddp_compile_local_grad = False
                else:
                    step_fn = _uncompiled_step_fn
                _use_compile = False
                _compile_scope = "fallback_eager"
                _compile_fallback_reason = "audio_inputs"
                if _stream_policy is not None:
                    _stream_policy.armed = False
            if _stream_registry is not None:
                _stream_trip = self._admit_stream_batch(
                    _stream_registry,
                    batch_data if _use_compile and _compile_scope in (
                        FULL_STEP_SCOPE, DDP_LOCAL_GRAD_SCOPE,
                    ) else None,
                    _compile_scope,
                    grad_accum,
                    it - 1,
                    distributed_world_size,
                )
                if _stream_trip == "eager_batch":
                    if _effective_compile_mode(
                        compile_policy, _compile_decision,
                    ) == "strict":
                        raise RuntimeError(
                            "Unsloth: strict mx.compile cannot certify a "
                            "streamed batch's compile-key family, so its "
                            "compiled shapes could not be bounded: "
                            f"{_stream_registry.uncertified_family}"
                        )
                    _stream_eager_batch = True
                    _stream_trip = False
                else:
                    _stream_eager_batch = False
                if _stream_trip:
                    if _effective_compile_mode(
                        compile_policy, _compile_decision,
                    ) == "strict":
                        raise RuntimeError(
                            "Unsloth: strict mx.compile exceeded the "
                            f"{_stream_registry.cap}-signature cap on a "
                            "streaming source "
                            f"({len(_stream_registry.observed)} compiled). "
                            "Raise compile_max_variants or use a source with "
                            "fewer distinct batch shapes."
                        )
                    _main_print(
                        "Unsloth: streaming compile shapes reached the "
                        f"{_stream_registry.cap}-signature cap "
                        f"({len(_stream_registry.observed)} compiled); "
                        "continuing eagerly. Raise or lower "
                        "compile_max_variants to change this bound."
                    )
                    _stream_registry.trip("signature_cap")
                    # Reuse the batch in hand: re-fetching would consume the source.
                    if _ddp_compile_local_grad:
                        step_fn = _ddp_eager_local_step_fn
                        _ddp_compile_local_grad = False
                    else:
                        step_fn = _uncompiled_step_fn
                    _use_compile = False
                    _compile_scope = "fallback_eager"
                    _compile_fallback_reason = "stream_signature_cap"
                    _stream_policy.armed = False
                    state = [
                        live_state(model), optimizer.state, mx.random.state,
                        *_extra_compile_state,
                    ]

            _step_fn_for_batch = step_fn
            if _stream_eager_batch:
                _step_fn_for_batch = (
                    _ddp_eager_local_step_fn if _ddp_compile_local_grad
                    else _uncompiled_step_fn
                )

            do_update = (accum_progress + 1 >= grad_accum)
            # HF forces a sync step on an epoch's last micro-batch, so the epoch is
            # fully applied before on_epoch_end and its tail never mixes into the
            # next window. It does this under max_steps too, but only an exact
            # one-pass length qualifies; the dataset-size approximation leaves
            # _epoch_flush_microbatches None and must not move steps. The run's last
            # authorized micro-batch closes a possibly-partial final epoch, so it
            # forces the update too: without it a ragged tail waits for a window
            # that never fills and pulls a row num_train_epochs never authorized.
            if _epoch_flush_microbatches and (
                it % _epoch_flush_microbatches == 0
                or it == _epoch_stop_total_microbatches
            ):
                do_update = True
            if do_update:
                # Keep callable scheduler evaluation outside mx.compile. The
                # compiled step reads the scalar LR already in optimizer state.
                # Overflow-skipped updates hold the schedule, as HF Trainer under GradScaler.
                _lr_step = self._global_step - (
                    int(_loss_scaler.state["skipped"].item()) if _loss_scaler is not None else 0
                )
                self._set_optimizer_lr_for_step(optimizer, _lr_step)
                # HF fires this between clipping and optimizer.step(). MLX fuses
                # both into step_fn, so here is the last point with the update
                # un-applied. Nothing observable is lost: MLX parameters have no
                # .grad and the gradient pytree is local to the compiled function,
                # so HF's "monitor gradients" use is unreachable, while an LR
                # override still lands. As below, do NOT latch a callback stop here.
                _fire("on_pre_optimizer_step")
                self._distributed_should_stop()

            if _grpo_skip is not None:
                lvalue, toks, stats, grad_accum_state, grad_norm = _skipped_grpo_step(
                    _grpo_skip, grad_accum_state, do_update,
                )
            elif _ddp_update_outside_step:
                lvalue, toks, stats, grad_accum_state, grad_norm = _run_ddp_local_step(
                    batch_data, grad_accum_state, do_update,
                )
                if do_update:
                    grad, toks_f = grad_accum_state
                    grad_norm = _apply_update(grad, toks_f)
                    grad_accum_state = None
            else:
                # The compiled step threads mx.random.state through its
                # outputs, so an eager retry must resume from the pre-call key.
                rng_state_before = None
                compile_state_before = ()
                if _use_compile and not _ddp_compile_local_grad:
                    rng_state_before = _mlx_rng_key()
                    compile_state_before = _compile_state_snapshot(state)
                _kept = ()
                if _keep_layers is not None:
                    _keep_shape = batch_shape(batch_data)
                    _kept = (_keep_layers.choose(_keep_shape, total_steps * grad_accum - it),)
                    if _kept[0] and not _keep_layers.announced:
                        _keep_layers.announced = True
                        _main_print(f"Unsloth: gradient checkpointing keeps {_kept[0]} of {_num_layers} layers' "
                                    "activations in free memory, for faster steps; other batch sizes keep their own "
                                    "number. UNSLOTH_GC_KEEP_LAYERS=0 always recomputes them.")
                try:
                    lvalue, toks, stats, grad_accum_state, grad_norm = _step_fn_for_batch(
                        batch_data, grad_accum_state, do_update, *_kept,
                    )
                except (ValueError, RuntimeError, TypeError) as e:
                    _is_compile_failure = (
                        _use_compile
                        # Bypassed the compiled callable: not a compile failure.
                        and not _stream_eager_batch
                        and not _ddp_compile_local_grad
                        and _is_compile_exception(e)
                    )
                    if _is_compile_failure:
                        if not _compile_fallback_allowed():
                            _strict_compile_error(e)
                        _main_print(
                            "Unsloth: mx.compile failed at runtime; "
                            "falling back to eager mode."
                        )
                        step_fn = _uncompiled_step_fn
                        _use_compile = False
                        _compile_scope = "fallback_eager"
                        _compile_fallback_reason = "runtime_error"
                        if _stream_policy is not None:
                            _stream_policy.armed = False
                        if _eager_refetchable(batches):
                            batch_data = batches[scheduled_index]
                        _restore_mlx_rng_key(rng_state_before)
                        _restore_compile_state(compile_state_before)
                        state = [
                            live_state(model), optimizer.state, mx.random.state,
                            *_extra_compile_state,
                        ]
                        lvalue, toks, stats, grad_accum_state, grad_norm = step_fn(
                            batch_data, grad_accum_state, do_update, *_kept,
                        )
                    else:
                        raise
                # Held past the step it guards, it would keep the pre-update state alive through eval and saves.
                compile_state_before = ()

            _step_logps = None
            if _returns_step_logps and _grpo_skip is None:  # the step's own log-probs, which a first pass keeps as old
                stats, _step_logps = stats

            # Accumulate into the PENDING window (this accumulation window's
            # micro-batches). Fold into the COMMITTED window only once the
            # optimizer step for the window has been applied (do_update), so a
            # forced log or the post-loop flush never reports a not-yet-applied
            # partial window, matching HF (a partial window is never logged and its
            # loss is folded into tr_loss only after the optimizer step).
            supervised_toks = (
                loss_fn._unsloth_supervised_tokens(batch_data)
                if hasattr(loss_fn, "_unsloth_supervised_tokens") else toks
            )
            pending_losses += lvalue * toks
            pending_n_tokens += toks
            pending_supervised_tokens += supervised_toks
            pending_steps += 1
            if stats is not None:
                pending_stats = (
                    stats if pending_stats is None else pending_stats + stats
                )
            if do_update:
                # Window applied: fold pending into committed and reset pending.
                # Evaluating the committed accumulators here materializes the folded
                # pending contribution, so pending (now 0) needs no separate eval.
                if preference_kind:
                    losses += pending_losses / mx.maximum(
                        pending_n_tokens, mx.array(1),
                    )
                    n_tokens += mx.array(1, dtype=mx.int32)
                else:
                    losses += pending_losses
                    n_tokens += pending_n_tokens
                supervised_tokens += pending_supervised_tokens
                steps += pending_steps
                pending_losses = 0
                pending_n_tokens = 0
                pending_supervised_tokens = 0
                pending_steps = 0
                _metric_eval = (losses, n_tokens, supervised_tokens)
                if pending_stats is not None:
                    metric_stats = (
                        pending_stats if metric_stats is None
                        else metric_stats + pending_stats
                    )
                    pending_stats = None
                    _metric_eval = (*_metric_eval, metric_stats)
            else:
                # Substep: only the pending window changed; committed is unchanged
                # (already materialized at its last fold). Both are always arrays at
                # this point, so mx.eval never sees a plain-int accumulator.
                _metric_eval = (
                    pending_losses, pending_n_tokens, pending_supervised_tokens,
                )
                if pending_stats is not None:
                    _metric_eval = (*_metric_eval, pending_stats)
            # One evaluation boundary: the reported norm (when present) is
            # evaluated together with model/optimizer state and metric
            # accumulators, never as a separate earlier graph execution.
            eval_targets = [state, *_metric_eval]
            if grad_accum_state is not None:
                eval_targets.append(grad_accum_state[0])
                eval_targets.append(grad_accum_state[1])
            if grad_norm is not None:
                eval_targets.append(grad_norm)
            if _step_logps is not None:
                eval_targets.append(_step_logps)
            if _layer_prefix is not None:
                _async_eval_by_layer(
                    model.trainable_parameters() if grad_accum_state is None
                    else grad_accum_state[0],
                    _layer_prefix,
                )
            mx.eval(*eval_targets)
            if _keep_layers is not None and _grpo_skip is None:
                _keep_layers.observe(_keep_shape, shared_prompt_ratio(batch_data))
            _needed, _tables = _PEAK.since_mark() if self._default_memory_limit is not None else 0, self._batch_rows
            _tables_moved = _tables is not None and len(_tables.moved)
            if _tables is not None:
                _tables.after_step()
            # The next step needs less when the tables went to the disk just now.
            _tables_moved = _tables is not None and len(_tables.moved) != _tables_moved
            self._lift_memory_limit(_needed, print if self.is_main_process and not _tables_moved else None)
            self._limit_buffer_cache()
            if _step_logps is not None:
                batches.keep_old_logps(scheduled_index, _step_logps)
            global_toks = self._distributed_all_sum(supervised_toks, stream=mx.cpu)
            mx.eval(global_toks)
            if int(global_toks.item()) == 0:
                raise ValueError(
                    "Unsloth MLX: a training batch produced zero supervised "
                    "tokens after masking/truncation. Increase max_seq_length, "
                    "reduce image size, or check the chat template / labels."
                )
            # Global INPUT-token count for HF's num_input_tokens_seen, only when the
            # run opted in (track_input_tokens). global_toks above is the loss mask's
            # supervised-token count (used for the zero-token guard), not the
            # input-token count HF's field reports, so counting it would undercount
            # prompts and masked tokens. Sum the batch input positions the selected
            # mode counts and all-reduce that (same global gather semantics as HF
            # and as global_toks). The gate and the mode are rank-uniform config,
            # so every rank skips or runs it together.
            if track_input_tokens:
                global_input_toks = self._distributed_all_sum(
                    mx.array(
                        _mlx_batch_input_token_count(
                            batch_data,
                            mode=input_token_mode,
                            pad_token_id=input_token_pad_id,
                        ), dtype=mx.int32,
                    ),
                    stream=mx.cpu,
                )
                mx.eval(global_input_toks)
                # HF's num_input_tokens_seen is an all-rank count of INPUT tokens,
                # read directly by token-budget callbacks. Use the all-reduced input
                # count, not global_toks (label tokens) and not the rank-local value
                # (undercounts by ~world_size). Incremented BEFORE on_optimizer_step,
                # as HF advances it right after the forward, so a token-budget
                # callback sees this microbatch at the step it fires on.
                self.state.num_input_tokens_seen += int(global_input_toks.item())
            if do_update:
                _fire("on_optimizer_step")
                # Do NOT latch a callback should_training_stop here. HF runs
                # on_optimizer_step -> on_step_end -> _maybe_log_save_evaluate for
                # this step and only breaks after that block, so latching now would
                # make this step's _evaluate_batch_totals skip every eval batch and
                # report 0.0, corrupting best-model / early-stopping state.
                # OR-reduce only an external cancel; the tail _sync_stop() applies
                # the callback stop after the same-step actions.
                self._distributed_should_stop()
            # Charge this micro-batch to the PENDING window; it folds into
            # COMMITTED on an applied update, so train_time covers exactly the
            # micro-batches whose tokens are in n_tokens.
            pending_time += time.perf_counter() - tic
            if do_update:
                train_time += pending_time
                pending_time = 0

            if not do_update:
                accum_progress += 1
                _fire("on_substep_end")
                # Do NOT latch a callback should_training_stop yet. If this
                # non-update microstep is also an epoch boundary, on_epoch_end below
                # may run an eval, and latching now would make it skip every batch
                # and report 0.0, corrupting best-model / early-stopping state.
                # OR-reduce only an external cancel; the tail _sync_stop() applies
                # the callback stop after the epoch-end actions, as in the update
                # branch.
                self._distributed_should_stop()
                # An epoch boundary can fall on a non-update microstep when
                # batches-per-epoch is not a multiple of grad_accum (for example
                # 3 micro-batches with grad_accum=2). HF always fires on_epoch_end
                # once per epoch (its final batch forces an optimizer step), so
                # fire it here too; otherwise on_epoch_end and any log/eval/save/
                # stop it requests are dropped for that epoch. _maybe_callback_
                # epoch_end is a no-op away from a boundary and runs the same
                # collectives on every rank (it/batches_per_epoch are rank-
                # consistent), so DDP stays in lockstep.
                _maybe_callback_epoch_end(it, self._global_step, grad_norm)
                # Honor should_epoch_stop from on_substep_end. HF breaks right
                # after on_substep_end, before any deferred optimizer step, so the
                # partial window is abandoned rather than applied with the ended
                # epoch's tail (and, when batches_per_epoch is not a multiple of
                # grad_accum, wrapped next-epoch batches). Needs a known epoch
                # length; a length-less stream leaves batches_per_epoch None.
                # Gated on the all-reduced flag so every rank skips the same
                # micro-batches. A natural boundary already fired on_epoch_end
                # above, so only the mid-epoch skip fires it.
                if batches_per_epoch and _sync_epoch_stop():
                    if it % batches_per_epoch != 0:
                        # Mid-epoch: abandon the partial accumulation window like
                        # HF's mid-window break, then skip the epoch's remaining
                        # micro-batches. Only here -- at a boundary substep
                        # (it % batches_per_epoch == 0) there is no tail to skip and
                        # the normal loop carries this micro-batch's gradient into
                        # the next accumulation window, so discarding it would drop
                        # the epoch's final batch from the optimizer update while
                        # its loss/tokens were already counted.
                        grad_accum_state = None      # abandon the partial window
                        accum_progress = 0
                        # The abandoned micro-batches never updated the model, so
                        # drop ONLY the PENDING window, mirroring the discarded
                        # gradient; reporting un-applied data would misstate the
                        # logged loss and throughput. The COMMITTED window survives
                        # so a truncated epoch-end log still reports the completed
                        # update, as HF does.
                        pending_losses = 0
                        pending_n_tokens = 0
                        pending_supervised_tokens = 0
                        pending_stats = None
                        pending_steps = 0
                        # Drop the abandoned window's time with its tokens, else
                        # the next window's tokens/s is deflated by it.
                        pending_time = 0
                        it = _honor_epoch_stop_skip(
                            it, self._global_step, grad_norm)
                    self.control.should_epoch_stop = False
                # Apply any deferred callback stop (from on_substep_end or the
                # epoch-end callbacks) now that the epoch-end eval has run. This
                # tail _sync_stop() runs on every rank in the same order as the
                # update branch's tail, so DDP stays in lockstep; the continue then
                # routes to the top-of-loop _distributed_should_stop(), which drains
                # the stop on every rank before the next collective.
                _sync_stop()
                microstep = it
                continue

            current_step = self._global_step + 1
            self._global_step = current_step
            self.state.global_step = current_step
            accum_progress = 0
            if _sync_reference and current_step % _sync_every == 0:
                _sampling_reference.sync(model, _sync_alpha)
            # Advance the callback epoch only on an optimizer step, beside the
            # global_step it belongs to and just before on_step_end -- HF's
            # `state.global_step += 1; state.epoch = epoch + (step+1)/
            # steps_in_epoch; on_step_end` (transformers _inner_training_loop).
            # Updating it on every micro-batch instead left on_substep_end
            # reporting an epoch a micro-batch ahead of the last completed step.
            # Epoch boundaries are unaffected: _maybe_callback_epoch_end and the
            # truncated-epoch closes set the epoch themselves before firing.
            if epoch_event_microbatches:
                self.state.epoch = it / epoch_event_microbatches
            # The loop's own step cadence for the two requests the static
            # interval below cannot express -- logging_first_step and the
            # final-step force -- raised where HF's flow raises them and folded
            # into the same control flags, so an installed flow coalesces.
            self._request_step_cadence_actions()
            _fire("on_step_end")
            # on_step_end may request log/eval/save or a stop, and a rank-dependent
            # callback can do so on a subset. Sync those decisions before the
            # collective log/eval/save paths so every rank makes the same choice.
            self._distributed_sync_control_actions()
            # Do NOT copy a callback should_training_stop into stop_requested yet.
            # HF runs this step's log/evaluate/save before the loop breaks, so a
            # stop requested on on_step_end must not pre-empt a same-step eval:
            # _evaluate_batch_totals skips every eval batch while stop_requested
            # is set, which would report 0.0 loss and corrupt best-model /
            # early-stopping state. Only OR-reduce any external cancel here (a
            # rank-consistent hard stop); the callback stop is applied after the
            # same-step actions by the tail _sync_stop() below.
            self._distributed_should_stop()

            # Logging. Cadences come from self.state as HF-resolved absolute
            # counts, each guarded against 0; the synced control flag can also
            # force a log. _run_training_log all-reduces the totals.
            logging_steps = int(getattr(self.state, "logging_steps", 0) or 0)
            eval_steps = int(getattr(self.state, "eval_steps", 0) or 0)
            save_steps = int(getattr(self.state, "save_steps", 0) or 0)
            # The static interval mirrors DefaultFlowCallback's step-strategy
            # rule (strategy is STEPS, on a multiple of logging_steps); a
            # caller-supplied "no" must not log and "epoch" must leave the
            # cadence to on_epoch_end rather than logging on both. An explicit
            # callback request stays independent of the strategy, as does the
            # final-step flush that folds the run's last window into the
            # returned train_loss.
            should_log = (
                (
                    logging_steps > 0
                    and current_step % logging_steps == 0
                    and self._static_log_cadence_enabled()
                )
                or current_step == total_steps
                or self.control.should_log
            )
            if should_log:
                _run_training_log(current_step, grad_norm)

            # The static cadence mirrors DefaultFlowCallback's step-strategy
            # rule (strategy is STEPS, on a multiple of eval_steps, past
            # eval_delay); an explicit callback request stays independent of
            # the strategy, exactly as HF honors control.should_evaluate
            # whoever raised it.
            should_eval = (
                self.eval_dataset is not None
                and (
                    (
                        eval_steps > 0
                        and current_step % eval_steps == 0
                        and self._static_eval_cadence_enabled()
                        and self._eval_delay_satisfied(current_step)
                    )
                    or self.control.should_evaluate
                )
            )
            if should_eval:
                if _run_eval(current_step):
                    _run_best_tracking(current_step)

            # Checkpointing (cadence or a synced callback request). _run_checkpoint
            # writes on rank 0 and syncs failures. The static cadence mirrors
            # DefaultFlowCallback's step-strategy rule: "no" must write no step
            # checkpoints even though save_steps keeps its default 500, and "epoch"
            # must leave the cadence to on_epoch_end rather than write checkpoint-N
            # twice per boundary. A callback request stays independent of the
            # strategy, which is also how the final-step checkpoint arrives.
            should_save = (
                (
                    save_steps > 0
                    and current_step % save_steps == 0
                    and self._static_save_cadence_enabled()
                )
                or self.control.should_save
            )
            if should_save:
                _run_checkpoint(current_step)

            _maybe_callback_epoch_end(it, current_step, grad_norm)
            # Honor control.should_epoch_stop, mirroring HF's `if should_epoch_stop:
            # break`: end this epoch and skip its remaining micro-batches so the
            # next iteration starts fresh. Applied at a clean optimizer-step
            # boundary, so no partial accumulation is abandoned. Needs a known epoch
            # length; a length-less stream fires no epoch events at all. The skip is
            # rank-consistent arithmetic gated on _sync_epoch_stop. A natural
            # boundary already fired on_epoch_end, so only skip when mid-epoch.
            if batches_per_epoch and _sync_epoch_stop():
                if it % batches_per_epoch != 0:
                    it = _honor_epoch_stop_skip(it, current_step, grad_norm)
                self.control.should_epoch_stop = False
            # Advance the completed-micro-batch counter before the stop check so a
            # callback-stop break still leaves `microstep` pointing at the step
            # just finished; the post-loop truncated-epoch on_epoch_end reads it to
            # decide whether the final epoch was left open.
            microstep = it
            # Propagate any stop set by the tail callbacks (on_step_end / on_log /
            # on_evaluate / on_save / on_epoch_end) to every rank before breaking,
            # so no rank is left waiting at the next collective.
            if _sync_stop():
                break

        # Close a truncated final epoch. Leaving off mid-epoch (max_steps off a
        # dataset boundary, or a should_training_stop break) means the natural
        # boundary never fired on_epoch_end, and HF fires it after its inner loop
        # breaks, so mirror that before the final flush and on_train_end. The guard
        # prevents a double fire, since a natural boundary and the should_epoch_stop
        # skip both leave microstep on a boundary. Both quantities are
        # rank-consistent, so the event and its synced actions stay in lockstep.
        # Streaming runs close their final epoch here on the same terms.
        if (epoch_event_microbatches
                and microstep % epoch_event_microbatches != 0):
            self.state.epoch = microstep / epoch_event_microbatches
            # Same for the truncated final epoch: HF's on_epoch_end after the
            # inner loop breaks feeds _maybe_log_save_evaluate, so an "epoch"
            # strategy still gets this boundary's action.
            self._request_epoch_cadence_actions()
            _fire("on_epoch_end")
            self._distributed_sync_control_actions()
            if (self.control.should_log or self.control.should_evaluate
                    or self.control.should_save):
                # A mid-epoch callback stop has already latched stop_requested, so
                # an epoch-end eval would hit _evaluate_batch_totals' gate, skip
                # every batch and dispatch a phantom 0.0 eval that corrupts
                # best-model / early-stopping state. HF runs a real epoch-end eval
                # for a callback stop, so lift it around these actions and restore
                # it after. A hard external cancel keeps its suppression and skips
                # the actions entirely. OR-reduced because should_training_stop is
                # rank-dependent; the synced flags above already put every rank
                # here, so the collective stays in lockstep.
                _callback_stop = self._distributed_any_flag(
                    getattr(self.control, "should_training_stop", False))
                if not self.stop_requested or _callback_stop:
                    _restore_stop = self.stop_requested
                    self.stop_requested = False
                    try:
                        _run_callback_control_actions(self._global_step, None)
                    finally:
                        self.stop_requested = _restore_stop

        # Flush a completed-but-unlogged window so the returned train_loss covers
        # steps that stopping between log points would otherwise drop, as HF folds
        # trailing tr_loss into _total_loss_scalar. Gated on the COMMITTED window:
        # a pending partial window never reached an optimizer update and lives in
        # pending_*, so only applied steps are reported. steps advances identically
        # on every rank, and anything that already logged reset it to 0, so this is
        # rank-consistent and never double-counts.
        if steps > 0:
            _run_training_log(self._global_step, None)

        # Token-weighted, so the returned loss is cadence-free like HF's
        # (_total_loss_scalar / effective_global_step). Falls back to the plain
        # window mean when the weights are unavailable (legacy resume, 0 tokens).
        if self._train_loss_weighting_ok and self._train_loss_token_total > 0:
            avg_loss = self._train_loss_token_sum / self._train_loss_token_total
        else:
            avg_loss = (
                sum(self._train_loss_history) / len(self._train_loss_history)
                if self._train_loss_history else 0.0
            )
        total_time = time.perf_counter() - start_time

        # Report the step actually reached, which is < total_steps after an
        # early stop (self._global_step == total_steps on a full run).
        completed_steps = self._global_step

        _main_print(
            f"\nUnsloth: Training complete! "
            f"Avg loss: {avg_loss:.4f} | "
            f"Total time: {total_time:.1f}s | "
            f"Steps: {completed_steps} | "
            f"Tokens: {trained_tokens}"
        )

        # load_best_model_at_end: restore best adapters before the final save.
        restore_abort = None
        if getattr(args, "load_best_model_at_end", False) and self._best_step is not None:
            _best_path = f"{args.output_dir}/best/adapters.safetensors"
            if os.path.exists(_best_path):
                try:
                    model.load_weights(_best_path, strict=False)
                    _main_print(
                        f"Unsloth: Restored best model from step {self._best_step} "
                        f"({self._resolved_best_metric_name()}={self._best_metric:.4f})."
                    )
                except Exception as e:
                    _main_print(f"Unsloth: failed to restore best model ({e}).")
                except BaseException as e:
                    # Ordinary restore failures log and continue, but an
                    # interrupt must reach the consensus below before the
                    # diagnostics collective or peers hang in it.
                    restore_abort = e
        self._raise_distributed_failure(
            restore_abort is not None,
            "best-model restore",
            restore_abort,
        )

        distributed_diagnostics = self._distributed_training_diagnostics(
            total_time=total_time,
            trained_tokens=trained_tokens,
            compile_scope=_compile_scope,
            compile_fallback_reason=_compile_fallback_reason,
        )

        # Honor the documented save_steps=0 contract: save at end of training.
        final_save_error = None
        if is_main_process:
            try:
                self._quiesce_prefetcher_for_save(terminal=True)
                self.save_model()
            except ValueError as e:
                _main_print(f"Unsloth: skipped final save ({e})")
            except BaseException as e:
                final_save_error = e
            else:
                _main_print(f"Unsloth: Saved final adapters to {args.output_dir}")
        self._raise_distributed_failure(
            final_save_error is not None,
            "final save",
            final_save_error,
        )

        try:
            _rows_per_pass = len(self._train_dataset_for_batches())
        except Exception:
            _rows_per_pass = 0
        _train_samples = _rows_per_pass * float(self.state.epoch or 0)
        # The run's aggregate metrics, dispatched below and returned unchanged so
        # a caller reading MLXTrainOutput and a callback reading on_log agree.
        final_metrics = {
            "train_loss": avg_loss,
            "train_runtime": total_time,
            "train_steps": completed_steps,
            "total_train_steps": total_steps,
            "trained_tokens": trained_tokens,
            # Two rates, not one. This payload now reaches HF integrations, and
            # train_samples_per_second is their standard sample-throughput key, so
            # publishing the token rate under it recorded a length-dependent number
            # as samples/s. Samples follow HF's own approximation in speed_metrics
            # (rows in one pass times the epochs run); the token rate keeps its own
            # key, as HF does when num_tokens is available.
            "train_samples_per_second": (
                _train_samples / total_time if total_time > 0 else 0
            ),
            "train_tokens_per_second": (
                trained_tokens / total_time if total_time > 0 else 0
            ),
        }
        # HF logs these through Trainer.log immediately before on_train_end
        # (trainer.py _finalize_training on 5.x, the tail of
        # _inner_training_loop on 4.x), so they land in state.log_history and
        # reach on_log: that is how WandbCallback promotes train_loss /
        # train_runtime into the run summary and how a resumed run's history
        # keeps the previous run's totals. Unconditional there and here -- it is
        # not a DefaultFlowCallback cadence, so logging_strategy="no" still gets
        # this one payload. Every rank appends and fires, like _run_training_log.
        _final_log = dict(final_metrics)
        if self.state.epoch is not None:
            _final_log["epoch"] = self.state.epoch
        _final_record = dict(_final_log)
        _final_record["step"] = self.state.global_step
        self.state.log_history.append(_final_record)
        _fire("on_log", logs=_final_log)

        # HF's WandbCallback and DVCLiveCallback log their final-model artifact by
        # constructing a Torch Trainer around this (MLX) model, which raises
        # AttributeError and would throw away the finished run's result. Skip just
        # that artifact, keep the rest of on_train_end (DVCLive's live.end() trails
        # it), restore the user's callbacks afterwards.
        _final_artifact_modes = self._suppress_torch_only_final_artifacts()
        if _final_artifact_modes:
            _suppressed_names = sorted(
                {type(callback).__name__ for callback, _ in _final_artifact_modes}
            )
            _main_print(
                f"Unsloth: {', '.join(_suppressed_names)} final-model artifacts "
                "need a Torch Trainer and a torch.nn.Module, so they are skipped "
                "for MLX runs. Adapters were still saved to "
                f"{args.output_dir}; per-checkpoint artifacts are unaffected."
            )
        try:
            _fire("on_train_end")
        finally:
            self._restore_final_artifact_modes(_final_artifact_modes)
        _sync_stop()

        return MLXTrainOutput({
            **final_metrics,
            "compile_enabled": bool(_use_compile),
            "compile_support_state": (
                _compile_decision.support_state if _compile_decision is not None else "n/a"
            ),
            "compile_reason": (
                _compile_decision.reason if _compile_decision is not None else ""
            ),
            "compile_policy_mode": (
                _compile_decision.policy_mode if _compile_decision is not None else compile_policy.mode
            ),
            "compile_scope": _compile_scope,
            "compile_shape_guard": (
                _stream_guard_report(
                    _stream_policy, _stream_registry, _stream_scope,
                ).to_dict()
                if _stream_registry is not None
                else _compile_shape_guard_report.to_dict()
            ),
            "patch_mode": getattr(self.args, "patch_mode", "patched"),
            "compile_trace": (
                asdict(self._compile_trace)
                if is_dataclass(getattr(self, "_compile_trace", None))
                else getattr(self, "_compile_trace", None)
            ),
            "compile_auto_tune_applied": list(getattr(self, "_compile_auto_tune_applied", [])),
            "memory_limits_applied": dict(getattr(self, "_memory_limits_applied", {})),
            "base_quantization_config": getattr(
                self.model, "_unsloth_quantization_config", None,
            ),
            "base_quantization_policy": getattr(
                self.model, "_unsloth_quantization_policy", None,
            ),
            "base_quantized_source": getattr(
                self.model, "_unsloth_quantized_source", None,
            ),
            **distributed_diagnostics,
            **self._distributed_result_fields(),
        })

    def _resolve_vlm_processor(self):
        """Resolve the processor used for VLM collation without mutating model."""
        args = self.args
        config = getattr(self.model, "_config", {})
        model_type = config.get("model_type") if isinstance(config, dict) else None
        model_name = getattr(self.model, "_hf_repo", None)

        processor = self.processor
        if processor is None and (
            hasattr(self.tokenizer, "image_processor")
            or (
                hasattr(self.tokenizer, "tokenizer")
                and hasattr(self.tokenizer, "apply_chat_template")
            )
        ):
            processor = self.tokenizer
        if processor is None:
            processor = getattr(self.model, "_processor", None)
        if processor is None:
            raise ValueError(
                "VLM training requires a processor. Pass processor= to MLXTrainer "
                "or load the model with FastLanguageModel.from_pretrained()."
            )

        processor = normalize_vlm_processor_chat_template(
            processor,
            chat_template=getattr(args, "vlm_chat_template", None),
            model_name=model_name,
            model_type=model_type,
            strict=False,
        )
        from .utils import _ensure_vlm_pad_token
        from .loader import _verify_text_only_wrapper
        _ensure_vlm_pad_token(processor)
        processor._unsloth_supports_images = getattr(self.model, "_unsloth_supports_images", None)
        processor._unsloth_modality_model_type = model_type
        try:
            _verify_text_only_wrapper(self.model, model_type, check_causality=False)
        except ValueError as exc:
            processor._unsloth_text_training_error = str(exc)
        else:
            processor._unsloth_text_training_error = None
        self.processor = processor
        return processor

    def _prepare_data(self, is_vlm, defer_vlm_checker=False):
        """Prepare training data. Returns (batches, batch_iter)."""
        args = self.args
        self._streaming_epoch_batch_count = None
        train_dataset = self._train_dataset_for_batches()
        config = getattr(self.model, "_config", {})
        model_type = config.get("model_type") if isinstance(config, dict) else None
        model_name = getattr(self.model, "_hf_repo", None)

        if is_vlm:
            processor = self._resolve_vlm_processor()
        else:
            self.tokenizer = normalize_mlx_chat_template(
                self.tokenizer,
                chat_template=getattr(args, "chat_template", None),
                model_name=model_name,
                model_type=model_type,
                is_vlm=False,
                strict=False,
            )
            if self.tokenizer is not None:
                supports_images = getattr(self.model, "_unsloth_supports_images", None)
                if supports_images and not getattr(self.model, "_is_vlm_model", False):
                    supports_images = False
                    self.tokenizer._unsloth_image_input_error = (
                        f"Unsloth MLX: `{model_type}` takes images in generation only; "
                        "mlx_lm has no image training path."
                    )
                self.tokenizer._unsloth_supports_images = supports_images
                self.tokenizer._unsloth_modality_model_type = model_type

        if self.preference_kind:
            if self.distributed_world_size > 1:
                raise ValueError(
                    "Unsloth MLX preference: distributed training is not supported."
                )
            if args.streaming:
                raise ValueError(
                    "Unsloth MLX preference: streaming datasets are not supported."
                )
            _reject_group_by_length(_resolve_text_dataset_order(args), "preference")
            # A cadence is optional (a callback can raise should_evaluate), but selecting a best model needs a metric only an evaluation produces.
            _sampling_eval = bool(getattr(args, "generate_during_eval", False))
            # Match the loop trigger: eval_steps > 0 under eval_strategy 'no' never evaluates, and epoch is a cadence without eval_steps.
            _eval_cadence = (
                (
                    _resolve_interval_steps(args.eval_steps, 1) > 0
                    and self._static_eval_cadence_enabled()
                )
                or self._epoch_cadence_enabled("eval_strategy")
            )
            if self.eval_dataset is None and (
                args.load_best_model_at_end or args.early_stopping_patience > 0
            ):
                raise ValueError(
                    "Unsloth MLX preference: best-model loading and early "
                    "stopping select on an evaluation metric, so they need an "
                    "eval_dataset."
                )
            _splits = (
                list(self.eval_dataset.values())
                if isinstance(self.eval_dataset, dict)
                else [] if self.eval_dataset is None else [self.eval_dataset]
            )
            # Scoring nothing still reports eval_loss 0.0: a best watermark no real evaluation can beat, and a reset of early stopping's patience.
            if self.eval_dataset is not None and not _splits:
                raise ValueError(
                    "Unsloth MLX preference: evaluation requires at least one "
                    "eval split to score."
                )
            # Eval splits are read once, never indexed; len() stands in for proof the pass ends,
            # which arbitrary iterables lack, so bare generators are refused (endless ones hang).
            for _split in _splits:
                try:
                    _size = len(_split)
                except (TypeError, AttributeError) as exc:
                    raise ValueError(
                        "Unsloth MLX preference: evaluation requires a finite "
                        "eval dataset, one that reports its own length."
                    ) from exc
                if _size == 0:
                    raise ValueError(
                        "Unsloth MLX preference: the eval dataset is empty."
                    )
            if (
                self.eval_dataset is not None
                and getattr(args, "max_eval_batches", None) is not None
            ):
                raise ValueError(
                    "Unsloth MLX preference: max_eval_batches bounds an "
                    "unbounded lazy eval stream by batch count, and preference "
                    "evaluation scores a finite plan instead. Shorten the "
                    "eval_dataset instead."
                )
            if _sampling_eval:
                if is_vlm:
                    raise ValueError(
                        "Unsloth MLX preference: generate_during_eval samples "
                        "from token ids alone, so a vision-language model's "
                        "prompts would lose their images. Turn it off for this "
                        "model."
                    )
                if self.eval_dataset is None:
                    raise ValueError(
                        "Unsloth MLX preference: generate_during_eval needs an "
                        "eval_dataset to sample prompts from."
                    )
                if int(args.generation_max_tokens) >= int(args.max_seq_length):
                    raise ValueError(
                        "Unsloth MLX preference: generation_max_tokens must be "
                        "smaller than max_seq_length, or no prompt tokens remain."
                    )
                if int(args.num_generation_prompts) < 1:
                    raise ValueError(
                        "Unsloth MLX preference: num_generation_prompts must be "
                        "at least 1."
                    )
                self._generation_defaults = _build_generation_defaults(args)
                if not _eval_cadence:
                    print(
                        "Unsloth: generate_during_eval is on but no evaluation "
                        "cadence is set; sampling runs only when a callback "
                        "requests an evaluation."
                    )
            # Without a cadence _best_step stays None and the restore is silently skipped; a callback may own the cadence, so only notice.
            if (
                self.eval_dataset is not None
                and not _eval_cadence
                and (
                    args.load_best_model_at_end
                    or args.early_stopping_patience > 0
                )
            ):
                print(
                    "Unsloth: load_best_model_at_end/early_stopping_patience "
                    "need evaluations to select between, but no evaluation "
                    "cadence is set. Set eval_steps > 0 or "
                    "eval_strategy='epoch', or have a callback request "
                    "evaluations; otherwise no best model is tracked."
                )
            if (
                self._batches is not None
                or getattr(self, "_eval_batches_labeled", None) is not None
            ):
                raise ValueError(
                    "Unsloth MLX preference: prebuilt SFT or response-masked "
                    "batches are not compatible with preference objectives."
                )
            if args.train_on_completions or args.assistant_only_loss or (
                args.completion_only_loss is not None
            ):
                raise ValueError(
                    "Unsloth MLX preference: SFT completion masking options are "
                    "not compatible with preference objectives."
                )
            if float(getattr(args, "label_smoothing_factor", 0.0) or 0.0):
                raise ValueError(
                    "Unsloth MLX preference: label_smoothing_factor is an SFT "
                    "option. Use label_smoothing on MLXDPOConfig or MLXCPOConfig."
                )
            if not math.isfinite(float(args.beta)) or float(args.beta) < 0:
                raise ValueError("Unsloth MLX preference: beta must be finite and non-negative.")
            if self.preference_kind == "kto":
                objective = self._kto_objective(args)
                if objective.with_kl and args.per_device_train_batch_size <= 1:
                    raise ValueError(
                        "Unsloth MLX KTO: loss_type='kto' needs "
                        "per_device_train_batch_size > 1, since each row's KL term "
                        "scores its prompt against another row's completion in its "
                        "batch; with one row it equals the row's own reward."
                    )
            if self.preference_kind == "dpo":
                smoothing = float(args.label_smoothing)
                if not math.isfinite(smoothing) or not 0 <= smoothing < 0.5:
                    raise ValueError(
                        "Unsloth MLX DPO: label_smoothing must be in [0, 0.5)."
                    )
                if bool(getattr(args, "precompute_ref_log_probs", False)) and not bool(
                    args.reference_free
                ) and bool(getattr(args, "sync_ref_model", False)):
                    raise ValueError(
                        "Unsloth MLX DPO: precompute_ref_log_probs scores "
                        "the reference once, and sync_ref_model moves it "
                        "during the run. Use one of the two."
                    )
            if self._syncs_reference(args):
                alpha = float(args.ref_model_mixup_alpha)
                if not math.isfinite(alpha) or not 0 <= alpha <= 1:
                    raise ValueError(
                        f"Unsloth MLX {self.preference_kind.upper()}: "
                        "ref_model_mixup_alpha must be in [0, 1]."
                    )
                if int(args.ref_model_sync_steps) < 1:
                    raise ValueError(
                        f"Unsloth MLX {self.preference_kind.upper()}: "
                        "ref_model_sync_steps must be at least 1."
                    )
            if bool(getattr(args, "precompute_ref_log_probs", False)) and self._uses_reference(args):
                chunk = getattr(args, "precompute_ref_batch_size", None)
                if chunk is not None and int(chunk) < 1:
                    raise ValueError(
                        f"Unsloth MLX {self.preference_kind.upper()}: "
                        "precompute_ref_batch_size must be at least 1."
                    )
            try:
                len(train_dataset)
                train_dataset[0]
            except (TypeError, AttributeError, KeyError, IndexError) as exc:
                raise ValueError(
                    "Unsloth MLX preference: training requires a non-empty finite "
                    "map-style dataset."
                ) from exc
            total_batches_needed = (
                args.max_steps * args.gradient_accumulation_steps
                if args.max_steps > 0 else None
            )
            preference_epochs = (
                args.num_train_epochs
                if args.max_steps <= 0 and args.num_train_epochs > 0 else None
            )
            self._prepared_batches_include_epochs = preference_epochs is not None
            if self.preference_kind == "grpo":
                return self._create_grpo_plan(
                    train_dataset, total_batches_needed, preference_epochs,
                ), None
            if self.preference_kind == "kto":
                return create_kto_batch_plan(
                    train_dataset,
                    self.tokenizer,
                    batch_size=args.per_device_train_batch_size,
                    kl_batch_size=args.per_device_train_batch_size,
                    length_policy=self._preference_length_policy(args),
                    with_kl=self._kto_objective(args).with_kl,
                    num_batches=total_batches_needed,
                    num_epochs=preference_epochs,
                    grad_accum=args.gradient_accumulation_steps,
                    append_eos=bool(args.append_eos),
                    formatting_func=self.formatting_func,
                    dataset_order=args.dataset_order,
                    preserve_dataset_order=args.preserve_dataset_order,
                    seed=args.seed,
                    **self._preference_vision_options(),
                ), None
            return create_preference_batch_plan(
                train_dataset,
                self.tokenizer,
                batch_size=args.per_device_train_batch_size,
                length_policy=self._preference_length_policy(args),
                num_batches=total_batches_needed,
                num_epochs=preference_epochs,
                grad_accum=args.gradient_accumulation_steps,
                dataset_order=args.dataset_order,
                preserve_dataset_order=args.preserve_dataset_order,
                seed=args.seed,
                append_eos=bool(args.append_eos),
                formatting_func=self.formatting_func,
                shared_prompt_ratio=self._shared_prompt_ratio(args),
                shared_prompt_notices=self._shared_prompt_notices,
                length_sorted_windows=(
                    not self._is_vlm
                    and _should_length_sort_windows(
                        args,
                        world_size=self.distributed_world_size,
                        preference_kind=self.preference_kind,
                    )
                ),
                **self._preference_vision_options(),
            ), None

        if self._batches is not None:
            return self._batches, None

        total_batches_needed = (
            args.max_steps * args.gradient_accumulation_steps
            if args.max_steps > 0 else None
        )
        text_completion_only_loss = _text_completion_only_loss_arg(args)
        text_assistant_only_loss = _text_assistant_only_loss_arg(args)
        comm_group = self.distributed_world

        if is_vlm:
            if text_assistant_only_loss:
                raise ValueError(
                    "Unsloth MLX VLM: assistant_only_loss=True is not supported for "
                    "vision-language models. Set assistant_only_loss=False, or use "
                    "train_on_responses_only for response masking."
                )
            _vlm_mask_fn = getattr(self, '_vlm_response_mask_fn', None)
            vlm_dataset_order = _resolve_text_dataset_order(args)
            _reject_group_by_length(vlm_dataset_order, "vlm")
            vlm_num_epochs = (
                args.num_train_epochs
                if (
                    args.max_steps <= 0
                    and args.num_train_epochs > 0
                    and vlm_dataset_order == "torch_randperm"
                )
                else None
            )
            if args.streaming:
                vlm_prefetch_depth = _validate_streaming_prefetch(
                    getattr(args, "streaming_prefetch_batches", 0)
                )
                if vlm_prefetch_depth and self.distributed_world_size > 1:
                    if not getattr(self, "_mlx_prefetch_ddp_notice", False):
                        self._mlx_prefetch_ddp_notice = True
                        if getattr(self, "_distributed_is_main_process", True):
                            print(
                                "Unsloth: streaming_prefetch_batches is "
                                "single-process only; continuing "
                                "synchronously under DDP."
                            )
                    vlm_prefetch_depth = 0
                vlm_lazy = not _vlm_has_sized_index_space(train_dataset)
                if vlm_lazy and self.distributed_world_size > 1:
                    raise ValueError(
                        "Unsloth MLX VLM: DDP training with an unsized "
                        "streaming VLM source is not supported (every rank "
                        "would re-consume the global stream). Use a sized "
                        "dataset or single-process training; rank-owned lazy "
                        "VLM dispatch is a planned follow-up."
                    )
                vlm_require_replayable = bool(
                    getattr(self, "_resume_from_checkpoint", None)
                )
                vlm_expected_rows = None
                if vlm_lazy and args.max_steps <= 0 and args.num_train_epochs > 0:
                    declared = _mlx_declared_iterable_length(train_dataset)
                    if declared is None:
                        raise ValueError(
                            "Unsloth MLX VLM: num_train_epochs requires a "
                            "streaming iterable with an explicit reliable "
                            "__len__. Use max_steps for an unsized source."
                        )
                    if declared == 0:
                        raise ValueError(
                            "Unsloth MLX VLM: streaming iterable declares zero rows."
                        )
                    self._streaming_epoch_batch_count = math.ceil(
                        declared / args.per_device_train_batch_size
                    )
                    if (
                        self._streaming_epoch_batch_count
                        % args.gradient_accumulation_steps
                    ):
                        raise ValueError(
                            "Unsloth MLX: streaming num_train_epochs requires "
                            "the total epoch micro-batches to be divisible by "
                            "gradient_accumulation_steps. Use max_steps or "
                            "adjust the accumulation factor."
                        )
                    vlm_expected_rows = declared
                    vlm_require_replayable = True
                self._mlx_prefetch_control = {
                    "eligible": bool(vlm_prefetch_depth and vlm_lazy),
                }
                vlm_resume_skip = (
                    int(getattr(self, "_mlx_resume_step_for_prefetch", 0))
                    * args.gradient_accumulation_steps
                )
                # Anchor-free: expansion can exceed max_seq_length.
                self._mlx_stream_width_policy = (
                    _StreamWidthPolicy(StreamShapeGrid()) if vlm_lazy else None
                )
                return None, iterate_vlm_training_batches(
                    dataset=train_dataset,
                    processor=processor,
                    config=config,
                    batch_size=args.per_device_train_batch_size,
                    max_seq_length=args.max_seq_length,
                    image_size=getattr(args, "image_size", None),
                    seed=args.seed,
                    response_mask_fn=_vlm_mask_fn,
                    formatting_func=self.formatting_func,
                    dataset_order=vlm_dataset_order,
                    completion_only_loss=text_completion_only_loss,
                    comm_group=comm_group,
                    require_replayable=vlm_require_replayable,
                    expected_rows_per_pass=vlm_expected_rows,
                    prefetch_batches=vlm_prefetch_depth if vlm_lazy else 0,
                    prefetch_skip_batches=(
                        vlm_resume_skip
                        if vlm_prefetch_depth and vlm_lazy else 0
                    ),
                    prefetch_control=self._mlx_prefetch_control,
                    width_policy=self._mlx_stream_width_policy,
                )
            else:
                self._prepared_batches_include_epochs = vlm_num_epochs is not None
                plan = _create_vlm_batch_plan(
                    dataset=train_dataset,
                    processor=processor,
                    config=config,
                    batch_size=args.per_device_train_batch_size,
                    max_seq_length=args.max_seq_length,
                    image_size=getattr(args, "image_size", None),
                    num_batches=total_batches_needed,
                    seed=args.seed,
                    response_mask_fn=_vlm_mask_fn,
                    formatting_func=self.formatting_func,
                    dataset_order=vlm_dataset_order,
                    num_epochs=vlm_num_epochs,
                    completion_only_loss=text_completion_only_loss,
                    comm_group=comm_group,
                )
                batches = [] if plan is None else plan
                run_checker = _vlm_mask_fn is not None and len(batches) > 0
                if defer_vlm_checker:
                    # Preflight owns collectives; rank-local prep must stay collective-free.
                    self._deferred_vlm_all_masked_check = (
                        (lambda: _check_vlm_all_masked(
                            batches,
                            comm_group=comm_group,
                            world_size=self.distributed_world_size,
                        ))
                        if run_checker else None
                    )
                    return batches, None
                if run_checker:
                    _check_vlm_all_masked(
                        batches,
                        comm_group=comm_group,
                        world_size=self.distributed_world_size,
                    )
                return batches, None
        else:
            chat_tmpl = getattr(args, "chat_template", None)
            if args.streaming:
                text_dataset_order = _resolve_text_dataset_order(args)
                _reject_group_by_length(text_dataset_order, "streaming")
                expected_rows_per_pass = None
                require_replayable = bool(
                    getattr(self, "_resume_from_checkpoint", None)
                )
                response_mask_fn = getattr(
                    train_dataset, "_response_mask_fn", None,
                ) or getattr(self, "_mlx_response_mask_fn", None)
                if (
                    _is_mlx_lazy_text_source(train_dataset)
                    and args.max_steps <= 0
                    and args.num_train_epochs > 0
                ):
                    def _resolve_source_length():
                        length = _mlx_declared_iterable_length(train_dataset)
                        return -1 if length is None else length

                    source_length = _mlx_rank0_resolve_int(
                        comm_group,
                        _resolve_source_length,
                        "resolving the streaming text source length",
                    )
                    if source_length < 0:
                        raise ValueError(
                            "Unsloth MLX: num_train_epochs requires a streaming "
                            "text iterable with an explicit reliable __len__. Use "
                            "max_steps for an unsized source."
                        )
                    if source_length == 0:
                        raise ValueError(
                            "Unsloth MLX: streaming text iterable declares zero rows."
                        )
                    global_batch_size = (
                        args.per_device_train_batch_size
                        * self.distributed_world_size
                    )
                    self._streaming_epoch_batch_count = math.ceil(
                        source_length / global_batch_size
                    )
                    if (
                        self._streaming_epoch_batch_count
                        % args.gradient_accumulation_steps
                    ):
                        raise ValueError(
                            "Unsloth MLX: streaming num_train_epochs requires "
                            "the total epoch micro-batches to be divisible by "
                            "gradient_accumulation_steps. Use max_steps or "
                            "adjust the accumulation factor."
                        )
                    expected_rows_per_pass = source_length
                    require_replayable = True
                prefetch_depth = _validate_streaming_prefetch(
                    getattr(args, "streaming_prefetch_batches", 0)
                )
                if prefetch_depth and self.distributed_world_size > 1:
                    if not getattr(self, "_mlx_prefetch_ddp_notice", False):
                        self._mlx_prefetch_ddp_notice = True
                        if getattr(self, "_distributed_is_main_process", True):
                            print(
                                "Unsloth: streaming_prefetch_batches is "
                                "single-process only; continuing "
                                "synchronously under DDP."
                            )
                    prefetch_depth = 0
                self._mlx_prefetch_control = {
                    "eligible": bool(
                        prefetch_depth
                        and _is_mlx_lazy_text_source(train_dataset)
                    ),
                }
                resume_skip = (
                    int(getattr(self, "_mlx_resume_step_for_prefetch", 0))
                    * args.gradient_accumulation_steps
                )
                self._mlx_stream_width_policy = (
                    _StreamWidthPolicy(
                        StreamShapeGrid(anchor=int(args.max_seq_length)),
                    )
                    if (
                        _is_mlx_lazy_text_source(train_dataset)
                        and int(args.max_seq_length) >= STREAM_GRID_FLOOR_WIDTH
                    )
                    else None
                )
                return None, iterate_training_batches(
                    dataset=train_dataset,
                    tokenizer=self.tokenizer,
                    batch_size=args.per_device_train_batch_size,
                    max_seq_length=args.max_seq_length,
                    seed=args.seed,
                    dataset_text_field=args.dataset_text_field,
                    formatting_func=self.formatting_func,
                    chat_template=chat_tmpl,
                    model_name=model_name,
                    model_type=model_type,
                    append_eos=bool(getattr(args, "append_eos", True)),
                    completion_only_loss=text_completion_only_loss,
                    assistant_only_loss=text_assistant_only_loss,
                    response_mask_fn=response_mask_fn,
                    dataset_order=text_dataset_order,
                    comm_group=comm_group,
                    require_replayable=require_replayable,
                    expected_rows_per_pass=expected_rows_per_pass,
                    length_window_batches=_validate_streaming_length_window(
                        getattr(
                            args, "streaming_text_length_window_batches", 8,
                        )
                    ),
                    width_policy=self._mlx_stream_width_policy,
                    prefetch_batches=prefetch_depth,
                    prefetch_skip_batches=resume_skip if prefetch_depth else 0,
                    prefetch_control=self._mlx_prefetch_control,
                )
            else:
                batch_kwargs = dict(
                    dataset=train_dataset,
                    tokenizer=self.tokenizer,
                    batch_size=args.per_device_train_batch_size,
                    max_seq_length=args.max_seq_length,
                    num_batches=total_batches_needed,
                    seed=args.seed,
                    dataset_text_field=args.dataset_text_field,
                    formatting_func=self.formatting_func,
                    chat_template=chat_tmpl,
                    model_name=model_name,
                    model_type=model_type,
                    append_eos=bool(getattr(args, "append_eos", True)),
                    assistant_only_loss=text_assistant_only_loss,
                    comm_group=comm_group,
                )
                text_dataset_order = _resolve_text_dataset_order(args)
                if text_dataset_order != "default":
                    batch_kwargs["dataset_order"] = text_dataset_order
                    batch_kwargs["grad_accum"] = args.gradient_accumulation_steps
                    if (
                        args.max_steps <= 0
                        and args.num_train_epochs > 0
                        and text_dataset_order in (
                            "torch_randperm", "length_grouped",
                        )
                    ):
                        batch_kwargs["num_epochs"] = args.num_train_epochs
                        self._prepared_batches_include_epochs = True
                    batch_kwargs["completion_only_loss"] = text_completion_only_loss
                    batch_kwargs["length_sorted_windows"] = _should_length_sort_windows(
                        args, world_size=self.distributed_world_size,
                    )
                    batches = _create_ordered_text_plan(**batch_kwargs)
                else:
                    batch_kwargs["completion_only_loss"] = text_completion_only_loss
                    batches = _create_text_batch_plan(**batch_kwargs)
                return batches, None

    def save_model(self, output_dir=None):
        """Save LoRA adapters or full merged model (if no LoRA)."""
        paused_prefetcher = self._quiesce_prefetcher_for_save()
        try:
            return self._save_model_impl(output_dir)
        finally:
            # A mid-training save pauses the producer for exclusivity and resumes it; only end-of-training closes it terminally.
            if paused_prefetcher is not None:
                paused_prefetcher.resume()

    def _save_model_impl(self, output_dir=None):
        from .utils import (
            _coerce_mlx_lora_scale,
            _read_mlx_lora_dropout,
            _infer_mlx_lora_rank,
            save_merged_model,
        )
        output_dir = output_dir or self.args.output_dir

        # Detect LoRA from module structure so reloaded or frozen adapters still take the adapter-save path.
        adapter_tensors = collect_mlx_lora_adapter_tensors(self.model)
        has_lora = bool(adapter_tensors)

        if has_lora:
            hf_repo = getattr(self.model, "_hf_repo", None) or ""


            # None on failure, not mis-scaled placeholders; _enrich_mlx_adapter_config retries.
            _lora_rank = _lora_scale = _lora_dropout = None
            for _, m in iter_mlx_lora_modules(self.model):
                inferred_rank = _infer_mlx_lora_rank(m)
                if inferred_rank is None:
                    continue
                _lora_rank = inferred_rank
                # _coerce_mlx_lora_scale handles LoRASwitchLinear's per-expert mx.array, where raw float() or .item() raise.
                _lora_scale = _coerce_mlx_lora_scale(getattr(m, "scale", 1.0))
                _lora_dropout = _read_mlx_lora_dropout(m)
                break

            from .utils import _get_transformer_layers
            layers = _get_transformer_layers(self.model)
            # mlx-lm.load_adapters() attr-accesses config.num_layers, so the key MUST be present; -1 is the legacy all-layers sentinel.
            try:
                _num_layers = len(layers) if layers is not None else -1
            except TypeError:
                _num_layers = -1
            if _num_layers <= 0:
                _num_layers = -1

            adapter_config = {
                "fine_tune_type": "lora",
                "peft_type": "LORA",
                "base_model_name_or_path": hf_repo,
                "learning_rate": self.args.learning_rate,
                "max_steps": self.args.max_steps,
                "max_seq_length": self.args.max_seq_length,
                "use_cce": self.args.use_cce,
                "base_quantization_config": getattr(
                    self.model, "_unsloth_quantization_config", None,
                ),
                "base_quantization_policy": getattr(
                    self.model, "_unsloth_quantization_policy", None,
                ),
                "base_quantized_source": getattr(
                    self.model, "_unsloth_quantized_source", None,
                ),
            }
            adapter_config["num_layers"] = _num_layers
            if _lora_rank is not None:
                adapter_config["lora_parameters"] = {
                    "rank": _lora_rank,
                    "scale": _lora_scale,
                    "dropout": _lora_dropout,
                }
                # mlx-vlm reads top-level rank/scale/dropout instead.
                adapter_config["rank"] = _lora_rank
                adapter_config["scale"] = _lora_scale
                adapter_config["dropout"] = _lora_dropout

            # Keep intentionally trained non-LoRA tensors outside any LoRA module but drop wrapped base weights inside
            # one, else q_proj.weight under a LoRA-wrapped q_proj re-leaks the Unsloth reload bug; uses the shared
            # filter to match save_trainable_adapters / _merged.
            trainable = dict(tree_flatten(self.model.trainable_parameters()))
            adapter_keys = set(adapter_tensors)
            lora_module_prefixes = tuple(
                f"{name}." for name, _ in iter_mlx_lora_modules(self.model)
                if name
            )
            from .utils import _is_base_tensor_inside_lora_module
            has_root_lora_module = any(
                name == "" for name, _ in iter_mlx_lora_modules(self.model)
            )
            has_non_lora_trainable = any(
                key not in adapter_keys
                and not _is_base_tensor_inside_lora_module(
                    key, lora_module_prefixes, has_root_lora_module,
                )
                for key in trainable
            )
            if has_non_lora_trainable:
                save_trainable_adapters(
                    self.model, output_dir, adapter_config=adapter_config,
                )
            else:
                save_lora_adapters(
                    self.model, output_dir, adapter_config=adapter_config,
                )
            _processor = self.processor or getattr(self.model, "_processor", None)
            sources = (
                getattr(self.model, "_config_src_path", None),
                getattr(self.model, "_src_path", None),
            )
            if _processor is not None:
                from .utils import _save_vlm_processor_assets
                _save_vlm_processor_assets(_processor, output_dir, sources)
            else:
                self.tokenizer.save_pretrained(output_dir)
                import shutil
                from pathlib import Path
                from .utils import _asset_link_stays_in_the_model
                dst_config = Path(output_dir) / "config.json"
                for src_path in sources:
                    if src_path is None:
                        continue
                    # Override dirs link back to the snapshot: a refused link falls through.
                    src_config = Path(src_path) / "config.json"
                    if src_config.exists() and _asset_link_stays_in_the_model(src_config, src_path):
                        if not dst_config.exists():
                            shutil.copy(str(src_config), str(dst_config))
                        break

            print(f"Unsloth: LoRA adapters saved to {output_dir}")
        else:
            save_merged_model(self.model, self.tokenizer, output_dir)


class MLXORPOTrainer(MLXTrainer):
    """MLX trainer for Odds Ratio Preference Optimization."""

    config_class = MLXORPOConfig
    preference_kind = "orpo"


class MLXDPOTrainer(MLXTrainer):
    """MLX trainer for Direct Preference Optimization."""

    config_class = MLXDPOConfig
    preference_kind = "dpo"

    def __init__(self, *args, ref_model=None, **kwargs):
        self.ref_model = ref_model
        super().__init__(*args, **kwargs)


class MLXKTOTrainer(MLXTrainer):
    """MLX KTO trainer for unpaired labeled completions; reference chosen as in MLXDPOTrainer."""

    config_class = MLXKTOConfig
    preference_kind = "kto"

    # Positional order differs from MLXTrainer's: the config has always come fourth here.
    def __init__(
        self, model, tokenizer, train_dataset, args=None, eval_dataset=None,
        processor=None, ref_model=None, model_adapter_name=None,
        ref_adapter_name=None, **kwargs,
    ):
        self.ref_model = ref_model
        self.model_adapter_name = model_adapter_name
        self.ref_adapter_name = ref_adapter_name
        super().__init__(
            model, tokenizer, train_dataset, args=args, eval_dataset=eval_dataset,
            processor=processor, **kwargs,
        )

    def _reference_adapter_names(self, args):
        return self.model_adapter_name, self.ref_adapter_name


class MLXGRPOTrainer(MLXTrainer):
    """MLX GRPO trainer matching TRL's GRPOTrainer; reward_funcs get prompts, completions, completion_ids, dataset
    columns and trainer_state, return one reward or None each; seq-cls model entries use reward_processing_classes;
    beta != 0 reference: adapters-disabled model or starting weights."""

    config_class = MLXGRPOConfig
    preference_kind = "grpo"

    def __init__(self, *args, reward_funcs, reward_processing_classes=None, **kwargs):
        self.reward_funcs = grpo_reward_funcs(reward_funcs, reward_processing_classes)
        super().__init__(*args, **kwargs)
        args = self.args
        eval_batch_size = args.per_device_eval_batch_size or args.per_device_train_batch_size
        if self.eval_dataset is not None and eval_batch_size % args.num_generations:
            raise ValueError(
                f"Unsloth MLX GRPO: per_device_eval_batch_size={eval_batch_size} must be "
                f"divisible by num_generations={args.num_generations}, so each "
                "evaluation batch holds whole groups."
            )
        if args.reward_weights is not None and len(args.reward_weights) != len(self.reward_funcs):
            raise ValueError(
                f"Unsloth MLX GRPO: {len(args.reward_weights)} reward_weights for "
                f"{len(self.reward_funcs)} reward functions."
            )
        # As on CUDA, a vLLM engine samples rollouts; only for plain LoRA on an engine sharing the trained base.
        from . import vllm_utils

        engine = getattr(self.model, "vllm_engine", None)
        adapted = vllm_utils.plain_lora(self.model)
        shared = getattr(self.model, "_unsloth_vllm_shared", False)
        if args.use_vllm and engine is None:
            raise ValueError(
                "Unsloth MLX GRPO: use_vllm samples with the vLLM engine that "
                "from_pretrained(fast_inference=True) starts when vllm-metal is installed; this model has none."
            )
        if args.use_vllm and not adapted:
            raise ValueError(
                "Unsloth MLX GRPO: use_vllm needs plain LoRA training; the vLLM engine keeps the loaded weights and "
                "applies only LoRA A/B, so full fine-tuning, DoRA, QAT, MoE expert LoRA and trained full modules "
                "sample on MLX."
            )
        if args.use_vllm and not shared:
            raise ValueError(
                "Unsloth MLX GRPO: use_vllm needs an in-process vLLM engine that shares the training model's weights; "
                "this one loaded its own copy (a multiprocess engine, or a layout it could not match), so its base "
                "differs from the one being trained and GRPO samples on MLX."
            )
        self._grpo_vllm = engine is not None and adapted and shared
        max_tokens = grpo_sampling(args).max_tokens
        if max_tokens >= args.max_seq_length:
            raise ValueError(
                f"Unsloth MLX GRPO: completions of up to {max_tokens} tokens leave no "
                f"room for a prompt within max_seq_length={args.max_seq_length}."
            )
        if args.sync_ref_model and not self._syncs_reference(args):
            import warnings
            warnings.warn(
                "Unsloth MLX GRPO: sync_ref_model has no effect here: with beta=0 "
                "there is no reference, and with adapters the reference is the base "
                "model with them disabled, as on CUDA Unsloth.",
                stacklevel=2,
            )

    def _uses_reference(self, args):
        return float(args.beta) != 0.0

    def _grpo_vllm_params(self, plan):
        """Rollout SamplingParams kwargs when this GRPO run samples through the model's vLLM engine, else None."""
        if not getattr(self, "_grpo_vllm", False):
            return None
        return vllm_rollout_params(grpo_sampling(self.args), plan.eos_id, self.args.vllm_sampling_params)

    def _syncs_reference(self, args):
        adapted = next(iter_mlx_lora_modules(self.model), None) is not None
        return super()._syncs_reference(args) and not adapted

    def _grpo_vision_options(self):
        options = self._preference_vision_options()
        options.pop("image_size", None)  # TRL's GRPO hands the processor its images as given
        return options

    def _create_grpo_plan(self, dataset, num_batches, num_epochs):
        args = self.args
        if args.dataset_order != "default" or args.preserve_dataset_order:
            raise ValueError(
                "Unsloth MLX GRPO: prompts are ordered as TRL's RepeatSampler orders "
                "them; set shuffle_dataset=False for dataset order."
            )
        plan = create_grpo_batch_plan(
            dataset, self.tokenizer, num_generations=args.num_generations,
            batch_size=args.per_device_train_batch_size,
            steps_per_generation=args.steps_per_generation,
            num_iterations=args.num_iterations,
            grad_accum=args.gradient_accumulation_steps, sampling=grpo_sampling(args),
            score_temperature=args.temperature,
            max_seq_length=args.max_seq_length, scale_rewards=args.scale_rewards,
            mask_truncated_completions=args.mask_truncated_completions,
            with_reference=self._uses_reference(args),
            max_prompt_length=args.max_prompt_length, shuffle=args.shuffle_dataset,
            seed=args.seed, num_batches=num_batches, num_epochs=num_epochs,
            # vLLM rollouts return no MLX log-prob arrays.
            rollout_logprobs_as_old=args.rollout_logprobs_as_old and not self._grpo_vllm,
            **self._grpo_vision_options(), **grpo_layout_options(
                grpo_objective(args), distributed=getattr(self, "distributed_world_size", 1) > 1,
            ),
            sample_weighting=grpo_sample_weighting(args),
            prefix_grouping=grpo_prefix_grouping(
                args, distributed=getattr(self, "distributed_world_size", 1) > 1, model=self.model,
                announced=vars(self).setdefault("_grpo_prefix_announced", set()),
                hint=self.is_main_process,
            ),
            # =1 scores every old log-prob in a forward of its own, whose dropout or NEFTune noise moves a first ratio off 1.
            first_pass_old_logps=os.environ.get("UNSLOTH_GRPO_SCORE_OLD_LOGPS", "0") != "1",
        )
        # A resumed run generates at once, so its widths are planned from there.
        resume = getattr(self, "_resume_from_checkpoint", None)
        if resume:
            _require_complete_resume_checkpoint(resume)
            plan.start_at(_mlx_resume_microstep(
                int(load_trainer_state(resume).get("global_step", 0)),
                _mlx_epoch_microbatches(
                    args, plan, includes_epochs=self._prepared_batches_include_epochs,
                ),
                args.gradient_accumulation_steps,
            ))
        return plan


class MLXCPOTrainer(MLXTrainer):
    """MLX trainer for Contrastive Preference Optimization."""

    config_class = MLXCPOConfig
    preference_kind = "cpo"


def _create_labeled_batches(dataset, tokenizer, mask_fn, batch_size,
                            max_seq_length, formatting_func=None,
                            dataset_text_field="text", num_batches=None,
                            seed=42, chat_template=None,
                            model_name=None, model_type=None,
                            append_eos=True, dataset_order="default",
                            preserve_dataset_order=False,
                            num_epochs=None, return_dataset=False,
                            comm_group=None, distributed_pad_mode="cycle",
                            return_plan=False, grad_accum=None,
                            length_sorted_windows=False):
    """Tokenized, length-sorted, right-padded mx.arrays; batch and labels are (BS, padded_len)
    padded with pad_token_id and -100; lengths are (BS, 2) [1, actual_len], half-open."""
    eos_id = tokenizer.eos_token_id
    tokenizer = normalize_mlx_chat_template(
        tokenizer,
        chat_template=chat_template,
        model_name=model_name,
        model_type=model_type,
        is_vlm=False,
        strict=False,
    )
    pad_id = getattr(tokenizer, "pad_token_id", None)
    pad_id = 0 if pad_id is None else int(pad_id)

    all_texts = []
    for item in dataset:
        if formatting_func is not None:
            result = formatting_func(item)
            texts = collect_mlx_texts(
                tokenizer, result, dataset_text_field=dataset_text_field,
                is_vlm=False,
            )
        else:
            texts = collect_mlx_texts(
                tokenizer, item, dataset_text_field=dataset_text_field,
                is_vlm=False,
            )

        for text in texts:
            if text:
                all_texts.append(text)

    # 2. Tokenize + mask in parallel (HF fast tokenizers are thread-safe).
    def _process_text(text):
        encoded = encode_mlx_text(tokenizer, text)
        # Mirror `_prepare_dataset`'s EOS contract; mismatch desyncs labeled vs unlabeled.
        if append_eos and eos_id is not None and (not encoded or encoded[-1] != eos_id):
            encoded.append(eos_id)
        if len(encoded) > max_seq_length:
            encoded = encoded[:max_seq_length]
        if len(encoded) < 2:
            return None
        result = mask_fn({"input_ids": [encoded]})
        labels = result["labels"]
        if hasattr(labels, "tolist"):
            labels = labels.tolist()
        return (encoded, labels[0])

    # Drop all -100 rows: truncation can cut response_part; mean cross_entropy is NaN on 0/0.
    def _has_valid_labels(labels):
        """Return whether a response-masked row still has trainable labels."""
        # Loss supervises labels[1:] (causal shift), so the first label never trains.
        return any(label != -100 for label in labels[1:])

    max_workers = min(4, os.cpu_count() or 1)
    all_items = []
    n_before_filter = 0
    n_removed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        for result in executor.map(_process_text, all_texts):
            if result is not None:
                n_before_filter += 1
                if _has_valid_labels(result[1]):
                    all_items.append(result)
                else:
                    n_removed += 1

    if n_removed > 0:
        print(
            f"Unsloth: Removed {n_removed} out of {n_before_filter} samples "
            f"from train_dataset where all labels were -100 "
            f"(no response found after truncation). "
            f"This prevents NaN loss during training."
        )

    if not all_items:
        raise ValueError(
            "No training data found after tokenization. "
            "Check your dataset and formatting_func."
        )

    # Sample order must agree with unlabeled create_ordered_batches (utils.py:2845-2849) so train_on_responses_only sees the same stream.
    global_batch_size = _distributed_global_batch_size(batch_size, comm_group)
    _order_requested = preserve_dataset_order or (
        dataset_order not in (None, "default")
    )
    if dataset_order not in (
        None, "default", "sequential", "torch_randperm", "length_grouped",
    ):
        raise ValueError(
            f"Unsloth MLX: unsupported dataset_order={dataset_order!r}. "
            "Expected one of: None, 'default', 'sequential', "
            "'torch_randperm', 'length_grouped'."
        )

    def _order_indices_for_epoch(epoch_idx):
        if preserve_dataset_order or dataset_order == "sequential":
            return list(range(len(all_items)))
        if dataset_order == "torch_randperm":
            from .utils import _torch_randperm_order, _normalize_seed
            # Reseed per epoch (matches create_ordered_batches); normalize a None seed first so seed=None does not raise on the int add.
            order = _torch_randperm_order(
                len(all_items), _normalize_seed(seed) + epoch_idx
            )
            return order
        if dataset_order == "length_grouped":
            from .utils import (
                _length_grouped_order, _length_grouped_window, _normalize_seed,
            )
            return _length_grouped_order(
                [len(item[0]) for item in all_items],
                _length_grouped_window(batch_size, comm_group, grad_accum),
                _normalize_seed(seed) + epoch_idx,
            )
        # legacy default: length-sort once
        return sorted(range(len(all_items)), key=lambda i: len(all_items[i][0]))

    # 3. Build ceil(num_epochs) blocks so `batches[i % len]` cycle reseeds correctly.
    _n_epochs_materialize = (
        max(1, math.ceil(num_epochs)) if num_epochs is not None else 1
    )
    from .utils import (
        _finite_epoch_batch_budget, _finite_text_pad_width, _normalize_seed,
    )
    # max_steps runs reseed each pass up to num_batches, as the unlabeled plan does.
    _expand_to_num_batches = (
        num_epochs is None
        and num_batches is not None
        and not preserve_dataset_order
        and dataset_order in ("torch_randperm", "length_grouped")
    )
    # Seed None is canonicalized so it is deterministic rather than entropy-derived; explicit seeds are unchanged, and
    # visits stay identity since epoch blocks are materialized.
    rng = random.Random(_normalize_seed(seed))

    def _padded_len(batch_indices):
        max_len = max(
            (len(all_items[i][0]) for i in batch_indices if i is not None),
            default=2,
        )
        # +1 for autoregressive shift (mlx-lm iterate_batches parity).
        return _finite_text_pad_width(
            max_len,
            pad_to_multiple=_PAD_MULTIPLE,
            max_seq_length=max_seq_length,
        )

    schedule = []
    widths = []
    cycle_length = None
    epoch_idx = 0
    while True:
        epoch_order = _order_indices_for_epoch(epoch_idx)
        epoch_schedule = []
        for start in range(0, len(epoch_order), global_batch_size):
            batch_indices = epoch_order[start:start + global_batch_size]
            batch_indices = _rank_slice_distributed_batch(
                batch_indices,
                batch_size,
                comm_group=comm_group,
                pad_source=epoch_order,
                pad_mode=distributed_pad_mode,
            )
            if not batch_indices:
                continue
            epoch_schedule.append((tuple(batch_indices), _padded_len(batch_indices)))

        # 4. Legacy length-sort: shuffle batches so adjacent steps differ.
        if not _order_requested:
            rng.shuffle(epoch_schedule)
        for batch_indices, padded_len in epoch_schedule:
            schedule.append(batch_indices)
            widths.append(padded_len)
        # One dataset pass == this epoch's micro-batch count (pre-truncation).
        if cycle_length is None and len(epoch_schedule) > 0:
            cycle_length = len(epoch_schedule)

        epoch_idx += 1
        if not epoch_schedule:
            break
        if epoch_idx < _n_epochs_materialize:
            continue
        if _expand_to_num_batches and len(schedule) < num_batches:
            continue
        break

    # Fractional epochs end mid-pass on whole accumulation windows, as HF does.
    if num_batches is None and num_epochs is not None and cycle_length:
        num_batches = _finite_epoch_batch_budget(cycle_length, num_epochs, grad_accum)
    if num_batches is not None and len(schedule) > num_batches:
        schedule = schedule[:num_batches]
        widths = widths[:num_batches]

    plan = FiniteTextBatchPlan(
        tuple(
            _FiniteTextRow(
                _compact_token_row(input_ids),
                offset=1,
                labels=_compact_token_row(labels),
            )
            for input_ids, labels in all_items
        ),
        schedule,
        cycle_length=cycle_length,
        max_seq_length=max_seq_length,
        pad_id=pad_id,
        minimum_width=2,
        widths=widths,
        label_dtype="int32",
    )
    if length_sorted_windows:
        sorted_schedule = _length_sorted_windows(
            schedule, lambda i: len(all_items[i][0]), grad_accum, cycle_length,
        )
        plan.install_length_sorted_windows(
            sorted_schedule, [_padded_len(batch) for batch in sorted_schedule],
        )
    batches = plan if return_plan else plan.materialize_all()

    if return_dataset:
        return batches, _create_response_masked_dataset(all_items)
    return batches


def _create_response_masked_dataset(items):
    """Build a Dataset-like public view from tokenized response-masked rows."""
    rows = [
        {"input_ids": list(input_ids), "labels": list(labels)}
        for input_ids, labels in items
    ]
    try:
        from datasets import Dataset
    except ImportError:
        return rows
    return Dataset.from_list(rows)


def _check_all_masked(batches, max_check=100, comm_group=None, world_size=1):
    """Raise if first N batches are all -100; DDP counts summed first so no rank raises alone."""
    seen_bad = 0
    seen_good = 0
    checked = 0
    if isinstance(batches, FiniteTextBatchPlan):
        label_batches = (
            (
                (-100,)
                if row_index is None
                else batches.rows[int(row_index)].labels
                for row_index in batch_indices
            )
            for batch_indices in batches.schedule
        )
    else:
        label_batches = (
            batch_labels.tolist()
            for _batch_ids, _batch_lengths, batch_labels in batches
        )
    for labels_list in label_batches:
        for row in labels_list:
            if isinstance(row, np.ndarray):
                all_masked = bool(row.size) and bool(np.all(row == -100))
            else:
                all_masked = set(row or ()) == {-100}
            if all_masked:
                seen_bad += 1
            else:
                seen_good += 1
            checked += 1
            if checked >= max_check:
                break
        if checked >= max_check:
            break

    # Reduce across ranks before deciding so every rank raises or warns together; all ranks reach this collective, so the early return is post-reduce.
    if comm_group is not None and world_size > 1:
        counts = mx.distributed.all_sum(
            mx.array([seen_bad, seen_good], dtype=mx.int32),
            group=comm_group, stream=mx.cpu,
        )
        mx.eval(counts)
        seen_bad, seen_good = int(counts[0].item()), int(counts[1].item())

    if seen_bad == 0 and seen_good == 0:
        return
    ratio = seen_bad / (seen_bad + seen_good)
    # ZeroDivisionError matches fix_zero_training_loss in the HF/CUDA path
    if ratio == 1.0:
        raise ZeroDivisionError(
            "Unsloth: All labels in your dataset are -100. Training losses will be all 0.\n"
            "Are you sure you used `train_on_responses_only` correctly?\n"
            "Check that your instruction_part and response_part strings match "
            "the chat template used by your tokenizer."
        )
    elif ratio >= 0.9:
        import warnings
        warnings.warn(
            f"Unsloth: {seen_bad}/{seen_bad + seen_good} samples have all -100 labels "
            f"({ratio:.0%}). Your instruction_part / response_part may not match "
            f"the chat template correctly.",
            UserWarning,
        )


def _check_vlm_all_masked(batches, max_check=100, comm_group=None, world_size=1):
    """Text-path check on construction-time counts; DDP sums first so no rank raises alone."""
    # Plan metadata only; processor work or materialization first can strand peers on failure.
    seen_bad, seen_good = batches.supervision_counts(max_check)

    # Reduce across ranks before deciding so every rank raises or warns together; all ranks reach this collective, so the early return is post-reduce.
    if comm_group is not None and world_size > 1:
        counts = mx.distributed.all_sum(
            mx.array([seen_bad, seen_good], dtype=mx.int32),
            group=comm_group, stream=mx.cpu,
        )
        mx.eval(counts)
        seen_bad, seen_good = int(counts[0].item()), int(counts[1].item())

    if seen_bad == 0 and seen_good == 0:
        return
    ratio = seen_bad / (seen_bad + seen_good)
    # ZeroDivisionError matches fix_zero_training_loss in the HF/CUDA path
    if ratio == 1.0:
        raise ZeroDivisionError(
            "Unsloth: All VLM labels in your dataset are -100. Training losses will be all 0.\n"
            "Are you sure you used `train_on_responses_only` correctly?\n"
            "Check that your instruction_part and response_part strings match "
            "the chat template used by your processor."
        )
    elif ratio >= 0.9:
        import warnings
        warnings.warn(
            f"Unsloth: {seen_bad}/{seen_bad + seen_good} VLM samples have all -100 labels "
            f"({ratio:.0%}). Your instruction_part / response_part may not match "
            f"the chat template correctly.",
            UserWarning,
        )


def _prepare_response_labeled_eval_batches(
    trainer,
    tokenizer,
    mask_fn,
    *,
    sized_only=False,
):
    """Prepare response-masked text eval batches, optionally only when sized."""
    if trainer.eval_dataset is None:
        return False
    eval_datasets = (
        list(trainer.eval_dataset.values())
        if isinstance(trainer.eval_dataset, dict)
        else [trainer.eval_dataset]
    )
    lazy_splits = [
        _is_mlx_lazy_text_source(dataset) for dataset in eval_datasets
    ]
    if sized_only and all(lazy_splits):
        return False

    args = trainer.args
    eval_batch_size = (
        getattr(args, "per_device_eval_batch_size", None)
        or args.per_device_train_batch_size
    )
    comm_group = getattr(trainer, "distributed_world", None)

    def _create(eval_dataset):
        batches, response_masked_dataset = _create_labeled_batches(
            dataset=eval_dataset,
            tokenizer=tokenizer,
            mask_fn=mask_fn,
            batch_size=eval_batch_size,
            max_seq_length=args.max_seq_length,
            formatting_func=trainer.formatting_func,
            dataset_text_field=args.dataset_text_field,
            seed=args.seed,
            chat_template=getattr(args, "chat_template", None),
            model_name=getattr(trainer.model, "_hf_repo", None),
            model_type=(
                getattr(trainer.model, "_config", {}).get("model_type")
                if isinstance(getattr(trainer.model, "_config", {}), dict)
                else None
            ),
            append_eos=bool(getattr(args, "append_eos", True)),
            dataset_order=_resolve_text_dataset_order(args, for_training=False),
            preserve_dataset_order=bool(
                getattr(args, "preserve_dataset_order", False)
            ),
            return_dataset=True,
            comm_group=comm_group,
            distributed_pad_mode="empty",
            return_plan=True,
        )
        return batches, response_masked_dataset

    if isinstance(trainer.eval_dataset, dict):
        if sized_only and any(lazy_splits):
            for key, value in trainer.eval_dataset.items():
                if _is_mlx_lazy_text_source(value):
                    continue
                _unused_batches, split_dataset = _create(value)
                trainer.eval_dataset[key] = split_dataset
            return False
        eval_batches = {}
        for key, value in trainer.eval_dataset.items():
            split_batches, split_dataset = _create(value)
            eval_batches[key] = split_batches
            trainer.eval_dataset[key] = split_dataset
    else:
        eval_batches, trainer.eval_dataset = _create(trainer.eval_dataset)
    trainer._eval_batches_labeled = eval_batches
    return True


def train_on_responses_only(
    trainer,
    instruction_part=None,
    response_part=None,
    force_match=True,
    tokenizer=None,
    return_function=False,
    num_proc=None,
    last_response_only=False,
    mask_out_tokens=None,
):
    """Mask instruction tokens from loss; call after MLXTrainer(...) and before trainer.train();
    trainer may be None with return_function=True and tokenizer; num_proc is ignored (HF compat);
    last_response_only=True unmasks only the final response; returns trainer, or closure when
    return_function=True."""
    from unsloth_zoo.dataset_utils import (
        train_on_responses_only as _hf_train_on_responses_only,
    )

    _source = tokenizer
    if _source is None and trainer is not None:
        _source = trainer.tokenizer
    if _source is None:
        raise ValueError(
            "Unsloth: A tokenizer must be provided either via the `tokenizer` "
            "kwarg or via trainer.tokenizer."
        )

    _tokenizer = _resolve_response_mask_tokenizer(_source)
    _lazy_text_eval = False
    eval_dataset = getattr(trainer, "eval_dataset", None)
    if eval_dataset is not None:
        eval_datasets = (
            eval_dataset.values()
            if isinstance(eval_dataset, dict)
            else (eval_dataset,)
        )
        _lazy_text_eval = any(
            _is_mlx_lazy_text_source(dataset) for dataset in eval_datasets
        )
    if (
        not return_function
        and trainer is not None
        and not trainer._is_vlm
        and trainer.args.streaming
        and (
            _is_mlx_lazy_text_source(trainer._train_dataset_for_batches())
            or _lazy_text_eval
        )
    ):
        config = getattr(trainer.model, "_config", {})
        model_type = config.get("model_type") if isinstance(config, dict) else None
        _tokenizer = normalize_mlx_chat_template(
            _tokenizer,
            chat_template=getattr(trainer.args, "chat_template", None),
            model_name=getattr(trainer.model, "_hf_repo", None),
            model_type=model_type,
            is_vlm=False,
            strict=False,
        )

    # Omitted markers -> auto-detect from the right chat template (see helper).
    if instruction_part is None and response_part is None:
        _detect_source = _resolve_autodetect_template_source(
            trainer, _source, _tokenizer, return_function=return_function,
        )
    else:
        _detect_source = _tokenizer

    mask_fn = _hf_train_on_responses_only(
        None,
        instruction_part=instruction_part,
        response_part=response_part,
        force_match=force_match,
        tokenizer=_detect_source,
        return_function=True,
        last_response_only=last_response_only,
        mask_out_tokens=mask_out_tokens,
    )

    if return_function:
        return mask_fn

    if trainer is None:
        raise ValueError(
            "trainer is required when return_function=False. "
            "Pass return_function=True to get the masking closure, "
            "or provide an MLXTrainer instance."
        )

    if trainer._is_vlm:
        trainer._vlm_response_mask_fn = mask_fn
        print("Unsloth: train_on_responses_only enabled (VLM mode).")
    else:
        args = trainer.args
        if args.streaming:
            # A sized dataset skips the lazy branch below and would cache an eager grouped plan.
            _reject_group_by_length(_resolve_text_dataset_order(args), "streaming")
        train_dataset = trainer._train_dataset_for_batches()
        if args.streaming:
            trainer._mlx_response_mask_fn = mask_fn
            trainer._mlx_response_mask_tokenizer = _tokenizer
        if args.streaming and _is_mlx_lazy_text_source(train_dataset):
            if not isinstance(train_dataset, _MLXIterableTokenizedDatasetView):
                train_dataset = _MLXIterableTokenizedDatasetView(
                    train_dataset,
                    _tokenizer,
                    dataset_text_field=args.dataset_text_field,
                    formatting_func=trainer.formatting_func,
                    append_eos=bool(getattr(args, "append_eos", True)),
                    completion_only_loss=_text_completion_only_loss_arg(args),
                    assistant_only_loss=_text_assistant_only_loss_arg(args),
                    max_seq_length=args.max_seq_length,
                )
                trainer.train_dataset = train_dataset
                trainer._mlx_train_dataset_for_batches = train_dataset
            else:
                train_dataset.set_tokenizer(_tokenizer)
            train_dataset.set_response_mask(mask_fn)
            trainer._batches = None
            trainer._eval_batches_labeled = None
            _prepare_response_labeled_eval_batches(
                trainer,
                _tokenizer,
                mask_fn,
                sized_only=True,
            )
            print("Unsloth: train_on_responses_only enabled (lazy text mode).")
            return trainer

        total_batches_needed = (
            args.max_steps * args.gradient_accumulation_steps
            if args.max_steps > 0 else None
        )
        labeled_num_epochs = (
            args.num_train_epochs
            if (args.max_steps <= 0 and getattr(args, "num_train_epochs", -1) > 0)
            else None
        )
        comm_group = getattr(trainer, "distributed_world", None)
        batches, response_masked_dataset = _create_labeled_batches(
            dataset=train_dataset,
            tokenizer=_tokenizer,
            mask_fn=mask_fn,
            batch_size=args.per_device_train_batch_size,
            max_seq_length=args.max_seq_length,
            formatting_func=trainer.formatting_func,
            dataset_text_field=args.dataset_text_field,
            num_batches=total_batches_needed,
            seed=args.seed,
            chat_template=getattr(args, "chat_template", None),
            model_name=getattr(trainer.model, "_hf_repo", None),
            model_type=(
                getattr(trainer.model, "_config", {}).get("model_type")
                if isinstance(getattr(trainer.model, "_config", {}), dict)
                else None
            ),
            append_eos=bool(getattr(args, "append_eos", True)),
            dataset_order=_resolve_text_dataset_order(args),
            preserve_dataset_order=bool(getattr(args, "preserve_dataset_order", False)),
            num_epochs=labeled_num_epochs,
            return_dataset=True,
            comm_group=comm_group,
            return_plan=True,
            grad_accum=args.gradient_accumulation_steps,
            length_sorted_windows=_should_length_sort_windows(
                args, world_size=getattr(trainer, "distributed_world_size", 1),
            ),
        )
        trainer.train_dataset = response_masked_dataset
        trainer._mlx_train_dataset_for_batches = response_masked_dataset

        # Detect all-masked labels early; under DDP the batches are this rank's shard, so pass the group to reduce counts before deciding.
        _check_all_masked(
            batches,
            comm_group=comm_group,
            world_size=getattr(trainer, "distributed_world_size", 1),
        )
        trainer._prepared_batches_include_epochs = (
            labeled_num_epochs is not None
        )
        trainer._batches = batches

        _prepare_response_labeled_eval_batches(
            trainer,
            _tokenizer,
            mask_fn,
            sized_only=bool(args.streaming),
        )

        print(f"Unsloth: train_on_responses_only enabled "
              f"({len(batches)} batches prepared).")

    return trainer


HEAD_LEARNING_RATE = 1e-4


def _length_grouped_batches(lengths, batch_size, rng):
    # Similar-length micro-batches, shuffled so a step mixes lengths; the longest first so an out-of-memory shows early.
    order = list(range(len(lengths)))
    rng.shuffle(order)
    mega = batch_size * max(1, min(len(order) // (batch_size * 4), 50))
    order = [i for start in range(0, len(order), mega) for i in sorted(order[start : start + mega], key = lambda i: -lengths[i])]
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    short = [batches.pop()] if len(batches) > 1 and len(batches[-1]) < batch_size else []
    longest = max(range(len(batches)), key = lambda b: max(lengths[i] for i in batches[b]))
    first = batches.pop(longest)
    rng.shuffle(batches)
    return [first] + batches + short


# transformers.Trainer.get_decay_parameter_names: LayerNorm modules, and biases and norms by name.
_NO_DECAY_NAME = re.compile(r"bias|layernorm|rmsnorm|(?:^|\.)norm(?:$|\.)|_norm(?:$|\.)")


def _no_decay_names(model):
    names = set()
    for path, module in model.named_modules():
        for name, _ in tree_flatten(module.trainable_parameters()):
            full = f"{path}.{name}" if path else name
            if isinstance(module, nn.LayerNorm) or _NO_DECAY_NAME.search(full.lower()):
                names.add(full)
    return names


def _optimizer_states(optimizers):
    # Each of `MLXDecisionTrainer._optimizers` under the name its state has in a checkpoint.
    return [(f"{'encoder' if encoder else 'head'}_{'decay' if decay else 'plain'}", optimizer) for (encoder, decay), (_, optimizer) in optimizers.items()]


_EvalPrediction = collections.namedtuple("EvalPrediction", ["predictions", "label_ids"])
_PredictionOutput = collections.namedtuple("PredictionOutput", ["predictions", "label_ids", "metrics"])


def _stack_ragged(arrays):
    # Batches differ in their widest decision; transformers pads what it gathers across batches with -100.
    if arrays[0].ndim < 2:
        return np.concatenate(arrays)
    width, rest = max(array.shape[1] for array in arrays), [(0, 0)] * (arrays[0].ndim - 2)
    return np.concatenate([np.pad(array, [(0, 0), (0, width - array.shape[1]), *rest], constant_values = -100) for array in arrays])


class MLXDecisionTrainer:
    """Trains a decision model on soft cross-entropy over each decision's option logits.

    `args` is an `MLXTrainingConfig`. Parameters under `encoder.` train at `args.learning_rate` and the rest
    at `head_learning_rate`, both under `args.lr_scheduler_type`. `callbacks` are transformers `TrainerCallback`s.
    `label_smoothing` smooths each decision's target toward uniform over its own options, `brier_weight` adds a Brier
    term, and `ordinal_weight` adds a Clef score question's expected distance from its gold level. `kl_weight` penalizes
    a LoRA Clef's divergence from the model it started as (adapters off, the head as it is now). `permute_fields` trains
    a Clef on each record's questions in a new order every epoch; evaluation keeps the dataset's.

    Evaluation follows `transformers.Trainer`: `args.eval_strategy`, `eval_steps` and `eval_delay` schedule it, each
    batch's loss is its mean over decisions and batches weigh by their rows, and `compute_metrics` receives the option
    logits and the soft targets, one row per decision (`preprocess_logits_for_metrics` first, when given).
    """

    def __init__(
        self,
        model,
        args = None,
        train_dataset = None,
        eval_dataset = None,
        pad_token_id = 0,
        head_learning_rate = None,
        callbacks = None,
        processing_class = None,
        label_smoothing = 0.0,
        brier_weight = 0.0,
        ordinal_weight = 0.0,
        kl_weight = 0.0,
        permute_fields = False,
        compute_metrics = None,
        preprocess_logits_for_metrics = None,
    ):
        patch_datasets_missing_video_reader()
        self.compute_metrics, self.preprocess_logits_for_metrics = compute_metrics, preprocess_logits_for_metrics
        self.model = model
        self._reference = None
        if kl_weight:
            if not hasattr(model, "kl_reference"):
                raise NotImplementedError("Unsloth: kl_weight needs a Clef decision model.")
            self._reference = (model.kl_reference(), float(kl_weight))
        self._permute = getattr(model, "permuted_item", None) if permute_fields else None
        objective = tuple(float(value or 0.0) for value in (label_smoothing, brier_weight, ordinal_weight))
        self.objective = objective if any(objective) else None
        # A copy, as in MLXTrainer: callbacks read the metric's direction off the arguments as a real boolean.
        self.args = copy.copy(args) if args is not None else MLXTrainingConfig()
        self.args.greater_is_better = _resolve_greater_is_better(self.args)
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.pad_token_id = pad_token_id
        self.head_learning_rate = HEAD_LEARNING_RATE if head_learning_rate is None else head_learning_rate
        self.state = _MLXTrainerState()
        self.control = _MLXTrainerControl()
        self.callback_handler = _MLXCallbackHandler(callbacks or [], model, processing_class, None, None)
        self._report_to = (None, None)

    def _resolve_warmup_steps(self, total_steps):
        return MLXTrainer._resolve_warmup_steps(self, total_steps)

    # What transformers callbacks read from the arguments and the state, as MLXTrainer provides it.
    _ensure_callback_args_compat = MLXTrainer._ensure_callback_args_compat
    _sync_synthesized_arg = MLXTrainer._sync_synthesized_arg
    _metric_for_best_model_name = MLXTrainer._metric_for_best_model_name
    _update_callback_best_metric = MLXTrainer._update_callback_best_metric

    def _default_callback_eval_strategy(self):
        return "no" if not self.eval_dataset else "steps" if getattr(self.args, "eval_steps", 0) else "epoch"

    def _strategy(self, name, default):
        value = getattr(self.args, name, None)
        return str(getattr(value, "value", value) or default).lower()

    def _schedule_multiplier(self, total_steps):
        # As torch schedulers do, one multiplier scales every group's learning rate, so an absolute floor follows the encoder's.
        base = self.args.learning_rate or self.head_learning_rate
        if not base:
            return lambda step: 0.0
        host = copy.copy(self)
        host.args = copy.copy(self.args)
        host.args.learning_rate = base
        schedule = MLXTrainer._build_schedule(host, total_steps)
        return lambda step: float(MLXTrainer._schedule_value(schedule, step)) / base

    def _optimizers(self):
        args = self.args
        name = _normalize_mlx_optimizer_name(self.args.optim)
        if name == "adamw":
            cls = optim.AdamW
        elif name == "adamw_8bit":
            from .optimizers_quantized import QuantizedMomentAdamW as cls
        else:
            raise NotImplementedError(
                f"Unsloth: decision models train with AdamW on MLX (adamw or adamw_8bit), not {self.args.optim!r}."
            )
        # MLX defaults bias_correction to False, unlike torch.
        kwargs = {"bias_correction": True}
        if args.adam_beta1 is not None or args.adam_beta2 is not None:
            kwargs["betas"] = (
                float(0.9 if args.adam_beta1 is None else args.adam_beta1),
                float(0.999 if args.adam_beta2 is None else args.adam_beta2),
            )
        if args.adam_epsilon is not None:
            kwargs["eps"] = _resolve_adam_epsilon(args.adam_epsilon)
        no_decay = _no_decay_names(self.model)
        groups = {}
        for name, _ in tree_flatten(self.model.trainable_parameters()):
            groups.setdefault((name.startswith("encoder."), name not in no_decay), []).append(name)
        return {
            key: (set(names), cls(learning_rate = 0.0, weight_decay = float(args.weight_decay or 0.0) if key[1] else 0.0, **kwargs))
            for key, names in groups.items()
        }

    def _event(self, name, **kwargs):
        self.control = self.callback_handler.call_event(name, self.args, self.state, self.control, **kwargs)

    def _log(self, logs):
        self.state.log_history.append({**logs, "step": self.state.global_step})
        self._event("on_log", logs = logs)
        on_step, on_eval = self._report_to
        if on_eval and "eval_loss" in logs:
            on_eval(self.state.global_step, logs["eval_loss"], None)
        elif on_step and "learning_rate" in logs:
            # Decision training counts no tokens.
            on_step(self.state.global_step, self.state.max_steps, logs["loss"], logs["learning_rate"], 0.0, logs["peak_memory_gb"], 0.0, 0, logs.get("grad_norm"))

    def _step(self, compiled = False):
        from .decision import _MarkerStep

        build = getattr(self.model, "decision_step", None)
        if build:
            return build(compiled, self.objective, self._reference)
        return _MarkerStep(self.model, self.pad_token_id, compiled, self.objective)

    def _batches(self, order, size, grouped = None):
        batches = grouped or [order[i : i + size] for i in range(0, len(order), size)]
        if getattr(self.args, "dataloader_drop_last", False) and len(batches) > 1 and len(batches[-1]) < size:
            batches.pop()
        return batches

    def _evaluation(self, items, prefix, keep = False):
        """Metrics of `items` in their own order, with the padded logits and targets when something reads them."""
        model, args, step = self.model, self.args, self._step()
        keep = keep or self.compute_metrics is not None
        size = args.per_device_eval_batch_size or args.per_device_train_batch_size
        was_training, started = model.training, time.time()
        model.eval()
        total, rows, outputs = 0.0, 0, ([], [])
        try:
            for batch in self._batches(list(range(len(items))), size):
                loss, count, *arrays = step.losses(step.collate([items[i] for i in batch]), keep)
                # As transformers' evaluation loop: a batch's loss is its mean, and batches weigh by their rows.
                total, rows = total + loss.item() / count * len(batch), rows + len(batch)
                if keep:
                    logits, targets = (np.array(value.astype(mx.float32)) for value in arrays)
                    if self.preprocess_logits_for_metrics is not None:
                        logits = np.asarray(self.preprocess_logits_for_metrics(logits, targets))
                    outputs[0].append(logits)
                    outputs[1].append(targets)
        finally:
            model.train(was_training)
        predictions, labels = (_stack_ragged(arrays) for arrays in outputs) if keep else (None, None)
        metrics = {}
        if self.compute_metrics is not None:
            for name, value in self.compute_metrics(_EvalPrediction(predictions, labels)).items():
                metrics[name if name.startswith(f"{prefix}_") else f"{prefix}_{name}"] = value
        # After the metrics, as transformers does: they cannot replace the loss, and their time counts.
        runtime = time.time() - started
        metrics.update({f"{prefix}_loss": total / rows, f"{prefix}_runtime": runtime, f"{prefix}_samples_per_second": len(items) / runtime if runtime else 0.0})
        return metrics, predictions, labels

    def evaluate(self, eval_dataset = None, metric_key_prefix = "eval"):
        """Evaluate `eval_dataset`, by default the trainer's own, and log the metrics under `metric_key_prefix`."""
        items = self.eval_dataset if eval_dataset is None else eval_dataset
        metrics = {**self._evaluation(items, metric_key_prefix)[0], "epoch": self.state.epoch}
        self._log(metrics)
        self._event("on_evaluate", metrics = metrics)
        # After the callbacks, as transformers' Trainer does: early stopping compares with the best before this one.
        self._update_callback_best_metric(metrics)
        return metrics

    def predict(self, test_dataset, metric_key_prefix = "test"):
        """Option logits and soft targets of `test_dataset`, one row per decision, with its metrics."""
        metrics, predictions, labels = self._evaluation(test_dataset, metric_key_prefix, keep = True)
        self._event("on_predict", metrics = metrics)
        return _PredictionOutput(predictions, labels, metrics)

    def _save_checkpoint(self, optimizers):
        import shutil
        import tempfile

        from .decision import save_trainable

        state, args = self.state, self.args
        folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if folder.exists() and not (folder / "trainer_state.json").is_file():
            raise ValueError(f"Unsloth: {folder} exists and is not a training checkpoint, so it is not replaced; train into another output_dir.")
        folder.parent.mkdir(parents = True, exist_ok = True)
        # Written beside under a name of its own and renamed, so that an interrupted save leaves nothing that looks like a checkpoint.
        staging = Path(tempfile.mkdtemp(dir = folder.parent, prefix = f".{folder.name}-"))
        try:
            getattr(self.model, "save_checkpoint", lambda folder: save_trainable(self.model, folder))(staging)
            moments = {f"{group}.{name}": value for group, optimizer in _optimizer_states(optimizers) for name, value in tree_flatten(optimizer.state)}
            mx.save_safetensors(str(staging / "optimizer_state.safetensors"), moments)
            if state.best_global_step == state.global_step:
                state.best_model_checkpoint = str(folder)
            (staging / "trainer_state.json").write_text(json.dumps(asdict(state), indent = 2, default = float), encoding = "utf-8")
            # This step's checkpoint from the run that was resumed, if it got this far.
            shutil.rmtree(folder, ignore_errors = True)
            os.replace(staging, folder)
        finally:
            shutil.rmtree(staging, ignore_errors = True)
        best = state.best_model_checkpoint
        _prune_stale_checkpoints(args.output_dir, args.save_total_limit, keep_step = int(best.rpartition("-")[2]) if best else None)
        self._event("on_save")

    def _load_model(self, folder):
        from .decision import load_trainable

        getattr(self.model, "load_checkpoint", lambda folder: load_trainable(self.model, folder))(folder)

    def _resume(self, folder, optimizers):
        """Put the model, the optimizers and the progress of the checkpoint in `folder` back; `True` means the newest in `output_dir`."""
        if folder is True:
            found = [item for item in Path(self.args.output_dir).glob("checkpoint-*") if (item / "trainer_state.json").is_file()]
            folder = max(found, key = lambda item: int(item.name.rpartition("-")[2]), default = None)
        if folder is None or not (Path(folder) / "trainer_state.json").is_file():
            raise ValueError(f"Unsloth: no checkpoint to resume from in {folder or self.args.output_dir}: it needs trainer_state.json.")
        folder = Path(folder)
        self._load_model(folder)
        saved = json.loads((folder / "trainer_state.json").read_text(encoding = "utf-8"))
        for name in ("global_step", "epoch", "log_history", "best_metric", "best_global_step", "best_model_checkpoint"):
            setattr(self.state, name, saved[name])
        moments = mx.load(str(folder / "optimizer_state.safetensors"))
        for group, optimizer in _optimizer_states(optimizers):
            optimizer.state = tree_unflatten([(name[len(group) + 1 :], value) for name, value in moments.items() if name.startswith(group + ".")])
        # Dropout draws are not replayed: a resumed run draws from the seed and the step it resumes at.
        mx.random.seed(self.args.seed + self.state.global_step)

    def train(self, resume_from_checkpoint = None):
        # MLX caches freed buffers by size, so every distinct batch shape leaves its working set in the cache: tens of
        # gigabytes over a run. With args.cache_limit_gb unset the cache may hold what a step has needed so far,
        # which is all the next step can reuse; a value <= 0 or args.disable_memory_limits leaves the limit alone.
        args = self.args
        # The memory, wired and explicit cache caps are MLXTrainer's, under the same switches.
        self._limits = limits = types.SimpleNamespace(args = args, _bytes_to_gb = MLXTrainer._bytes_to_gb, model = self.model)
        self._cache_follows_peak = getattr(args, "cache_limit_gb", None) is None and not getattr(args, "disable_memory_limits", False)
        # args.report_to opens MLXTrainer's W&B and TensorBoard reporters, which this trainer's logs feed.
        reporters = types.SimpleNamespace(
            args = args, _last_eval_metrics = None, _report_to_handles = (None, None), _report_to_callbacks = (None, None),
            add_step_callback = id, add_eval_callback = id,
        )
        prior = None
        self._ensure_callback_args_compat()
        try:
            self._memory_limits_applied = MLXTrainer._configure_memory_limits(limits)
            _PEAK.mark()
            if self._cache_follows_peak:
                prior = mx.set_cache_limit(mx.get_peak_memory())
            MLXTrainer._setup_report_to_callbacks(reporters)
            self._report_to = reporters._report_to_callbacks
            with getattr(self.model, "training_run", contextlib.nullcontext)():
                return self._train(resume_from_checkpoint)
        finally:
            self._report_to = (None, None)
            for handle, close in zip(reporters._report_to_handles, ("finish", "close")):
                if handle is not None:
                    with contextlib.suppress(Exception):
                        getattr(handle, close)()
            if prior is not None:
                mx.set_cache_limit(prior)
            MLXTrainer._restore_memory_limits(limits)

    def _epoch_batches(self, epoch):
        args, lengths = self.args, [len(item["input_ids"]) for item in self.train_dataset]
        rng = random.Random(args.seed + epoch)
        if max(1, args.gradient_accumulation_steps) > 1:
            return self._batches(None, args.per_device_train_batch_size, _length_grouped_batches(lengths, args.per_device_train_batch_size, rng))
        # With one micro-batch per step, length grouping would make each step one question type.
        order = list(range(len(lengths)))
        rng.shuffle(order)
        return self._batches(order, args.per_device_train_batch_size)

    def _train(self, resume = None):
        args, model, items = self.args, self.model, self.train_dataset
        batch_size, accumulation = args.per_device_train_batch_size, max(1, args.gradient_accumulation_steps)
        steps_per_epoch = math.ceil(len(self._epoch_batches(0)) / accumulation)
        max_steps = args.max_steps if args.max_steps > 0 else math.ceil(args.num_train_epochs * steps_per_epoch)
        multiplier = self._schedule_multiplier(max_steps)
        optimizers = self._optimizers()
        logging_steps, eval_steps = (_resolve_interval_steps(value, max_steps) for value in (args.logging_steps, args.eval_steps))
        # Without an eval_strategy, a positive eval_steps evaluates on steps, otherwise once per epoch.
        eval_strategy = "no" if not self.eval_dataset else self._strategy("eval_strategy", "steps" if eval_steps else "epoch")
        eval_steps, eval_delay = eval_steps or logging_steps, getattr(args, "eval_delay", 0) or 0
        logging_strategy = self._strategy("logging_strategy", "steps")
        save_steps = _resolve_interval_steps(getattr(args, "save_steps", 0), max_steps)
        save_strategy = self._strategy("save_strategy", "steps" if save_steps else "no")
        if save_strategy == "best":
            raise NotImplementedError('Unsloth: decision training on MLX has no save_strategy = "best"; save on "steps" or "epoch" with load_best_model_at_end.')
        # As transformers requires: the best evaluation has to be of a state that was also saved.
        aligned = save_strategy == eval_strategy != "no" and (save_strategy != "steps" or eval_steps and save_steps % eval_steps == 0)
        if getattr(args, "load_best_model_at_end", False) and not aligned:
            raise ValueError("Unsloth: load_best_model_at_end needs eval_strategy and save_strategy to match, with save_steps a multiple of eval_steps.")

        compiled = getattr(args, "compile", True) and getattr(args, "compile_mode", None) != "eager"
        step = self._step(compiled)
        max_grad_norm, max_grad_value, max_grad_leaf_norm, _ = _resolve_mlx_grad_clipping(args)

        # As transformers does, each run counts from zero, so a trainer can train again.
        state, self.control = _MLXTrainerState(), _MLXTrainerControl()
        self.state = state
        state.max_steps, state.logging_steps, state.train_batch_size = max_steps, logging_steps, batch_size
        # The intervals a DefaultFlowCallback steps by; one this run does not use never comes round.
        state.eval_steps, state.save_steps = eval_steps or max_steps + 1, save_steps or max_steps + 1
        state.num_train_epochs, state.epoch = math.ceil(max_steps / steps_per_epoch), 0.0
        model.train()
        started, logged_loss, logged_steps, total_loss = time.time(), 0.0, 0, 0.0
        learning_rate = grad_norm = None

        def log():
            nonlocal logged_loss, logged_steps
            logs = {"loss": logged_loss / logged_steps, "learning_rate": learning_rate, "epoch": state.epoch, "peak_memory_gb": mx.get_peak_memory() / 1e9}
            if grad_norm is not None:
                logs["grad_norm"] = grad_norm.item()
            logged_loss, logged_steps = 0.0, 0
            self._log(logs)

        final_evaluation = _default_flow_evaluates_final_step()
        epoch = skipped = saved_step = 0
        # As transformers seeds torch: dropout draws follow the seed, not what the process drew before.
        mx.random.seed(args.seed)
        if resume:
            self._resume(resume, optimizers)
            (epoch, skipped), saved_step = divmod(state.global_step, steps_per_epoch), state.global_step
        ran = state.global_step
        self._event("on_train_begin")
        while state.global_step < max_steps and not self.control.should_training_stop:
            batches = self._epoch_batches(epoch)
            self.control.should_epoch_stop = False
            self._event("on_epoch_begin")
            accumulated, losses = None, []
            for index, batch in enumerate(batches):
                if index < skipped * accumulation:
                    continue
                rows = [items[i] for i in batch]
                if self._permute:
                    # Drawn from the seed, the epoch and the record, so a resumed run encodes a record as this one does.
                    rows = [self._permute(row, random.Random(f"{args.seed}-{epoch}-{i}")) for row, i in zip(rows, batch)]
                loss, grads = step(step.collate(rows))
                if accumulated is not None:
                    grads = tree_map(mx.add, accumulated, grads)
                mx.eval(loss, grads)
                MLXTrainer._lift_memory_limit(self._limits, _PEAK.since_mark(), print)
                if self._cache_follows_peak:
                    mx.set_cache_limit(mx.get_peak_memory())
                accumulated = grads
                losses.append(loss.item())
                if (index + 1) % accumulation and index + 1 < len(batches):
                    continue

                # The epoch's last step may hold fewer micro-batches and averages over those it has.
                step_loss, window = sum(losses) / len(losses), len(losses)
                grads = tree_map(lambda g: g / window, accumulated)
                grad_norm = None
                # The clipping MLXTrainer applies: max_grad_value, else max_grad_leaf_norm (1.0 when nothing is set), else max_grad_norm.
                if max_grad_value > 0:
                    grads = _clip_grad_by_value(grads, max_grad_value)
                elif max_grad_leaf_norm > 0:
                    grads = _clip_grad_by_leaf_norm(grads, max_grad_leaf_norm)
                elif max_grad_norm > 0:
                    grads, grad_norm = _clip_grad_norm_fp32(grads, max_grad_norm)
                scale = multiplier(state.global_step)
                learning_rate = args.learning_rate * scale
                flat = tree_flatten(grads)
                for (encoder, _), (names, optimizer) in optimizers.items():
                    optimizer.learning_rate = learning_rate if encoder else self.head_learning_rate * scale
                    optimizer.update(model, tree_unflatten([(name, g) for name, g in flat if name in names]))
                mx.eval(model.parameters(), [optimizer.state for _, optimizer in optimizers.values()])
                accumulated, losses = None, []

                state.global_step += 1
                state.epoch = epoch + (index + 1) / len(batches)
                logged_loss, logged_steps, total_loss = logged_loss + step_loss, logged_steps + 1, total_loss + step_loss
                self._event("on_step_end")
                first = getattr(args, "logging_first_step", False) and state.global_step == 1
                # A callback's should_log / should_evaluate / should_save also count, as in transformers.
                if first or logging_strategy == "steps" and logging_steps and state.global_step % logging_steps == 0 or self.control.should_log:
                    log()
                # transformers 5 also evaluates the last step when the interval does not land on it.
                at_interval = eval_steps and state.global_step % eval_steps == 0 or final_evaluation and state.global_step >= max_steps
                if eval_strategy == "steps" and at_interval and eval_delay <= state.global_step or self.control.should_evaluate and self.eval_dataset:
                    self.evaluate()
                # As transformers does, a run that saves at all also saves its last step.
                last = save_strategy != "no" and state.global_step >= max_steps
                # An evaluation that may be loaded back as the best is saved even between intervals.
                best = getattr(args, "load_best_model_at_end", False) and state.best_global_step == state.global_step
                if save_strategy == "steps" and (best or save_steps and state.global_step % save_steps == 0) or last and save_strategy != "epoch" or self.control.should_save:
                    self._save_checkpoint(optimizers)
                    saved_step = state.global_step
                self.control.should_log = self.control.should_evaluate = self.control.should_save = False
                if state.global_step >= max_steps or self.control.should_training_stop or self.control.should_epoch_stop:
                    break
            epoch, skipped = epoch + 1, 0
            self._event("on_epoch_end")
            if (logging_strategy == "epoch" or self.control.should_log) and logged_steps:
                log()
            if eval_strategy == "epoch" and eval_delay <= state.epoch or self.control.should_evaluate and self.eval_dataset:
                self.evaluate()
            if (save_strategy == "epoch" or self.control.should_save) and saved_step != state.global_step:
                self._save_checkpoint(optimizers)
                saved_step = state.global_step
            self.control.should_log = self.control.should_evaluate = self.control.should_save = False

        if getattr(args, "load_best_model_at_end", False) and state.best_model_checkpoint:
            self._load_model(state.best_model_checkpoint)

        runtime = time.time() - started
        metrics = {
            "train_runtime": runtime,
            "train_steps": state.global_step,
            "train_steps_per_second": state.global_step / runtime if runtime else 0.0,
            "train_loss": total_loss / max(1, state.global_step - ran),
            "epoch": state.epoch,
        }
        self._log(metrics)
        self._event("on_train_end")
        return MLXTrainOutput(metrics)
