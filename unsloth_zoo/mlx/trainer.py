# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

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
import functools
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
    # Coupled (non-decoupled) L2 weight decay.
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
    if os.environ.get("MLX_JACCL_COORDINATOR") and os.environ.get("MLX_IBV_DEVICES"):
        return "jaccl"
    return None


def _mlx_rank0_resolve_int(comm_group, resolver, context):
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
            # Sync failures, interrupts too: peers hang in the collective if rank 0 unwinds.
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

    should_training_stop: bool = False
    should_epoch_stop: bool = False
    should_save: bool = False
    should_evaluate: bool = False
    should_log: bool = False


@dataclass
class _MLXTrainerState:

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


_DEFAULT_FLOW_FINAL_STEP_EVAL = None


def _default_flow_evaluates_final_step():
    """transformers 5.x forces a final-step eval and 4.x does not, so probe the installed callback."""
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
    """Count, or a (0, 1) ratio of total steps; int(0.1) == 0 would disable it."""
    try:
        value = float(value or 0)
    except (TypeError, ValueError):
        return 0
    if value <= 0:
        return 0
    if value < 1:
        return max(1, math.ceil(float(total_steps) * value))
    return int(value)


# Unlike HF, this trainer also emits perplexity, which is lower-is-better.
_LOWER_IS_BETTER_SUFFIXES = ("loss", "perplexity")


def _resolve_greater_is_better(args):
    explicit = getattr(args, "greater_is_better", None)
    if explicit is not None:
        return bool(explicit)
    metric = getattr(args, "metric_for_best_model", None) or "eval_loss"
    return not str(metric).endswith(_LOWER_IS_BETTER_SUFFIXES)


class _MLXCallbackHandler:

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
        return "\n".join(cb.__class__.__name__ for cb in self.callbacks)

    def add_callback(self, callback):
        self.callbacks.append(callback() if isinstance(callback, type) else callback)

    def pop_callback(self, callback):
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
        self.pop_callback(callback)

    def call_event(self, event, args, state, control, **kwargs):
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
    """Recognize declared infinite iterables without probing."""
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
        # Read private datasets internals defensively: a rename must only lose detection, not fail eval.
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
            # Truncation and early consumer exits must release the source cursors.
            close = getattr(iterator, "close", None)
            if callable(close):
                close()


# Keys the step callbacks already report, or report renamed.
_STEP_LOG_KEYS = frozenset(("loss", "learning_rate", "tokens_per_second", "peak_memory_gb", "trained_tokens", "grad_norm"))


def _mlx_declared_iterable_length(dataset):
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
    ASSISTANT_ONLY_AFTER_GENERATION_PROMPT,
    compile_step,
    live_state,
    _config_get,
    is_mlx_norm_parameter_path,
    _validate_output_token_mask,
    _model_carries_audio_modules,
    _vlm_batch_carries_audio,
    apply_gelu_approx_finite_grad,
    load_trainable,
    save_trainable,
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
    create_vlm_eval_batches,
    _create_vlm_batch_plan,
    _vlm_batch_family,
    _vlm_family_is_plannable,
    FiniteVLMBatchPlan,
    VLMBatchAhead,
    _compact_vlm_cce_batch,
    _preserved_preprocessing_rng,
    _mlx_rng_array,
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
    whole_lora_sums,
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
from .batch_rows import read_ngram_tables, reads_batch_rows, tables_on_disk
from .preference import (
    FinitePreferenceBatchPlan,
    PreferenceRunContext,
    VisionPreferenceBatches,
    _generation_media,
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
    AdaptiveEntropy,
    GRPOBatchPlan,
    _RewardModel,
    create_grpo_batch_plan,
    create_grpo_eval_plan,
    format_completions,
    grpo_distillation_coef,
    grpo_distillation_sampler_problem,
    grpo_distillation_teacher,
    grpo_distillation_terminal_ids,
    grpo_layout_options,
    grpo_objective,
    grpo_retained_rs,
    grpo_prefix_grouping,
    grpo_reward_funcs,
    grpo_sample_weighting,
    grpo_sampling,
    grpo_score_centering_k,
    grpo_scores_old_apart,
    grpo_stochastic_forward,
    grpo_truncated_support,
    grpo_vllm_bans_tokens,
    grpo_warn_unreplayed_penalties,
    grpo_untruncated_logprobs,
    grpo_warn_full_vocabulary_scoring,
    make_grpo_cce_loss_fn,
    make_grpo_eval_fn,
    make_grpo_loss_fn,
    resolve_grpo_config,
    vllm_rollout_params,
)
from .distill import SubBatches  # noqa: E402
from .compile import (
    build_compile_policy,
    explain_compile_support,
    get_compile_qualification,
    model_has_gated_delta_layers,
    model_has_qwen35_attention_layers,
    normalize_mlx_patch_mode,
    _get_model_config,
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

_FINITE_BATCH_PLAN_TYPES = (
    FiniteTextBatchPlan, FiniteVLMBatchPlan, FinitePreferenceBatchPlan, GRPOBatchPlan,
)
# VLM plans are excluded: a refetch reruns the processor and draws RNG twice.
_EAGER_REFETCHABLE_PLAN_TYPES = (FiniteTextBatchPlan, FinitePreferenceBatchPlan, GRPOBatchPlan)


def _eager_refetchable(batches):
    # A vision preference plan reruns the processor like the VLM plan.
    return isinstance(batches, _EAGER_REFETCHABLE_PLAN_TYPES) and not isinstance(
        batches, VisionPreferenceBatches,
    )


def _is_hf_tokenizer(tokenizer):
    try:
        from transformers import PreTrainedTokenizerBase
    except Exception:
        return False
    return isinstance(tokenizer, PreTrainedTokenizerBase)


def _resolve_response_mask_tokenizer(tokenizer):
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
    """Clear cached markers so a chat_template override re-detects them."""
    for target in (obj, getattr(obj, "tokenizer", None)):
        if target is None:
            continue
        for attr in ("_unsloth_input_part", "_unsloth_output_part"):
            if hasattr(target, attr):
                try: delattr(target, attr)
                except Exception: pass
    return obj


def _resolve_autodetect_template_source(trainer, source, resolved_tokenizer, return_function=False):
    """Unless return_function is set, the processor that renders the batches must drive detection."""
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

    # Clear stale markers before normalizing: raw Jinja supplies none, so they would survive.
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
    value = getattr(args, "completion_only_loss", None)
    if value is not None:
        return value
    if bool(getattr(args, "train_on_completions", False)):
        return True
    return None


def _text_assistant_only_loss_arg(args, distillation=None):
    if (getattr(args, "assistant_only_loss", False) and distillation is not None
            and (distillation.lmbda or distillation.seq_kd)):
        return ASSISTANT_ONLY_AFTER_GENERATION_PROMPT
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
    """A resumed checkpoint may hold the moment unpacked or per-row packed."""
    if isinstance(old, mx.array):
        return optimizer._pack(old.reshape(shape))
    if len(old) != len(new) or any(n.shape != o.shape for n, o in zip(new, old)):
        return optimizer._pack(optimizer._unpack(old, shape))
    return old


def _donate_optimizer_state(optimizer):
    """The no-op reshape splits mx.compile's multi-output kernel, which never donates inputs, so state updates in place."""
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
    layers = _get_transformer_layers(model)
    if not layers:
        return None
    for name, module in model.named_modules():
        if module is layers[0]:
            return name.rsplit(".", 1)[0] + "."
    return None


def _async_eval_by_layer(tree, prefix):
    """Eval last layer first, each group behind the previous, so each layer's grad frees during backward."""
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
    """Reject what torch.optim.Adam rejects, NaN included; MLX uses eps unchecked."""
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
    """Adds torch's 1 - beta1**t correction, which mlx.optimizers.Adamax lacks."""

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
    """mx.optim.Muon flattens stacked MoE experts to one row each: step every expert as its own matrix, as CUDA does."""

    def apply_gradients(self, gradients, parameters):
        # update() passes the model. Its switch layers and their LoRA wrappers declare num_experts.
        self._expert_ids = {
            id(value) for module in parameters.modules() if hasattr(module, "num_experts") for value in module.values()
        }
        return super().apply_gradients(gradients, parameters)

    def apply_single(self, gradient, parameter, state):
        step = super().apply_single

        def one_matrix(gradient, parameter, v):
            state = {"v": v}
            return step(gradient, parameter, state), state["v"]

        # In float16 the norm of a small gradient underflows to 0, and the step divides by it.
        arrays = (gradient, parameter, state["v"])
        if gradient.dtype == mx.float16:
            arrays = tuple(array.astype(mx.float32) for array in arrays)
        experts = gradient.ndim == 3 and id(parameter) in self._expert_ids
        updated, v = (mx.vmap(one_matrix) if experts else one_matrix)(*arrays)
        state["v"] = v.astype(state["v"].dtype)
        return updated.astype(parameter.dtype)


_part_is_norm = _mlx_norm_path_part_is_norm
_iter_norm_output_cast_classes = iter_mlx_norm_output_cast_classes
_set_norm_output_cast_to_input_dtype = set_mlx_norm_output_cast_to_input_dtype


def _canonical_mlx_scheduler_name(name):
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
    raw = getattr(args, "lr_scheduler_kwargs", None)
    if raw is None:
        raw = getattr(args, "scheduler_specific_kwargs", None)
    if isinstance(raw, str):
        # Malformed JSON must raise like HF.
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


# cosine_warmup_with_min_lr is deliberately not aliased: it is off by one from cosine.
_MLX_LR_SCHEDULER_ALIASES = {
    "cosine_with_min_lr": "cosine",
}

# HF requires an explicit floor for these (optimization.py:374, :454).
_MLX_SCHEDULERS_REQUIRING_MIN_LR = frozenset(
    {"cosine_with_min_lr", "cosine_warmup_with_min_lr"}
)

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
    """Only one knob applies: value clamps elementwise, leaf norm caps per-leaf L2 without a global norm."""
    max_grad_norm = float(getattr(args, "max_grad_norm", 0.0) or 0.0)
    raw_value = getattr(args, "max_grad_value", None)
    raw_leaf = getattr(args, "max_grad_leaf_norm", None)
    user_set_value = raw_value is not None
    user_set_leaf = raw_leaf is not None

    max_grad_value = float(raw_value or 0.0) if user_set_value else 0.0
    max_grad_leaf_norm = float(raw_leaf or 0.0) if user_set_leaf else 0.0

    if max_grad_value > 0:
        return 0.0, max_grad_value, 0.0, "value"

    if max_grad_leaf_norm > 0:
        return 0.0, 0.0, max_grad_leaf_norm, "leaf_norm"

    if max_grad_norm > 0:
        return max_grad_norm, 0.0, 0.0, "global_norm"

    if user_set_value or user_set_leaf:
        # Explicit 0.0 disables cheap clipping.
        return 0.0, 0.0, 0.0, "none"

    # Default to per-leaf clipping: it avoids the global norm's memory cost.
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
    """Like torch.amp.GradScaler; the state is mx arrays so a compiled step carries it."""

    first_step_tries = 12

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

    def fit(self, step, updates, evaluate):
        """Until the first update a batch that overflows runs again at half the scale instead of being lost.
        Returns the step's result and whether to go on for the next batch."""
        before, key = self.state_dict(), _mlx_rng_key()
        for tries in range(self.first_step_tries):
            self.load_state_dict({**before, "scale": before["scale"] * 0.5 ** tries})
            out = step()
            evaluate(out)
            if updates:
                fits = self.state_dict()["skipped"] == before["skipped"]
            else:
                fits = self.all_finite(out[3][0]).item()
            if fits:
                return out, not updates
            del out
            _restore_mlx_rng_key(key)
        self.load_state_dict(before)  # not a matter of the scale: skip this batch
        return step(), False


def _snapshot_mlx_norm_parameters(model):
    try:
        parameters = model.parameters()
    except AttributeError:
        return {}
    return {
        path: value for path, value in tree_flatten(parameters)
        if is_mlx_norm_parameter_path(path)
        and mx.issubdtype(value.dtype, mx.floating)
        and value.dtype != mx.float32
    }


def _restore_unchanged_mlx_norm_parameters(model, originals):
    from .loader import _lookup_module_array, _set_child

    matches = []
    for path, original in originals.items():
        owner_path, _, name = path.rpartition(".")
        owner = _lookup_module_array(model, owner_path)
        current = _lookup_module_array(owner, name)
        if not isinstance(current, mx.array) or current.dtype != mx.float32 or current.shape != original.shape:
            continue
        same = mx.array_equal(current.view(mx.uint32), original.astype(mx.float32).view(mx.uint32))
        matches.append((owner, name, original, same))
    mx.eval([same for _, _, _, same in matches])
    for owner, name, original, same in matches:
        if same.item():
            _set_child(owner, name, original)


def _model_computes_in_float16(model):
    # A float32 embedding master of a float16 model still feeds the decoder float16 via its output cast.
    for _, m in model.named_modules():
        d = getattr(m, "_unsloth_full_module_dtype", None)
        if d is not None and d == mx.float16 and getattr(type(m).__call__, "_unsloth_output_cast", False):
            return True
    # Exclude norms: training casts them to fp32, which would outvote MXFP4/MXFP8 models' fp16 weights.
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
    """Write into current's own containers, because compile captures them."""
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
    return tree_map(lambda g: mx.clip(g, -max_grad_value, max_grad_value), grad)


def _clip_grad_by_leaf_norm(grad, max_grad_leaf_norm):
    def _clip_leaf_norm(g):
        g_f = g.astype(mx.float32)
        norm = mx.sqrt(mx.sum(g_f * g_f))
        scale = mx.minimum(max_grad_leaf_norm / (norm + 1e-6), mx.array(1.0, dtype=mx.float32))
        # fp16 scale can underflow though the clipped gradient is representable.
        return (g_f * scale).astype(g.dtype)

    return tree_map(_clip_leaf_norm, grad)


def _build_generation_defaults(args):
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
    """Escape untrusted Cc/Cf characters; split() keeps ESC and BEL."""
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
    norm_squared = tree_reduce(
        lambda acc, g: acc + mx.sum(mx.square(g.astype(mx.float32))),
        grad,
        mx.array(0.0, dtype=mx.float32),
    )
    return mx.sqrt(norm_squared)


def _clip_grad_norm_fp32(grad, max_norm):
    """Compute the norm in fp32, not the storage dtype, so bf16/fp16 scales match HF."""
    total_norm = _global_grad_norm_fp32(grad)
    scale = mx.minimum(
        mx.array(max_norm, dtype=mx.float32) / (
            total_norm + mx.array(1e-6, dtype=mx.float32)
        ),
        mx.array(1.0, dtype=mx.float32),
    )
    return tree_map(lambda g: (g.astype(mx.float32) * scale).astype(g.dtype), grad), total_norm


def _validate_label_smoothing(value, is_vlm):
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


def _last_checkpoint_step(output_dir):
    """Highest step, complete or not: skipping a cut-off save would silently redo steps."""
    steps = [
        int(child.name.removeprefix("checkpoint-")) for child in Path(output_dir).glob("checkpoint-*")
        if re.fullmatch(r"checkpoint-[0-9]+", child.name) and child.is_dir()
    ]
    if not steps:
        raise ValueError(f"Unsloth: resume_from_checkpoint=True but there is no checkpoint in {str(output_dir)!r}.")
    return max(steps)


def _checkpoint_folder(output_dir, step):
    # A renamed or copied checkpoint can have leading zeros.
    folder = os.path.join(output_dir, f"checkpoint-{step}")
    if not os.path.isdir(folder):
        padded = re.compile(rf"checkpoint-0+{step}")
        folder = next((str(child) for child in sorted(Path(output_dir).glob("checkpoint-0*")) if padded.fullmatch(child.name) and child.is_dir()), folder)
    return folder


def _require_complete_resume_checkpoint(resume_from):
    """Reject an incomplete resume dir, such as a saved adapter dir, which has only adapters.safetensors."""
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
    """Keep the newest save_total_limit dirs, never pruning keep_step."""
    if not save_total_limit or save_total_limit < 1:
        return
    import shutil
    from pathlib import Path

    checkpoints = []
    for child in Path(output_dir).glob("checkpoint-*"):
        # Never follow symlinks or touch user paths that merely share the checkpoint- prefix.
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
    # The protected entry goes last before slicing, or save_total_limit + 1 dirs survive.
    protected = None if keep_step is None else int(keep_step)
    limit = save_total_limit
    if limit == 1 and protected is not None and protected != checkpoints[-1][0]:
        # HF raises the limit to 2 here so the best and the latest both survive.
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
    """Matches HF num_input_tokens_seen; tuple batches lack attention_mask, so lengths column 1 stands in."""
    import math
    if isinstance(batch_data, SubBatches):
        return sum(_mlx_batch_input_token_count(part, mode, pad_token_id) for part in batch_data)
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
            # A vision preference dict may hold only some of the rows.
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
        # CUDA fails too: TRL's LengthGroupedSampler needs input_ids.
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

    preserve = preserve or getattr(args, "shuffle_dataset", True) is False
    return "sequential" if preserve else dataset_order


# DPO variants that sort scores across the micro-batch, so a row's loss depends on which micro-batch holds it.
_MICROBATCH_DEPENDENT_DPO_LOSSES = frozenset({"aot", "aot_pair"})


def _should_length_sort_windows(args, *, world_size=1, preference_kind=None):
    """Re-cutting is exact only where the step gradient is a token- or window-weighted row sum."""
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
    "gkd_candidate_k",
    "gkd_max_new_tokens",
)


def _reporting_args(args):
    values = vars(args).copy()
    for key in ("teacher_model_server_url", "teacher_server_urls"):
        if key in values:
            values[key] = _without_url_logins(values[key])
    options = values.get("model_init_kwargs")
    if options is not None:
        private = {"token", "use_auth_token", "hub_token", "api_key", "headers", "proxies"}
        values["model_init_kwargs"] = {k: v for k, v in options.items() if k not in private}
    return values


@dataclass
class MLXTrainingConfig:
    """Training configuration mirroring SFTConfig / TrainingArguments field names."""

    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    max_steps: int = 60
    num_train_epochs: int = -1  # -1 means use max_steps
    warmup_steps: int = 5
    warmup_ratio: float = 0.0
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "linear"

    optim: str = "adamw"
    weight_decay: float = 0.001
    adam_beta1: float | None = None
    adam_beta2: float | None = None
    # Global L2 clip, off by default for its cross-tree memory; set it to match CUDA clipping.
    max_grad_norm: float = 0.0
    # Elementwise clip to [-v, +v]; a positive value overrides other clipping modes.
    max_grad_value: float | None = None
    # Per-leaf L2 norm cap; None means 1.0 unless another clip knob is set.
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
    patch_mode: str = "patched"  # "patched" applies the MLX compile patches, "unpatched" forces eager mode
    compile_auto_tune: bool = True
    compile_trace: bool = True
    gradient_checkpointing: bool = True
    streaming: bool = False
    dataset_order: str = "default"  # "default", "sequential", or "torch_randperm"
    preserve_dataset_order: bool = False  # Match Unsloth CUDA SequentialSampler order
    memory_limit_gb: float | None = None  # None = auto Metal guard (~85% of recommended working set); <= 0 disables
    cache_limit_gb: float | None = None  # Freed Metal buffers to keep; None = what a step needs, at least 20% of RAM; <= 0 = MLX's own
    wired_limit_gb: float | None = None  # None = min(recommended working set, memory limit); <= 0 disables
    disable_memory_limits: bool = False
    cast_norm_output_to_input_dtype: bool = True  # fp32 norm storage/math, bf16/fp16 downstream activations
    append_eos: bool = True  # True = mlx-lm parity; Unsloth sets False (template owns EOS)

    train_on_completions: bool = False
    completion_only_loss: bool | None = None  # None = SFT/VLM default; False trains on prompt+completion
    assistant_only_loss: bool = False
    assistant_token_id: int = 0  # Token ID marking start of assistant response
    vlm_chat_template: object = None
    per_device_eval_batch_size: int | None = None
    image_size: object = None  # VLM resize override from UnslothVisionDataCollator(resize=...)
    # Keep this position so a positional copy from a main config still maps.
    label_smoothing_factor: float = 0.0

    # Opt-in; reports the pre-clip norm of the token-normalized grad after accumulation and DDP.
    report_grad_norm: bool = False

    # Fields from here on are appended for positional copies; list them in _MLX_CONFIG_OPTIONAL_COPY_FIELDS.
    max_eval_batches: int | None = None  # Bound an explicitly infinite lazy text eval stream
    # Micro-batches pooled to length-sort default-order text streams; 1 keeps order; memory grows with world size.
    streaming_text_length_window_batches: int = 8
    # Batches lazy text streams prefetch on a thread; 0 is synchronous; single-process, host-valued rows only.
    streaming_prefetch_batches: int = 0

    # Declared last (positional binding); exact suffix of _MLX_CONFIG_OPTIONAL_COPY_FIELDS.
    logging_dir: str | None = None
    run_name: str | None = None

    # None keeps MLX's default 1e-8; Adam family only, since MLX Adafactor's eps is a 2-tuple.
    adam_epsilon: float | None = None
    # HF k=v,... string, read for rmsprop/adagrad only, as in transformers.
    optim_args: str | None = None

    # None uses HF's per-scheduler default.
    lr_scheduler_min_lr_rate: float | None = None
    lr_scheduler_num_cycles: float | None = None
    lr_scheduler_power: float | None = None
    # Dict or JSON string; wins over the three fields above.
    lr_scheduler_kwargs: dict | str | None = None

    # GKD fields, inert while teacher_model_name_or_path is None.
    teacher_model_name_or_path: str | None = None
    gkd_beta: float = 0.5
    gkd_temperature: float = 1.0
    gkd_lmbda: float = 0.0
    gkd_chunk_size: int = 128
    gkd_skip_memory_preflight: bool = False
    group_by_length: bool = False
    # Longest-first within each accumulation window; unlike group_by_length, steps keep rows.
    length_sorted_microbatches: bool = True
    # nll or dft (fused CCE path only); subclasses keep this positional slot.
    loss_type: str = "nll"
    # None: on for text models it fits, where it saves enough, unless UNSLOTH_MLX_PADDING_FREE=0.
    padding_free: bool | None = None
    fp16_loss_scaling: bool | None = None
    # Renormalize both distributions over each position's teacher top-K ids.
    gkd_candidate_k: int | None = None
    gkd_max_new_tokens: int = 128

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
        # Older copied configs may omit later fields; a copied default warmup_steps must not override warmup_ratio.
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
            "vllm_importance_sampling_correction",
            "vllm_importance_sampling_mode",
            "vllm_importance_sampling_cap",
            "vllm_importance_sampling_clip_min",
            "vllm_importance_sampling_clip_max",
            "sapo_temperature_pos",
            "sapo_temperature_neg",
            "vespo_k_pos",
            "vespo_lambda_pos",
            "vespo_k_neg",
            "vespo_lambda_neg",
            "unsloth_sampler_kl_coef",
            "unsloth_sampler_kl_estimator",
            "entropy_coef",
            "use_bias_correction_kl",
            "off_policy_mask_threshold",
            "use_adaptive_entropy",
            "entropy_coef_min",
            "entropy_coef_max",
            "entropy_coef_delta",
            "entropy_target",
            "cpo_alpha",
            "simpo_gamma",
            "alpha",
            "shared_prompt_forward",
            "shared_prompt_min_token_ratio",
            "unsloth_distillation_coef",
            "unsloth_distillation_teacher",
            "unsloth_distillation_terminal_tokens",
            "chat_template_kwargs",
            "num_generations_eval",
            "model_init_kwargs",
            "trust_remote_code",
            "lmbda",
            "max_new_tokens",
            "teacher_model_init_kwargs",
            "seq_kd",
            "teacher_model_revision", "remove_unused_columns",
            "ds3_gather_for_generation", "pad_to_multiple_of", "cache_implementation",
            "vllm_mode", "vllm_model_impl", "vllm_enable_sleep_mode", "vllm_structured_outputs_regex",
            "vllm_server_base_url", "vllm_server_host", "vllm_server_port", "vllm_server_timeout",
            "vllm_group_port", "vllm_gpu_memory_utilization", "vllm_max_model_length",
            "vllm_tensor_parallel_size", "max_tool_calling_iterations", "log_unique_prompts",
            "teacher_model_server_url", "loss_top_k", "loss_add_tail", "reverse_kl_top_1_mode",
            "dtype", "ignore_data_skip", "router_aux_loss_coef", "teacher_server_urls", "teacher_temperature",
            "teacher_top_k", "add_tail_bucket", "token_budget", "max_concurrent_rollouts", "max_staleness",
            "weight_sync_steps", "rollout_worker_timeout", "log_completions_steps",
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
        for name in ("model_init_kwargs", "teacher_model_init_kwargs", "generation_kwargs", "chat_template_kwargs"):
            value = getattr(self, name, None)
            if isinstance(value, str) and value.lstrip().startswith("{"):
                setattr(self, name, json.loads(value))
        if self.compile_max_variants is not None:
            resolve_compile_max_variants(self.compile_max_variants)

    def to_dict(self):
        output = {}
        for key, value in _reporting_args(self).items():
            if is_dataclass(value):
                value = asdict(value)
            elif hasattr(value, "to_dict"):
                value = value.to_dict()
            output[key] = value
        return output

    def to_json_string(self):
        return json.dumps(self.to_dict(), indent=2, default=str)

    def to_sanitized_dict(self):
        """HF's NeptuneCallback calls this unguarded; omitting it aborts on_train_begin."""
        output = self.to_dict()
        output["train_batch_size"] = self.per_device_train_batch_size
        output["eval_batch_size"] = (
            getattr(self, "per_device_eval_batch_size", None)
            or self.per_device_train_batch_size
        )
        valid_types = (bool, int, float, str)
        return {
            key: value if type(value) in valid_types else str(value)
            for key, value in output.items()
        }


@dataclass(init=False)
class MLXORPOConfig(MLXTrainingConfig):
    """max_completion_length is inert (encoder-decoder only); max_length overruns cut the answer."""

    beta: float = field(default=0.1, kw_only=True)
    disable_dropout: bool = field(default=True, kw_only=True)
    max_length: int | None = field(default=1024, kw_only=True)
    max_prompt_length: int | None = field(default=512, kw_only=True)
    max_completion_length: int | None = field(default=None, kw_only=True)
    truncation_mode: str = field(default="keep_end", kw_only=True)
    # Batched decoding is not batch-invariant: a prompt can decode differently depending on its batch.
    generate_during_eval: bool = field(default=False, kw_only=True)
    num_generation_prompts: int = field(default=8, kw_only=True)
    generation_max_tokens: int = field(default=128, kw_only=True)
    generation_temperature: float = field(default=0.0, kw_only=True)
    # On supported models with a CCE head, runs each pair's shared prompt once where the ratio below is reached.
    shared_prompt_forward: bool = field(default=False, kw_only=True)
    shared_prompt_min_token_ratio: float = field(default=1.3, kw_only=True)


@dataclass(init=False)
class MLXDPOConfig(MLXTrainingConfig):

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
    generate_during_eval: bool = field(default=False, kw_only=True)
    num_generation_prompts: int = field(default=8, kw_only=True)
    generation_max_tokens: int = field(default=128, kw_only=True)
    generation_temperature: float = field(default=0.0, kw_only=True)
    shared_prompt_forward: bool = field(default=False, kw_only=True)
    shared_prompt_min_token_ratio: float = field(default=1.3, kw_only=True)


@dataclass(init=False)
class MLXKTOConfig(MLXTrainingConfig):
    """Rows are mixed once with seed, as in TRL 1.20; "sequential" keeps dataset order, torch_randperm also reorders batches."""

    beta: float = field(default=0.1, kw_only=True)
    # The base 2e-4 can collapse a small 4-bit model within 60 steps; 5e-5 is the CUDA default.
    learning_rate: float = 5e-5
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
    """TRL 0.24 GRPOConfig fields with CUDA Unsloth defaults; max_prompt_length only warns."""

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
    sapo_temperature_pos: float = field(default=1.0, kw_only=True)
    sapo_temperature_neg: float = field(default=1.05, kw_only=True)
    vespo_k_pos: float = field(default=2.0, kw_only=True)
    vespo_lambda_pos: float = field(default=3.0, kw_only=True)
    vespo_k_neg: float = field(default=3.0, kw_only=True)
    vespo_lambda_neg: float = field(default=2.0, kw_only=True)
    unsloth_sampler_kl_coef: float = field(default=0.0, kw_only=True)
    unsloth_sampler_kl_estimator: str = field(default="k1", kw_only=True)
    scale_rewards: str | bool | None = field(default="group", kw_only=True)
    reward_weights: list[float] | None = field(default=None, kw_only=True)
    mask_truncated_completions: bool | None = field(default=None, kw_only=True)
    sync_ref_model: bool = field(default=False, kw_only=True)
    ref_model_mixup_alpha: float = field(default=0.6, kw_only=True)
    ref_model_sync_steps: int = field(default=512, kw_only=True)
    disable_dropout: bool = field(default=False, kw_only=True)
    top_entropy_quantile: float = field(default=1.0, kw_only=True)
    entropy_coef: float = field(default=0.0, kw_only=True)
    log_completions: bool = field(default=False, kw_only=True)
    num_completions_to_print: int | None = field(default=None, kw_only=True)
    use_vllm: bool = field(default=False, kw_only=True)
    vllm_sampling_params: object = field(default=None, kw_only=True)
    use_liger_loss: bool = field(default=False, kw_only=True)
    # None reads UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE / UNSLOTH_GRPO_LOSS_AGGREGATION.
    zero_variance_exclude: bool | None = field(default=None, kw_only=True)
    loss_aggregation: str | None = field(default=None, kw_only=True)
    # None reads UNSLOTH_GRPO_PREFIX_GROUPER; when that is unset, on for the text models it fits.
    prefix_grouper: bool | None = field(default=None, kw_only=True)
    rollout_logprobs_as_old: bool | None = field(default=None, kw_only=True)
    # None: on for a vLLM run unless vllm_sampling_params bans or biases tokens; off without vLLM.
    vllm_importance_sampling_correction: bool | None = field(default=None, kw_only=True)
    vllm_importance_sampling_mode: str | None = field(default=None, kw_only=True)
    vllm_importance_sampling_cap: float | None = field(default=2.0, kw_only=True)
    vllm_importance_sampling_clip_min: float | None = field(default=None, kw_only=True)
    vllm_importance_sampling_clip_max: float | None = field(default=None, kw_only=True)
    use_bias_correction_kl: bool = field(default=False, kw_only=True)
    off_policy_mask_threshold: float | None = field(default=None, kw_only=True)
    use_adaptive_entropy: bool = field(default=False, kw_only=True)
    entropy_coef_min: float = field(default=0.0, kw_only=True)
    entropy_coef_max: float = field(default=1.0, kw_only=True)
    entropy_coef_delta: float = field(default=0.005, kw_only=True)
    entropy_target: float = field(default=0.2, kw_only=True)
    unsloth_distillation_coef: float = field(default=0.0, kw_only=True)
    unsloth_distillation_teacher: str | None = field(default="base", kw_only=True)
    unsloth_distillation_terminal_tokens: str | None = field(default=None, kw_only=True)
    chat_template_kwargs: dict | str | None = field(default=None, kw_only=True)
    num_generations_eval: int | None = field(default=None, kw_only=True)
    model_init_kwargs: dict | str | None = field(default=None, kw_only=True, repr=False)
    trust_remote_code: bool = field(default=False, kw_only=True)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        resolve_grpo_config(self)


@dataclass(init=False)
class MLXCPOConfig(MLXTrainingConfig):
    """max_prompt_length must stay below max_length; max_completion_length is inert."""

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


@dataclass(init=False)
class MLXGKDConfig(MLXTrainingConfig):
    learning_rate: float = field(default=2e-5, kw_only=True)
    max_length: int | None = field(default=1024, kw_only=True)
    temperature: float = field(default=0.9, kw_only=True)
    lmbda: float = field(default=0.5, kw_only=True)
    beta: float = field(default=0.5, kw_only=True)
    max_new_tokens: int = field(default=128, kw_only=True)
    teacher_model_init_kwargs: dict | str | None = field(default=None, kw_only=True)
    disable_dropout: bool = field(default=True, kw_only=True)
    seq_kd: bool = field(default=False, kw_only=True)


@dataclass(init=False)
class MLXDistillationConfig(MLXTrainingConfig):
    learning_rate: float = field(default=1e-6, kw_only=True)
    model_init_kwargs: dict | str | None = field(default=None, kw_only=True)
    trust_remote_code: bool = field(default=False, kw_only=True)
    teacher_model_revision: str | None = field(default=None, kw_only=True)
    teacher_model_init_kwargs: dict | str | None = field(default=None, kw_only=True)
    disable_dropout: bool = field(default=False, kw_only=True)
    remove_unused_columns: bool = field(default=False, kw_only=True)
    max_completion_length: int = field(default=512, kw_only=True)
    ds3_gather_for_generation: bool = field(default=True, kw_only=True)
    shuffle_dataset: bool = field(default=True, kw_only=True)
    pad_to_multiple_of: int | str | None = field(default="auto", kw_only=True)
    temperature: float = field(default=1.0, kw_only=True)
    top_p: float = field(default=1.0, kw_only=True)
    top_k: int = field(default=0, kw_only=True)
    min_p: float | None = field(default=None, kw_only=True)
    generation_kwargs: dict | str | None = field(default=None, kw_only=True)
    chat_template_kwargs: dict | str | None = field(default=None, kw_only=True)
    repetition_penalty: float = field(default=1.0, kw_only=True)
    cache_implementation: str | None = field(default=None, kw_only=True)
    use_vllm: bool = field(default=False, kw_only=True)
    vllm_mode: str = field(default="colocate", kw_only=True)
    vllm_model_impl: str = field(default="vllm", kw_only=True)
    vllm_enable_sleep_mode: bool = field(default=False, kw_only=True)
    vllm_structured_outputs_regex: str | None = field(default=None, kw_only=True)
    vllm_server_base_url: str | None = field(default=None, kw_only=True)
    vllm_server_host: str = field(default="0.0.0.0", kw_only=True)
    vllm_server_port: int = field(default=8000, kw_only=True)
    vllm_server_timeout: float = field(default=240.0, kw_only=True)
    vllm_group_port: int = field(default=51216, kw_only=True)
    vllm_gpu_memory_utilization: float = field(default=0.3, kw_only=True)
    vllm_max_model_length: int | None = field(default=None, kw_only=True)
    vllm_tensor_parallel_size: int = field(default=1, kw_only=True)
    beta: float = field(default=1.0, kw_only=True)
    max_tool_calling_iterations: int | None = field(default=None, kw_only=True)
    log_completions: bool = field(default=False, kw_only=True)
    num_completions_to_print: int | None = field(default=None, kw_only=True)
    log_unique_prompts: bool = field(default=False, kw_only=True)


@dataclass(init=False)
class MLXServerDistillationConfig(MLXDistillationConfig):
    """TRL's ServerDistillationConfig: the teacher is a vLLM server scoring the student's completions."""

    teacher_model_server_url: str | None = field(default=None, kw_only=True, repr=False)
    vllm_server_port: int = field(default=8001, kw_only=True)
    loss_top_k: int = field(default=1, kw_only=True)
    loss_add_tail: bool = field(default=True, kw_only=True)
    reverse_kl_top_1_mode: str = field(default="sampled", kw_only=True)


@dataclass(init=False)
class MLXAsyncDistillationConfig(MLXTrainingConfig):
    """TRL's AsyncDistillationConfig: the student's completions are scored by vLLM teacher servers, one per
    teacher_server_urls entry, each row routed by its teacher_id column."""

    learning_rate: float = field(default=1e-6, kw_only=True)
    model_init_kwargs: dict | str | None = field(default=None, kw_only=True)
    dtype: str = field(default="float32", kw_only=True)
    ignore_data_skip: bool = field(default=True, kw_only=True)
    trust_remote_code: bool = field(default=False, kw_only=True)
    router_aux_loss_coef: float | None = field(default=None, kw_only=True)
    max_completion_length: int = field(default=2048, kw_only=True)
    temperature: float = field(default=1.0, kw_only=True)
    top_p: float = field(default=1.0, kw_only=True)
    top_k: int = field(default=0, kw_only=True)
    min_p: float | None = field(default=None, kw_only=True)
    repetition_penalty: float = field(default=1.0, kw_only=True)
    chat_template_kwargs: dict | str | None = field(default=None, kw_only=True)
    vllm_server_base_url: str = field(default="http://localhost:8000", kw_only=True)
    vllm_server_timeout: float = field(default=1800.0, kw_only=True)
    teacher_server_urls: dict | str | None = field(default=None, kw_only=True, repr=False)
    beta: float = field(default=0.0, kw_only=True)
    teacher_temperature: float = field(default=1.0, kw_only=True)
    teacher_top_k: int = field(default=8, kw_only=True)
    add_tail_bucket: bool = field(default=True, kw_only=True)
    token_budget: int | None = field(default=None, kw_only=True)
    max_concurrent_rollouts: int = field(default=512, kw_only=True)
    max_staleness: int = field(default=4, kw_only=True)
    weight_sync_steps: int = field(default=1, kw_only=True)
    rollout_worker_timeout: float = field(default=300.0, kw_only=True)
    log_completions: bool = field(default=False, kw_only=True)
    log_completions_steps: int = field(default=100, kw_only=True)
    num_completions_to_print: int | None = field(default=None, kw_only=True)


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
    """None means flat accumulation; must mirror MLXTrainer._callback_batches_per_epoch."""
    if batches is None:
        return None
    total = len(batches)
    if total <= 0:
        return None
    # Only an exact plan count qualifies; a dataset estimate cannot see what batching retained.
    plan_cycle = getattr(batches, "cycle_length", None)
    plan_cycle = max(1, int(plan_cycle)) if plan_cycle else None
    if int(getattr(args, "max_steps", 0) or 0) > 0:
        # HF forces the epoch-final update under max_steps too; None would fold the tail into the next epoch.
        return plan_cycle
    epochs = float(getattr(args, "num_train_epochs", 0) or 0)
    if epochs <= 0:
        return None
    if plan_cycle is not None:
        # Prebuilt fractional epochs break int(epochs) division and would drop an epoch boundary.
        return plan_cycle
    whole_epochs = int(epochs)
    if includes_epochs and whole_epochs > 0 and total % whole_epochs == 0:
        return max(1, total // whole_epochs)
    return total


def _mlx_steps_per_epoch(epoch_microbatches, grad_accum):
    return max(1, math.ceil(
        int(epoch_microbatches) / max(1, int(grad_accum))
    ))


def _mlx_microstep_for_step(global_step, epoch_microbatches, grad_accum):
    """Epochs close on a forced step, so the mapping is per-epoch, not flat, as in HF."""
    epoch_microbatches = int(epoch_microbatches)
    grad_accum = max(1, int(grad_accum))
    per_epoch = _mlx_steps_per_epoch(epoch_microbatches, grad_accum)
    epochs_done, steps_into_epoch = divmod(int(global_step), per_epoch)
    return epochs_done * epoch_microbatches + min(
        steps_into_epoch * grad_accum, epoch_microbatches,
    )


def _mlx_resume_microstep(global_step, epoch_microbatches, grad_accum):
    if epoch_microbatches:
        return _mlx_microstep_for_step(global_step, epoch_microbatches, grad_accum)
    return global_step * grad_accum


def _mlx_microstep_phase(
    compile_scope, grad_accum, index, epoch_microbatches=None,
):
    """The epoch's last micro-batch forces an update once the epoch size is known."""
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
    if phase == "none_no_update":
        return "single"
    if phase == "tree_no_update":
        return "tree_update"
    return phase
class _VLMCompileDecisionError(RuntimeError):
    """Abort that best_effort must never mask."""


def _effective_compile_mode(compile_policy, compile_decision):
    """Strictness checks must use this: a best_effort policy can resolve to strict per arch or backend."""
    mode = getattr(compile_decision, "policy_mode", None)
    return mode if mode else compile_policy.mode


class _StreamWidthPolicy:
    """Armed in place after creation, so a running prefetch thread sees it; returns None while disarmed or holding."""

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
    grid = policy.grid
    return StreamShapeGuardReport(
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
    """Run after compile qualification; width caps use surveyed widths, as expansion can exceed max_seq_length."""
    configured_cap = getattr(args, "compile_max_variants", None)
    automatic = configured_cap is None
    cap = resolve_compile_max_variants(configured_cap)
    lazy = isinstance(batches, FiniteVLMBatchPlan)
    if compile_decision is not None and getattr(
        compile_decision, "should_raise", False,
    ):
        # Checked before every other case so the abort surfaces inside the coordinated block, not rank-locally.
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
    # An arch or backend override can select strict under best_effort, and that run must abort, not degrade.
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
    # Admit only batches the loop visits, so a dropped accumulation tail cannot force eager or abort strict.
    grad_accum = args.gradient_accumulation_steps
    epoch_microbatches = _mlx_epoch_microbatches(args, batches)
    total_microsteps = (
        _mlx_microstep_for_step(total_steps, epoch_microbatches, grad_accum)
        if epoch_microbatches else total_steps * grad_accum
    )
    executed = sorted({
        batches.batch_index_for_visit(microstep)
        for microstep in range(total_microsteps)
    })
    # Audio in a dropped tail must not route eager or abort strict.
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
    # Only widening writes the pad id into a tail, so unwidened batches must not demand one.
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
    """Length-sorted windows are kept only if they plan no more compiled signatures than the original cut."""
    if not getattr(batches, "has_window_sort_choice", False):
        return _plan_text_shapes_for_cut(
            batches, batch_iter, install_plan=install_plan, **kwargs,
        )
    try:
        chosen = _plan_text_shapes_for_cut(
            batches, batch_iter, install_plan=False, **kwargs,
        )
    except RuntimeError:
        # Strict compile refused the sorted cut; the original decides.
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
        # A vision family that drifts at runtime falls back to eager, so strict never raises here.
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
        # Each epoch's last micro-batch forces an update, so the stream is shorter than total_steps * accum.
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
        # Must match the runtime fetch's visit mapping, even for epoch-permuted plans.
        batch_index = batches.batch_index_for_visit(microstep)
        family = batches.batch_family(batch_index)
        phase = _mlx_microstep_phase(
            compile_scope,
            grad_accum,
            microstep,
            epoch_microbatches,
        )
        if isinstance(batches, GRPOBatchPlan):
            # A rollout's width is known only once sampled, so count every width it can reach.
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
            # Epochs cost ceil, not floor, since each last micro-batch forces an update.
            steps_per_epoch = _mlx_steps_per_epoch(
                epoch_microbatches, grad_accum,
            )
            if includes_epochs:
                # A partial last epoch costs its own windows; a pro-rata share would over-count.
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
    """summed is every numerator, then every denominator."""
    values = {}
    for index, name in enumerate(names):
        divisor = summed[denominators[index]]
        values[name] = summed[index] / divisor if divisor > 0 else 0.0
    return values


def _preference_report(loss_fn, summed):
    report = getattr(loss_fn, "_unsloth_preference_report", None)
    if report is not None:
        return report(summed)
    return _preference_metric_values(
        loss_fn._unsloth_preference_metrics,
        loss_fn._unsloth_preference_denominators, summed,
    )


def _empty_preference_stats(loss_fn, leading=()):
    stats = [0.0] * getattr(loss_fn, "_unsloth_preference_stats_width", len(loss_fn._unsloth_preference_metrics))
    stats[:len(leading)] = map(float, leading)
    if extremes := getattr(loss_fn, "_unsloth_preference_stats_max", 0):
        stats[-extremes:] = [-math.inf] * extremes
    return mx.array(stats, dtype=mx.float32)


def _pool_stats(loss_fn, left, right):
    count = getattr(loss_fn, "_unsloth_preference_stats_max", 0)
    if left is None or not count:
        return right if left is None else left + right
    return mx.concatenate([left[:-count] + right[:-count], mx.maximum(left[-count:], right[-count:])])


@contextmanager
def _training_patches_paused():
    # Rollouts sample as inference does, off the routers' training paths.
    paused = pause_mlx_training_patches()
    try:
        yield
    finally:
        resume_mlx_training_patches(paused)


def _warn_resume_adapter_mismatch(model, adapter_file):
    """Resume loads with strict=False, so LoRA modules missing from the checkpoint silently stay at init."""
    import warnings
    if not os.path.exists(adapter_file):
        return
    try:
        saved = set(mx.load(adapter_file).keys())
        live = [name for name, _ in iter_mlx_lora_modules(model)]
    except Exception:
        return                              # never block a resume to report on it

    # Module-held adapters nest one level down, as name.leaf.weight.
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


def _padding_free_path_refusal(args, batches, loss_fn, is_vlm, world_size, preference_kind, distills=False):
    if preference_kind:
        return "it is implemented for SFT only"
    if distills or world_size > 1:
        return "GKD and distributed runs are not supported"
    if is_vlm and getattr(loss_fn, "_unsloth_cce_backend", None) != "runtime-cce":
        return "vision SFT needs the fused CCE loss"
    if not isinstance(batches, FiniteVLMBatchPlan if is_vlm else FiniteTextBatchPlan):
        return "it needs a sized dataset, not a stream or prebuilt batches"
    return None


_PADDING_FREE_HINT_SAMPLE = 64


def _padding_free_sample_packs(batches):
    """An unsurveyed VLM plan answers no, so the hint never builds batches."""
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
        """None unless shared_prompt_forward is on and every forward scoring the pairs can run their prompts once exactly"""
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
            # Every rank warns, so an "error" filter raises on all of them; the hint is keyed None.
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

    def _switches_modality(self, teacher=None):
        if _config_get(_get_model_config(self.model), "model_type") != "phi4mm":
            return False
        reference = None if getattr(self.args, "reference_free", False) else getattr(self, "ref_model", None)
        return any(getattr(scorer, "_base_weights", None) for scorer in (self.model, reference, getattr(self, "_grpo_teacher_model", None), teacher))

    def _training_compile_decision(self, model, *, policy, **kwargs):
        switching = self._switches_modality()
        if switching and policy.mode == "eager":
            policy = replace(policy, arch_overrides=(), backend_overrides=())
        decision = resolve_training_compile(model, policy=policy, **kwargs)
        if decision.enabled and switching:
            reason = "Phi-4 switches decoder weights between batches"
            if decision.strict_requested:
                raise ValueError(f"Unsloth: strict mx.compile cannot be enabled because {reason}.")
            return replace(decision, enabled=False, reason=reason, setting_recommendations=())
        return decision

    def _preference_vision_options(self):
        if not self._is_vlm:
            return {}
        config = getattr(self.model, "_config", {})
        if self._switches_modality():
            config = dict(config if isinstance(config, dict) else vars(config), _unsloth_switches_modality=True)
        return dict(
            processor=self._resolve_vlm_processor(),
            model_config=config,
            image_size=getattr(self.args, "image_size", None),
        )

    def _build_reference(self, model, *, resume_provenance):
        args = self.args
        model_adapter_name, ref_adapter_name = self._reference_adapter_names(args)
        policy, provenance = build_reference_policy(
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
            start=getattr(self, "_reference_start", None) if resume_provenance is None else None,
        )
        if resume_provenance is None and not hasattr(self, "_reference_start"):
            self._keep_reference_start(policy, provenance)
        return policy, provenance

    def _keep_reference_start(self, policy, provenance):
        """train() again scores DPO/KTO against the first run's start, as TRL's reference is made with the trainer."""
        trained = provenance["kind"] == "starting_adapter"
        self._reference_start = dict(zip(policy.paths, policy.values)) if trained else {}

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
        self.eval_dataset = eval_dataset
        self.formatting_func = formatting_func
        self.args = args or self.config_class()
        if self.preference_kind and not isinstance(self.args, self.config_class):
            raise TypeError(
                f"{type(self).__name__} requires {self.config_class.__name__}."
            )
        # Callbacks need a real boolean greater_is_better; copy first, since the caller still holds args.
        if args is not None:
            self.args = copy.copy(self.args)
        self.args.greater_is_better = _resolve_greater_is_better(self.args)

        self._is_vlm = _is_vlm_model(model) and not self._stages_text_rows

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

        if self._is_vlm and self.args.teacher_model_name_or_path and self.args.gkd_lmbda:
            self._stage_sampled_vision_rows(data_collator)
        elif self._is_vlm and not self.preference_kind and self.formatting_func is None and (
            self.args.teacher_model_name_or_path
        ):
            from .distill import place_column_images

            self.formatting_func = functools.partial(place_column_images, processor=self._resolve_vlm_processor())
            self.formatting_func._unsloth_read_per_slot = True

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
                assistant_only_loss=_text_assistant_only_loss_arg(self.args, self._distillation_spec()),
                max_seq_length=self.args.max_seq_length,
            )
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
            self._train_dataset = _MLXTokenizedDatasetView(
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

        # Trainable LayerNorm weights beside LoRA make adaptive optimizers NaN on step 1.
        if not self.preference_kind:
            self._ensure_lora_frozen(model)

        # stop_requested is cleared at train() entry, not in _reset_run_state, so a cancel during setup survives.
        self._run_generation = 0
        self.stop_requested = False
        self._reset_run_state()
        self._shared_prompt_notices = set()
        self._batches = None
        self._step_callbacks = []
        self._eval_callbacks = []

        # The handler, state and control persist across train() runs; _init_callback_state re-seeds the state.
        self._ensure_callback_args_compat()
        self.callback_handler = _MLXCallbackHandler(
            callbacks or [],
            model=self.model,
            processing_class=self.processor or self.tokenizer,
            optimizer=None,
            lr_scheduler=None,
        )
        # Set per-rank flags before on_init_end, or callbacks gating file I/O on them run once per rank.
        _is_main = bool(self.is_main_process)
        self.state = _MLXTrainerState(
            is_local_process_zero=_is_main,
            is_world_process_zero=_is_main,
        )
        self.control = _MLXTrainerControl()
        # A callback raising on one rank only would hang its peers at the next collective, so all ranks abort.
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
        """Externally owned: a controller may set it at any time, even before train()."""
        return self._stop_requested

    @stop_requested.setter
    def stop_requested(self, value):
        self._stop_requested = value
        # train() clears only stops stamped by an earlier run, so a cancel made before train() survives.
        self._stop_requested_generation = getattr(self, "_run_generation", 0)

    def _stop_request_generation(self):
        return getattr(self, "_stop_requested_generation", 0)

    def _reset_run_state(self):
        """stop_requested is deliberately not reset here, so a cancel raised during this run's setup survives."""
        self._global_step = 0
        self._train_loss_history = []
        # Window means cover unequal token counts, so averaging them would depend on the log cadence.
        self._train_loss_token_sum = 0.0
        self._train_loss_token_total = 0
        self._train_loss_weighting_ok = True
        self._grad_norm_history = []
        self._tokens_per_second_history = []
        self._peak_memory_history = []
        self._step_times = []
        self._local_token_count_history = []
        self._global_token_count_history = []
        # Cleared so a reused trainer running without eval does not report a prior run's metrics.
        self._last_eval_metrics = {}
        self.last_generation_samples = []
        self._early_stopped = False
        self.stopped_state = None  # read by Studio's Stop and Save
        self._best_metric = None
        self._best_step = None
        self._es_patience_counter = 0
        # The _resume_* fields are restored from a checkpoint by the resume block; a fresh run keeps these defaults.
        self._resume_num_input_tokens_seen = 0
        self._resume_epoch = None
        self._resume_stateful_callbacks = {}
        self._resume_log_history = []
        self._resume_callback_best_metric = None
        self._resume_callback_best_step = None
        self._distributed_world = None
        self._distributed_initialized = False
        self._distributed_rank = 0
        self._distributed_world_size = 1
        self._distributed_is_main_process = True

    def _resolved_best_metric_name(self):
        name = getattr(self.args, "metric_for_best_model", None) or "eval_loss"
        return name if name.startswith("eval_") else f"eval_{name}"

    _stage_new_rows = None  # prepares rows assigned after __init__, where __init__ prepares its own

    def _staged(self, dataset):
        # The lazy view only ever wraps rows that are prepared already.
        if self._stage_new_rows is None or dataset is None or isinstance(dataset, _MLXIterableTokenizedDatasetView):
            return dataset
        if isinstance(dataset, _MLXTokenizedDatasetView):
            dataset = dataset._dataset
        if isinstance(dataset, dict):
            return {name: self._staged(split) for name, split in dataset.items()}
        return dataset if _rows_have_labels(dataset) else self._stage_new_rows(dataset)

    @property
    def train_dataset(self):
        return self._train_dataset

    @train_dataset.setter
    def train_dataset(self, dataset):
        if dataset is not getattr(self, "_train_dataset", dataset):
            dataset = self._staged(dataset)
            self._batches = None
            self._prepared_batches_include_epochs = False
        self._train_dataset = dataset
        # The view only adds input_ids to look at; batches are made from the rows under it.
        self._mlx_train_dataset_for_batches = (
            dataset._dataset if isinstance(dataset, _MLXTokenizedDatasetView) else dataset
        )

    @property
    def eval_dataset(self):
        return self._eval_dataset

    @eval_dataset.setter
    def eval_dataset(self, dataset):
        if dataset is not getattr(self, "_eval_dataset", dataset):
            dataset = self._staged(dataset)
            self._eval_batches_labeled = None
        self._eval_dataset = dataset

    def _labeled_eval_batches(self):
        batches, splits = (getattr(self, name, None) for name in ("_eval_batches_labeled", "_eval_splits_labeled"))
        if isinstance(batches, dict) and splits is not None and (
            splits.keys() != self.eval_dataset.keys()
            or any(splits[key] is not split for key, split in self.eval_dataset.items())
        ):
            return None
        return batches

    def _train_dataset_for_batches(self):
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
        return self._ensure_distributed()

    @property
    def distributed_rank(self):
        self._ensure_distributed()
        return self._distributed_rank

    @property
    def distributed_world_size(self):
        self._ensure_distributed()
        return self._distributed_world_size

    @property
    def is_main_process(self):
        self._ensure_distributed()
        return self._distributed_is_main_process

    def _distributed_result_fields(self):
        self._ensure_distributed()
        return {
            "distributed_world_size": self._distributed_world_size,
            "distributed_rank": self._distributed_rank,
            "distributed_is_main_process": self._distributed_is_main_process,
        }

    def _distributed_rank_vector(self, value, *, as_int=False):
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

    def _distributed_rng_keys(self, key=None):
        words = _mlx_rng_key(key) or (-1, -1)
        return list(zip(*(self._distributed_rank_vector(word, as_int=True) for word in words)))

    def _resume_state(self, rng_keys, loss_token_sum, loss_token_total, npr=None, adaptive=None):
        loss_scaler = self._fp16_loss_scaler
        return {
            "global_step": self._global_step,
            "epoch": self.state.epoch,
            "train_loss_history": list(self._train_loss_history),
            "train_loss_token_sum": loss_token_sum,
            "train_loss_token_total": loss_token_total,
            "best_metric": self._best_metric,
            "best_step": self._best_step,
            "es_patience_counter": self._es_patience_counter,
            **({"loss_scale": loss_scaler.state_dict()} if loss_scaler is not None else {}),
            **({"no_positive_resampling": npr} if npr is not None else {}),
            "num_input_tokens_seen": int(self.state.num_input_tokens_seen),
            # HF's TrainerState watermark; can be set while best_metric/best_step are null.
            "callback_best_metric": (
                None if self.state.best_metric is None else float(self.state.best_metric)
            ),
            "callback_best_step": (
                None if self.state.best_global_step is None else int(self.state.best_global_step)
            ),
            "stateful_callbacks": self._export_callback_states(),
            "log_history": list(self.state.log_history),
            "mlx_rng_keys": rng_keys,
            **({"grpo_entropy": dict(vars(adaptive))} if adaptive is not None else {}),
            "preference_reference": getattr(self, "_preference_reference_provenance", None),
        }

    def _restore_rng_key(self, keys):
        """Without it a resumed run repeats step 1's dropout masks and NEFTune noise."""
        key = keys[self.distributed_rank % len(keys)] if keys else None
        if key and min(key) >= 0:
            _restore_mlx_rng_key(key)

    def _distributed_rank_history(self, values, *, as_int=False):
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
        """Collective: every rank must call it while all ranks are still live."""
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
        world = self._ensure_distributed()
        if world is None or self._distributed_world_size <= 1:
            return value
        return mx.distributed.all_sum(value, group=world, stream=stream)

    def _distributed_all_max(self, value, stream=None):
        world = self._ensure_distributed()
        if world is None or self._distributed_world_size <= 1:
            return value
        return mx.distributed.all_max(value, group=world, stream=stream)

    def _distributed_any_flag(self, flag):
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
        """keep_exact_local skips shared-cap re-materialization; that rank still runs every collective in order."""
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
        local = mx.array(int(mask), dtype=mx.int32)
        total = self._distributed_all_sum(local, stream=mx.cpu)
        mx.eval(total)
        return int(total.item())

    def _distributed_max_int(self, value):
        local = mx.array(int(value), dtype=mx.int32)
        maximum = self._distributed_all_max(local, stream=mx.cpu)
        mx.eval(maximum)
        return int(maximum.item())

    def _raise_distributed_failure_from_any(self, failed_any, context, exc=None):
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
        self._raise_distributed_failure_from_any(
            self._distributed_any_flag(failed),
            context,
            exc,
        )

    def _admit_stream_batch(self, registry, batch_data, compile_scope,
                            grad_accum, microstep, world_size):
        """Returns True to go eager for the run, "eager_batch" for this batch; every rank must call it per fetch."""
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
        """fn(step, total_steps, loss, lr, tokens_sec, peak_gb, elapsed, num_tokens, grad_norm=None) per logged step"""
        self._step_callbacks.append(fn)

    def add_eval_callback(self, fn):
        """Calls fn(step, eval_loss, perplexity) after each evaluation; perplexity is None for preference objectives."""
        self._eval_callbacks.append(fn)

    def add_callback(self, callback):
        self.callback_handler.add_callback(callback)
        self._ensure_callback_args_compat()

    def remove_callback(self, callback):
        self.callback_handler.remove_callback(callback)

    def pop_callback(self, callback):
        return self.callback_handler.pop_callback(callback)

    def _suppress_torch_only_final_artifacts(self):
        """Wandb and DVCLive on_train_end build a Torch Trainer, which raises AttributeError here."""
        suppressed = []
        for callback in getattr(self.callback_handler, "callbacks", ()):
            # Match the MRO: subclasses of an integration callback inherit its on_train_end.
            names = {base.__name__ for base in type(callback).__mro__}
            mode = getattr(callback, "_log_model", None)
            if "WandbCallback" in names:
                if mode is None or not getattr(mode, "is_enabled", False):
                    continue
                try:
                    # WandbLogModel is a str Enum, so its false member is reachable without importing transformers.
                    disabled = type(mode)("false")
                except Exception:
                    continue
                if getattr(disabled, "is_enabled", True):
                    continue
            elif "DVCLiveCallback" in names:
                # Identity test as upstream: 'all' must keep logging per-checkpoint artifacts.
                if mode is not True:
                    continue
                disabled = False
            else:
                continue
            callback._log_model = disabled
            suppressed.append((callback, mode))
        return suppressed

    def _restore_final_artifact_modes(self, suppressed):
        for callback, mode in suppressed:
            callback._log_model = mode

    def _suppress_torch_only_wandb_watch(self):
        """Sets WANDB_WATCH=false, as wandb.watch raises TypeError on mlx Modules; returns the old value to restore."""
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
        if previous is not None:
            os.environ["WANDB_WATCH"] = previous

    def _ensure_callback_args_compat(self):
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
        """A stale eval_strategy="no" makes HF's EarlyStoppingCallback assert in on_train_begin."""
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
        return (
            "steps"
            if self.eval_dataset is not None and getattr(self.args, "eval_steps", 0)
            else "no"
        )

    def _static_cadence_enabled(self, name):
        """Mirrors HF's DefaultFlowCallback; a missing field keeps the legacy interval-only cadence."""
        strategy = getattr(self.args, name, None)
        if strategy is None:
            return True
        strategy = getattr(strategy, "value", strategy)
        return str(strategy).lower() == "steps"

    def _static_eval_cadence_enabled(self):
        return self._static_cadence_enabled("eval_strategy")

    def _static_log_cadence_enabled(self):
        return self._static_cadence_enabled("logging_strategy")

    def _static_save_cadence_enabled(self):
        return self._static_cadence_enabled("save_strategy")

    def _best_save_strategy_enabled(self):
        """DefaultFlowCallback never raises SaveStrategy.BEST; HF's Trainer core decides it after evaluation."""
        strategy = getattr(self.args, "save_strategy", None)
        if strategy is None:
            return False
        strategy = getattr(strategy, "value", strategy)
        return str(strategy).lower() == "best"

    def _epoch_cadence_enabled(self, name):
        """Mirrors DefaultFlowCallback.on_epoch_end; a missing field adds no epoch action."""
        strategy = getattr(self.args, name, None)
        if strategy is None:
            return False
        strategy = getattr(strategy, "value", strategy)
        return str(strategy).lower() == "epoch"

    def _request_epoch_cadence_actions(self):
        """Raises the flags DefaultFlowCallback.on_epoch_end sets; must run just before it fires."""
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
        """Raises DefaultFlowCallback.on_step_end's non-interval flags; must run before it fires."""
        args = self.args
        current_step = int(getattr(self.state, "global_step", 0) or 0)
        # Not gated on logging_strategy: HF logs the first step under 'no' and 'epoch' too.
        if current_step == 1 and getattr(args, "logging_first_step", False):
            self.control.should_log = True
        max_steps = int(getattr(self.state, "max_steps", 0) or 0)
        if max_steps <= 0 or current_step < max_steps:
            return
        # HF forces the final save from the strategy alone, even when save_steps does not divide the budget.
        if self._static_save_cadence_enabled():
            self.control.should_save = True
        eval_steps = int(getattr(self.state, "eval_steps", 0) or 0)
        if (
            _default_flow_evaluates_final_step()
            # HF skips the forced eval when the interval already evaluated here; interval 0 means never.
            and eval_steps > 0
            and current_step % eval_steps != 0
            and self._static_eval_cadence_enabled()
            and self._eval_delay_satisfied(current_step)
        ):
            self.control.should_evaluate = True

    def _eval_delay_satisfied(self, current_step):
        """An unparseable eval_delay means no delay, so a bad override cannot disable evaluation."""
        try:
            delay = float(getattr(self.args, "eval_delay", 0) or 0)
        except (TypeError, ValueError):
            return True
        return delay <= float(current_step)

    def _callback_num_train_epochs(self, total_steps, batches):
        """Ceiled like HF's num_train_epochs; truncating would let state.epoch exceed the total."""
        epochs = max(0, math.ceil(float(
            getattr(self.args, "num_train_epochs", 0) or 0
        )))
        # HF derives the total from max_steps whenever it is set, ignoring num_train_epochs.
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
        args = self.args
        # Expand fractional (ratio-of-total-steps) intervals to absolute counts, as TrainerState.compute_steps does.
        eval_steps = _resolve_interval_steps(
            getattr(args, "eval_steps", 0), total_steps,
        )
        # Real MLX rank gates HF callback I/O; single-node MLX makes local and world rank 0.
        is_main_process = self.is_main_process
        self.state = _MLXTrainerState(
            global_step=int(resume_step),
            # None breaks int(state.epoch), so fresh runs use 0.0.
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
            log_history=list(getattr(self, "_resume_log_history", None) or []),
            is_local_process_zero=is_main_process,
            is_world_process_zero=is_main_process,
        )
        # Without the restored or native best, EarlyStoppingCallback would see a new best on resume.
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
        if getattr(self.control, "should_training_stop", False):
            self.stop_requested = True

    def _call_callback_log(self, logs):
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
        self._call_callback_log(dict(metrics))
        self.control.should_evaluate = False
        self.control = self.callback_handler.call_event(
            "on_evaluate",
            self.args, self.state, self.control, metrics=metrics,
        )

    def _call_callback_save(self):
        self.control.should_save = False
        self.control = self.callback_handler.call_event(
            "on_save",
            self.args, self.state, self.control,
        )

    def _callback_batches_per_epoch(self, batches):
        if batches is None:
            return None
        total = len(batches)
        if total <= 0:
            return None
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
            # The dataset size estimate misses rows that batching drops or expands.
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
        """TrainerControl is skipped, since a restored should_training_stop would end a resumed run."""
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
                # HF stores duplicate callbacks of one class as a list, matched back by position on restore.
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
        """Returns whether this eval is a new best; call after eval callbacks have inspected the prior state."""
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
            # The run must still close an exhausted source, which may hold a file or worker open.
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
        """Adaptive optimizers can NaN on 1D norm weights at init, so stray trainable norms are frozen under LoRA."""
        trainable = dict(tree_flatten(model.trainable_parameters()))
        if not trainable:
            return  # Stub models may lack model.parameters().
        adapter_tensors = collect_mlx_lora_adapter_tensors(model)
        has_lora = any(name in trainable for name in adapter_tensors)
        if not has_lora:
            return

        # Components the user explicitly unfroze (train_projector, train_vision) must stay trainable.
        _NORM_FRAGMENTS = (".norm.", "norm.weight", "norm.bias",
                           ".ln_", "ln_f.weight", "ln_f.bias")
        _INTENTIONAL_COMPONENTS = (
            "multi_modal_projector", "mm_projector", "connector", "aligner",
            "vision_tower", "vision_model", "vision_encoder",
        )
        adapter_keys = set(adapter_tensors)
        # A reloaded PEFT adapter's modules_to_save norms are trainable on purpose.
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
            return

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
        lr = self.args.learning_rate
        warmup = self._resolve_warmup_steps(total_steps)
        requested_type = self.args.lr_scheduler_type
        requested_name = _canonical_mlx_scheduler_name(requested_type)
        sched_type = _normalize_mlx_scheduler_type(requested_type)

        sched_kwargs = _mlx_scheduler_kwargs(self.args)
        _validate_mlx_scheduler_kwargs(sched_type, sched_kwargs)

        def knob(hf_name, attr_name, default):
            """lr_scheduler_kwargs wins, then the MLX attribute, then HF's default."""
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

        # As in HF get_wsd_schedule, never clamp the windows to max_steps.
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

        # Must follow the Adafactor to AdamW fallback so that AdamW gets betas/eps.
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
            # MLX defaults bias_correction to False, which makes early warmup updates much larger than HF's.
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
            # HF Trainer passes no eps, so use torch's 1e-10, not MLX's 1e-8.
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
        """Decoupled decay as in HF's param_groups; the optimizers using it are built with weight_decay=0.0."""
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
        """MLX Adafactor treats ndim >= 2 as factored, which is correct only for 2-D."""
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
        """No-op without a callback handler, so evaluation never depends on the callback bridge."""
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
                pass

    def _evaluate_batch_totals(self, eval_batches, loss_fn, is_vlm=False):
        """Returns (all_losses, ntokens, stats); stats is None unless the loss reports per-batch metric sums."""
        compaction = getattr(loss_fn, "_unsloth_cce_compaction", False)
        compact_batches = (
            compaction and not is_vlm
            and isinstance(eval_batches, _FINITE_BATCH_PLAN_TYPES)
        )
        # Evaluation runs eager, so compacted VLM shapes cost no compiled variants.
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
            stats = _empty_preference_stats(loss_fn)
        elif getattr(loss_fn, "_unsloth_token_accuracy", False):
            score_kwargs = {"return_correct": True}
            stats = mx.zeros((1,))
        else:
            stats = None
        # A stop must abort before the first pull: an unsized source's next row can block.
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
                # Interrupts included: every rank must reach the eval status collective below or the survivors hang.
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
                    eval_sampler = getattr(self, "_distillation_eval_sampler", None)
                    if eval_sampler is not None and not is_vlm:
                        batch_data = eval_sampler(batch_data, self._global_step * 1_000_003 + batch_index)[0]
                    if is_vlm:
                        scored = loss_fn(self.model, batch_data, **score_kwargs)
                    else:
                        scored = loss_fn(self.model, *batch_data, **score_kwargs)
                    loss, ntoks = scored[0], scored[1]
                    # Zero-token eval batches make loss NaN; mask them so they do not poison the distributed all-sum.
                    all_losses += mx.where(ntoks > 0, loss * ntoks, 0.0)
                    ntokens += ntoks
                    if stats is None:
                        mx.eval(all_losses, ntokens)
                    else:
                        stats = _pool_stats(loss_fn, stats, scored[2])
                        mx.eval(all_losses, ntokens, stats)
                    # Inside this try so a callback failing on one rank aborts all ranks through the status collective.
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
        if getattr(self, "_mlx_response_mask_fn", None) is not None and not _rows_have_labels(eval_dataset):
            return _label_eval_rows(self, eval_dataset)[0]
        batch_factory = _create_text_batch_plan if args.use_cce else create_batches
        return batch_factory(
            **common,
            comm_group=self.distributed_world,
            distributed_pad_mode="empty",
        )

    def _evaluate(self, eval_batches, loss_fn, is_vlm=False):
        """Returns (avg_loss, perplexity); perplexity is None for a preference objective."""
        self.model.eval()
        # Restored on every path: a raise here would leave the model in eval mode for the rest of training, silently disabling dropout and NEFTune noise.
        try:
            metrics = {}
            metric_names = getattr(loss_fn, "_unsloth_preference_metrics", None)

            def _record(prefix, losses, weights, stats, batches=None):
                pop_metrics = getattr(batches, "pop_metrics", None)
                if pop_metrics is not None:
                    metrics.update(
                        (f"{prefix}{name}", value) for name, value in pop_metrics().items()
                    )
                if getattr(self, "_pop_distillation_metrics", None) is not None:
                    metrics.update({f"{prefix}{name}": value for name, value in self._pop_distillation_metrics("eval").items()})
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
                            all_stats = _pool_stats(loss_fn, all_stats, split_stats)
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
        samples = getattr(self, "_distillation_eval_completions", None)
        if samples and self.is_main_process:
            self._save_distillation_completions(self._global_step, list(samples), mode="eval")
            samples.clear()
        self._last_eval_metrics = metrics
        return avg_loss, metrics.get("eval_perplexity")

    @staticmethod
    def _bytes_to_gb(value):
        try:
            return float(value) / 1e9
        except Exception:
            return None

    def _configure_memory_limits(self):
        """A limit <= 0 in args skips that cap; memory_limit_gb <= 0 also skips the wired limit."""
        self._cache_floor = self._default_memory_limit = None
        if not mx.metal.is_available():
            return {}

        args = self.args
        if getattr(args, "disable_memory_limits", False):
            return {}

        info = mx.device_info(mx.gpu)
        recommended_gb = self._bytes_to_gb(
            info.get("max_recommended_working_set_size")
        )
        if recommended_gb is None or recommended_gb <= 0:
            return {}

        configured = {}
        # Prior values are restored after training; the cap is process-global.
        self._prior_metal_limits = {}

        # memory_limit_gb <= 0 disables the wired cap too, whose default is min(recommended, memory_limit).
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
        """Over its memory limit MLX waits for the GPU after every operation and keeps no freed buffer."""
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
            read_ngram_tables(self.model)
            return contextlib.nullcontext()
        return tables_on_disk(self.model, report, generates=self.preference_kind == "grpo")

    def _limit_buffer_cache(self):
        """Keep no more freed buffers than one step uses; MLX would otherwise keep them up to its memory limit."""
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
        """Register W&B / TensorBoard callbacks from report_to; log keys must match Unsloth worker.py."""
        raw = getattr(self.args, "report_to", "none")
        if not raw or raw == "none":
            return
        targets = raw if isinstance(raw, (list, tuple)) else [raw]
        targets = {str(t).lower() for t in targets}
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
                    name=_without_url_logins(run_name),
                    config={k: _without_url_logins(v) for k, v in _reporting_args(self.args).items()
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

        def _on_log(step, logs):
            reported = {f"train/{name}": value for name, value in logs.items() if name not in _STEP_LOG_KEYS
                        and isinstance(value, (int, float)) and not isinstance(value, bool)}
            if reported and wandb_run is not None:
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
        self._report_to_log = _on_log

    def _install_neftune(self):
        """NEFTune noise on input embeddings; __class__ reassignment keeps .weight for tied heads."""
        alpha = float(getattr(self.args, "neftune_noise_alpha", 0.0) or 0.0)
        # NaN slips past `alpha <= 0` and would poison every embedding.
        if not math.isfinite(alpha) or alpha <= 0:
            return
        if self._is_vlm or _is_vlm_model(self.model):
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
        # Dividing noise by the embedding scale matches transformers.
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

        # Keep the base class name: is_mlx_dora_module needs it, or embed_tokens DoRA is saved as LoRA.
        _NEFTuneEmbed.__name__ = _Base.__name__
        _NEFTuneEmbed.__qualname__ = getattr(_Base, "__qualname__", _Base.__name__)

        self._neftune_emb = emb
        self._neftune_base_cls = _Base
        emb.__class__ = _NEFTuneEmbed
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
                    # Cleanup errors must not mask an in-flight training error or diverge ranks.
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
        """Stop the producer sharing the tokenizer before a save; unless terminal, the caller must resume it."""
        orphan = getattr(self, "_mlx_prefetch_orphan", None)
        if orphan is not None:
            if orphan.orphan_alive():
                raise RuntimeError(
                    "Unsloth MLX: a prefetch producer is still blocked inside "
                    "its source and shares this trainer's tokenizer; refusing "
                    "to serialize concurrently. Wait for the thread to "
                    "terminate, then call save_model() again."
                )
            # close() drains the terminated orphan's queued device tensors before this save.
            orphan.close()
            self._mlx_prefetch_orphan = None
        control = getattr(self, "_mlx_prefetch_control", None)
        prefetcher = control.get("prefetcher") if control else None
        if prefetcher is None:
            return None
        if not terminal:
            prefetcher.quiesce()
            return prefetcher
        # Gate on close()'s return, not orphan_alive(): close() drains the queue only when clean.
        if not prefetcher.close():
            self._mlx_prefetch_orphan = prefetcher
            control["prefetcher"] = None
            raise RuntimeError(
                "Unsloth MLX: the prefetch producer is blocked inside its "
                "source and shares this trainer's tokenizer; refusing to "
                "serialize concurrently. Wait for the thread to terminate, "
                "then call save_model() again."
            )
        control["prefetcher"] = None
        return None

    def train(self, resume_from_checkpoint: str | bool | None = None):
        """Run the MLX training loop and return a dict of training metrics."""
        # Clear only an earlier run's stop, before any setup, so a cancel during this run's setup survives.
        if self._stop_request_generation() < getattr(self, "_run_generation", 0):
            self.stop_requested = False
        self._cache_limit = 0
        # Runs after the stop clear: this can block or raise, and running it first could leave a stale stop latched.
        self._close_active_batch_iterator()
        self._ensure_distributed()
        args = self.args
        if resume_from_checkpoint is True:
            step = _mlx_rank0_resolve_int(
                self.distributed_world, lambda: _last_checkpoint_step(args.output_dir), "finding the last checkpoint",
            )
            resume_from_checkpoint = _checkpoint_folder(args.output_dir, step)
        self._resume_from_checkpoint = resume_from_checkpoint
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
        _prev_qwen3_vision_cast = True
        _norm_snapshots = []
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
            _reference_model = (
                None if bool(getattr(args, "reference_free", False))
                else getattr(self, "ref_model", None)
            )
            _norm_snapshots = [
                (target, _snapshot_mlx_norm_parameters(target))
                for target in (model, _reference_model) if target is not None
            ]
            for target, _ in _norm_snapshots:
                _keep_norm_parameters_float32(target)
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
                self._compile_decision = self._training_compile_decision(model, policy=compile_policy, args=args)
                model._unsloth_compile_decision = self._compile_decision
                if args.compile_trace:
                    self._compile_trace = trace_compile_application(model, decision=self._compile_decision)
                    model._unsloth_compile_trace = self._compile_trace
                    model._unsloth_compile_explain = explain_compile_support(model, trace=self._compile_trace)
                if args.compile_auto_tune:
                    self._compile_auto_tune_applied = self._apply_compile_recommendations(
                        args, self._compile_decision
                    )
                    for setting, value, reason in self._compile_auto_tune_applied:
                        _main_print(
                            f"Unsloth: Auto-tuned {setting}={value!r} for MLX compile "
                            f"({reason})"
                        )

            # Runs after compile qualification and auto-tuning, before optimizer setup, so all ranks agree on the plan.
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
                    # Preparation stays collective-free so the status reduction below is the first collective on every rank.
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
                    # An interrupt on one rank must join the consensus below, or its peers block in a collective.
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
                # Strict cannot be guaranteed for an unsurveyable source; every operand is rank-invariant, so ranks agree.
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
                # Mixed planning and non-planning ranks would run mismatched collectives, so sync the mode first.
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
                # A should_raise decision must abort every rank, or a lone exit strands peers at the next collective.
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

            # Keeps routers, gather-sort and sparse block selection differentiable; also marks the process as training.
            acquire_mlx_training_patches()
            _training_patches_held = True
            # Routed by module tree, not model_type: qwen4_exp reuses the Qwen3.5 classes under its own name.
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
            # Qwen2/2.5/3-VL language towers share the fused MRoPE kernel, which has no VJP.
            if any(t in model_type for t in ("qwen3_vl", "qwen2_vl", "qwen2_5_vl")):
                from .loader import _disable_fused_mrope
                _unfused_mrope_modules += _disable_fused_mrope(model)

            # Report after arg auto-tuning, so the W&B config snapshot has the settings actually used.
            if self.is_main_process:
                self._setup_report_to_callbacks()
            with self._tables_on_disk(_main_print) as self._batch_rows:
                if self._default_memory_limit is not None:
                    _PEAK.mark()
                    self._lift_memory_limit(mx.get_active_memory())
                with whole_lora_sums():
                    return self._train_inner()
        finally:
            for target, originals in _norm_snapshots:
                try:
                    _restore_unchanged_mlx_norm_parameters(target, originals)
                except Exception:
                    pass
            while getattr(self, "_audio_merge_patched", None):
                remove_audio_merge_patch(self._audio_merge_patched.pop())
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
            self._report_to_log = None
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
            try:
                restore_mlx_norm_output_cast_state(_prev_norm_output_cast_state)
            except Exception:
                pass
            # A failed restore must not replace the exception that ended the run.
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
            # A stop request still latched from this run is stale; later requests belong to the next run.
            self._run_generation = getattr(self, "_run_generation", 0) + 1

    def _configure_padding_free(self, args, model, batches, loss_fn, is_vlm, world_size, main_print):
        refusal = padding_free_mixer_classes(model)[1] or _padding_free_path_refusal(
            args, batches, loss_fn, is_vlm, world_size, self.preference_kind, self._distillation_spec() is not None)
        said = getattr(self, "_padding_free_said", None)
        if said is None:
            said = self._padding_free_said = set()
        # A reused plan may still hold an earlier run's packing.
        if callable(getattr(batches, "configure_padding_free", None)):
            batches.configure_padding_free(False)
        asked = getattr(args, "padding_free", None)
        if asked is False:
            return loss_fn
        # NEFTune scales noise by row length, which the flat stream changes, so padding-free is not on by default with it.
        enabled = asked or (not is_vlm and refusal is None and os.environ.get("UNSLOTH_MLX_PADDING_FREE", "1") != "0"
                            and not float(getattr(args, "neftune_noise_alpha", 0.0) or 0.0))
        key = message = None
        if enabled and refusal is not None:
            if refusal not in said:
                # Every rank warns, so an error filter raises on all ranks and none hangs in a collective.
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

        # Config errors must raise before any model-derived loss selection, which falls back.
        use_cce = args.use_cce
        preference_kind = self.preference_kind
        if preference_kind:
            use_cce = False
        label_smoothing = 0.0 if preference_kind else _validate_label_smoothing(
            getattr(args, "label_smoothing_factor", 0.0), is_vlm,
        )
        _distill_spec = None if preference_kind else self._distillation_spec()
        sft_loss_type = "nll" if preference_kind else _resolve_sft_loss_type(
            args, fused=use_cce and label_smoothing == 0.0 and _distill_spec is None,
        )
        _teacher_policy = None
        _vlm_ignore_token_ids = None
        _gkd_on_policy = None

        if preference_kind:
            if getattr(args, "teacher_model_name_or_path", None):
                raise ValueError(
                    "Unsloth: teacher_model_name_or_path (GKD) cannot be combined "
                    "with a preference objective."
                )
            loss_fn = None
        elif _distill_spec is not None:
            import psutil as _psutil
            from .distill import make_gkd_on_policy_sampler, teacher_context
            _spec = _distill_spec
            _vision = {}
            if is_vlm:
                _vlm_ignore_token_ids = _get_vlm_ignore_token_ids(
                    processor=self._resolve_vlm_processor(), config=getattr(model, "_config", {}))
                _vision["vision_labels"] = (
                    _vlm_ignore_token_ids, args.assistant_token_id if args.train_on_completions else 0)
            _teacher, _teacher_policy, _teacher_vocab, _teacher_label = self._resolve_distillation_teacher(model)
            self._keep_one_modality(_teacher)
            if self._distillation_disables_dropout():
                self._preference_run_context = PreferenceRunContext(model)
            if (is_vlm or self._image_prompts is not None) and _teacher is not None:
                if is_vlm:
                    from .distill import check_vision_teacher

                    check_vision_teacher(model, _teacher)
                self._correct_audio_merge(_teacher)
            _gkd_batch_size = args.per_device_train_batch_size
            if self.eval_dataset is not None:
                _gkd_batch_size = max(
                    _gkd_batch_size,
                    getattr(args, "per_device_eval_batch_size", None) or 0,
                )
            # Allocated later: gradients (two live under accumulation) + two fp32 Adam moments.
            _accumulating = args.gradient_accumulation_steps > 1
            _trainable_bytes = sum(
                p.size * (p.itemsize + (4 if p.dtype == mx.float16 else p.itemsize) * _accumulating + 8)
                for _, p in tree_flatten(model.trainable_parameters())
            )
            loss_fn = self._build_distillation_loss(
                _teacher, _spec,
                vocab_size = _teacher_vocab,
                batch_size = _gkd_batch_size,
                resident_bytes = mx.get_active_memory() + _trainable_bytes,
                system_bytes = _psutil.virtual_memory().total,
                student_model = model,
                teacher_policy = _teacher_policy,
                **_vision,
            )
            use_cce = False
            _vllm_params = self._distillation_vllm_params(model) if _spec.lmbda else None
            _sampler = _eval_sampler = None
            if _spec.lmbda or _spec.seq_kd:
                _sampler = make_gkd_on_policy_sampler(
                    model, self.tokenizer, _spec, rollout_context=_training_patches_paused,
                    teacher_of=teacher_context(_teacher, _teacher_policy), vllm_params=_vllm_params, tools=self._tool_loop,
                    vision=self._image_prompts,
                )
            if self._distillation_samples_at_eval():  # TRL generates the eval completions too
                _eval_sampler = make_gkd_on_policy_sampler(
                    model, self.tokenizer, _spec._replace(lmbda=1.0, seq_kd=False, seed=_spec.seed + 1),
                    rollout_context=_training_patches_paused, vllm_params=_vllm_params, tools=self._tool_loop,
                    vision=self._image_prompts,
                )
            _gkd_on_policy = self._distillation_batch_hook(_sampler, _teacher)
            self._distillation_eval_sampler = self._distillation_batch_hook(_eval_sampler, _teacher, mode="eval")
            if _gkd_on_policy is not None and (distributed_world_size > 1 or args.packing):
                raise ValueError(
                    "Unsloth: GKD's sampled completions (lmbda > 0 or seq_kd) and per-row teacher prompts need each "
                    "row's own prompt, which MLX supports for single-process training without packing."
                )
            selection = f", over the teacher's top {_spec.candidate_k} tokens" if _spec.candidate_k and int(_spec.candidate_k) < _teacher_vocab else ""
            mode = (
                f"with on-policy student samples on {_spec.lmbda:.0%} of steps (up to {_spec.sampling.max_tokens} new tokens), teacher"
                if _spec.lmbda else "off-policy distillation from"
            )
            _main_print(
                f"Unsloth: GKD {mode} {_teacher_label}{' (sequence-level KD on the other steps)' if _spec.seq_kd else ''} "
                f"(beta={_spec.beta}, temperature={_spec.loss_temperature}{selection})."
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
                    # The factory already printed the specific reason.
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

        previous_orphan = getattr(self, "_mlx_prefetch_orphan", None)
        if previous_orphan is not None:
            if previous_orphan.orphan_alive():
                raise RuntimeError(
                    "Unsloth MLX: a previous prefetch producer is still "
                    "blocked inside its source and shares this trainer's "
                    "preprocessing objects. Wait for that thread to terminate "
                    "before training with this trainer again."
                )
            # close() drains the queued batches of the terminated orphan.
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
            # This validated load also serves the scalar restoration later.
            _early_resume = self._validate_distributed_resume_checkpoint(
                self._resume_from_checkpoint
            )
            if _early_resume:
                # Check completeness first, or a missing trainer_state.json raises a raw FileNotFoundError in this early read.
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
            # Prebuilt batches keep their epoch metadata.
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
                # _resolve_training_steps rejects streaming, so declared-length streams are resolved here.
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
        _prefetch_active = bool(
            getattr(self, "_mlx_prefetch_control", None)
            and self._mlx_prefetch_control.get("eligible")
        )
        self._active_batch_iter = batch_iter
        grad_accum = args.gradient_accumulation_steps
        # Micro-batch horizon for epoch-stop skips; ceiled like HF, since truncating can drop the budget to zero.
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
            # Without this horizon a skipped epoch tail is made up from the next pass; unsized streams stay None.
            _stream_epoch_batches = int(
                getattr(self, "_streaming_epoch_batch_count", 0) or 0
            )
            if _stream_epoch_batches > 0:
                _epoch_stop_total_microbatches = (
                    _stream_epoch_batches
                    * math.ceil(float(args.num_train_epochs))
                )
        # The epoch's last micro-batch forces an optimizer step, as in HF; None when the epoch length is not exact.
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

        # Patched for the whole run: audio may first appear in a later row.
        if (self._is_vlm or self._image_prompts is not None) and self._correct_audio_merge(self.model):
            print(
                "Unsloth: corrected this model's audio merge for training "
                "(its own merge misplaces padded rows)."
            )
        if _is_vlm_model(self.model):
            frozen_audio = freeze_audio_modules(self.model)
            if frozen_audio:
                print(
                    "Unsloth: audio modules kept frozen during training "
                    f"({', '.join(frozen_audio)})."
                )

        optimizer = self._build_optimizer(total_steps)

        # Reset before resume: a stale early-stop flag would end a second train() at step 0.
        self._reset_run_state()

        _resume_step = 0
        _resume_loss_scale = None
        _reference = None
        # The adapter-off GRPO teacher must see the base before a checkpoint hydrates the model.
        _grpo_teacher = self._grpo_teacher_scorer(model) if preference_kind == "grpo" else None
        _sync_reference = self._syncs_reference(args)
        _sync_every = int(args.ref_model_sync_steps) if _sync_reference else 0
        _sync_alpha = float(args.ref_model_mixup_alpha) if _sync_reference else 0.0
        ts = {}
        adaptive = None
        _resume_from = getattr(self, "_resume_from_checkpoint", None)
        _resume_from = self._validate_distributed_resume_checkpoint(_resume_from)
        if _resume_from:
            # A missing file otherwise surfaces as an mx.load RuntimeError that the handler below does not catch.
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
                    if _reference[0].paths:
                        _reference[0].load(_resume_from)

                # strict=False: the file holds only adapter weights, so base weights stay untouched.
                _warn_resume_adapter_mismatch(
                    model, f"{_resume_from}/adapters.safetensors",
                )
                model.load_weights(
                    f"{_resume_from}/adapters.safetensors", strict=False,
                )
                load_optimizer_state(optimizer, _resume_from)
                if _reference is not None:
                    self._keep_reference_start(*_reference)
                _resume_step = int(ts.get("global_step", 0))
                _resume_loss_scale = ts.get("loss_scale")
                # A no-op resume never runs the loop body, so seed the reached step here.
                self._global_step = _resume_step
                self._train_loss_history = list(ts.get("train_loss_history", []))
                # Older checkpoints have the loss history but no token weights, so they use the legacy mean.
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
                # Token-budget stopping callbacks must resume from the accumulated count.
                self._resume_num_input_tokens_seen = int(
                    ts.get("num_input_tokens_seen", 0) or 0
                )
                # HF's NotebookProgressCallback calls int(state.epoch), which fails on None after a no-op resume.
                _ckpt_epoch = ts.get("epoch", None)
                self._resume_epoch = (
                    None if _ckpt_epoch is None else float(_ckpt_epoch)
                )
                # Applied after _init_callback_state, which rebuilds self.state.
                self._resume_stateful_callbacks = ts.get(
                    "stateful_callbacks", None
                ) or {}
                self._resume_log_history = list(ts.get("log_history", None) or [])
                # best/ lives in output_dir, not the checkpoint; without its weights the best state is unusable.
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
                # TrainerState.best_metric can be set while the trainer's own is null; restore it after the reset above.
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
                objective = grpo_objective(
                    args, rollout_logps_as_old=batches.rollout_old,
                    importance_sampling=bool(args.vllm_importance_sampling_correction) and batches.sampler_logps,
                    score_centering=batches.sampler_head, truncated_support=batches.truncated_support,
                )
                if _reference is None:
                    _reference = self._build_reference(model, resume_provenance=None)
                reference_policy, provenance = _reference
                self._preference_reference_provenance = {**provenance, "objective": "grpo"}
                _sampling_reference = reference_policy
                _returns_step_logps = batches.needs_step_logps
                if objective.use_adaptive_entropy:
                    adaptive = AdaptiveEntropy(**ts.get("grpo_entropy", {"coefficient": objective.entropy_coef}))
                    batches.entropy_bonus = adaptive.bonus(args)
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
        ) + ([] if _teacher_policy is None else [_teacher_policy.state])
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
        # Not across ranks: each would find its own scale.
        _fit_loss_scale = (
            _loss_scaler is not None and not _resume_loss_scale and distributed_world_size <= 1
            and not getattr(loss_fn, "_unsloth_skip_empty_update", False)
        )
        if _loss_scaler is not None and _computes_fp16:
            self._loss_scaled_token = _MLX_LOSS_SCALED_TRAINING.set(True)
        _extra_compile_state = [*_reference_compile_state, *([_loss_scaler.state] if _loss_scaler else [])]

        self.callback_handler.optimizer = optimizer
        self.callback_handler.lr_scheduler = getattr(self, "_lr_schedule", None)
        self.callback_handler.processing_class = self.processor or self.tokenizer
        self._ensure_callback_args_compat()
        self._init_callback_state(total_steps, _resume_step, batches)
        # _init_callback_state rebuilds self.state, so callback states must be restored after it.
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
                loss_metrics=loss_fn._unsloth_preference_metrics,
                distillation=self._grpo_distillation(batches, _grpo_teacher),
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

        # Rescale the update, not the gradient: AdamW, Lion and Adafactor are invariant to gradient scale.
        _cpt_full_keys = getattr(
            model, "_unsloth_cpt_full_module_weight_keys", None) or set()

        def _scoped_step_ratio(name):
            # mlx-lm may wrap the LoRA halves in nn.Linear children, giving `lora_b.weight`.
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

        _scoped_ratios = {}
        if _scoped_lr_requested:
            for name, _value in tree_flatten(model.trainable_parameters()):
                r = _scoped_step_ratio(name)
                # A ratio of 1.0 is a no-op; skipping it avoids large snapshots.
                if r is not None and r != 1.0:
                    _scoped_ratios[name] = r
        _needs_step_rescale = bool(_scoped_ratios)

        def _snapshot_scoped_params():
            """Capture before decoupled decay, so the rescale scales the decay too."""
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
        # Must stay a Python constant: a runtime condition would add a compile trace signature.
        _report_grad_norm = bool(getattr(args, "report_grad_norm", False))
        _compute_report_norm = _report_grad_norm and max_grad_norm <= 0
        state = [
            live_state(model), optimizer.state, mx.random.state,
            *_extra_compile_state,
        ]
        _layer_prefix = _layer_path_prefix(model)
        # State created lazily inside the first compiled step raises its peak memory; init keeps resumed entries.
        try:
            optimizer.init(model.trainable_parameters())
            mx.eval(optimizer.state)
        except Exception:
            pass
        state[1] = optimizer.state
        # Unclipped updates only: clip_grad_norm can spike peak memory on bf16 VLM runs.
        _direct_single_step_update = (
            grad_accum == 1 and
            distributed_world_size <= 1 and
            not _needs_step_rescale and
            max_grad_norm <= 0 and
            not _clip_grad_value and
            not _clip_grad_leaf_norm
        )

        def _run_step(step, do_update, state, compile_state_before):
            nonlocal _fit_loss_scale
            if not _fit_loss_scale:
                return step()

            def evaluate(out):
                compile_state_before.clear()  # it would keep the old weights and optimizer state alive
                if _layer_prefix is not None:
                    _async_eval_by_layer(model.trainable_parameters() if out[3] is None else out[3][0], _layer_prefix)
                mx.eval(state, [v for _, v in tree_flatten(out) if isinstance(v, mx.array)])

            out, _fit_loss_scale = _loss_scaler.fit(step, do_update, evaluate)
            return out

        _has_fp16_leaves = any(p.dtype == mx.float16 for _, p in tree_flatten(model.trainable_parameters()))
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
            # Read per update: a forward may widen a leaf (Gemma 3n AltUp), and narrowing it drops updates.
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
            """Pass the leaf grad's dtype: an fp32 scale would promote bf16/fp16 grads, and then params and moments."""
            scale = mx.array(1.0, dtype=mx.float32) / safe_toks_f
            # Scoped ratios are not applied here: update-normalizing optimizers nearly cancel gradient scaling.
            if clip_scale is not None:
                scale = scale * clip_scale
            if dtype is not None and scale.dtype != dtype:
                scale = scale.astype(dtype)
            return scale

        # Gate inside the donated update; snapshot if a scoped rescale follows or the optimizer is unwrapped.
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
            # A forward can widen a parameter, so check its current dtype before casting back.
            fp16_names = {name for name, p in tree_flatten(model.trainable_parameters())
                          if p.dtype == mx.float16} if _has_fp16_leaves else ()
            for name, value in flat_grad:
                scaled = value * _grad_leaf_scale(
                    name, safe_toks_f, None, value.dtype
                )
                if name in fp16_names:
                    scaled = scaled.astype(mx.float16)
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
            # Coupled (SGD) decay joins the post-clip grad to feed momentum; decoupled decay shrinks params directly.
            final_grad = self._apply_coupled_weight_decay(model, final_grad)
            self._apply_manual_weight_decay(model, optimizer, final_grad)
            optimizer.update(model, final_grad)
            if _scoped_snap:
                _rescale_scoped_params(_scoped_snap)
            _loss_scale_commit(_ls_snap)
            _restore_trainable_storage_dtypes(_storage_dtypes)
            return grad_norm

        def _apply_update_direct(grad, toks_f):
            """With grad_accum == 1 raw grads are already the per-token average; a token round-trip only spikes memory."""
            grad_norm = None
            _ls_finite = _loss_scale_finite(grad)
            if max_grad_norm > 0:
                grad, grad_norm = _clip_grad_norm_fp32(grad, max_norm=max_grad_norm)
            elif _compute_report_norm:
                # Emulate the accumulated path's token round-trip for the norm only; reporting must not change the update.
                safe_toks_f = mx.maximum(toks_f, mx.array(1.0, dtype=mx.float32))
                inv_toks = mx.array(1.0, dtype=mx.float32) / safe_toks_f
                def _rounded_for_norm(g):
                    if g.dtype == mx.float16:
                        # fp16 cannot represent token counts >= 65520, so weight fp16 leaves in fp32.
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
            # Trace only trainable parameters: a traced array argument makes frozen vision towers skip mx.compile caches.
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

        def _token_weighted(g, toks_f):
            # fp16 holds neither a token count >= 65520 nor a grad x count past 65504: carry fp16 leaves in fp32.
            return g.astype(mx.float32) * toks_f if g.dtype == mx.float16 else g * toks_f.astype(g.dtype)

        def _accumulate_weighted_grad(grad, toks_f, prev_state):
            if prev_state is not None:
                prev_grad, prev_toks = prev_state
                # Accumulated grads are state: stop_gradient keeps CCE-style VJPs from corrupting the bf16 accumulation graph.
                prev_grad = tree_map(mx.stop_gradient, prev_grad)
                prev_toks = mx.stop_gradient(prev_toks)
                grad = tree_map(lambda g, p: p + _token_weighted(g, toks_f), grad, prev_grad)
                toks_f = toks_f + prev_toks
            else:
                grad = tree_map(lambda g: _token_weighted(g, toks_f), grad)
            return grad, toks_f

        def _scored(batch_data):
            if isinstance(batch_data, SubBatches):
                return _weighted(*_sub_batches_scored(_loss_and_grad, batch_data))
            scored, grad = _loss_and_grad(batch_data)
            stats = scored[2] if len(scored) > 2 else None
            return _weighted(scored[0], scored[1], stats, grad)

        def _weighted(loss, toks, stats, grad):
            return _micro_batch_weighted(loss_fn, loss, toks, stats, grad)

        def _local_grad_step(batch_data, prev_state):
            """Local loss/grad accumulation step, safe to compile under DDP."""
            lvalue, toks, stats, grad = _scored(batch_data)
            toks_f = toks.astype(mx.float32)
            grad, toks_f = _accumulate_weighted_grad(grad, toks_f, prev_state)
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

            if do_update and getattr(loss_fn, "_unsloth_skip_empty_update", False):
                total = toks if prev_state is None else toks + prev_state[1]
                if not total.item():
                    warnings.warn("Unsloth: an empty AsyncDistillation step counts toward max_steps without updating the model.", stacklevel=2)
                    return lvalue, toks, stats, None, None
                _fire("on_pre_optimizer_step")
                self._distributed_should_stop()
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
                weigh = (lambda g: g) if do_update and _direct_single_step_update else (lambda g: _token_weighted(g, toks))
                grad = tree_map(lambda p: weigh(mx.zeros_like(p)), model.trainable_parameters())
                toks_f = toks.astype(mx.float32)
            else:
                grad, toks_f = prev_state[0], prev_state[1] + 1
            loss, stats = mx.array(0.0, dtype=mx.float32), _empty_preference_stats(loss_fn, stats)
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
                _compile_decision = self._training_compile_decision(
                    model, policy=compile_policy, args=args, use_cce=bool(use_cce),
                )
            model._unsloth_compile_decision = _compile_decision
            if getattr(args, "compile_trace", True):
                self._compile_trace = trace_compile_application(model, decision=_compile_decision)
                model._unsloth_compile_trace = self._compile_trace
                model._unsloth_compile_explain = explain_compile_support(model, trace=self._compile_trace)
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
            # Lazy optimizer state would give one signature two cache entries; init keeps resumed state.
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

        # ml-explore/mlx#4991; only the env variable opts out: an in-process 0 cannot be told from unset.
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
                    _compiled_local_grad_step = reads_batch_rows(model, _recomputing(compile_step(
                        _local_grad_step,
                        model,
                        inputs=_compile_state,
                        outputs=_compile_state,
                    ), _compile_state))
                except BaseException as e:
                    # An interrupt must abort through the consensus, not silently downgrade the run to eager.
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
                    step_fn = reads_batch_rows(model, _recomputing(compile_step(step_fn, model, inputs=state, outputs=state), state))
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
        # (split_name, prompt_text, prompt_token_ids), filled by the plan builder's own pass over the eval dataset.
        _generation_source = []

        _samples_prompts = bool(getattr(args, "generate_during_eval", False))
        _generation_budget = {}

        def _format_preference_split(split_name, split):
            """Call formatting_func once per row: it may vary between calls or consume its input."""
            if _samples_prompts:
                _generation_budget[split_name] = [
                    0, int(args.num_generation_prompts),
                ]
            # The plan builder iterates to exhaustion, so hold the split to its declared length.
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

        def _capture_generation_prompt(split_name, prompt_text, media=None):
            """Keep the scorer's rendered prompt, not the row: templates may carry state and iterables may reuse rows."""
            budget = _generation_budget.get(split_name)
            if budget is None or budget[0] >= budget[1]:
                return
            budget[0] += 1
            if media is not None:
                ids = tuple(int(i) for i in media["input_ids"][0])
                if len(ids) >= args.max_seq_length:
                    budget[0] -= 1
                    return
                _generation_source.append((split_name, prompt_text, ids, _generation_media(media)))
                return
            try:
                encoded = encode_generation_prompt_text(
                    _get_processor_tokenizer(self._resolve_vlm_processor()) if is_vlm else self.tokenizer, prompt_text,
                    max_seq_length=args.max_seq_length,
                    max_new_tokens=args.generation_max_tokens,
                )
            except ValueError:
                # An empty recovery still trains, so free the slot, do not fail.
                budget[0] -= 1
                return
            _generation_source.append((split_name, *encoded, None))
        text_completion_only_loss = _text_completion_only_loss_arg(args)
        text_assistant_only_loss = _text_assistant_only_loss_arg(args, self._distillation_spec())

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
            """Every rank must enter this together: batch creation is collective."""
            nonlocal eval_batches
            if eval_batches is not None or self.eval_dataset is None:
                return eval_batches
            eval_batch_size = (
                getattr(args, "per_device_eval_batch_size", None)
                or args.per_device_train_batch_size
            )
            _labeled_eval = self._labeled_eval_batches()
            if _labeled_eval is not None:
                eval_batches = _labeled_eval
            else:
                _eval_draws = []

                def _create_eval_batches(eval_dataset, _split_name=None):
                    if self.preference_kind == "grpo":
                        plan = create_grpo_eval_plan(
                            eval_dataset, self.tokenizer,
                            num_generations=args.num_generations_eval or args.num_generations, batch_size=eval_batch_size,
                            max_seq_length=args.max_seq_length, scale_rewards=args.scale_rewards,
                            mask_truncated_completions=args.mask_truncated_completions,
                            with_reference=self._uses_reference(args),
                            max_prompt_length=args.max_prompt_length, seed=args.seed,
                            chat_template_kwargs=args.chat_template_kwargs,
                            **self._grpo_vision_options(),
                            **(getattr(self, "_grpo_rollout_settings", None)
                               or self._grpo_rollout_options(args, objective.score_centering, objective.truncated_support)),
                            token_advantages=bool(grpo_distillation_coef(args)),
                        )
                        plan.bind(
                            model, self.reward_funcs, trainer_state=self.state,
                            reward_weights=args.reward_weights,
                            reference_policy=_sampling_reference,
                            rollout_context=_training_patches_paused,
                            keep_completions=bool(args.log_completions),
                            scorer=loss_fn._unsloth_grpo_scorer,
                            vllm_params=self._grpo_vllm_params(plan),
                            loss_metrics=loss_fn._unsloth_preference_metrics,
                            distillation=self._grpo_distillation(plan, _grpo_teacher),
                        )
                        return plan
                    prompt_sink = (
                        (lambda text, media=None, _n=_split_name: _capture_generation_prompt(_n, text, media))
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
                            preserve_dataset_order=True,
                            images_from=(eval_dataset, self.formatting_func),
                            **self._preference_vision_options(),
                        )
                    if self.preference_kind:
                        # grad_accum=1 leaves each batch's normalizers describing only itself.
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
                        _vlm_mask_fn = self._vision_mask_fn()
                        return create_vlm_eval_batches(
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
                            draws=_eval_draws,
                        )
                    return self._create_text_eval_batches(
                        eval_dataset,
                        eval_batch_size,
                        text_completion_only_loss,
                        text_assistant_only_loss,
                    )

                def _create_every_eval_split():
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
            """Dispatch on every rank, as HF does; any failure or interrupt goes through consensus so peers do not hang."""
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
            self._sync_callback_stop()
            return self._distributed_should_stop()

        def _sync_epoch_stop():
            """OR-reduce should_epoch_stop so every rank skips the same micro-batches."""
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
        input_token_mode = getattr(args, "include_num_input_tokens_seen", False)
        # GRPO counts its prompt and completion tokens as it generates, as TRL does.
        track_input_tokens = input_token_mode not in ("no", False) and preference_kind != "grpo"
        input_token_pad_id = getattr(
            self.processor or self.tokenizer, "pad_token_id", None,
        ) if track_input_tokens else None
        start_time = time.perf_counter()
        # Pending counters hold micro-batches not yet applied to the model; as in HF, logs exclude them.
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
        # Wall clock of the pending window; charging it to a forced log would understate tokens/s.
        pending_time = 0
        grad_accum_state = None
        accum_progress = 0
        batches_per_epoch = self._callback_batches_per_epoch(batches)
        # Streaming epoch runs have a known length; without it epoch events never fire and state.epoch stays None.
        if batches is None and batch_iter is not None and not batches_per_epoch:
            batches_per_epoch = int(
                getattr(self, "_streaming_epoch_batch_count", 0) or 0
            ) or None
        # HF runs a length-less stream as one epoch of max_steps * grad_accum; WandbCallback.on_save needs state.epoch.
        stream_epoch_microbatches = None
        if not batches_per_epoch and batch_iter is not None:
            _stream_max_steps = int(getattr(args, "max_steps", 0) or 0)
            if _stream_max_steps > 0:
                stream_epoch_microbatches = _stream_max_steps * grad_accum
        # Separate from batches_per_epoch: an epoch stop on a length-less stream would drain an unreplayable producer.
        epoch_event_microbatches = batches_per_epoch or stream_epoch_microbatches

        def _run_callback_epoch_begin(epoch_value):
            self.state.epoch = epoch_value
            # HF resets should_epoch_stop here so a stop from a prior epoch does not leak into this one.
            self.control.should_epoch_stop = False
            _fire("on_epoch_begin")
            _sync_stop()

        def _maybe_callback_epoch_begin(microstep):
            if (not epoch_event_microbatches
                    or (microstep - 1) % epoch_event_microbatches != 0):
                return False
            _run_callback_epoch_begin(
                (microstep - 1) / epoch_event_microbatches
            )
            return True

        def _maybe_callback_epoch_end(microstep, current_step, grad_norm):
            if (not epoch_event_microbatches
                    or microstep % epoch_event_microbatches != 0):
                return
            self.state.epoch = microstep / epoch_event_microbatches
            # The "epoch" strategy cadence sets the same flags as HF's flow, so it is a no-op alongside DefaultFlowCallback.
            self._request_epoch_cadence_actions()
            _fire("on_epoch_end")
            # Callbacks may request actions on a subset of ranks; sync before the collective actions.
            self._distributed_sync_control_actions()
            if self.control.should_log or self.control.should_evaluate or self.control.should_save:
                _run_callback_control_actions(current_step, grad_norm)
            _sync_stop()

        def _run_training_log(current_step, grad_norm):
            """All-reduces the totals: call it on every rank."""
            nonlocal losses, n_tokens, supervised_tokens, steps, train_time, trained_tokens
            nonlocal metric_stats
            # A callback can force a log with nothing accumulated: .item() on the plain int counters would then raise.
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
            # metric_losses is sum(loss * tokens), so these totals give the exact global mean.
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
            pop_distillation_metrics = getattr(self, "_pop_distillation_metrics", None)
            if pop_distillation_metrics is not None:
                logs.update(pop_distillation_metrics("train"))
            if isinstance(batches, GRPOBatchPlan):
                if adaptive is not None:
                    logs["entropy_coef"] = adaptive.coefficient
                if is_main_process:
                    batches.warn_rollout_mismatch(logs)
                logs.update(batches.pop_metrics())
                if args.log_completions and batches.completions is not None:
                    _main_print(format_completions(
                        batches.completions, current_step, args.num_completions_to_print,
                    ))
            elif getattr(self, "_distillation_completions", None):
                completions = list(self._distillation_completions)
                _main_print("\n".join([f"Step {current_step}", "Prompt | Completion", *(
                    f"{prompt!r} | {completion!r}" for prompt, completion in completions[:args.num_completions_to_print]
                )]))
                if is_main_process:
                    self._save_distillation_completions(current_step, completions)
            # HF's Trainer.log stamps the epoch onto every payload.
            if self.state.epoch is not None:
                logs["epoch"] = self.state.epoch
            if is_main_process and getattr(self, "_report_to_log", None) is not None:
                self._report_to_log(current_step, logs)
            self.control.should_log = False
            # Every rank appends: on_log fires on all ranks and callbacks must see the entry.
            record = dict(logs)
            record["step"] = self.state.global_step
            self.state.log_history.append(record)
            _fire("on_log", logs=logs)
            # on_log may request an eval or save on some ranks only, which would hang the collectives.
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
                processor = self._resolve_vlm_processor() if is_vlm else self.tokenizer
                labels = [row[0] for row in _generation_source]
                prompts = [row[1] for row in _generation_source]
                requests = [
                    GenerationRequest(prompt_token_ids=ids, vision_inputs=inputs,
                                      max_tokens=None if inputs is None else min(args.generation_max_tokens, args.max_seq_length - len(ids)))
                    for _, _, ids, inputs in _generation_source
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
                    """Decode on every rank or on none: a rank that unwinds alone strands its peers at the next collective."""
                    result = None
                    local_error = None
                    try:
                        result = generate_batch(
                            decode_model, processor, requests,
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
                        # Publishing the policy half alone would hide the reference failure.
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
            current_eval_batches = _prepare_eval_batches()
            if not current_eval_batches:
                self.control.should_evaluate = False
                return False
            if adaptive is not None:
                plans = current_eval_batches.values() if isinstance(current_eval_batches, dict) else (current_eval_batches,)
                for plan in plans:
                    plan.entropy_bonus = batches.entropy_bonus
            # The prefetch producer shares the tokenizer/processor this eval pass re-enters.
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
            # An external cancel makes _evaluate_batch_totals skip batches, so eval_loss is bogus; hide it from callbacks.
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
                    # A diagnostic must not take the run down or discard the evaluation logged below.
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
            # Rebound rather than mutated so the checkpoint's eval_metrics payload stays as evaluated.
            if self.state.epoch is not None:
                metrics = {**metrics, "epoch": self.state.epoch}
            record = dict(metrics)
            record["step"] = self.state.global_step
            self.state.log_history.append(record)
            _fire("on_log", logs=dict(metrics))
            # Clear after on_log, like HF: an on_log callback re-requesting eval would otherwise evaluate twice.
            self.control.should_evaluate = False
            _fire("on_evaluate", metrics=metrics)
            # Callbacks may request actions on some ranks only, which would strand the rest in collectives.
            self._distributed_sync_control_actions()
            improved = self._update_callback_best_metric(metrics)
            # HF assigns rather than ORs for "best": a non-improving eval also clears a save requested elsewhere.
            if self._best_save_strategy_enabled():
                self.control.should_save = improved
            # Syncs external cancels only; latching a callback stop here would skip best tracking for this eval.
            self._distributed_should_stop()
            return True

        def _run_best_tracking(current_step):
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
                # Bookkeeping runs on every rank to keep early stopping in lockstep; only rank 0 writes.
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

        def _npr_state():
            return batches.npr_state() if isinstance(batches, GRPOBatchPlan) else None

        def _finished_step():
            """State at the last finished update; a stop mid-window reverts to it."""
            return _mlx_rng_array(), _npr_state(), {
                "epoch": self.state.epoch, "num_input_tokens_seen": int(self.state.num_input_tokens_seen),
            }

        def _run_checkpoint(current_step):
            # Fold the unlogged window into the written totals only, so _run_training_log does not double count.
            ckpt_loss_sum = float(self._train_loss_token_sum)
            ckpt_loss_total = int(self._train_loss_token_total)
            ckpt_committed_steps = steps
            if ckpt_committed_steps > 0:
                _ckpt_losses = self._distributed_all_sum(losses, stream=mx.cpu)
                _ckpt_tokens = self._distributed_all_sum(n_tokens, stream=mx.cpu)
                mx.eval(_ckpt_losses, _ckpt_tokens)
                ckpt_loss_sum += float(_ckpt_losses.item())
                ckpt_loss_total += int(_ckpt_tokens.item())
            rng_keys = self._distributed_rng_keys()
            checkpoint_error = None
            checkpoint_written = False
            # The on_save guard below reads this on every rank, but only rank 0 assigns it.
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
                        # Best-effort: the adapter save already succeeded, so a resume-state failure is only logged.
                        try:
                            save_optimizer_state(optimizer, ckpt_dir)
                            if getattr(_sampling_reference, "paths", ()):
                                _sampling_reference.save(ckpt_dir)
                            save_trainer_state(
                                self._resume_state(rng_keys, ckpt_loss_sum, ckpt_loss_total, _npr_state(), adaptive),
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
            # Only a complete checkpoint is advertised; broadcast the outcome so all ranks enter _fire together.
            checkpoint_written_any = self._distributed_status_mask(
                1 if (is_main_process and checkpoint_written and checkpoint_complete)
                else 0
            ) > 0
            if checkpoint_written_any:
                # HF records the best checkpoint's path on every save, so on_save and on_train_end callbacks can find it.
                _best_step = self.state.best_global_step
                if _best_step:
                    _best_dir = f"{args.output_dir}/checkpoint-{int(_best_step)}"
                    self.state.best_model_checkpoint = (
                        _best_dir if os.path.isdir(_best_dir) else None
                    )
                _fire("on_save")

        def _run_callback_control_actions(current_step, grad_norm):
            """Callers must sync the control flags across ranks first: these paths run collectives."""
            if self.control.should_log:
                _run_training_log(current_step, grad_norm)
            if self.control.should_evaluate:
                if _run_eval(current_step):
                    _run_best_tracking(current_step)
            if self.control.should_save:
                _run_checkpoint(current_step)

        # Once an epoch's tail forces a step, global_step no longer maps flatly onto micro-batches.
        _resume_microstep = _mlx_resume_microstep(
            _resume_step, _epoch_flush_microbatches, grad_accum,
        )
        batch_idx = _resume_microstep

        # The stream is deterministic for a seed, so consuming the skipped batches restores the data order.
        if _resume_step > 0 and batch_iter is not None and not _prefetch_active:
            for _ in range(_resume_microstep):
                fast_forward_error = None
                try:
                    self._skip_batch(batch_iter)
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

        # Replay skipped preprocessing so stochastic augmentation matches an uninterrupted run.
        if _resume_step > 0 and batch_iter is None and isinstance(
            batches, FiniteVLMBatchPlan,
        ):
            fast_forward_error = None
            try:
                # A flat step * grad_accum product would over-advance once an epoch's tail has forced a step.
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

        self._restore_rng_key(ts.get("mlx_rng_keys"))
        _last_step = _finished_step()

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
            """Caller must have confirmed _sync_epoch_stop() and a mid-epoch it_val; returns the next epoch boundary."""
            nonlocal batch_idx, total_steps
            # Stays fractional like HF, so callbacks do not treat a truncated epoch as completed.
            self.state.epoch = it_val / batches_per_epoch
            # HF raises the epoch-cadence actions for a truncated epoch too.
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
                # A stream has no index to skip, so drain the epoch; only declared-length streams reach here.
                _drain_error = None
                try:
                    for _ in range(next_boundary - it_val):
                        self._skip_batch(batch_iter)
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
                    # Each remaining epoch costs a ceil'd step count; flooring micro-batches would shorten full epochs.
                    _shrunk = self._global_step + (
                        (_remaining // _epoch_flush_microbatches)
                        * _mlx_steps_per_epoch(
                            _epoch_flush_microbatches, grad_accum,
                        )
                    )
                else:
                    _shrunk = self._global_step + _remaining // grad_accum
                # Never grow the budget: a fractional run's final epoch is cut short by the step budget itself.
                total_steps = min(total_steps, _shrunk)
            return next_boundary

        # global_step advances only on optimizer updates; a stop drains all ranks together before the next collective.
        microstep = _resume_microstep
        self._global_step = _resume_step
        # HF also fires on_epoch_begin for a resumed partial epoch, which the loop's predicate would miss.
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
        _ahead = VLMBatchAhead(batches) if batch_iter is None and isinstance(batches, FiniteVLMBatchPlan) else None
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
                    # Compile-failure retries must reuse this resolved stored index.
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
                # Single process only; the batch in hand is already at its planned width.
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

            # Every operand must stay rank-invariant, or one rank enters the collective alone and hangs its peers.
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
                    # Every rank reached this verdict, so all raise together.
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
                    # The DDP local-grad path has its own eager step_fn with a different signature.
                    step_fn = _ddp_eager_local_step_fn
                    _ddp_compile_local_grad = False
                else:
                    step_fn = _uncompiled_step_fn
                _use_compile = False
                _compile_scope = "fallback_eager"
                _compile_fallback_reason = "audio_inputs"
                if _stream_policy is not None:
                    _stream_policy.armed = False
            _sampled = False
            if _gkd_on_policy is not None:  # before the stream registry, which must not count a replaced batch's shape
                batch_data, _sampled = _gkd_on_policy(batch_data, it)
                if _sampled and _use_compile and _effective_compile_mode(compile_policy, _compile_decision) == "strict":
                    raise RuntimeError(
                        "Unsloth: strict mx.compile cannot run on-policy GKD's sampled batches, whose widths "
                        "are outside the compile plan; use compile_mode='best_effort'."
                    )
            if _stream_registry is not None:
                _stream_trip = self._admit_stream_batch(
                    _stream_registry,
                    batch_data if _use_compile and not _sampled and _compile_scope in (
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

            if _sampled and _use_compile:
                _stream_eager_batch = True
            _step_fn_for_batch = step_fn
            if _stream_eager_batch:
                _step_fn_for_batch = (
                    _ddp_eager_local_step_fn if _ddp_compile_local_grad
                    else _uncompiled_step_fn
                )

            do_update = (accum_progress + 1 >= grad_accum)
            # HF forces an update on an epoch's last micro-batch, so its tail never mixes into the next window.
            if _epoch_flush_microbatches and (
                it % _epoch_flush_microbatches == 0
                or it == _epoch_stop_total_microbatches
            ):
                do_update = True
            if do_update:
                # Overflow-skipped updates hold the LR schedule, as HF Trainer does under GradScaler.
                _lr_step = self._global_step - (
                    int(_loss_scaler.state["skipped"].item()) if _loss_scaler is not None else 0
                )
                self._set_optimizer_lr_for_step(optimizer, _lr_step)
                # Last point with the update un-applied, since step_fn fuses clipping and step; do not latch a callback stop.
                if not getattr(loss_fn, "_unsloth_skip_empty_update", False):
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
                # The compiled step threads mx.random.state, so an eager retry must resume from the pre-call key.
                rng_state_before = None
                compile_state_before = []
                if _use_compile and not _ddp_compile_local_grad:
                    rng_state_before = _mlx_rng_key()
                    compile_state_before = _compile_state_snapshot(state)
                _kept = ()
                if _keep_layers is not None and not isinstance(batch_data, SubBatches):
                    _keep_shape = batch_shape(batch_data)
                    _kept = (_keep_layers.choose(_keep_shape, total_steps * grad_accum - it),)
                    if _kept[0] and not _keep_layers.announced:
                        _keep_layers.announced = True
                        _main_print(f"Unsloth: gradient checkpointing keeps {_kept[0]} of {_num_layers} layers' "
                                    "activations in free memory, for faster steps; other batch sizes keep their own "
                                    "number. UNSLOTH_GC_KEEP_LAYERS=0 always recomputes them.")
                try:
                    lvalue, toks, stats, grad_accum_state, grad_norm = _run_step(
                        functools.partial(_step_fn_for_batch, batch_data, grad_accum_state, do_update, *_kept),
                        do_update, state, compile_state_before,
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
                        lvalue, toks, stats, grad_accum_state, grad_norm = _run_step(
                            lambda: step_fn(batch_data, grad_accum_state, do_update, *_kept),
                            do_update, state, compile_state_before,
                        )
                    else:
                        raise
                # Holding this past the step would keep the pre-update state alive through eval and saves.
                compile_state_before = ()

            _step_logps = None
            if _returns_step_logps and _grpo_skip is None:
                stats, _step_logps = stats

            # Pending folds into committed only on an applied update, so logs never report a partial window.
            supervised_toks = (
                loss_fn._unsloth_supervised_tokens(batch_data)
                if hasattr(loss_fn, "_unsloth_supervised_tokens") else toks
            )
            pending_losses += lvalue * toks
            pending_n_tokens += toks
            empty_update = do_update and getattr(loss_fn, "_unsloth_skip_empty_update", False) and not pending_n_tokens.item()
            pending_supervised_tokens += supervised_toks
            pending_steps += 1
            if stats is not None:
                pending_stats = _pool_stats(loss_fn, pending_stats, stats)
            if do_update:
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
                    if adaptive is not None:
                        start = len(loss_fn._unsloth_preference_metrics) + 1
                        entropy_totals = pending_stats[start:start + 2]
                        _metric_eval = (*_metric_eval, entropy_totals)
                    metric_stats = _pool_stats(loss_fn, metric_stats, pending_stats)
                    pending_stats = None
                    _metric_eval = (*_metric_eval, metric_stats)
            else:
                _metric_eval = (
                    pending_losses, pending_n_tokens, pending_supervised_tokens,
                )
                if pending_stats is not None:
                    _metric_eval = (*_metric_eval, pending_stats)
            # Evaluate everything at one boundary, never the norm as a separate earlier graph execution.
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
            _last = do_update and self._global_step + 1 >= total_steps
            with contextlib.nullcontext() if _ahead is None else _ahead.during_step(None if _last else batch_idx):
                mx.eval(*eval_targets)
            if do_update and adaptive is not None:
                adaptive.update(args, entropy_totals)
                batches.entropy_bonus = adaptive.bonus(args)
            if _keep_layers is not None and _grpo_skip is None and not isinstance(batch_data, SubBatches):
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
            if int(global_toks.item()) == 0 and not self._trains_empty_batches:
                raise ValueError(
                    "Unsloth MLX: a training batch produced zero supervised "
                    "tokens after masking/truncation. Increase max_seq_length, "
                    "reduce image size, or check the chat template / labels."
                )
            # global_toks counts supervised tokens, but HF's num_input_tokens_seen needs input tokens.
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
                # Incremented before on_optimizer_step so token-budget callbacks see this microbatch.
                self.state.num_input_tokens_seen += int(global_input_toks.item())
            if do_update and not empty_update:
                _fire("on_optimizer_step")
                # Do not latch a callback stop yet: this step's eval would skip every batch and report 0.0.
                self._distributed_should_stop()
            pending_time += time.perf_counter() - tic
            if do_update:
                train_time += pending_time
                pending_time = 0

            if not do_update:
                accum_progress += 1
                _fire("on_substep_end")
                # Do not latch a callback stop yet: an epoch-end eval below would skip every batch and report 0.0.
                self._distributed_should_stop()
                # An epoch can end on a non-update microstep; HF still fires on_epoch_end once per epoch.
                _maybe_callback_epoch_end(it, self._global_step, grad_norm)
                # On should_epoch_stop, HF breaks right after on_substep_end, dropping the partial window; all ranks agree.
                if batches_per_epoch and _sync_epoch_stop():
                    if it % batches_per_epoch != 0:
                        # Mid-epoch only: at a boundary the gradient carries into the next window and must not be dropped.
                        grad_accum_state = None
                        accum_progress = 0
                        # Drop only the pending window: its micro-batches never updated the model, while committed ones did.
                        pending_losses = 0
                        pending_n_tokens = 0
                        pending_supervised_tokens = 0
                        pending_stats = None
                        pending_steps = 0
                        pending_time = 0
                        it = _honor_epoch_stop_skip(
                            it, self._global_step, grad_norm)
                    self.control.should_epoch_stop = False
                # Apply deferred callback stops only after the epoch-end eval has run.
                _sync_stop()
                microstep = it
                continue

            current_step = self._global_step + 1
            self._global_step = current_step
            self.state.global_step = current_step
            accum_progress = 0
            if _sync_reference and current_step % _sync_every == 0:
                _sampling_reference.sync(model, _sync_alpha)
            # Advance the epoch only on an optimizer step, as HF does, so on_substep_end does not report it early.
            if epoch_event_microbatches:
                self.state.epoch = it / epoch_event_microbatches
            # Covers logging_first_step and the final-step force, which the static interval below cannot express.
            self._request_step_cadence_actions()
            _fire("on_step_end")
            # Callbacks may be rank-dependent: sync their requests before the collective log/eval/save paths.
            self._distributed_sync_control_actions()
            # Do not latch a callback stop yet: a same-step eval would skip every batch and report 0.0.
            self._distributed_should_stop()

            logging_steps = int(getattr(self.state, "logging_steps", 0) or 0)
            eval_steps = int(getattr(self.state, "eval_steps", 0) or 0)
            save_steps = int(getattr(self.state, "save_steps", 0) or 0)
            # Callback requests and the final-step flush log regardless of the logging strategy.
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

            # As in HF, an explicit callback request evaluates regardless of the eval strategy.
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

            # save_steps defaults to 500 even for "no" and "epoch", so the static cadence must check the strategy.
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
            # A natural boundary already fired on_epoch_end, so skip only when mid-epoch.
            if batches_per_epoch and _sync_epoch_stop():
                if it % batches_per_epoch != 0:
                    it = _honor_epoch_stop_skip(it, current_step, grad_norm)
                self.control.should_epoch_stop = False
            # Advance before the stop check: the post-loop on_epoch_end reads microstep to detect an open epoch.
            microstep = it
            _last_step = _finished_step()
            # Propagate callback stops to every rank before breaking, so none waits at the next collective.
            if _sync_stop():
                break

        # HF fires on_epoch_end for a truncated final epoch too; the guard prevents a double fire.
        if (epoch_event_microbatches
                and microstep % epoch_event_microbatches != 0):
            self.state.epoch = microstep / epoch_event_microbatches
            self._request_epoch_cadence_actions()
            _fire("on_epoch_end")
            self._distributed_sync_control_actions()
            if (self.control.should_log or self.control.should_evaluate
                    or self.control.should_save):
                # Lift a callback stop around these actions, or the eval skips every batch and reports 0.0.
                _callback_stop = self._distributed_any_flag(
                    getattr(self.control, "should_training_stop", False))
                if not self.stop_requested or _callback_stop:
                    _restore_stop = self.stop_requested
                    self.stop_requested = False
                    try:
                        _run_callback_control_actions(self._global_step, None)
                    finally:
                        self.stop_requested = _restore_stop

        # Log the leftover window so train_loss also covers the steps applied since the last log.
        if steps > 0:
            _run_training_log(self._global_step, None)

        # All ranks must reach this: the any-flag and key gather are collective.
        if self._distributed_any_flag(self.stop_requested):
            _rng_key, _npr, _counters = _last_step
            _rng_keys = self._distributed_rng_keys(_rng_key)
            try:
                self.stopped_state = {
                    **self._resume_state(
                        _rng_keys, float(self._train_loss_token_sum), int(self._train_loss_token_total), _npr, adaptive,
                    ),
                    **_counters,
                }
            except Exception as e:
                _main_print(f"Unsloth: a resume of this stopped run starts its best-model tracking anew ({e}).")

        # Token-weighted like HF; the plain window mean is the fallback when the weights are unavailable.
        if self._train_loss_weighting_ok and self._train_loss_token_total > 0:
            avg_loss = self._train_loss_token_sum / self._train_loss_token_total
        else:
            avg_loss = (
                sum(self._train_loss_history) / len(self._train_loss_history)
                if self._train_loss_history else 0.0
            )
        total_time = time.perf_counter() - start_time

        completed_steps = self._global_step

        _main_print(
            f"\nUnsloth: Training complete! "
            f"Avg loss: {avg_loss:.4f} | "
            f"Total time: {total_time:.1f}s | "
            f"Steps: {completed_steps} | "
            f"Tokens: {trained_tokens}"
        )

        restore_abort = None
        if getattr(args, "load_best_model_at_end", False) and self._best_step is not None:
            _best_path = f"{args.output_dir}/best/adapters.safetensors"
            if os.path.exists(_best_path):
                try:
                    model.load_weights(_best_path, strict=False)
                    if self._best_step != completed_steps:
                        self.stopped_state = None
                    _main_print(
                        f"Unsloth: Restored best model from step {self._best_step} "
                        f"({self._resolved_best_metric_name()}={self._best_metric:.4f})."
                    )
                except Exception as e:
                    _main_print(f"Unsloth: failed to restore best model ({e}).")
                except BaseException as e:
                    # An interrupt must reach the consensus below before the diagnostics collective, or peers hang in it.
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

        # save_steps=0 still saves at the end of training.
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
        final_metrics = {
            "train_loss": avg_loss,
            "train_runtime": total_time,
            "train_steps": completed_steps,
            "total_train_steps": total_steps,
            "trained_tokens": trained_tokens,
            # HF integrations read train_samples_per_second as samples, so the token rate has its own key.
            "train_samples_per_second": (
                _train_samples / total_time if total_time > 0 else 0
            ),
            "train_tokens_per_second": (
                trained_tokens / total_time if total_time > 0 else 0
            ),
        }
        # HF also logs this right before on_train_end, even with logging_strategy="no".
        _final_log = dict(final_metrics)
        if self.state.epoch is not None:
            _final_log["epoch"] = self.state.epoch
        _final_record = dict(_final_log)
        _final_record["step"] = self.state.global_step
        self.state.log_history.append(_final_record)
        _fire("on_log", logs=_final_log)

        # HF's WandbCallback and DVCLiveCallback build a Torch Trainer around the MLX model here, which raises.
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

    def _correct_audio_merge(self, model):
        config = getattr(model, "config", None)
        token_id = _config_get(config, "audio_token_id") if audio_merge_patch_needed(config) else None
        if token_id is None or not install_audio_merge_patch(model, int(token_id)):
            return False
        self._audio_merge_patched = [*(getattr(self, "_audio_merge_patched", None) or ()), model]
        return True

    def _distillation_spec(self):
        if not getattr(self.args, "teacher_model_name_or_path", None):
            return None
        from .distill import gkd_spec

        return gkd_spec(self.args)

    def _distillation_teacher(self):
        return self.args.teacher_model_name_or_path

    def _distillation_teacher_load_kwargs(self):
        return {}

    def _distillation_disables_dropout(self):
        return False

    def _distillation_samples_at_eval(self):
        return False

    def _distillation_vllm_params(self, model):
        return None

    _tool_loop = None
    _image_prompts = _row_notes = None
    _one_modality = False
    _stages_text_rows = False
    _trains_empty_batches = False

    def _skip_batch(self, batch_iter):
        batch = next(batch_iter)
        if self._row_notes is not None and batch[2] is not None:
            self._row_notes.drop(np.array(batch[2]))

    def _stage_sampled_vision_rows(self, collator):
        if collator is not None or self.formatting_func is not None or self.args.completion_only_loss is False:
            raise ValueError("Unsloth: sampled vision GKD needs completion labels from messages or prompt/completion rows.")
        self.tokenizer, self.processor = MLXGKDTrainer._take_processor(
            self, self.model, self.tokenizer, self.args, self.processor)

        def stage(data):
            if isinstance(data, dict):
                return {key: stage(value) for key, value in data.items()}
            if data is not None:
                return _vision_distillation_rows(self, data, self.args, self.args.max_seq_length)

        self.train_dataset = stage(self.train_dataset)
        self.eval_dataset = stage(self.eval_dataset)
        self._stage_new_rows = stage
        self._is_vlm = False

    def _keep_one_modality(self, teacher):
        self._one_modality = self._switches_modality(teacher)
        for processor in (self.processor, getattr(self._image_prompts, "processor", None)):
            if processor is not None:
                processor._unsloth_one_modality = self._one_modality

    def _distillation_batch_hook(self, sampler, teacher, mode="train"):
        if self._image_prompts is None:
            return sampler

        def hook(batch, visit):
            batch, _, inputs = _vision_distillation_batch(self, batch, visit, sampler, teacher)
            return (*batch[:3], inputs), True

        return hook

    def _build_distillation_loss(self, teacher, spec, **options):
        from .distill import build_gkd_loss_fn

        return build_gkd_loss_fn(teacher, spec, **options)

    def _resolve_distillation_teacher(self, model):
        from .distill import (
            adapter_off_teacher, assert_tokenizers_compatible, forward_logits, is_adapter_off_teacher, load_teacher,
        )

        teacher = self._distillation_teacher()
        teacher = os.fspath(teacher) if isinstance(teacher, os.PathLike) else teacher
        probe = mx.zeros((1, 8), dtype=mx.int32)
        student_vocab = forward_logits(model, probe).shape[-1]
        if is_adapter_off_teacher(teacher):
            policy = adapter_off_teacher(
                model, neftune=[self._neftune_emb] if getattr(self, "_neftune_emb", None) is not None else [],
            )
            return None, policy, student_vocab, "the base model (adapters off)"
        if isinstance(teacher, str):
            teacher_model, teacher_tokenizer = load_teacher(
                teacher, **self._distillation_teacher_load_kwargs(), vision=self._is_vlm or self._image_prompts is not None)
            teacher_model._tokenizer = _get_processor_tokenizer(teacher_tokenizer)
            label = teacher
        elif teacher is None or teacher is model:
            raise ValueError(
                "Unsloth: distillation needs a teacher other than the model being trained: a loaded model, a model "
                "path, or 'base' (the student with its LoRA adapters off)."
            )
        else:
            teacher.eval()
            teacher.freeze()
            # The loader attaches the tokenizer it loaded; without one the check compares logit widths only.
            teacher_model, label = teacher, "the given model"
            teacher_tokenizer = _is_vlm_model(teacher) and getattr(teacher, "_processor", None) or getattr(teacher, "_tokenizer", None)
        teacher_vocab = forward_logits(teacher_model, probe).shape[-1]
        assert_tokenizers_compatible(
            *map(_get_processor_tokenizer, (self.tokenizer, teacher_tokenizer)), student_vocab, teacher_vocab)
        return teacher_model, None, teacher_vocab, label

    def _vision_mask_fn(self):
        if getattr(self, "_vlm_response_mask_fn", None) is None and getattr(self.args, "assistant_only_loss", False):
            try:
                train_on_responses_only(self)
            except Exception as error:
                raise ValueError(
                    "Unsloth MLX VLM: assistant_only_loss=True could not find the chat template's user and assistant "
                    f"markers ({error}). Name them: train_on_responses_only(trainer, instruction_part=..., response_part=...)."
                ) from error
        return getattr(self, "_vlm_response_mask_fn", None)

    def _resolve_vlm_processor(self):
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
        processor._unsloth_one_modality = self._one_modality
        try:
            _verify_text_only_wrapper(self.model, model_type, check_causality=False)
        except ValueError as exc:
            processor._unsloth_text_training_error = str(exc)
        else:
            processor._unsloth_text_training_error = None
        self.processor = processor
        return processor

    def _prepare_data(self, is_vlm, defer_vlm_checker=False):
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
            _sampling_eval = bool(getattr(args, "generate_during_eval", False))
            # eval_steps > 0 under eval_strategy 'no' never evaluates, and epoch is a cadence without eval_steps.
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
            # Scoring nothing reports eval_loss 0.0, a best watermark no real evaluation can beat.
            if self.eval_dataset is not None and not _splits:
                raise ValueError(
                    "Unsloth MLX preference: evaluation requires at least one "
                    "eval split to score."
                )
            # len() stands in for proof that the pass ends; endless generators would hang.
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
            # A callback may own the cadence, so this only prints a notice.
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

        if (
            self._batches is None and not is_vlm
            and getattr(self, "_mlx_response_mask_fn", None) is not None
            and not (args.streaming and _is_mlx_lazy_text_source(train_dataset))
        ):
            _label_train_rows(self, keep_labels=True)

        if self._batches is not None:
            return self._batches, None

        total_batches_needed = (
            args.max_steps * args.gradient_accumulation_steps
            if args.max_steps > 0 else None
        )
        text_completion_only_loss = _text_completion_only_loss_arg(args)
        text_assistant_only_loss = _text_assistant_only_loss_arg(args, self._distillation_spec())
        comm_group = self.distributed_world

        if is_vlm:
            _vlm_mask_fn = self._vision_mask_fn()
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
            as_drawn = getattr(self, "_averages_micro_batches", False)  # length grouping would reweigh rows
            if args.streaming and (not as_drawn or _is_mlx_lazy_text_source(train_dataset)):
                text_dataset_order = _resolve_text_dataset_order(args)
                _reject_group_by_length(text_dataset_order, "streaming")
                if as_drawn and text_dataset_order in (None, "default"):
                    text_dataset_order = "sequential"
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
                    on_skipped=getattr(self._row_notes, "drop", None),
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
                if text_dataset_order != "default" or as_drawn:
                    batch_kwargs["dataset_order"] = text_dataset_order
                    batch_kwargs["grad_accum"] = args.gradient_accumulation_steps
                    if (
                        args.max_steps <= 0
                        and args.num_train_epochs > 0
                        and text_dataset_order in (
                            "torch_randperm", "length_grouped", "default",
                        )
                    ):
                        batch_kwargs["num_epochs"] = args.num_train_epochs
                        self._prepared_batches_include_epochs = True
                    batch_kwargs["completion_only_loss"] = text_completion_only_loss
                    batch_kwargs["length_sorted_windows"] = not as_drawn and _should_length_sort_windows(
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
            # Only the end of training closes the prefetcher terminally; a mid-training save resumes it.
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

        # Detected from module structure so reloaded or frozen adapters still take the adapter-save path.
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
                # LoRASwitchLinear's scale is a per-expert mx.array, where raw float() or .item() raise.
                _lora_scale = _coerce_mlx_lora_scale(getattr(m, "scale", 1.0))
                _lora_dropout = _read_mlx_lora_dropout(m)
                break

            from .utils import _get_transformer_layers
            layers = _get_transformer_layers(self.model)
            # mlx-lm load_adapters() reads config.num_layers, so the key must exist; -1 means all layers.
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

            # Same filter as save_trainable_adapters: base weights inside a LoRA module must not count as trainable.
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
            from .utils import _save_adapter_in_the_format_there
            save = save_trainable_adapters if has_non_lora_trainable else save_lora_adapters
            adapter_format = _save_adapter_in_the_format_there(
                self.model, output_dir, lambda: save(self.model, output_dir, adapter_config=adapter_config),
            )
            _processor = self.processor or getattr(self.model, "_processor", None)
            sources = (
                getattr(self.model, "_config_src_path", None),
                getattr(self.model, "_src_path", None),
            )
            if _processor is not None:
                from .utils import _save_vlm_processor_assets
                _save_vlm_processor_assets(_processor, output_dir, sources, adapter_format)
            else:
                from .utils import _save_tokenizer_and_sidecars, _settle_adapter_config
                _save_tokenizer_and_sidecars(self.tokenizer, sources[-1], Path(output_dir), adapter=True)
                _settle_adapter_config(output_dir, sources, adapter_format)

            print(f"Unsloth: LoRA adapters saved to {output_dir}")
        else:
            save_merged_model(self.model, self.tokenizer, output_dir, base_names=True)


class MLXORPOTrainer(MLXTrainer):

    config_class = MLXORPOConfig
    preference_kind = "orpo"


class MLXDPOTrainer(MLXTrainer):

    config_class = MLXDPOConfig
    preference_kind = "dpo"

    def __init__(self, *args, ref_model=None, **kwargs):
        self.ref_model = ref_model
        super().__init__(*args, **kwargs)


class MLXKTOTrainer(MLXTrainer):
    """MLX KTO trainer for unpaired labeled completions."""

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
    """GRPO trainer; reward_funcs get prompts, completions and dataset columns, and return one reward or None each"""

    config_class = MLXGRPOConfig
    preference_kind = "grpo"

    def __init__(self, *args, reward_funcs=None, reward_processing_classes=None, teacher_model=None, **kwargs):
        super().__init__(*args, **kwargs)
        args = self.args
        self.reward_funcs = grpo_reward_funcs(
            reward_funcs, reward_processing_classes, model_init_kwargs=args.model_init_kwargs,
            trust_remote_code=args.trust_remote_code,
        ) if reward_funcs not in (None, [], ()) else []
        for func in self.reward_funcs:
            if isinstance(func, _RewardModel):
                func.chat_template_kwargs = dict(args.chat_template_kwargs or {})
        if not self.reward_funcs and not grpo_distillation_coef(args):
            raise ValueError("Unsloth MLX GRPO: reward_funcs needs at least one reward function.")
        self._grpo_teacher_model = self._grpo_distillation_teacher(args, teacher_model)
        self._grpo_terminal_ids = grpo_distillation_terminal_ids(args, self.tokenizer)
        eval_batch_size = args.per_device_eval_batch_size or args.per_device_train_batch_size
        generations = args.num_generations_eval or args.num_generations
        if self.eval_dataset is not None and eval_batch_size % generations:
            raise ValueError(
                f"Unsloth MLX GRPO: per_device_eval_batch_size={eval_batch_size} must be "
                f"divisible by the {generations} generations evaluation samples per prompt "
                "(num_generations_eval, else num_generations), so each evaluation batch holds whole groups."
            )
        if args.reward_weights is not None and len(args.reward_weights) != len(self.reward_funcs):
            raise ValueError(
                f"Unsloth MLX GRPO: {len(args.reward_weights)} reward_weights for "
                f"{len(self.reward_funcs)} reward functions."
            )
        # The vLLM engine samples rollouts only for plain LoRA on an engine sharing the trained base.
        from . import vllm_utils

        engine = getattr(self.model, "vllm_engine", None)
        adapted = vllm_utils.plain_lora(self.model)
        shared = getattr(self.model, "_unsloth_vllm_shared", False)
        vllm_utils.rollout_engine(self.model, args, "GRPO")
        self._grpo_vllm = engine is not None and adapted and shared
        if self._grpo_vllm and args.vllm_importance_sampling_correction is None:
            args.vllm_importance_sampling_correction = not grpo_vllm_bans_tokens(args)
        grpo_warn_unreplayed_penalties(args, self._grpo_vllm)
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

    def _grpo_distillation_teacher(self, args, teacher_model):
        """Validate the on-policy distillation options; returns the separate teacher, None for the adapter-off base."""
        if not grpo_distillation_coef(args):
            if teacher_model is not None:
                raise ValueError("Unsloth: GRPOTrainer got a teacher_model but unsloth_distillation_coef is 0.")
            return None
        from .distill import forward_logits, assert_tokenizers_compatible, is_adapter_off_teacher

        if teacher_model is None:
            teacher_model = getattr(args, "unsloth_distillation_teacher", None) or "base"
        if isinstance(teacher_model, str):
            if is_adapter_off_teacher(teacher_model):
                return None
            raise ValueError(
                "Unsloth: unsloth_distillation_teacher takes 'base' (the adapter-off base model). Pass any other "
                "teacher as a loaded model: GRPOTrainer(..., teacher_model = teacher)."
            )
        if teacher_model is self.model:
            raise ValueError("Unsloth MLX: GRPOTrainer's teacher_model is the model being trained; use 'base'.")
        if self._is_vlm:
            from .distill import check_vision_teacher

            check_vision_teacher(self.model, teacher_model)
        teacher_model.eval()
        teacher_model.freeze()
        probe = mx.zeros((1, 8), dtype=mx.int32)
        # The loader attaches the tokenizer it loaded; without one the check compares logit widths only.
        assert_tokenizers_compatible(
            _get_processor_tokenizer(self.tokenizer), _get_processor_tokenizer(getattr(teacher_model, "_tokenizer", None)),
            forward_logits(self.model, probe).shape[-1], forward_logits(teacher_model, probe).shape[-1],
        )
        return teacher_model

    def _grpo_teacher_scorer(self, model):
        """The teacher's log-prob scorer, or None when distillation is off."""
        if not grpo_distillation_coef(self.args):
            return None
        if self._grpo_teacher_model is not None:
            if self._is_vlm:
                self._correct_audio_merge(self._grpo_teacher_model)
            return grpo_distillation_teacher(teacher_model=self._grpo_teacher_model)
        from .distill import adapter_off_teacher

        policy = adapter_off_teacher(
            model, neftune=[self._neftune_emb] if getattr(self, "_neftune_emb", None) is not None else [], who="GRPO",
        )
        return grpo_distillation_teacher(teacher_policy=policy)

    def _grpo_distillation(self, plan, teacher):
        """(coef, teacher scorer, terminal ids) for plan.bind, or None when distillation is off."""
        if teacher is None:
            return None
        terminal = self._grpo_terminal_ids
        problem = grpo_distillation_sampler_problem(self.args, plan, vllm=self._grpo_vllm, terminal=terminal)
        if problem is not None:
            raise ValueError(problem)
        return grpo_distillation_coef(self.args), teacher, terminal

    def _grpo_vllm_params(self, plan):
        if not getattr(self, "_grpo_vllm", False):
            return None
        return vllm_rollout_params(plan.sampling, plan.stop_ids_for(self.model), self.args.vllm_sampling_params, captures=plan.captures)

    def _syncs_reference(self, args):
        adapted = next(iter_mlx_lora_modules(self.model), None) is not None
        return super()._syncs_reference(args) and not adapted

    def _grpo_vision_options(self):
        options = self._preference_vision_options()
        options.pop("image_size", None)  # TRL's GRPO hands the processor its images as given
        return options

    def _grpo_reads_sampler(self, args, centering=0):
        objective = grpo_objective(args)
        reads = objective.sampler_kl_coef != 0.0 or bool(args.vllm_importance_sampling_correction)
        return reads or (self._grpo_vllm or bool(centering)) and objective.off_policy_mask_threshold is not None

    def _grpo_rollout_options(self, args, centering, support):
        from .vllm_utils import image_placeholders

        return dict(
            sampling=grpo_sampling(args, self._grpo_vllm), score_temperature=args.temperature,
            rollout_logprobs_as_old=args.rollout_logprobs_as_old,
            sampler_logprobs=self._grpo_reads_sampler(args, centering), sampler_head=centering,
            untruncated_logprobs=grpo_untruncated_logprobs(args), truncated_support=support,
            vllm_placeholders=image_placeholders(self.model) if self._grpo_vllm else None,
        )

    def _create_grpo_plan(self, dataset, num_batches, num_epochs):
        args = self.args
        if args.dataset_order != "default" or args.preserve_dataset_order:
            raise ValueError(
                "Unsloth MLX GRPO: prompts are ordered as TRL's RepeatSampler orders "
                "them; set shuffle_dataset=False for dataset order."
            )
        vision = self._grpo_vision_options()
        support = grpo_truncated_support(args, vllm=self._grpo_vllm)
        centering = grpo_score_centering_k(args, vllm=self._grpo_vllm, kept_set=support is not None)
        self._grpo_rollout_settings = self._grpo_rollout_options(args, centering, support)
        settings = self._grpo_rollout_settings
        bypass = bool(settings["rollout_logprobs_as_old"])
        objective = grpo_objective(
            args, rollout_logps_as_old=bypass,
            importance_sampling=bool(args.vllm_importance_sampling_correction) and settings["sampler_logprobs"] and not bypass,
        )
        plan = create_grpo_batch_plan(
            dataset, self.tokenizer, num_generations=args.num_generations,
            batch_size=args.per_device_train_batch_size,
            steps_per_generation=args.steps_per_generation,
            num_iterations=args.num_iterations,
            grad_accum=args.gradient_accumulation_steps,
            max_seq_length=args.max_seq_length, scale_rewards=args.scale_rewards,
            mask_truncated_completions=args.mask_truncated_completions,
            with_reference=self._uses_reference(args),
            max_prompt_length=args.max_prompt_length, shuffle=args.shuffle_dataset,
            chat_template_kwargs=args.chat_template_kwargs,
            seed=args.seed, num_batches=num_batches, num_epochs=num_epochs, **settings,
            retained_rs=grpo_retained_rs(args, objective),
            # A noisy training forward would score pi_old with the step's own noise draw.
            score_old_logps=bool(args.vllm_importance_sampling_correction) and (
                grpo_stochastic_forward(self.model, args) or grpo_scores_old_apart()
            ),
            **vision, **grpo_layout_options(
                objective, distributed=getattr(self, "distributed_world_size", 1) > 1,
            ),
            sample_weighting=grpo_sample_weighting(args),
            prefix_grouping=grpo_prefix_grouping(
                args, distributed=getattr(self, "distributed_world_size", 1) > 1, model=self.model,
                announced=vars(self).setdefault("_grpo_prefix_announced", set()),
                hint=self.is_main_process, score_centering=centering, truncated_support=support,
            ),
            # =1 scores every old log-prob in a forward of its own, whose dropout or NEFTune noise moves a first ratio off 1.
            first_pass_old_logps=not grpo_scores_old_apart(),
            token_advantages=bool(grpo_distillation_coef(args)),
        )
        grpo_warn_full_vocabulary_scoring(args, plan)
        # A resumed run generates at once, so its widths are planned from there.
        resume = getattr(self, "_resume_from_checkpoint", None)
        if resume:
            _require_complete_resume_checkpoint(resume)
            saved = load_trainer_state(resume)
            plan.load_npr_state(saved.get("no_positive_resampling"))
            plan.start_at(_mlx_resume_microstep(
                int(saved.get("global_step", 0)),
                _mlx_epoch_microbatches(
                    args, plan, includes_epochs=self._prepared_batches_include_epochs,
                ),
                args.gradient_accumulation_steps,
            ))
        return plan


class MLXCPOTrainer(MLXTrainer):

    config_class = MLXCPOConfig
    preference_kind = "cpo"


def _chatml_rows(dataset, tokenizer, max_length=None, config=None, formatting_func=None):
    from .distill import chatml_row
    from .utils import (
        _apply_mlx_text_label_masks, _keep_named_chat, _looks_like_mlx_chat_messages, _looks_like_mlx_chat_value,
        _no_chat_error, _normalize_mlx_messages, _row_chat, _tokenize_mlx_prompt_completion_row, _vlm_row_template_options,
    )

    field = getattr(config, "dataset_text_field", "text")
    append_eos = getattr(config, "append_eos", True)

    def prompt_text(row, prompt):
        if not _looks_like_mlx_chat_value(prompt):
            return prompt
        turns = _normalize_mlx_messages(prompt, is_vlm=False, target=tokenizer, row=row)
        return tokenizer.apply_chat_template(turns, add_generation_prompt=True, tokenize=False,
                                             **_vlm_row_template_options(row, turns))

    def chat(row):
        messages = _row_chat(row if row.get("messages") else {**row, "messages": None}, tokenizer)
        return None if messages is None else _normalize_mlx_messages(messages, is_vlm=False)

    def prompt_length(row, ids, prompt, messages):
        prompt = prompt_text(row, prompt)
        bos = getattr(tokenizer, "bos_token_id", None)
        if messages is not None:
            options = _vlm_row_template_options(row, messages)
            rendered, cut = chatml_row(tokenizer, messages, len(ids), prompt, options)
            offset = int(ids[:1] == [bos] and rendered[:1] != [bos])
            if ids[offset:offset + len(rendered)] == rendered:
                return cut + offset
            if prompt is None:
                prompt = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=False, **options)
        prefix = list(encode_mlx_text(tokenizer, prompt, add_special_tokens=False))
        offset = int(ids[:1] == [bos] and prefix[:1] != [bos])
        return min(len(prefix) + offset, len(ids))

    def truncate(tokens):
        if max_length is None or len(tokens["input_ids"]) <= max_length:
            return tokens
        labels = tokens.get("labels", [])
        if labels[:1] == [-100] and -100 not in labels[-max_length:]:
            raise ValueError(f"Unsloth: a GKD example has no prompt tokens left after truncation to max_length={max_length}.")
        return {k: v[-max_length:] for k, v in tokens.items()}

    def encode(row):
        if _looks_like_mlx_chat_messages(row):
            row = {"messages": row}
        elif isinstance(row, str):
            row = {field: row}
        elif not isinstance(row, collections.abc.Mapping):
            return row
        row = _keep_named_chat(row, field)
        if _looks_like_mlx_chat_messages(row.get(field)) and field != "messages":
            row = {**row, "messages": row[field]}
        _refuse_images(row)
        messages = chat(row) if "input_ids" not in row else None
        prompt = row.get("prompt", row.get("original_prompt_text"))
        if "input_ids" not in row:
            if messages is None and "completion" in row and "prompt" in row and tokenizer is not None:
                ids, labels = _tokenize_mlx_prompt_completion_row(
                    tokenizer, dict(row), dataset_text_field=field, append_eos=append_eos,
                    completion_only_loss=_text_completion_only_loss_arg(config),
                    assistant_only_loss=getattr(config, "assistant_only_loss", False),
                )
                return truncate({"input_ids": ids, "labels": labels})
            if messages is None and isinstance(row.get(field), str):
                ids = list(encode_mlx_text(tokenizer, row[field]))
                eos = getattr(tokenizer, "eos_token_id", None) if append_eos else None
                if eos is not None and ids[-1:] != [eos]:
                    ids.append(eos)
                return truncate({"input_ids": ids})
            if messages is None:
                if error := _no_chat_error(row):
                    raise error
                return dict(row)
            ids, cut = chatml_row(tokenizer, messages, max_length, prompt_text(row, prompt), _vlm_row_template_options(row, messages))
            if not cut:
                raise ValueError(f"Unsloth: a GKD example has no prompt tokens left after truncation to max_length={max_length}.")
            return {"input_ids": ids, "labels": [-100] * cut + ids[cut:]}

        seen = row.get("attention_mask")
        fields = ("input_ids", "labels", "completion_mask", "assistant_masks")
        tokens = {k: list(row[k]) if seen is None else [v for v, on in zip(row[k], seen) if on]
                  for k in fields if row.get(k) is not None}
        ids = tokens["input_ids"]
        mask = tokens.pop("completion_mask", None)
        labelled = tokens.get("labels", [])[:1] == [-100]
        if mask is not None:
            tokens["labels"] = _apply_mlx_text_label_masks(tokens["labels"] if labelled else ids, completion_mask=mask)
        elif not labelled:
            messages = chat(row)
            if prompt is not None or messages is not None:
                cut = prompt_length(row, ids, prompt, messages)
                tokens["labels"] = [-100] * cut + ids[cut:]
        return truncate(tokens)

    return _encoded_rows(dataset, encode, formatting_func)


def _adopt_chat_template(tokenizer, *processors):
    if getattr(tokenizer, "chat_template", None) is None:
        tokenizer.chat_template = next(filter(None, (getattr(p, "chat_template", None) for p in processors)), None)
    return tokenizer


class MLXGKDTrainer(MLXTrainer):
    config_class = MLXGKDConfig
    _stages_text_rows = True
    _takes_images = True

    def __init__(self, model, tokenizer, train_dataset=None, eval_dataset=None, dataset_text_field=None,
                 max_seq_length=None, packing=None, data_collator=None, args=None, formatting_func=None,
                 processor=None, callbacks=None, *, teacher_model=None):
        config = self.config_class() if args is None else copy.copy(args)
        if max_seq_length is not None:
            config.max_seq_length = max_seq_length
        if dataset_text_field is not None:
            config.dataset_text_field = dataset_text_field
        if _is_vlm_model(model):
            tokenizer, processor = self._take_processor(model, tokenizer, config, processor)
        elif config.chat_template is not None:  # rows are staged before MLXTrainer applies it
            tokenizer = normalize_mlx_chat_template(tokenizer, chat_template=config.chat_template)
            config.chat_template = tokenizer.chat_template

        def prepare(dataset):
            if isinstance(dataset, dict):
                return {name: prepare(split) for name, split in dataset.items()}
            if dataset is None:
                return None
            if formatting_func is not None and not self._takes_images:
                def remote(row):
                    from .utils import _looks_like_mlx_chat_messages

                    if isinstance(row, collections.abc.Mapping):
                        _refuse_images(row)
                    elif isinstance(row, (list, tuple)):
                        _refuse_images({"messages": list(row)})
                    result = formatting_func(row)
                    if not isinstance(self, MLXAsyncDistillationTrainer) or not isinstance(row, collections.abc.Mapping) or "teacher_id" not in row:
                        return result

                    def routed(value):
                        item = value if isinstance(value, collections.abc.Mapping) else {"prompt": value}
                        return {"teacher_id": row["teacher_id"], **item}

                    if isinstance(result, list) and not _looks_like_mlx_chat_messages(result):
                        return list(map(routed, result))
                    return routed(result)

                return self._distillation_dataset(dataset, tokenizer, config, remote)
            if formatting_func is not None and self._image_prompts is not None:
                def normalize(value):
                    if isinstance(value, collections.abc.Mapping):
                        return value
                    if isinstance(self, MLXDistillationTrainer):
                        return {"prompt": value}
                    return {"messages": value} if isinstance(value, list) else {config.dataset_text_field: value}

                dataset = _encoded_rows(dataset, normalize, formatting_func, as_dataset=False)
                return self._distillation_dataset(dataset, tokenizer, config)
            return self._distillation_dataset(dataset, tokenizer, config, formatting_func)

        if config.streaming and hasattr(config, "shuffle_dataset"):  # as in TRL: datasets streams only, evaluation always
            from datasets import IterableDataset

            def shuffled(data):
                if isinstance(data, dict):
                    return {name: shuffled(split) for name, split in data.items()}
                return data.shuffle(seed=config.seed) if isinstance(data, IterableDataset) else data

            eval_dataset = shuffled(eval_dataset)
            if _resolve_text_dataset_order(config) != "sequential":
                train_dataset = shuffled(train_dataset)
        super().__init__(model, tokenizer, prepare(train_dataset), prepare(eval_dataset), args=config,
                         packing=packing, data_collator=data_collator, processor=processor, callbacks=callbacks)
        self._stage_new_rows = prepare
        if not isinstance(self.args, self.config_class):
            raise TypeError(f"{type(self).__name__} requires {self.config_class.__name__}.")
        teacher = teacher_model if teacher_model is not None else self.args.teacher_model_name_or_path
        self._gkd_teacher = os.fspath(teacher) if isinstance(teacher, os.PathLike) else teacher
        if self._gkd_teacher is None:
            raise ValueError(
                f"Unsloth: {type(self).__name__} needs a teacher_model: a loaded model, a model path, or 'base' (the student "
                "with its LoRA adapters off)."
            )
        if getattr(self.args, "teacher_model_init_kwargs", None) and not isinstance(self._gkd_teacher, str):
            raise ValueError(f"You passed teacher_model_init_kwargs to the {type(self.args).__name__}, but your "
                             "teacher_model is already instantiated.")
        self._distillation_teacher_load_kwargs()  # refuses here, before a tracker records the config
        if getattr(self.args, "model_init_kwargs", None) is not None:
            warnings.warn("Unsloth: model_init_kwargs are ignored: the model is already instantiated.", stacklevel=2)
        self._distillation_spec()

    def _take_processor(self, model, tokenizer, config, processor):
        from .distill import ImagePrompts, RowNotes

        processor = next(filter(_looks_like_processor, (processor, tokenizer, getattr(model, "_processor", None))), None)
        if processor is None:
            raise ValueError("Unsloth: a vision student needs its processor. Pass it as processing_class.")
        if config.vlm_chat_template is not None:
            processor = normalize_vlm_processor_chat_template(processor, chat_template=config.vlm_chat_template)
            config.vlm_chat_template = processor.chat_template
        if config.compile_mode == "strict":
            raise ValueError("Unsloth MLX: a vision student distills eagerly, so compile_mode='strict' is not supported.")
        config.compile_mode = "eager"
        tokenizer = _adopt_chat_template(_get_processor_tokenizer(processor), processor)
        self._row_notes, self._image_prompts = RowNotes(), ImagePrompts(
            processor, getattr(model, "_config", None) or {}, getattr(config, "chat_template_kwargs", None))
        self._image_prompts.image_size = getattr(config, "image_size", None)
        return tokenizer, processor

    def _distillation_spec(self):
        from .distill import GKDSpec
        from .grpo import GRPOSampling

        args = self.args
        if not (0.0 <= args.lmbda <= 1.0 and 0.0 <= args.beta <= 1.0 and args.temperature > 0):
            raise ValueError(
                f"Unsloth: GKDConfig needs lmbda and beta in [0, 1] and temperature > 0, got lmbda={args.lmbda}, "
                f"beta={args.beta}, temperature={args.temperature}."
            )
        if isinstance(args.max_new_tokens, bool) or not isinstance(args.max_new_tokens, int) or args.max_new_tokens < 1:
            raise ValueError(f"Unsloth: GKDConfig max_new_tokens must be a positive integer, got {args.max_new_tokens}.")
        return GKDSpec(
            beta=float(args.beta), loss_temperature=1.0, lmbda=float(args.lmbda),
            sampling=GRPOSampling(max_tokens=args.max_new_tokens, temperature=float(args.temperature)),
            candidate_k=args.gkd_candidate_k, chunk_size=_gkd_chunk_size(args),
            skip_memory_preflight=bool(args.gkd_skip_memory_preflight), max_seq_length=int(args.max_seq_length),
            seed=int(args.seed or 0), seq_kd=bool(args.seq_kd),
        )

    def _distillation_teacher(self):
        return self._gkd_teacher

    def _distillation_teacher_load_kwargs(self):
        from .distill import teacher_load_kwargs

        return teacher_load_kwargs(self.args.teacher_model_init_kwargs)

    def _distillation_disables_dropout(self):
        return bool(self.args.disable_dropout)

    def _distillation_dataset(self, dataset, tokenizer, args, formatting_func=None):
        # TRL's collator cut; max_length=None is its min(model_max_length, 1024)
        asked, seq = getattr(args, "max_length", None), args.max_seq_length
        max_length = asked or min(getattr(tokenizer, "model_max_length", None) or 1024, 1024)
        if seq and (asked or 0) > seq and asked != type(args).max_length:
            warnings.warn(f"Unsloth: max_length={asked} is above max_seq_length={seq}, which bounds each row; "
                          f"using {seq}. Raise max_seq_length to train on longer rows.", stacklevel=2)
        limit = min(max_length, seq or max_length)
        if getattr(self, "_image_prompts", None) is not None:
            return _vision_distillation_rows(self, dataset, args, limit, plain=lambda row: _chatml_rows([row], tokenizer, limit, args)[0])
        return _chatml_rows(dataset, tokenizer, limit, args, formatting_func)


_NO_COMPLETION = -101


def _vision_distillation_rows(trainer, dataset, args, limit, plain=None):
    from .distill import _chatml, image_completion_row, image_row, row_images
    from .utils import _raw_row_has_audio, _row_has_images

    prompts = trainer._image_prompts

    def sides(row):
        row = _chatml(row)
        turns = row.get("messages")
        if turns and turns[-1]["role"] != "assistant":
            return {**row, "prompt": turns, "completion": []}
        return image_row(row)

    def encode(row, read, once):
        turns = _chatml(row, rename_only=True) if isinstance(row, collections.abc.Mapping) else row
        if plain is not None and not (_row_has_images(turns) or _raw_row_has_audio(turns)):
            return plain(row)
        if "input_ids" in row or not any(key in row for key in ("prompt", "messages", "conversations")):
            if _row_has_images(row) or _raw_row_has_audio(row):
                raise ValueError("Unsloth: use chat messages for media instead of pre-tokenized input_ids.")
            return _chatml_rows([row], prompts.tokenizer, limit)[0]
        example = sides(row)
        unanswered = example["completion"] == []
        if unanswered:
            text = prompts.render(example, example["prompt"])
            ids = list(prompts.encode(text, row_images(example, prompts.processor)).ids)
            cut = len(ids)
            ids.append(int(prompts.tokenizer.eos_token_id))
        else:
            ids, cut, text = image_completion_row(prompts, example, limit)
        if not 0 < cut < min(limit, len(ids)):
            raise ValueError("Unsloth: the prompt must fit intact and leave room for a completion.")
        key = trainer._row_notes.put((text, lambda: sides(read())), once, unanswered, negative=True)
        return {"input_ids": ids, "labels": [-100] * cut + [key] + ids[cut + 1:]}

    return _noted_rows(dataset, encode, args.streaming)


def _vision_distillation_batch(trainer, batch, visit, sampler, teacher):
    from .distill import ImagePrompt, check_vision_teacher, row_images

    prompts = trainer._image_prompts
    mask_fn = getattr(trainer, "_vlm_response_mask_fn", None)

    def masked(batch):
        if mask_fn is None:
            return batch
        ids, lengths, *held = batch
        kept = mx.array(mask_fn({"input_ids": ids.tolist()})["labels"])
        labels = held[0] if held and held[0] is not None else mx.where(mx.arange(ids.shape[1]) < lengths[:, 1:], ids, -100)
        return ids, lengths, mx.where(kept == -100, -100, labels)

    text_teacher = teacher is not None and not _is_vlm_model(teacher)
    labels = batch[2] if len(batch) > 2 else None
    if labels is None or not (labels < _NO_COMPLETION).any().item():
        batch, sampled = (batch, False) if sampler is None else sampler(batch, visit)
        inputs = None
        if getattr(trainer, "_one_modality", False) and not text_teacher:  # bare ids would keep the last batch's weights
            inputs = prompts.batch(*batch[:2], [ImagePrompt((), "", (), None)] * len(batch[0]))
        return batch if sampled else masked(batch), sampled, inputs
    writes = sampler is not None and sampler.writes(visit)
    staged = [None if writes else row[:cut] for row, cut in zip(batch[0].tolist(), (labels != -100).argmax(axis=1).tolist())]
    notes, batch = trainer._row_notes.take(batch, _NO_COMPLETION)
    images = [
        ImagePrompt((), "", (), None) if note is None
        else prompts.encode(note[0], row_images(note[1](), prompts.processor), ids)
        for note, ids in zip(notes, staged)
    ]
    if any(prompt.images for prompt in images):
        check_vision_teacher(trainer.model, teacher)
    labels = mx.where(labels < _NO_COMPLETION, batch[2], labels)
    batch = (*batch[:2], labels)
    batch, sampled = (batch, False) if sampler is None else sampler(batch, visit, images)
    if not sampled:
        batch = masked((*batch[:2], mx.where(batch[2] == _NO_COMPLETION, -100, batch[2])))
    inputs = None if text_teacher else prompts.batch(*batch[:2], images)
    return batch, sampled, inputs


def _gkd_chunk_size(args):
    from .distill import DEFAULT_CHUNK_SIZE

    return DEFAULT_CHUNK_SIZE if args.gkd_chunk_size is None else max(0, int(args.gkd_chunk_size))


def _refuse_images(row):
    from .distill import _chatml
    from .utils import _raw_row_has_audio, _row_has_images

    row = _chatml(row, rename_only=True)
    if _row_has_images(row) or _raw_row_has_audio(row):
        raise ValueError("Unsloth: this row holds images, video or audio. Use a vision student and a local teacher.")


def _distillation_prompt_rows(dataset, tokenizer, chat_template_kwargs=None, formatting_func=None, staged=None):
    """Render each prompt as TRL does, staged with one supervised EOS after it: the sampler cuts there and writes the completion."""
    from .grpo import _is_conversational_prompt
    from .utils import _apply_mlx_chat_template_ids, _normalize_mlx_messages, _vlm_row_template_options

    def encode(row):
        if formatting_func is not None and not isinstance(row, collections.abc.Mapping):
            row = {"prompt": row}
        prompt = row.get("prompt") if isinstance(row, collections.abc.Mapping) else None
        if prompt is None:
            raise ValueError("Unsloth: DistillationTrainer needs a prompt column.")
        _refuse_images(row)
        marker = int(tokenizer.eos_token_id) if staged is None else staged(row)
        if _is_conversational_prompt(prompt):
            own = {**(chat_template_kwargs or {}), **(row.get("chat_template_kwargs") or {})}
            messages = _normalize_mlx_messages(prompt, is_vlm=False, target=tokenizer, row={**row, "chat_template_kwargs": own})
            options = {**(chat_template_kwargs or {}), **_vlm_row_template_options(row, messages)}
            options["tokenize"] = True
            if messages[-1].get("role") == "assistant":
                options.pop("add_generation_prompt", None)
                options["continue_final_message"] = options.get("continue_final_message") or True
            else:
                options.pop("continue_final_message", None)
                options["add_generation_prompt"] = True
            ids = _apply_mlx_chat_template_ids(tokenizer, messages, None, **options)
        else:
            ids = encode_mlx_text(tokenizer, prompt)
        ids = [int(token) for token in ids]
        return {"input_ids": ids + [marker], "labels": [-100] * len(ids) + [marker]}

    return _encoded_rows(dataset, encode, formatting_func)


class _FormattedRows:

    def __init__(self, source, convert):
        self.source, self.convert = source, convert

    def read(self, index, offset):
        return list(self.convert([self.source[index]]))[offset]

    def stage(self, encode):
        return [
            encode(row, functools.partial(self.read, index, offset), False)
            for index in range(len(self.source))
            for offset, row in enumerate(self.convert([self.source[index]]))
        ]


def _encoded_rows(dataset, encode, formatting_func=None, *, as_dataset=True):
    from .utils import _looks_like_mlx_chat_messages

    def convert(rows):
        for row in rows:
            if formatting_func is not None and not (isinstance(row, collections.abc.Mapping) and "input_ids" in row):
                row = formatting_func(row)
                if isinstance(row, list) and not _looks_like_mlx_chat_messages(row):
                    yield from map(encode, row)
                    continue
            yield encode(row)

    if isinstance(dataset, _FormattedRows):
        return dataset.stage(lambda row, *_: encode(row))
    if not as_dataset:
        if not _is_mlx_lazy_text_source(dataset):
            return _FormattedRows(dataset, convert)
        normalize = encode
        encode = lambda value: copy.deepcopy(normalize(value))
    names = getattr(dataset, "column_names", None) if as_dataset else None
    if names is not None and callable(getattr(dataset, "map", None)) and formatting_func is None:
        return dataset.map(encode, remove_columns=list(names))
    if not _is_mlx_lazy_text_source(dataset):
        if names is not None and callable(getattr(dataset, "map", None)):
            def batch_encode(batch):
                rows = list(convert(dict(zip(batch, values)) for values in zip(*batch.values())))
                return {key: [row[key] for row in rows] for key in rows[0]} if rows else {}

            return dataset.map(batch_encode, batched=True, remove_columns=list(names))
        return list(convert(dataset))
    if isinstance(dataset, collections.abc.Iterator):
        return convert(dataset)
    sized = formatting_func is None and any("__len__" in cls.__dict__ for cls in type(dataset).__mro__)
    return (_SizedLazyRows if sized else _LazyRows)(dataset, convert)


class _LazyRows:
    """A stream encoded row by row on every pass, so it is never read ahead."""

    def __init__(self, source, encode):
        self.source, self.encode = source, encode
        # read by the infinite-stream check
        self._unsloth_mlx_infinite = getattr(source, "_unsloth_mlx_infinite", False)
        self._ex_iterable = getattr(source, "_ex_iterable", None)

    def __iter__(self):
        return self.encode(self.source)

    def set_epoch(self, epoch):
        getattr(self.source, "set_epoch", lambda epoch: None)(epoch)


class _SizedLazyRows(_LazyRows):
    def __len__(self):
        return len(self.source)


def _distillation_sampling(args):
    from .grpo import grpo_sampling

    kwargs = {k: v for k, v in (getattr(args, "generation_kwargs", None) or {}).items()
              if k not in _vllm_generation_kwargs(args)}
    native = copy.copy(args)
    if kwargs.pop("do_sample", True) is False or kwargs.get("temperature", args.temperature) == 0:
        for name in ("temperature", "top_p", "top_k", "min_p"):
            kwargs.pop(name, None)
        native.temperature, native.top_p, native.top_k, native.min_p = 1.0, 0.0, None, None  # top_p=0 keeps one token
    native.generation_kwargs = kwargs
    return grpo_sampling(native)


def _vllm_generation_kwargs(args):
    from .grpo import _GENERATION_KWARGS

    kwargs = (getattr(args, "generation_kwargs", None) or {}) if getattr(args, "use_vllm", False) else {}
    return {k: v for k, v in kwargs.items() if k not in _GENERATION_KWARGS}


def _vllm_request_options(args):
    extra = _vllm_generation_kwargs(args)
    if extra.get("n", 1) != 1:
        raise ValueError("Unsloth MLX: a rollout samples one completion; set generation_kwargs n=1.")
    if isinstance(extra.get("structured_outputs"), dict):
        from vllm.sampling_params import StructuredOutputsParams

        extra["structured_outputs"] = StructuredOutputsParams(**extra["structured_outputs"])
    return extra


def _warn_prompt_room(rows, args):
    limit, room = getattr(args, "max_seq_length", None), getattr(args, "max_completion_length", None) or 0
    if not limit:
        return rows
    if _is_mlx_lazy_text_source(rows):
        warned = []

        def check(row):
            if len(row["input_ids"]) > limit and not warned:
                warned.append(warnings.warn(
                    f"Unsloth: max_seq_length={limit} leaves a streamed prompt no room to sample; such prompts are "
                    "skipped. Raise max_seq_length to sample them.", stacklevel=2))
            return row
        return _encoded_rows(rows, check)
    staged = [len(ids) for ids in rows["input_ids"]] if hasattr(rows, "column_names") else [len(r["input_ids"]) for r in rows]
    skipped, capped = sum(n > limit for n in staged), sum(n <= limit < n - 1 + room for n in staged)
    if skipped or capped:
        warnings.warn(
            f"Unsloth: max_seq_length={limit} leaves {skipped} prompt(s) no room to sample (they are skipped) and "
            f"caps {capped} other completion(s) below max_completion_length={room}; raise max_seq_length to sample them "
            "in full.", stacklevel=3,
        )
    return rows


class MLXDistillationTrainer(MLXGKDTrainer):
    config_class = MLXDistillationConfig
    _accepts_tools = True

    def __init__(self, model, tokenizer, train_dataset=None, *args, tools=None, **kwargs):
        config = kwargs.get("args", args[5] if len(args) > 5 else None)
        if config is not None and not isinstance(config, self.config_class):
            raise TypeError(f"{type(self).__name__} requires {self.config_class.__name__}.")
        if tools:
            from .distill import ToolLoop

            if not self._accepts_tools:
                raise TypeError(f"Unsloth: {type(self).__name__.removeprefix('MLX')} takes no tools, as in TRL.")
            settings = config or self.config_class()
            reader = _adopt_chat_template(_resolve_response_mask_tokenizer(tokenizer), kwargs.get("processor"), tokenizer,
                                          getattr(model, "_processor", None))
            template = settings.vlm_chat_template if _is_vlm_model(model) else settings.chat_template
            if template is not None:
                reader = normalize_mlx_chat_template(reader, chat_template=template)
            self._tool_loop = ToolLoop(reader, tools, settings.max_completion_length,
                                       settings.max_tool_calling_iterations, settings.chat_template_kwargs)
        super().__init__(model, tokenizer, train_dataset, *args, **kwargs)

    def _distillation_dataset(self, dataset, tokenizer, args, formatting_func=None):
        loop = self._tool_loop
        options = getattr(args, "chat_template_kwargs", None) if loop is None else {**loop.template_kwargs, "tools": loop.tools}
        if self._image_prompts is None or not self._takes_images:
            return _warn_prompt_room(_distillation_prompt_rows(dataset, tokenizer, options, formatting_func), args)
        prompts = self._image_prompts
        prompts.options = dict(options or {})
        if loop is not None:
            loop.vision = prompts

        def encode(row, read, once):
            from .distill import row_images

            images = row_images(row, getattr(prompts, "processor", None))
            text = prompts.render(row, row["prompt"])
            encoded = (prompts.plain if isinstance(row["prompt"], str) else prompts.encode)(text, images)
            ids, text = list(encoded.ids), encoded.text
            skipped = args.max_seq_length and len(ids) >= args.max_seq_length  # no batch would take its note
            key = 0 if skipped else self._row_notes.put((text, read), once)
            return {"input_ids": [*ids, 0], "labels": [-100] * len(ids) + [key]}

        return _warn_prompt_room(_noted_rows(dataset, encode, args.streaming), args)

    def _distillation_batch_hook(self, sampler, teacher, mode="train"):
        recorded = self._recorded_sampler(sampler, mode)
        if recorded is None or self._image_prompts is None or not self._takes_images:
            return recorded

        def hook(batch, visit):
            notes, batch = self._row_notes.take(batch)
            images = self._read_images(teacher, [(text, read()) for text, read in notes])
            batch, _ = recorded(batch, visit, images)
            return (*batch[:3], self._vision_batch(teacher, batch, images)), True

        return hook

    def _read_images(self, teacher, rows):
        from .distill import check_vision_teacher, row_images

        images = [self._image_prompts.encode(text, row_images(row, self._image_prompts.processor)) for text, row in rows]
        if any(prompt.images for prompt in images):
            check_vision_teacher(self.model, teacher)
        return images

    def _vision_batch(self, teacher, batch, images):
        from .distill import check_vision_teacher

        if any(prompt.images for prompt in images):
            check_vision_teacher(self.model, teacher)  # a tool may have returned the first image
        elif teacher is not None and not _is_vlm_model(teacher):
            return None
        return self._image_prompts.batch(*batch[:2], images)

    def _recorded_sampler(self, sampler, mode):
        from .distill import gkd_stop_ids

        if sampler is None:
            return None
        samples = None
        if self.args.log_completions and self._saves_completion_rows:
            window = self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps
            samples = collections.deque(maxlen=window)
        if mode == "eval":
            self._distillation_eval_completions = samples
        else:
            self._distillation_completions = samples
        self._distillation_metrics = getattr(self, "_distillation_metrics", None) or {"train": {}, "eval": {}}
        ends = set(gkd_stop_ids(self.tokenizer, self.model)) | {getattr(self.tokenizer, "pad_token_id", None)}

        def hook(batch, visit, images=None):
            batch, sampled = sampler(batch, visit) if images is None else sampler(batch, visit, images)
            if sampled:
                ids, lengths, labels = (np.array(a) for a in batch[:3])
                spans = [(row, int(np.argmax(labels[row] != -100)), int(end)) for row, end in enumerate(lengths[:, 1])]
                spans = [(row, start, end) for row, start, end in spans if labels[row, start] != -100]
                if spans:
                    unit = self._global_step if mode == "train" else len(self._distillation_metrics[mode])
                    self._record_completion_metrics(mode, ids, labels, spans, ends, unit)
                for row, start, end in spans if samples is not None else ():
                    samples.append(tuple(
                        self.tokenizer.decode(part.tolist(), skip_special_tokens=True)
                        for part in (ids[row, :start], ids[row, start:end])))
            return batch, sampled

        return hook

    _saves_completion_rows = True
    _pools_completion_metrics = False

    def _record_completion_metrics(self, mode, ids, labels, spans, ends, unit):
        sizes, clipped, used = self._distillation_metrics[mode].setdefault(unit, ([], [], collections.Counter()))
        sizes.extend(int((labels[row, start:end] != -100).sum()) for row, start, end in spans)
        if self._tool_loop is not None:
            used.update(calls=self._tool_loop.calls, failures=self._tool_loop.failures)
            self._tool_loop.calls = self._tool_loop.failures = 0
        clipped.extend(int(ids[row, end - 1]) not in ends for row, _start, end in spans)

    def _pop_distillation_metrics(self, mode):
        recorded = (getattr(self, "_distillation_metrics", None) or {}).get(mode) or {}
        units = list(recorded.values())
        recorded.clear()
        if self._pools_completion_metrics and units:
            units = [(sum((u[0] for u in units), []), sum((u[1] for u in units), []), {})]
        series = {}
        for sizes, clipped, used in units:
            sizes, clipped = np.array(sizes, dtype=np.float64), np.array(clipped, dtype=bool)
            finished = sizes[~clipped]
            if not finished.size and not self._pools_completion_metrics:
                finished = np.zeros(1)  # TRL's edge case where no terminated sequences are found
            values = {"mean_length": sizes.mean(), "min_length": sizes.min(), "max_length": sizes.max(),
                      "clipped_ratio": clipped.mean()}
            if finished.size:
                values.update(mean_terminated_length=finished.mean(), min_terminated_length=finished.min(),
                              max_terminated_length=finished.max())
            values = {f"completions/{name}": value for name, value in values.items()}
            if self._tool_loop is not None:
                values["tools/call_frequency"] = used["calls"] / len(sizes)
                values["tools/failure_frequency"] = used["failures"] / max(used["calls"], 1)
            for name, value in values.items():
                series.setdefault(name, []).append(float(value))
        return {name: sum(values) / len(values) for name, values in series.items()}

    def _save_distillation_completions(self, step, completions, mode="train"):
        import pandas as pd

        frame = pd.DataFrame(completions, columns=["prompt", "completion"])
        frame.insert(0, "step", step)
        folder = os.path.join(self.args.output_dir, "completions")
        os.makedirs(folder, exist_ok=True)
        name = "eval_completions" if mode == "eval" else "completions"
        frame.to_parquet(os.path.join(folder, f"{name}_{step:05d}.parquet"), index=False)
        run = getattr(self, "_report_to_handles", (None, None))[0]
        if run is not None:
            import wandb

            if self.args.log_unique_prompts:
                frame = frame.drop_duplicates(subset=["prompt"])
            run.log({name: wandb.Table(dataframe=frame)}, step=step)

    def _distillation_spec(self):
        from .distill import GKDSpec

        args = self.args
        if not (0.0 <= args.beta <= 1.0 and args.temperature > 0):
            raise ValueError(
                f"Unsloth: DistillationConfig needs beta in [0, 1] and temperature > 0, got beta={args.beta}, "
                f"temperature={args.temperature}."
            )
        return GKDSpec(
            beta=float(args.beta), loss_temperature=float(args.temperature), lmbda=1.0,
            sampling=_distillation_sampling(args), candidate_k=args.gkd_candidate_k,
            chunk_size=_gkd_chunk_size(args),
            skip_memory_preflight=bool(args.gkd_skip_memory_preflight), max_seq_length=int(args.max_seq_length),
            seed=int(args.seed or 0), report_entropy=True,
        )

    def _distillation_teacher_load_kwargs(self):
        from .distill import teacher_load_kwargs

        return teacher_load_kwargs(self.args.teacher_model_init_kwargs, self.args.teacher_model_revision)

    def _distillation_samples_at_eval(self):
        return True

    def _distillation_vllm_params(self, model):
        from . import vllm_utils
        from .grpo import vllm_rollout_params

        if self.args.use_vllm and self._image_prompts is not None:
            warnings.warn("Unsloth MLX: a vision student samples on MLX; use_vllm has no effect.", stacklevel=2)
            return None
        if not vllm_utils.rollout_engine(model, self.args, "DistillationTrainer"):
            return None
        params = vllm_rollout_params(_distillation_sampling(self.args), self.tokenizer.eos_token_id)
        params.pop("stop_token_ids")  # the sampler stops on every EOS id
        return {**params, **_vllm_request_options(self.args)}


def _warn_zero_reverse_kl(trainer, beta, tail, name, tail_name):
    if beta == 1 and not tail and not getattr(trainer, "_zero_reverse_kl_warned", False):
        trainer._zero_reverse_kl_warned = True
        warnings.warn(
            f"Unsloth: {name} with beta=1 and {tail_name}=False trains nothing: reverse KL scores only the sampled "
            f"token, and one renormalized token has divergence 0. Set {tail_name}=True or use beta < 1.", stacklevel=3)


def _check_server_temperature(temperature, name):
    if temperature != 1:
        raise ValueError(
            f"Unsloth: set {name}=1.0. vLLM returns untempered prompt_logprobs, and the missing "
            "vocabulary mass cannot be rescaled from top-k scores."
        )


def _micro_batch_weighted(loss_fn, loss, toks, stats, grad):
    reduce = getattr(loss_fn, "_unsloth_micro_batch_stats", None)
    if reduce is not None:
        stats = reduce(toks, stats)
    if getattr(loss_fn, "_unsloth_micro_batch_mean", False):
        toks = (toks > 0).astype(toks.dtype)
    return loss, toks, stats, grad


def _without_url_logins(value):
    from .distill import _URL_LOGIN

    if isinstance(value, dict):
        return {key: _without_url_logins(held) for key, held in value.items()}
    if type(value) in (tuple, list):
        return type(value)(_without_url_logins(item) for item in value)
    if isinstance(value, str) and value.lstrip().startswith("{"):  # JSON may escape the URL's characters
        try:
            parsed = json.loads(value)
            clean = _without_url_logins(parsed)
            return value if parsed == clean else json.dumps(clean)
        except ValueError:
            pass
    return _URL_LOGIN.sub("", value) if isinstance(value, str) else value


class MLXServerDistillationTrainer(MLXDistillationTrainer):
    """TRL's ServerDistillationTrainer: DistillationTrainer with the teacher's logprobs fetched from the vLLM server
    at teacher_model_server_url, over its top-loss_top_k tokens (top-1 and the sampled token when beta > 0)."""

    config_class = MLXServerDistillationConfig
    _averages_micro_batches = True  # so moving a row between them changes its weight
    _accepts_tools = _takes_images = False

    def __init__(self, *args, **kwargs):
        if kwargs.get("teacher_model") is not None:
            raise TypeError("Unsloth: ServerDistillationTrainer's teacher is the server at teacher_model_server_url.")
        config = kwargs.get("args", args[8] if len(args) > 8 else None)
        url = getattr(config, "teacher_model_server_url", None)
        if not isinstance(url, str) or not url.strip():
            raise ValueError("teacher_model_server_url must be set for ServerDistillationTrainer.")
        super().__init__(*args, **{**kwargs, "teacher_model": url})

    def _distillation_spec(self):
        args = self.args
        if args.reverse_kl_top_1_mode not in ("sampled", "argmax"):
            raise ValueError("reverse_kl_top_1_mode must be one of: 'sampled', 'argmax'")
        if args.reverse_kl_top_1_mode == "argmax":
            raise ValueError(
                "reverse_kl_top_1_mode='argmax' is not supported by ServerDistillationTrainer because the server "
                "cannot provide teacher logprobs for arbitrary student-selected tokens."
            )
        if args.beta == 0 and args.loss_top_k < 1:
            raise ValueError(f"loss_top_k must be positive with beta=0 (got loss_top_k={args.loss_top_k}).")
        if args.beta > 0 and args.loss_top_k != 1:
            raise ValueError(f"loss_top_k must be 1 with beta>0 (got loss_top_k={args.loss_top_k}).")
        _warn_zero_reverse_kl(self, args.beta, args.loss_add_tail, "ServerDistillation", "loss_add_tail")
        spec = super()._distillation_spec()
        _check_server_temperature(spec.loss_temperature, "temperature")
        return spec._replace(report_entropy=False)

    def _resolve_distillation_teacher(self, model):
        from .distill import TeacherServer, forward_logits

        vocab = forward_logits(model, mx.zeros((1, 8), dtype=mx.int32)).shape[-1]
        server = TeacherServer(self.args.teacher_model_server_url)
        return server, None, vocab, f"the teacher server at {server.base_url}"

    def _build_distillation_loss(self, teacher, spec, **options):
        from .distill import _gkd_head_spec, build_server_distillation_loss_fn

        return build_server_distillation_loss_fn(
            teacher, spec, int(self.args.loss_top_k), bool(self.args.loss_add_tail), _gkd_head_spec(options["student_model"]))


def _sub_batches_scored(loss_and_grad, parts):
    total = None
    for part in parts:
        scored, grad = loss_and_grad(part)
        weight = scored[1].astype(mx.float32)
        item = (scored[0] * weight, weight, scored[2] if len(scored) > 2 else None,
                tree_map(lambda g: g.astype(mx.float32) * weight, grad))
        dtypes = tree_map(lambda g: g.dtype, grad)
        total = item if total is None else (
            total[0] + item[0], total[1] + item[1],
            None if item[2] is None else total[2] + item[2], tree_map(mx.add, total[3], item[3]))
        mx.eval(total)
    weight = mx.maximum(total[1], 1.0)
    return (total[0] / weight, total[1].astype(mx.int32), total[2],
            tree_map(lambda g, dtype: (g / weight).astype(dtype), total[3], dtypes))


def _teacher_server_urls(args):
    urls = getattr(args, "teacher_server_urls", None)
    urls = json.loads(urls) if isinstance(urls, str) else urls
    urls = {"default": "http://localhost:8001"} if urls is None else dict(urls)
    if not urls:
        raise ValueError("teacher_server_urls must have at least one entry.")
    return urls


class MLXAsyncDistillationTrainer(MLXDistillationTrainer):
    """TRL's AsyncDistillationTrainer: every step trains on the student's completions (sampled with the live weights)
    scored by the teacher_server_urls servers, each row by its teacher_id; TRL's has no evaluation."""

    config_class = MLXAsyncDistillationConfig
    _distillation_teacher_load_kwargs = MLXTrainer._distillation_teacher_load_kwargs
    _averages_micro_batches = property(lambda self: not self._unsloth_ga_token_mean)
    _accepts_tools = _takes_images = False
    _trains_empty_batches = True
    _saves_completion_rows = False
    _pools_completion_metrics = True

    def __init__(self, *args, unsloth_ga_token_mean=True, **kwargs):
        """``unsloth_ga_token_mean`` (CUDA Unsloth's switch): True averages over the accumulation window's completion
        tokens; False weighs each micro-batch's mean once, as stock TRL."""
        self._unsloth_ga_token_mean = bool(unsloth_ga_token_mean)
        if kwargs.get("teacher_model") is not None:
            raise TypeError("Unsloth: AsyncDistillationTrainer's teachers are the servers in teacher_server_urls.")
        if kwargs.get("eval_dataset") is not None or (len(args) > 3 and args[3] is not None):
            raise TypeError("Unsloth: AsyncDistillationTrainer has no evaluation; it takes no eval_dataset.")
        config = kwargs.get("args", args[8] if len(args) > 8 else None)
        super().__init__(*args, **{**kwargs, "teacher_model": _teacher_server_urls(config)})

    def _distillation_dataset(self, dataset, tokenizer, args, formatting_func=None):
        names = list(_teacher_server_urls(args))

        def staged(row):  # the staged completion token, replaced by every rollout, carries the row's teacher
            if len(names) == 1:
                return 0
            if row.get("teacher_id") not in names:
                raise ValueError(
                    f"Example has `teacher_id={row.get('teacher_id')!r}`, which is not among the teachers passed to "
                    f"`teacher_server_urls`. Expected one of: {names}."
                )
            return names.index(row["teacher_id"])

        return _warn_prompt_room(
            _distillation_prompt_rows(dataset, tokenizer, getattr(args, "chat_template_kwargs", None), formatting_func, staged), args)

    def _distillation_spec(self):
        from .distill import GKDSpec
        from .grpo import GRPOSampling

        args = self.args
        try:
            args.beta = float(args.beta)
        except (TypeError, ValueError) as exc:
            raise ValueError("Unsloth MLX: AsyncDistillation needs a single beta for all teachers.") from exc
        if not 0.0 <= args.beta <= 1.0:
            raise ValueError(f"beta must be in [0.0, 1.0], got {args.beta}.")
        args.teacher_temperature = float(args.teacher_temperature)
        _check_server_temperature(args.teacher_temperature, "teacher_temperature")
        _warn_zero_reverse_kl(self, args.beta, args.add_tail_bucket, "AsyncDistillation", "add_tail_bucket")
        if args.router_aux_loss_coef:
            raise ValueError(
                "Unsloth MLX: router_aux_loss_coef has no MLX meaning: mlx-lm models do not return router logits, "
                "so there is no auxiliary loss to weight."
            )
        if (args.vllm_server_base_url != "http://localhost:8000" or args.weight_sync_steps != 1) and not getattr(
            self, "_async_student_server_warned", False,
        ):
            warnings.warn(
                "Unsloth MLX: AsyncDistillation samples the student in-process with its live weights, so "
                "vllm_server_base_url and weight_sync_steps have nothing to configure.", stacklevel=2,
            )
            self._async_student_server_warned = True
        return GKDSpec(
            beta=float(args.beta), loss_temperature=float(args.teacher_temperature), lmbda=1.0,
            sampling=GRPOSampling(
                max_tokens=int(args.max_completion_length), temperature=float(args.temperature) or 1.0,
                top_p=float(args.top_p) if args.temperature else 0.0, top_k=args.top_k if args.temperature and (args.top_k or 0) > 0 else None,
                min_p=args.min_p if args.temperature else None, min_p_first=True,
                repetition_penalty=float(args.repetition_penalty),
            ),
            candidate_k=None, chunk_size=_gkd_chunk_size(args),
            skip_memory_preflight=bool(args.gkd_skip_memory_preflight), max_seq_length=int(args.max_seq_length),
            seed=int(args.seed or 0),
        )

    def _distillation_disables_dropout(self):
        return False

    def _distillation_samples_at_eval(self):
        return False

    def _distillation_vllm_params(self, model):
        return None

    def _resolve_distillation_teacher(self, model):
        from .distill import TeacherServer, forward_logits

        vocab = forward_logits(model, mx.zeros((1, 8), dtype=mx.int32)).shape[-1]
        timeout = float(self.args.vllm_server_timeout)
        servers = {
            name: TeacherServer(url, connection_timeout=timeout, request_timeout=timeout, attempts=30, health=False)
            for name, url in self._gkd_teacher.items()
        }
        return servers, None, vocab, "the teacher servers " + ", ".join(
            f"{name} at {server.base_url}" for name, server in servers.items())

    def _build_distillation_loss(self, teacher, spec, **options):
        from .distill import _gkd_head_spec, build_async_distillation_loss_fn

        args = self.args
        return build_async_distillation_loss_fn(
            args.beta, args.teacher_temperature, args.add_tail_bucket, list(teacher), self._unsloth_ga_token_mean,
            _gkd_head_spec(options["student_model"]), spec.chunk_size)

    def _distillation_batch_hook(self, sampler, teacher, mode="train"):
        from .distill import make_async_distillation_sampler

        if sampler is None:
            return None
        recorded = super()._distillation_batch_hook(sampler, teacher, mode)
        return make_async_distillation_sampler(recorded, list(teacher.values()), self.tokenizer, self.args)


def _noted_rows(dataset, encode, streamed):
    if isinstance(dataset, _FormattedRows):
        return dataset.stage(encode)
    if _is_mlx_lazy_text_source(dataset):  # without args.streaming it becomes a list, which every epoch reads again
        return _encoded_rows(dataset, lambda row: encode(row, lambda: row, streamed))
    return [encode(dataset[i], functools.partial(dataset.__getitem__, i), False) for i in range(len(dataset))]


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
                            length_sorted_windows=False, completion_only_loss=None,
                            dataset_name="train_dataset", keep_labels=False):
    """batch and labels are (BS, padded_len), padded with pad id / -100; lengths are (BS, 2) half-open [1, len].
    Tokenized rows with text train the text unless their labels leave out answer tokens; `keep_labels` trains rows' labels as given."""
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

    from .utils import (
        _mlx_answers_in_prompt, _mlx_prompt_length_in_text, _tokenize_mlx_pretokenized_row, _tokenize_mlx_prompt_completion_row,
    )
    from unsloth_zoo.dataset_utils import _LEFT_OUT, _tell_lost_reasoning, _told_lost_reasoning
    finds_lost_reasoning = getattr(mask_fn, "finds_lost_reasoning", False)

    def _mask_row(encoded):
        result = mask_fn({"input_ids": [encoded]}, **({"count": True} if finds_lost_reasoning else {}))
        labels = result["labels"]
        if hasattr(labels, "tolist"):
            labels = labels.tolist()
        return labels[0], sum(row[0] for row in result.get(_LEFT_OUT, ()))

    def _tokens_to_keep(ids, given):
        """The row without its left padding if its labels leave out answer tokens, else None: the text trains."""
        if given is None or -100 not in given:
            return None

        def padding(ids, given):
            n = next((i for i, pair in enumerate(zip(ids, given)) if pair != (ids[0], -100)), len(ids))
            return n if n > 1 or ids[0] == pad_id else 0

        start, stop = padding(ids, given), len(ids) - padding(ids[::-1], given[::-1])
        if -100 not in given[start:stop]:
            return None
        if not any(own == -100 != label for own, label in zip(given[start:stop], _mask_row(ids[start:stop])[0])):
            return None
        if ids[0] != pad_id:
            start = 0
        elif start and pad_id == getattr(tokenizer, "bos_token_id", None):
            start -= 1
        return ids[start:], given[start:]

    response_part = getattr(mask_fn, "response_part", None)
    all_texts = []
    for item in dataset:
        tokenized = isinstance(item, collections.abc.Mapping) and item.get("input_ids") is not None
        own_labels = tokenized and keep_labels and item.get("labels") is not None
        texts, tokens = [], None
        if tokenized and not own_labels and any(
            item.get(name) is not None for name in ("labels", "assistant_masks", "completion_mask")
        ) and not (completion_only_loss is not False and _mlx_answers_in_prompt(item, response_part)):
            try:
                tokens = _tokenize_mlx_pretokenized_row(item, completion_only_loss=completion_only_loss)
            except (TypeError, ValueError):
                pass
            else:
                tokens = _tokens_to_keep(*tokens)
        if not own_labels and tokens is None:
            try:
                row = formatting_func(item) if formatting_func is not None else item
            except KeyError:  # it reads a column that tokenized rows no longer have
                if not tokenized:
                    raise
            else:
                # An answer in the prompt is history, which the text alone no longer tells.
                pair = row if completion_only_loss is not False and _mlx_answers_in_prompt(row, response_part) else None
                texts = [(text, pair) for text in collect_mlx_texts(
                    tokenizer, row, dataset_text_field=dataset_text_field, is_vlm=False,
                ) if text]
        if tokenized and not texts:
            tokens = tokens or _tokenize_mlx_pretokenized_row(item, completion_only_loss=completion_only_loss)
            texts = [((*tokens, own_labels), None)]
        all_texts.extend(texts)

    # HF fast tokenizers are thread-safe.
    def _process_text(source):
        text, pair = source
        tokenized, given, own_labels = not isinstance(text, str), None, False
        if tokenized:
            encoded, given, own_labels = text
        else:
            encoded = encode_mlx_text(tokenizer, text)
        # Mirror `_prepare_dataset`'s EOS contract; mismatch desyncs labeled vs unlabeled.
        if not tokenized and append_eos and eos_id is not None and (not encoded or encoded[-1] != eos_id):
            encoded.append(eos_id)
        history = 0
        if pair is not None:
            history = _mlx_prompt_length_in_text(tokenizer, pair, text, encoded, dataset_text_field=dataset_text_field)
            if history is None:
                # Another text beside the pair: train the pair, as without response masking.
                encoded, kept = _tokenize_mlx_prompt_completion_row(
                    tokenizer, pair, dataset_text_field=dataset_text_field, append_eos=append_eos, completion_only_loss=True,
                )
                history = next((i for i, label in enumerate(kept) if label != -100), len(kept))
        cut = encoded[:max_seq_length]
        if len(cut) < 2:
            return None
        if own_labels:
            return (cut, given[:max_seq_length], 0)
        labels, left_out = _mask_row(cut)
        if len(encoded) > len(cut) and finds_lost_reasoning:
            # Only the end of a chat tells which of its answers lost their reasoning.
            whole, left_out = _mask_row(encoded)
            labels = [label if kept != -100 else -100 for label, kept in zip(labels, whole)]
        if given is not None:
            labels = [-100 if own == -100 else label for label, own in zip(labels, given)]
        if history:
            labels = [-100] * min(history, len(labels)) + list(labels[history:])
        return (cut, labels, left_out)

    # Truncation can leave a row all -100, and mean cross_entropy is NaN on 0/0.
    def _has_valid_labels(labels):
        # Loss supervises labels[1:] (causal shift), so the first label never trains.
        return any(label != -100 for label in labels[1:])

    max_workers = min(4, os.cpu_count() or 1)
    all_items = []
    left_out_counts = []
    n_before_filter = 0
    n_removed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        for result in executor.map(_process_text, all_texts):
            if result is not None:
                n_before_filter += 1
                left_out_counts.append(result[2])
                if _has_valid_labels(result[1]):
                    all_items.append(result[:2])
                else:
                    n_removed += 1
    if not _told_lost_reasoning:
        _tell_lost_reasoning(left_out_counts)

    if n_removed > 0:
        print(
            f"Unsloth: Removed {n_removed} out of {n_before_filter} samples "
            f"from {dataset_name} where all labels were -100 "
            f"(no response found after truncation). "
            f"This prevents NaN loss during training."
        )

    if not all_items:
        raise ValueError(
            "No training data found after tokenization. "
            "Check your dataset, formatting_func and max_seq_length."
            + (f" None of the {n_removed} rows of {dataset_name} has an answer to train "
               f"in its first {max_seq_length} tokens." if n_removed else "")
        )

    # Order must match create_ordered_batches so train_on_responses_only sees the same stream.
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
            # Reseeded per epoch as in create_ordered_batches; a None seed must be normalized before the add.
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
    # A None seed is normalized so that it stays deterministic.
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

        if not _order_requested:
            rng.shuffle(epoch_schedule)
        for batch_indices, padded_len in epoch_schedule:
            schedule.append(batch_indices)
            widths.append(padded_len)
        # One dataset pass, before truncation to num_batches.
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

    # Summed before deciding, so every rank reaches this collective and all raise together.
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
    # Plan metadata only; processor work or materialization first can strand peers on failure.
    seen_bad, seen_good = batches.supervision_counts(max_check)

    # All ranks must reach this collective, so the early return comes after it.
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


def _rows_have_labels(dataset):
    names = getattr(dataset, "column_names", None)
    if not isinstance(names, (list, tuple)):
        sized = hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__")
        if not sized and _is_mlx_lazy_text_source(dataset):
            return False
        names = next(iter(dataset), None)
        if not isinstance(names, collections.abc.Mapping):
            return False
    return "input_ids" in names and "labels" in names


def _label_rows(trainer, dataset, **options):
    args = trainer.args
    config = getattr(trainer.model, "_config", {})
    return _create_labeled_batches(
        dataset=dataset,
        tokenizer=trainer._mlx_response_mask_tokenizer,
        mask_fn=trainer._mlx_response_mask_fn,
        max_seq_length=args.max_seq_length,
        formatting_func=trainer.formatting_func,
        dataset_text_field=args.dataset_text_field,
        seed=args.seed,
        chat_template=getattr(args, "chat_template", None),
        model_name=getattr(trainer.model, "_hf_repo", None),
        model_type=config.get("model_type") if isinstance(config, dict) else None,
        append_eos=bool(getattr(args, "append_eos", True)),
        preserve_dataset_order=bool(getattr(args, "preserve_dataset_order", False)),
        return_dataset=True,
        comm_group=getattr(trainer, "distributed_world", None),
        return_plan=True,
        completion_only_loss=_text_completion_only_loss_arg(args),
        **options,
    )


def _label_eval_rows(trainer, dataset, name=None):
    args = trainer.args
    return _label_rows(
        trainer, dataset,
        batch_size=getattr(args, "per_device_eval_batch_size", None) or args.per_device_train_batch_size,
        dataset_order=_resolve_text_dataset_order(args, for_training=False),
        distributed_pad_mode="empty",
        dataset_name="eval_dataset" if name is None else f"eval_dataset[{name!r}]",
    )


def _label_train_rows(trainer, keep_labels=False):
    args = trainer.args
    num_epochs = (
        args.num_train_epochs
        if (args.max_steps <= 0 and getattr(args, "num_train_epochs", -1) > 0)
        else None
    )
    batches, trainer.train_dataset = _label_rows(
        trainer, trainer._train_dataset_for_batches(),
        batch_size=args.per_device_train_batch_size,
        num_batches=args.max_steps * args.gradient_accumulation_steps if args.max_steps > 0 else None,
        dataset_order=_resolve_text_dataset_order(args),
        num_epochs=num_epochs,
        grad_accum=args.gradient_accumulation_steps,
        length_sorted_windows=_should_length_sort_windows(
            args, world_size=getattr(trainer, "distributed_world_size", 1),
        ),
        keep_labels=keep_labels,
    )
    # Under DDP the batches are this rank's shard, so counts are reduced across the group.
    _check_all_masked(
        batches,
        comm_group=getattr(trainer, "distributed_world", None),
        world_size=getattr(trainer, "distributed_world_size", 1),
    )
    trainer._prepared_batches_include_epochs = num_epochs is not None
    trainer._batches = batches


def _prepare_response_labeled_eval_batches(trainer, *, sized_only=False):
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

    if isinstance(trainer.eval_dataset, dict):
        # The caller keeps its own splits: a second trainer may train on all tokens.
        trainer.eval_dataset = copy.copy(trainer.eval_dataset)
        if sized_only and any(lazy_splits):
            for key, value in trainer.eval_dataset.items():
                if _is_mlx_lazy_text_source(value):
                    continue
                trainer.eval_dataset[key] = _label_eval_rows(trainer, value, key)[1]
            return False
        eval_batches = {}
        for key, value in trainer.eval_dataset.items():
            eval_batches[key], trainer.eval_dataset[key] = _label_eval_rows(trainer, value, key)
        trainer._eval_splits_labeled = dict(trainer.eval_dataset)
    else:
        eval_batches, trainer.eval_dataset = _label_eval_rows(trainer, trainer.eval_dataset)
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
    """Masks non-response tokens; call after MLXTrainer(...), before trainer.train(); num_proc is ignored."""
    from unsloth_zoo.dataset_utils import (
        train_on_responses_only as _hf_train_on_responses_only,
    )

    config = getattr(trainer, "args", None)
    samples = getattr(config, "lmbda", 0) or (
        getattr(config, "teacher_model_name_or_path", None) and getattr(config, "gkd_lmbda", 0)) or getattr(config, "seq_kd", False)
    if mask_out_tokens and samples and not return_function:
        raise ValueError(
            "Unsloth: mask_out_tokens splits an answer, and on-policy distillation samples after its last masked token: "
            "the student would read the rest of the reference answer as its prompt. Drop mask_out_tokens or set lmbda to 0."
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

    if trainer._is_vlm or getattr(trainer, "_image_prompts", None) is not None:
        trainer._vlm_response_mask_fn = mask_fn
        print("Unsloth: train_on_responses_only enabled (VLM mode).")
    else:
        args = trainer.args
        if args.streaming:
            # A sized dataset skips the lazy branch below and would cache an eager grouped plan.
            _reject_group_by_length(_resolve_text_dataset_order(args), "streaming")
        train_dataset = trainer._train_dataset_for_batches()
        # Kept for rows that are assigned to the trainer later.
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
                    assistant_only_loss=_text_assistant_only_loss_arg(args, trainer._distillation_spec()),
                    max_seq_length=args.max_seq_length,
                )
                trainer.train_dataset = train_dataset
            else:
                train_dataset.set_tokenizer(_tokenizer)
            train_dataset.set_response_mask(mask_fn)
            trainer._batches = None
            trainer._eval_batches_labeled = None
            _prepare_response_labeled_eval_batches(trainer, sized_only=True)
            print("Unsloth: train_on_responses_only enabled (lazy text mode).")
            return trainer

        _label_train_rows(trainer)
        _prepare_response_labeled_eval_batches(trainer, sized_only=bool(args.streaming))

        print(f"Unsloth: train_on_responses_only enabled "
              f"({len(trainer._batches)} batches prepared).")

    return trainer


HEAD_LEARNING_RATE = 1e-4


def _length_grouped_batches(lengths, batch_size, rng):
    # Shuffled so a step mixes lengths; the longest batch goes first so an out-of-memory shows early.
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
    # These names prefix the optimizer state keys in a checkpoint.
    return [(f"{'encoder' if encoder else 'head'}_{'decay' if decay else 'plain'}", optimizer) for (encoder, decay), (_, optimizer) in optimizers.items()]


_EvalPrediction = collections.namedtuple("EvalPrediction", ["predictions", "label_ids"])
_PredictionOutput = collections.namedtuple("PredictionOutput", ["predictions", "label_ids", "metrics"])


def _stack_ragged(arrays):
    # transformers pads what it gathers across batches with -100.
    if arrays[0].ndim < 2:
        return np.concatenate(arrays)
    width, rest = max(array.shape[1] for array in arrays), [(0, 0)] * (arrays[0].ndim - 2)
    return np.concatenate([np.pad(array, [(0, 0), (0, width - array.shape[1]), *rest], constant_values = -100) for array in arrays])


class _MLXStepTrainer:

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
        compute_metrics = None,
        preprocess_logits_for_metrics = None,
    ):
        patch_datasets_missing_video_reader()
        self.compute_metrics, self.preprocess_logits_for_metrics = compute_metrics, preprocess_logits_for_metrics
        self.model = model
        # A copy: callbacks read greater_is_better off the arguments as a real boolean.
        self.args = copy.copy(args) if args is not None else MLXTrainingConfig()
        self.args.greater_is_better = _resolve_greater_is_better(self.args)
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.pad_token_id = pad_token_id
        self.head_learning_rate = head_learning_rate
        self.state = _MLXTrainerState()
        self.control = _MLXTrainerControl()
        self.callback_handler = _MLXCallbackHandler(callbacks or [], model, processing_class, None, None)
        self._report_to = self._report_handles = (None, None)

    def _resolve_warmup_steps(self, total_steps):
        return MLXTrainer._resolve_warmup_steps(self, total_steps)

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
        # One multiplier scales every group, so an absolute floor follows the encoder's learning rate.
        base = self.args.learning_rate or self.head_learning_rate
        if not base:
            return lambda step: 0.0
        host = copy.copy(self)
        host.args = copy.copy(self.args)
        host.args.learning_rate = base
        schedule = MLXTrainer._build_schedule(host, total_steps)
        return lambda step: float(MLXTrainer._schedule_value(schedule, step)) / base

    def _optimizers(self):
        no_decay = _no_decay_names(self.model)
        groups = {}
        for name, _ in tree_flatten(self.model.trainable_parameters()):
            groups.setdefault((not self._in_head(name), name not in no_decay), []).append(name)
        decay = float(self.args.weight_decay or 0.0)
        return {key: (set(names), self._new_optimizer(decay if key[1] else 0.0)) for key, names in groups.items()}

    def _in_head(self, name):
        return False

    def _new_optimizer(self, weight_decay):
        args = self.args
        name = _normalize_mlx_optimizer_name(self.args.optim)
        if name == "adamw":
            cls = optim.AdamW
        elif name == "adamw_8bit":
            from .optimizers_quantized import QuantizedMomentAdamW as cls
        else:
            raise NotImplementedError(
                f"Unsloth: {type(self).__name__} uses AdamW on MLX (adamw or adamw_8bit), not {self.args.optim!r}."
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
        return cls(learning_rate = 0.0, weight_decay = weight_decay, **kwargs)

    def _event(self, name, **kwargs):
        self.control = self.callback_handler.call_event(name, self.args, self.state, self.control, **kwargs)

    def _log(self, logs):
        self.state.log_history.append({**logs, "step": self.state.global_step})
        self._event("on_log", logs = logs)
        self._report(logs)

    def _report(self, logs):
        on_step, on_eval = self._report_to
        if on_eval and "eval_loss" in logs:
            on_eval(self.state.global_step, logs["eval_loss"], None)
        elif on_step and "learning_rate" in logs:
            on_step(self.state.global_step, self.state.max_steps, logs["loss"], logs["learning_rate"], 0.0, logs["peak_memory_gb"], 0.0, 0, logs.get("grad_norm"))

    def _step(self, compiled = False):
        """`collate(rows)`, calling the result for a loss and gradients, and `losses(batch, outputs)`."""
        raise NotImplementedError

    def _batches(self, order, size, grouped = None):
        batches = grouped or [order[i : i + size] for i in range(0, len(order), size)]
        if getattr(self.args, "dataloader_drop_last", False) and len(batches) > 1 and len(batches[-1]) < size:
            batches.pop()
        return batches

    def _evaluation(self, items, prefix, keep = False):
        model, args, step = self.model, self.args, self._step()
        keep = keep or self.compute_metrics is not None
        size = args.per_device_eval_batch_size or args.per_device_train_batch_size
        was_training, started = model.training, time.time()
        model.eval()
        total, rows, outputs = 0.0, 0, ([], [])
        try:
            for batch in self._batches(list(range(len(items))), size):
                loss, count, *arrays = step.losses(step.collate([items[i] for i in batch]), keep)
                # As in transformers, a batch's loss is its mean, and batches weigh by their rows.
                total, rows = total + loss.item() / count * len(batch), rows + len(batch)
                if keep:
                    logits, targets = (() if value is None else np.array(value.astype(mx.float32)) for value in arrays)
                    if self.preprocess_logits_for_metrics is not None:
                        logits = np.asarray(self.preprocess_logits_for_metrics(logits, targets))
                    outputs[0].append(logits)
                    outputs[1].append(targets)
        finally:
            model.train(was_training)
        predictions = _stack_ragged(outputs[0]) if keep else None
        labels = (() if isinstance(outputs[1][0], tuple) else _stack_ragged(outputs[1])) if keep else None
        metrics = {}
        if self.compute_metrics is not None:
            for name, value in self.compute_metrics(_EvalPrediction(predictions, labels)).items():
                metrics[name if name.startswith(f"{prefix}_") else f"{prefix}_{name}"] = value
        # Set after the metrics, as transformers does, so compute_metrics cannot replace the loss.
        runtime = time.time() - started
        metrics.update({f"{prefix}_loss": total / rows, f"{prefix}_runtime": runtime, f"{prefix}_samples_per_second": len(items) / runtime if runtime else 0.0})
        return metrics, predictions, labels

    def evaluate(self, eval_dataset = None, metric_key_prefix = "eval"):
        items = self.eval_dataset if eval_dataset is None else eval_dataset
        metrics = {**self._evaluation(items, metric_key_prefix)[0], "epoch": self.state.epoch}
        self._log(metrics)
        self._event("on_evaluate", metrics = metrics)
        # Runs after the callbacks: early stopping compares with the best before this evaluation.
        self._update_callback_best_metric(metrics)
        return metrics

    def predict(self, test_dataset, metric_key_prefix = "test"):
        metrics, predictions, labels = self._evaluation(test_dataset, metric_key_prefix, keep = True)
        self._event("on_predict", metrics = metrics)
        return _PredictionOutput(predictions, labels, metrics)

    def _save_checkpoint(self, optimizers):
        import shutil
        import tempfile

        state, args = self.state, self.args
        folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if folder.exists() and not (folder / "trainer_state.json").is_file():
            raise ValueError(f"Unsloth: {folder} exists and is not a training checkpoint, so it is not replaced; train into another output_dir.")
        folder.parent.mkdir(parents = True, exist_ok = True)
        # Staged and renamed so an interrupted save leaves nothing that looks like a checkpoint.
        staging = Path(tempfile.mkdtemp(dir = folder.parent, prefix = f".{folder.name}-"))
        try:
            getattr(self.model, "save_checkpoint", lambda folder: save_trainable(self.model, folder))(staging)
            moments = {f"{group}.{name}": value for group, optimizer in _optimizer_states(optimizers) for name, value in tree_flatten(optimizer.state)}
            mx.save_safetensors(str(staging / "optimizer_state.safetensors"), moments)
            if state.best_global_step == state.global_step:
                state.best_model_checkpoint = str(folder)
            (staging / "trainer_state.json").write_text(json.dumps(asdict(state), indent = 2, default = float), encoding = "utf-8")
            # The run that was resumed may have left a checkpoint for this step.
            shutil.rmtree(folder, ignore_errors = True)
            os.replace(staging, folder)
        finally:
            shutil.rmtree(staging, ignore_errors = True)
        best = state.best_model_checkpoint
        _prune_stale_checkpoints(args.output_dir, args.save_total_limit, keep_step = int(best.rpartition("-")[2]) if best else None)
        self._event("on_save")

    def _load_model(self, folder):
        getattr(self.model, "load_checkpoint", lambda folder: load_trainable(self.model, folder))(folder)

    def _resume(self, folder, optimizers):
        """`folder=True` resumes from the newest checkpoint in `output_dir`."""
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
        # MLX caches freed buffers by size, so without a cap every distinct batch shape grows the cache.
        args = self.args
        # The memory, wired and explicit cache caps are MLXTrainer's, under the same switches.
        self._limits = limits = types.SimpleNamespace(args = args, _bytes_to_gb = MLXTrainer._bytes_to_gb, model = self.model)
        self._cache_follows_peak = getattr(args, "cache_limit_gb", None) is None and not getattr(args, "disable_memory_limits", False)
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
            self._report_to, self._report_handles = reporters._report_to_callbacks, reporters._report_to_handles
            with getattr(self.model, "training_run", contextlib.nullcontext)(), whole_lora_sums():
                return self._train(resume_from_checkpoint)
        finally:
            self._report_to = self._report_handles = (None, None)
            for handle, close in zip(reporters._report_to_handles, ("finish", "close")):
                if handle is not None:
                    with contextlib.suppress(Exception):
                        getattr(handle, close)()
            if prior is not None:
                mx.set_cache_limit(prior)
            MLXTrainer._restore_memory_limits(limits)

    def _epoch_batches(self, epoch):
        order = list(range(len(self.train_dataset)))
        random.Random(self.args.seed + epoch).shuffle(order)
        return self._batches(order, self.args.per_device_train_batch_size)

    def _accumulation(self):
        return max(1, self.args.gradient_accumulation_steps)

    def _rows(self, batch, epoch):
        return [self.train_dataset[i] for i in batch]

    def _train(self, resume = None):
        args, model = self.args, self.model
        batch_size = args.per_device_train_batch_size
        accumulation = self._accumulation()
        steps_per_epoch = math.ceil(len(self._epoch_batches(0)) / accumulation)
        max_steps = args.max_steps if args.max_steps > 0 else math.ceil(args.num_train_epochs * steps_per_epoch)
        multiplier = self._schedule_multiplier(max_steps)
        optimizers = self._optimizers()
        logging_steps, eval_steps = (_resolve_interval_steps(value, max_steps) for value in (args.logging_steps, args.eval_steps))
        eval_strategy = "no" if not self.eval_dataset else self._strategy("eval_strategy", "steps" if eval_steps else "epoch")
        eval_steps, eval_delay = eval_steps or logging_steps, getattr(args, "eval_delay", 0) or 0
        logging_strategy = self._strategy("logging_strategy", "steps")
        save_steps = _resolve_interval_steps(getattr(args, "save_steps", 0), max_steps)
        save_strategy = self._strategy("save_strategy", "steps" if save_steps else "no")
        if save_strategy == "best":
            raise NotImplementedError(f'Unsloth: {type(self).__name__} on MLX has no save_strategy = "best"; save on "steps" or "epoch" with load_best_model_at_end.')
        # As transformers requires: the best evaluation has to be of a state that was also saved.
        aligned = save_strategy == eval_strategy != "no" and (save_strategy != "steps" or eval_steps and save_steps % eval_steps == 0)
        if getattr(args, "load_best_model_at_end", False) and not aligned:
            raise ValueError("Unsloth: load_best_model_at_end needs eval_strategy and save_strategy to match, with save_steps a multiple of eval_steps.")

        compiled = getattr(args, "compile", True) and getattr(args, "compile_mode", None) != "eager"
        step = self._step(compiled)
        max_grad_norm, max_grad_value, max_grad_leaf_norm, _ = _resolve_mlx_grad_clipping(args)

        # Each run counts from zero, so a trainer can train again.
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
        # Seeded so dropout draws do not depend on what the process drew before.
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
            accumulated, losses, window = None, [], 0
            for index, batch in enumerate(batches):
                if index < skipped * accumulation:
                    continue
                loss, grads = step(step.collate(self._rows(batch, epoch)))
                share = len(batch) / batch_size if accumulation > 1 else 1
                if share != 1:
                    loss, grads = loss * share, tree_map(lambda g: g * share, grads)
                window += share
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
                step_loss = sum(losses) / window
                grads = tree_map(lambda g: g / window, accumulated)
                grad_norm = None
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
                accumulated, losses, window = None, [], 0

                state.global_step += 1
                state.epoch = epoch + (index + 1) / len(batches)
                logged_loss, logged_steps, total_loss = logged_loss + step_loss, logged_steps + 1, total_loss + step_loss
                self._event("on_step_end")
                first = getattr(args, "logging_first_step", False) and state.global_step == 1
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


class MLXDecisionTrainer(_MLXStepTrainer):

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
        self._reference = None
        if kl_weight:
            if not hasattr(model, "kl_reference"):
                raise NotImplementedError("Unsloth: kl_weight needs a Clef decision model.")
            self._reference = (model.kl_reference(), float(kl_weight))
        self._permute = getattr(model, "permuted_item", None) if permute_fields else None
        objective = tuple(float(value or 0.0) for value in (label_smoothing, brier_weight, ordinal_weight))
        self.objective = objective if any(objective) else None
        super().__init__(
            model, args, train_dataset, eval_dataset, pad_token_id = pad_token_id,
            head_learning_rate = HEAD_LEARNING_RATE if head_learning_rate is None else head_learning_rate,
            callbacks = callbacks, processing_class = processing_class,
            compute_metrics = compute_metrics, preprocess_logits_for_metrics = preprocess_logits_for_metrics,
        )

    def _in_head(self, name):
        return not name.startswith("encoder.")

    def _step(self, compiled = False):
        from .decision import _MarkerStep

        build = getattr(self.model, "decision_step", None)
        if build:
            return build(compiled, self.objective, self._reference)
        return _MarkerStep(self.model, self.pad_token_id, compiled, self.objective)

    def _epoch_batches(self, epoch):
        args, lengths = self.args, [len(item["input_ids"]) for item in self.train_dataset]
        rng = random.Random(args.seed + epoch)
        size, accumulation = args.per_device_train_batch_size, max(1, args.gradient_accumulation_steps)
        if accumulation > 1 and not hasattr(self.model, "decision_step"):
            return self._batches(None, size, _length_grouped_batches(lengths, size, rng))
        # With one micro-batch per step, length grouping would make each step one question type.
        order = list(range(len(lengths)))
        rng.shuffle(order)
        if accumulation > 1:
            order.insert(0, order.pop(order.index(max(order, key = lengths.__getitem__))))
        batches = self._batches(order, size)
        # Clef and d1 run one record at a time: micro-batches would save no memory and skew a question's weight.
        return [sum(batches[i : i + accumulation], []) for i in range(0, len(batches), accumulation)]

    def _accumulation(self):
        return 1 if hasattr(self.model, "decision_step") else super()._accumulation()

    def _rows(self, batch, epoch):
        rows = super()._rows(batch, epoch)
        if self._permute:
            # Seeded by epoch and record so a resumed run permutes each record identically.
            rows = [self._permute(row, random.Random(f"{self.args.seed}-{epoch}-{i}")) for row, i in zip(rows, batch)]
        return rows
