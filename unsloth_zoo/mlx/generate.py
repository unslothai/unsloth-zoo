# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Batched generation primitives for training-resident MLX models."""

from __future__ import annotations

import ast
import asyncio
import collections
import contextvars
import copy
import functools
import importlib
import inspect
import itertools
import textwrap
import math
import os
import sys
import threading
import types
import warnings
import weakref
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from numbers import Integral, Real
from typing import Any, Callable, Iterator, Literal, Sequence


_TEXT_EVENT_FIELDS = frozenset(("uid", "token", "logprobs", "finish_reason"))


def _installed_mlx_lm_version() -> str:
    """Name the installed mlx-lm, or an unversioned phrase if metadata is unusable."""

    try:
        from importlib.metadata import version

        installed = version("mlx-lm")
    except Exception:
        installed = None
    if not isinstance(installed, str) or not installed.strip():
        return "the installed mlx-lm"
    return f"mlx-lm {installed.strip().splitlines()[0]}"


def _current_async_task():
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None


class _GenerationModeLock:
    """Thread-reentrant lock that rejects unsafe same-thread task overlap."""

    def __init__(self):
        self._lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._owner_thread = None
        self._owner_task = None
        self._depth = 0

    def acquire(self, blocking=True, timeout=-1):
        owner_thread = threading.get_ident()
        owner_task = _current_async_task()
        with self._state_lock:
            if (
                self._depth
                and self._owner_thread == owner_thread
                and self._owner_task is not owner_task
            ):
                raise RuntimeError(
                    "generation_mode contexts from different async tasks cannot "
                    "overlap on the same thread."
                )
        acquired = (
            self._lock.acquire(blocking)
            if timeout == -1
            else self._lock.acquire(blocking, timeout)
        )
        if not acquired:
            return False
        with self._state_lock:
            if self._depth == 0:
                self._owner_thread = owner_thread
                self._owner_task = owner_task
            self._depth += 1
        return True

    def release(self):
        owner_thread = threading.get_ident()
        owner_task = _current_async_task()
        with self._state_lock:
            if (
                not self._depth
                or self._owner_thread != owner_thread
                or self._owner_task is not owner_task
            ):
                raise RuntimeError("generation_mode lock released by a non-owner.")
            self._depth -= 1
            if self._depth == 0:
                self._owner_thread = None
                self._owner_task = None
        self._lock.release()


_GENERATION_MODE_LOCK = _GenerationModeLock()
_GENERATION_MODE_DEPTH = 0
_GENERATION_LIMIT_SNAPSHOT: dict[str, int] | None = None
_LIMIT_LOCK = threading.Lock()
_WIRED_USERS = 0
_WIRED_BEFORE = 0


_KV_QUANT_CONTROLS = ("kv_bits", "kv_group_size", "kv_quant_scheme", "quantized_kv_start")


@dataclass(frozen=True)
class SamplingParams:
    """Sampling controls understood by mlx-lm's sampler factory."""

    temperature: float = 0.0
    top_p: float = 0.0
    top_k: int = 0
    min_p: float = 0.0
    seed: int | None = None

    def __post_init__(self):
        temperature = float(self.temperature)
        top_p = float(self.top_p)
        min_p = float(self.min_p)
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, Integral):
                raise TypeError("seed must be an integer or None.")
            object.__setattr__(self, "seed", int(self.seed) % (2**64))
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be a finite value >= 0.")
        if not math.isfinite(top_p) or not 0 <= top_p <= 1:
            raise ValueError("top_p must be a finite value between 0 and 1.")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, Integral):
            raise TypeError("top_k must be an integer.")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0.")
        if not math.isfinite(min_p) or not 0 <= min_p <= 1:
            raise ValueError("min_p must be a finite value between 0 and 1.")
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "top_p", top_p)
        object.__setattr__(self, "top_k", int(self.top_k))
        object.__setattr__(self, "min_p", min_p)


@dataclass(frozen=True)
class GenerationDefaults:
    """Generation options; draw_filter shapes only the draw, so logprob_arrays record the rows before it."""

    max_tokens: int = 256
    sampling: SamplingParams = field(default_factory=SamplingParams)
    stop_strings: tuple[str, ...] = ()
    prefill_batch_size: int = 8
    completion_batch_size: int = 32
    max_kv_size: int | None = None
    kv_bits: float | None = None
    kv_group_size: int | None = None
    kv_quant_scheme: str | None = None
    quantized_kv_start: int | None = None
    stop_token_ids: tuple[int, ...] | None = None
    prefill_step_size: int | None = None  # None: the runtime's own
    token_ids_only: bool = False
    logprob_arrays: bool = False
    logits_warp: Callable[[Any], Any] | None = None
    batched_draws: bool = False
    share_prompt_prefill: bool = False
    logprob_top_k: int = 0
    draw_filter: Callable[[Any], Any] | None = None

    def __post_init__(self):
        _validate_positive_int(self.max_tokens, "defaults.max_tokens")
        for name in ("logits_warp", "draw_filter"):
            if getattr(self, name) is not None and not callable(getattr(self, name)):
                raise TypeError(f"defaults.{name} must be callable.")
        if self.draw_filter is not None and not self.logprob_arrays:
            raise ValueError("defaults.draw_filter needs logprob_arrays.")
        for name in ("token_ids_only", "logprob_arrays", "batched_draws", "share_prompt_prefill"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"defaults.{name} must be a bool.")
        _validate_positive_int(
            self.prefill_batch_size,
            "defaults.prefill_batch_size",
        )
        _validate_positive_int(
            self.completion_batch_size,
            "defaults.completion_batch_size",
        )
        if not (isinstance(self.logprob_top_k, Integral) and not isinstance(self.logprob_top_k, bool) and self.logprob_top_k == 0):
            _validate_positive_int(self.logprob_top_k, "defaults.logprob_top_k")
            if not self.logprob_arrays:
                raise ValueError("defaults.logprob_top_k needs logprob_arrays.")
        if self.max_kv_size is not None:
            _validate_positive_int(self.max_kv_size, "defaults.max_kv_size")
        if self.prefill_step_size is not None:
            _validate_positive_int(self.prefill_step_size, "defaults.prefill_step_size")
            object.__setattr__(self, "prefill_step_size", int(self.prefill_step_size))
        if self.kv_bits is not None:
            if isinstance(self.kv_bits, bool) or not isinstance(self.kv_bits, Real):
                raise TypeError("defaults.kv_bits must be a number.")
            if not math.isfinite(self.kv_bits) or self.kv_bits <= 0:
                raise ValueError("defaults.kv_bits must be a finite positive number.")
        if self.kv_group_size is not None:
            _validate_positive_int(self.kv_group_size, "defaults.kv_group_size")
        if self.kv_quant_scheme is not None and not isinstance(self.kv_quant_scheme, str):
            raise TypeError("defaults.kv_quant_scheme must be a string.")
        if self.quantized_kv_start is not None:
            if isinstance(self.quantized_kv_start, bool) or not isinstance(
                self.quantized_kv_start, Integral
            ):
                raise TypeError("defaults.quantized_kv_start must be an integer.")
            if self.quantized_kv_start < 0:
                raise ValueError("defaults.quantized_kv_start must not be negative.")
        if not isinstance(self.sampling, SamplingParams):
            raise TypeError("defaults.sampling must be SamplingParams.")
        stops = _normalize_stop_strings(self.stop_strings)
        if stops and self.token_ids_only:
            raise ValueError("stop_strings cut decoded text, which token_ids_only does not decode.")
        if self.stop_token_ids is not None:
            try:
                stop_ids = tuple(self.stop_token_ids)
            except TypeError as exc:
                raise TypeError(
                    "defaults.stop_token_ids must be a sequence of token ids."
                ) from exc
            if any(
                isinstance(token, bool) or not isinstance(token, Integral) or token < 0
                for token in stop_ids
            ):
                raise ValueError(
                    "defaults.stop_token_ids must hold non-negative integer ids."
                )
            object.__setattr__(
                self, "stop_token_ids", tuple(dict.fromkeys(map(int, stop_ids))),
            )
        object.__setattr__(self, "max_tokens", int(self.max_tokens))
        object.__setattr__(self, "prefill_batch_size", int(self.prefill_batch_size))
        object.__setattr__(
            self,
            "completion_batch_size",
            int(self.completion_batch_size),
        )
        if self.max_kv_size is not None:
            object.__setattr__(self, "max_kv_size", int(self.max_kv_size))
        object.__setattr__(self, "stop_strings", stops)


@dataclass(frozen=True)
class GenerationRequest:
    """audio and videos need vision models; never share logits_processors between rows, since they keep state."""

    prompt: str | None = None
    prompt_token_ids: Sequence[int] | None = None
    image: Any | None = None
    audio: Any | None = None
    max_tokens: int | None = None
    sampling: SamplingParams | None = None
    logits_processors: Sequence[Callable[[Any, Any], Any]] | None = None
    prompt_cache_state: Any | None = None
    vision_inputs: Mapping[str, Any] | None = None
    drafts: bool = True
    videos: Sequence[str | os.PathLike] | None = None
    fps: float | None = None
    prompt_progress: Callable[[int, int, int], None] | None = None
    logprobs: bool = True

    def __post_init__(self):
        state = self.prompt_cache_state
        if state is not None and not all(
            callable(getattr(state, name, None)) for name in ("open", "checkpoint")
        ):
            raise TypeError("prompt_cache_state must provide open() and checkpoint().")
        if self.prompt_progress is not None and not callable(self.prompt_progress):
            raise TypeError("prompt_progress must be callable.")
        if self.logits_processors is None:
            return
        try:
            processors = tuple(self.logits_processors)
        except TypeError as exc:
            raise TypeError(
                "logits_processors must be a sequence of callables."
            ) from exc
        if any(not callable(processor) for processor in processors):
            raise TypeError("Every logits processor must be callable.")
        object.__setattr__(self, "logits_processors", processors)


@dataclass(frozen=True)
class GenerationResult:

    token_ids: list[int]
    text: str
    logprobs: list[float]
    finish_reason: Literal["stop", "length", "stop_string"]
    stop_match: str | None = None
    prompt_token_count: int = 0
    cached_token_count: int = 0
    # Speculative decoding: tokens the reply's drafts proposed, and how many the target accepted.
    draft_tokens: int = 0
    accepted_draft_tokens: int = 0
    logprob_array: Any = None
    # (ids, log-probs), [len(logprob_array), k], in no order; id -1 / -inf where the vocabulary is narrower than k.
    logprob_head: Any = None
    stop_token_id: int | None = None


def _validate_positive_int(value: Any, name: str):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")


def _normalize_stop_strings(stop_strings: Sequence[str] | str | None) -> tuple[str, ...]:
    if stop_strings is None:
        return ()
    if isinstance(stop_strings, str):
        stop_strings = (stop_strings,)
    try:
        stops = tuple(stop_strings)
    except TypeError as exc:
        raise TypeError("stop_strings must be a string or a sequence of strings.") from exc
    if any(not isinstance(stop, str) for stop in stops):
        raise TypeError("Every stop string must be a string.")
    if any(not stop for stop in stops):
        raise ValueError("Stop strings must not be empty.")
    return tuple(dict.fromkeys(stops))


def _validated_prompt_ids(request: GenerationRequest, index: int) -> tuple[int, ...]:
    try:
        prompt_ids = list(request.prompt_token_ids)
    except TypeError as exc:
        raise TypeError(
            f"requests[{index}].prompt_token_ids must be a sequence "
            "of integers."
        ) from exc
    if not prompt_ids:
        raise ValueError(
            f"requests[{index}].prompt_token_ids must not be empty."
        )
    if any(
        isinstance(token, bool) or not isinstance(token, Integral)
        for token in prompt_ids
    ):
        raise TypeError(
            f"requests[{index}].prompt_token_ids must contain only "
            "integers."
        )
    return tuple(int(token) for token in prompt_ids)


def _serves_text_images(model) -> bool:
    """An image model loaded through mlx-lm (see ``FastMLXModel``), whose text batches take images."""
    return getattr(model, "_unsloth_supports_images", None) is True and not getattr(model, "_is_vlm_model", False)


def _validate_text_requests(
    requests: Sequence[GenerationRequest],
    defaults: GenerationDefaults,
    takes_images: bool = False,
) -> list[GenerationRequest]:
    validated = list(requests)
    for index, request in enumerate(validated):
        if not isinstance(request, GenerationRequest):
            raise TypeError(f"requests[{index}] must be GenerationRequest.")
        has_prompt = request.prompt is not None
        has_ids = request.prompt_token_ids is not None
        if has_prompt == has_ids:
            raise ValueError(
                f"requests[{index}] must provide exactly one of prompt or "
                "prompt_token_ids."
            )
        if has_prompt and not isinstance(request.prompt, str):
            raise TypeError(f"requests[{index}].prompt must be a string.")
        if has_prompt and not request.prompt:
            raise ValueError(f"requests[{index}].prompt must not be empty.")
        if has_ids:
            validated[index] = replace(
                request,
                prompt_token_ids=_validated_prompt_ids(request, index),
            )
        if request.max_tokens is not None:
            _validate_positive_int(request.max_tokens, f"requests[{index}].max_tokens")
        if request.sampling is not None and not isinstance(
            request.sampling, SamplingParams
        ):
            raise TypeError(f"requests[{index}].sampling must be SamplingParams.")
        if request.audio is not None or request.videos or (request.image is not None and not takes_images) or request.vision_inputs is not None:
            raise ValueError(
                f"requests[{index}] includes media, but text models accept "
                "text prompts only."
            )
        if request.image is not None and has_ids:
            raise ValueError(
                f"requests[{index}] gives token ids with an image; only the "
                "processor can place image tokens, so send a rendered prompt."
            )
        if isinstance(request.image, os.PathLike):
            validated[index] = replace(validated[index], image=os.fspath(request.image))
        if request.prompt_cache_state is not None:
            raise ValueError(
                f"requests[{index}] carries a prompt_cache_state, which only a vision "
                "BatchStream row takes."
            )
    _validate_text_defaults(defaults)
    return validated


def _validate_text_defaults(defaults: GenerationDefaults) -> None:
    refused_kv = [
        name for name in _KV_QUANT_CONTROLS if getattr(defaults, name) is not None
    ]
    if refused_kv:
        raise ValueError(
            f"{' and '.join(refused_kv)} are not forwarded by this engine's "
            f"mlx-lm text path (installed: {_installed_mlx_lm_version()}); "
            "omit these controls."
        )


def _kv_quant_options(defaults: GenerationDefaults) -> dict:
    """The caller's KV-quant controls, which validation has already vetted."""
    return {
        name: getattr(defaults, name)
        for name in _KV_QUANT_CONTROLS
        if getattr(defaults, name) is not None
    }


def _prefill_step_option(defaults: GenerationDefaults, *, model = None) -> dict:
    """Supported prefill size, bounded by the loaded model's automatic memory plan."""
    if defaults.prefill_step_size is None:
        return {}
    return {"prefill_step_size": capped_prefill_step(model, defaults.prefill_step_size)}


def capped_prefill_step(model, step):
    """``step``, capped to the widest prefill ``model``'s automatic offload plan fits (warned once)."""
    limit = getattr(model, "_unsloth_auto_prefill_step", None)
    if limit is None or step is None or step <= limit:
        return step
    if not getattr(model, "_unsloth_auto_prefill_warned", False):
        object.__setattr__(model, "_unsloth_auto_prefill_warned", True)
        warnings.warn(
            f"Unsloth: capping requested prefill_step_size={step} to {limit} "
            "to stay within this model's automatic offload memory plan.",
            UserWarning, stacklevel=3,
        )
    return limit


def _batch_kv_quant_options(defaults: GenerationDefaults) -> dict:
    """mlx-vlm's default start (5000) would leave a shorter batch unquantized, so TurboQuant starts at 0."""
    options = _kv_quant_options(defaults)
    if "quantized_kv_start" not in options and _vlm_turboquant(defaults):
        options["quantized_kv_start"] = 0
    return options


def _vlm_turboquant(defaults: GenerationDefaults) -> bool:
    """Whether these controls make mlx-vlm build a turboquant cache."""
    if defaults.kv_bits is None:
        return False
    try:
        return bool(_resolve_vlm_batch_module().turboquant_enabled(
            defaults.kv_bits, defaults.kv_quant_scheme))
    except Exception:
        return False


def _vlm_kv_controls_refused(defaults: GenerationDefaults) -> list[str]:
    """The KV-quant controls set here that mlx-vlm would drop rather than apply."""
    requested = [
        name for name in _KV_QUANT_CONTROLS if getattr(defaults, name) is not None
    ]
    if not requested:
        return []
    refused = []
    scheme = defaults.kv_quant_scheme
    if scheme is not None and scheme not in _vlm_kv_quant_schemes():
        # Any other name quietly resolves to uniform.
        refused.append("kv_quant_scheme")
    if defaults.kv_bits is None:
        # Every other control reads off kv_bits, so without it none of them build anything.
        refused += [name for name in requested if name != "kv_bits" and name not in refused]
        return refused
    turbo = _vlm_turboquant(defaults)
    # A turboquant cache takes no group size; quantized_kv_start gates only a turboquant cache.
    dropped = ["kv_group_size"] if turbo else ["quantized_kv_start"]
    if turbo and scheme is not None and scheme != "turboquant":
        dropped.append("kv_quant_scheme")
    refused += [name for name in dropped if name in requested and name not in refused]
    return refused


def _vlm_kv_quant_schemes() -> tuple[str, ...]:
    """The scheme names the installed mlx-vlm resolves."""
    try:
        from mlx_vlm import kv_quant

        return (kv_quant.UNIFORM_SCHEME, kv_quant.TURBOQUANT_SCHEME)
    except Exception:
        return ("uniform", "turboquant")


def vlm_batch_adds_special_tokens(model, processor) -> bool:
    """Whether to add special tokens; Gemma with a chat template writes <bos> itself, so False there."""
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    try:
        from mlx_vlm.utils import should_add_special_tokens
    except ImportError:
        should_add_special_tokens = None
    if callable(should_add_special_tokens):
        return should_add_special_tokens(model_type, processor)
    if model_type in ("gemma3", "gemma3n", "gemma4", "gemma4_unified"):
        tokenizer = getattr(processor, "tokenizer", None)
        return (getattr(processor, "chat_template", None) or getattr(tokenizer, "chat_template", None)) is None
    return True


def _vlm_quantized_cache_gap(model, defaults: GenerationDefaults) -> str | None:
    """Why mlx-vlm would refuse to quantize this batch cache, or None; it refuses only after admitting rows."""
    if defaults.kv_bits is None:
        return None
    make_cache = getattr(getattr(model, "language_model", model), "make_cache", None)
    if not callable(make_cache):
        return None
    try:
        from mlx_vlm.models.cache import should_quantize_kv_layer
    except ImportError:
        # mlx-vlm before 0.6.6 inlines this rule in generate/ar.py; keep the two in sync.
        def should_quantize_kv_layer(index, count):
            return True if count <= 2 else index < count - 1
    try:
        entries = list(make_cache())
    except Exception:
        return None
    for index, entry in enumerate(entries):
        if hasattr(entry, "to_batch") and should_quantize_kv_layer(index, len(entries)):
            return (
                f"{type(entry).__name__} keeps model-specific cache state that "
                f"{_installed_mlx_vlm_version()} cannot quantize across a batch; "
                "omit kv_bits."
            )
    return None


def _shared_prompt_key(request: GenerationRequest, row: int):
    """Rows holding the same token ids and the same vision-inputs object share one prompt; anything else is its own."""
    if request.prompt_token_ids is None or request.vision_inputs is None:
        return row
    return tuple(request.prompt_token_ids), id(request.vision_inputs)


def _unpadded_lengths(mask) -> list[int] | None:
    """mlx-vlm left-pads prefill batches, so the padded width overstates a shorter row's prompt."""
    if mask is None:
        return None
    try:
        return [int(n) for n in mask.sum(axis=-1).tolist()]
    except Exception:
        return None


def _embedded_columns(embeds, tokens: int) -> int:
    """Columns one row's embedding fills: a splicing model (FastVLM) fills more than its ids."""
    shape = getattr(embeds, "shape", None)
    return int(shape[1]) if shape is not None and len(shape) > 1 else tokens


# A vision batch takes media-free rows as prompt_token_ids, which earlier releases refused.
VLM_TOKEN_ID_PROMPTS = True


def _validate_vlm_requests(
    requests: Sequence[GenerationRequest],
    defaults: GenerationDefaults,
    *,
    prepared: bool = False,
) -> list[GenerationRequest]:
    validated = list(requests)
    for index, request in enumerate(validated):
        if not isinstance(request, GenerationRequest):
            raise TypeError(f"requests[{index}] must be GenerationRequest.")
        has_ids = request.prompt_token_ids is not None
        if (request.prompt is not None) == has_ids:
            raise ValueError(
                f"requests[{index}] must provide exactly one of prompt or "
                "prompt_token_ids."
            )
        if request.vision_inputs is not None:
            if not has_ids:
                raise ValueError(
                    f"requests[{index}].vision_inputs belong to a prompt given as "
                    "prompt_token_ids."
                )
            if not prepared:
                raise ValueError(
                    f"requests[{index}] gives vision_inputs, which a vision model "
                    "takes through generate_batch or stream_batch only."
                )
            if not isinstance(request.vision_inputs, Mapping) or {"input_ids", "attention_mask"} & set(request.vision_inputs):
                raise ValueError(
                    f"requests[{index}].vision_inputs must map the processor's "
                    "outputs other than input_ids and attention_mask."
                )
        if has_ids:
            if request.image is not None or request.audio is not None or request.videos:
                raise ValueError(
                    f"requests[{index}] gives token ids with media; only the "
                    "processor can place media tokens, so send a rendered prompt"
                    + (" or the processor's outputs as vision_inputs." if prepared else ".")
                )
            validated[index] = replace(
                request,
                prompt_token_ids=_validated_prompt_ids(request, index),
            )
        elif not isinstance(request.prompt, str):
            raise TypeError(f"requests[{index}].prompt must be a string.")
        elif not request.prompt:
            raise ValueError(f"requests[{index}].prompt must not be empty.")
        if request.audio is not None and (request.image is not None or request.videos):
            raise ValueError(
                f"requests[{index}] carries audio with other media; batched "
                "vision generation decodes audio on its own."
            )
        if request.audio is not None and defaults.stop_token_ids is not None:
            raise ValueError(
                f"requests[{index}] carries audio, which mlx-vlm decodes on its "
                "own stopping criteria; omit stop_token_ids."
            )
        if request.max_tokens is not None:
            _validate_positive_int(request.max_tokens, f"requests[{index}].max_tokens")
        if request.sampling is not None and not isinstance(
            request.sampling, SamplingParams
        ):
            raise TypeError(f"requests[{index}].sampling must be SamplingParams.")
        if isinstance(request.image, os.PathLike):
            # mlx-vlm's loader opens str paths only.
            validated[index] = replace(request, image=os.fspath(request.image))
        if isinstance(request.videos, (str, bytes, os.PathLike)):
            raise TypeError(f"requests[{index}].videos must be a sequence of clip paths.")
        if request.fps is not None and not request.fps > 0:
            raise ValueError(f"requests[{index}].fps must be positive.")
        if request.videos:
            validated[index] = replace(
                validated[index], videos=tuple(os.fspath(clip) for clip in request.videos)
            )
    _validate_vlm_defaults(defaults, batch=True)
    return validated


def _vision_inputs_layout(inputs):
    def layout(value):
        if isinstance(value, (list, tuple)):
            return "list"
        shape = tuple(getattr(value, "shape", ()))
        if not shape:  # batch-wide metadata (an image token id): rows batch only when it agrees
            return (), value.item() if hasattr(value, "item") else value
        return shape, str(getattr(value, "dtype", type(value).__name__))

    return tuple(sorted((name, layout(value)) for name, value in (inputs or {}).items()))


def _prepared_vlm_inputs(chunk):
    """Scalar and list inputs are taken from the first row: the group key makes them agree."""
    import mlx.core as mx

    input_ids = mx.array([list(request.prompt_token_ids) for request in chunk])
    inputs = {"input_ids": input_ids, "attention_mask": mx.ones(input_ids.shape, dtype=mx.int32)}
    for name, first in (chunk[0].vision_inputs or {}).items():
        values = [request.vision_inputs[name] for request in chunk]
        if not getattr(first, "shape", ()):
            inputs[name] = first
        else:
            inputs[name] = mx.concatenate([mx.array(value) for value in values], axis=0)
    if "images" in inputs:  # as prepare_inputs renames it
        inputs["pixel_values"] = inputs.pop("images")
    return inputs


class _StopIdsCriteria:
    """Stops on exactly the given ids; mlx-vlm's criteria can only add to the EOS set."""

    def __init__(self, ids):
        self.eos_token_ids = list(ids)

    def __call__(self, token) -> bool:
        return token in self.eos_token_ids

    def add_eos_token_ids(self, ids=None):
        if ids is not None:
            self.eos_token_ids.extend([ids] if isinstance(ids, int) else ids)


class _Delegate:
    def __init__(self, target):
        self._target = target

    def __getattr__(self, name):
        if name == "_target":
            raise AttributeError(name)
        return getattr(self._target, name)


def _generation_processor(adapter):
    """Processor view stopping on stop_token_ids alone; shared tokenizer criteria untouched."""
    processor, stop_ids = adapter.processor, adapter.defaults.stop_token_ids
    if stop_ids is None:
        return processor
    tokenizer = _Delegate(getattr(processor, "tokenizer", processor))
    tokenizer.stopping_criteria = _StopIdsCriteria(stop_ids)
    view = _Delegate(processor)
    view.tokenizer = tokenizer
    return view


def _validate_vlm_defaults(defaults: GenerationDefaults, batch: bool = False) -> None:
    if defaults.logprob_arrays and not batch:
        raise ValueError("logprob_arrays is served by batched generation, not a BatchStream, on vision models.")
    if defaults.logprob_arrays and defaults.logits_warp is not None:
        raise ValueError("logprob_arrays on vision models records logits processors' rows, so it takes no logits_warp.")
    if not batch and (defaults.token_ids_only or defaults.batched_draws or defaults.logits_warp or defaults.share_prompt_prefill):
        raise ValueError(
            "token_ids_only, logits_warp, batched_draws and share_prompt_prefill are served by batched generation, not a BatchStream.")
    if defaults.prefill_batch_size > defaults.completion_batch_size:
        # An inverted pair admits none on mlx-vlm, so generation hangs; mlx-lm normalizes it.
        raise ValueError(
            "prefill_batch_size must not exceed completion_batch_size for "
            "batched vision generation (got "
            f"{defaults.prefill_batch_size} > {defaults.completion_batch_size})."
        )
    refused_kv = _vlm_kv_controls_refused(defaults)
    if refused_kv:
        raise ValueError(
            f"{' and '.join(refused_kv)} would be dropped rather than applied by "
            f"{_installed_mlx_vlm_version()}'s batch generator; omit these "
            "controls, or use model.generate."
        )
    if defaults.max_kv_size is not None:
        # No supported BatchGenerator has KV-window control, so refuse, not drop, a memory cap.
        raise ValueError(
            "max_kv_size is not supported for batched vision generation; "
            f"{_installed_mlx_vlm_version()} exposes no KV-window control on "
            "its batch generator. Omit it, or use model.generate."
        )


def _api_shape_error(details: str) -> RuntimeError:
    return RuntimeError(
        "Unsupported mlx-lm batch-generation API shape "
        f"({details}) in {_installed_mlx_lm_version()}. Batched generation "
        "needs a BatchGenerator that streams per-token events, which requires "
        "mlx-lm 0.31.3 or newer; upgrade mlx-lm, or use model.generate for "
        "sequential decoding."
    )


def _probe_text_api(generate_module):
    """Verify the event-level mlx-lm control surface used by this adapter."""

    batch_generator = getattr(generate_module, "BatchGenerator", None)
    generation_batch = getattr(generate_module, "GenerationBatch", None)
    response_type = getattr(generation_batch, "Response", None)
    if batch_generator is None or response_type is None:
        raise _api_shape_error("BatchGenerator or GenerationBatch.Response missing")
    for name in ("insert", "next_generated", "remove", "close"):
        if not callable(getattr(batch_generator, name, None)):
            raise _api_shape_error(f"BatchGenerator.{name} missing")

    try:
        constructor_signature = inspect.signature(batch_generator)
        insert_parameters = inspect.signature(batch_generator.insert).parameters
        insert_signature = inspect.signature(batch_generator.insert)
        next_signature = inspect.signature(batch_generator.next_generated)
        remove_signature = inspect.signature(batch_generator.remove)
        close_signature = inspect.signature(batch_generator.close)
    except AttributeError as exc:
        raise _api_shape_error("required BatchGenerator method missing") from exc
    except (TypeError, ValueError) as exc:
        raise _api_shape_error("BatchGenerator callable signature unavailable") from exc

    required_constructor = {
        "max_tokens",
        "stop_tokens",
        "prefill_batch_size",
        "completion_batch_size",
        "max_kv_size",
    }
    missing_constructor = required_constructor.difference(
        constructor_signature.parameters
    )
    if missing_constructor:
        names = ", ".join(sorted(missing_constructor))
        raise _api_shape_error(f"BatchGenerator constructor missing {names}")
    required_insert = {"prompts", "max_tokens", "samplers", "logits_processors"}
    missing_insert = required_insert.difference(insert_parameters)
    if missing_insert:
        names = ", ".join(sorted(missing_insert))
        raise _api_shape_error(f"BatchGenerator.insert missing {names}")
    try:
        constructor_signature.bind(
            object(),
            max_tokens=1,
            stop_tokens=[],
            prefill_batch_size=1,
            completion_batch_size=1,
            max_kv_size=None,
        )
        insert_signature.bind(
            object(),
            [[1]],
            max_tokens=[1],
            samplers=[None],
            logits_processors=[[]],
        )
        next_signature.bind(object())
        remove_signature.bind(object(), [0])
        close_signature.bind(object())
    except TypeError as exc:
        raise _api_shape_error("BatchGenerator call signatures are incompatible") from exc

    fields = set(getattr(response_type, "__dataclass_fields__", ()))
    if not fields:
        fields = set(getattr(response_type, "__annotations__", ()))
    missing_fields = _TEXT_EVENT_FIELDS.difference(fields)
    if missing_fields:
        names = ", ".join(sorted(missing_fields))
        raise _api_shape_error(f"GenerationBatch.Response missing {names}")


def _probe_sampler_api(sample_utils_module):
    make_sampler = getattr(sample_utils_module, "make_sampler", None)
    if not callable(make_sampler):
        raise _api_shape_error("sample_utils.make_sampler missing")
    try:
        signature = inspect.signature(make_sampler)
    except (TypeError, ValueError) as exc:
        raise _api_shape_error("make_sampler signature unavailable") from exc
    required = {"temp", "top_p", "top_k", "min_p"}
    missing = required.difference(signature.parameters)
    if missing:
        names = ", ".join(sorted(missing))
        raise _api_shape_error(f"make_sampler missing {names}")
    try:
        signature.bind(temp=0.0, top_p=0.0, top_k=0, min_p=0.0)
    except TypeError as exc:
        raise _api_shape_error("make_sampler call signature is incompatible") from exc


def _draws_seeded(sampling: SamplingParams) -> bool:
    return sampling.seed is not None and sampling.temperature != 0


_SAMPLING_ORDER = {"mlx_lm.sample_utils": {
    "make_sampler": "8784a713be333636", "apply_top_p": "00bb7ac00e48507e", "apply_top_k": "7997b762c61a1d8b",
}}


def _ordered_filter(module, params, factory):
    if (not params.temperature or not 0 < params.top_p < 1 or params.min_p or not 0 < params.top_k <= 128
            or module is None or module is not sys.modules.get("mlx_lm.sample_utils")
            or factory is not getattr(module, "make_sampler", None)):
        return None
    import mlx.core as mx
    from .attention import mlx_setting
    from .inference import _bindings_intact, _resolved_bindings

    # On this Metal backend argpartition uses the same stable order as argsort.
    if getattr(mx, "__version__", None) != "0.33.0" or not mx.metal.is_available():
        return None
    if params.top_p < 2 * mx.finfo(mx.float32).smallest_normal:
        return None
    bindings = _resolved_bindings(_SAMPLING_ORDER, report=False)
    if not bindings:
        return None

    from .matmul import filter_16bit, top_p_offset

    def apply(x):
        if (not isinstance(x, mx.array) or x.ndim != 2 or x.shape[0] != 1 or x.shape[1] < 32768
                or x.dtype not in (mx.bfloat16, mx.float16, mx.float32) or mx.default_device() != mx.gpu
                or not mlx_setting("MLX_METAL_RUNTIME_COMPILE", 1) or not _bindings_intact(bindings)):
            return None
        k = params.top_k
        if x.dtype != mx.float32 and x.size < 2**31:
            return filter_16bit(x, params.top_p, k)
        order = mx.argsort(-x, axis=-1)
        ascending = mx.take_along_axis(x, order[..., ::-1], axis=-1)
        cutoff = mx.take_along_axis(ascending, top_p_offset(ascending, params.top_p), axis=-1)
        top = ascending[..., -k:][..., ::-1]
        return mx.put_along_axis(mx.full(x.shape, -mx.inf, dtype=x.dtype), order[..., :k],
                                 mx.where(top < cutoff, -mx.inf, top), axis=-1)

    return apply


def _seeded_sampler(sample_utils_module, params: SamplingParams, ordered=None):
    """``make_sampler``'s chain drawing from a request key instead of global RNG."""
    import mlx.core as mx

    if params.temperature == 0:
        return lambda logprobs: mx.argmax(logprobs, axis=-1)

    stages = []
    if 0 < params.top_p < 1.0:
        stages.append(lambda x: sample_utils_module.apply_top_p(x, params.top_p))
    if params.min_p != 0.0:
        stages.append(lambda x: sample_utils_module.apply_min_p(x, params.min_p, 1))
    if params.top_k > 0:
        stages.append(lambda x: sample_utils_module.apply_top_k(x, params.top_k))

    state = {"key": mx.random.key(params.seed)}

    def sampler(logprobs):
        filtered = ordered(logprobs) if ordered is not None else None
        if filtered is None:
            for stage in stages:
                logprobs = stage(logprobs)
        else:
            logprobs = filtered
        state["key"], subkey = mx.random.split(state["key"])
        return mx.random.categorical(logprobs * (1 / params.temperature), key=subkey)

    return sampler


def _sampler_key(params: SamplingParams):
    return (params.temperature, params.top_p, params.top_k, params.min_p)


def _sampler_for(sample_utils_module, params: SamplingParams, make_sampler):
    ordered = _ordered_filter(sample_utils_module, params, make_sampler)
    if _draws_seeded(params):
        return _seeded_sampler(sample_utils_module, params, ordered)
    stock = make_sampler(
        temp=params.temperature,
        top_p=params.top_p,
        top_k=params.top_k,
        min_p=params.min_p,
    )
    if ordered is None:
        return stock

    def sampler(logprobs):
        filtered = ordered(logprobs)
        if filtered is None:
            return stock(logprobs)
        return sample_utils_module.categorical_sampling(filtered, params.temperature)

    return sampler


def _sequential_history(processor):
    """Shows only the last prompt token onward, so prefill chunking cannot change what a processor sees."""
    state = {"offset": None}

    def _shown(tokens, logits):
        if state["offset"] is None:
            state["offset"] = max(int(tokens.shape[0]) - 1, 0)
        return processor(tokens[state["offset"] :], logits)

    _shown.history_only = getattr(processor, "history_only", False)
    if hasattr(processor, "settle"):
        _shown.settle = lambda tokens: processor.settle(tokens[state["offset"] :])
    return _shown


def _row_processors(request: GenerationRequest) -> list:
    return [_sequential_history(fn) for fn in (request.logits_processors or ())]


@functools.cache
def _mlx_lm_shows_the_prompt() -> bool:
    """mlx-lm 0.32 shows a processor the whole prompt, batched and alone alike."""
    try:
        from importlib.metadata import version
        from packaging.version import Version

        return Version(version("mlx-lm")) >= Version("0.32.0")
    except Exception:
        return True


def _text_row_processors(request: GenerationRequest) -> list:
    if _mlx_lm_shows_the_prompt():
        return list(request.logits_processors or ())
    return _row_processors(request)


def _draw_rows(keys, logprobs, temperature):
    """A row's key and draw as _seeded_sampler; mx.vmap does not match mlx's inverse-CDF draw."""
    import mlx.core as mx

    pairs = mx.vmap(mx.random.split)(keys)
    if not _row_reductions_match(*logprobs.shape):
        drawn = [mx.random.categorical(logprobs[row:row + 1] * (1 / temperature), key=pairs[row, 1])
                 for row in range(logprobs.shape[0])]
        return pairs[:, 0], mx.concatenate(drawn).astype(mx.uint32)
    logits = (logprobs * (1 / temperature)).astype(mx.float32)
    top = logits.max(axis=-1, keepdims=True)
    weights = mx.where(mx.isinf(top), (logits == top).astype(mx.float32), mx.exp(logits - top))
    noise = mx.vmap(lambda key: mx.random.uniform(shape=(1,), key=key))(pairs[:, 1])
    below = mx.cumsum(weights, axis=-1, inclusive=False) <= noise * weights.sum(axis=-1, keepdims=True)
    return pairs[:, 0], (below.sum(axis=-1) - 1).astype(mx.uint32)


@functools.cache
def _row_reductions_match(rows: int, n: int) -> bool:
    """Metal may sum in another order per shape, which at vocab scale changes sampled tokens."""
    import mlx.core as mx

    x = mx.random.normal((rows, n), key=mx.random.key(0))
    weights = mx.exp(x - x.max(axis=-1, keepdims=True))
    together = (x.max(axis=-1), weights.sum(axis=-1), mx.cumsum(weights, axis=-1, inclusive=False))
    for row in range(rows):
        alone = (x[row:row + 1] * 1.0).reshape(-1)
        alone_weights = mx.exp(alone - alone.max())
        for batched, single in zip(together, (alone.max(), alone_weights.sum(), mx.cumsum(alone_weights, 0, inclusive=False))):
            if not mx.array_equal(batched[row], single).item():
                return False
    return True


@functools.cache
def _mlx_lm_batches_one_sampler() -> bool:
    # mlx-lm 0.31.x calls each row's sampler on that row alone; 0.32.0 calls a shared one once on the batch.
    try:
        from importlib.metadata import version
        from packaging.version import Version

        return Version(version("mlx-lm")) >= Version("0.32.0")
    except Exception:
        return False


@functools.cache
def _batched_draws_match() -> bool:
    import mlx.core as mx

    params = [SamplingParams(temperature=0.7, seed=seed) for seed in (3, 11)]
    alone = [_seeded_sampler(None, row) for row in params]
    logprobs = mx.array([[0.0, -1.0, -2.0, -0.5], [-0.5, -0.2, 0.0, -3.0]])
    keys = mx.stack([mx.random.key(row.seed) for row in params])
    try:
        for _ in range(3):
            keys, drawn = _draw_rows(keys, logprobs, 0.7)
            if drawn.tolist() != [alone[row](logprobs[row : row + 1]).item() for row in range(2)]:
                return False
    except Exception:
        return False
    return True


class _RowKeys:
    """Each row's own key stream, drawn for all rows at once; the keys stay stacked while the row order holds."""

    def __init__(self):
        self._temperature, self._keys, self._order, self._next = None, {}, None, None

    def register(self, uid, params: SamplingParams) -> None:
        import mlx.core as mx

        _require_batched_draw(params)
        if self._temperature not in (None, params.temperature):
            raise ValueError("batched_draws draws every row at one temperature.")
        self._temperature = params.temperature
        self._keys[uid] = mx.random.key(params.seed)

    def release(self, uid) -> None:
        self._keys.pop(uid, None)

    def draw(self, uids, logprobs):
        import mlx.core as mx

        if uids == self._order:
            keys = self._next
        else:
            if len(uids) != logprobs.shape[0] or any(uid not in self._keys for uid in uids):
                raise RuntimeError(f"A batch drew {logprobs.shape[0]} rows that batched_draws cannot match to its rows.")
            for row, uid in enumerate(self._order or ()):
                if uid in self._keys:
                    self._keys[uid] = self._next[row]
            keys = mx.stack([self._keys[uid] for uid in uids])
        self._next, drawn = _draw_rows(keys, logprobs, self._temperature)
        self._order = uids
        return drawn


class _BatchedDraws(_RowKeys):

    def __init__(self, generator):
        super().__init__()
        self._generator, self._admitted = generator, None
        prompts = generator._prompt_batch
        split = prompts.split

        def recording(indices):
            batch = split(indices)
            self._admitted = list(batch.uids)
            return batch

        prompts.split = recording

    @staticmethod
    def serves(generator) -> bool:
        rows = getattr(getattr(generator, "_generation_batch", None), "uids", None)
        split = getattr(getattr(generator, "_prompt_batch", None), "split", None)
        return isinstance(rows, list) and callable(split) and _mlx_lm_batches_one_sampler() and _batched_draws_match()

    def __call__(self, logprobs):
        uids, self._admitted = self._admitted or list(self._generator._generation_batch.uids), None
        return self.draw(uids, logprobs)


def _filtered_draw(sampler, draw_filter):
    return sampler if draw_filter is None else lambda logprobs: sampler(draw_filter(logprobs))


def _require_batched_draw(params: SamplingParams) -> None:
    if params.seed is None or params.temperature == 0 or 0 < params.top_p < 1 or params.top_k or params.min_p:
        raise ValueError("batched_draws takes seeded rows sampled at a temperature with no other filter.")


def _width_scoped(owner, model, *args, **kwargs):
    from .inference import _traced_arrays, batch_decode_attention, forward_tokens

    # Embeddings first: a model splicing image features in runs more positions than its ids hold.
    inputs = kwargs.get("inputs_embeds")
    shape = getattr(args[0] if inputs is None and args else inputs, "shape", ())
    with forward_tokens(shape[1] if len(shape) >= 2 else None):
        if (len(shape) == 2 and shape[0] > 1 and shape[1] == 1 and inputs is None
                and owner._batch_attention and (owner._batch_attention.state or owner._batch_attention.probe)
                and not _traced_arrays(args[0])):
            with batch_decode_attention(owner._target, kwargs.get("cache"), owner._batch_attention):
                return model(*args, **kwargs)
        return model(*args, **kwargs)


class _ForwardWidth(_Delegate):
    """int8 prefill's row minimums count flattened batch rows, so a decode step could reach them unscoped."""

    def __init__(self, target, *, batch_attention = False):
        super().__init__(target)
        if batch_attention:
            from .inference import _BatchDecode
            self._batch_attention = _BatchDecode()
        else:
            self._batch_attention = None

    def __call__(self, *args, **kwargs):
        return _width_scoped(self, self._target, *args, **kwargs)

    def __getattr__(self, name):
        value = super().__getattr__(name)
        if value is self._target:
            return self
        # mlx-vlm's fused greedy decode, and the speculative head of releases before it, run forwards of their own.
        if name in ("fused_greedy_decode", "speculative_argmax_from_hidden") and callable(value):
            return functools.partial(_width_scoped, self, value)
        return value


class _CrossAttentionForward(_ForwardWidth):
    def __init__(self, target, prompt):
        super().__init__(target)
        self.states = prompt.pop("cross_attention_states")
        self.masks = {
            key: prompt.pop(key)
            for key in ("cross_attention_mask", "full_text_row_masked_out_mask")
            if key in prompt
        }

    def __call__(self, *args, **kwargs):
        prefill = kwargs.get("inputs_embeds") is not None
        kwargs["cross_attention_states"] = self.states
        for key, value in self.masks.items():
            kwargs[key] = value if prefill else value[:, :, -1:]
        return super().__call__(*args, **kwargs)


class _WarpedLogits(_Delegate):
    """The model as a batch generator calls it, its logits mapped by ``warp``."""

    def __init__(self, target, warp):
        super().__init__(target)
        self._warp = warp

    def __call__(self, *args, **kwargs):
        return self._warp(self._target(*args, **kwargs))


# Model types verified per-row; True: prefill without pads, since one stays in Qwen3.5's linear-attention state.
_PREFILL_ALONE_BY_VERIFIED_TYPE = {"gemma4": False, "qwen3_5": True}


class _LanguageModelLogits(_Delegate):
    _is_vlm_model = False

    def __call__(self, *args, **kwargs):
        import mlx.core as mx

        target, cache = self._target, kwargs.get("cache")
        # Rows sit at their cache offsets; without position_ids MRoPE would reuse the deltas the last forward left.
        if hasattr(target, "_rope_deltas") and "position_ids" not in kwargs:
            rows, length = (args[0] if args else kwargs["inputs"]).shape
            offset = cache[getattr(getattr(target, "model", None), "fa_idx", 0)].offset if cache else 0
            start = offset[:, None] if isinstance(offset, mx.array) and offset.ndim else offset
            positions = mx.broadcast_to(mx.arange(length)[None] + start, (rows, length)).astype(mx.int32)
            kwargs["position_ids"] = mx.broadcast_to(positions[None], (3, rows, length))
        output = target(*args, **kwargs)
        return getattr(output, "logits", output)


def text_engine_model(model):
    """Text-engine model for image-less rows; a vision model's language model only if verified per-row, else None."""
    from .utils import _length_dependent_ropes

    if not getattr(model, "_is_vlm_model", False):
        return model
    config = getattr(model, "config", None)
    model_type = config.get("model_type") if isinstance(config, Mapping) else getattr(config, "model_type", None)
    language = getattr(model, "language_model", None)
    if language is None or model_type not in _PREFILL_ALONE_BY_VERIFIED_TYPE or _length_dependent_ropes(language):
        return None
    engine = _LanguageModelLogits(language)
    engine.prefill_alone = _PREFILL_ALONE_BY_VERIFIED_TYPE[model_type]
    return engine


class _PerRowSampler:

    def __init__(self, params, *, sample_utils_module, make_sampler, warp=None, batched=False):
        self._sample_utils = sample_utils_module
        self._make_sampler = make_sampler
        # The warp sees normalized logits: off by a row constant, which its filters and the draw ignore up to rounding.
        self._warp = warp
        self._keys = _RowKeys() if batched and _batched_draws_match() else None
        self._params = list(params)
        self._by_uid: dict[Any, Any] = {}
        self._samplers: dict[Any, Any] = {}
        self._generator = None
        self.row_uids: list[Any] = []

    def bind_uids(self, uids) -> None:
        if len(uids) != len(self._params):
            raise RuntimeError(
                f"batch admitted {len(uids)} rows for {len(self._params)} "
                "requests; per-row sampling cannot be matched to rows."
            )
        self._by_uid.clear()
        self.row_uids.clear()
        for uid, params in zip(uids, self._params):
            self.register(uid, params)

    def register(self, uid, params: SamplingParams) -> None:
        self._by_uid[uid] = params
        self.row_uids.append(uid)
        if self._keys is not None:
            self._keys.register(uid, params)

    def release(self, uid) -> None:
        if self._keys is not None:
            self._keys.release(uid)
        self._by_uid.pop(uid, None)
        self._samplers.pop(uid, None)
        if uid in self.row_uids:
            self.row_uids.remove(uid)

    def release_all(self) -> None:
        self._by_uid.clear()
        self._samplers.clear()
        self.row_uids.clear()

    def bind_generator(self, generator) -> None:
        self._generator = generator

    def _row_sampler(self, uid):
        sampler = self._samplers.get(uid)
        if sampler is None:
            params = self._by_uid.get(uid)
            if params is None:
                raise RuntimeError(
                    f"{_installed_mlx_vlm_version()} drew a row this batch was "
                    "not given, so per-row sampling cannot be matched to rows."
                )
            sampler = _sampler_for(self._sample_utils, params, self._make_sampler)
            self._samplers[uid] = sampler
        return sampler

    def _drawing_uids(self, width, positions):

        if self._generator is not None and positions is not None:
            name = (
                "_prompt_batch"
                if all(position == 0 for position in positions)
                else "_generation_batch"
            )
            uids = list(getattr(getattr(self._generator, name), "uids", ()) or ())
            if len(uids) != width:
                raise RuntimeError(
                    f"{_installed_mlx_vlm_version()} drew {width} rows from a "
                    f"{name.lstrip('_').replace('_', ' ')} holding {len(uids)}, "
                    "so per-row sampling cannot be matched to rows."
                )
            return uids
        if width != len(self.row_uids):
            raise RuntimeError(
                f"{_installed_mlx_vlm_version()} stepped a batch of {width} rows "
                f"while {len(self.row_uids)} were tracked as live, so per-row "
                "sampling cannot be matched to rows. Give every request in a "
                "batch the same sampling settings and no seed, or pin a release "
                "whose batch admits and retires rows through its event stream."
            )
        return self.row_uids

    def sample_target(self, logprobs, *, row_ids=None, positions=None):
        return self._draw(logprobs, positions)

    def __call__(self, logprobs):
        return self._draw(logprobs, None)

    def _draw(self, logprobs, positions):
        import mlx.core as mx

        uids = self._drawing_uids(logprobs.shape[0], positions)
        if self._warp is not None:
            logprobs = self._warp(logprobs)
        if self._keys is not None:
            return self._keys.draw(list(uids), logprobs)
        return mx.concatenate(
            [
                self._row_sampler(uid)(logprobs[row : row + 1])
                for row, uid in enumerate(uids)
            ],
            axis=0,
        )


def _snapshot_training_flags(modules) -> list[tuple[Any, bool]]:
    states = []
    seen = set()
    for module in modules:
        if id(module) in seen or not hasattr(module, "training"):
            continue
        seen.add(id(module))
        states.append((module, bool(module.training)))
    return states


def _restore_training_flags(states: Sequence[tuple[Any, bool]]):
    first_error = None
    for module, training in states:
        try:
            set_mode = getattr(module, "_set_training_mode", None)
            if callable(set_mode):
                set_mode(training)
            else:
                setattr(module, "training", training)
        except BaseException as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


_METAL_LIMIT_PROBES: dict[str, int] = {}


def _snapshot_metal_limits() -> dict[str, int]:
    """Read process-global Metal limits through their return-previous setters."""

    import mlx.core as mx

    if not mx.metal.is_available():
        return {}
    snapshot = {}
    try:
        for name in ("memory", "cache", "wired"):
            setter = getattr(mx, f"set_{name}_limit")
            # Probe with the last value read, a no-op while it holds: a 0 probe of a held wired limit unwires the model.
            probe = _METAL_LIMIT_PROBES.get(name, 0)
            previous = setter(probe)
            snapshot[name] = _METAL_LIMIT_PROBES[name] = int(previous)
            if previous != probe:
                setter(previous)
    except BaseException:
        _restore_metal_limits(snapshot)
        raise
    return snapshot


def _restore_metal_limits(snapshot: dict[str, int] | None):
    if not snapshot:
        return
    import mlx.core as mx

    first_error = None
    for name in ("memory", "cache", "wired"):
        if name in snapshot:
            try:
                getattr(mx, f"set_{name}_limit")(int(snapshot[name]))
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
    if first_error is not None:
        raise first_error


def _raised_wired_limit():
    import mlx.core as mx

    return int(mx.device_info(mx.gpu)["max_recommended_working_set_size"])


@contextmanager
def shared_wired_limit():
    """Keeps memory wired inside; threads share the raised limit, and the last to finish restores it."""
    global _WIRED_USERS, _WIRED_BEFORE
    import mlx.core as mx

    if not mx.metal.is_available():
        yield
        return
    limit = _raised_wired_limit()
    with _LIMIT_LOCK:
        found = mx.set_wired_limit(limit)
        if not _WIRED_USERS:
            _WIRED_BEFORE = _GENERATION_LIMIT_SNAPSHOT["wired"] if _GENERATION_LIMIT_SNAPSHOT else found
        _WIRED_USERS += 1
    try:
        yield
    finally:
        with _LIMIT_LOCK:
            _WIRED_USERS -= 1
            if not _WIRED_USERS and not _GENERATION_LIMIT_SNAPSHOT:
                mx.set_wired_limit(_WIRED_BEFORE)


def _already_evaluating(model, modules, states) -> bool:
    import mlx.nn as nn

    bound = lambda owner, name: getattr(owner, name, None)
    stock = lambda method, owner, function: getattr(method, "__self__", None) is owner and getattr(method, "__func__", None) is function
    return (len(states) == len({id(module) for _, module in modules}) > 0
            and all(stock(bound(model, name), model, getattr(nn.Module, name))
                    for name in ("eval", "train", "named_modules", "apply_to_modules"))
            and not any(training or not stock(bound(module, "_set_training_mode"), module, nn.Module._set_training_mode)
                        for module, training in states))


def _require_evaluable(model):
    """The model's eval(), or a refusal: what switches a model out of training."""
    switch = getattr(model, "eval", None)
    if not callable(switch):
        raise TypeError("generation_mode requires a model with eval().")
    return switch


_EVALUATED: dict[int, list] = {}
_EVALUATED_LOCK = threading.RLock()


def _hold_evaluation(model, modules):
    """Overlapping replies share the eval mode; the last to finish restores what the first found."""
    switch = _require_evaluable(model)
    with _EVALUATED_LOCK:
        states = _snapshot_training_flags([module for _, module in modules] or [model])
        if not _already_evaluating(model, modules, states):
            try:
                switch()
            except BaseException:
                _restore_training_flags(states)
                raise
        held = _EVALUATED.setdefault(id(model), [0, []])
        held[0] += 1
        # In front, so what the first reply found is restored last.
        held[1][:0] = [state for state in states if state[1]] if held[1] else states


def _release_evaluation(model):
    with _EVALUATED_LOCK:
        held = _EVALUATED[id(model)]
        held[0] -= 1
        if not held[0]:
            del _EVALUATED[id(model)]
            _restore_training_flags(held[1])


@contextmanager
def dropout_off(model):
    """Eval mode for one reply where dropout would stay on, e.g. LoRA added to a loaded model. Yields the modules, or None for an inference-only model."""
    from .inference import _RESIDENT_SCOPES, _fusion_modules
    from .utils import _get_mlx_dropout_probability, gradient_checkpointing_bypassed

    modules, hold = None, False
    with _EVALUATED_LOCK:
        training = getattr(model, "training", False) or id(model) in _EVALUATED
        if training or getattr(model, "__dict__", {}).get(_RESIDENT_SCOPES) is None:
            modules = tuple(_fusion_modules(model, None))
            hold = training or any(
                getattr(module, "training", False) and type(module).__name__.endswith("Dropout")
                and _get_mlx_dropout_probability(module) > 0 for _, module in modules)
        if hold:
            _hold_evaluation(model, modules)
    try:
        with gradient_checkpointing_bypassed() if hold else nullcontext():
            yield modules
    finally:
        if hold:
            _release_evaluation(model)


@contextmanager
def generation_mode(model, int8_prefill = None, call = None, ane_prefill = None, fast_verify = None):
    """Checkpointing patches stay installed: they are class-level and may be in a live compiled training step."""

    global _GENERATION_MODE_DEPTH, _GENERATION_LIMIT_SNAPSHOT

    _GENERATION_MODE_LOCK.acquire()
    evaluating = entered = False
    active_error = None
    try:
        if _GENERATION_MODE_DEPTH == 0:
            with _LIMIT_LOCK:
                _GENERATION_LIMIT_SNAPSHOT = _snapshot_metal_limits()
                if _WIRED_USERS:
                    _GENERATION_LIMIT_SNAPSHOT["wired"] = _WIRED_BEFORE
        from .inference import _RESIDENT_SCOPES, _fusion_modules, inference_scopes
        from .utils import gradient_checkpointing_bypassed, lean_lora_calls
        _require_evaluable(model)
        modules = None
        with _EVALUATED_LOCK:
            if getattr(model, "__dict__", {}).get(_RESIDENT_SCOPES) is None or getattr(model, "training", True) or id(model) in _EVALUATED:
                modules = tuple(_fusion_modules(model, None))
                _hold_evaluation(model, modules)
                evaluating = True
        _GENERATION_MODE_DEPTH += 1
        entered = True
        if getattr(model, "_unsloth_unread_tables", ()):
            from .batch_rows import read_ngram_tables

            read_ngram_tables(model, share = 1)  # before the scopes, which look rows up on the GPU in a table they find
        with inference_scopes(model, call, int8_prefill = int8_prefill, ane_prefill = ane_prefill, fast_verify = fast_verify,
                              _modules = modules), gradient_checkpointing_bypassed(), lean_lora_calls(call):
            yield model
    except BaseException as exc:
        active_error = exc
        raise
    finally:
        restoration_error = None
        try:
            if evaluating:
                _release_evaluation(model)
        except BaseException as exc:
            restoration_error = exc
        if entered:
            _GENERATION_MODE_DEPTH -= 1
        try:
            if _GENERATION_MODE_DEPTH == 0:
                try:
                    with _LIMIT_LOCK:
                        snapshot = _GENERATION_LIMIT_SNAPSHOT
                        _GENERATION_LIMIT_SNAPSHOT = None
                        if _WIRED_USERS and snapshot:
                            snapshot["wired"] = _raised_wired_limit()
                        _restore_metal_limits(snapshot)
                except BaseException as exc:
                    if restoration_error is None:
                        restoration_error = exc
        finally:
            _GENERATION_MODE_LOCK.release()
        if restoration_error is not None:
            if active_error is None:
                raise restoration_error
            try:
                warnings.warn(
                    "generation_mode could not fully restore model or MLX "
                    f"state after {type(active_error).__name__}: "
                    f"{restoration_error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            except BaseException:
                pass


# Spec-decoding stream goes here: _VLM_STREAM_MODULES entries must export wired_limit.
def _drain_stream_modules():
    # A function, not a constant: _VLM_STREAM_MODULES is defined further down.
    return ("mlx_lm.generate",) + _VLM_STREAM_MODULES + ("mlx_vlm.speculative.common",)


def _drain_generation_streams(mx):
    """mx.synchronize() without arguments waits only on the default stream; failures must not block the clear."""

    drained = []
    for name in _drain_stream_modules():
        try:
            # sys.modules only: never import mlx-vlm; module __getattr__ runs arbitrary code.
            stream = getattr(sys.modules.get(name), "generation_stream", None)
        except Exception:
            continue
        # 0.6.x aliases one object across every mlx_vlm.generate name.
        if stream is None or any(stream is seen for seen in drained):
            continue
        drained.append(stream)
        try:
            mx.synchronize(stream)
        except Exception:
            continue
    try:
        mx.synchronize()
    except Exception:
        pass


@contextmanager
def _generation_cache_hygiene():
    """Cache hygiene around one burst; limits stay owned by ``generation_mode``."""

    import mlx.core as mx

    # MLX pins buffers a live command buffer reads, but not an output array dropped mid-flight.
    _drain_generation_streams(mx)
    mx.clear_cache()
    active_error = None
    try:
        yield
    except BaseException as exc:
        active_error = exc
        raise
    finally:
        try:
            _drain_generation_streams(mx)
            mx.clear_cache()
        except BaseException as cleanup_error:
            if active_error is None:
                raise
            try:
                warnings.warn(
                    "mlx.core.synchronize()/clear_cache() failed while preserving an "
                    f"active {type(active_error).__name__}: {cleanup_error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            except BaseException:
                pass


_ARRAYS_CACHE_ADVANCE_LOCK = threading.Lock()
_ARRAYS_CACHE_ADVANCE_RESOLVED = False
_VLM_ARRAYS_CACHE_ADVANCE_RESOLVED = False


def _adopt_deferred_metadata(cache):
    """Moves only fields whose property is installed; any other would land in an unread slot."""

    state = cache.__dict__
    for name in ("lengths", "left_padding"):
        if name in state and isinstance(getattr(type(cache), name, None), property):
            state["_" + name] = state.pop(name)
            state["_" + name + "_pending"] = 0


def _deferred_metadata(name):
    stored = "_" + name
    pending = stored + "_pending"

    def read(self):
        _adopt_deferred_metadata(self)
        value = getattr(self, stored)
        outstanding = getattr(self, pending)
        if outstanding and value is not None:
            value = value - outstanding
            setattr(self, stored, value)
            setattr(self, pending, 0)
        return value

    def write(self, value):
        _adopt_deferred_metadata(self)
        setattr(self, stored, value)
        setattr(self, pending, 0)

    return property(read, write)


def _deferred_advance(self, N):
    _adopt_deferred_metadata(self)
    if not isinstance(N, int):
        # Stock accepts per-row arrays too; an int check would force a sync, which this avoids.
        if self._lengths is not None:
            self.lengths = self.lengths - N
        if self._left_padding is not None:
            self.left_padding = self.left_padding - N
        return
    if self._lengths is not None:
        self._lengths_pending += N
    if self._left_padding is not None:
        self._left_padding_pending += N


# Never installed or called; compiled body and signature identify the stock implementation.
def _stock_advance(self, N):
    if self.lengths is not None:
        self.lengths -= N
    if self.left_padding is not None:
        self.left_padding -= N


def _advance_identity(function):
    code = function.__code__
    return (
        inspect.signature(function),
        code.co_code,
        code.co_consts,
        code.co_names,
        code.co_varnames,
    )


def _has_replaceable_advance(arrays_cache):
    """Identify the exact ``advance`` this patch reproduces."""

    if any(
        hasattr(type(inspect.getattr_static(arrays_cache, name, None)), "__set__")
        for name in ("lengths", "left_padding")
    ):
        return False
    # A plain read unwraps staticmethod, judging a body bound differently from ours.
    if not isinstance(
        inspect.getattr_static(arrays_cache, "advance", None), types.FunctionType
    ):
        return False
    return _advance_identity(arrays_cache.advance) == _advance_identity(_stock_advance)


def _install_deferred_metadata(arrays_cache):
    """Install the deferred slots, descriptors and ``advance`` on one cache class."""

    arrays_cache._lengths = None
    arrays_cache._lengths_pending = 0
    arrays_cache._left_padding = None
    arrays_cache._left_padding_pending = 0
    arrays_cache.lengths = _deferred_metadata("lengths")
    arrays_cache.left_padding = _deferred_metadata("left_padding")
    # Marker + original, so a patched class is recognisable when diffing upstream.
    arrays_cache._unsloth_stock_advance = arrays_cache.advance
    arrays_cache.advance = _deferred_advance
    arrays_cache._unsloth_advance_patched = True


def _install_arrays_cache_advance_fix():
    """ArraysCache.advance's -= strands a Metal buffer per call; mlx-vlm defers it itself from 0.6.17."""

    global _ARRAYS_CACHE_ADVANCE_RESOLVED, _VLM_ARRAYS_CACHE_ADVANCE_RESOLVED
    with _ARRAYS_CACHE_ADVANCE_LOCK:
        if _ARRAYS_CACHE_ADVANCE_RESOLVED and _VLM_ARRAYS_CACHE_ADVANCE_RESOLVED:
            return
        if not _ARRAYS_CACHE_ADVANCE_RESOLVED:
            try:
                arrays_cache = importlib.import_module("mlx_lm.models.cache").ArraysCache
                replaceable = _has_replaceable_advance(arrays_cache)
            except Exception:
                # A failed attempt is not a decision: retry on the next call.
                return
            if replaceable:
                _install_deferred_metadata(arrays_cache)
            _ARRAYS_CACHE_ADVANCE_RESOLVED = True
        if not _VLM_ARRAYS_CACHE_ADVANCE_RESOLVED and "mlx_vlm" in sys.modules:
            try:
                vlm_cache = importlib.import_module("mlx_vlm.models.cache").ArraysCache
                replaceable = _has_replaceable_advance(vlm_cache)
            except Exception:
                return
            if replaceable:
                _install_deferred_metadata(vlm_cache)
            _VLM_ARRAYS_CACHE_ADVANCE_RESOLVED = True


# mlx-vlm 0.8.5 quantizes inside CacheList entries, which deepseek_v32 and others read as plain arrays.
_NESTED_UNIFORM_KV_QUANT_BODY = "a5977b8a5612ec6c"
_NESTED_KV_QUANT_LOCK = threading.Lock()


def _install_nested_kv_quant_guard():
    if "mlx_vlm" not in sys.modules:
        return
    with _NESTED_KV_QUANT_LOCK:
        try:
            common = importlib.import_module("mlx_vlm.generate.common")
            from .inference import _ast_fingerprint
        except Exception:
            return
        stock = common.maybe_quantize_kv_cache
        try:
            if getattr(stock, "_unsloth_nested_guard", False) or _ast_fingerprint(stock) != _NESTED_UNIFORM_KV_QUANT_BODY:
                return
        except (OSError, TypeError):
            return
        signature = inspect.signature(stock)
        nested = (common.cache.CacheList, list, tuple)

        @functools.wraps(stock)
        def maybe_quantize_kv_cache(prompt_cache, *args, **kwargs):
            options = signature.bind(prompt_cache, *args, **kwargs)
            options.apply_defaults()
            o = options.arguments
            policy = None if o["kv_bits"] is None else common.kv_quant_from_legacy(
                o["kv_bits"], o["kv_quant_scheme"], o["kv_group_size"], o["kv_key_bits"],
                o["kv_value_bits"], o["kv_key_scheme"], o["kv_value_scheme"])
            uniform = policy is not None and policy.is_homogeneous and not common.turboquant_enabled(
                o["kv_bits"], o["kv_quant_scheme"])
            if not uniform:
                return stock(prompt_cache, *args, **kwargs)
            shield = object()
            view = [shield if isinstance(entry, nested) else entry for entry in prompt_cache]
            stock(view, *args, **kwargs)
            for index, entry in enumerate(view):
                if entry is not shield:
                    prompt_cache[index] = entry

        maybe_quantize_kv_cache._unsloth_nested_guard = True
        for name in ("mlx_vlm.generate.common", "mlx_vlm.generate", "mlx_vlm.generate.ar"):
            module = sys.modules.get(name)
            if module is not None and getattr(module, "maybe_quantize_kv_cache", None) is stock:
                module.maybe_quantize_kv_cache = maybe_quantize_kv_cache


@dataclass(frozen=True)
class GenerationEvent:
    """token_ids are those sampled since the last event, stop id included, untrimmed by stop strings."""

    index: int
    delta: str = ""
    result: GenerationResult | None = None
    prompt_tokens: int = 0
    generated_tokens: int = 0
    token_ids: tuple[int, ...] = ()


class BatchRowRefused(ValueError):
    """A row a batch will not take, for what it is rather than for being wrong."""


def _text_events(index: int, state: "_PendingResult") -> Iterator[GenerationEvent]:
    # Yielded even without text, since a tokenizer may buffer partial bytes.
    yield GenerationEvent(
        index=index,
        delta=state.release(),
        prompt_tokens=state.prompt_token_count,
        generated_tokens=len(state.token_ids),
        token_ids=state.release_sampled(),
    )


def _finished_events(
    index: int,
    state: "_PendingResult",
    tokenizer,
) -> Iterator[GenerationEvent]:
    yield GenerationEvent(
        index=index,
        delta=state.release(),
        result=state.result(tokenizer),
        prompt_tokens=state.prompt_token_count,
        generated_tokens=len(state.token_ids),
        token_ids=state.release_sampled(),
    )


class _StopStringScanner:
    """Incrementally search new detokenized text with longest-stop lookback."""

    def __init__(self, stop_strings: Sequence[str]):
        self.stop_strings = tuple(stop_strings)
        self.max_stop_length = max(map(len, self.stop_strings), default=0)
        self.previous_length = 0

    def feed(self, text: str) -> tuple[int, str] | None:
        if not self.stop_strings:
            self.previous_length = len(text)
            return None
        search_start = max(0, self.previous_length - self.max_stop_length + 1)
        matches = []
        for order, stop in enumerate(self.stop_strings):
            position = text.find(stop, search_start)
            if position >= 0:
                matches.append((position, -len(stop), order, stop))
        self.previous_length = len(text)
        if not matches:
            return None
        position, _, _, stop = min(matches)
        return position, stop


class _DecodeStreamingDetokenizer:
    """Pinned mlx-lm naive-streaming semantics for raw tokenizers."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.reset()

    def reset(self):
        self.offset = 0
        self.tokens: list[int] = []
        self._text = ""
        self._current_tokens: list[int] = []
        self._current_text = ""

    def add_token(self, token: int):
        self._current_tokens.append(token)
        self.tokens.append(token)

    def finalize(self):
        self._text += self.tokenizer.decode(self._current_tokens)
        self._current_tokens = []
        self._current_text = ""

    @property
    def text(self):
        if self._current_tokens:
            self._current_text = self.tokenizer.decode(self._current_tokens)
            if self._current_text.endswith("\ufffd") or (
                getattr(self.tokenizer, "clean_up_tokenization_spaces", False)
                and self._current_text.endswith(" ")
            ):
                self._current_text = self._current_text[:-1]
        if self._current_text.endswith("\n"):
            self._text += self._current_text
            self._current_tokens.clear()
            self._current_text = ""
        return self._text + self._current_text

    @property
    def last_segment(self):
        text = self.text
        if self.offset > len(text):
            # Decode can shorten on a partial char; offset only advances or the tail re-emits.
            return ""
        segment = text[self.offset :]
        self.offset = len(text)
        return segment


class _NoText:
    last_segment = ""

    def reset(self):
        pass

    def add_token(self, token):
        pass

    def finalize(self):
        pass


def _new_detokenizer(tokenizer, *, require_independent: bool = False):
    """Some processors return one shared detokenizer, which would interleave concurrent sequences."""

    try:
        detokenizer = tokenizer.detokenizer
    except (AttributeError, TypeError):
        detokenizer = None
    if detokenizer is None:
        return _DecodeStreamingDetokenizer(tokenizer)
    if require_independent:
        try:
            if tokenizer.detokenizer is detokenizer:
                return _DecodeStreamingDetokenizer(tokenizer)
        except (AttributeError, TypeError):
            return _DecodeStreamingDetokenizer(tokenizer)
    reset = getattr(detokenizer, "reset", None)
    if callable(reset):
        reset()
    return detokenizer


def _replay_stream_text(detokenizer, token_ids: Sequence[int]) -> str:
    detokenizer.reset()
    text = ""
    for token in token_ids:
        detokenizer.add_token(int(token))
        text += detokenizer.last_segment
    detokenizer.finalize()
    return text + detokenizer.last_segment


def _cancelled_result(tokenizer, state: "_PendingResult") -> GenerationResult:
    if state.finish_reason is None:
        state.finish(tokenizer, "stop")
    return state.result(tokenizer)


@dataclass
class _PendingResult:
    detokenizer: Any
    scanner: _StopStringScanner
    prompt_token_count: int = 0
    cached_token_count: int = 0
    token_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    text: str = ""
    released: int = 0
    finish_reason: Literal["stop", "length", "stop_string"] | None = None
    stop_match: str | None = None
    stop_token_id: int | None = None
    draft_tokens: int = 0
    accepted_draft_tokens: int = 0
    sampled: list[int] = field(default_factory=list)
    logprob_values: list = field(default_factory=list)

    def release(self) -> str:
        delta = self.text[self.released :]
        self.released = len(self.text)
        return delta

    def release_sampled(self) -> tuple[int, ...]:
        sampled, self.sampled = tuple(self.sampled), []
        return sampled

    def _apply_stop_match(
        self,
        tokenizer,
        match: tuple[int, str],
    ):
        stop_start, self.stop_match = match
        target_prefix = self.text[:stop_start]
        boundary_detokenizer = _new_detokenizer(tokenizer)
        keep = 0
        for token_count in range(len(self.token_ids) - 1, -1, -1):
            candidate_text = _replay_stream_text(
                boundary_detokenizer,
                self.token_ids[:token_count],
            )
            if target_prefix.startswith(candidate_text):
                keep = token_count
                break
        del self.token_ids[keep:]
        del self.logprobs[keep:]
        del self.logprob_values[keep:]
        self.text = _replay_stream_text(self.detokenizer, self.token_ids)
        self.released = min(self.released, len(self.text))
        self.finish_reason = "stop_string"

    def add_terminal(self, token: int, logprob: float | None, value = None):
        self.token_ids.append(token)
        if logprob is not None:
            self.logprobs.append(logprob)
        if value is not None:
            self.logprob_values.append(value)
        self.sampled.append(token)
        self.detokenizer.add_token(token)

    def append(self, tokenizer, token: int, logprob: float | None, value = None) -> bool:
        self.add_terminal(token, logprob, value)
        self.text += self.detokenizer.last_segment
        match = self.scanner.feed(self.text)
        if match is None:
            return False
        self._apply_stop_match(tokenizer, match)
        return True

    def finish(self, tokenizer, reason: Literal["stop", "length"], token: int | None = None):
        # On "length" the caller already added the last token as text.
        if reason == "stop" and token is not None:
            self.sampled.append(token)
            self.stop_token_id = token
        self.detokenizer.finalize()
        self.text += self.detokenizer.last_segment
        match = self.scanner.feed(self.text)
        if match is not None:
            self._apply_stop_match(tokenizer, match)
        else:
            self.finish_reason = reason

    def result(self, tokenizer) -> GenerationResult:
        if self.finish_reason is None:
            raise RuntimeError("Internal error: generation ended without a finish reason.")
        return GenerationResult(
            token_ids=list(self.token_ids),
            text=self.text,
            logprobs=list(self.logprobs),
            finish_reason=self.finish_reason,
            stop_match=self.stop_match,
            stop_token_id=self.stop_token_id if self.finish_reason == "stop" else None,
            prompt_token_count=self.prompt_token_count,
            cached_token_count=self.cached_token_count,
            draft_tokens=self.draft_tokens,
            accepted_draft_tokens=self.accepted_draft_tokens,
            logprob_array=_stacked([value[0] if isinstance(value, tuple) else value for value in self.logprob_values]),
            logprob_head=_stacked_head(self.logprob_values),
        )


def _stacked(values):
    if not values:
        return None
    import mlx.core as mx

    return mx.stack(values)


def _stacked_head(values):
    if not values or not isinstance(values[0], tuple):
        return None
    return _stacked([value[1] for value in values]), _stacked([value[2] for value in values])


def _encode_prompt(tokenizer, request: GenerationRequest) -> list[int]:
    if request.prompt_token_ids is not None:
        return [int(token) for token in request.prompt_token_ids]
    try:
        prompt_ids = tokenizer.encode(request.prompt, add_special_tokens=False)
    except TypeError:
        prompt_ids = tokenizer.encode(request.prompt)
    prompt_ids = [int(token) for token in prompt_ids]
    if not prompt_ids:
        raise ValueError("Encoded prompts must contain at least one token.")
    return prompt_ids


def _eos_stop_tokens(tokenizer) -> list[list[int]]:
    eos_ids = getattr(tokenizer, "eos_token_ids", None)
    if eos_ids is None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        eos_ids = () if eos_id is None else (eos_id,)
    if isinstance(eos_ids, Integral):
        eos_ids = (eos_ids,)
    return [[int(token)] for token in eos_ids if token is not None]


def _event_logprob(event) -> float:
    """Sampled-token logprob, from a scalar field or a vocabulary vector."""

    scalar = getattr(event, "token_logprob", None)
    if scalar is not None:
        return float(scalar)
    return _sampled_logprob(event)


def _sampled_logprob(event) -> float:
    try:
        value = event.logprobs[int(event.token)]
    except (IndexError, KeyError, TypeError) as exc:
        raise RuntimeError(
            "the backend emitted a logprob vector that does not contain the "
            f"sampled token {event.token}."
        ) from exc
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _warn_preserving(
    what: str,
    active_error: BaseException,
    secondary: BaseException,
) -> None:
    """Report a second failure that must not replace the error already in flight."""
    try:
        warnings.warn(
            f"{what} failed while preserving an active "
            f"{type(active_error).__name__}: {secondary}",
            RuntimeWarning,
            stacklevel=3,
        )
    except BaseException:
        pass


def image_prompt_embeddings(model, tokenizer, prompt: str, images, *, add_special_tokens = None):
    """Token ids and input embeddings of a rendered prompt for an image model loaded through mlx-lm."""
    import mlx.core as mx
    from .loader import _mlx_lm_image_inputs

    processor = getattr(tokenizer, "_unsloth_image_processor", None)
    if processor is None:
        raise ValueError("Image prompts need the tokenizer FastMLXModel returned with this model.")
    inputs = _mlx_lm_image_inputs(
        tokenizer, processor, list(images), prompt, add_special_tokens=add_special_tokens)
    ids = [int(token) for token in inputs["input_ids"][0]]
    embeddings = model.embed_inputs(
        mx.array(ids), pixel_values=[mx.array(pixels) for pixels in inputs["pixel_values"]])
    return ids, embeddings


def prefill_image_prompt(
    model, tokenizer, prompt: str, images, cache, *, prefill_step_size: int = 2048, add_special_tokens = None,
    progress = None,
) -> list[int]:
    """Join the row with mlx-lm's BatchGenerator.insert([ids[-1:]], caches=[cache], all_tokens=[ids[:-1]])."""
    import mlx.core as mx

    with mx.stream(importlib.import_module("mlx_lm.generate").generation_stream):
        ids, embeddings = image_prompt_embeddings(
            model, tokenizer, prompt, images, add_special_tokens=add_special_tokens)
        processor = tokenizer._unsloth_image_processor
        # The last position joins as a token, so it must not be an image row.
        if ids[-1] == tokenizer.convert_tokens_to_ids(processor.image_token):
            raise ValueError("An image prompt cannot end inside an image.")
        for start in range(0, len(ids) - 1, prefill_step_size):
            end = min(start + prefill_step_size, len(ids) - 1)
            model(mx.array(ids[start:end])[None], cache=cache, input_embeddings=embeddings[None, start:end])
            mx.eval([entry.state for entry in cache])
            if progress is not None:
                progress(end, len(ids), 0)
    return ids


class _PromptProgress:
    """A row's ``prompt_progress``, told each count once; one that raises is dropped with a warning."""

    def __init__(self, callback):
        self.callback, self.told = callback, None

    @classmethod
    def of(cls, request):
        return None if request.prompt_progress is None else cls(request.prompt_progress)

    def __call__(self, processed, total, cached) -> bool:
        if self.callback is not None and processed != self.told:
            self.told = processed
            try:
                self.callback(processed, total, cached)
            except Exception as exc:
                self.callback = None
                try:  # a warnings-as-errors filter must not turn one observer into a failed batch
                    warnings.warn(f"A prompt_progress callback raised {exc!r}; its row reports no more progress.")
                except Exception:
                    pass
        return self.callback is not None


# First mlx-lm release in which each recurrent family keeps a shorter row's pads out of its state.
_PADS_MASKED_SINCE = {
    **dict.fromkeys(("lfm2", "lfm2_moe"), "0.31.3"),
    **dict.fromkeys(("bailing_hybrid", "bailing_moe_v3", "falcon_h1", "gear", "kimi_k3", "kimi_linear",
                     "qwen3_5", "qwen3_5_moe", "qwen3_next"), "0.32.0"),
    **dict.fromkeys(("granitemoehybrid", "mamba2", "plamo2"), "0.32.2"),
}


def _masks_pads(model) -> bool:
    from importlib.metadata import version
    from packaging.version import Version

    package, _, family = type(model).__module__.rpartition(".")
    since = _PADS_MASKED_SINCE.get(family) if package == "mlx_lm.models" else None
    try:
        return since is not None and Version(version("mlx-lm")) >= Version(since)
    except Exception:
        return False


def _pads_reach_state(model) -> bool:
    entries = list(getattr(model, "make_cache", list)())
    while entries:
        entry = entries.pop()
        if type(entry).__name__ == "ArraysCache":
            return not _masks_pads(model)
        entries += getattr(entry, "caches", ())
    return False


def _without_pads(prompt_batch):
    # Rows run together: each leaves where its tokens end, then all rejoin.
    class UnpaddedPrompts(prompt_batch):
        def prompt(self, tokens):
            import mlx.core as mx

            if len({len(row) for row in tokens}) < 2:
                return super().prompt(tokens)
            for history, row in zip(self.tokens, tokens):
                history += row
            cache, left, start, done = self.prompt_cache, list(range(len(tokens))), 0, {}
            while left:
                end = min(start + self.prefill_step_size, *(len(tokens[row]) for row in left))
                self.model(mx.array([tokens[row][start:end] for row in left]), cache=cache)
                mx.eval([entry.state for entry in cache])
                for at, row in enumerate(left):
                    if len(tokens[row]) == end:
                        done[row] = [entry.extract(at) for entry in cache]
                        mx.eval([entry.state for entry in done[row]])  # a lazy copy would hold the whole batch's buffers
                stay = [at for at, row in enumerate(left) if row not in done]
                if 0 < len(stay) < len(left):
                    for entry in cache:
                        entry.filter(stay)
                left, start = [left[at] for at in stay], end
            self.prompt_cache = [rows[0].merge(list(rows)) for rows in zip(*(done[row] for row in range(len(tokens))))]
            mx.eval([entry.state for entry in self.prompt_cache])
            mx.clear_cache()

    return UnpaddedPrompts


class _TextBatchSession:
    """One mlx-lm ``BatchGenerator`` with its row set left open."""

    def __init__(self, adapter: "_TextBatchAdapter"):
        self.adapter = adapter
        defaults = adapter.defaults
        self.generator = adapter.batch_generator_type(
            _ForwardWidth(adapter.model) if defaults.logits_warp is None else _WarpedLogits(_ForwardWidth(adapter.model), defaults.logits_warp),
            max_tokens=defaults.max_tokens,
            stop_tokens=(
                _eos_stop_tokens(adapter.tokenizer)
                if defaults.stop_token_ids is None
                else [[token] for token in defaults.stop_token_ids]
            ),
            prefill_batch_size=defaults.prefill_batch_size,
            completion_batch_size=defaults.completion_batch_size,
            max_kv_size=defaults.max_kv_size,
            **_prefill_step_option(defaults, model=adapter.model),
        )
        if adapter.unpadded:
            prompts = self.generator._prompt_batch
            prompts.__class__ = _without_pads(type(prompts))
        self._draws = (
            _BatchedDraws(self.generator)
            if defaults.batched_draws and _BatchedDraws.serves(self.generator) else None
        )
        self._shared_draw = None if self._draws is None else _filtered_draw(self._draws, defaults.draw_filter)
        self._row_signature = None
        self._pending: dict[int, _PendingResult] = {}
        self._row_of: dict[int, int] = {}
        self._uid_of: dict[int, int] = {}
        self._progress: dict[int, tuple[_PromptProgress, int, int]] = {}
        self._next_row = 0
        self.usable = True

    @property
    def rows_in_flight(self) -> int:
        return len(self._pending)

    def add(self, request: GenerationRequest, prefilled_prompt = None, progress = None) -> int:
        adapter = self.adapter
        defaults = adapter.defaults
        progress = progress or _PromptProgress.of(request)
        if prefilled_prompt is not None:
            prompt, prefilled, cache = prefilled_prompt
        elif request.image is None:
            prompt, prefilled, cache = _encode_prompt(adapter.tokenizer, request), [], None
        else:
            prompt, prefilled, cache = self._prefill_image_row(request, progress)
        params = request.sampling or defaults.sampling
        if defaults.logits_warp is not None and request.logits_processors:
            raise ValueError("A row with logits processors cannot take logits_warp: the order would be ambiguous.")
        if defaults.batched_draws:
            _require_batched_draw(params)
        sampler = (
            self._shared_draw if self._draws is not None
            else _filtered_draw(_seeded_sampler(adapter.sample_utils, params), defaults.draw_filter)
            if params.seed is not None
            else _filtered_draw(adapter.make_sampler(
                temp=params.temperature,
                top_p=params.top_p,
                top_k=params.top_k,
                min_p=params.min_p,
            ), defaults.draw_filter)
        )
        try:
            uids = self.generator.insert(
                [prompt],
                max_tokens=[int(request.max_tokens or defaults.max_tokens)],
                samplers=[sampler],
                logits_processors=[_text_row_processors(request)],
                # A row's history list grows as it decodes, so rows sharing a prompt cache never share it.
                **({} if cache is None else {"caches": [cache], "all_tokens": [list(prefilled)]}),
            )
        except BaseException:
            self.usable = False
            raise
        try:
            if len(uids) != 1:
                raise RuntimeError(
                    f"mlx-lm answered a one-prompt insert with {len(uids)} uids."
                )
            uid = uids[0]
            if self._draws is not None:
                self._draws.register(uid, params)
            state = _PendingResult(
                detokenizer=_NoText() if defaults.token_ids_only else _new_detokenizer(adapter.tokenizer),
                scanner=_StopStringScanner(defaults.stop_strings),
                prompt_token_count=len(prefilled) + len(prompt),
            )
        except BaseException as active_error:
            try:
                self.generator.remove(list(uids))
            except BaseException as rollback_error:
                self.usable = False
                _warn_preserving(
                    "handing a rejected row back to mlx-lm",
                    active_error,
                    rollback_error,
                )
            raise
        row = self._next_row
        self._next_row += 1
        self._pending[uid] = state
        self._row_of[uid] = row
        self._uid_of[row] = uid
        if progress is not None:
            # mlx-lm counts only the inserted ids: past a prefix this row heard prefilled, or else one cached for it.
            heard = progress.told is not None
            self._progress[uid] = (progress, len(prefilled) if heard else 0, 0 if heard else len(prefilled))
        return row

    def _prefill_image_row(self, request: GenerationRequest, progress = None) -> tuple[list[int], list[int], list]:
        """``(last token, prompt before it, cache holding that prompt)`` for an image row."""
        from mlx_lm.models.cache import make_prompt_cache

        image = request.image
        if isinstance(image, bytes):
            raise ValueError(
                "Batched image generation accepts a PIL image, an array, or a str/os.PathLike "
                "path or URL; raw bytes are not supported."
            )
        if isinstance(image, str):
            from transformers.image_utils import load_image
            try:
                image = load_image(image)
            except Exception as exc:
                raise ValueError(f"Could not load the image {image!r} for batched generation.") from exc
        cache = make_prompt_cache(self.adapter.model, self.adapter.defaults.max_kv_size)
        ids = prefill_image_prompt(
            self.adapter.model, self.adapter.tokenizer, request.prompt, [image], cache,
            prefill_step_size=getattr(self.generator, "prefill_step_size", None) or 2048,
            add_special_tokens=False, progress=progress,
        )
        return ids[-1:], ids[:-1], cache

    def prefix_counts(self, requests) -> dict:
        counts = {}
        for request in requests:
            if request.image is None:
                key = tuple(_encode_prompt(self.adapter.tokenizer, request))
                counts[key] = counts.get(key, 0) + 1
        return {ids: count for ids, count in counts.items() if count > 1 and len(ids) >= 2}

    def prefill_prompt(self, ids, progress = None) -> tuple:
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        step = getattr(self.generator, "prefill_step_size", None) or 2048
        with mx.stream(importlib.import_module("mlx_lm.generate").generation_stream):
            fresh = make_prompt_cache(self.adapter.model, self.adapter.defaults.max_kv_size)
            cache = [entry.merge([entry]) for entry in fresh]
            for start in range(0, len(ids) - 1, step):
                end = min(start + step, len(ids) - 1)
                self.adapter.model(mx.array([ids[start:end]]), cache=cache)
                mx.eval([entry.state for entry in cache])
                if progress is not None:
                    progress(end, len(ids), 0)
            return list(ids[-1:]), list(ids[:-1]), [entry.extract(0) for entry in cache]

    def cancel(self, row: int) -> bool:
        return self._take_back(row) is not None

    def withdraw(self, row: int) -> GenerationResult | None:
        state = self._take_back(row)
        return None if state is None else _cancelled_result(self.adapter.tokenizer, state)

    def _take_back(self, row: int) -> "_PendingResult | None":
        uid = self._uid_of.get(row)
        if uid is None or uid not in self._pending:
            return None
        try:
            self.generator.remove([uid])
        except BaseException:
            self.usable = False
            raise
        state = self._pending[uid]
        self._retire(uid)
        return state

    def step(self, waiting = None) -> Iterator[GenerationEvent]:
        if not self._pending:
            return
        try:
            responses = self._next_generated()
            if not responses:
                raise RuntimeError(
                    "mlx-lm ended its event stream before every request "
                    "reported a finish reason."
                )
            values = self._logprob_values(responses) if self.adapter.defaults.logprob_arrays else {}
            for response in responses:
                yield from self._consume(response, values.get(response.uid))
        except BaseException:
            self.usable = False
            raise

    def _next_generated(self) -> list:
        """``next_generated()``, telling watched rows each prompt chunk mlx-lm ran."""
        if not self._progress:
            return self.generator.next_generated()
        while True:
            prompting, generated = self.generator.next()
            for response in prompting:
                watched = self._progress.get(response.uid)
                if watched is None:
                    continue
                progress, offset, cached = watched
                processed, total = response.progress
                if not progress(processed + offset, total + offset, cached) or processed == total:
                    del self._progress[response.uid]
            if generated or not prompting:
                return generated

    def _logprob_values(self, responses) -> dict:
        """Each live row's sampled log-prob, copied out of the step's vocabulary rows so they can be freed."""
        import mlx.core as mx

        live = [response for response in responses if response.uid in self._pending]
        if not live:
            return {}
        picked = mx.stack([response.logprobs[int(response.token)] for response in live])
        k = self.adapter.defaults.logprob_top_k
        if not k:
            mx.async_eval(picked)
            return {response.uid: picked[row] for row, response in enumerate(live)}
        rows = mx.stack([response.logprobs for response in live])
        width = min(k, rows.shape[-1])
        ids = mx.argpartition(-rows, kth=width - 1, axis=-1)[:, :width].astype(mx.int32)
        head = mx.take_along_axis(rows, ids, axis=-1)
        if width < k:
            ids = mx.concatenate([ids, mx.full((len(live), k - width), -1, mx.int32)], axis=-1)
            head = mx.concatenate([head, mx.full((len(live), k - width), -mx.inf, head.dtype)], axis=-1)
        mx.async_eval(picked, ids, head)
        return {response.uid: (picked[row], ids[row], head[row]) for row, response in enumerate(live)}

    def close(self):
        self._progress.clear()
        self.generator.close()

    def _retire(self, uid: int):
        row = self._row_of.pop(uid, None)
        self._pending.pop(uid, None)
        self._progress.pop(uid, None)
        if row is not None:
            self._uid_of.pop(row, None)
        if self._draws is not None:
            self._draws.release(uid)

    def _logprob(self, response) -> float | None:
        return None if self.adapter.defaults.token_ids_only else _sampled_logprob(response)

    def _consume(self, response, value = None) -> Iterator[GenerationEvent]:
        state = self._pending.get(response.uid)
        if state is None:
            return
        row = self._row_of[response.uid]
        finish_reason = response.finish_reason
        if finish_reason is None:
            stopped = state.append(self.adapter.tokenizer, int(response.token), self._logprob(response), value)
            if not stopped:
                yield from _text_events(row, state)
                return
            self.generator.remove([response.uid])
            yield from _finished_events(row, state, self.adapter.tokenizer)
            self._retire(response.uid)
            return
        if finish_reason not in ("stop", "length"):
            raise RuntimeError(
                "mlx-lm emitted an unsupported finish reason: "
                f"{finish_reason!r}."
            )
        if finish_reason == "length":
            state.add_terminal(int(response.token), self._logprob(response), value)
        elif value is not None:
            state.logprob_values.append(value)
        state.finish(self.adapter.tokenizer, finish_reason, int(response.token))
        yield from _finished_events(row, state, self.adapter.tokenizer)
        self._retire(response.uid)


class _TextBatchAdapter:
    unpadded = False

    def __init__(self, model, tokenizer, defaults: GenerationDefaults):
        generate_module = importlib.import_module("mlx_lm.generate")
        sample_utils_module = importlib.import_module("mlx_lm.sample_utils")
        _probe_text_api(generate_module)
        _probe_sampler_api(sample_utils_module)
        self.batch_generator_type = generate_module.BatchGenerator
        self.make_sampler = sample_utils_module.make_sampler
        self.sample_utils = sample_utils_module
        self.model = model
        self.unpadded = getattr(model, "prefill_alone", False) or _pads_reach_state(model)
        self.tokenizer = tokenizer
        self.defaults = defaults

    def stream(self, requests: Sequence[GenerationRequest]) -> Iterator[GenerationEvent]:
        session = _TextBatchSession(self)
        active_error = None
        try:
            share = self.defaults.share_prompt_prefill or getattr(self.model, "prefill_alone", False)
            sharing = session.prefix_counts(requests) if share else {}
            # A prefix is kept only while a row within the next window reuses it, which bounds retained prefixes.
            window = max(1, int(self.defaults.completion_batch_size)) if sharing else len(requests)
            pending = collections.deque(
                (request, tuple(_encode_prompt(self.tokenizer, request)) if sharing and request.image is None else None)
                for request in requests
            )
            prefixes = {}

            def admit():
                while pending and session.rows_in_flight < window:
                    request, key = pending.popleft()
                    if key not in sharing:
                        session.add(request)
                        continue
                    progress = None
                    if key not in prefixes:
                        # The row that waits for the prefix hears it prefilled; rows reusing it count it cached.
                        progress = _PromptProgress.of(request)
                        prefixes[key] = session.prefill_prompt(key, progress)
                    session.add(request, prefixes[key], progress)
                    if all(key != upcoming for _, upcoming in itertools.islice(pending, window)):
                        del prefixes[key]

            admit()
            while session.rows_in_flight:
                yield from session.step()
                admit()
        except BaseException as exc:
            active_error = exc
            raise
        finally:
            try:
                session.close()
            except BaseException as close_error:
                if active_error is None:
                    raise
                try:
                    warnings.warn(
                        "BatchGenerator.close() failed while preserving an "
                        f"active {type(active_error).__name__}: {close_error}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                except BaseException:
                    pass


_VLM_BATCH_MODULES = ("mlx_vlm.generate", "mlx_vlm.generate.ar")
_VLM_STREAM_MODULES = ("mlx_vlm.generate", "mlx_vlm.generate.dispatch", "mlx_vlm.generate.ar")
_MISSING = object()


def _installed_mlx_vlm_version() -> str:
    """Describe the installed mlx-vlm for diagnostics (see the mlx-lm twin)."""

    try:
        from importlib.metadata import version

        installed = version("mlx-vlm")
    except Exception:
        installed = None
    if not isinstance(installed, str) or not installed.strip():
        return "the installed mlx-vlm"
    return f"mlx-vlm {installed.strip().splitlines()[0]}"


def _vlm_api_shape_error(details: str) -> RuntimeError:
    return RuntimeError(
        "Unsupported mlx-vlm batch-generation API shape "
        f"({details}) in {_installed_mlx_vlm_version()}. Batched vision "
        "generation needs a BatchGenerator that streams per-token events; "
        "upgrade or reinstall mlx-vlm, or use model.generate for sequential "
        "decoding."
    )


def _resolve_module_attr(candidates: Sequence[str], attribute: str):
    """Imported by name: attribute access on the package can shadow the submodule."""

    broken = None
    for name in candidates:
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            # Absent candidate, unless what is missing is a dependency of it.
            missing = exc.name
            if broken is None and missing and not name.startswith(missing):
                broken = exc
            continue
        except Exception as exc:
            if broken is None:
                broken = exc
            continue
        if getattr(module, attribute, None) is not None:
            return module
    if broken is not None:
        # A partial install is not an unsupported release; say which it is.
        raise broken
    return None


_PREFILL_PROGRESS = contextvars.ContextVar("unsloth_vlm_prefill_progress", default = None)
_PREFILL_BAR_LOCK = threading.Lock()


def _open_prefill_scope(prune = False):
    scope = _PREFILL_PROGRESS.get()
    while scope is not None and scope[0] is None:
        scope = scope[1]
    node = scope if prune else None
    while node is not None:  # drop closed scopes from the chain
        link = node[1]  # read once: contexts copied from one another share these cells
        while link is not None and link[0] is None:
            link = link[1]
        node[1] = node = link
    return scope


def _prefill_bar_class(base):
    """``base`` (tqdm) also reporting mlx-vlm's ``Prefill`` bar, advanced once a chunk is evaluated."""

    class PrefillBar:
        def __init__(self, *args, **kwargs):
            self._bar = base(*args, **kwargs)
            # The bar reports to the scope open when its prompt started, and stops when that closes.
            self._scope = _open_prefill_scope() if kwargs.get("desc") == "Prefill" else None
            self._total, self._done = kwargs.get("total"), 0

        def __enter__(self):
            self._bar.__enter__()
            return self

        def __exit__(self, *exc):
            return self._bar.__exit__(*exc)

        def update(self, n = 1):
            updated = self._bar.update(n)
            report = self._scope and self._scope[0]
            if report is not None:
                self._done += n
                report(self._done, self._total)
            return updated

        def __getattr__(self, name):
            return getattr(self._bar, name)

    PrefillBar._unsloth_prefill_bar_base = base
    return PrefillBar


def _install_prefill_bar() -> None:
    module = _resolve_module_attr(("mlx_vlm.generate.ar", "mlx_vlm.generate"), "generate_step")
    with _PREFILL_BAR_LOCK:
        bar = getattr(module, "tqdm", None)
        if bar is not None and not hasattr(bar, "_unsloth_prefill_bar_base"):
            module.tqdm = _prefill_bar_class(bar)


@contextmanager
def vlm_prefill_progress(callback: Callable[[int, int], None]):
    """callback(processed, total) excludes any reused prefix and never reports the last token."""
    if not callable(callback):
        raise TypeError("callback must be callable.")
    _install_prefill_bar()
    # [callback, the scope it shadows]: a cleared one defers to the next still open.
    scope = [callback, _open_prefill_scope(prune = True)]
    token = _PREFILL_PROGRESS.set(scope)
    try:
        yield
    finally:
        # Cleared, not only unset: it may close from another context, or before a scope opened in it.
        scope[0] = None
        if _PREFILL_PROGRESS.get() is scope:
            try:
                _PREFILL_PROGRESS.reset(token)
            except ValueError:
                pass


_CHUNK_SETTLE = "mx.eval([c.state for c in prompt_cache])"


def _honors_logits_to_keep(model) -> bool:
    target = model._target if type(model) is _ForwardWidth else model
    for cls in type(target).__mro__:
        if (call := vars(cls).get("__call__")) is None:
            continue
        code = getattr(inspect.unwrap(call), "__code__", None)
        if code is None:
            return False
        if "logits_to_keep" in code.co_varnames or "logits_to_keep" in code.co_consts:
            return True
        if "super" not in code.co_names and "__class__" not in code.co_freevars:
            return False
    return False


def _can_merge_last_token(model, cache, draft_model, draft_kind, prefill_step_size, kwargs) -> bool:
    from .inference import cache_only_tail_entry

    target = model._target if type(model) is _ForwardWidth else model
    if not prefill_step_size or "decoder_input_ids" in kwargs or cache_only_tail_entry(target, cache) is not None:
        return False
    if draft_model is not None and draft_kind != "dflash":
        draft_cls = getattr(sys.modules.get("unsloth_zoo.mlx.speculative"), "SpeculativeDraft", None)
        if draft_cls is None or not isinstance(draft_model, draft_cls):
            return False
    return _honors_logits_to_keep(target)


_CACHE_MODULES = ("mlx_vlm.models.cache", "mlx_lm.models.cache")
_REWIND_KINDS = {"KVCache": "kv", "RaggedKVCache": "kv", "QuantizedKVCache": "qkv", "RotatingKVCache": "rot", "CacheList": "list"}


def _cache_kind(entry):
    return _REWIND_KINDS.get(type(entry).__name__) if type(entry).__module__ in _CACHE_MODULES else None


def _can_checkpoint_previous(cache) -> bool:
    from .offload import _prefill_capture

    if not isinstance(cache, list) or not cache or getattr(_prefill_capture, "request", None) is not None:
        return False
    return all((k := _cache_kind(e)) is not None and (k != "list" or _can_checkpoint_previous(list(e.caches))) for e in cache)


def _can_merge_checkpoints(cache, checkpoint_lengths, total: int) -> bool:
    return not checkpoint_lengths or (len(checkpoint_lengths) == 1 and checkpoint_lengths[0] == total - 1 and _can_checkpoint_previous(cache))


def _prefill_loop_continues(remaining: int, step: int, merge: bool, cache, checkpoint_lengths, total: int,
                            at_checkpoint: bool = False) -> bool:
    ckpts = checkpoint_lengths[1:] if at_checkpoint else checkpoint_lengths
    return remaining > (step if merge and _can_merge_checkpoints(cache, ckpts, total) else 1)


def _cache_cursor(entry):
    return tuple(_cache_cursor(c) for c in entry.caches) if _cache_kind(entry) == "list" else getattr(entry, "offset", 0)


def _previous_cache_entry(entry, before, mx):
    kind = _cache_kind(entry)
    if kind is None:
        return None
    if kind == "list":
        sub = [_previous_cache_entry(c, b, mx) for c, b in zip(entry.caches, before)]
        return None if any(c is None for c in sub) else type(entry)(*sub)
    prev = copy.copy(entry)
    if entry.keys is None or _cache_cursor(entry) <= before:
        return prev
    prev.offset = end = entry.offset - 1
    if kind == "kv":
        prev.keys, prev.values = entry.keys[..., :end, :], entry.values[..., :end, :]
    elif kind == "qkv":
        prev.keys = type(entry.keys)(x[..., :end, :] for x in entry.keys)
        prev.values = type(entry.values)(x[..., :end, :] for x in entry.values)
    else:
        # _update_concat (rows > 1) leaves keys in temporal order; copy out if the buffer exceeds max_size.
        k, v = entry.keys[..., :-1, :], entry.values[..., :-1, :]
        drop = k.shape[2] - entry.max_size
        if drop > 0:
            prev.keys, prev.values, prev._idx = entry._trim(drop, k), entry._trim(drop, v), entry.max_size
        else:
            prev.keys, prev.values = (mx.contiguous(k), mx.contiguous(v)) if entry.keys.shape[2] > entry.max_size else (k, v)
            prev._idx = k.shape[2]
    return prev


def _trim_rotating_tail(cache) -> None:
    if cache is None:
        return
    import mlx.core as mx

    for entry in cache:
        cls = type(entry)
        if cls.__module__ not in _CACHE_MODULES:
            continue
        if cls.__name__ == "CacheList":
            _trim_rotating_tail(entry.caches)
        elif cls.__name__ in ("RotatingKVCache", "BatchRotatingKVCache"):
            keys, max_size = entry.keys, entry.max_size
            if (keys is None or keys.shape[2] <= max_size or getattr(entry, "rotated", False)
                    or getattr(entry, "_lengths", None) is not None or entry._idx != keys.shape[2]):
                continue
            drop = keys.shape[2] - max_size
            k, v = entry._trim(drop, keys), entry._trim(drop, entry.values)
            if cls.__name__ == "BatchRotatingKVCache":
                k, v = mx.contiguous(k), mx.contiguous(v)
                entry.left_padding = entry.left_padding - drop
                k = mx.depends(k, (entry.left_padding, entry.offset))
            entry.keys, entry.values, entry._idx = k, v, max_size


def _prefill_chunk(model, /, *args, _consumer=None, **kwargs):
    from .inference import _INT8_PREFILL_CHECKS, _early_prefill_submit, cache_only_tail, centered_chunk_tail

    checks = _INT8_PREFILL_CHECKS.get()
    entry = None
    if _consumer is not None and checks in (None, True):
        entry = centered_chunk_tail(model._target if type(model) is _ForwardWidth else model, _consumer, kwargs)
    if checks is True:
        return _int8_prefill(model, False, None, args, kwargs.pop("cache"), kwargs, tail = entry)
    with _early_prefill_submit(), cache_only_tail(entry) if entry is not None and checks is None else nullcontext():
        return model(*args, **kwargs)


def _prefill_final_step(model, inputs, /, *, inputs_embeds=None, cache=None, _tail_checkpoint=None, _gpu_busy=False, **kwargs):
    rows = inputs_embeds.shape[1] if inputs_embeds is not None else (inputs.shape[1] if getattr(inputs, "ndim", 0) >= 2 else 1)
    if rows <= 1:
        return model(inputs, inputs_embeds=inputs_embeds, cache=cache, **kwargs)
    import mlx.core as mx
    from .inference import _INT8_PREFILL_CHECKS, _early_prefill_submit, cache_only_tail, last_token_tail_entry

    pending = _tail_checkpoint if _tail_checkpoint and _tail_checkpoint[0] is not None and _tail_checkpoint[1] else None
    before = [_cache_cursor(e) for e in cache] if pending is not None and cache is not None else None
    entry = last_token_tail_entry(model._target if type(model) is _ForwardWidth else model, cache, kwargs)
    if _INT8_PREFILL_CHECKS.get() is True:
        out = _int8_prefill(model, False, None, (inputs,), cache, {"inputs_embeds": inputs_embeds, **kwargs}, tail=entry, keep=1)
    else:
        with _early_prefill_submit(not _gpu_busy), cache_only_tail(entry, keep=1):
            out = model(inputs, inputs_embeds=inputs_embeds, cache=cache, **kwargs)
    # Rewind the penultimate checkpoint after int8 checks/rollback, before _trim_rotating_tail drops row 0.
    if pending is not None and before is not None:
        cb, lengths, quantize = pending
        length = lengths.pop(0)
        prev = [_previous_cache_entry(e, b, mx) for e, b in zip(cache, before)]
        if all(e is not None for e in prev):
            if quantize is not None:
                quantize(prev)
            cb(length, prev)
    _trim_rotating_tail(cache)
    return out


def _patch_merge_last_token(tree, loop) -> bool:
    step_fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_step"), None)
    params = {a.arg for a in tree.args.args + tree.args.kwonlyargs}
    if (step_fn is None or "'logits_to_keep': 1" not in ast.unparse(step_fn)
            or not {"draft_model", "draft_kind", "prefill_step_size"} <= params or getattr(tree.args.kwarg, "arg", None) != "kwargs"):
        return False
    step_calls = [n for n in ast.walk(step_fn) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                  and ast.unparse(n.value) == "model.language_model(y, inputs_embeds=inputs_embeds, cache=prompt_cache, **step_kwargs)"]
    trim_ifs = [n for n in ast.walk(tree) if isinstance(n, ast.If) and ast.unparse(n.test) == "not checkpoint_only"
                and len(n.body) == 1 and ast.unparse(n.body[0]) == "input_ids = input_ids[:, -1:]"]
    parent_block = next((b for p in ast.walk(tree) for a in ("body", "orelse")
                         if isinstance(b := getattr(p, a, None), list) and loop in b), None)
    if (parent_block is None or len(step_calls) != 1 or len(trim_ifs) != 1
            or not {"checkpoint_lengths", "processed_tokens", "prompt_cache_checkpoint", "quantize_cache_fn"}
            <= {n.id for n in ast.walk(loop) if isinstance(n, ast.Name)}):
        return False
    loop.test = ast.parse(
        "_unsloth_more(inputs_embeds.shape[1], prefill_step_size, _unsloth_merge, prompt_cache, checkpoint_lengths, processed_tokens + inputs_embeds.shape[1])"
    ).body[0].value
    trim_ifs[0].test = ast.parse("not checkpoint_only and inputs_embeds.shape[1] == 1").body[0].value
    call = step_calls[0].value
    call.args, call.func = [call.func, *call.args], ast.Name("_unsloth_final_step", ast.Load())
    call.keywords.insert(0, ast.keyword("_gpu_busy", ast.Name("_unsloth_release", ast.Load())))
    call.keywords.insert(0, ast.keyword("_tail_checkpoint", ast.parse("(prompt_cache_checkpoint, checkpoint_lengths, quantize_cache_fn) if _unsloth_merge else None").body[0].value))
    parent_block.insert(parent_block.index(loop), ast.parse(
        "_unsloth_merge = _unsloth_can_merge(model.language_model, prompt_cache, draft_model, draft_kind, prefill_step_size, kwargs)"
    ).body[0])
    return True


@functools.cache
def _overlapped_prefill(generate_step):
    """Submit the last chunk before the first-token step, merge the last token when safe, and check int8 per chunk."""
    from .inference import _function_from_ast, _pinned_body

    body = getattr(generate_step, "__wrapped__", None)
    if not isinstance(body, types.FunctionType) or body.__closure__:
        return None
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(body))).body[0]
    except (OSError, TypeError, SyntaxError):
        return None
    loops = [node for node in ast.walk(tree) if isinstance(node, ast.While) and ast.unparse(node.test) == "inputs_embeds.shape[1] > 1"]
    stream = body.__globals__.get("on_generation_stream")
    if len(loops) != 1 or stream is None or [ast.unparse(node) for node in tree.decorator_list] != ["on_generation_stream"]:
        return None
    statements = [ast.unparse(node) for node in loops[0].body]
    if (statements.count(_CHUNK_SETTLE) != 1 or statements.count("mx.clear_cache()") != 1
            or "inputs_embeds = inputs_embeds[:, n_to_process:]" not in statements[statements.index(_CHUNK_SETTLE):statements.index("mx.clear_cache()")]):
        return None
    submits = [index for index, node in enumerate(tree.body) if ast.unparse(node) == "mx.async_eval(y, logprobs)"]
    if len(submits) != 1 or not any(loops[0] in ast.walk(node) for node in tree.body[:submits[0]]):
        return None
    settle, release = statements.index(_CHUNK_SETTLE), statements.index("mx.clear_cache()")
    loops[0].body[settle] = ast.parse(f"(mx.eval if inputs_embeds.shape[1] > n_to_process + 1 else mx.async_eval)({_CHUNK_SETTLE[8:-1]})").body[0]
    loops[0].body[release] = ast.parse("if inputs_embeds.shape[1] > 1:\n    mx.clear_cache()\nelse:\n    _unsloth_release = True").body[0]
    # Released before this submit, the last chunk's in-flight buffers would return to the cache after the release.
    tree.body.insert(submits[0] + 1, ast.parse("if _unsloth_release:\n    mx.clear_cache()").body[0])
    start = int(ast.get_docstring(tree) is not None)
    for stmt in loops[0].body[:settle]:
        if (isinstance(stmt, ast.Assign) and isinstance(call := stmt.value, ast.Call)
                and ast.unparse(call.func) == "model.language_model"
                and any(ast.unparse(k) == "cache=prompt_cache" for k in call.keywords)):
            call.args = [call.func, *call.args]
            call.func = ast.Name("_unsloth_chunk", ast.Load())
            if _pinned_body(body, "715fa5761fd6671e"):
                call.keywords.insert(0, ast.keyword("_consumer", ast.Name("speculative_prefill", ast.Load())))
            tree.body.insert(start, ast.parse(f"from {__name__} import _prefill_chunk as _unsloth_chunk").body[0])
            break
    if _patch_merge_last_token(tree, loops[0]):
        loops[0].body[settle] = ast.parse(
            f"(mx.eval if _unsloth_more(inputs_embeds.shape[1] - n_to_process, prefill_step_size, _unsloth_merge, prompt_cache, checkpoint_lengths, processed_tokens + inputs_embeds.shape[1], bool(checkpoint_lengths and processed_tokens + n_to_process == checkpoint_lengths[0])) else mx.async_eval)({_CHUNK_SETTLE[8:-1]})"
        ).body[0]
        loops[0].body[release] = ast.If(copy.deepcopy(loops[0].test), ast.parse("mx.clear_cache()").body, ast.parse("_unsloth_release = True").body)
        tree.body.insert(start, ast.parse("_unsloth_merge = False").body[0])
        tree.body.insert(start, ast.parse(
            f"from {__name__} import _can_merge_last_token as _unsloth_can_merge, _prefill_loop_continues as _unsloth_more, _prefill_final_step as _unsloth_final_step"
        ).body[0])
    tree.body.insert(start, ast.parse("_unsloth_release = False").body[0])
    return functools.wraps(generate_step)(stream(_function_from_ast(body, tree)))


def install_overlapped_prefill() -> None:
    try:
        ar, dispatch = importlib.import_module("mlx_vlm.generate.ar"), importlib.import_module("mlx_vlm.generate.dispatch")
    except ImportError:
        return
    # Every released mlx-vlm with generate.ar defines generate_step there; a stub or partial module may not.
    step = getattr(ar, "generate_step", None)
    if step is not None and getattr(dispatch, "generate_step", None) is step and (overlapped := _overlapped_prefill(step)):
        dispatch.generate_step = overlapped


def _probe_vlm_api(batch_module):
    """Verify the event-level mlx-vlm control surface used by this adapter."""

    generator = getattr(batch_module, "BatchGenerator", None)
    if generator is None:
        raise _vlm_api_shape_error("BatchGenerator missing")
    response = getattr(getattr(batch_module, "GenerationBatch", None), "Response", None)
    if response is None:
        raise _vlm_api_shape_error("no per-token Response class found")
    fields = set(getattr(response, "__dataclass_fields__", {}))
    required = {"uid", "token", "finish_reason"}
    missing = sorted(required - fields)
    if missing:
        raise _vlm_api_shape_error(
            f"per-token Response lacks {', '.join(missing)}"
        )
    if "token_logprob" not in fields:
        raise _vlm_api_shape_error("per-token Response lacks token_logprob")
    for name in ("insert", "next", "remove"):
        if not callable(getattr(generator, name, None)):
            raise _vlm_api_shape_error(f"BatchGenerator.{name} missing")
    try:
        constructor = inspect.signature(generator.__init__).parameters
    except (TypeError, ValueError) as exc:
        raise _vlm_api_shape_error(
            "BatchGenerator call signatures are unavailable"
        ) from exc
    required = {"prefill_batch_size", "completion_batch_size"}
    absent = sorted(required - set(constructor))
    if absent:
        raise _vlm_api_shape_error(
            f"BatchGenerator constructor missing {', '.join(absent)}"
        )
    if not _vlm_batches_observable(batch_module):
        raise _vlm_api_shape_error("its sampler is not told which row it draws for")
    return constructor


def _statements(body):

    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        yield node
        yield from _statements(list(ast.iter_child_nodes(node)))


def _function_of(method):
    function = inspect.unwrap(method)
    function = getattr(function, "__func__", function)
    if not isinstance(function, types.FunctionType):
        raise TypeError("no source to read")
    return function


def _per_function(read):
    """Memoise `read` per function and code object, weakly: a model's own closure may hold the model."""

    known = weakref.WeakKeyDictionary()

    @functools.wraps(read)
    def remembered(function):
        code = function.__code__
        entry = known.get(function)
        if entry is None or entry[0] is not code:
            known[function] = entry = (code, read(function))
        return entry[1]

    return remembered


def _definition(function):
    definition = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    if not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise TypeError("not a function definition")
    return definition


def _draws_by_position(owner, method) -> bool:
    """Whether this draw hands the sampler the rows and positions it draws at."""

    try:
        return _function_draws_by_position(_function_of(getattr(owner, method)))
    except (AttributeError, OSError, TypeError, SyntaxError, IndentationError):
        return False


@_per_function
def _function_draws_by_position(function) -> bool:

    for node in _statements(_definition(function).body):
        if not isinstance(node, ast.Call):
            continue
        called = node.func
        name = (
            called.attr if isinstance(called, ast.Attribute)
            else called.id if isinstance(called, ast.Name)
            else None
        )
        given = {keyword.arg: keyword.value for keyword in node.keywords}
        # mlx-vlm 0.7.12 draws through a module helper that hands the positions on.
        helper = function.__globals__.get(name) if name == "_sample_batch_tokens" else None
        if isinstance(helper, types.FunctionType) and _given(given, "positions"):
            if _function_draws_by_position(helper):
                return True
            continue
        if name == "_sample_with_positions" and _given(given, "row_ids") and _given(given, "positions"):
            return True
    return False


def _given(keywords: dict, argument: str) -> bool:
    value = keywords.get(argument)
    return value is not None and not (isinstance(value, ast.Constant) and value.value is None)


def _vlm_batches_observable(batch_module) -> bool:

    generator = getattr(batch_module, "BatchGenerator", None)
    code = getattr(getattr(generator, "__init__", None), "__code__", None)
    if not {"_prompt_batch", "_generation_batch"}.issubset(
        getattr(code, "co_names", ())
    ):
        return False
    return _draws_by_position(
        getattr(batch_module, "PromptProcessingBatch", None), "generate"
    ) and _draws_by_position(
        getattr(batch_module, "GenerationBatch", None), "_step"
    )


_LAYER_MAJOR_PROMPT_KWARGS = frozenset({"deepstack_visual_embeds"})


def _padded_prompt_kwargs(batch_module) -> frozenset:

    return frozenset({
        "inputs_embeds",
        *batch_module._SEQUENCE_ALIGNED_PROMPT_KWARGS,
    })


def _row_shape(key, value, padded: frozenset):

    shape = getattr(value, "shape", None)
    if shape is None:
        if isinstance(value, (list, tuple)):
            return (type(value).__name__,
                    tuple(_row_shape(key, item, padded) for item in value))
        if value is None or isinstance(value, (str, bytes, int, float, bool)):
            return value
        return type(value).__name__
    shape = list(shape)
    if key in padded:
        axis = 2 if key == "position_ids" and len(shape) == 3 else 1
        if axis < len(shape):
            shape[axis] = None
    return tuple(shape)


def _row_signature(prepared: dict, padded: frozenset) -> dict:
    return {key: _row_shape(key, value, padded) for key, value in prepared.items()}


@_per_function
def _binds_self(function):
    """Whether this function binds something on ``self``, and the ``self`` methods it calls."""

    definition = _definition(function)
    nested = {
        inner for node in ast.walk(definition)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        and node is not definition
        for inner in ast.walk(node)
    }
    calls = set()
    for node in ast.walk(definition):
        if node in nested:
            continue
        targets = (
            list(node.targets) if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For, ast.AsyncFor,
                                 ast.comprehension))
            else [item.optional_vars for item in node.items if item.optional_vars]
            if isinstance(node, (ast.With, ast.AsyncWith))
            else []
        )
        while targets:
            target = targets.pop()
            if isinstance(target, (ast.Tuple, ast.List)):
                targets.extend(target.elts)
                continue
            if isinstance(target, ast.Starred):
                targets.append(target.value)
                continue
            while isinstance(target, (ast.Attribute, ast.Subscript)):
                target = target.value
            if isinstance(target, ast.Name) and target.id == "self":
                return True, ()
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "setattr"
                and node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "self"
            ):
                return True, ()
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "self"
            ):
                calls.add(node.func.attr)
    return False, tuple(sorted(calls))


def _keeps_what_it_prepared(model, method = "get_input_embeddings") -> bool:
    """Mutating a held container or reaching self indirectly is not detected."""

    seen = set()

    def follows(name, entry = False) -> bool:
        if name in seen:
            return False
        seen.add(name)
        try:
            binds, calls = _binds_self(_function_of(getattr(model, name)))
        except (AttributeError, OSError, TypeError, SyntaxError, IndentationError):
            return entry
        return binds or any(follows(call) for call in calls)

    return follows(method, entry = True)


def _require_streamable_vlm(adapter: "_VLMBatchAdapter") -> None:

    if _keeps_what_it_prepared(adapter.model):
        raise ValueError(
            "This model keeps what it worked out about one request, which a "
            "batch admitting requests one at a time would hand to whichever "
            "prepared last. Generate it with generate_batch or stream_batch, "
            "which prepare a whole batch together."
        )


def _ensure_quantized_decode_mask(language = None):
    language = language or sys.modules.get("mlx_vlm.models.qwen3_5.language")
    original = getattr(language, "_create_qwen3_5_attention_mask", None)
    if not callable(original) or getattr(original, "_unsloth_quantized_padding", False):
        return

    @functools.wraps(original)
    def attention_mask(h, cache):
        mask = original(h, cache)
        # Packed attention declines the sentinel fast path and needs the actual padding mask.
        if isinstance(mask, str) and mask == "left_padded_decode" and hasattr(cache, "bits"):
            return cache.make_mask(h.shape[1], return_array = True)
        return mask

    attention_mask._unsloth_quantized_padding = True
    language._create_qwen3_5_attention_mask = attention_mask


def _resolve_vlm_batch_module():

    _ensure_quantized_decode_mask()
    batch_module = _resolve_module_attr(_VLM_BATCH_MODULES, "BatchGenerator")
    if batch_module is None:
        raise _vlm_api_shape_error("no importable module exposes BatchGenerator")
    # Bind the module the class is DEFINED in, where the private helpers live.
    defining = getattr(batch_module.BatchGenerator, "__module__", None)
    if defining and defining != batch_module.__name__:
        try:
            batch_module = importlib.import_module(defining)
        except Exception:
            pass
    return batch_module


def row_logits_processors_unavailable_reason() -> str | None:
    """Why a batched vision row here cannot carry its own logits processors: only when batching is refused outright."""

    try:
        _probe_vlm_api(_resolve_vlm_batch_module())
    except Exception as refusal:
        return str(refusal)
    return None


_ROW_PREFILL_KEY = "_unsloth_row_prefill"
_ROW_PREFILL_LOCK = threading.Lock()
_MEDIA_TOKEN_ATTRS = ("image_token_id", "image_token_index", "video_token_id", "video_token_index")


@dataclass
class _RowPrefill:
    """A row's own cache and checkpoints, carried to its prompt batch in its prompt kwargs."""

    cache: list
    prefix: int
    checkpoint: Callable[[int, list], None]
    lengths: frozenset[int]
    quantize: Callable[[list], None] | None = None
    # Takes the row when called: a hook holding its own row would keep the row's cache alive until a cyclic GC.
    reopen: Callable[["_RowPrefill", dict], dict] | None = None
    step: int | None = None


def _slice_row_inputs(batch_module, prompt_kwargs: dict, length: int, start: int) -> dict:
    aligned = batch_module._is_sequence_aligned_prompt_kwarg
    sliced = {}
    for key, value in prompt_kwargs.items():
        if key == "inputs_embeds":
            value = value[:, start:]
        elif hasattr(value, "shape") and aligned(key, value, length):
            value = batch_module._slice_sequence_aligned_prompt_kwarg(key, value, start = start)
        sliced[key] = value
    return sliced


def _schedules_prefill(generator, defaults) -> bool:
    # mlx-vlm 0.7.0 added the prefix cache, which admits prompts its own way.
    return defaults.prefill_batch_size == 1 and getattr(generator, "apc", None) is None


def _prompt_tokens_left(batch) -> int | None:
    embeds = getattr(batch, "_inputs_embeds", None)
    return None if embeds is None else int(embeds.shape[1])


def _queued_tokens_left(sequence) -> int:
    # Media can expand past its placeholder ids, so count what the prefill will run.
    embeds = (sequence[3] or {}).get("inputs_embeds")
    return len(sequence[1]) if embeds is None else int(embeds.shape[1])


def _checked_int8_cache_state(cache):
    import mlx.core as mx
    from mlx.utils import tree_map
    from mlx_vlm.models import cache as caches
    from mlx_vlm.models.cache import ArraysCache, BatchKVCache, KVCache, QuantizedKVCache
    from .inference import _loaded_module

    if type(cache) is not list:
        return None
    ragged = (getattr(caches, name, None) for name in ("RaggedKVCache", "RaggedBatchKVCache"))  # mlx-vlm >= 0.8.6
    qwen4 = _loaded_module("mlx_vlm.models.qwen4_exp.language")
    qsa_kv = getattr(qwen4, "QSAKVCache", None)
    qsa_qkv = getattr(qwen4, "QSAQuantizedKVCache", None)
    qsa_batch = getattr(qwen4, "BatchQSAKVCache", None)
    kv_types = tuple(t for t in (BatchKVCache, KVCache, QuantizedKVCache, qsa_kv, qsa_qkv, *ragged) if t is not None)
    overwriting = (ArraysCache, getattr(caches, "RotatingKVCache", None))
    inkling_kv = (KVCache, getattr(caches, "RotatingKVCache", None), getattr(caches, "AttentionSinkKVCache", None))
    cache_list = getattr(caches, "CacheList", None)
    copy = lambda value: mx.array(value) if isinstance(value, mx.array) else value
    state = []
    for entry in cache:
        if getattr(entry, "is_speculating", False):
            return None
        entry_type = type(entry)
        if entry_type in overwriting:
            state.append((entry, tree_map(copy, vars(entry))))
        elif entry_type is cache_list:
            children = getattr(entry, "caches", ())
            if (type(children) is not tuple or len(children) != 2 or type(children[0]) not in inkling_kv
                    or type(children[1]) is not ArraysCache
                    or any(getattr(child, "is_speculating", False) for child in children)):
                return None
            state.append((entry, {"caches": children}))
            # MLX slice assignment replaces the descriptor. A second handle retains the old buffer.
            state.extend((child, tree_map(copy, vars(child))) for child in children)
        elif entry_type in kv_types:
            state.append((entry, tree_map(copy, {k: v for k, v in vars(entry).items() if k not in ("keys", "values")})))
        elif qsa_batch is not None and entry_type is qsa_batch and type(getattr(entry, "kv_cache", None)) in kv_types:
            inner = entry.kv_cache
            state.append((entry, tree_map(copy, {k: v for k, v in vars(entry).items() if k != "kv_cache"})))
            state.append((inner, tree_map(copy, {k: v for k, v in vars(inner).items() if k not in ("keys", "values")})))
        else:
            return None
    return state


def _checked_int8_prefill(model, cache_only, /, *args, cache, **kwargs):
    """cache_only: the caller keeps only the cache. Positional so no model kwarg can collide with it."""
    return _int8_prefill(model, cache_only, None, args, cache, kwargs)


def _unread_int8_prefill(model, cache_only, unread, /, *args, cache, **kwargs):
    """`_checked_int8_prefill` leaving its checks queued and unread, with its rollback, in ``unread``."""
    return _int8_prefill(model, cache_only, unread, args, cache, kwargs)


def _roll_back_int8(cache, original, state) -> None:
    cache[:] = original
    for target, fields in state:
        target.__dict__.update(fields)


def _int8_prefill(model, cache_only, unread, args, cache, kwargs, *, tail = None, keep = 0):
    import mlx.core as mx
    from .inference import _INT8_PREFILL_CHECKS, _int8_checks_pass, cache_only_tail, cache_only_tail_entry
    from .nax import _W8A8_ACT_CACHE

    state = _checked_int8_cache_state(cache)
    if state is None:
        with cache_only_tail(None):
            return model(*args, cache=cache, **kwargs)
    entry = cache_only_tail_entry(model._target if type(model) is _ForwardWidth else model, cache) if cache_only else tail
    original = tuple(cache)
    checks = []
    accepted = False
    token = _INT8_PREFILL_CHECKS.set(checks)
    cache_token = _W8A8_ACT_CACHE.set([None])
    try:
        with cache_only_tail(entry, keep=keep):
            output = model(*args, cache=cache, **kwargs)
        if unread is not None and checks:
            mx.async_eval(checks)
            unread.append((checks, original, state))
            accepted = True
        accepted = accepted or not checks or _int8_checks_pass(checks)
        if accepted:
            return output
    finally:
        _W8A8_ACT_CACHE.reset(cache_token)
        _INT8_PREFILL_CHECKS.reset(token)
        if not accepted:
            _roll_back_int8(cache, original, state)

    del output, checks
    token = _INT8_PREFILL_CHECKS.set(False)
    try:
        with cache_only_tail(entry, keep=keep) if keep else cache_only_tail(None):
            return model(*args, cache=cache, **kwargs)
    finally:
        _INT8_PREFILL_CHECKS.reset(token)


# Fingerprints: prompt_step of mlx-vlm <= 0.8.4 and 0.8.5; append of <= 0.8.5 and 0.8.6.
_CACHE_ONLY_STEP_CONTRACT = {"mlx_vlm.generate.ar": {"PromptProcessingBatch.prompt_step": ("09adc871ae3fc44f", "37678e231bb0c366")},
                             "mlx_vlm.speculative.utils": {"SpeculativePrefill.append": ("100db78da92c9911", "7a2fd221e76fbd67")}}
_HOST_IDS_STEP_CONTRACT = {"mlx_vlm.generate.ar": _CACHE_ONLY_STEP_CONTRACT["mlx_vlm.generate.ar"]}
_MERGE_LAST_BATCH_CONTRACT = {"mlx_vlm.generate.ar": {
    "PromptProcessingBatch.needs_processing": "35d0af87038fa2ae",
    "PromptProcessingBatch.prompt_step": "37678e231bb0c366",
    "PromptProcessingBatch.generate": "355771a4ad741da8",
}}


def _cache_only_step(batch, base) -> bool:
    from .inference import _live_tap_request, _loaded_module, _resolved_bindings

    batch_module, utils = _loaded_module("mlx_vlm.generate.ar"), _loaded_module("mlx_vlm.speculative.utils")
    prefill = getattr(batch, "_speculative_prefill", None)
    kind = type(prefill)
    return (
        base is getattr(batch_module, "PromptProcessingBatch", None)
        and utils is not None
        and _resolved_bindings(_CACHE_ONLY_STEP_CONTRACT, report=False) is not None
        and len(batch.uids) == 1
        and getattr(batch, "_right_pad_per_row", ()) is None
        # The speculative seam's subclass keeps more only for an MTP tail (kwargs) or layer taps, both refused here.
        and (kind is utils.SpeculativePrefill
             or kind is batch_module.SpeculativePrefill and vars(kind).get("unsloth_upstream") is utils.SpeculativePrefill)
        and prefill.kwargs == {}
        and _live_tap_request() is None
    )


def _host_ids_step(batch, base) -> bool:
    """Whether mlx-vlm's prompt step feeds its model the leading columns of ``batch._input_ids``."""
    import mlx.core as mx
    from .inference import _loaded_module, _resolved_bindings

    ids = getattr(batch, "_input_ids", None)
    return (base is getattr(_loaded_module("mlx_vlm.generate.ar"), "PromptProcessingBatch", None)
            and isinstance(ids, mx.array) and ids.ndim == 2
            and _resolved_bindings(_HOST_IDS_STEP_CONTRACT, report = False) is not None)


def _host_ids_forward(model, rows, start, inputs, /, *args, **kwargs):
    """``model`` fed ids built from ``rows``: the n-gram lookup's read of the slice it was given waits for the GPU."""
    import mlx.core as mx

    if isinstance(inputs, mx.array) and inputs.ndim == 2 and inputs.shape[0] == len(rows):
        inputs = mx.array([row[start:start + inputs.shape[1]] for row in rows], dtype = inputs.dtype)
    return model(inputs, *args, **kwargs)


def _qsa_verdict_keys() -> tuple:
    from .inference import _QSA_FUSED_VERDICTS, _QSA_VERDICTS
    return frozenset(_QSA_VERDICTS), frozenset(_QSA_FUSED_VERDICTS)


def _forget_qsa_verdicts(kept) -> None:
    """Drop QSA verdicts first recorded after ``kept``: they may have probed a cache a discarded chunk wrote."""
    from .inference import _QSA_FUSED_VERDICTS, _QSA_LOCK, _QSA_VERDICTS

    with _QSA_LOCK:
        for table, keys in zip((_QSA_VERDICTS, _QSA_FUSED_VERDICTS), kept):
            for key in [key for key in table if key not in keys]:
                table.pop(key, None)


def _discard_int8_hold(batch, held = None) -> None:
    held = held or (vars(batch).pop("_unsloth_int8_held", None) if batch is not None else None)
    if held is not None:
        _roll_back_int8(batch.prompt_cache, *held[1:3])
        vars(batch).update(held[3])
        if len(held) > 4:
            _forget_qsa_verdicts(held[4])
        batch._unsloth_discards = getattr(batch, "_unsloth_discards", 0) + 1


# What mlx-vlm's pinned prompt step and the row batch change per chunk, with the chunk size the generator gave it.
_PROMPT_STEP_FIELDS = frozenset({"_processed_prompt_columns", "_inputs_embeds", "_input_ids", "_prompt_kwargs",
                                 "_unsloth_host_ids", "_unsloth_prefilled", "_unsloth_done", "prefill_step_size"})


def _row_prefill_batch_class(base):

    class RowPrefillBatch(base):
        def __init__(self, *args, **kwargs):
            prompt_kwargs = kwargs.get("prompt_kwargs") or {}
            row = prompt_kwargs.get(_ROW_PREFILL_KEY)
            if row is not None:
                if len(kwargs.get("uids") or ()) != 1 or kwargs.get("warm_cache") is not None:
                    raise RuntimeError("A row carrying its own prompt cache must prefill alone.")
                if row.reopen is not None:
                    kwargs = row.reopen(row, kwargs)
                kwargs["prompt_kwargs"] = {
                    key: value
                    for key, value in kwargs["prompt_kwargs"].items()
                    if key != _ROW_PREFILL_KEY
                }
                kwargs["warm_cache"] = row.cache
            super().__init__(*args, **kwargs)
            self._unsloth_row = row
            self._unsloth_done = self._unsloth_cached = 0 if row is None else row.prefix
            # Past a warm row's reused prefix: _resume and reopen sliced the inputs.
            self._unsloth_columns = _prompt_tokens_left(self)
            self._unsloth_prefilled = self._unsloth_reported = 0

        def prompt_step(self):
            from .inference import _INT8_PREFILL_CHECKS

            held = vars(self).pop("_unsloth_int8_held", None)
            row = self._unsloth_row
            given = step = getattr(self, "prefill_step_size", None)
            if row is not None and step:
                # mlx-vlm 0.7.12 shrinks chunks while peers decode; configured chunks match a cold prefill bitwise.
                step = row.step or step
                done = self._unsloth_done
                embeds = getattr(self, "_inputs_embeds", None)
                end = done + (step if embeds is None else min(step, embeds.shape[1] - 1))
                # Split only a chunk ending on no checkpoint: dense policies stay whole.
                if end not in row.lengths:
                    step = min([length - done for length in row.lengths if done < length < end], default=step)
            ids, host = getattr(self, "_input_ids", None), self.__dict__.get("_unsloth_host_ids")
            if host is None or host[0] is not ids:
                host = (ids, ids.tolist(), 0) if _host_ids_step(self, base) else None
            guarded = _INT8_PREFILL_CHECKS.get() is True
            cache_only = guarded and _cache_only_step(self, base)
            # Prefix-cache bookkeeping and quantized caches do not roll back; a discard drops verdicts recorded since.
            unread = [] if (cache_only and getattr(self, "_apc_coordinator", None) is None
                            and getattr(self, "_apc_manager", None) is None
                            and (row is None or row.quantize is None)
                            and _qsa_prefill_verified()) else None
            before = None if unread is None else {
                name: dict(value) if name == "_prompt_kwargs" else value
                for name, value in vars(self).items() if name in _PROMPT_STEP_FIELDS}
            verdicts = None if unread is None else _qsa_verdict_keys()
            if guarded or host is not None:
                model = self.model
                if guarded:
                    self.model = (functools.partial(_checked_int8_prefill, model, cache_only) if unread is None
                                  else functools.partial(_unread_int8_prefill, model, cache_only, unread))
                if host is not None:
                    self.model = functools.partial(_host_ids_forward, self.model, *host[1:])
            self.prefill_step_size = step
            try:
                processed = super().prompt_step()
            except BaseException:
                _discard_int8_hold(self, held or (unread and (*unread[0], before, verdicts)))
                raise
            finally:
                self.prefill_step_size = given
                if guarded or host is not None:
                    self.model = model
            if held is not None and not self._unsloth_checked(held):
                # Both chunks are discarded: the last one runs again as without int8, then this one as before.
                self._unsloth_native()
                self.prefill_step_size = given
                return self.prompt_step()
            self._unsloth_host_ids = host and (self._input_ids, host[1], host[2] + processed)
            self._unsloth_prefilled += processed
            if unread:   # a checkpoint or the turn to decode reads the cache
                if (row is None or self._unsloth_done + processed not in row.lengths) and super().needs_processing():
                    self._unsloth_int8_held = (*unread[0], before, verdicts)
                elif not self._unsloth_checked((*unread[0], before, verdicts)):
                    return self._unsloth_native()
            if processed and row is not None:
                if row.quantize is not None:
                    row.quantize(self.prompt_cache)
                self._unsloth_done += processed
                if self._unsloth_done in row.lengths:
                    row.checkpoint(self._unsloth_done, self.prompt_cache)
            return processed

        def _unsloth_checked(self, held) -> bool:
            """Whether ``held``'s checks pass; if not, or unreadable, the cache and fields are as before its chunk."""
            from .inference import _int8_checks_pass

            passed = False
            try:
                passed = _int8_checks_pass(held[0])
            finally:
                if not passed:
                    _discard_int8_hold(self, held)
            return passed

        def _unsloth_native(self):
            from .inference import _INT8_PREFILL_CHECKS

            token = _INT8_PREFILL_CHECKS.set(False)
            try:
                return self.prompt_step()
            finally:
                _INT8_PREFILL_CHECKS.reset(token)

        def _unsloth_merge_plan(self):
            from .inference import _loaded_module, _resolved_bindings

            embeds, row = getattr(self, "_inputs_embeds", None), self._unsloth_row
            step = getattr(self, "prefill_step_size", None)
            if row is not None and step:
                step = row.step or step
            if (embeds is None or embeds.shape[1] <= 1 or not step or embeds.shape[1] > step
                    or getattr(self, "_right_pad_per_row", None) is not None
                    or base is not getattr(_loaded_module("mlx_vlm.generate.ar"), "PromptProcessingBatch", None)
                    or _resolved_bindings(_MERGE_LAST_BATCH_CONTRACT, report=False) is None
                    or self._next_apc_checkpoint_column() is not None):
                return False, None
            tail_ckpt = None
            if row is not None:
                done, end = self._unsloth_done, self._unsloth_done + embeds.shape[1]
                pending = [l for l in row.lengths if done < l < end]
                if pending:
                    if len(pending) != 1 or pending[0] != end - 1 or not _can_checkpoint_previous(self.prompt_cache):
                        return False, None
                    tail_ckpt = (row.checkpoint, pending, row.quantize)
            ok = _can_merge_last_token(self.model, self.prompt_cache, getattr(self, "draft_model", None),
                                       getattr(self, "draft_kind", None), step, getattr(self, "_prompt_kwargs", None) or {})
            return (True, tail_ckpt) if ok else (False, None)

        def needs_processing(self):
            return super().needs_processing() and not self._unsloth_merge_plan()[0]

        def generate(self, *args, **kwargs):
            given = getattr(self, "prefill_step_size", None)
            if (held := vars(self).pop("_unsloth_int8_held", None)) is not None and not self._unsloth_checked(held):
                self._unsloth_native()
                self.prefill_step_size = given
                while self.needs_processing():
                    self.prompt_step()
                return self.generate(*args, **kwargs)
            merges, tail_ckpt = self._unsloth_merge_plan()
            if not merges:
                batch = super().generate(*args, **kwargs)
            else:
                model, ids, host = self.model, getattr(self, "_input_ids", None), self.__dict__.get("_unsloth_host_ids")
                if host is None or host[0] is not ids:
                    host = (ids, ids.tolist(), 0) if _host_ids_step(self, base) else None
                wrapped = functools.partial(_prefill_final_step, model, _tail_checkpoint=tail_ckpt)
                if host is not None:
                    wrapped = functools.partial(_host_ids_forward, wrapped, *host[1:])
                self.model = lambda *a, **kw: (setattr(self, "model", model), wrapped(*a, **kw))[1]
                try:
                    batch = super().generate(*args, **kwargs)
                finally:
                    self.model = model
            row = self._unsloth_row
            if row is not None:
                if row.quantize is not None:
                    row.quantize(batch.prompt_cache)
                batch.prompt_cache = [_batch_row_entry(entry) for entry in batch.prompt_cache]
            return batch

    RowPrefillBatch.__name__ = RowPrefillBatch.__qualname__ = f"RowPrefill{base.__name__}"
    RowPrefillBatch._unsloth_row_prefill_base = base
    return RowPrefillBatch


def _row_view(entry, index: int):
    """The last row of an in-order cache as a view of its buffers, which leave with it; else None (``extract`` copies)."""
    module, name = sys.modules[type(entry).__module__], type(entry).__name__
    if name == "CacheList":
        caches = [_row_view(cache, index) for cache in entry.caches]
        return None if any(cache is None for cache in caches) else module.CacheList(*caches)
    keys = getattr(entry, "keys", None)
    if keys is None or isinstance(keys, (tuple, list)) or keys.shape[0] != 1:
        return None
    if name in ("KVCache", "RaggedKVCache"):
        view, start, end = type(entry)(), 0, entry.offset
    elif name in ("BatchKVCache", "RaggedBatchKVCache") and not getattr(entry, "_ragged", False):
        view = getattr(entry, "single_type", module.KVCache)()
        start, end = int(entry.left_padding[index].item()), entry._idx
    elif name == "BatchRotatingKVCache" and not entry.rotated:
        view, start, end = module.RotatingKVCache(entry.max_size), max(0, int(entry.left_padding[index].item())), entry._idx
    else:
        return None
    view.keys, view.values = (array[index : index + 1, :, start:end] for array in (entry.keys, entry.values))
    if name == "BatchRotatingKVCache":
        view.offset, view._idx = int(entry.offset[index].item()), end - start
    else:
        view.offset = end - start
    return view


def _row_cache(entries: list, index: int) -> list:
    """Row ``index``'s own entries. A lone row's may be its own unmerged ones, not all with ``extract``."""
    rows = []
    for entry in entries:
        view = _row_view(entry, index)
        rows.append(view if view is not None else entry.extract(index) if hasattr(entry, "extract") else entry)
    return rows


@functools.lru_cache(maxsize=None)
def _retiring_batch_class(base):
    """``base`` handing leaving rows their cache in ``filter``, where mlx-vlm frees it."""

    class RetiringBatch(base):
        def filter(self, keep):
            retiring = getattr(self, "_unsloth_retiring", None)
            if retiring:
                kept = set(keep)
                for index, uid in enumerate(self.uids):
                    retire = None if index in kept else retiring.pop(uid, None)
                    if retire is not None:
                        retire(functools.partial(_row_cache, self.prompt_cache, index))
            return super().filter(keep)

    RetiringBatch.__name__ = RetiringBatch.__qualname__ = f"Retiring{base.__name__}"
    RetiringBatch._unsloth_retiring_base = base
    return RetiringBatch


def _quantized_cache_type():
    from mlx_vlm.models.cache import QuantizedKVCache

    return QuantizedKVCache


def _quantized_cache_types() -> tuple:
    try:
        from mlx_vlm.turboquant import TurboQuantKVCache
    except ImportError:
        return (_quantized_cache_type(),)
    return (_quantized_cache_type(), TurboQuantKVCache)


def _row_quantizer(batch_module, options: dict):
    """How mlx-vlm's single-request decode quantizes a cache after each forward, or None."""
    if options.get("kv_bits") is None:
        return None
    params = inspect.signature(batch_module.BatchGenerator.__init__).parameters
    defaults = {
        name: params[name].default
        for name in ("kv_group_size", "quantized_kv_start")
        if name in params and params[name].default is not inspect.Parameter.empty
    }
    options = {**defaults, **options}
    if not batch_module.turboquant_enabled(options["kv_bits"], options.get("kv_quant_scheme")):
        # mlx-vlm's batch quantizes a uniform cache from the first token, whatever the start.
        options["quantized_kv_start"] = 0
    return functools.partial(batch_module.maybe_quantize_kv_cache, **options)


def _decode_layout(cache: list, quantize) -> tuple | None:
    """A row's layout as it decodes: its cache as the first forward's quantization leaves it."""
    if quantize is not None:
        cache = [copy.copy(entry) for entry in cache]
        quantize(cache)
    return _cache_layout(cache)


def _batch_row_entry(entry):
    """mlx-vlm has no merge for quantized entries; the one-row batch decode extends them here."""
    if not isinstance(entry, _quantized_cache_types()):
        return entry
    merged = entry.prefix_cache_merge([entry], [entry.offset])
    if merged is None:
        raise RuntimeError(f"mlx-vlm could not batch a {type(entry).__name__} row.")
    return merged


def _row_prefill_seam():
    """The public module mlx-vlm reads the prompt-batch override from, and the class it holds."""
    public = sys.modules.get("mlx_vlm.generate")
    return public, getattr(public, "PromptProcessingBatch", None)


@functools.lru_cache(maxsize=None)
def _row_prefill_surface_gap(batch_module) -> str | None:
    version = _installed_mlx_vlm_version()
    try:
        generator = batch_module.BatchGenerator
        # mlx-vlm 0.7.12 admits prompts in `_prefill_step`, which replaced `_next`.
        admission = inspect.getsource(getattr(generator, "_prefill_step", None) or generator._next)
    except (AttributeError, TypeError, ValueError, OSError):
        return f"{version} exposes no prompt batch a row's own cache can enter"
    if "_generate_module_override" not in admission:
        return f"{version} cannot prefill a batched row into a cache the caller gives it"
    return None


def row_prompt_cache_unavailable_reason() -> str | None:
    """Why a batched vision row here cannot start from, or checkpoint, its own prompt cache."""

    try:
        batch_module = _resolve_vlm_batch_module()
    except Exception as refusal:
        return str(refusal)
    gap = _row_prefill_surface_gap(batch_module)
    if gap is not None:
        return gap
    base = batch_module.PromptProcessingBatch
    public, current = _row_prefill_seam()
    if public is None or (
        current is not base and getattr(current, "_unsloth_row_prefill_base", None) is not base
    ):
        return "mlx_vlm.generate.PromptProcessingBatch is overridden by something else"
    return None


def row_quantized_prompt_cache_unavailable_reason() -> str | None:
    """Why a batched vision row here cannot carry its own quantized prompt cache."""

    reason = row_prompt_cache_unavailable_reason()
    if reason is not None:
        return reason
    if "prefix_cache_merge" not in vars(_quantized_cache_type()):
        return f"{_installed_mlx_vlm_version()} cannot batch a row's own quantized cache"
    return None


def speculative_quantized_rows_unavailable_reason() -> str | None:
    return row_quantized_prompt_cache_unavailable_reason()


def speculative_prompt_progress_unavailable_reason() -> str | None:
    """Why a speculative batch row here reports no ``prompt_progress``: it prefills through mlx-vlm's ``Prefill`` bar."""

    module = _resolve_module_attr(("mlx_vlm.generate.ar", "mlx_vlm.generate"), "generate_step")
    if getattr(module, "tqdm", None) is None:
        return f"{_installed_mlx_vlm_version()} prefills without the progress bar unsloth-zoo reports"
    return None


def row_retire_unavailable_reason() -> str | None:
    """Why a batched vision row here cannot hand its own cache back as it leaves the batch."""

    return row_prompt_cache_unavailable_reason()


def _install_row_prefill_batch(batch_module) -> None:
    base = batch_module.PromptProcessingBatch
    with _ROW_PREFILL_LOCK:
        public, current = _row_prefill_seam()
        if getattr(current, "_unsloth_row_prefill_base", None) is base:
            return
        if current is not base:
            raise BatchRowRefused(
                "mlx_vlm.generate.PromptProcessingBatch is overridden by something else"
            )
        public.PromptProcessingBatch = _row_prefill_batch_class(base)


def _qsa_prefill_verified() -> bool:
    from .inference import _QSA_FAST_INDEX, _QSA_FUSED_VERDICTS, _QSA_VERDICTS
    # Every QSA geometry seen has its multi-row, single-row and (when on) fused-route verdicts.
    seen = {key[:3] for key in _QSA_VERDICTS}
    return bool(seen) and all((*shape, single) in _QSA_VERDICTS for shape in seen for single in (False, True)) and (
        not _QSA_FAST_INDEX[0] or all(not _QSA_VERDICTS[(*shape, False)] or any(fused[:3] == shape for fused in _QSA_FUSED_VERDICTS)
                                      for shape in seen))


def _queued_row_prefill(progress: dict, generator, batches) -> tuple:
    """``(batch, columns, uids, marker)`` per batch. mlx-vlm empties its uids as it turns to decode, so they are copied; the marker waits only on these batches' caches."""
    if not progress:
        return ()
    batches = {id(batch): batch for batch in batches if batch is not None
               and getattr(batch, "_unsloth_prefilled", 0) not in (0, getattr(batch, "_unsloth_reported", 0))
               and any(uid in progress for uid in batch.uids)}
    if not batches:
        return ()
    import mlx.core as mx
    from .inference import _on_stream

    with _on_stream(stream) if (stream := getattr(generator, "stream", None)) is not None else ExitStack():
        marker = mx.zeros((1,))
        mx.async_eval([entry.state for batch in batches.values() for entry in batch.prompt_cache], marker)
    return tuple((batch, batch._unsloth_prefilled, list(batch.uids), marker, getattr(batch, "_unsloth_discards", 0))
                 for batch in batches.values())


def _report_row_prefill(progress: dict, queued) -> None:
    if not progress:
        return
    for batch, done, uids, marker, discards in queued:
        columns = getattr(batch, "_unsloth_columns", None)
        # Past the count: a chunk discarded when its int8 checks could not be read.
        if columns is None or done == batch._unsloth_reported or done > batch._unsloth_prefilled:
            continue
        uids = [uid for uid in uids if uid in progress]
        if not uids:
            continue
        batch._unsloth_reported = done
        import mlx.core as mx
        # A chunk discarded since the marker was queued runs again after it.
        mx.eval(marker if discards == getattr(batch, "_unsloth_discards", 0) else [e.state for e in batch.prompt_cache])
        for uid in uids:
            if not progress[uid](done, columns, batch._unsloth_cached):
                del progress[uid]


def _cache_layout(entries) -> tuple | None:
    """None for mlx-vlm-built caches; else each entry's class, window and quantization."""
    if entries is None:
        return None
    layout = []
    for entry in entries:
        nested = getattr(entry, "caches", None)
        layout.append((
            getattr(type(entry), "_unsloth_deferred_qsa_native", type(entry)),
            getattr(entry, "max_size", None),
            getattr(entry, "keep", None),
            # Batch extends keep the receiving row's codec, so rows must share it.
            *(getattr(entry, name, None) for name in ("bits", "group_size", "key_bits", "value_bits", "seed")),
            _cache_layout(nested) if isinstance(nested, (list, tuple)) else None,
        ))
    return tuple(layout)


def _cache_offset(entries) -> int | None:
    """Prompt tokens a cache holds: the first integer ``offset`` among its entries."""
    for entry in entries:
        offset = getattr(entry, "offset", None)
        if isinstance(offset, Integral) and not isinstance(offset, bool):
            return int(offset)
        nested = getattr(entry, "caches", None)
        if isinstance(nested, (list, tuple)):
            found = _cache_offset(nested)
            if found is not None:
                return found
    return None


def _media_token_ids(config) -> set[int]:
    ids = set()
    for attr in _MEDIA_TOKEN_ATTRS:
        value = config.get(attr) if isinstance(config, dict) else getattr(config, attr, None)
        if value is not None:
            ids.add(int(value))
    return ids


def _splices_alike(rows, config, prepared: bool) -> bool:
    """Prepared vision inputs group by layout only, so their image shapes may differ."""
    if len(rows) == 1:
        return True
    media = _media_token_ids(config)
    return not prepared and bool(media) and len({sum(token in media for token in row) for row in rows}) == 1


_SINGLE_ROW_PREDICATE = "_is_single_row_batch_cache"
_SINGLE_ROW_EXTRACT = "_extract_row_cache"
_SINGLE_ROW_PARAMETERS = (
    "self", "inputs", "inputs_embeds", "mask", "cache", "position_ids", "capture_layer_ids", "hidden_sink",
)
_SINGLE_ROW_LOCK = threading.Lock()
_SINGLE_ROW_BYPASS = threading.local()


def _single_row_predicate(call):
    """The swapped global answers as the native one unless single_row_batch_decode bypasses it on this thread."""

    code = getattr(call, "__code__", None)
    if code is None or not {_SINGLE_ROW_PREDICATE, _SINGLE_ROW_EXTRACT} <= set(code.co_names):
        return None
    if tuple(inspect.signature(call).parameters) != _SINGLE_ROW_PARAMETERS:
        return None
    namespace = call.__globals__
    current = namespace.get(_SINGLE_ROW_PREDICATE)
    native = getattr(current, "_unsloth_native", current)
    if not callable(native):
        return None
    if native is current:
        def predicate(cache_entry):
            return not getattr(_SINGLE_ROW_BYPASS, "active", False) and native(cache_entry)

        predicate._unsloth_native = native
        namespace[_SINGLE_ROW_PREDICATE] = predicate
    extract = namespace.get(_SINGLE_ROW_EXTRACT)
    if callable(extract) and not hasattr(extract, "_unsloth_native"):
        def extracting(cache_entry, row):
            _SINGLE_ROW_BYPASS.extracted = True
            return extract(cache_entry, row)

        extracting._unsloth_native = extract
        namespace[_SINGLE_ROW_EXTRACT] = extracting
    return native


def _bypassing_single_row(call, cache):
    previous = getattr(_SINGLE_ROW_BYPASS, "active", False)
    _SINGLE_ROW_BYPASS.active = True
    try:
        return call(cache = cache)
    finally:
        _SINGLE_ROW_BYPASS.active = previous


def _detached_cache_entry(entry):
    import mlx.core as mx

    # Cache updates overwrite their arrays in place, so the copy owns every one of them.
    own = lambda value: mx.array(value) if isinstance(value, mx.array) else value
    detached = copy.copy(entry)
    for name, value in vars(entry).items():
        detached.__dict__[name] = [own(item) for item in value] if isinstance(value, list) else own(value)
    return detached


def _cache_leaves(cache) -> list:
    from mlx.utils import tree_flatten

    return [type(entry) for entry in cache] + [
        value for entry in cache if entry is not None for _, value in tree_flatten(entry.state)
    ]


def _same_bits(want: list, got: list) -> bool:
    import mlx.core as mx

    if len(want) != len(got):
        return False
    for a, b in zip(want, got):
        if isinstance(a, mx.array) != isinstance(b, mx.array):
            return False
        if not isinstance(a, mx.array):
            if a != b:
                return False
        elif a.dtype != b.dtype or a.shape != b.shape or not mx.array_equal(
            mx.contiguous(a).view(mx.uint8), mx.contiguous(b).view(mx.uint8)
        ).item():
            return False
    return True


def _first_single_row_decode(module, call, cache, extracts):
    import mlx.core as mx

    evaluate = lambda leaves: mx.eval(*[leaf for leaf in leaves if isinstance(leaf, mx.array)])
    # The shortcut copies the entries it extracts but advances the ones it passes through.
    shadow = [entry if entry is None or extracts(entry) else _detached_cache_entry(entry) for entry in cache]
    _SINGLE_ROW_BYPASS.extracted = False
    want = [call(cache = shadow), *_cache_leaves(shadow)]
    if not _SINGLE_ROW_BYPASS.extracted:
        # mlx-vlm 0.7.11 takes the shortcut only for prefill: the shadow step was the ordinary decode, so keep it.
        type(module)._unsloth_single_row_verdict = False
        cache[:] = shadow
        return want[0]
    evaluate(want)
    got = [_bypassing_single_row(call, cache), *_cache_leaves(cache)]
    evaluate(got)
    verdict = _same_bits(want, got)
    type(module)._unsloth_single_row_verdict = verdict
    if verdict:
        return got[0]
    cache[:] = shadow
    return want[0]


@functools.cache
def _single_row_decode_class(base, native_predicate):
    native_call = base.__call__

    def __call__(self, inputs, inputs_embeds = None, mask = None, cache = None, position_ids = None,
                 capture_layer_ids = None, hidden_sink = None):
        call = functools.partial(
            native_call, self, inputs, inputs_embeds = inputs_embeds, mask = mask, position_ids = position_ids,
            capture_layer_ids = capture_layer_ids, hidden_sink = hidden_sink,
        )
        rows = inputs if inputs_embeds is None else inputs_embeds
        full_attention = None if cache is None else cache[self.fa_idx]
        verdict = type(self)._unsloth_single_row_verdict
        if (
            verdict is False
            or hidden_sink is not None
            or full_attention is None
            or tuple(rows.shape[:2]) != (1, 1)
            or not native_predicate(full_attention)
            # Already evaluated: the batched decode mask reads it every step too.
            or full_attention.left_padding.item() != 0
        ):
            return call(cache = cache)
        if verdict is None:
            return _first_single_row_decode(self, call, cache, native_predicate)
        return _bypassing_single_row(call, cache)

    return type(f"_SingleRowDecode{base.__name__}", (base,), {
        "__call__": __call__,
        "_unsloth_single_row_native": base,
        "_unsloth_single_row_verdict": None,
    })


@contextmanager
def single_row_batch_decode(model):
    """mlx-vlm's shortcut copies the KV cache per token; it is kept unless the first step matches bit for bit."""

    changed = []
    try:
        with _SINGLE_ROW_LOCK:
            for _, module in model.named_modules() if hasattr(model, "named_modules") else ():
                base = type(module)
                if hasattr(base, "_unsloth_single_row_native"):
                    # Another scope's swap: hold it too, so only the last holder restores.
                    if getattr(module, "_unsloth_single_row_scopes", 0):
                        module._unsloth_single_row_scopes += 1
                        changed.append(module)
                    continue
                if not isinstance(module, dict) or "__call__" in module or not hasattr(module, "fa_idx"):
                    continue
                predicate = _single_row_predicate(base.__call__)
                if predicate is None:
                    continue
                module.__class__ = _single_row_decode_class(base, predicate)
                module._unsloth_single_row_scopes = 1
                changed.append(module)
        yield model
    finally:
        with _SINGLE_ROW_LOCK:
            for module in reversed(changed):
                module._unsloth_single_row_scopes -= 1
                if module._unsloth_single_row_scopes == 0:
                    module.__class__ = type(module)._unsloth_single_row_native
                    module.__dict__.pop("_unsloth_single_row_scopes", None)


class _VLMBatchAdapter:
    """Bypasses mlx-vlm's public batch helper, which templates prompts and drops per-token data."""

    def __init__(
        self, model, processor, defaults: GenerationDefaults, *, audio_warn_stacklevel = 3,
    ):
        batch_module = _resolve_vlm_batch_module()
        self.constructor_params = _probe_vlm_api(batch_module)
        self.batch_module = batch_module
        self.generator_type = batch_module.BatchGenerator
        self.padded_prompt_kwargs = _padded_prompt_kwargs(batch_module)
        self.stream_module = _resolve_module_attr(_VLM_STREAM_MODULES, "wired_limit")
        utils = importlib.import_module("mlx_vlm.utils")
        self.prepare_inputs = utils.prepare_inputs
        self.process_image = getattr(utils, "process_image", None)
        sample_utils = importlib.import_module("mlx_lm.sample_utils")
        _probe_sampler_api(sample_utils)
        self.make_sampler = sample_utils.make_sampler
        self.sample_utils = sample_utils
        self.model = model
        from .utils import _ensure_vlm_pad_token
        _ensure_vlm_pad_token(processor)
        self.processor = processor
        self.defaults = defaults
        self.audio_warn_stacklevel = audio_warn_stacklevel

    def _wired_limit(self):
        """Raise the wired limit, which ``generation_mode`` restores but never raises."""

        module = self.stream_module
        if module is None:
            return _null_context()
        # Set before the generator exists, because chunked prefill embeds earlier.
        stream = getattr(module, "generation_stream", None)
        from .inference import _sized_wired_limit

        sized = _sized_wired_limit(module.wired_limit, self.model, [stream] if stream else None)
        if sized is not None:
            return sized
        try:
            return module.wired_limit(self.model, [stream] if stream else None)
        except TypeError:
            # Limit is set at __enter__, so only a signature change (TypeError) reaches here.
            warnings.warn(
                f"{_installed_mlx_vlm_version()} exposes an incompatible "
                "wired_limit(); batched vision generation runs under the "
                "caller's wired-memory limit.",
                RuntimeWarning,
                stacklevel=2,
            )
            return _null_context()

    def _add_special_tokens(self) -> bool:
        return vlm_batch_adds_special_tokens(self.model, self.processor)

    def _chunked_prefill_kwargs(self, *, input_ids=None, prefill_kwargs=None) -> dict:
        """Apply the release's chunked-prefill policy, which needs real inputs."""

        embeds = (prefill_kwargs or {}).get("inputs_embeds")
        allowed = self.batch_module._chunked_prefill_enabled(
            self.model,
            input_ids=input_ids,
            inputs_embeds=embeds,
            prefill_kwargs=prefill_kwargs,
        )
        return {} if allowed else {"prefill_step_size": None}

    def _split_prompt_kwargs(self, prompt_kwargs: dict, batch_size: int) -> list[dict]:
        return self.batch_module._split_prompt_kwargs_per_row(prompt_kwargs, batch_size)

    def _row_logits_processors(self, requests) -> list[list] | None:
        rows = [_row_processors(request) for request in requests]
        return rows if any(rows) else None

    def _admission_stalled(self, generator) -> bool | None:
        """None when batch state is unreadable; empty prefill polls do not prove a stall."""

        try:
            return (
                generator._prompt_batch is None
                and len(generator._generation_batch) == 0
                and len(generator._unprocessed_sequences) > 0
            )
        except TypeError:
            return None

    def _stall_error(self) -> RuntimeError:
        return RuntimeError(
            "mlx-vlm reported pending generation work but has admitted no "
            "prompt and has no prefill in flight, so generation cannot "
            "progress. This happens when the free completion capacity is "
            "smaller than the prefill batch size; check any batch-size "
            "overrides passed to batched generation."
        )

    def _group_key(self, request: GenerationRequest):
        # Prompt length is in the key: mixed lengths raise when stacked unpadded.
        ids = request.prompt_token_ids
        if ids is not None:
            inputs = request.vision_inputs or {}
            alone = id(request) if any(isinstance(value, (list, tuple)) for value in inputs.values()) else None
            return ("ids", _vision_inputs_layout(inputs), len(ids), alone)
        else:
            shape = self._image_shape(request.image)
            tokenizer = getattr(self.processor, "tokenizer", self.processor)
            # Clips set a row's frame count, so only rows of the same clips and rate stack.
            clips = (tuple(request.videos), request.fps) if request.videos else None
        return (request.image is None, shape, len(tokenizer.encode(request.prompt)), clips)

    def _prompt_inputs(self, requests: Sequence[GenerationRequest]) -> dict:
        """``prepare_inputs`` for rows grouped alike; token-id rows are their own input ids and vision inputs."""
        if requests[0].prompt_token_ids is not None:
            return _prepared_vlm_inputs(requests)
        images = [request.image for request in requests if request.image is not None]
        videos = [clip for request in requests for clip in request.videos or ()]
        media = {}
        if videos:
            media["videos"] = videos
            if requests[0].fps is not None:
                media["fps"] = requests[0].fps
        return self.prepare_inputs(
            self.processor,
            images=images or None,
            audio=None,
            **media,
            prompts=[request.prompt for request in requests],
            image_token_index=getattr(getattr(self.model, "config", None), "image_token_index", None),
            resize_shape=None,
            add_special_tokens=self._add_special_tokens(),
            pad_to_uniform_size=False,
        )

    def _decode_image(self, request: GenerationRequest) -> GenerationRequest:
        """Fetch once, before grouping: a second fetch could break one-use URLs or change the size."""

        image = request.image
        if image is None or not isinstance(image, (str, bytes)):
            return request
        if isinstance(image, bytes) or self.process_image is None:
            raise ValueError(
                "Batched vision generation accepts a PIL image, an array, or a "
                "str/os.PathLike path or URL; raw bytes and file-like objects "
                "are not supported."
            )
        try:
            decoded = self.process_image(
                image,
                None,
                getattr(self.processor, "image_processor", None),
            )
        except Exception as exc:
            raise ValueError(
                f"Could not load the image {image!r} for batched vision "
                "generation."
            ) from exc
        return replace(request, image=decoded)

    def _image_shape(self, image):
        """Spatial shape of an already-decoded request image."""

        if image is None:
            return None
        shape = getattr(image, "shape", None)
        if shape is not None:
            return tuple(shape)
        size = getattr(image, "size", None)
        if isinstance(size, tuple):
            return size
        if isinstance(size, list):
            return tuple(size)
        raise ValueError(
            "Batched vision generation needs an image whose size is known "
            "after decoding: pass a PIL image, an array, or a path/URL. "
            f"Got {type(image).__name__}."
        )

    def stream(self, requests: Sequence[GenerationRequest]) -> Iterator[GenerationEvent]:
        requests = [self._decode_image(request) for request in requests]
        audio_rows = [
            index for index, request in enumerate(requests) if request.audio is not None
        ]
        if audio_rows:
            warnings.warn(
                f"{len(audio_rows)} audio request(s) decode one at a time: "
                f"{_installed_mlx_vlm_version()} batches text and images only.",
                RuntimeWarning,
                stacklevel = self.audio_warn_stacklevel,
            )
        if audio_rows and (self.defaults.logits_warp is not None or self.defaults.token_ids_only or self.defaults.logprob_arrays):
            raise ValueError("Audio requests decode one at a time, which takes no logits_warp, token_ids_only or logprob_arrays.")
        for index in audio_rows:
            yield from self._stream_sequentially(index, requests[index])
        groups: dict[Any, list[int]] = {}
        for index, request in enumerate(requests):
            if request.audio is None:
                separate = "cross_attention_mask" in (request.vision_inputs or {})
                groups.setdefault(index if separate else self._group_key(request), []).append(index)
        for indices in groups.values():
            yield from self._run_chunk(requests, indices)

    def _stream_sequentially(
        self,
        index: int,
        request: GenerationRequest,
    ) -> Iterator[GenerationEvent]:
        """An event is committed only once its successor arrives: the terminal event carries no new token."""

        stream = getattr(self.stream_module, "stream_generate", None)
        if not callable(stream):
            raise _vlm_api_shape_error("no importable module exposes stream_generate")
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        sampling = request.sampling or self.defaults.sampling
        state = _PendingResult(
            detokenizer=_new_detokenizer(tokenizer, require_independent=True),
            scanner=_StopStringScanner(self.defaults.stop_strings),
        )
        previous = None
        # No wrap here: the sequential stream owns its own wired-limit window.
        events = stream(
            self.model,
            self.processor,
            request.prompt,
            audio=request.audio,
            max_tokens=int(request.max_tokens or self.defaults.max_tokens),
            logits_processors=_row_processors(request),
            **_kv_quant_options(self.defaults),
            **_prefill_step_option(self.defaults, model=self.model),
            sampler=(
                _seeded_sampler(self.sample_utils, sampling)
                if _draws_seeded(sampling)
                else self.make_sampler(
                    temp=sampling.temperature,
                    top_p=sampling.top_p,
                    top_k=sampling.top_k,
                    min_p=sampling.min_p,
                )
            ),
        )
        progress = _PromptProgress.of(request)
        if progress is not None:
            events = iter(events)
            # The prompt runs before the stream's first event.
            with vlm_prefill_progress(lambda done, total: progress(done, total, 0)):
                first = next(events, None)
            events = _after(first, events)
            del first
        for event in events:
            if previous is None:
                state.prompt_token_count = int(getattr(event, "prompt_tokens", 0) or 0)
            if previous is not None and state.append(
                tokenizer,
                int(previous.token),
                _event_logprob(previous),
            ):
                yield from _finished_events(index, state, tokenizer)
                return
            if previous is not None:
                yield from _text_events(index, state)
            previous = event
        if previous is None:
            raise RuntimeError(
                "mlx-vlm produced no events for an audio request."
            )
        last = getattr(previous, "token", None)
        state.finish(
            tokenizer,
            self._terminal_reason(previous, tokenizer),
            None if last is None else int(last),
        )
        yield from _finished_events(index, state, tokenizer)

    @staticmethod
    def _terminal_reason(event, tokenizer) -> Literal["stop", "length"]:
        reason = getattr(event, "finish_reason", None)
        if reason in ("stop", "length"):
            return reason
        if reason is not None:
            raise RuntimeError(
                f"mlx-vlm emitted an unsupported finish reason: {reason!r}."
            )
        token = getattr(event, "token", None)
        if token is None:
            return "length"
        # Processors hold stop ids that EOS attributes omit, so ask the criteria object first.
        criteria = getattr(tokenizer, "stopping_criteria", None)
        if callable(criteria):
            try:
                return "stop" if criteria(int(token)) else "length"
            except Exception:
                pass
        eos = {ids[0] for ids in _eos_stop_tokens(tokenizer)}
        return "stop" if int(token) in eos else "length"

    def _run_chunk(
        self,
        requests: Sequence[GenerationRequest],
        indices: Sequence[int],
    ) -> Iterator[GenerationEvent]:
        chunk = [requests[index] for index in indices]
        batch_size = len(chunk)
        row_sampling = [
            request.sampling or self.defaults.sampling for request in chunk
        ]
        sampling = row_sampling[0]
        defaults = self.defaults
        if defaults.batched_draws:
            for params in row_sampling:
                _require_batched_draw(params)
        if defaults.logits_warp is not None and any(request.logits_processors for request in chunk):
            raise ValueError("A row with logits processors cannot take logits_warp: the order would be ambiguous.")
        # Rows given one prompt object embed it once: the vision tower runs per distinct prompt, fanned out per row.
        sources = list(range(batch_size))
        if defaults.share_prompt_prefill:
            first = {}
            sources = [first.setdefault(_shared_prompt_key(request, row), len(first)) for row, request in enumerate(chunk)]
            leaders = {source: row for row, source in reversed(list(enumerate(sources)))}
            chunk = [chunk[leaders[source]] for source in range(len(first))]
        inputs = self._prompt_inputs(chunk)
        input_ids = inputs.get("input_ids")
        pixel_values = inputs.get("pixel_values")
        mask = inputs.get("attention_mask")
        data_kwargs = {
            key: value
            for key, value in inputs.items()
            if key not in ("input_ids", "pixel_values", "attention_mask")
        }
        options = {
            "prefill_batch_size": self.defaults.prefill_batch_size,
            "completion_batch_size": self.defaults.completion_batch_size,
            "sampler": self.make_sampler(
                temp=sampling.temperature,
                top_p=sampling.top_p,
                top_k=sampling.top_k,
                min_p=sampling.min_p,
            ),
        }
        row_sampler = None
        if any(_draws_seeded(params) for params in row_sampling) or len(
            {_sampler_key(params) for params in row_sampling}
        ) > 1 or defaults.logits_warp is not None or defaults.batched_draws or defaults.draw_filter is not None:
            row_sampler = _PerRowSampler(
                row_sampling,
                sample_utils_module=self.sample_utils,
                make_sampler=self.make_sampler,
                warp=defaults.logits_warp or defaults.draw_filter,  # never both: capture takes no logits_warp here
                batched=defaults.batched_draws,
            )
            options["sampler"] = row_sampler
        if "compute_logprobs" in self.constructor_params:
            options["compute_logprobs"] = not defaults.token_ids_only or defaults.logprob_arrays
        if defaults.logprob_top_k:
            options["top_logprobs_k"] = defaults.logprob_top_k
        options.update(_batch_kv_quant_options(self.defaults))
        options.update(_prefill_step_option(self.defaults, model=self.model))
        max_tokens = [
            int(requests[index].max_tokens or self.defaults.max_tokens) for index in indices
        ]
        row_processors = self._row_logits_processors([requests[index] for index in indices])
        progress = [_PromptProgress.of(requests[index]) for index in indices]
        from .inference import _INT8_PREFILL_CHECKS
        if any(progress) or _INT8_PREFILL_CHECKS.get() is True:
            try:
                _install_row_prefill_batch(self.batch_module)
            except BatchRowRefused:
                # Something else builds the prompt batches, so none counts its chunks.
                progress = []
        generator = None
        active_error = None
        try:
            with self._wired_limit(), single_row_batch_decode(self.model):
                embedding_output = self.model.get_input_embeddings(
                    input_ids,
                    pixel_values,
                    mask=mask,
                    **data_kwargs,
                )
                gen_kwargs = {**data_kwargs, **{
                    key: value
                    for key, value in embedding_output.to_dict().items()
                    if value is not None
                }}
                options.update(
                    self._chunked_prefill_kwargs(
                        input_ids=input_ids,
                        prefill_kwargs=gen_kwargs,
                    )
                )
                options = {
                    key: value
                    for key, value in options.items()
                    if key in self.constructor_params
                }
                language = self.model.language_model
                if "cross_attention_mask" in (chunk[0].vision_inputs or {}) and "cross_attention_states" in gen_kwargs:
                    language = _CrossAttentionForward(language, gen_kwargs)
                    if "prefill_step_size" in self.constructor_params:
                        options["prefill_step_size"] = None
                else:
                    language = _ForwardWidth(language, batch_attention = True)
                generator = self.generator_type(
                    language,
                    _generation_processor(self),
                    **options,
                )
                prompt_ids = input_ids.tolist()
                token_ids = [prompt_ids[source] for source in sources]
                rows = self._split_prompt_kwargs(gen_kwargs, len(chunk))
                insert_kwargs = {"prompt_kwargs": [dict(rows[source]) for source in sources]}
                if row_processors is not None:
                    insert_kwargs["logits_processors"] = row_processors
                if defaults.logprob_arrays and not getattr(generator, "compute_logprobs", False):
                    raise ValueError(f"{_installed_mlx_vlm_version()} computes no log-probs for this batch.")
                uids = generator.insert(token_ids, max_tokens, **insert_kwargs)
                if row_sampler is not None:
                    row_sampler.bind_uids(uids)
                    row_sampler.bind_generator(generator)
                counts = _unpadded_lengths(mask)
                # The width is each row's only with no padded row and equal placeholders: models may re-pad.
                width = len(prompt_ids[0])
                spliced = (
                    _embedded_columns(gen_kwargs.get("inputs_embeds"), width) - width
                    if (counts is None or all(count == width for count in counts))
                    and _splices_alike(
                        prompt_ids, getattr(self.model, "config", None), chunk[0].prompt_token_ids is not None,
                    ) else 0
                )
                yield from self._drive(
                    generator, uids, indices, row_sampler,
                    prompt_token_count=len(token_ids[0]) + spliced,
                    prompt_token_counts=None if counts is None else [counts[source] + spliced for source in sources],
                    progress={uid: watch for uid, watch in zip(uids, progress) if watch is not None},
                )
        except BaseException as exc:
            active_error = exc
            raise
        finally:
            closer = getattr(generator, "close", None) if generator else None
            if callable(closer):
                try:
                    closer()
                except BaseException as close_error:
                    if active_error is None:
                        raise
                    try:
                        warnings.warn(
                            "BatchGenerator.close() failed while preserving an "
                            f"active {type(active_error).__name__}: {close_error}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    except BaseException:
                        pass

    def _drive(
        self,
        generator,
        uids,
        indices,
        row_sampler=None,
        prompt_token_count=0,
        prompt_token_counts=None,
        progress=None,
    ) -> Iterator[GenerationEvent]:
        """Rows charge their own prompt count, or ``prompt_token_count`` when none are given."""
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if prompt_token_counts is None:
            prompt_token_counts = [prompt_token_count] * len(uids)
        ids_only, capture = self.defaults.token_ids_only, self.defaults.logprob_arrays
        logprob = (lambda event: None) if ids_only else _event_logprob
        value = (lambda event: _vlm_logprob_value(event, self.defaults.logprob_top_k)) if capture else (lambda event: None)
        pending = {
            uid: _PendingResult(
                detokenizer=_NoText() if ids_only else _new_detokenizer(tokenizer, require_independent=True),
                scanner=_StopStringScanner(self.defaults.stop_strings),
                prompt_token_count=count,
            )
            for uid, count in zip(uids, prompt_token_counts)
        }
        row_of = dict(zip(uids, indices))
        live = list(uids)
        progress, prefilling = progress or {}, ()
        while pending:
            if row_sampler is not None:
                row_sampler.row_uids = list(live)
            if not generator.has_work:
                raise RuntimeError(
                    "mlx-vlm ended its event stream before every request "
                    "reported a finish reason."
                )
            prompting = getattr(generator, "_prompt_batch", None) if progress else None
            try:
                _, events = _next_vlm_batch(generator)
            finally:
                _report_row_prefill(progress, prefilling)
            prefilling = _queued_row_prefill(progress, generator, (prompting, getattr(generator, "_prompt_batch", None)))
            prompting = None
            if not events:
                if self._admission_stalled(generator):
                    raise self._stall_error()
                continue
            for event in events:
                finish_reason = event.finish_reason
                if finish_reason is not None and event.uid in live:
                    live.remove(event.uid)
                state = pending.get(event.uid)
                if state is None:
                    continue
                if finish_reason is None:
                    stopped = state.append(
                        tokenizer,
                        int(event.token),
                        logprob(event),
                        value(event),
                    )
                    if not stopped:
                        yield from _text_events(row_of[event.uid], state)
                        continue
                    generator.remove(event.uid)
                    if event.uid in live:
                        live.remove(event.uid)
                    yield from _finished_events(row_of[event.uid], state, tokenizer)
                    del pending[event.uid]
                    progress.pop(event.uid, None)
                    prefilling = prefilling if progress else ()
                    continue
                if finish_reason not in ("stop", "length"):
                    raise RuntimeError(
                        "mlx-vlm emitted an unsupported finish reason: "
                        f"{finish_reason!r}."
                    )
                if finish_reason == "length":
                    state.add_terminal(int(event.token), logprob(event), value(event))
                elif capture:
                    state.logprob_values.append(value(event))
                state.finish(tokenizer, finish_reason, int(event.token))
                yield from _finished_events(row_of[event.uid], state, tokenizer)
                del pending[event.uid]
                progress.pop(event.uid, None)
                prefilling = prefilling if progress else ()


def _vlm_logprob_value(event, k):
    import mlx.core as mx

    picked = mx.array(float(event.token_logprob), mx.float32)
    if not k:
        return picked
    ids, values = zip(*event.top_logprobs, *[(-1, -math.inf)] * (k - len(event.top_logprobs)))
    return picked, mx.array(ids, mx.int32), mx.array(values, mx.float32)


def _after(first, rest):
    """``first`` (unless None) then ``rest``, holding ``first`` only until it is taken."""
    if first is not None:
        yield first
    del first
    yield from rest


@contextmanager
def _null_context():
    yield


def generate_batch(
    model,
    tokenizer_or_processor,
    requests: Sequence[GenerationRequest],
    *,
    defaults: GenerationDefaults | None = None,
) -> list[GenerationResult]:
    """Results keep input order; logprobs align one-to-one with token_ids."""

    results: list[GenerationResult | None] = [None] * len(requests)
    for event in _stream_batch(
        model, tokenizer_or_processor, requests, defaults=defaults,
        audio_warn_stacklevel=3,
    ):
        if event.result is not None:
            results[event.index] = event.result
    if any(result is None for result in results):
        raise RuntimeError(
            "Internal error: batched generation produced no result for "
            f"{sum(result is None for result in results)} of {len(results)} requests."
        )
    return results


# mlx-vlm flushes cache states every 50 steps and each flush idles the GPU for about a step; mlx-lm uses 256.
_VLM_CACHE_EVAL_INTERVAL = 256
_PACKED_DECODE_BYTES = ContextVar("packed_decode_bytes", default = None)
_DECODE_BUFFER_FLOOR = ContextVar("decode_buffer_floor", default = None)


class _DecodeForward(_Delegate):
    """A generation batch's own forward (prompts call the model directly), armed only for rows that ran the previous
    one together: a joining row's lazy state (inputs, a quantized or reopened cache) is encoded at mlx's caps."""

    def __init__(self, target, cell, batch, generator):
        super().__init__(target)
        self._cell, self._batch, self._generator = cell, batch, generator

    def __call__(self, *args, **kwargs):
        rows = tuple(self._batch.uids)
        settled = getattr(self._generator, "_unsloth_decode_rows", None) == rows
        scope = _DECODE_BUFFER_FLOOR.set(self._cell if settled else None)
        try:
            output = self._target(*args, **kwargs)
        finally:
            _DECODE_BUFFER_FLOOR.reset(scope)
        self._generator._unsloth_decode_rows = rows
        return output


_TERMINAL_STEP_FINGERPRINT = "d5ab35a07f7873e5"
_TERMINAL_FILTER_FINGERPRINT = "5329f247b92dfaa5"
_TERMINAL_NEXT_FINGERPRINT = "a94c038ecde181d9"


@functools.cache
def _terminal_vlm_batch_supported(batch_cls) -> bool:
    if getattr(batch_cls, "__name__", "") != "GenerationBatch":
        return False
    from .inference import _ast_fingerprint

    methods = (
        (getattr(batch_cls, "_step", None), _TERMINAL_STEP_FINGERPRINT),
        (getattr(batch_cls, "filter", None), _TERMINAL_FILTER_FINGERPRINT),
        (getattr(batch_cls, "next", None), _TERMINAL_NEXT_FINGERPRINT),
    )
    try:
        return all(
            fn is not None and not hasattr(fn, "__wrapped__") and _ast_fingerprint(fn) == fp
            for fn, fp in methods
        )
    except (OSError, TypeError, SyntaxError, AttributeError):
        return False


def _is_terminal_vlm_batch(generator, batch) -> bool:
    if (batch is None or not _terminal_vlm_batch_supported(type(batch))
            or getattr(batch, "is_speculative", False) or getattr(generator, "apc", None) is not None
            or getattr(batch, "_unsloth_retiring", None)):
        return False
    uids = getattr(batch, "uids", ())
    num_tokens, max_tokens = getattr(batch, "_num_tokens", None), getattr(batch, "max_tokens", None)
    if (not uids or getattr(batch, "_next_tokens", None) is None
            or num_tokens is None or max_tokens is None or len(num_tokens) != len(uids) or len(max_tokens) != len(uids)
            or any(getattr(batch, "thinking_budget_criteria", None) or ())
            or "_step" in batch.__dict__ or "filter" in batch.__dict__):
        return False
    return all(isinstance(m, int) and m > 0 and n + 1 >= m for n, m in zip(num_tokens, max_tokens))


def _next_vlm_batch(generator):
    batch = getattr(generator, "_generation_batch", None)
    resident = (1 <= len(getattr(batch, "uids", ())) <= 4 and not getattr(batch, "is_speculative", False)
                and getattr(generator, "_prompt_batch", None) is None
                and not getattr(generator, "_unprocessed_sequences", ()))
    token = _PACKED_DECODE_BYTES.set(0 if resident else None)
    terminal = _is_terminal_vlm_batch(generator, batch)
    if terminal:
        import mlx.core as mx

        def _terminal_step():
            batch._current_tokens = batch._next_tokens
            batch._current_lps = batch._next_lps
            inputs = batch._current_tokens
            prev_top_idx, prev_top_lp = batch._next_top_idx, batch._next_top_lp
            batch._next_tokens = batch._next_lps = batch._next_top_idx = batch._next_top_lp = None
            if batch._current_lps is not None:
                to_eval = [inputs, batch._current_lps]
                if prev_top_idx is not None:
                    to_eval.extend([prev_top_idx, prev_top_lp])
                mx.eval(*to_eval)
                return (inputs.tolist(), batch._current_lps.tolist(),
                        prev_top_idx.tolist() if prev_top_idx is not None else None,
                        prev_top_lp.tolist() if prev_top_lp is not None else None)
            mx.eval(inputs)
            return inputs.tolist(), None, None, None

        def _terminal_filter(keep):
            if not keep:
                # Skip upstream filter's _eval_pending_state() when emptying so deferred cache projections stay un-flushed.
                batch.uids, batch.max_tokens, batch._num_tokens = [], [], []
                batch.prompt_cache.clear()
                batch._current_tokens = batch._current_lps = batch._next_tokens = batch._next_lps = None
                batch._next_top_idx = batch._next_top_lp = batch._rope_deltas = None
                batch.token_context, batch.logits_processors, batch.thinking_budget_criteria = [], [], []
                return
            return type(batch).filter(batch, keep)

        batch._step = _terminal_step
        batch.filter = _terminal_filter
    cell, scope, forward = [None], None, None
    try:
        from .speculative import _decode_buffer_floor

        # Disarmed for the step: a stream advanced from inside a forward runs its prompt path at mlx's caps.
        scope = _DECODE_BUFFER_FLOOR.set(None)
        if not getattr(batch, "is_speculative", False) and callable(getattr(batch, "_language_model", None)):
            cell[0] = _decode_buffer_floor(getattr(generator, "model", None)) or None
            owner = batch._language_model
            if isinstance(owner, _ForwardWidth) and owner._batch_attention is not None:
                owner._batch_attention.prepare(batch)
        if cell[0]:
            wrapped = _DecodeForward(batch._language_model, cell, batch, generator)
            batch._language_model, forward = wrapped, wrapped._target
        else:
            generator._unsloth_decode_rows = None
        return generator.next()
    except BaseException:
        generator._unsloth_decode_rows = None
        raise
    finally:
        if terminal:
            batch.__dict__.pop("_step", None)
            batch.__dict__.pop("filter", None)
        _PACKED_DECODE_BYTES.reset(token)
        cell[0] = None
        if forward is not None:
            batch._language_model = forward
        if scope is not None:
            _DECODE_BUFFER_FLOOR.reset(scope)


_MLX_CACHE_CLEAR_MIN_BYTES = 512 * 1024 * 1024
_MLX_CACHE_CLEAR_FRACTION = 0.25
_MLX_MEMORY_PRESSURE_FRACTION = 0.9


def _should_clear_mlx_cache() -> bool:
    import mlx.core as mx

    try:
        limit = mx.device_info(mx.gpu).get("max_recommended_working_set_size", 0)
        if not limit:
            return True
        cache_mem = mx.get_cache_memory()
        if cache_mem < _MLX_CACHE_CLEAR_MIN_BYTES:
            return False
        active_mem = mx.get_active_memory()
        return (cache_mem > limit * _MLX_CACHE_CLEAR_FRACTION
                or active_mem + cache_mem > limit * _MLX_MEMORY_PRESSURE_FRACTION)
    except Exception:
        return True


@functools.cache
def _owed_release_admission(advance):
    from .inference import _function_from_ast

    if not isinstance(advance, types.FunctionType) or advance.__closure__:
        return None
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(advance))).body[0]
    except (OSError, TypeError, SyntaxError):
        return None
    if tree.decorator_list or [ast.unparse(node) for node in tree.body[-2:]] != ["mx.clear_cache()", "return prompt_responses"]:
        return None
    tree.body[-2] = ast.parse("self._unsloth_release_owed = True").body[0]
    return _function_from_ast(advance, tree)


class _VLMCacheMaterializer:

    def __init__(self, generator):
        self.generator = generator
        self.pending = []
        self.interval = self.restore = generator._cache_eval_interval
        self.stream = generator.stream
        if self.interval:
            generator._cache_eval_interval = 0
            if "MLX_VLM_BATCH_CACHE_EVAL_INTERVAL" not in os.environ:
                self.interval = max(self.interval, _VLM_CACHE_EVAL_INTERVAL)
        advance = _owed_release_admission(getattr(type(generator), "_advance_prompt_batch", None))
        if advance is not None:
            generator._advance_prompt_batch = types.MethodType(advance, generator)

    def next(self):
        # A prompt's first token comes from the step after its admission, so its release waits one more step.
        generator = self.generator
        if generator.__dict__.pop("_unsloth_release_due", False):
            self.drain(clear_cache = True)
        owed = generator.__dict__.pop("_unsloth_release_owed", False)
        result = self._next()
        if owed:
            generator._unsloth_release_due = True
        return result

    def release_owed(self):
        state = getattr(self.generator, "__dict__", {})
        if any([state.pop(name, False) for name in ("_unsloth_release_owed", "_unsloth_release_due")]):
            self.drain(clear_cache = True)

    def _next(self):
        if not self.interval:
            return _next_vlm_batch(self.generator)
        import mlx.core as mx
        from mlx.utils import tree_flatten

        self.drain()
        before = self.generator._steps_counter
        result = _next_vlm_batch(self.generator)
        with mx.stream(self.stream):
            step = self.generator._steps_counter
            if step != before and step % self.interval == 0:
                batch = self.generator._generation_batch
                prompt_cache = getattr(batch, "prompt_cache", None)
                if prompt_cache:
                    states = [
                        entry._unsloth_materializer_state() if hasattr(type(entry), "_unsloth_materializer_state") else entry.state
                        for entry in prompt_cache if hasattr(type(entry), "state") or "state" in getattr(entry, "__dict__", ())
                    ]
                else:
                    states = batch.cache_states()
                # Cache lists and array handles can be updated in place on the next step.
                self.pending = [copy.copy(value) for _, value in tree_flatten(states) if isinstance(value, mx.array)]
                if self.pending:
                    mx.async_eval(*self.pending)
        return result

    def drain(self, *, clear_cache: bool = False):
        if not self.pending and not clear_cache:
            return
        import mlx.core as mx
        from .inference import _on_stream
        ctx = _on_stream(self.stream) if self.stream is not None else ExitStack()
        with ctx:
            if self.pending:
                # Complete the previous flush before releasing cached buffers.
                mx.eval(*self.pending)
                self.pending = []
            if clear_cache or _should_clear_mlx_cache():
                mx.clear_cache()

    def close(self):
        try:
            self.drain(clear_cache = True)
        finally:
            self.pending = []
            if self.interval:
                self.generator._cache_eval_interval = self.restore
            if self.generator is not None:
                for name in ("_advance_prompt_batch", "_unsloth_release_owed", "_unsloth_release_due"):
                    self.generator.__dict__.pop(name, None)
            self.generator = None
            self.interval = 0


class _VLMBatchSession:
    """One mlx-vlm ``BatchGenerator`` with its row set left open."""

    def __init__(self, adapter: "_VLMBatchAdapter"):
        self.adapter = adapter
        self.tokenizer = getattr(adapter.processor, "tokenizer", adapter.processor)
        self.sampler = _PerRowSampler(
            (),
            sample_utils_module = adapter.sample_utils,
            make_sampler = adapter.make_sampler,
        )
        self._row_signature = None
        self._cache_layout = None
        self._banked = 0
        self._parked: list = []
        self._pending: dict[int, _PendingResult] = {}
        self._row_of: dict[int, int] = {}
        self._uid_of: dict[int, int] = {}
        self._retiring: dict[int, Callable] = {}
        self._progress: dict[int, Callable[[int, int, int], None]] = {}
        self._prefilling = ()
        self._next_row = 0
        self.usable = True
        self._stack = ExitStack()
        try:
            self._stack.enter_context(adapter._wired_limit())
            self._stack.enter_context(single_row_batch_decode(adapter.model))
            self.generator = self._open()
            self._cache_materializer = _VLMCacheMaterializer(self.generator)
        except BaseException:
            self._stack.close()
            raise
        self._schedules_prefill = _schedules_prefill(self.generator, adapter.defaults)

    @property
    def rows_in_flight(self) -> int:
        return len(self._pending)

    def add(self, request: GenerationRequest) -> int:
        adapter = self.adapter
        defaults = adapter.defaults
        if request.audio is not None:
            raise BatchRowRefused(
                "An audio request decodes on its own and cannot join a batch; "
                "generate it with generate_batch or stream_batch."
            )
        input_ids, prompt_kwargs = self._prepare(request)
        row_processors = adapter._row_logits_processors([request])
        token_ids = input_ids.tolist()
        from .inference import note_prefill_prompt
        ahead = note_prefill_prompt(adapter.model, token_ids[0])
        prefill, row_ids, row_kwargs = self._resume(request, token_ids[0], prompt_kwargs)
        layout = None if prefill is None else _decode_layout(prefill.cache, prefill.quantize)
        if self._pending and layout != self._cache_layout:
            raise BatchRowRefused(
                "This request's prompt cache is laid out unlike the caches of the rows "
                "already decoding, and rows merge by cache class."
            )
        row_kwargs = adapter._split_prompt_kwargs(row_kwargs, 1)
        if prefill is not None:
            row_kwargs[0] = {**row_kwargs[0], _ROW_PREFILL_KEY: prefill}
        progress = request.prompt_progress
        from .inference import _INT8_PREFILL_CHECKS
        # A prompt read ahead is fed its chunks' ids from the host.
        if progress is not None or _INT8_PREFILL_CHECKS.get() is True or ahead:
            try:
                _install_row_prefill_batch(adapter.batch_module)
            except BatchRowRefused:
                progress = None
        insert_kwargs = {"prompt_kwargs": row_kwargs}
        if row_processors is not None:
            insert_kwargs["logits_processors"] = row_processors
        try:
            uids = self.generator.insert(
                [row_ids],
                [int(request.max_tokens or defaults.max_tokens)],
                **insert_kwargs,
            )
        except BaseException:
            self.usable = False
            raise
        try:
            if len(uids) != 1:
                raise RuntimeError(
                    f"mlx-vlm answered a one-prompt insert with {len(uids)} uids."
                )
            uid = uids[0]
            state = _PendingResult(
                detokenizer = _new_detokenizer(
                    self.tokenizer, require_independent = True,
                ),
                scanner = _StopStringScanner(defaults.stop_strings),
                prompt_token_count = _embedded_columns(
                    prompt_kwargs.get("inputs_embeds"), len(token_ids[0]),
                ),
                cached_token_count = 0 if prefill is None else prefill.prefix,
            )
        except BaseException as active_error:
            try:
                for admitted in uids:
                    if not self._withdraw(admitted):
                        self.usable = False
            except BaseException as rollback_error:
                self.usable = False
                _warn_preserving(
                    "handing a rejected row back to mlx-vlm",
                    active_error,
                    rollback_error,
                )
            raise
        row = self._next_row
        self._next_row += 1
        self._pending[uid] = state
        self._row_of[uid] = row
        self._uid_of[row] = uid
        retire = getattr(request.prompt_cache_state, "retire", None)
        if prefill is not None and callable(retire):
            self._retiring[uid] = retire
        if progress is not None:
            self._progress[uid] = _PromptProgress(progress)
        self.sampler.register(uid, request.sampling or defaults.sampling)
        self._row_signature = _row_signature(
            prompt_kwargs, adapter.padded_prompt_kwargs)
        self._cache_layout = layout
        return row

    def _resume(self, request: GenerationRequest, token_ids: list[int], prompt_kwargs: dict):
        """Prompt is prepared whole, then sliced past the cached prefix, so positions and inputs line up."""
        state = request.prompt_cache_state
        if state is None:
            return None, token_ids, prompt_kwargs
        reason = row_prompt_cache_unavailable_reason()
        if reason is not None:
            raise BatchRowRefused(reason)
        if self.adapter.defaults.prefill_batch_size != 1:
            raise BatchRowRefused(
                "A row's own prompt cache needs prefill_batch_size=1: rows prefilled "
                "together share one cache."
            )
        embeds = prompt_kwargs.get("inputs_embeds")
        # Offset counts embedding columns; ids name them only if media fits its placeholders.
        addressed = embeds is None or embeds.shape[1] == len(token_ids)
        prefill = self._open_row(state, token_ids, addressed)
        batch_module = self.adapter.batch_module
        _install_row_prefill_batch(batch_module)
        if addressed:
            prefill.reopen = functools.partial(
                self._reopen, state, list(token_ids), self._banked,
            )
        prefix = prefill.prefix
        if not prefix:
            return prefill, token_ids, prompt_kwargs
        sliced = _slice_row_inputs(batch_module, prompt_kwargs, len(token_ids), prefix)
        return prefill, token_ids[prefix:], sliced

    def _open_row(self, state, token_ids: list[int], addressed: bool) -> _RowPrefill:
        cache, lengths = state.open(list(token_ids))
        cache = list(cache)
        batch_module = self.adapter.batch_module
        options = _batch_kv_quant_options(self.adapter.defaults)
        quantized = options.get("kv_bits") is not None or any(
            isinstance(entry, _quantized_cache_type()) for entry in cache)
        if quantized and (reason := row_quantized_prompt_cache_unavailable_reason()) is not None:
            raise BatchRowRefused(reason)
        prefix = _cache_offset(cache)
        if prefix is None:
            raise BatchRowRefused("This request's prompt cache holds no offset to resume from.")
        if prefix and not addressed:
            raise BatchRowRefused(
                "This request's media expands past its prompt tokens, so its prompt cache "
                "cannot be resumed by them."
            )
        if prefix >= len(token_ids):
            raise BatchRowRefused(
                f"This request's prompt cache holds {prefix} of its {len(token_ids)} prompt "
                "tokens; at least the last one must be prefilled."
            )
        media = _media_token_ids(getattr(self.adapter.model, "config", None))
        if prefix and any(token in media for token in token_ids[prefix:]):
            raise BatchRowRefused(
                "This request's prompt cache ends before its media tokens; a resumed "
                "row prefills text only."
            )
        quantize = _row_quantizer(batch_module, options)
        if quantize is not None and quantize.keywords.get("quantized_kv_start"):
            raise BatchRowRefused(
                "A row's own prompt cache needs quantized_kv_start=0: a later start converts rows "
                "at different lengths, so their layouts could not be told apart on admission."
            )
        return _RowPrefill(
            cache = cache,
            prefix = prefix,
            checkpoint = functools.partial(self._bank, state),
            lengths = frozenset(int(length) for length in lengths) if addressed else frozenset(),
            quantize = quantize,
            step = getattr(self.generator, "prefill_step_size", None),
        )

    def _bank(self, state, token_count: int, cache: list) -> None:
        state.checkpoint(token_count, cache)
        self._banked += 1

    def _reopen(self, state, token_ids: list[int], banked: int, row: _RowPrefill, kwargs: dict) -> dict:
        """Resume a row as its prefill starts from what rows ahead banked since it was added."""
        pending = self._pending.get((kwargs.get("uids") or (None,))[0])
        if self._banked == banked or pending is None or kwargs.get("inputs_embeds") is None:
            return kwargs
        try:
            fresh = self._open_row(state, token_ids, addressed = True)
        except Exception:
            # The row still holds the cache it was admitted with.
            return kwargs
        delta = fresh.prefix - row.prefix
        if delta <= 0 or _decode_layout(fresh.cache, fresh.quantize) != _decode_layout(row.cache, row.quantize):
            return kwargs
        ids = kwargs["input_ids"][0]
        kwargs = {
            **kwargs,
            "input_ids": [ids[delta:]],
            "inputs_embeds": kwargs["inputs_embeds"][:, delta:],
            "prompt_kwargs": _slice_row_inputs(
                self.adapter.batch_module, kwargs["prompt_kwargs"], len(ids), delta,
            ),
        }
        row.cache, row.prefix, row.lengths = fresh.cache, fresh.prefix, fresh.lengths
        pending.cached_token_count = fresh.prefix
        return kwargs

    def cancel(self, row: int) -> bool:
        return self._take_back(row) is not None

    def withdraw(self, row: int) -> GenerationResult | None:
        state = self._take_back(row)
        return None if state is None else _cancelled_result(self.tokenizer, state)

    def _take_back(self, row: int) -> "_PendingResult | None":
        uid = self._uid_of.get(row)
        if uid is None or uid not in self._pending:
            return None
        try:
            withdrawn = self._withdraw(uid)
        except BaseException:
            self.usable = False
            raise
        if not withdrawn:
            return None
        state = self._pending[uid]
        self._retire(uid)
        return state

    def step(self, waiting = None) -> Iterator[GenerationEvent]:
        if not self._pending:
            return
        try:
            if self._schedules_prefill:
                self._schedule_prefill()
            if not self.generator.has_work:
                raise RuntimeError(
                    "mlx-vlm ended its event stream before every request "
                    "reported a finish reason."
                )
            self._hand_back_rows()
            prompting = getattr(self.generator, "_prompt_batch", None) if self._progress else None
            try:
                _, events = self._cache_materializer.next()
            finally:
                self._report_prefill(*self._prefilling)
            self._prefilling = _queued_row_prefill(self._progress, self.generator,
                                                   (prompting, getattr(self.generator, "_prompt_batch", None)))
            prompting = None
            if not events:
                if self.adapter._admission_stalled(self.generator):
                    raise self.adapter._stall_error()
                return
            for event in events:
                yield from self._consume(event)
        except BaseException:
            self.usable = False
            self._discard_int8_holds()
            raise

    def _report_prefill(self, *queued) -> None:
        _report_row_prefill(self._progress, queued)

    def _schedule_prefill(self) -> None:
        """Fewest prompt tokens left runs first; a batch parked `cap` times runs to its end."""
        generator, parked = self.generator, self._parked
        current = generator._prompt_batch
        cap = generator.completion_batch_size
        parks = lambda batch: getattr(batch, "_unsloth_parks", 0)
        live = [batch for batch in (*parked, current) if batch is not None]
        left = {id(batch): _prompt_tokens_left(batch) for batch in live}
        if None in left.values():
            return
        best = min(live, key = lambda batch: (parks(batch) < cap, left[id(batch)]), default = None)
        queued = generator._unprocessed_sequences
        # mlx-vlm 0.7.12 queues in arrival order (earlier releases sorted by length), and admits queued[0].
        queued.sort(key = _queued_tokens_left)
        # mlx-vlm admits by the rows decoding alone, so parked rows must still fit.
        room = cap - len(generator._generation_batch) - len(live)
        if queued and room > 0 and (
            best is None or (parks(best) < cap and _queued_tokens_left(queued[0]) < left[id(best)])
        ):
            best = None
        if best is current:
            return
        if current is not None:
            current._unsloth_parks = parks(current) + 1
            parked.append(current)
        if best is not None:
            parked.remove(best)
        generator._prompt_batch = best

    def _discard_int8_holds(self) -> None:
        for batch in (*self._parked, getattr(self.generator, "_prompt_batch", None)):
            _discard_int8_hold(batch)

    def close(self):
        self._discard_int8_holds()
        self._parked.clear()
        closer = getattr(self.generator, "close", None)
        try:
            try:
                self._cache_materializer.close()
            finally:
                if callable(closer):
                    closer()
        finally:
            self.sampler.bind_generator(None)
            self.sampler.release_all()
            self.generator = None
            self._row_signature = None
            self._pending.clear()
            self._row_of.clear()
            self._uid_of.clear()
            self._retiring.clear()
            self._progress.clear()
            self._prefilling = ()
            self._stack.close()

    def _prepare(self, request: GenerationRequest):

        adapter = self.adapter
        inputs = adapter._prompt_inputs([adapter._decode_image(request)])
        input_ids = inputs.get("input_ids")
        data_kwargs = {
            key: value
            for key, value in inputs.items()
            if key not in ("input_ids", "pixel_values", "attention_mask")
        }
        embedding_output = adapter.model.get_input_embeddings(
            input_ids,
            inputs.get("pixel_values"),
            mask = inputs.get("attention_mask"),
            **data_kwargs,
        )
        embeddings = embedding_output.to_dict()
        prepared = {**data_kwargs, **{
            key: value
            for key, value in embeddings.items()
            if value is not None
        }}
        layered = sorted(_LAYER_MAJOR_PROMPT_KWARGS.intersection(prepared))
        if layered:
            raise BatchRowRefused(
                f"This request comes back with {', '.join(layered)} per layer, "
                "which merging lines up as though the layers were rows. "
                "Generate it with generate_batch or stream_batch, which prepare "
                "a whole batch together."
            )
        signature = _row_signature(prepared, adapter.padded_prompt_kwargs)
        if self._row_signature is not None and signature != self._row_signature:
            differing = sorted(
                key for key in set(signature) | set(self._row_signature)
                if signature.get(key, _MISSING) != self._row_signature.get(key, _MISSING)
            )
            raise BatchRowRefused(
                f"This request prepares {', '.join(differing)} unlike the "
                "batch's other requests, which merging lines up against rows "
                "that do not match it. Generate it with generate_batch or "
                "stream_batch, which prepare a whole batch together."
            )
        return input_ids, prepared

    def _open(self):

        adapter = self.adapter
        defaults = adapter.defaults
        options = {
            "prefill_batch_size": defaults.prefill_batch_size,
            "completion_batch_size": defaults.completion_batch_size,
            "sampler": self.sampler,
            "compute_logprobs": True,
            **_batch_kv_quant_options(defaults),
            **_prefill_step_option(defaults, model=adapter.model),
        }
        generator = adapter.generator_type(
            _ForwardWidth(adapter.model.language_model, batch_attention = True),
            _generation_processor(adapter),
            **{
                key: value
                for key, value in options.items()
                if key in adapter.constructor_params
            },
        )
        self.sampler.bind_generator(generator)
        return generator

    def _withdraw(self, uid: int) -> bool:
        # A leaving row's unchecked int8 chunk must not stay in a cache its caller may own.
        for batch in (*self._parked, self.generator._prompt_batch):
            if batch is not None and uid in batch.uids:
                _discard_int8_hold(batch)
        for batch in self._parked:
            if uid in batch.uids:
                self._parked.remove(batch)
                return True
        self._hand_back_rows()
        return self.generator.remove(uid) is not False

    def _hand_back_rows(self) -> None:
        """Arm the decoding batch, which mlx-vlm replaces when it empties, to hand leaving rows back."""
        batch = self.generator._generation_batch
        if not self._retiring:
            return
        batch.__class__ = _retiring_batch_class(getattr(type(batch), "_unsloth_retiring_base", type(batch)))
        batch._unsloth_retiring = self._retiring

    def _retire(self, uid: int):

        row = self._row_of.pop(uid, None)
        self._retiring.pop(uid, None)
        self._pending.pop(uid, None)
        self._progress.pop(uid, None)
        if not self._progress:
            self._prefilling = ()
        if row is not None:
            self._uid_of.pop(row, None)
        self.sampler.release(uid)
        if not self._pending:
            self._row_signature = None
            self._cache_materializer.release_owed()

    def _consume(self, event) -> Iterator[GenerationEvent]:
        tokenizer = self.tokenizer
        state = self._pending.get(event.uid)
        if state is None:
            return
        row = self._row_of[event.uid]
        finish_reason = event.finish_reason
        if finish_reason is None:
            stopped = state.append(tokenizer, int(event.token), _event_logprob(event))
            if not stopped:
                yield from _text_events(row, state)
                return
            if not self._withdraw(event.uid):
                self.usable = False
            yield from _finished_events(row, state, tokenizer)
            self._retire(event.uid)
            return
        if finish_reason not in ("stop", "length"):
            raise RuntimeError(
                f"mlx-vlm emitted an unsupported finish reason: {finish_reason!r}."
            )
        if finish_reason == "length":
            state.add_terminal(int(event.token), _event_logprob(event))
        state.finish(tokenizer, finish_reason, int(event.token))
        yield from _finished_events(row, state, tokenizer)
        self._retire(event.uid)


class _SpeculativeBatchSession:
    """Rows prefilled alone by mlx-vlm and decoded together by the speculative engine."""

    def __init__(self, adapter: "_VLMBatchAdapter", speculative):
        from .speculative import SpeculativeEngine, install_speculative_seam

        defaults = adapter.defaults
        if defaults.kv_bits is not None or defaults.max_kv_size is not None:
            raise ValueError("Speculative batches run on full-precision, unbounded KV caches; omit kv_bits and max_kv_size.")
        install_speculative_seam()
        self.adapter = adapter
        self.speculative = speculative
        self._layout = None
        self.tokenizer = getattr(adapter.processor, "tokenizer", adapter.processor)
        criteria = getattr(self.tokenizer, "stopping_criteria", None)
        stop_ids = adapter.defaults.stop_token_ids
        self.stop_tokens = frozenset(stop_ids) if stop_ids is not None else frozenset(getattr(criteria, "eos_token_ids", None) or (ids[0] for ids in _eos_stop_tokens(self.tokenizer)))
        self.engine = SpeculativeEngine(adapter.model, speculative.controller, speculative.drafter, logprobs = True)
        self._pending: dict[int, _PendingResult] = {}
        # Rows whose prefill drew tokens the next step reports.
        self._drawn: dict[int, tuple[list[int], list[float] | None, bool]] = {}
        self._held = None
        self._next_row = 0
        self.usable = True
        self._stack = ExitStack()
        self._stack.enter_context(adapter._wired_limit())

    @property
    def rows_in_flight(self) -> int:
        return len(self._pending)

    def add(self, request: GenerationRequest) -> int:
        from .speculative import EngineRow

        adapter = self.adapter
        if request.audio is not None:
            raise BatchRowRefused("An audio request decodes on its own and cannot join a batch; generate it with generate_batch or stream_batch.")
        request = adapter._decode_image(request)
        inputs = adapter._prompt_inputs([request])
        input_ids, mask = inputs["input_ids"], inputs.get("attention_mask")
        extra = {key: value for key, value in inputs.items() if key not in ("input_ids", "pixel_values", "attention_mask")}
        if request.prompt_token_ids is None:
            import numpy as np

            # Take the row on the host to avoid submitting an MLX slice just to read the IDs.
            prompt = np.asarray(input_ids)[0].tolist()
        else:
            prompt = list(request.prompt_token_ids)
        row = self._next_row
        pending = EngineRow(
            cache = None, pending = 0, prompt = prompt, sampling = request.sampling or adapter.defaults.sampling,
            max_tokens = int(request.max_tokens or adapter.defaults.max_tokens), stop_tokens = self.stop_tokens,
            processors = _row_processors(request), uid = row, drafts = request.drafts, logprobs = request.logprobs,
        )
        prefix = self._resume(request.prompt_cache_state, pending.prompt, input_ids, mask, extra)
        from .inference import note_prefill_prompt
        note_prefill_prompt(adapter.model, pending.prompt)
        state = _PendingResult(
            detokenizer = _new_detokenizer(self.tokenizer, require_independent = True),
            scanner = _StopStringScanner(adapter.defaults.stop_strings),
            prompt_token_count = len(pending.prompt),
            cached_token_count = prefix,
        )
        progress = _PromptProgress.of(request)
        heard = _null_context() if progress is None else vlm_prefill_progress(lambda done, total: progress(done, total, prefix))
        # The engine row keeps the whole prompt, for copies and the drafter; only the forward starts past the prefix.
        with self._embedded(len(pending.prompt) - prefix, prefix) as fed, heard:
            admitted, logprob = self.speculative.admit(adapter.model, pending, input_ids[:, prefix:], None if prefix else inputs.get("pixel_values"), mask, **extra, **_prefill_step_option(adapter.defaults, model=adapter.model))
        state.prompt_token_count = prefix + fed[0]
        finished = admitted.pending in self.stop_tokens or admitted.max_tokens == 1
        retire = getattr(request.prompt_cache_state, "retire", None)
        if not finished:
            layout = _cache_layout(admitted.cache)
            if (self.engine.rows or self._held is not None) and layout != self._layout:
                if callable(retire):
                    retire(lambda: list(admitted.cache))
                raise BatchRowRefused("This request's prompt cache does not match the layout of the batch's other rows.")
            self._layout = layout
            try:
                if self._held is not None:
                    self.engine.add(self._held)
                    self._held = None
                if self.engine.rows:
                    self.engine.add(admitted)
                else:
                    self._held = admitted
            except BaseException:
                self.usable = False
                raise
            if callable(retire):
                self.engine.retiring[row] = retire
        elif callable(retire):
            retire(lambda: list(admitted.cache))
        self._next_row += 1
        self._pending[row] = state
        self._drawn[row] = ([admitted.pending], [logprob] if request.logprobs else None, finished)
        return row

    def _resume(self, state, prompt: list[int], input_ids, mask, extra: dict) -> int:
        """Position metadata is derived from the whole prompt before the cached prefix is trimmed."""
        if state is None:
            return 0
        cache, lengths = state.open(list(prompt))
        cache = list(cache)
        if any(isinstance(entry, _quantized_cache_types()) and not isinstance(entry, _quantized_cache_type()) for entry in cache):
            raise BatchRowRefused("This request's prompt cache is TurboQuant; speculative batches run on full-precision or affine-quantized KV caches.")
        if "prefix_cache_merge" not in vars(_quantized_cache_type()) and any(isinstance(entry, _quantized_cache_type()) for entry in cache):
            raise BatchRowRefused(f"{_installed_mlx_vlm_version()} cannot batch a row's own quantized cache.")
        prefix = _cache_offset(cache)
        if prefix is None:
            raise BatchRowRefused("This request's prompt cache holds no offset to resume from.")
        if prefix >= len(prompt):
            raise BatchRowRefused(
                f"This request's prompt cache holds {prefix} of its {len(prompt)} prompt tokens; at least the last one must be prefilled."
            )
        media = _media_token_ids(getattr(self.adapter.model, "config", None))
        if prefix:
            if any(token in media for token in prompt[prefix:]):
                raise BatchRowRefused("This request's prompt cache ends before its media tokens; a resumed row prefills text only.")
            from mlx_vlm.generate.dispatch import _prime_cached_prefix_rope_state

            if not _prime_cached_prefix_rope_state(self.adapter.model, input_ids, mask, extra):
                raise BatchRowRefused("This request's positions past its cached prefix could not be derived.")
        extra.update(
            prompt_cache = cache,
            # A checkpoint counts embedding columns, which the tokens name only while media stays within its placeholders.
            prompt_cache_checkpoint = lambda done, entries: self._addressed and state.checkpoint(prefix + done, entries),
            prompt_cache_checkpoint_lengths = [length - prefix for length in lengths],
        )
        return prefix

    @contextmanager
    def _embedded(self, tokens: int, prefix: int):
        """Yield ``[columns]`` the prompt ``generate_step`` embeds fills; note if one per token."""
        model = self.adapter.model
        embed, own = model.get_input_embeddings, vars(model).get("get_input_embeddings")
        fed = [tokens]

        def counted(*args, **kwargs):
            out = embed(*args, **kwargs)
            fed[0] = _embedded_columns(out.inputs_embeds, tokens)
            self._addressed = fed[0] == tokens
            if prefix:
                # Gemma 4 and 3n slice these at the cache offset, prefix included; a chunk can look up its own ids.
                out.per_layer_inputs = None
            return out

        model.get_input_embeddings = counted
        try:
            yield fed
        finally:
            # An instance override that was already there (the audio merge patch) goes back.
            if own is None:
                del model.get_input_embeddings
            else:
                model.get_input_embeddings = own

    def cancel(self, row: int) -> bool:
        return self._take_back(row) is not None

    def withdraw(self, row: int) -> GenerationResult | None:
        state = self._take_back(row)
        return None if state is None else _cancelled_result(self.tokenizer, state)

    def _take_back(self, row: int) -> "_PendingResult | None":
        state = self._pending.pop(row, None)
        if state is None:
            return None
        self._drawn.pop(row, None)
        if self._held is not None and self._held.uid == row:
            held, self._held = self._held, None
            retire = self.engine.retiring.pop(row, None)
            if retire is not None:
                retire(lambda: list(held.cache))
        elif row in self.engine.rows:
            try:
                self.engine.remove(row)
            except BaseException:
                self.usable = False
                raise
        return state

    def step(self, waiting = None) -> Iterator[GenerationEvent]:
        from .speculative import _initial_tree_rows

        try:
            if self._held is not None:
                held, self._held, engine = self._held, None, self.engine
                rows = 0 if engine.round_refusal is not None else _initial_tree_rows(engine.lm, engine.controller, engine.drafter, held)
                engine.add(held, initial_tree_rows = rows)
            drawn, self._drawn = self._drawn, {}
            for row, (tokens, logprobs, finished) in drawn.items():
                yield from self._consume(row, tokens, logprobs, finished)
            for out in self.engine.step(waiting):
                state = self._pending.get(out.uid)
                if state is not None:
                    state.draft_tokens, state.accepted_draft_tokens = out.draft_n, out.draft_n_accepted
                yield from self._consume(out.uid, out.tokens, out.logprobs, out.finished)
        except BaseException:
            if self.engine is not None:
                self.engine._materialize_deferred()
            self.usable = False
            raise

    def close(self):
        if self.engine is not None:
            self.engine._materialize_deferred()
        self.engine = self._held = None
        self._pending.clear()
        self._drawn.clear()
        self._stack.close()

    def _consume(self, row: int, tokens: list[int], logprobs: list[float] | None, finished: bool) -> Iterator[GenerationEvent]:
        state = self._pending.get(row)
        if state is None:
            return
        for i, (token, logprob) in enumerate(zip(tokens, logprobs or [None] * len(tokens))):
            if finished and i == len(tokens) - 1:
                # The last token of a finished row ends it as mlx-vlm's batch reports it: a stop token is not text.
                if token not in self.stop_tokens:
                    state.add_terminal(token, logprob)
                state.finish(self.tokenizer, "stop" if token in self.stop_tokens else "length", token)
                yield from _finished_events(row, state, self.tokenizer)
                del self._pending[row]
                return
            # BatchStream refuses stop strings, so appending never ends the row.
            state.append(self.tokenizer, token, logprob)
            yield from _text_events(row, state)


def _stream_setup(model, tokenizer, defaults: GenerationDefaults):
    """What a stream settles before it takes anything: vision or not, and the adapter."""
    if bool(getattr(model, "_is_vlm_model", False)):
        _validate_vlm_defaults(defaults)
        gap = _vlm_quantized_cache_gap(model, defaults)
        if gap is not None:
            raise ValueError(gap)
    else:
        _validate_text_defaults(defaults)
    if defaults.stop_strings:
        raise ValueError(
            "BatchStream cannot apply stop_strings: they cut on token "
            "boundaries, which would retract text already streamed. Scan "
            "the deltas for them instead."
        )
    is_vlm = bool(getattr(model, "_is_vlm_model", False))
    if is_vlm:
        tokenizer = getattr(model, "_processor", None) or tokenizer
    if tokenizer is None:
        raise ValueError(
            "Batched generation requires a processor."
            if is_vlm
            else "Text batched generation requires a tokenizer."
        )
    if is_vlm:
        adapter = _VLMBatchAdapter(model, tokenizer, defaults)
        _require_streamable_vlm(adapter)
    else:
        adapter = _TextBatchAdapter(model, tokenizer, defaults)
    return is_vlm, adapter


def stream_unavailable_reason(
    model,
    tokenizer = None,
    *,
    defaults: GenerationDefaults | None = None,
) -> str | None:
    """Why ``BatchStream`` would refuse this model, or None. Asked before committing."""
    if defaults is None:
        defaults = GenerationDefaults()
    if not isinstance(defaults, GenerationDefaults):
        raise TypeError("defaults must be GenerationDefaults.")
    try:
        _stream_setup(model, tokenizer, defaults)
        _require_evaluable(model)
    except Exception as refusal:
        return str(refusal)
    return None


class BatchStream:
    """Decodes a batch whose rows can join and leave mid-decode."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        defaults: GenerationDefaults | None = None,
        speculative = None,
    ):
        if defaults is None:
            defaults = GenerationDefaults()
        if not isinstance(defaults, GenerationDefaults):
            raise TypeError("defaults must be GenerationDefaults.")
        _install_arrays_cache_advance_fix()
        _install_nested_kv_quant_guard()
        is_vlm, adapter = _stream_setup(model, tokenizer, defaults)
        if speculative is not None and not is_vlm:
            raise ValueError("Speculative batches decode models loaded through mlx-vlm.")
        self._stack = ExitStack()
        self._session = None
        self._is_vlm = is_vlm
        self._closed = self._stepping = self._reporting = False
        self._owner = (threading.get_ident(), _current_async_task())
        try:
            self._stack.enter_context(generation_mode(model, call = (
                "batch", *(("vision",) if is_vlm else ()), *(("speculative",) if speculative is not None else ()))))
            self._stack.enter_context(_generation_cache_hygiene())
            self._session = (
                _SpeculativeBatchSession(adapter, speculative) if speculative is not None
                else _VLMBatchSession(adapter) if is_vlm else _TextBatchSession(adapter)
            )
            self._stack.callback(self._session.close)
        except BaseException as active_error:
            try:
                self._stack.close()
            except BaseException as close_error:
                _warn_preserving("tearing the batch down", active_error, close_error)
            raise

    def __enter__(self) -> "BatchStream":
        return self

    def __exit__(self, _exc_type, active_error, _traceback) -> None:
        try:
            self.close()
        except BaseException as close_error:
            if active_error is None:
                raise
            _warn_preserving("tearing the batch down", active_error, close_error)



    @property
    def rows_in_flight(self) -> int:
        return 0 if self._session is None else self._session.rows_in_flight

    def add(self, request: GenerationRequest) -> int:
        session = self._require_open()
        if self._is_vlm:
            (validated,) = _validate_vlm_requests([request], session.adapter.defaults)
        else:
            (validated,) = _validate_text_requests(
                [request], session.adapter.defaults, _serves_text_images(session.adapter.model))
        from .utils import _validate_mlx_image_input
        _validate_mlx_image_input(session.adapter.model, validated.image is not None)
        if validated.prompt_progress is not None:
            # Weakly: the session keeps the callback, and a cycle would outlive a dropped stream's lock.
            validated = replace(validated, prompt_progress = functools.partial(
                self._report, weakref.ref(self), validated.prompt_progress))
        return session.add(validated)

    @staticmethod
    def _report(stream, callback, *counts):
        # Reports run inside add() and step(), which a callback must not reenter.
        stream = stream()
        if stream is None:
            return callback(*counts)
        stream._reporting = True
        try:
            callback(*counts)
        finally:
            stream._reporting = False

    def cancel(self, row: int) -> bool:
        return self._require_open().cancel(row)

    def withdraw(self, row: int) -> GenerationResult | None:
        """Returns what the row managed, not whether it was still there to withdraw."""
        return self._require_open().withdraw(row)

    def step(self, waiting: Callable[[], bool] | None = None) -> list[GenerationEvent]:
        """What the batch produced in one decode step; a speculative batch's many-token step ends once ``waiting()`` is true."""
        return list(self.iter_step(waiting))

    def iter_step(self, waiting: Callable[[], bool] | None = None) -> Iterator[GenerationEvent]:
        """``step``, each event as it is produced. The batch cannot change until it is exhausted."""
        session = self._require_open()
        self._stepping = True
        try:
            for event in session.step(waiting):
                yield event
                self._require_owner()
                if self._closed:
                    return
        finally:
            self._stepping = False

    def close(self) -> None:
        """Release the batch and the generation lock. Safe to call twice."""
        if self._closed:
            return
        self._require_owner()
        self._require_unreported()
        self._closed = True
        self._session = None
        self._stack.close()

    def __del__(self):
        # Off the owner thread the RLock leaks: swallow the release error and warn.
        if self.__dict__.get("_closed", True):
            return
        self._closed = True
        self._session = None
        stack = self.__dict__.get("_stack")
        if stack is None:
            return
        if (threading.get_ident(), _current_async_task()) == self._owner:
            stack.close()
            return
        try:
            stack.close()
        except RuntimeError:
            pass
        warnings.warn(
            "A BatchStream was dropped by a thread or task other than the one that "
            "opened it, so the generation lock it holds cannot be released and later "
            "generation will block. Close it on the thread that opened it.",
            RuntimeWarning,
            stacklevel=2,
        )

    def _require_open(self):
        if self._session is None:
            raise RuntimeError("This BatchStream is closed.")
        self._require_owner()
        self._require_unreported()
        if self._stepping:
            raise RuntimeError("This BatchStream is mid-step; consume its events before changing the batch.")
        if not self._session.usable:
            raise RuntimeError(
                "This BatchStream holds a batch neither it nor the engine can "
                "answer for, left by an earlier call that failed partway. "
                "Close it and open another."
            )
        return self._session

    def _require_unreported(self) -> None:
        if self.__dict__.get("_reporting"):
            raise RuntimeError("A prompt_progress callback cannot change the BatchStream reporting to it.")

    def _require_owner(self) -> None:
        current = (threading.get_ident(), _current_async_task())
        if current == self._owner:
            return
        raise RuntimeError(
            "This BatchStream belongs to the thread and task that opened it: "
            "the generation lock it holds can only be released there."
        )


class _OwnedStream:
    """Pinned to the opening thread and task, since only they can release the generation lock."""

    def __init__(self, events: Iterator[GenerationEvent]):
        self._events = events
        self._owner = (threading.get_ident(), _current_async_task())

    def _require_owner(self, action: str) -> None:
        if (threading.get_ident(), _current_async_task()) == self._owner:
            return
        raise RuntimeError(
            f"This stream_batch iterator belongs to the thread and task that "
            f"opened it: the generation lock it holds can only be released there, "
            f"so it cannot be {action} from another one."
        )

    def __iter__(self):
        return self

    def __next__(self) -> GenerationEvent:
        self._require_owner("advanced")
        return next(self._events)

    def send(self, value):
        self._require_owner("advanced")
        return self._events.send(value)

    def throw(self, *args):
        self._require_owner("advanced")
        return self._events.throw(*args)

    def close(self):
        self._require_owner("closed")
        self._events.close()

    def __del__(self):
        # The last reference may drop in any thread, bypassing close().
        events = self.__dict__.pop("_events", None)
        if events is None:
            return
        if (threading.get_ident(), _current_async_task()) == self._owner:
            events.close()
            return
        # Only the owner can release an RLock, so swallow the error and name the leak.
        try:
            events.close()
        except RuntimeError:
            pass
        warnings.warn(
            "A stream_batch iterator was dropped by a thread or task other than "
            "the one that opened it, so the generation lock it holds cannot be "
            "released and later generation will block. Close it on the thread that "
            "opened it.",
            RuntimeWarning,
            stacklevel=2,
        )


def stream_batch(
    model,
    tokenizer_or_processor,
    requests: Sequence[GenerationRequest],
    *,
    defaults: GenerationDefaults | None = None,
) -> Iterator[GenerationEvent]:
    """``generate_batch``, reporting each row as it goes."""
    if defaults is not None and not isinstance(defaults, GenerationDefaults):
        raise TypeError("defaults must be GenerationDefaults.")
    if defaults is not None and defaults.stop_strings:
        raise ValueError(
            "stream_batch cannot apply stop_strings: they cut on token "
            "boundaries, which would retract text already streamed. Scan the "
            "deltas for them instead, or use generate_batch."
        )
    return _OwnedStream(_stream_batch(
        model, tokenizer_or_processor, requests, defaults=defaults,
        # _OwnedStream.__next__ adds a frame, so the audio warning needs one more stack level.
        audio_warn_stacklevel=3,
    ))


def _stream_batch(
    model,
    tokenizer_or_processor,
    requests: Sequence[GenerationRequest],
    *,
    defaults: GenerationDefaults | None = None,
    audio_warn_stacklevel: int = 2,
) -> Iterator[GenerationEvent]:
    if defaults is None:
        defaults = GenerationDefaults()
    if not isinstance(defaults, GenerationDefaults):
        raise TypeError("defaults must be GenerationDefaults.")
    is_vlm = bool(getattr(model, "_is_vlm_model", False))
    validated = (
        _validate_vlm_requests(requests, defaults, prepared=True)
        if is_vlm
        else _validate_text_requests(requests, defaults, _serves_text_images(model))
    )
    from .utils import _validate_mlx_image_input
    _validate_mlx_image_input(model, any(
        request.image is not None
        or any(
            value is not None and (name == "images" or name.startswith("pixel_values"))
            for name, value in (request.vision_inputs or {}).items()
        )
        for request in validated
    ))
    if is_vlm and (gap := _vlm_quantized_cache_gap(model, defaults)) is not None:
        raise ValueError(gap)
    if any(request.prompt_cache_state is not None for request in validated):
        raise ValueError(
            "A prompt_cache_state is taken only by a BatchStream row; batched "
            "generation builds its own caches."
        )
    if not validated:
        return
    if is_vlm:
        tokenizer_or_processor = (
            getattr(model, "_processor", None) or tokenizer_or_processor
        )
    if tokenizer_or_processor is None:
        raise ValueError(
            "Batched generation requires a processor."
            if is_vlm
            else "Text batched generation requires a tokenizer."
        )
    _install_arrays_cache_advance_fix()
    _install_nested_kv_quant_guard()
    audio = ("audio",) if any(request.audio is not None for request in validated) else ()
    with generation_mode(model, call = ("batch", "vision", *audio) if is_vlm else ("batch",)):
        with _generation_cache_hygiene():
            adapter = (
                _VLMBatchAdapter(
                    model, tokenizer_or_processor, defaults,
                    audio_warn_stacklevel = audio_warn_stacklevel + 1,
                )
                if is_vlm
                else _TextBatchAdapter(model, tokenizer_or_processor, defaults)
            )
            yield from adapter.stream(validated)


def fast_generate(
    self,
    prompts,
    *,
    max_tokens=256,
    temperature=0.0,
    top_p=0.0,
    top_k=0,
    min_p=0.0,
    stop_strings=(),
    prefill_batch_size=8,
    completion_batch_size=32,
    max_kv_size=None,
):
    """Results keep input order; KV-cache quantisation is not forwarded, use model.generate."""

    tokenizer = getattr(self, "_tokenizer", None)
    if tokenizer is None:
        raise ValueError("Unsloth MLX: fast_generate requires model._tokenizer.")
    if isinstance(prompts, str):
        prompts = [prompts]
    elif isinstance(prompts, Mapping):
        # A vLLM prompt dict yields its string keys, so every guard would pass on the keys.
        raise TypeError(
            "Unsloth MLX: fast_generate takes rendered prompt strings, not "
            "vLLM prompt dicts. Pass the rendered text, and use generate_batch "
            "with GenerationRequest(prompt=..., image=...) for media."
        )
    else:
        try:
            prompts = list(prompts)
        except TypeError as exc:
            raise TypeError(
                "Unsloth MLX: fast_generate prompts must be a string or a "
                "sequence of strings."
            ) from exc
    if any(not isinstance(prompt, str) for prompt in prompts):
        raise TypeError(
            "Unsloth MLX: every fast_generate prompt must be a string."
        )

    defaults = GenerationDefaults(
        max_tokens=max_tokens,
        sampling=SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
        ),
        stop_strings=stop_strings,
        prefill_batch_size=prefill_batch_size,
        completion_batch_size=completion_batch_size,
        max_kv_size=max_kv_size,
    )
    requests = [GenerationRequest(prompt=prompt) for prompt in prompts]
    return generate_batch(self, tokenizer, requests, defaults=defaults)


__all__ = [
    "BatchRowRefused",
    "BatchStream",
    "GenerationDefaults",
    "GenerationEvent",
    "GenerationRequest",
    "GenerationResult",
    "SamplingParams",
    "VLM_TOKEN_ID_PROMPTS",
    "fast_generate",
    "generate_batch",
    "generation_mode",
    "image_prompt_embeddings",
    "prefill_image_prompt",
    "row_logits_processors_unavailable_reason",
    "row_prompt_cache_unavailable_reason",
    "row_quantized_prompt_cache_unavailable_reason",
    "speculative_prompt_progress_unavailable_reason",
    "stream_batch",
    "stream_unavailable_reason",
    "vlm_batch_adds_special_tokens",
    "vlm_prefill_progress",
]
