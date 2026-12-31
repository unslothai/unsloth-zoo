# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

# Bound at import: a deferred `import mlx.core` would resolve to the tests/mlx_simulation stub once that has replaced sys.modules["mlx.core"].
import dataclasses
import functools
import importlib.util
import inspect
import itertools
import os
import re
from collections.abc import Mapping
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .grpo import (
    _encode_grpo_text,
    _grpo_images,
    _grpo_media,
    _place_image_column,
    _rollout_media_ids,
    _grpo_vision_batch,
    _is_conversational_prompt,
    _trl_multimodal_messages,
)
from .preference import (
    PromptVideo,
    _VIDEO_KEYS,
    _bind_prompt_media,
    _chat_template,
    _prompt_audio,
    _prompt_has_part,
    _VIDEO_PART_TYPES,
    _VLM_TOKEN_SPAN_KEYS,
)
from .utils import (
    _RAW_INPUT_IDS_FOR_LABELS,
    _mask_image_tokens,
    _mask_prompt_tokens,
    _mlx_rng_key,
    _restore_mlx_rng_key,
    _model_logits,
    _split_rendered_chat,
    _normalize_cce_label_dtype,
    _VLM_RELOCATABLE_SIDECAR_KEYS,
    _config_get,
    _AudioClip,
    _vlm_row_template_options,
    _vlm_image_markers,
    _multimodal_config,
    _get_processor_tokenizer,
    _is_vlm_model,
    _normalize_mlx_messages,
    _raw_row_has_audio,
    _resize_vlm_images,
    _row_has_images,
    encode_mlx_text,
    _is_vlm_audio_part,
)

__all__ = [
    "generalized_jsd_loss",
    "assert_tokenizers_compatible",
    "estimate_distillation_peak_bytes",
    "largest_tokens_that_fit",
    "preflight_memory",
    "validate_gkd_config",
    "TOKENIZER_PROBES",
    "DEFAULT_CHUNK_SIZE",
    "NAIVE_ACTIVATION_MULTIPLIER",
    "CHUNKED_ACTIVATION_MULTIPLIER",
    "MEMORY_SAFETY_FRACTION",
]

DEFAULT_CHUNK_SIZE = 128

# Peak fp32 batch*seq*vocab buffer fitted on Qwen2.5-0.5B <- 3B; oversized steps wedge the GPU.
NAIVE_ACTIVATION_MULTIPLIER = 16.0
CHUNKED_ACTIVATION_MULTIPLIER = 13.0
MEMORY_SAFETY_FRACTION = 0.85

TOKENIZER_PROBES = (
    "The capital of France is Paris.",
    "user\nhi\nassistant\n",
    "def f(x):\n    return x**2  # comment",
    "emoji and accents: cafe, naive, jalapeno",
    "1234567890 !@#$%^&*()",
)


def _kl_divergence_log_target(input_log_probs, target_log_probs):
    """Elementwise ``F.kl_div(input, target, log_target=True)``."""
    return mx.exp(target_log_probs) * (target_log_probs - input_log_probs)


def _jsd_per_position(student_logits, teacher_logits, beta, temperature):
    # Kept in float32: the mixture is a logaddexp of two near-equal terms that the outer combination then subtracts, which bf16 cannot resolve.
    student_log_probs = nn.log_softmax(student_logits.astype(mx.float32) / temperature, axis=-1)
    teacher_log_probs = nn.log_softmax(teacher_logits.astype(mx.float32) / temperature, axis=-1)
    if beta == 0.0:
        per_token = _kl_divergence_log_target(student_log_probs, teacher_log_probs)
    elif beta == 1.0:
        per_token = _kl_divergence_log_target(teacher_log_probs, student_log_probs)
    else:
        beta_array = mx.array(beta, dtype=mx.float32)
        mixture_log_probs = mx.logaddexp(
            student_log_probs + mx.log(1 - beta_array),
            teacher_log_probs + mx.log(beta_array),
        )
        per_token = (
            beta * _kl_divergence_log_target(mixture_log_probs, teacher_log_probs)
            + (1 - beta) * _kl_divergence_log_target(mixture_log_probs, student_log_probs)
        )
    return per_token.sum(axis=-1)


@functools.lru_cache(maxsize = None)
def _jsd_chunk_kernel(beta, temperature, candidate_k = None, entropy = False):
    @mx.compile
    def chunk_value_and_grad(student_logits, teacher_logits, weights):
        full = student_logits
        if candidate_k:
            ids = mx.argpartition(-teacher_logits, kth = candidate_k - 1, axis = -1)[..., :candidate_k]
            student_logits = mx.take_along_axis(student_logits, ids, axis = -1)
            teacher_logits = mx.take_along_axis(teacher_logits, ids, axis = -1)
        student_log_probs = nn.log_softmax(student_logits.astype(mx.float32) / temperature, axis=-1)
        teacher_log_probs = nn.log_softmax(teacher_logits.astype(mx.float32) / temperature, axis=-1)
        p = mx.exp(student_log_probs)
        if beta == 0.0:
            q = mx.exp(teacher_log_probs)
            per_token = q * (teacher_log_probs - student_log_probs)
            grad = p - q
        elif beta == 1.0:
            r = student_log_probs - teacher_log_probs
            per_token = p * r
            grad = p * (r - (p * r).sum(axis=-1, keepdims=True))
        else:
            beta_array = mx.array(beta, dtype=mx.float32)
            mixture_log_probs = mx.logaddexp(
                student_log_probs + mx.log(1 - beta_array),
                teacher_log_probs + mx.log(beta_array),
            )
            per_token = (
                beta * _kl_divergence_log_target(mixture_log_probs, teacher_log_probs)
                + (1 - beta) * _kl_divergence_log_target(mixture_log_probs, student_log_probs)
            )
            r = student_log_probs - mixture_log_probs
            grad = (1 - beta) * p * (r - (p * r).sum(axis=-1, keepdims=True))
        value = (per_token.sum(axis=-1) * weights).sum()
        # The tempered student's entropy over the full vocabulary, summed over weighted positions (TRL's metric).
        entropy_sum = mx.zeros(())
        if entropy:
            full_log_probs = nn.log_softmax(full.astype(mx.float32) / temperature, axis=-1) if candidate_k else student_log_probs
            entropy_sum = (-(mx.exp(full_log_probs) * full_log_probs).sum(axis=-1) * (weights > 0)).sum()
        # In float16 this product can underflow, so _scale_grad applies it with the loss scale.
        if full.dtype != mx.float16:
            grad = grad * (weights.astype(mx.float32) / temperature)[..., None]
        grad = grad.astype(full.dtype)
        if candidate_k:
            grad = mx.put_along_axis(mx.zeros_like(full), ids, grad, axis = -1)
        return value, grad, entropy_sum

    return chunk_value_and_grad


def _scale_grad(grad, cotangent, weights, temperature):
    if grad.dtype != mx.float16:
        return grad * cotangent
    return (grad.astype(mx.float32) * (weights * cotangent / temperature)[..., None]).astype(mx.float16)


def _spans(chunk_size, sequence_length):
    step = chunk_size if _is_chunked(chunk_size, sequence_length) else sequence_length
    return [(start, min(start + step, sequence_length)) for start in range(0, sequence_length, step)]


@functools.lru_cache(maxsize = None)
def _chunked_jsd_sum(beta, temperature, chunk_size, candidate_k = None, entropy = False):
    """Analytic gradient: autodiff would keep every chunk's log-probs alive."""
    chunk_value_and_grad = _jsd_chunk_kernel(beta, temperature, candidate_k, entropy)

    @mx.custom_function
    def forward(student_logits, teacher_logits, weights):
        # (loss, d loss / d student_logits as _scale_grad takes it, entropy sum); the gradient stays lazy unless backward asks.
        total, spread, grads = mx.zeros((), dtype=mx.float32), mx.zeros((), dtype=mx.float32), []
        for start, end in _spans(chunk_size, student_logits.shape[1]):
            chunk = student_logits[:, start:end]
            if grads:
                # Serialise: independent chunks would otherwise all be live at once.
                chunk = mx.depends(chunk, [total, grads[-1]])
            value, grad, part = chunk_value_and_grad(chunk, teacher_logits[:, start:end], weights[:, start:end])
            total, spread = total + value, spread + part
            grads.append(grad)
        return total, (grads[0] if len(grads) == 1 else mx.concatenate(grads, axis=1)), spread

    @forward.vjp
    def backward(primals, cotangents, outputs):
        student_logits, teacher_logits, weights = primals
        return (
            _scale_grad(outputs[1], cotangents[0], weights, temperature).astype(student_logits.dtype),
            mx.zeros_like(teacher_logits),
            mx.zeros_like(weights),
        )

    return forward


HIDDEN_HEAD_ENV = "UNSLOTH_MLX_GKD_HIDDEN_HEAD"


class _HeadSpec(NamedTuple):
    path: str
    scale: object
    softcap: float
    quantization: tuple
    trainable: bool
    kept: object


def _gkd_head_spec(model):
    if os.environ.get(HIDDEN_HEAD_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    from . import utils

    try:
        if utils._config_get(getattr(model, "_config", None), "model_type") in ("lfm3_audio", "lfm3_omni"):
            return None
        if utils._get_text_backbone(model) is None and not utils._has_direct_hidden_stack(model):
            return None
        if utils._is_vlm_model(model) and not hasattr(model, "get_input_embeddings"):
            return None
        desc = utils.describe_output_head(model)
        if utils._cce_head_ineligibility(desc) is not None:
            return None
        scale, problem = utils._detect_head_transform(model, desc.status)
        softcap, softcap_problem = utils._detect_logit_softcap(model)
        if problem is not None or softcap_problem is not None:
            return None
        quantization = ()
        if desc.quantized:
            # Quantized heads take no gradient (as in the CCE scorer), so they must be frozen.
            if desc.module.trainable_parameters():
                return None
            quantization = tuple(sorted(dict(
                group_size = getattr(desc.module, "group_size", 64),
                bits = getattr(desc.module, "bits", 4),
                mode = getattr(desc.module, "mode", "affine"),
            ).items()))
        return _HeadSpec(
            path = desc.path,
            scale = None if scale is None else float(scale),
            softcap = float(softcap or 0.0),
            quantization = quantization,
            trainable = (not desc.quantized) and bool(utils._is_lm_head_trainable(model)),
            kept = utils._kept_head_rows(model, desc.module.weight.shape[0]),
        )
    except Exception:  # noqa: BLE001 - an unexpected layout keeps the logits route
        return None


def _full_width(values, inputs):
    if values.shape[1] != inputs["input_ids"].shape[1]:
        raise NotImplementedError("Unsloth: this vision model expands its image tokens inside its forward, which moves the "
                                  "completion. It is not supported for distillation on image prompts.")
    return values


def forward_logits(model, inputs):
    from . import utils

    if isinstance(inputs, Mapping):
        logits = _full_width(utils._vlm_forward_logits(model, inputs), inputs)
    elif utils._is_vlm_model(model):
        logits = utils._vlm_forward_logits(model, {"input_ids": inputs})
    else:
        logits = _model_logits(model(inputs))
    if isinstance(inputs, Mapping) or utils._is_vlm_model(model):
        # -inf would NaN the KL; -1e4 gives masked speech slots zero mass.
        logits = mx.where(logits == -mx.inf, -1e4, logits)
    return logits


def _head_inputs(model, spec, inputs):
    from . import utils

    if isinstance(inputs, Mapping):
        hidden = _full_width(utils._vlm_hidden_states(model, inputs), inputs)
    else:
        hidden = utils._forward_text_hidden_states(model, inputs)
    head = utils._resolve_module_path(model, spec.path)
    shape = hidden.shape
    hidden = utils._rotate_head_input(head, hidden.reshape((-1, shape[-1]))).reshape(shape)
    if spec.scale is not None:
        hidden = hidden * spec.scale
    weight = head.weight if spec.trainable else mx.stop_gradient(head.weight)
    if not spec.quantization:
        return hidden, utils._head_rows(spec.kept, weight)
    scales, biases = head.scales, head.get("biases")
    if biases is None and dict(spec.quantization)["mode"] == "affine":
        biases = mx.zeros_like(scales)
    arrays = utils._head_rows(spec.kept, weight, scales, biases)
    return hidden, tuple(a for a in arrays if a is not None)


def _project(rows, head, spec):
    if spec.quantization:
        weight, scales, *biases = head
        z = mx.quantized_matmul(rows, weight, scales, biases[0] if biases else None,
                                transpose = True, **dict(spec.quantization))
    else:
        z = rows @ head[0].T
    if not spec.softcap:
        return z, None
    t = mx.tanh(z / spec.softcap)
    return t * spec.softcap, t


def _project_back(grad, head, spec):
    if spec.quantization:
        weight, scales, *biases = head
        return mx.quantized_matmul(grad, weight, scales, biases[0] if biases else None,
                                   transpose = False, **dict(spec.quantization))
    return grad @ head[0]


@functools.lru_cache(maxsize = None)
def _hidden_chunked_jsd_sum(beta, temperature, chunk_size, student, teacher, candidate_k = None, entropy = False):
    chunk_value_and_grad = _jsd_chunk_kernel(beta, temperature, candidate_k, entropy)

    @mx.custom_function
    def forward(student_hidden, teacher_hidden, weights, student_head, teacher_head):
        total, spread, grads, weight_grad = mx.zeros((), dtype = mx.float32), mx.zeros((), dtype = mx.float32), [], None
        for start, end in _spans(chunk_size, student_hidden.shape[1]):
            rows = student_hidden[:, start:end]
            if grads:
                # Serialise: independent chunks would otherwise all be live at once.
                rows = mx.depends(rows, [total, grads[-1]] + ([weight_grad] if weight_grad is not None else []))
            student_logits, cap = _project(rows, student_head, student)
            teacher_logits, _ = _project(teacher_hidden[:, start:end], teacher_head, teacher)
            value, grad, part = chunk_value_and_grad(student_logits, teacher_logits, weights[:, start:end])
            spread = spread + part
            if cap is not None:
                grad = (grad.astype(mx.float32) * (1 - mx.square(cap.astype(mx.float32)))).astype(grad.dtype)
            grads.append(_project_back(grad, student_head, student))
            if student.trainable:
                if grad.dtype == mx.float16:
                    grad = grad.astype(mx.float32) * (weights[:, start:end] / temperature)[..., None]
                    rows = rows.astype(mx.float32)
                part = (grad.reshape((-1, grad.shape[-1])).T @ rows.reshape((-1, rows.shape[-1]))).astype(mx.float32)
                weight_grad = part if weight_grad is None else weight_grad + part
            total = total + value
        hidden_grad = grads[0] if len(grads) == 1 else mx.concatenate(grads, axis = 1)
        return total, hidden_grad, (mx.zeros((), dtype = mx.float32) if weight_grad is None else weight_grad), spread

    @forward.vjp
    def backward(primals, cotangents, outputs):
        student_hidden, teacher_hidden, weights, student_head, teacher_head = primals
        head_grads = [mx.zeros_like(a) for a in student_head]
        if student.trainable:
            head_grads[0] = (outputs[2] * cotangents[0]).astype(student_head[0].dtype)
        return (
            _scale_grad(outputs[1], cotangents[0], weights, temperature).astype(student_hidden.dtype),
            mx.zeros_like(teacher_hidden),
            mx.zeros_like(weights),
            tuple(head_grads),
            tuple(mx.zeros_like(a) for a in teacher_head),
        )

    return forward


def score_rows(model, spec, inputs):
    """(flattened rows, head arrays) ``row_scores`` turns into logits: head inputs, or the logits when spec is None."""
    rows, head = (forward_logits(model, inputs), ()) if spec is None else _head_inputs(model, spec, inputs)
    return rows.reshape(-1, rows.shape[-1]), head


def row_scores(rows, head, spec):
    return (rows if spec is None else _project(rows, head, spec)[0]).astype(mx.float32)


def scored_in_chunks(student, spec, chunks, score):
    """``score(logits, *rest)`` for each (positions, *rest) of ``chunks`` at those rows of ``student``, concatenated.
    One chunk's logits are alive at a time: the backward pass scores each chunk again."""
    trainable, sizes = spec is not None and spec.trainable, []

    @mx.custom_function
    def forward(rows, head):
        parts = []
        for positions, *rest in chunks:
            part = mx.depends(rows[positions], parts[-1]) if parts else rows[positions]
            parts.append(score(row_scores(part, head, spec), *rest))
        sizes[:] = [part.shape[0] for part in parts]
        return parts[0] if len(parts) == 1 else mx.concatenate(parts)

    @forward.vjp
    def backward(primals, cotangent, _outputs):
        rows, head = primals
        grads, start = [mx.zeros(rows.shape), *(mx.zeros(a.shape) for a in head if trainable)], 0
        for (positions, *rest), size in zip(chunks, sizes):
            inputs = [rows[positions], *(head if trainable else ())]
            inputs[0] = mx.depends(inputs[0], grads)
            _, found = mx.vjp(
                lambda part, *weights, rest = rest: score(row_scores(part, weights or head, spec), *rest),
                inputs, [cotangent[start:start + size]])
            grads = [grads[0].at[positions].add(found[0]), *(a + b for a, b in zip(grads[1:], found[1:]))]
            start += size
        return grads[0].astype(rows.dtype), tuple(
            grads[1 + i].astype(a.dtype) if trainable else mx.zeros_like(a) for i, a in enumerate(head))

    return forward(*student)


def chunks_of(positions, *aligned, chunk_size = DEFAULT_CHUNK_SIZE):
    """Host arrays of flattened positions and values aligned with them, cut into ``scored_in_chunks`` chunks."""
    step = chunk_size or max(len(positions), 1)
    return [tuple(mx.array(a[start:start + step]) for a in (positions, *aligned)) for start in range(0, len(positions), step)]


def generalized_jsd_loss(
    student_logits,
    teacher_logits,
    labels = None,
    beta = 0.5,
    temperature = 1.0,
    chunk_size = DEFAULT_CHUNK_SIZE,
    candidate_k = None,
):
    if labels is None:
        mask = mx.ones(student_logits.shape[:2])
    else:
        mask = (labels != -100)
    weights = mask.astype(mx.float32) / mx.maximum(mask.sum(), 1)
    if student_logits.shape[-1] != teacher_logits.shape[-1]:
        raise ValueError("Unsloth: student and teacher logit widths differ.")
    candidate_k = _candidate_k(candidate_k, teacher_logits.shape[-1])
    loss_sum = _chunked_jsd_sum(float(beta), float(temperature), int(chunk_size or 0), candidate_k)
    return loss_sum(student_logits, teacher_logits, weights)[0]


def _candidate_k(candidate_k, vocab_size):
    if candidate_k is None:
        return None
    if isinstance(candidate_k, bool) or not float(candidate_k).is_integer() or int(candidate_k) < 1:
        raise ValueError(f"Unsloth: gkd_candidate_k must be a positive integer or None, got {candidate_k!r}.")
    count = int(candidate_k)
    return count if count < vocab_size else None


def _is_chunked(chunk_size, sequence_length):
    return chunk_size is not None and 0 < chunk_size < sequence_length


SKIP_TOKENIZER_CHECK = "UNSLOTH_DISTILLATION_SKIP_TOKENIZER_CHECK"


def assert_tokenizers_compatible(student_tokenizer, teacher_tokenizer,
                                 student_vocab_size = None, teacher_vocab_size = None):
    """As CUDA Unsloth: raise on mismatched logit widths or vocabulary ids, and on mismatched encodings when there is no vocabulary to compare; other differences warn."""
    import warnings

    if (student_vocab_size is not None and teacher_vocab_size is not None
            and student_vocab_size != teacher_vocab_size):
        raise ValueError(
            "Unsloth: GKD needs the teacher and student to share a tokenizer, but "
            f"their logit widths differ (student {student_vocab_size}, teacher "
            f"{teacher_vocab_size}). Cross-family distillation would need token "
            "remapping, which is not implemented. Pick a teacher from the "
            "student's family (e.g. Qwen2.5-3B for a Qwen2.5/Qwen3 student)."
        )
    if os.environ.get(SKIP_TOKENIZER_CHECK, "0").strip().lower() in ("1", "true", "yes", "on"):
        return True
    if student_tokenizer is None or teacher_tokenizer is None:
        warnings.warn(
            "Unsloth: GKD could not compare the student and teacher tokenizers "
            "(no tokenizer given); only the logit widths were checked. Token ids "
            "must mean the same thing to both models.",
            UserWarning,
            stacklevel = 2,
        )
        return True

    compared = _assert_vocab_mappings_match(student_tokenizer, teacher_tokenizer)
    notes = list(compared or ())
    for role in ("bos", "eos", "pad"):
        student_id = getattr(student_tokenizer, f"{role}_token_id", None)
        teacher_id = getattr(teacher_tokenizer, f"{role}_token_id", None)
        if student_id is not None and teacher_id is not None and student_id != teacher_id:
            notes.append(f"{role}_token_id student {student_id} vs teacher {teacher_id}")
    for probe in TOKENIZER_PROBES:
        if list(student_tokenizer.encode(probe)) != list(teacher_tokenizer.encode(probe)):
            if compared is None:
                raise ValueError(
                    f"Unsloth: GKD needs the teacher and student to share a tokenizer, but {probe!r} encodes differently. "
                    f"Set {SKIP_TOKENIZER_CHECK}=1 to skip this check.")
            notes.append(f"{probe!r} encodes differently")
            break
    if notes:
        warnings.warn(
            "Unsloth: the distillation teacher's tokenizer shares the student's vocabulary but differs in "
            f"{'; '.join(notes)}. Each token id still means the same token to both models.",
            UserWarning,
            stacklevel = 2,
        )
    return True


def _assert_vocab_mappings_match(student_tokenizer, teacher_tokenizer):
    try:
        student_vocab = student_tokenizer.get_vocab()
        teacher_vocab = teacher_tokenizer.get_vocab()
    except Exception:  # noqa: BLE001
        return None
    pad = getattr(student_tokenizer, "pad_token", None)
    ignore = {pad} if isinstance(pad, str) and pad not in teacher_vocab else set()
    differing = sorted(
        token for token in (student_vocab.keys() | teacher_vocab.keys()) - ignore
        if student_vocab.get(token) != teacher_vocab.get(token)
    )
    if differing:
        raise ValueError(
            "Unsloth: GKD needs the teacher and student to share a tokenizer, but "
            f"{len(differing)} tokens map to different ids (e.g. {differing[:5]!r}). "
            "The divergence compares every vocabulary column, so the student "
            f"would be trained toward the teacher's probability for other tokens. Set {SKIP_TOKENIZER_CHECK}=1 to skip "
            "this check."
        )
    added = [getattr(tokenizer, "added_tokens_decoder", None) for tokenizer in (student_tokenizer, teacher_tokenizer)]
    added = [found if isinstance(found, dict) else {} for found in added]
    shown = lambda token: getattr(token, "content", token)  # noqa: E731
    differ = sorted(i for i in added[0].keys() | added[1].keys()
                    if shown(added[0].get(i)) != shown(added[1].get(i)) and shown(added[0].get(i)) not in ignore)
    return [f"added tokens at ids {differ[:5]}"] if differ else []


def _backend(tokenizer):
    return getattr(tokenizer, "backend_tokenizer", None)


def backend_encoded(tokenizer, text):
    """The whole encoding: the fast tokenizer keeps its last call's truncation and padding, so both are cleared."""
    backend = _backend(tokenizer)
    backend.no_truncation()
    backend.no_padding()
    return backend.encode(text, add_special_tokens = False)


def _byte_level(backend):
    return "ByteLevel" in repr(backend.pre_tokenizer) or "ByteLevel" in repr(backend.decoder)


def supports_byte_offsets(tokenizer):
    backend = _backend(tokenizer)
    if backend is None:
        return False
    if _byte_level(backend):
        return True
    model = backend.model
    return type(model).__name__ == "BPE" and bool(getattr(model, "byte_fallback", False)) \
        and "Strip" not in repr(backend.decoder)


def _piece_bytes(piece, byte_level):
    if piece is None:
        return 0
    if byte_level:
        return len(piece)
    if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
        return 1
    return len(piece.replace("\u2581", " ").encode("utf-8"))


@functools.lru_cache(maxsize = 1)
def _byte_level_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _normalize_byte_offsets(offsets, tokens, text_bytes, byte_level):
    # Port of TRL's normalization: split spans several pieces share, then trim a byte-level piece's leading space.
    offsets, i = list(offsets), 0
    while i < len(offsets):
        j = i + 1
        while j < len(offsets) and offsets[j] == offsets[i]:
            j += 1
        if j - i > 1:
            start, end = offsets[i]
            lengths = [_piece_bytes(t, byte_level) for t in tokens[i:j]]
            if sum(lengths) == end - start:
                for k, length in enumerate(lengths, start = i):
                    offsets[k] = (start, start + length)
                    start += length
        i = j
    decoder, out, cursor = _byte_level_decoder(), [], 0
    for idx, (start, end) in enumerate(offsets):
        if start == end:
            out.append((cursor, cursor))
            continue
        piece_len = None
        if byte_level and all(ch in decoder for ch in tokens[idx]):
            piece = [decoder[ch] for ch in tokens[idx]]
            if piece and piece[0] == ord(" ") and text_bytes[start:start + 1] != b" ":
                piece = piece[1:]
            piece_len = len(piece)
        following = offsets[idx + 1][0] if idx + 1 < len(offsets) else None
        if piece_len is not None and (start < cursor or (following is not None and following < end)
                                      or piece_len == end - start):
            if max(start, cursor) + piece_len <= end:
                start = max(start, cursor)
                end = start + piece_len
        if start < cursor or end < start:
            raise ValueError("Unsloth: the tokenizer produced overlapping byte offsets that could not be normalized.")
        out.append((start, end))
        cursor = end
    return out


def encode_with_byte_offsets(tokenizer, text):
    enc = backend_encoded(tokenizer, text)
    table = [0]
    for ch in text:
        table.append(table[-1] + len(ch.encode("utf-8")))
    offsets = [(table[start], table[end]) for start, end in enc.offsets]
    return enc.ids, _normalize_byte_offsets(offsets, enc.tokens, text.encode("utf-8"), _byte_level(_backend(tokenizer)))


def chatml_row(tokenizer, messages, max_length = None, prompt_text = None, template_kwargs = None):
    render = functools.partial(tokenizer.apply_chat_template, add_generation_prompt = False,
                               tokenize = False, **(template_kwargs or {}))
    if prompt_text is None:
        prompt_text = render(messages[:-1], add_generation_prompt = True)
    text, end = _split_rendered_chat(render, prompt_text, messages[:-1], messages[-1:])
    prompt_text = text[:end]
    if supports_byte_offsets(tokenizer):
        ids, offsets = encode_with_byte_offsets(tokenizer, text)
        bound = len(prompt_text.encode("utf-8"))
        cut = next((i for i, (start, _) in enumerate(offsets) if start >= bound), len(ids))
    else:
        ids = list(tokenizer.encode(text, add_special_tokens = False))
        cut = len(tokenizer.encode(prompt_text, add_special_tokens = False))
    if max_length is not None and len(ids) > max_length:
        cut, ids = max(0, cut - (len(ids) - max_length)), ids[-max_length:]
    return [int(t) for t in ids], cut


def estimate_distillation_peak_bytes(batch_size, sequence_length, vocab_size,
                                     resident_bytes, chunked = True,
                                     bytes_per_element = 4):
    logit_buffer = batch_size * sequence_length * vocab_size * bytes_per_element
    multiplier = CHUNKED_ACTIVATION_MULTIPLIER if chunked else NAIVE_ACTIVATION_MULTIPLIER
    return int(resident_bytes + multiplier * logit_buffer)


def largest_tokens_that_fit(vocab_size, resident_bytes, budget_bytes,
                            chunked = True, bytes_per_element = 4):
    multiplier = CHUNKED_ACTIVATION_MULTIPLIER if chunked else NAIVE_ACTIVATION_MULTIPLIER
    headroom = budget_bytes - resident_bytes
    if headroom <= 0:
        return 0
    return int(headroom / (multiplier * vocab_size * bytes_per_element))


def preflight_memory(batch_size, sequence_length, vocab_size, resident_bytes,
                     system_bytes, chunked = True, bytes_per_element = 4,
                     skip = False):
    """Raise before the first step if this configuration cannot fit; `skip` downgrades the refusal to a warning since the estimate is conservative."""
    budget = int(system_bytes * MEMORY_SAFETY_FRACTION)
    estimate = estimate_distillation_peak_bytes(
        batch_size, sequence_length, vocab_size, resident_bytes,
        chunked = chunked, bytes_per_element = bytes_per_element,
    )
    if estimate <= budget:
        return estimate

    gb = 1024 ** 3
    if skip:
        import warnings
        warnings.warn(
            "Unsloth: gkd_skip_memory_preflight=True, proceeding with a GKD "
            f"configuration estimated at {estimate / gb:.2f} GB against a "
            f"{budget / gb:.2f} GB usable budget "
            f"({system_bytes / gb:.2f} GB system). If this does not fit, the "
            "process will NOT raise a recoverable error -- it aborts with "
            "'[METAL] Command buffer execution failed: Impacting Interactivity' "
            "and leaves the GPU context wedged for subsequent runs.",
            UserWarning,
            stacklevel = 2,
        )
        return estimate

    max_tokens = largest_tokens_that_fit(
        vocab_size, resident_bytes, budget,
        chunked = chunked, bytes_per_element = bytes_per_element,
    )
    raise ValueError(
        "Unsloth: this GKD configuration does not fit in memory.\n"
        f"  requested      : batch_size={batch_size} x seq_len={sequence_length} "
        f"= {batch_size * sequence_length} tokens\n"
        f"  estimated peak : {estimate / gb:.2f} GB"
        f"{'' if chunked else ' (unchunked loss)'}\n"
        f"  system memory  : {system_bytes / gb:.2f} GB "
        f"(usable budget {budget / gb:.2f} GB at "
        f"{int(MEMORY_SAFETY_FRACTION * 100)}%)\n"
        f"  largest that fits at vocab {vocab_size}: "
        f"{max_tokens} tokens (e.g. batch_size=1 x seq_len={max_tokens})\n"
        "Reduce per_device_train_batch_size or max_seq_length, or use a smaller "
        "teacher, or set gkd_skip_memory_preflight=True. Proceeding would abort "
        "the process with a Metal command-buffer failure rather than a "
        "recoverable error."
    )


def gkd_stop_ids(tokenizer, model = None):
    from .generate import _eos_stop_tokens
    from .grpo import _eos_ids
    from .utils import _config_get

    eos_id = getattr(tokenizer, "eos_token_id", None)
    ids = {token for token, in _eos_stop_tokens(tokenizer)}
    for config in (getattr(model, "config", None), getattr(model, "_config", None)):
        ids.update(_eos_ids(_config_get(config, "eos_token_id")))
    # Only as the checkpoint declares it: class defaults add EOS ids of their own.
    ids.update(_eos_ids(_config_get(_config_get(getattr(model, "_config", None), "text_config"), "eos_token_id")))
    criteria = getattr(getattr(tokenizer, "tokenizer", tokenizer), "stopping_criteria", None)
    ids.update(_eos_ids(getattr(criteria, "eos_token_ids", None)))
    primary = () if eos_id is None else (int(eos_id),)
    return (*primary, *sorted(ids - {None, *primary}))


def validate_gkd_config(gkd_beta, gkd_temperature, gkd_lmbda):
    if not (0.0 <= gkd_beta <= 1.0):
        raise ValueError(
            f"Unsloth: gkd_beta must be in [0, 1], got {gkd_beta}. 0 is forward KL "
            "(classic KD), 1 is reverse KL, 0.5 is symmetric JSD."
        )
    if not (0.0 < gkd_temperature < float("inf")):
        raise ValueError(
            f"Unsloth: gkd_temperature must be finite and > 0, got {gkd_temperature}."
        )
    if not (0.0 <= gkd_lmbda <= 1.0):
        raise ValueError(
            f"Unsloth: gkd_lmbda must be in [0, 1], got {gkd_lmbda}. It is the chance a step trains on the "
            "student's own completions instead of the dataset's."
        )
    return True


class GKDSpec(NamedTuple):
    beta: float
    loss_temperature: float
    lmbda: float
    sampling: object
    candidate_k: int | None = None
    chunk_size: int = DEFAULT_CHUNK_SIZE
    skip_memory_preflight: bool = False
    max_seq_length: int = 512
    seed: int = 0
    seq_kd: bool = False
    report_entropy: bool = False


def gkd_spec(args):
    if isinstance(args, GKDSpec):
        return args
    from .grpo import GRPOSampling

    temperature = float(getattr(args, "gkd_temperature", 1.0))
    max_new_tokens = getattr(args, "gkd_max_new_tokens", 128)
    valid = not isinstance(max_new_tokens, bool) and isinstance(max_new_tokens, int) and max_new_tokens >= 1
    if not valid and float(getattr(args, "gkd_lmbda", 0.0)) > 0:
        raise ValueError(f"Unsloth: gkd_max_new_tokens must be a positive integer, got {max_new_tokens}.")
    validate_gkd_config(float(getattr(args, "gkd_beta", 0.5)), temperature, float(getattr(args, "gkd_lmbda", 0.0)))
    return GKDSpec(
        beta=float(getattr(args, "gkd_beta", 0.5)), loss_temperature=temperature,
        lmbda=float(getattr(args, "gkd_lmbda", 0.0)),
        sampling=GRPOSampling(max_tokens=max_new_tokens if valid else 1, temperature=temperature),
        candidate_k=getattr(args, "gkd_candidate_k", None),
        chunk_size=max(0, int(getattr(args, "gkd_chunk_size", DEFAULT_CHUNK_SIZE))),
        skip_memory_preflight=bool(getattr(args, "gkd_skip_memory_preflight", False)),
        max_seq_length=int(getattr(args, "max_seq_length", 512)), seed=int(getattr(args, "seed", 0) or 0),
    )


def _last_supervised_start(labels, start, end):
    position = end
    while position > start and labels[position - 1] == -100:
        position -= 1
    if position == start:
        return None
    while position > start and labels[position - 1] != -100:
        position -= 1
    return position


class RowNotes:

    def __init__(self):
        self._notes, self._keys = {}, itertools.count(1)  # next() is atomic: prefetch and evaluation both stage rows

    def put(self, note, once = False, unanswered = False, *, negative = False):
        key = next(self._keys)
        key = -101 - key if negative else key
        self._notes[key] = (note, once, unanswered)
        return key

    def drop(self, labels):
        return [note for note, _ in self._pop(labels)]

    def _pop(self, labels):
        keys = [int(row[(row != -100).argmax()]) for row in map(np.asarray, labels)]
        held = [self._notes.get(key, (None, False, False)) for key in keys]
        for key, (_, once, _) in zip(keys, held):
            if once:
                self._notes.pop(key, None)
        return [(note, unanswered) for note, _, unanswered in held]

    def take(self, batch, marker = -100):
        ids, _, labels = (np.array(a) for a in batch[:3])
        notes, unanswered = zip(*self._pop(labels))
        tokens = np.where(np.array(unanswered)[:, None], marker, ids)
        return list(notes), (*batch[:2], mx.array(np.where(labels == -100, -100, tokens).astype(np.int32)))


def teacher_context(teacher_model, teacher_policy):
    @contextmanager
    def teacher_of(model):
        if teacher_policy is None:
            yield teacher_model
            return
        with teacher_policy.activate(model) as teacher:
            training = [m for m in teacher.modules() if m.training]
            try:
                for module in training:
                    module._set_training_mode(False)
                yield teacher
            finally:
                for module in training:
                    module._set_training_mode(True)

    return teacher_of


def make_gkd_on_policy_sampler(model, tokenizer, args, rollout_context = nullcontext, teacher_of = None,
                               vllm_params = None, tools = None, vision = None):
    from . import generate as generate_module
    from .generate import GenerationDefaults, GenerationRequest, SamplingParams
    from .grpo import _derived_seed, _rollout_sampling

    spec = gkd_spec(args)
    lmbda, sampling, max_seq_length, seed = spec.lmbda, spec.sampling, spec.max_seq_length, spec.seed
    max_new_tokens = sampling.max_tokens
    eos_id = int(tokenizer.eos_token_id)
    stop_ids = gkd_stop_ids(tokenizer, model)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    fill_id = eos_id if pad_id is None else int(pad_id)
    if vision is not None:
        sampling = dataclasses.replace(sampling, suppressed = tuple(vision.unsampled()))

    def complete(prompts, visit, writer, images = None, budgets = None, turn = 0):
        if not prompts:
            return {}
        requests = [
            GenerationRequest(
                prompt_token_ids = prompt, max_tokens = min(
                    max_new_tokens, max_seq_length - len(prompt), max_new_tokens if budgets is None else budgets[row]),
                sampling = SamplingParams(temperature = 1.0, seed = _derived_seed(seed, visit, row, *([turn] if turn else []))),
                logits_processors = _rollout_sampling(sampling, prompt)[0],
                vision_inputs = images[row].inputs if images else None,
            )
            for row, prompt in prompts.items()
        ]
        if writer is None:
            from vllm import SamplingParams as VLLMSamplingParams

            from .vllm_utils import generate_with_live_adapter

            extra = dict(vllm_params)
            eos = () if extra.get("ignore_eos") else stop_ids
            stops = list(dict.fromkeys([*eos, *(extra.pop("stop_token_ids", None) or ())]))
            cap = extra.pop("max_tokens", None)
            params = [VLLMSamplingParams(**{"seed": request.sampling.seed, **extra}, stop_token_ids=stops, max_tokens=(
                request.max_tokens if cap is None else min(cap, max_seq_length - len(request.prompt_token_ids))))
                for request in requests]
            with rollout_context():  # an in-process engine runs its MLX layers on this thread
                return dict(zip(prompts, generate_with_live_adapter(model, [r.prompt_token_ids for r in requests], params)))
        with rollout_context(), writer() as writing_model:
            from .utils import _is_vlm_model

            reader = vision.processor if vision is not None and _is_vlm_model(writing_model) else tokenizer
            stops = stop_ids
            if writing_model is not model or spec.seq_kd:
                own = gkd_stop_ids(getattr(writing_model, "_tokenizer", None), writing_model)
                stops = tuple(dict.fromkeys((*stop_ids, *own)))
            results = generate_module.generate_batch(writing_model, reader, requests, defaults=GenerationDefaults(
                stop_token_ids=stops, token_ids_only=True, completion_batch_size=len(requests),
                logits_warp=_rollout_sampling(sampling, ())[1],
                prefill_batch_size=min(len(requests), GenerationDefaults.prefill_batch_size),  # mlx-vlm needs prefill <= completion batch
            ))
        return {row: list(result.token_ids) + ([] if result.finish_reason != "stop" else [
            eos_id if result.stop_token_id is None else result.stop_token_id]) for row, result in zip(prompts, results)}

    def student_writes(visit):
        return np.random.default_rng([seed, int(visit), 0x6B6B64]).random() < lmbda

    teacher_writes = spec.seq_kd and teacher_of is not None

    def sample(batch, visit, images = None):
        if student_writes(visit):
            writer = (lambda: nullcontext(model)) if vllm_params is None else None
        elif teacher_writes:
            writer = lambda: teacher_of(model)  # noqa: E731
        else:
            return batch, False
        ids, lengths, labels = batch
        ids, lengths = np.array(ids), np.array(lengths)
        labels = None if labels is None else np.array(labels)
        prompts = []
        for row in range(ids.shape[0]):
            offset, length = int(lengths[row, 0]), int(lengths[row, 1])
            if length == 0:
                prompts.append(None)
                continue
            if labels is None:
                boundary = offset if 0 < offset < length else None
            else:
                boundary = _last_supervised_start(labels[row], max(offset, 1), length)
                if boundary == 1 and labels[row, 0] != -100:
                    boundary = None  # supervised from its first token: there is no prompt
            if boundary is None:
                raise ValueError(
                    "Unsloth: GKD's sampled completions (lmbda > 0 or seq_kd) come from each row's prompt, but a "
                    "row has no prompt before its supervised tokens. Use a prompt/completion or conversational "
                    "dataset trained on completions only."
                )
            prompts.append(ids[row, :boundary].tolist())
        live = {row: prompt for row, prompt in enumerate(prompts) if prompt is not None and len(prompt) < max_seq_length}
        completions, trained = complete(live, visit, writer, images), {}
        if tools is not None:
            completions, trained = tools.run(
                live, completions, lambda asked, budgets, turn: complete(asked, visit, writer, images, budgets, turn),
                max_seq_length, images)
        rows = [
            [] if prompt is None else prompt + completions.get(row, [])
            for row, prompt in enumerate(prompts)
        ]
        width = max(2, max(len(row) for row in rows))
        new_ids = np.full((len(rows), width), fill_id, dtype=np.int32)
        new_labels = np.full((len(rows), width), -100, dtype=np.int32)
        new_lengths = np.zeros((len(rows), 2), dtype=np.int32)
        for row, (tokens, prompt) in enumerate(zip(rows, prompts)):
            new_ids[row, :len(tokens)] = tokens
            new_lengths[row, 1] = len(tokens)
            if prompt is not None:  # TRL supervises the completion through its first EOS
                new_labels[row, len(prompt):len(tokens)] = tokens[len(prompt):]
                if row in trained:
                    new_labels[row, len(prompt):len(tokens)][np.array(trained[row]) == 0] = -100
        if not (new_labels != -100).any():
            return batch, False
        return (mx.array(new_ids), mx.array(new_lengths), mx.array(new_labels)), True

    sample.writes = lambda visit: teacher_writes or student_writes(visit)
    return sample


def _fetch(session, url, payload, login, seconds):
    import io
    from urllib.error import HTTPError

    reply = session.request("GET" if payload is None else "POST", url, json = payload, auth = login, timeout = seconds)
    if reply.status_code >= 400:
        raise HTTPError(url, reply.status_code, reply.reason, reply.headers, io.BytesIO(reply.content))
    return reply.content


class _DaemonPool(ThreadPoolExecutor):
    """The event loop's pool for name lookups; Python waits at exit for the threads of any other."""

    def submit(self, call, *args):
        done = Future()
        done.set_running_or_notify_cancel()

        def run():
            try:
                done.set_result(call(*args))
            except BaseException as error:
                done.set_exception(error)

        threading.Thread(target = run, daemon = True).start()
        return done


@functools.lru_cache(maxsize = 1)
def _request_loop():
    import asyncio

    loop = asyncio.new_event_loop()
    loop.set_default_executor(_DaemonPool(1))
    threading.Thread(target = loop.run_forever, daemon = True).start()
    return loop


def _fetch_within(cookies, url, payload, login, seconds):
    import asyncio
    import io
    from urllib.error import HTTPError

    import aiohttp

    async def exchange():
        async with aiohttp.ClientSession(timeout = aiohttp.ClientTimeout(total = seconds), cookie_jar = cookies) as session:
            auth = login and aiohttp.BasicAuth(*login)
            async with session.request("GET" if payload is None else "POST", url, json = payload, auth = auth) as reply:
                body = await reply.read()
                if reply.status >= 400:
                    raise HTTPError(url, reply.status, reply.reason, reply.headers, io.BytesIO(body))
                return body

    try:
        return asyncio.run_coroutine_threadsafe(exchange(), _request_loop()).result()
    except asyncio.TimeoutError:
        raise TimeoutError(f"no complete reply within {seconds}s") from None
    except aiohttp.ClientError as error:
        raise OSError(f"{type(error).__name__}: {error}") from error


_URL_LOGIN = re.compile("(?<=://)[^/?#]*@")


class TeacherServer:
    """TRL's ``VLLMClient.get_sequence_logprobs`` over HTTP: a vLLM teacher server scores token sequences through
    ``/v1/completions`` with ``prompt_logprobs``."""

    def __init__(self, base_url, connection_timeout = 60.0, request_timeout = 600.0, attempts = 6, health = True,
                 total_timeout = False):
        import time
        from urllib.parse import unquote, urlparse

        import requests

        # an error may repeat the URL, so the URL's login is sent apart from it
        parsed, login = urlparse(_URL_LOGIN.sub("", base_url)), _URL_LOGIN.search(base_url)
        self.base_url = f"{parsed.scheme or 'http'}://{parsed.netloc}{parsed.path}".rstrip("/")
        self.login = login and tuple(unquote(part) for part in login[0][:-1].partition(":")[::2])
        self.request_timeout, self.attempts = request_timeout, 1
        if total_timeout:
            import aiohttp
            self.fetch = functools.partial(_fetch_within, aiohttp.CookieJar(loop = _request_loop()))
        else:
            self.fetch = functools.partial(_fetch, requests.Session())
        deadline = time.monotonic() + connection_timeout
        while health:  # without it, /v1/models and its retries are the readiness wait, as TRL's async worker
            try:
                self.fetch(self.base_url + "/health", None, self.login, connection_timeout)
                break
            except OSError as error:
                if time.monotonic() >= deadline:
                    raise ConnectionError(f"Unsloth: the teacher server at {self.base_url} is not up: {error}") from error
                time.sleep(2.0)
        self.attempts = attempts
        card = self._request("/v1/models")["data"][0]
        self.model, self.max_model_len = card["id"], card.get("max_model_len")

    def _request(self, path, payload = None, stop = None):
        import json
        import time
        from urllib.error import HTTPError

        for attempt in range(self.attempts):
            try:
                body = self.fetch(self.base_url + path, payload, self.login, self.request_timeout)
                return json.loads(body) if body else {}
            except OSError as error:  # TRL's retry: transport errors and 5xx back off, 4xx raise
                if attempt >= self.attempts - 1 or (isinstance(error, HTTPError) and 400 <= error.code < 500):
                    if isinstance(error, HTTPError):  # vLLM's reason, as TRL's client reports it
                        try:
                            error.msg = f"{error.msg}: {error.read().decode(errors = 'replace')[:2000]}"
                        except Exception:
                            pass
                    raise
                delay = min(2 ** min(attempt, 4), 16)
                if stop is None:
                    time.sleep(delay)
                elif stop.wait(delay):  # another request failed: no further attempt
                    raise

    def sequence_logprobs(self, sequences, prompt_lengths, top_k, temperature):
        """Per sequence, per token from its prompt length: (top-k logprobs by rank, padded with -inf; their ids;
        the logprob of the token itself, -inf when the server left it out)."""
        import math

        choices = self._request("/v1/completions", {
            "model": self.model, "prompt": [list(map(int, s)) for s in sequences], "max_tokens": 1,
            "temperature": temperature, "prompt_logprobs": top_k,
        })["choices"]
        rows = []
        for choice, sequence, start in zip(choices, sequences, prompt_lengths, strict = True):
            values, ids, actual = [], [], []
            for position in range(start, len(choice["prompt_logprobs"])):
                scored = choice["prompt_logprobs"][position] or {}
                ranked = sorted(scored.items(), key = lambda item: item[1]["rank"])[:top_k]
                lp = [-math.inf if math.isnan(v["logprob"]) else v["logprob"] for _, v in ranked]
                values.append(lp + [-math.inf] * (top_k - len(lp)))
                ids.append([int(t) for t, _ in ranked] + [0] * (top_k - len(ranked)))
                own = scored.get(str(int(sequence[position])))
                actual.append(-math.inf if own is None or math.isnan(own["logprob"]) else own["logprob"])
            rows.append((values, ids, actual))
        return rows

    def ranked_logprobs(self, sequence, start, top_k, temperature, stop = None):
        """TRL AsyncDistillation's scoring of one sequence: per token from ``start``, every (id, logprob) the server
        reports (its top-k and the token itself), by rank, NaN dropped; retries end once ``stop`` is set."""
        import math

        if self.max_model_len is not None and len(sequence) >= self.max_model_len:
            raise ValueError(
                f"Unsloth: the teacher at {self.base_url} has max_model_len={self.max_model_len}, too short to score a "
                f"{len(sequence)}-token sequence (scoring needs one position past it). Serve every teacher with a "
                "--max-model-len larger than the student's max_seq_length."
            )
        scored = self._request("/v1/completions", {
            "model": self.model, "prompt": [int(t) for t in sequence], "max_tokens": 1,
            "temperature": temperature, "prompt_logprobs": top_k,
        }, stop)["choices"][0]["prompt_logprobs"]
        return [
            [(int(t), v["logprob"]) for t, v in sorted((scored[p] or {}).items(), key = lambda item: item[1]["rank"])
             if not math.isnan(v["logprob"])]
            for p in range(start, len(scored))
        ]


def _with_tail(log_probs, valid):
    # TRL's tail bucket: the mass outside the support, log(1 - sum p), as one more entry.
    total = mx.minimum(mx.logsumexp(mx.where(valid, log_probs, -mx.inf), axis = -1, keepdims = True), -1e-7)
    return mx.concatenate([log_probs, mx.log(-mx.expm1(total))], axis = -1), \
        mx.concatenate([valid, mx.ones(valid.shape[:-1] + (1,), dtype = mx.bool_)], axis = -1)


def _renormalized(log_probs, valid):
    return log_probs - mx.logsumexp(mx.where(valid, log_probs, -mx.inf), axis = -1, keepdims = True)


def _support_divergence(student, teacher, beta, valid):
    s, t = mx.where(valid, student, 0.0), mx.where(valid, teacher, 0.0)
    ps, pt = mx.where(valid, mx.exp(s), 0.0), mx.where(valid, mx.exp(t), 0.0)
    if beta == 0:
        return pt * (t - s)
    if beta == 1:
        return ps * (s - t)
    mixture = mx.where(valid, mx.log(mx.maximum((1 - beta) * ps + beta * pt, 1.1754944e-38)), 0.0)
    return beta * pt * (t - mixture) + (1 - beta) * ps * (s - mixture)


def _support_scores(beta, temperature, add_tail, entropies = False):
    def score(logits, support, teacher, valid):
        logs = nn.log_softmax(logits / temperature, axis = -1)
        valid = valid & (support < logs.shape[-1])  # a wider teacher's padded rows
        student = mx.where(valid, mx.take_along_axis(logs, mx.where(valid, support, 0), axis = -1), -mx.inf)
        teacher = mx.where(valid, teacher, -mx.inf)
        if add_tail:
            (student, full), (teacher, _) = _with_tail(student, valid), _with_tail(teacher, valid)
        else:
            student, teacher, full = _renormalized(student, valid), _renormalized(teacher, valid), valid
        divergence = _support_divergence(student, teacher, beta, full).sum(axis = -1)
        if not entropies:
            return divergence
        logs, kept = mx.stop_gradient(logs), mx.where(full, teacher, 0.0)
        return mx.stack([divergence, -(mx.exp(logs) * logs).sum(axis = -1),
                         mx.nan_to_num(-mx.where(full, mx.exp(kept) * kept, 0.0).sum(axis = -1))], axis = -1)

    return score


def build_server_distillation_loss_fn(server, spec, top_k, add_tail, student_spec = None):
    """Score the teacher support and sampled token, optionally with a tail bucket."""
    beta, temperature = float(spec.beta), float(spec.loss_temperature)
    width, score = top_k if beta == 0 else 1, _support_scores(beta, temperature, add_tail)

    def loss_fn(model, batch, lengths, labels=None):
        ids, spans = np.array(batch), np.array(lengths)
        targets = np.array(labels) if labels is not None else None
        rows, steps = ids.shape[0], ids.shape[1] - 1
        mask = np.zeros((rows, steps), dtype = bool)
        lps = np.zeros((rows, steps, width), dtype = np.float32)
        top = np.zeros((rows, steps, width), dtype = np.int32)
        own = np.zeros((rows, steps), dtype = np.float32)
        requests = []
        for row in range(rows):
            end = int(spans[row, 1])
            supervised = np.nonzero(targets[row, :end] != -100)[0] if targets is not None else np.arange(int(spans[row, 0]), end)
            if end and len(supervised):
                requests.append((row, ids[row, :end].tolist(), int(supervised[0])))
        if requests:
            scored = server.sequence_logprobs([r[1] for r in requests], [r[2] for r in requests], width, temperature)
            for (row, sequence, start), (values, tokens, actual) in zip(requests, scored):
                if len(values) != len(sequence) - start:
                    raise ValueError("Unsloth: the teacher server returned the wrong number of completion logprobs.")
                for offset in range(len(values)):
                    position = start + offset
                    if targets is not None and targets[row, position] == -100:
                        continue
                    mask[row, position - 1] = True
                    lps[row, position - 1], top[row, position - 1], own[row, position - 1] = values[offset], tokens[offset], actual[offset]
        if beta > 0 and not np.isfinite(own[mask]).all():
            raise ValueError("Unsloth: the teacher server is missing actual-token logprobs for the reverse-KL term.")
        if beta < 1 and not np.isfinite(lps[mask][..., 0]).all():
            raise ValueError("Unsloth: the teacher server is missing top-1 logprobs for the forward-KL term.")
        positions = np.flatnonzero(mask)
        if not positions.size:
            return mx.zeros(()), mx.array(0)
        top, lps, own, sampled = (a.reshape(rows * steps, -1)[positions] for a in (top, lps, own, ids[:, 1:]))
        if beta == 0:
            support, teacher = top, lps
        else:
            support, teacher = (sampled, own) if beta == 1 else (np.hstack([top, sampled]), np.hstack([lps, own]))
        valid = np.isfinite(teacher)
        if 0 < beta < 1:
            valid[:, 1] = sampled[:, 0] != top[:, 0]
        chunks = chunks_of(positions, support, np.where(valid, teacher, 0.0), valid, chunk_size = spec.chunk_size)
        losses = scored_in_chunks(score_rows(model, student_spec, batch[:, :-1]), student_spec, chunks, score)
        return losses.sum() / positions.size, mx.array(positions.size)

    loss_fn._unsloth_micro_batch_mean = True  # TRL weighs each micro-batch's mean equally
    loss_fn._unsloth_supervised_tokens = lambda batch: (batch[2][:, 1:] != -100).sum()
    loss_fn._unsloth_gkd = True
    loss_fn._unsloth_gkd_hidden_route = student_spec is not None
    return loss_fn


class SubBatches(list):
    """One micro-batch split into parts that each get their own gradient call, accumulated by token count."""


class AsyncTeacherScores(NamedTuple):
    """Teacher support per position t (predicting token t + 1): candidate ids, their teacher logprobs, which are
    real, the scored positions, each row's teacher index, the samples dropped for exceeding the token budget, and the
    completion tokens the loss averages over (scored or not, as TRL's collator counts them)."""
    ids: mx.array
    logps: mx.array
    valid: mx.array
    mask: mx.array
    teacher: mx.array
    dropped: float
    completion: float


def _concurrently(calls, limit, stop):
    """Run ``calls`` on at most ``limit`` daemon threads; the first error sets ``stop`` (ending the others' retries)
    and is raised at once, so a request still in flight cannot hold the process after a failure."""
    results, errors, gate = [None] * len(calls), [], threading.Semaphore(max(1, int(limit)))

    def run(index, call):
        try:
            results[index] = call()
        except BaseException as error:
            errors.append(error)
            stop.set()
        finally:
            gate.release()

    threads = []
    try:
        for index, call in enumerate(calls):
            gate.acquire()
            if errors:
                break
            threads.append(threading.Thread(target = run, args = (index, call), daemon = True))
            threads[-1].start()
        for thread in threads:
            while thread.is_alive() and not errors:
                thread.join(0.05)
    finally:
        stop.set()  # an interrupt also ends the retries
    if errors:
        raise errors[0]
    return results


def make_async_distillation_sampler(sampler, teachers, tokenizer, args):
    """Score rollouts on their servers and group them by padded token budget."""
    import warnings

    beta, top_k, temperature = float(args.beta), int(args.teacher_top_k), float(args.teacher_temperature)
    budget = args.token_budget
    logged = [0]

    def sample(batch, visit):
        staged, ends, staged_labels = np.array(batch[0]), np.array(batch[1])[:, 1], np.array(batch[2])
        if any(end and staged_labels[row, end - 1] == -100 for row, end in enumerate(ends)):
            raise RuntimeError("Unsloth: a distillation row reached the sampler without its staged teacher token.")
        owner = [int(staged[row, end - 1]) if end else 0 for row, end in enumerate(ends)]
        batch, sampled = sampler(batch, visit)
        tokens, spans, labels = (np.array(a) for a in batch)
        if not sampled:
            labels = np.full(labels.shape, -100, dtype = labels.dtype)
        supervised = labels != -100
        starts = [int(np.argmax(row)) if row.any() else None for row in supervised]
        oversize = [row for row, start in enumerate(starts) if start is not None and budget and spans[row, 1] > budget]
        if oversize:
            warnings.warn(f"Unsloth: dropping {len(oversize)} rollout sample(s) longer than token_budget={budget}. "
                          "Raise token_budget to avoid dropping samples.", stacklevel = 2)
        live = [row for row, start in enumerate(starts) if start is not None and row not in oversize]
        if not live and not oversize:
            raise ValueError("Unsloth: AsyncDistillation sampled no completion in this batch.")
        # TRL prints each rollout whose running count (dropped ones included) is a multiple of log_completions_steps
        rollouts = [row for row, start in enumerate(starts) if start is not None]
        shown = [r for count, r in enumerate(rollouts, logged[0] + 1) if count % args.log_completions_steps == 0] \
            if args.log_completions else []
        if shown:
            print("\n".join(
                f"{tokenizer.decode(tokens[r, :starts[r]].tolist())!r} | {tokenizer.decode(tokens[r, starts[r]:spans[r, 1]].tolist())!r}"
                for r in shown))
        logged[0] += len(rollouts)

        if not live:  # TRL's batcher pulls other rollouts; an MLX micro-batch has none, and trains on nothing
            none = mx.zeros((1, 1, 1))
            return (mx.array(tokens[:1, :2]), mx.array([[0, 0]]), mx.full((1, 2), -100), AsyncTeacherScores(
                none.astype(mx.int32), none, none > 0, none[0] > 0, mx.array(owner[:1]), float(len(oversize)), 0.0)), True
        stop = threading.Event()
        scored = _concurrently([
            lambda row = row: teachers[owner[row]].ranked_logprobs(
                tokens[row, :spans[row, 1]].tolist(), starts[row], top_k, temperature, stop)
            for row in live
        ], args.max_concurrent_rollouts, stop)
        rows, steps = tokens.shape[0], tokens.shape[1] - 1
        width = max([top_k + 1] + [len(c) for positions in scored for c in positions])
        ids = np.full((rows, steps, width), -1, dtype = np.int32)
        lps = np.full((rows, steps, width), -np.inf, dtype = np.float32)
        mask = np.zeros((rows, steps), dtype = bool)
        for row, positions in zip(live, scored):
            if len(positions) != spans[row, 1] - starts[row]:
                raise ValueError("Unsloth: the teacher server returned the wrong number of completion logprobs.")
            for offset, candidates in enumerate(positions):
                step = starts[row] + offset - 1
                mask[row, step] = supervised[row, step + 1]
                if candidates:
                    ids[row, step, :len(candidates)] = [c[0] for c in candidates]
                    lps[row, step, :len(candidates)] = [c[1] for c in candidates]
        valid = ids >= 0
        if beta != 0:  # TRL narrows to the teacher's top-1 and the realized token, deduplicated (realized only at 1)
            actual = tokens[:, 1:].astype(np.int32)
            match = (ids == actual[..., None]) & valid
            actual_lp = np.where(match, lps, -np.inf).max(axis = -1)
            if beta == 1:
                ids, lps, valid = actual[..., None], actual_lp[..., None], match.any(axis = -1)[..., None]
            else:
                ids = np.stack([ids[..., 0], actual], axis = -1)
                lps = np.stack([lps[..., 0], actual_lp], axis = -1)
                valid = np.stack([valid[..., 0], match.any(axis = -1) & (actual != ids[..., 0])], axis = -1)
        mask &= valid.any(axis = -1)
        teacher = np.array(owner, dtype = np.int32)
        order = sorted(live, key = lambda row: -int(spans[row, 1]))
        groups = []
        for row in order:
            if groups and (not budget or (len(groups[-1]) + 1) * int(spans[groups[-1][0], 1]) <= budget):
                groups[-1].append(row)
            else:
                groups.append([row])
        lps = np.where(valid, lps, 0.0)
        parts = SubBatches()
        for index, group in enumerate(groups):
            group = sorted(group)
            cut = int(spans[group, 1].max())
            parts.append((
                mx.array(tokens[group, :cut]), mx.array(spans[group]), mx.array(labels[group, :cut]),
                AsyncTeacherScores(
                    mx.array(np.maximum(ids[group, :cut - 1], 0)), mx.array(lps[group, :cut - 1]),
                    mx.array(valid[group, :cut - 1]), mx.array(mask[group, :cut - 1]),
                    mx.array(teacher[group]), float(len(oversize)) if index == 0 else 0.0,
                    float(sum(supervised[row, 1:spans[row, 1]].sum() for row in group)),
                ),
            ))
        return (parts if len(parts) > 1 else parts[0]), True

    return sample


def build_async_distillation_loss_fn(beta, temperature, add_tail, teacher_names, ga_token_mean = True, student_spec = None,
                                     chunk_size = DEFAULT_CHUNK_SIZE):
    """Compute the sparse divergence and per-teacher metrics for each sub-batch."""
    names, score = list(teacher_names), _support_scores(float(beta), float(temperature), add_tail, entropies = True)

    def loss_fn(model, batch, lengths, labels=None, scores=None):
        positions, completion = np.flatnonzero(np.array(scores.mask)), mx.array(scores.completion, dtype = mx.int32)
        if not positions.size:
            return mx.zeros(()), completion, mx.zeros(5 + 3 * len(names)).at[4].add(scores.dropped)
        aligned = [np.array(a).reshape(-1, a.shape[-1])[positions]  # a -inf candidate has p = 0, not NaN
                   for a in (scores.ids, mx.maximum(scores.logps, -1e30), scores.valid)]
        scored = scored_in_chunks(score_rows(model, student_spec, batch[:, :-1]), student_spec,
                                  chunks_of(positions, *aligned, chunk_size = chunk_size), score)
        held = mx.stop_gradient(scored)
        owner = np.array(scores.teacher)[positions // scores.mask.shape[1], None] == np.arange(len(names))
        per_teacher = mx.array(owner.astype(np.float32)).T @ mx.stack([mx.ones(len(held)), held[:, 0], held[:, 2]], axis = -1)
        stats = mx.concatenate([held.sum(axis = 0), mx.array([positions.size, scores.dropped], dtype = mx.float32),
                                per_teacher.reshape(-1)])
        return scored[:, 0].sum() / mx.maximum(completion, 1), completion, stats

    def per_micro_batch(tokens, stats):  # TRL logs each micro-batch's means; a teacher's share pools its tokens
        mean = lambda x, n: mx.where(n > 0, x / mx.maximum(n, 1), 0.0)
        count, teachers = stats[3], stats[5:].reshape(-1, 3)
        return mx.concatenate([
            mx.stack([mean(stats[0], count), mean(stats[1], count), mean(stats[2], count),
                      (count > 0).astype(mx.float32), stats[4]]),
            mx.stack([teachers[:, 0], mean(teachers[:, 1], teachers[:, 0]), mean(teachers[:, 2], teachers[:, 0]),
                      (teachers[:, 0] > 0).astype(mx.float32), mx.broadcast_to(count, teachers[:, 0].shape)],
                     axis = -1).reshape(-1),
        ]).astype(mx.float32)

    def report(summed):  # a metric no micro-batch measured is left out, where TRL logs None
        values = {"batch/dropped_oversize_count": summed[4]}
        if summed[3] > 0:
            values.update(jsd = summed[0] / summed[3], entropy = summed[1] / summed[3],
                          teacher_entropy = summed[2] / summed[3])
        for index, name in enumerate(names if len(names) > 1 else ()):
            tokens, jsd, entropy, measured, total = summed[5 + 5 * index: 10 + 5 * index]
            if total > 0:
                values[f"teacher/{name}/token_frac"] = tokens / total
            if measured > 0:
                values[f"teacher/{name}/jsd"], values[f"teacher/{name}/entropy"] = jsd / measured, entropy / measured
        return values

    loss_fn._unsloth_micro_batch_stats = per_micro_batch
    loss_fn._unsloth_skip_empty_update = True
    loss_fn._unsloth_micro_batch_mean = not ga_token_mean  # CUDA Unsloth's default weighs the window's tokens
    loss_fn._unsloth_supervised_tokens = lambda batch: mx.array(sum(
        part[3].completion for part in (batch if isinstance(batch, SubBatches) else [batch])), dtype = mx.int32)
    loss_fn._unsloth_preference_metrics = ("jsd", "entropy", "teacher_entropy")
    loss_fn._unsloth_preference_report = report
    loss_fn._unsloth_gkd = True
    loss_fn._unsloth_gkd_hidden_route = student_spec is not None
    return loss_fn

ADAPTER_OFF_TEACHER = "base"


def is_adapter_off_teacher(name):
    return isinstance(name, str) and name.strip().lower() == ADAPTER_OFF_TEACHER


def adapter_off_teacher(model, neftune=(), who="GKD"):
    import warnings

    from .preference import build_reference_policy
    from .utils import iter_mlx_lora_modules

    if next(iter(iter_mlx_lora_modules(model)), None) is None:
        raise ValueError(
            f"Unsloth: the {who} teacher 'base' is the student's base model with its LoRA adapters off, "
            "but this model has no adapters. Load the student with LoRA, or pass a separate teacher."
        )
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r".*already carries a delta.*")
            policy, _ = build_reference_policy(
                model, reference_free=False, resume_provenance=None, neftune=neftune, objective_name=who,
            )
    except ValueError as error:
        raise ValueError(f"Unsloth: the {who} teacher 'base' cannot recover the base model. {error}") from error
    return policy


_TEACHER_INIT_IGNORED = ("attn_implementation", "device_map", "low_cpu_mem_usage", "use_cache")


def teacher_load_kwargs(init_kwargs = None, revision = None):
    import warnings

    init_kwargs = dict(init_kwargs or {})
    revision = init_kwargs.pop("revision", None) or revision
    dtype = init_kwargs.pop("dtype", init_kwargs.pop("torch_dtype", None))
    ignored = sorted(key for key in init_kwargs if key in _TEACHER_INIT_IGNORED)
    unsupported = sorted(set(init_kwargs) - set(ignored) - {"trust_remote_code"})
    if unsupported or init_kwargs.get("trust_remote_code"):
        raise ValueError(
            f"Unsloth MLX: teacher_model_init_kwargs {unsupported or ['trust_remote_code']} have no MLX meaning; "
            "MLX teachers take revision and dtype, and never run repository code."
        )
    if ignored:
        warnings.warn(f"Unsloth MLX: teacher_model_init_kwargs {ignored} are torch placement options; ignored.", stacklevel=2)
    if dtype not in (None, "auto", "float16", "bfloat16", "float32"):
        raise ValueError(f"Unsloth MLX: teacher dtype {dtype!r} must be auto, float16, bfloat16 or float32.")
    return {"revision": revision, "dtype": None if dtype in (None, "auto") else dtype}


def load_teacher(model_name_or_path, revision = None, dtype = None, vision = False):
    from mlx.utils import tree_flatten
    from mlx_lm import load

    from .loader import (
        _MLX_MODEL_FILE_TRUST,
        _ensure_qwen3_5_mtp_norm_sanitize,
        _install_mlx_model_file_guard,
        _mlx_download,
        _mlx_lm_config_backfill,
    )

    # Teachers never opt into repository code, even inside a trusted student load.
    _install_mlx_model_file_guard()
    _ensure_qwen3_5_mtp_norm_sanitize()
    token = _MLX_MODEL_FILE_TRUST.set(False)
    try:
        if vision:
            from .loader import FastMLXModel

            drawn = _mlx_rng_key()
            teacher, teacher_tokenizer = FastMLXModel.from_pretrained(
                model_name_or_path, revision = revision, dtype = dtype, load_in_4bit = False)
            _restore_mlx_rng_key(drawn)  # the loader seeds it, which would restart the student's dropout
        else:
            path = str(_mlx_download(model_name_or_path, revision=revision))
            teacher, teacher_tokenizer = load(path, model_config=_mlx_lm_config_backfill(model_name_or_path, path, {}))
    finally:
        _MLX_MODEL_FILE_TRUST.reset(token)
    if dtype is not None and not vision:
        teacher.set_dtype(getattr(mx, dtype))
    teacher.eval()
    teacher.freeze()
    trainable = tree_flatten(teacher.trainable_parameters())
    if trainable:
        raise RuntimeError(
            f"Unsloth: teacher {model_name_or_path} still reports "
            f"{len(trainable)} trainable tensors after freeze(); it would be "
            "pulled into the optimizer state."
        )
    return teacher, teacher_tokenizer


def build_gkd_loss_fn(teacher_model, args, vocab_size, batch_size,
                      resident_bytes, system_bytes, student_model = None, teacher_policy = None, vision_labels = None):
    spec = gkd_spec(args)
    beta, temperature, chunk_size = spec.beta, spec.loss_temperature, spec.chunk_size
    candidate_k = _candidate_k(spec.candidate_k, vocab_size)

    # <= max_seq_length - 1 positions; a one-chunk batch runs unchunked: budget the costlier.
    sequence_length = max(1, spec.max_seq_length - 1)
    chunked = _is_chunked(chunk_size, sequence_length)
    if chunked and NAIVE_ACTIVATION_MULTIPLIER * chunk_size > CHUNKED_ACTIVATION_MULTIPLIER * sequence_length:
        sequence_length, chunked = chunk_size, False
    from mlx.utils import tree_flatten
    from .utils import _VLM_RAGGED_MEDIA_PAYLOAD_KEYS

    deferred = sum(
        p.nbytes for owner in (student_model, teacher_model)
        for name in getattr(owner, "_unsloth_unread_modules", ())
        for _, p in tree_flatten(owner[name].parameters())
    )
    budget = dict(
        batch_size = batch_size,
        sequence_length = sequence_length,
        vocab_size = vocab_size,
        system_bytes = system_bytes,
        chunked = chunked,
        skip = spec.skip_memory_preflight,
    )
    preflight_memory(resident_bytes = resident_bytes, **budget)

    hidden_route = None
    if student_model is not None:
        student_spec = _gkd_head_spec(student_model)
        teacher_spec = student_spec if teacher_policy is not None else _gkd_head_spec(teacher_model)
        if student_spec is not None and teacher_spec is not None:
            hidden_route = (student_spec, teacher_spec._replace(trainable = False))

    teacher_of = teacher_context(teacher_model, teacher_policy)

    def divergence(model, inputs, mask):
        nonlocal deferred
        if deferred and isinstance(inputs, Mapping) and any(inputs.get(k) is not None for k in _VLM_RAGGED_MEDIA_PAYLOAD_KEYS):
            preflight_memory(resident_bytes = resident_bytes + deferred, **budget)
            deferred = 0
        weights, width = mask.astype(mx.float32) / mx.maximum(mask.sum(), 1), mask.shape[1]
        if hidden_route is not None:
            with teacher_of(model) as teacher:
                teacher_hidden, teacher_head = _head_inputs(teacher, hidden_route[1], inputs)
            student_hidden, student_head = _head_inputs(model, hidden_route[0], inputs)
            teacher_hidden = mx.stop_gradient(teacher_hidden[:, :width])
            teacher_head = tuple(mx.stop_gradient(a) for a in teacher_head)
            loss_sum = _hidden_chunked_jsd_sum(beta, temperature, chunk_size, *hidden_route, candidate_k, entropy)
            loss, *_, spread = loss_sum(student_hidden[:, :width], teacher_hidden, weights, student_head, teacher_head)
            return finish(loss, mask.sum(), spread)
        with teacher_of(model) as teacher:
            teacher_logits = mx.stop_gradient(forward_logits(teacher, inputs)[:, :width])
        loss, _, spread = _chunked_jsd_sum(beta, temperature, int(chunk_size or 0), candidate_k, entropy)(
            forward_logits(model, inputs)[:, :width], teacher_logits, weights)
        return finish(loss, mask.sum(), spread)

    def vision_loss_fn(model, batch):
        labels, seen = batch.get("labels"), batch.get("attention_mask")
        if labels is None:
            labels = batch.get(_RAW_INPUT_IDS_FOR_LABELS, batch["input_ids"])
        targets = _mask_image_tokens(_normalize_cce_label_dtype(labels[:, 1:]), vision_labels[0])
        mask = _mask_prompt_tokens(targets, vision_labels[1]) != -100
        return divergence(model, batch, mask if seen is None else mx.logical_and(mask, seen[:, 1:]))

    def loss_fn(model, batch, lengths, labels=None, vision=None):
        steps = mx.arange(1, batch.shape[1])
        mask = mx.logical_and(steps >= lengths[:, 0:1], steps < lengths[:, 1:])
        if labels is not None:
            mask = mx.logical_and(mask, _normalize_cce_label_dtype(labels[:, 1:]) != -100)
        return divergence(model, batch[:, :-1] if vision is None else vision, mask)

    def finish(loss, count, spread):
        if not entropy:
            return loss, count
        return loss, count, mx.stack([mx.stop_gradient(spread), count.astype(mx.float32)])

    entropy = spec.report_entropy
    if vision_labels is not None:
        loss_fn = vision_loss_fn
    if entropy:
        loss_fn._unsloth_preference_metrics = ("entropy",)
        loss_fn._unsloth_preference_denominators = (1,)
        loss_fn._unsloth_preference_stats_width = 2
        # TRL logs the mean of each micro-batch's token mean (evaluation pools the tokens, as for every MLX metric)
        loss_fn._unsloth_micro_batch_stats = lambda toks, stats: mx.stack(
            [mx.where(stats[1] > 0, stats[0] / mx.maximum(stats[1], 1), 0.0), (stats[1] > 0).astype(mx.float32)])
    loss_fn._unsloth_gkd = True
    loss_fn._unsloth_gkd_hidden_route = hidden_route is not None
    return loss_fn


class ImagePrompt(NamedTuple):
    ids: tuple
    text: str
    images: tuple
    inputs: dict | None


def place_column_images(row, processor = None):
    from unsloth_zoo.vlm_tokens import image_places

    if not isinstance(row, dict):
        return row
    images = _grpo_images(row)
    if not images and not any(row.get(k) is not None for k in ("videos", "video", "audio", "audios")):
        return row
    key = "messages" if row.get("messages") is not None else "conversations"
    if "prompt" in row and "completion" in row:
        key = "prompt"
    turns = row.get(key)
    if key == "prompt" and isinstance(turns, str) and isinstance(row["completion"], list):
        turns = [{"role": "user", "content": turns}]
    if not isinstance(turns, list):
        return row
    turns = _normalize_mlx_messages(turns, is_vlm = True)
    users = [turn for turn in turns if turn.get("role") == "user"]
    if images and not users:
        raise ValueError("Unsloth: a distillation row has images but no user turn to place them in.")
    bound = _trl_multimodal_messages(turns, len(images), processor)
    slots = [part for turn in bound for part in turn["content"] if part.get("type") == "image"]
    literal = images and image_places(bound, _vlm_image_markers(processor)) != len(slots)
    if literal and slots:
        raise ValueError("Unsloth: use typed image parts to mix literal image markers with inline images.")
    if images and not literal:
        row = {**row, "images": list(images)}
    result = _bind_prompt_media(row, bound, "image", "video", "audio")
    if images and not literal:
        _place_image_column(result, bound)
    elif literal and result.keys() == row.keys():
        return row
    return {**result, key: [new if old["role"] == "user" or isinstance(old.get("content"), list) else old for old, new in zip(turns, bound)]}


def row_images(row, processor = None):
    completion = row.get("completion")
    if _row_has_images(completion) or _raw_row_has_audio(completion):
        raise NotImplementedError("Unsloth MLX: distillation does not generate media in completions.")
    unused = ("image_url", "input_image", "pixel_values", "video_url", "input_video", "pixel_values_videos")
    if _row_has_images({key: row.get(key) for key in unused}):
        raise ValueError("Unsloth: media is not read there. Use a media part in the prompt.")
    video = _prompt_has_part(row.get("prompt"), _VIDEO_PART_TYPES) or _row_has_images({name: row.get(name) for name in _VIDEO_KEYS})
    if video or _raw_row_has_audio(row):
        prompt = row.get("prompt")
        if processor is None or not _is_conversational_prompt(prompt):
            raise ValueError("Unsloth: audio or video is not read there. Use chat messages and a processor.")
        turns = _normalize_mlx_messages(prompt, is_vlm = True)
        _, audio = _prompt_audio(row, processor)
        if not audio and _raw_row_has_audio(row):
            raise ValueError("Unsloth: audio is not read there. Include it in the prompt.")
        if not video:
            return (*_grpo_media(row, processor)[0], *audio)
        parts = [part for turn in turns if isinstance(turn.get("content"), list) for part in turn["content"]
                 if part.get("type") in ("video", "video_url", "input_video")]
        images, clips = _grpo_media(row, processor)
        if not clips or len(clips) != len(parts):
            raise ValueError("Unsloth: each video needs a video part in the prompt.")
        return (*images, *clips, *audio)
    prompt = row.get("prompt")
    if not _grpo_images(row) and not _prompt_has_part(prompt, ("image", "image_url", "input_image")):
        turns = [list(turn.values()) for turn in prompt if isinstance(turn, dict)] if isinstance(prompt, list) else []
        if _row_has_images(turns):
            raise ValueError("Unsloth: a row holds an image that is not read there: put it in 'image', 'images' or a chat message.")
        return ()
    return _grpo_media(row, processor)[0]


class ImagePrompts:

    def __init__(self, processor, config, options = None):
        self.processor, self.tokenizer = processor, _get_processor_tokenizer(processor)
        self.config = _multimodal_config(config)
        self.options = dict(options or {})

    def render(self, row, prompt, completion = None):
        if isinstance(prompt, str):
            if not isinstance(completion, list):
                return prompt if completion is None else (prompt, completion)
            prompt = [{"role": "user", "content": prompt}]
        own = _vlm_row_template_options(row, prompt)
        options = {**self.options, **(own or {})}
        options.pop("add_generation_prompt", None)
        options.pop("continue_final_message", None)
        tools = options.pop("tools", None)
        messages = _trl_multimodal_messages(prompt, len(_grpo_images(row)), self.processor)
        if _raw_row_has_audio(row):
            rendered, _ = _prompt_audio({**row, "prompt": messages}, self.processor)
            messages = rendered["prompt"]

        def text(turns, **mode):
            return _chat_template(self.processor, _normalize_mlx_messages(turns, is_vlm = True), tools = tools,
                                  kwargs = options, is_vlm = True, **mode)

        if messages and messages[-1]["role"] == "assistant":
            asked = text(messages, add_generation_prompt = False, continue_final_message = True)
        else:
            asked = text(messages, add_generation_prompt = True)
        if completion is None:
            return asked
        if isinstance(completion, str):
            return asked, completion
        full = text(messages + _trl_multimodal_messages(completion, 0), add_generation_prompt = False)
        split = next((i for i, (a, b) in enumerate(zip(asked, full)) if a != b), min(len(asked), len(full)))
        return full[:split], full[split:]

    def plain(self, text, images):
        bare, ids = (list(encode_mlx_text(self.tokenizer, text, add_special_tokens = add)) for add in (False, None))
        lead = ids[:len(ids) - len(bare)]
        if lead and ids == lead + bare:
            text = self.tokenizer.decode(lead, skip_special_tokens = False) + text
        prompt = self.encode(text, images)
        return prompt if images else prompt._replace(ids = tuple(ids))  # Llama's processor reads text after a BOS differently

    image_size = None

    def encode(self, text, images, ids = None):
        if self.image_size is not None:
            images = tuple(item if isinstance(item, (PromptVideo, _AudioClip)) else
                           _resize_vlm_images([item], self.image_size)[0] for item in images)
        if ids is not None:
            return ImagePrompt(tuple(ids), text, tuple(images), None)
        prompt = ImagePrompt(*_encode_grpo_text(self.tokenizer, text, tuple(images), self.processor))
        # pixels with no image token here would land in another row
        if any(not isinstance(item, (PromptVideo, _AudioClip)) for item in images) and self.image_token is not None and self.image_token not in prompt.ids \
                and len(prompt.ids) <= len(encode_mlx_text(self.tokenizer, text)):
            raise ValueError("Unsloth: a row has images, but its prompt has no image token: use chat messages, or write the token.")
        return prompt

    def extended(self, prompt, ids, text = "", images = ()):
        original = prompt.ids
        if images:
            prompt = self.encode(prompt.text + text, (*prompt.images, *images))
            if any(name in (prompt.inputs or ()) for name in ("cross_attention_mask", *_VLM_TOKEN_SPAN_KEYS)):
                raise NotImplementedError("Unsloth: this model finds media by its position in the prompt, so a tool can only return text to it.")
        if prompt.inputs is None:
            return prompt
        inputs, row = dict(prompt.inputs), np.array([ids])
        for name, values in inputs.items():
            shape = getattr(values, "shape", ())
            kept = min(shape[1], len(original) if images else len(ids)) if len(shape) > 1 else 0
            if name == "cross_attention_mask":  # Llama 3.2 Vision: later text reads what the prompt's last token does
                inputs[name] = np.repeat(np.array(values)[:, -1:], len(ids), axis = 1)
                inputs[name][:, :kept] = np.array(values)[:, :kept]
            if name in _VLM_RELOCATABLE_SIDECAR_KEYS and len(shape) == 2:
                marks = np.zeros(row.shape, dtype = np.array(values).dtype)
                marks[row == self.image_token] = np.array(values).max()
                for token in self.unsampled() if images else ():
                    source = np.asarray(prompt.ids) == token
                    if source.sum() and source.sum() == (row == token).sum():
                        marks[row == token] = np.array(values)[0, source]
                marks[:, :kept] = np.array(values)[:, :kept]
                inputs[name] = marks
        return prompt._replace(ids = original, inputs = inputs)

    def batch(self, ids, lengths, prompts):
        spans = np.array([(len(prompt.ids), end) for prompt, end in zip(prompts, np.array(lengths)[:, 1].tolist())])
        return _grpo_vision_batch(self.processor, self.config, np.array(ids), spans,
                                  [(prompt.text, prompt.images) for prompt in prompts], self.image_token)

    @property
    def image_token(self):
        for key in ("image_token_id", "image_token_index"):
            token = _config_get(self.config, key)
            if isinstance(token, int):
                return token
        return None

    def unsampled(self):
        start = _config_get(self.config, "vision_start_token_id")
        extra = () if start is None else (start,)
        return sorted(_rollout_media_ids(self.processor, self.tokenizer, self.config, extra))


def check_vision_teacher(student, teacher):
    if teacher is None:
        return
    if not _is_vlm_model(teacher):
        raise ValueError("VLM distillation requires both student and teacher to be vision-language models.")
    kinds = [_config_get(getattr(model, "config", None), "model_type") for model in (student, teacher)]
    if len({str(kind).removesuffix("_moe") for kind in kinds}) > 1:  # a family's dense and MoE models read alike
        raise ValueError(
            f"Unsloth: a {kinds[1]} teacher cannot read the images of a {kinds[0]} student through its processor. Use a "
            "teacher of the student's model type.")


def _chatml(example):
    names, row = {"from": "role", "value": "content"}, dict(example)
    for key in ("prompt", "completion", "messages", "conversations"):
        if isinstance(row.get(key), list):
            row[key] = [{names.get(name, name): held for name, held in turn.items()} if isinstance(turn, dict) else turn
                        for turn in row[key]]
    if row.get("conversations") is not None:
        row["messages"] = row.pop("conversations")
    return row


def image_row(example):
    example = _chatml(example)
    if "prompt" in example:
        return example
    messages = _normalize_mlx_messages(example.get("messages") or [], is_vlm = True)
    last = max((i for i, message in enumerate(messages) if message["role"] == "assistant"), default = None)
    if last is None:
        raise KeyError("Unsloth: a vision student needs 'prompt' and 'completion', or messages ending with an assistant turn.")
    return {**example, "prompt": messages[:last], "completion": [messages[last]]}


def image_completion_row(images, example, max_length):
    text, answer = images.render(example, example["prompt"], example["completion"])
    ids = list(images.encode(text, row_images(example, images.processor)).ids)
    room = max(max_length - len(ids), 0)
    if not room:
        raise ValueError(f"Unsloth: an image prompt of {len(ids)} tokens leaves no completion under max_length={max_length}.")
    return ids + list(images.tokenizer.encode(answer, add_special_tokens = False))[:room], len(ids), text


class ToolLoop:

    def __init__(self, tokenizer, tools, max_completion_length, max_iterations = None, template_kwargs = None):
        try:
            from trl.chat_template_utils import (
                add_response_schema, get_training_chat_template, is_chat_template_prefix_preserving, parse_response,
                supports_tool_calling,
            )
        except ImportError as error:
            raise ImportError(
                "Unsloth MLX: tools need TRL's tool-call parsers. Install them with `pip install 'trl>=1.18'`.") from error
        if any(inspect.iscoroutinefunction(tool) for tool in tools):
            raise ValueError("Async tools are not yet supported by `DistillationTrainer`. Pass synchronous tools.")
        if not supports_tool_calling(tokenizer):
            raise ValueError(
                "The provided chat template does not support tool calling. The template must be able to render a full "
                "tool-calling conversation (user -> assistant with tool_calls -> tool).")
        if all(getattr(tokenizer, name, None) is None for name in ("response_template", "response_schema")):
            tokenizer = add_response_schema(tokenizer)
        if getattr(tokenizer, "response_template", None) is None and importlib.util.find_spec("jmespath") is None:
            raise ImportError("Using tools with this transformers version requires jmespath: `pip install jmespath`.")
        self.tokenizer, self.tools, self._parse = tokenizer, list(tools), parse_response
        self.max_completion_length, self.max_iterations = max_completion_length, max_iterations
        self.template_kwargs = dict(template_kwargs or {})
        if not is_chat_template_prefix_preserving(tokenizer):
            self.template_kwargs["chat_template"] = get_training_chat_template(tokenizer)
        self._named = {tool.__name__: tool for tool in tools}
        self.vision = None
        self.calls = self.failures = 0

    def _tool_calls(self, prompt, completion):
        if not completion:
            return None
        return self._parse(self.tokenizer, completion, prefix = prompt, tools = self.tools).get("tool_calls")

    def _message(self, call):
        self.calls += 1
        name = call.get("name", "unknown")
        if call["type"] != "function":
            self.failures += 1
            result = {"error": f"Unsupported tool call type: {call['type']}"}
        else:
            name = call["function"]["name"]
            try:
                if name not in self._named:
                    raise ValueError(f"Tool {name} not found.")
                result = self._named[name](**call["function"]["arguments"])
            except Exception as error:  # the model reads what its call raised
                self.failures += 1
                result = {"error": str(error)}
        parts = isinstance(result, list) and all(isinstance(item, dict) and "type" in item for item in result)
        message = {"role": "tool", "name": name, "content": result if parts else str(result)}
        if call.get("id") is not None:
            message["tool_call_id"] = call["id"]
        return _normalize_mlx_messages([message], is_vlm = True)[0] if _row_has_images(message["content"]) else message

    def _suffix(self, messages, images):
        messages = [dict(message, tool_call_id=message.get("tool_call_id", f"{i:09d}")) for i, message in enumerate(messages)]
        calls = [{"type": "function", "id": message["tool_call_id"], "function": {"name": message["name"], "arguments": {}}}
                 for message in messages]
        turn = [{"role": "user", "content": "dummy"}, {"role": "assistant", "content": "", "tool_calls": calls}]
        texts = [self.tokenizer.apply_chat_template(part, add_generation_prompt = more, tokenize = False, **self.template_kwargs)
                 for part, more in ((turn, False), (turn + messages, True))]
        before = list(self.tokenizer.encode(texts[0], add_special_tokens = False))
        after = list(self.vision.encode(texts[1], images).ids if images
                     else self.tokenizer.encode(texts[1], add_special_tokens = False))
        eos = self.tokenizer.eos_token_id
        if eos in before:
            end = len(before) - before[::-1].index(eos)
            if not self.tokenizer.decode(before[end:]).strip():  # else (Gemma 4) no EOS closes a tool call
                before = before[:end]
        if after[:len(before)] != before:
            raise ValueError("Unexpected tokenization: the EOS-trimmed prefix IDs are not a prefix of the full IDs.")
        return after[len(before):], texts[1][len(texts[0]):]

    def run(self, prompts, completions, generate, max_length, images = None):
        completions = {row: list(ids) for row, ids in completions.items()}
        masks, turn = {row: [1] * len(ids) for row, ids in completions.items()}, 0
        asked, pending = prompts, completions
        while self.max_iterations is None or turn < self.max_iterations:
            asked, called = {}, {row: self._tool_calls(asked[row], ids) for row, ids in pending.items()}
            for row, calls in called.items():
                if not calls:
                    continue
                messages = [self._message(call) for call in calls]
                parts = [part for message in messages if isinstance(message["content"], list)
                         for part in message["content"] if isinstance(part, dict)]
                shown = []
                if any(_is_vlm_audio_part(part) or "video" in str(part.get("type")) or part.get("type") == "image" for part in parts):
                    if images is None:
                        raise ValueError("Unsloth: a tool returned an image, audio or video, which takes a vision student.")
                    processor = self.vision.processor
                    messages = _normalize_mlx_messages(messages, is_vlm = True)
                    shown = row_images({"prompt": messages}, processor)
                    rendered, _ = _prompt_audio({"prompt": messages}, processor)
                    messages = rendered["prompt"]
                suffix, text = self._suffix(messages, shown)
                if suffix[:1] == completions[row][-1:]:  # GLM opens a tool's result with the token its call stopped on
                    suffix = suffix[1:]
                full = completions[row] + suffix
                if len(full) <= self.max_completion_length and len(prompts[row]) + len(full) < max_length:
                    asked[row] = prompts[row] + full
                    if images is not None:
                        images[row] = self.vision.extended(images[row], asked[row], text, shown)
            if not asked:
                break
            turn += 1
            budgets = {row: self.max_completion_length - len(ids) + len(prompts[row]) for row, ids in asked.items()}
            pending = generate({row: ids for row, ids in asked.items() if budgets[row]}, budgets, turn)
            for row, ids in asked.items():
                written, full = pending.setdefault(row, [])[:budgets[row]], ids[len(prompts[row]):]
                pending[row] = written
                masks[row] += [0] * (len(full) - len(completions[row])) + [1] * len(written)
                completions[row] = full + written
        return completions, masks
