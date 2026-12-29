# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Knowledge distillation (GKD) for the MLX trainer: a frozen teacher scores the student's batch, or with gkd_lmbda the
student's own completions, and the student trains on TRL's generalized JSD."""

# Bound at import: a deferred `import mlx.core` would resolve to the tests/mlx_simulation stub once that has replaced sys.modules["mlx.core"].
import functools
import os
from contextlib import contextmanager, nullcontext
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn

from .utils import _model_logits, _normalize_cce_label_dtype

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
        # (loss, d loss / d student_logits as _scale_grad takes it, the student's entropy sum); the gradient stays lazy
        # unless backward asks.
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


def _head_inputs(model, spec, inputs):
    from . import utils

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
    """The fast tokenizer's whole encoding: it keeps the truncation and padding of its last ``tokenizer(...)`` call."""
    backend = _backend(tokenizer)
    backend.no_truncation()
    backend.no_padding()
    return backend.encode(text, add_special_tokens = False)


def _byte_level(backend):
    return "ByteLevel" in repr(backend.pre_tokenizer) or "ByteLevel" in repr(backend.decoder)


def supports_byte_offsets(tokenizer):
    """TRL's rule: ByteLevel BPE, or byte-fallback BPE whose decoder keeps the leading space (not ``Strip``)."""
    backend = _backend(tokenizer)
    if backend is None:
        return False
    if _byte_level(backend):
        return True
    model = backend.model
    return type(model).__name__ == "BPE" and bool(getattr(model, "byte_fallback", False)) \
        and "Strip" not in repr(backend.decoder)


def _piece_bytes(piece, byte_level):
    if piece is None:  # an id the model has beyond its tokenizer, which decodes to nothing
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
    """``(ids, byte offsets)`` of ``text`` without special tokens, as TRL derives them from the fast tokenizer."""
    enc = backend_encoded(tokenizer, text)
    table = [0]
    for ch in text:
        table.append(table[-1] + len(ch.encode("utf-8")))
    offsets = [(table[start], table[end]) for start, end in enc.offsets]
    return enc.ids, _normalize_byte_offsets(offsets, enc.tokens, text.encode("utf-8"), _byte_level(_backend(tokenizer)))


def chatml_row(tokenizer, messages, max_length = None, prompt_text = None, template_kwargs = None):
    """TRL's DataCollatorForChatML on one messages row: ``(ids, prompt length)``. The prompt ends at the first token
    starting at or past ``messages[:-1]`` rendered with the generation prompt (its token count without byte offsets);
    rows over ``max_length`` keep their last tokens."""
    options = template_kwargs or {}
    if prompt_text is None:
        prompt_text = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt = True, tokenize = False, **options)
    text = tokenizer.apply_chat_template(messages, add_generation_prompt = False, tokenize = False, **options)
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
    """Every end id the tokenizer, processor or model declares, the tokenizer's default first."""
    from .generate import _eos_stop_tokens
    from .grpo import _eos_ids
    from .utils import _config_get

    eos_id = getattr(tokenizer, "eos_token_id", None)
    ids = {token for token, in _eos_stop_tokens(tokenizer)}
    for config in (getattr(model, "config", None), getattr(model, "_config", None)):
        ids.update(_eos_ids(_config_get(config, "eos_token_id")))
    # Only as the checkpoint declares it: class defaults add EOS ids of their own.
    ids.update(_eos_ids(_config_get(_config_get(getattr(model, "_config", None), "text_config"), "eos_token_id")))
    # Some vision processors add their end-of-turn id only here.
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
    """What a GKD-family run samples and minimizes, whichever config named it. ``sampling`` is a ``GRPOSampling``."""

    beta: float
    loss_temperature: float
    lmbda: float
    sampling: object
    candidate_k: int | None = None
    chunk_size: int = DEFAULT_CHUNK_SIZE
    skip_memory_preflight: bool = False
    max_seq_length: int = 512
    seed: int = 0
    seq_kd: bool = False  # on steps the student does not sample, the teacher writes the completions
    report_entropy: bool = False


def gkd_spec(args):
    """The spec an SFT config's gkd_* fields describe; gkd_temperature both samples and tempers the loss."""
    if isinstance(args, GKDSpec):
        return args
    from .grpo import GRPOSampling

    temperature = float(getattr(args, "gkd_temperature", 1.0))
    max_new_tokens = getattr(args, "gkd_max_new_tokens", 128)
    valid = not isinstance(max_new_tokens, bool) and isinstance(max_new_tokens, int) and max_new_tokens >= 1
    if not valid and float(getattr(args, "gkd_lmbda", 0.0)) > 0:  # off-policy runs never sample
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
    """Start of the last run of supervised positions in [start, end): the completion TRL's GKD regenerates."""
    position = end
    while position > start and labels[position - 1] == -100:
        position -= 1
    if position == start:
        return None
    while position > start and labels[position - 1] != -100:
        position -= 1
    return position


def teacher_context(teacher_model, teacher_policy):
    """model -> context manager yielding the teacher: the adapter-off student under ``teacher_policy``, else the model."""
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
                               vllm_params = None):
    """TRL GKDTrainer's on-policy branch: with probability lmbda, a micro-batch's completions are replaced by the
    student's own (else, with seq_kd, by the teacher's), sampled from each row's prompt (the tokens before its last
    supervised span) as the spec says, through the first of the tokenizer's EOS ids; the draw is seeded per
    micro-step. ``vllm_params`` samples the student's through its vLLM engine. Returns (batch, sampled)."""
    import numpy as np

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

    def sample(batch, visit):
        student = np.random.default_rng([seed, int(visit), 0x6B6B64]).random() < lmbda
        if student:
            writer = nullcontext(model)
        elif spec.seq_kd and teacher_of is not None:
            writer = teacher_of(model)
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
        live = [row for row, prompt in enumerate(prompts) if prompt is not None and len(prompt) < max_seq_length]
        requests = [
            GenerationRequest(
                prompt_token_ids=prompts[row], max_tokens=min(max_new_tokens, max_seq_length - len(prompts[row])),
                sampling=SamplingParams(temperature=1.0, seed=_derived_seed(seed, visit, row)),
                logits_processors=_rollout_sampling(sampling, prompts[row])[0],
            )
            for row in live
        ]
        completions = {}
        if requests and student and vllm_params is not None:
            from vllm import SamplingParams as VLLMSamplingParams

            from .vllm_utils import generate_with_live_adapter

            extra = dict(vllm_params)  # the caller's keys win, as TRL updates SamplingParams with them
            eos = () if extra.get("ignore_eos") else stop_ids
            stops = list(dict.fromkeys([*eos, *(extra.pop("stop_token_ids", None) or ())]))
            cap = extra.pop("max_tokens", None)
            params = [VLLMSamplingParams(**{"seed": request.sampling.seed, **extra}, stop_token_ids=stops, max_tokens=(
                request.max_tokens if cap is None else min(cap, max_seq_length - len(request.prompt_token_ids))))
                for request in requests]
            with rollout_context():  # an in-process engine runs its MLX layers on this thread
                completions = dict(zip(live, generate_with_live_adapter(model, [r.prompt_token_ids for r in requests], params)))
        elif requests:
            with rollout_context(), writer as writing_model:
                stops = stop_ids
                if not student:
                    own = gkd_stop_ids(getattr(writing_model, "_tokenizer", None), writing_model)
                    stops = tuple(dict.fromkeys((*stop_ids, *own)))
                results = generate_module.generate_batch(writing_model, tokenizer, requests, defaults=GenerationDefaults(
                    stop_token_ids=stops, token_ids_only=True, completion_batch_size=len(requests),
                    logits_warp=_rollout_sampling(sampling, ())[1],
                    prefill_batch_size=min(len(requests), GenerationDefaults.prefill_batch_size),  # mlx-vlm needs <=
                ))
            for row, result in zip(live, results):
                stop = [] if result.finish_reason != "stop" else [eos_id if result.stop_token_id is None else result.stop_token_id]
                completions[row] = list(result.token_ids) + stop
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
        if not (new_labels != -100).any():  # no row had room to sample: keep the dataset rows
            return batch, False
        return (mx.array(new_ids), mx.array(new_lengths), mx.array(new_labels)), True

    return sample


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
    """mlx_lm.load options for TRL's teacher_model_init_kwargs / teacher_model_revision: revision and dtype map;
    torch placement options are ignored with a warning; anything else (quantization_config, remote code) refuses."""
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


def load_teacher(model_name_or_path, revision = None, dtype = None):
    """Load a teacher in eval mode (mlx_lm.load already sets it; explicit so dropout-bearing teachers stay deterministic) and freeze it."""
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
        path = str(_mlx_download(model_name_or_path, revision=revision))
        teacher, teacher_tokenizer = load(path, model_config=_mlx_lm_config_backfill(model_name_or_path, path, {}))
    finally:
        _MLX_MODEL_FILE_TRUST.reset(token)
    if dtype is not None:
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
                      resident_bytes, system_bytes, student_model = None, teacher_policy = None):
    """``teacher_policy`` scores the teacher as the student under it (adapters off); ``teacher_model`` is then unused."""
    spec = gkd_spec(args)
    beta, temperature, chunk_size = spec.beta, spec.loss_temperature, spec.chunk_size
    candidate_k = _candidate_k(spec.candidate_k, vocab_size)

    # <= max_seq_length - 1 positions; a one-chunk batch runs unchunked: budget the costlier.
    sequence_length = max(1, spec.max_seq_length - 1)
    chunked = _is_chunked(chunk_size, sequence_length)
    if chunked and NAIVE_ACTIVATION_MULTIPLIER * chunk_size > CHUNKED_ACTIVATION_MULTIPLIER * sequence_length:
        sequence_length, chunked = chunk_size, False
    preflight_memory(
        batch_size = batch_size,
        sequence_length = sequence_length,
        vocab_size = vocab_size,
        resident_bytes = resident_bytes,
        system_bytes = system_bytes,
        chunked = chunked,
        skip = spec.skip_memory_preflight,
    )

    hidden_route = None
    if student_model is not None:
        student_spec = _gkd_head_spec(student_model)
        teacher_spec = student_spec if teacher_policy is not None else _gkd_head_spec(teacher_model)
        if student_spec is not None and teacher_spec is not None:
            hidden_route = (student_spec, teacher_spec._replace(trainable = False))

    teacher_of = teacher_context(teacher_model, teacher_policy)

    def loss_fn(model, batch, lengths, labels=None):
        # Same positions as make_baseline_loss_fn: lengths window AND labels != -100.
        inputs = batch[:, :-1]
        steps = mx.arange(1, inputs.shape[1] + 1)
        mask = mx.logical_and(steps >= lengths[:, 0:1], steps < lengths[:, 1:])
        if labels is not None:
            mask = mx.logical_and(mask, _normalize_cce_label_dtype(labels[:, 1:]) != -100)
        if hidden_route is not None:
            weights = mask.astype(mx.float32) / mx.maximum(mask.sum(), 1)
            with teacher_of(model) as teacher:
                teacher_hidden, teacher_head = _head_inputs(teacher, hidden_route[1], inputs)
            student_hidden, student_head = _head_inputs(model, hidden_route[0], inputs)
            teacher_hidden = mx.stop_gradient(teacher_hidden)
            teacher_head = tuple(mx.stop_gradient(a) for a in teacher_head)
            loss_sum = _hidden_chunked_jsd_sum(beta, temperature, chunk_size, *hidden_route, candidate_k, entropy)
            loss, *_, spread = loss_sum(student_hidden, teacher_hidden, weights, student_head, teacher_head)
            return finish(loss, mask.sum(), spread)
        with teacher_of(model) as teacher:
            teacher_logits = mx.stop_gradient(_model_logits(teacher(inputs)))
        student_logits = _model_logits(model(inputs))
        weights = mask.astype(mx.float32) / mx.maximum(mask.sum(), 1)
        loss, _, spread = _chunked_jsd_sum(beta, temperature, int(chunk_size or 0), candidate_k, entropy)(
            student_logits, teacher_logits, weights)
        return finish(loss, mask.sum(), spread)

    def finish(loss, count, spread):
        if not entropy:
            return loss, count
        return loss, count, mx.stack([mx.stop_gradient(spread), count.astype(mx.float32)])

    entropy = spec.report_entropy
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
