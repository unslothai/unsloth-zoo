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

"""Off-policy knowledge distillation (GKD) for the MLX trainer: a frozen teacher scores the student's batch and the student trains on TRL's generalized JSD."""

# Bound at import: a deferred `import mlx.core` would resolve to the tests/mlx_simulation stub once that has replaced sys.modules["mlx.core"].
import functools
import os
from contextlib import nullcontext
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
def _jsd_chunk_kernel(beta, temperature, candidate_k = None):
    @mx.compile
    def chunk_value_and_grad(student_logits, teacher_logits, weights):
        full = student_logits
        if candidate_k:
            # Both distributions renormalized over the teacher's top-K ids, from the gathered logits themselves.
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
        # Most entries times weights / temperature are below float16's smallest step (6e-8), so there _scale_grad applies
        # both in the vjp, together with the loss scale that lifts them.
        if full.dtype != mx.float16:
            grad = grad * (weights.astype(mx.float32) / temperature)[..., None]
        grad = grad.astype(full.dtype)
        if candidate_k:
            grad = mx.put_along_axis(mx.zeros_like(full), ids, grad, axis = -1)
        return value, grad

    return chunk_value_and_grad


def _scale_grad(grad, cotangent, weights, temperature):
    if grad.dtype != mx.float16:
        return grad * cotangent
    return (grad.astype(mx.float32) * (weights * cotangent / temperature)[..., None]).astype(mx.float16)


def _spans(chunk_size, sequence_length):
    step = chunk_size if _is_chunked(chunk_size, sequence_length) else sequence_length
    return [(start, min(start + step, sequence_length)) for start in range(0, sequence_length, step)]


@functools.lru_cache(maxsize = None)
def _chunked_jsd_sum(beta, temperature, chunk_size, candidate_k = None):
    """Analytic gradient: autodiff would keep every chunk's log-probs alive."""
    chunk_value_and_grad = _jsd_chunk_kernel(beta, temperature, candidate_k)

    @mx.custom_function
    def forward(student_logits, teacher_logits, weights):
        # (loss, d loss / d student_logits as _scale_grad takes it); the gradient stays lazy unless backward asks.
        total, grads = mx.zeros((), dtype=mx.float32), []
        for start, end in _spans(chunk_size, student_logits.shape[1]):
            chunk = student_logits[:, start:end]
            if grads:
                # Serialise: independent chunks would otherwise all be live at once.
                chunk = mx.depends(chunk, [total, grads[-1]])
            value, grad = chunk_value_and_grad(chunk, teacher_logits[:, start:end], weights[:, start:end])
            total = total + value
            grads.append(grad)
        return total, (grads[0] if len(grads) == 1 else mx.concatenate(grads, axis=1))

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
def _hidden_chunked_jsd_sum(beta, temperature, chunk_size, student, teacher, candidate_k = None):
    chunk_value_and_grad = _jsd_chunk_kernel(beta, temperature, candidate_k)

    @mx.custom_function
    def forward(student_hidden, teacher_hidden, weights, student_head, teacher_head):
        total, grads, weight_grad = mx.zeros((), dtype = mx.float32), [], None
        for start, end in _spans(chunk_size, student_hidden.shape[1]):
            rows = student_hidden[:, start:end]
            if grads:
                # Serialise: independent chunks would otherwise all be live at once.
                rows = mx.depends(rows, [total, grads[-1]] + ([weight_grad] if weight_grad is not None else []))
            student_logits, cap = _project(rows, student_head, student)
            teacher_logits, _ = _project(teacher_hidden[:, start:end], teacher_head, teacher)
            value, grad = chunk_value_and_grad(student_logits, teacher_logits, weights[:, start:end])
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
        return total, hidden_grad, (mx.zeros((), dtype = mx.float32) if weight_grad is None else weight_grad)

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
    """MLX port of TRL's GKDTrainer.generalized_jsd_loss: beta 0 is forward KL, 1 reverse KL; mean over non -100
    positions (TRL's labels=None batchmean divides by batch size); chunk_size positions at a time (0 is unchunked);
    teacher logits are constants; candidate_k K compares both distributions renormalized over each position's
    teacher top-K ids."""
    if labels is None:
        mask = mx.ones(student_logits.shape[:2])
    else:
        mask = (labels != -100)
    weights = mask.astype(mx.float32) / mx.maximum(mask.sum(), 1)
    loss_sum = _chunked_jsd_sum(float(beta), float(temperature), int(chunk_size or 0), _candidate_k(candidate_k))
    return loss_sum(student_logits, teacher_logits, weights)[0]


def _candidate_k(candidate_k, vocab_size = None):
    if candidate_k is None:
        return None
    if isinstance(candidate_k, bool) or not float(candidate_k).is_integer() or int(candidate_k) < 1:
        raise ValueError(f"Unsloth: gkd_candidate_k must be a positive integer or None, got {candidate_k!r}.")
    count = int(candidate_k)
    return count if vocab_size is None else min(count, vocab_size)


def _is_chunked(chunk_size, sequence_length):
    return chunk_size is not None and 0 < chunk_size < sequence_length


SKIP_TOKENIZER_CHECK = "UNSLOTH_DISTILLATION_SKIP_TOKENIZER_CHECK"


def assert_tokenizers_compatible(student_tokenizer, teacher_tokenizer,
                                 student_vocab_size = None, teacher_vocab_size = None):
    """Raise unless logit widths and token ids match, as CUDA Unsloth checks; other differences warn. The skip env keeps widths."""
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
    """Every token but a student-only pad must map to the same id (Qwen3's <think> vs a Qwen2.5 teacher moves targets);
    returns notes on added-token registrations that differ, None when a vocabulary cannot be read."""
    try:
        student_vocab = student_tokenizer.get_vocab()
        teacher_vocab = teacher_tokenizer.get_vocab()
    except Exception:  # noqa: BLE001 - a tokenizer without a vocabulary: only its encodings can be compared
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
    added = [found if isinstance(found, dict) else {} for found in added]  # a method on Mistral's tokenizers
    shown = lambda token: getattr(token, "content", token)  # noqa: E731
    differ = sorted(i for i in added[0].keys() | added[1].keys()
                    if shown(added[0].get(i)) != shown(added[1].get(i)) and shown(added[0].get(i)) not in ignore)
    return [f"added tokens at ids {differ[:5]}"] if differ else []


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
    if gkd_lmbda:
        raise ValueError(
            f"Unsloth: gkd_lmbda={gkd_lmbda} selects on-policy distillation, where "
            "the student generates and the teacher scores its samples. That needs "
            "generation inside the training loop, which the MLX trainer does not "
            "have. Only off-policy KD (gkd_lmbda=0, teacher scores your dataset) "
            "is supported."
        )
    return True


ADAPTER_OFF_TEACHER = "base"


def is_adapter_off_teacher(name):
    """True for ``"base"``, the student's own base weights with its adapters off (a local folder named base is ``"./base"``)."""
    return isinstance(name, str) and name.strip().lower() == ADAPTER_OFF_TEACHER


def adapter_off_teacher(model, neftune=(), who="GKD"):
    """The student with its LoRA adapters (and NEFTune) off, as a ``ReferencePolicy`` to score the teacher under."""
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
            # A loaded adapter's delta is exactly what the base teacher leaves out.
            warnings.filterwarnings("ignore", message=r".*already carries a delta.*")
            policy, _ = build_reference_policy(
                model, reference_free=False, resume_provenance=None, neftune=neftune, objective_name=who,
            )
    except ValueError as error:
        raise ValueError(f"Unsloth: the {who} teacher 'base' cannot recover the base model. {error}") from error
    return policy


def load_teacher(model_name_or_path):
    """Load a teacher in eval mode (mlx_lm.load already sets it; explicit so dropout-bearing teachers stay deterministic) and freeze it."""
    from mlx.utils import tree_flatten
    from mlx_lm import load

    from .loader import (
        _MLX_MODEL_FILE_TRUST,
        _ensure_qwen3_5_mtp_norm_sanitize,
        _install_mlx_model_file_guard,
    )

    # Teachers never opt into repository code, even inside a trusted student load.
    _install_mlx_model_file_guard()
    _ensure_qwen3_5_mtp_norm_sanitize()
    token = _MLX_MODEL_FILE_TRUST.set(False)
    try:
        teacher, teacher_tokenizer = load(model_name_or_path)
    finally:
        _MLX_MODEL_FILE_TRUST.reset(token)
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
    """``teacher_policy``: score the teacher as the student under it (the adapter-off base); ``teacher_model`` is then unused."""
    beta = float(getattr(args, "gkd_beta", 0.5))
    temperature = float(getattr(args, "gkd_temperature", 1.0))
    chunk_size = int(getattr(args, "gkd_chunk_size", DEFAULT_CHUNK_SIZE))
    validate_gkd_config(beta, temperature, getattr(args, "gkd_lmbda", 0.0))
    candidate_k = _candidate_k(getattr(args, "gkd_candidate_k", None), vocab_size)

    # <= max_seq_length - 1 positions; a one-chunk batch runs unchunked: budget the costlier.
    sequence_length = max(1, int(getattr(args, "max_seq_length", 512)) - 1)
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
        skip = bool(getattr(args, "gkd_skip_memory_preflight", False)),
    )

    hidden_route = None
    if student_model is not None:
        student_spec = _gkd_head_spec(student_model)
        teacher_spec = student_spec if teacher_policy is not None else _gkd_head_spec(teacher_model)
        if student_spec is not None and teacher_spec is not None:
            hidden_route = (student_spec, teacher_spec._replace(trainable = False))

    def teacher_of(model):
        return teacher_policy.activate(model) if teacher_policy is not None else nullcontext(teacher_model)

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
            loss_sum = _hidden_chunked_jsd_sum(beta, temperature, chunk_size, *hidden_route, candidate_k)
            loss = loss_sum(student_hidden, teacher_hidden, weights, student_head, teacher_head)[0]
            return loss, mask.sum()
        shifted_labels = mx.where(mask, mx.zeros_like(inputs), mx.full(inputs.shape, -100))
        with teacher_of(model) as teacher:
            teacher_logits = mx.stop_gradient(_model_logits(teacher(inputs)))
        student_logits = _model_logits(model(inputs))
        loss = generalized_jsd_loss(
            student_logits, teacher_logits, shifted_labels,
            beta = beta, temperature = temperature, chunk_size = chunk_size, candidate_k = candidate_k,
        )
        return loss, mask.sum()

    loss_fn._unsloth_gkd = True
    loss_fn._unsloth_gkd_hidden_route = hidden_route is not None
    return loss_fn
