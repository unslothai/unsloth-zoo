# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

try:
    import torch
except ImportError:
    # MLX is torch-free: keep torch optional so patch_tokenizer and get_chat_template work there.
    torch = None
import base64
import copy
import contextlib
import copyreg
import functools
import gc
import inspect
import io
import os
import numpy as np
import itertools
import datasets
import re

from .log import logger
from ._gc_passes import collect_garbage

__all__ = [
    "mean_of_trained_tokens",
    "add_new_tokens",
    "fix_untrained_tokens",
    "patch_tokenizer",
    "patch_processor_call",
]


def _maybe_inference_mode(func):
    """torch.inference_mode when torch is present; a plain passthrough on torch-free
    installs (MLX), where these torch-only helpers are never invoked."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if torch is None:
            return func(*args, **kwargs)
        with torch.inference_mode():
            return func(*args, **kwargs)
    return wrapper


@_maybe_inference_mode
def mean_of_trained_tokens(model, eps = 1e-16):
    """
    Llama-3 etc have untrained vectors (<|eot_id|>, <|start_header_id|>, ...)
    in the base model. Reset them to the mean of the trained tokens.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    # Read-only: no vocab x hidden clones.
    embedding_matrix = model.get_input_embeddings ().weight
    head = model.get_output_embeddings()

    indicator_untrained = (torch.amax(embedding_matrix, axis = 1) <= eps) & \
        (torch.amin(embedding_matrix, axis = 1) >= -eps)
    where_untrained = torch.where(indicator_untrained)[0]
    n_untrained = where_untrained.shape[0]
    n_trained = embedding_matrix.shape[0] - n_untrained

    sum_embedding = torch.sum(embedding_matrix, dtype = torch.float32, axis = 0)
    sum_embedding -= torch.sum(embedding_matrix[where_untrained], dtype = torch.float32, axis = 0)
    mean_embedding = sum_embedding / n_trained
    if head is None:
        return mean_embedding, None
    lm_head_matrix = head.weight
    sum_lm_head = torch.sum(lm_head_matrix, dtype = torch.float32, axis = 0)
    sum_lm_head -= torch.sum(lm_head_matrix[where_untrained], dtype = torch.float32, axis = 0)
    return mean_embedding, sum_lm_head / n_trained
pass


def _vocab_pad_multiple(pad_to_multiple_of = None):
    """Opt-in row alignment for grown embeddings: kwarg, else UNSLOTH_VOCAB_PAD_MULTIPLE, else off (None)."""
    if pad_to_multiple_of is None:
        import os
        env = os.environ.get("UNSLOTH_VOCAB_PAD_MULTIPLE", "").strip()
        if not env: return None
        try: pad_to_multiple_of = int(env)
        except ValueError:
            logger.warning(f"Unsloth: ignoring UNSLOTH_VOCAB_PAD_MULTIPLE={env!r} (not an integer).")
            return None
    elif type(pad_to_multiple_of) is not int:
        raise ValueError(f"Unsloth: pad_to_multiple_of must be an integer, got {pad_to_multiple_of!r}")
    return pad_to_multiple_of if pad_to_multiple_of > 1 else None
pass


def _round_up_vocab(n_rows, pad_to_multiple_of):
    if not pad_to_multiple_of: return n_rows
    return -(-n_rows // pad_to_multiple_of) * pad_to_multiple_of
pass


# On text config to survive save/load and reach vLLM: every pad row (vLLM biases these) and the subset Unsloth put in
# suppress_tokens; only that subset is released when a row becomes a token
_VOCAB_PAD_IDS_KEY = "unsloth_vocab_pad_ids"
_VOCAB_PAD_SUPPRESSED_KEY = "unsloth_vocab_pad_suppressed_ids"


def _vocab_pad_config(model):
    config = getattr(model, "config", None)
    get_text_config = getattr(config, "get_text_config", None)
    return get_text_config() if callable(get_text_config) else config
pass


def _set_or_drop(config, key, ids):
    if ids:
        setattr(config, key, ids)
    elif hasattr(config, key):
        delattr(config, key)
pass


def _suppress_padded_rows(model, start, end, now_valid = range(0), old_rows = None):
    """Alignment rows [start, end) have no token: keep HF generate from ever sampling them.
    Ids in `now_valid` were alignment rows of an earlier call and are real tokens now; only
    rows suppressed here are released, suppression the model or caller set is kept."""
    generation_config = getattr(model, "generation_config", None)
    if generation_config is None: return
    config = _vocab_pad_config(model)
    rows = list(getattr(config, _VOCAB_PAD_IDS_KEY, None) or []) if config is not None else []
    owned = getattr(config, _VOCAB_PAD_SUPPRESSED_KEY, None) if config is not None else None
    owned = list(owned) if owned is not None else list(rows)
    suppress = getattr(generation_config, "suppress_tokens", None) or []
    if suppress and not rows and len(now_valid) and config is not None and not hasattr(config, _VOCAB_PAD_IDS_KEY):
        # Legacy unrecorded rows are every row past the tokenizer, all suppressed; bound by pre-resize count.
        if old_rows is None:
            embeddings = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
            old_rows = getattr(getattr(embeddings, "weight", None), "shape", (0,))[0]
        legacy = range(now_valid.start, old_rows)
        if len(legacy) and set(legacy).issubset(suppress):
            rows = list(legacy)
            owned = list(legacy)
    pass
    if not rows and end <= start: return
    suppress = list(suppress)
    now_valid = set(now_valid)
    suppress = [i for i in suppress if not (i in now_valid and i in owned)]
    rows  = [i for i in rows  if i not in now_valid]
    owned = [i for i in owned if i not in now_valid]
    for i in range(start, end):
        if i not in rows: rows.append(i)
        if i not in suppress:
            suppress.append(i)
            owned.append(i)
    pass
    generation_config.suppress_tokens = suppress or None
    if config is not None:
        _set_or_drop(config, _VOCAB_PAD_IDS_KEY, rows)
        # Keep an empty ownership list beside remaining rows: dropping it would read as every row is ours.
        if rows: setattr(config, _VOCAB_PAD_SUPPRESSED_KEY, owned)
        else: _set_or_drop(config, _VOCAB_PAD_SUPPRESSED_KEY, owned)
    pass
pass


def _accepts_mean_resizing(model):
    # Remote-code models may override resize_token_embeddings with an older signature.
    try:
        params = inspect.signature(model.resize_token_embeddings).parameters
    except (TypeError, ValueError):
        return False
    return "mean_resizing" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
pass


def add_new_tokens(
    model,
    tokenizer,
    new_tokens = [],
    method = "mean",
    interpolation = 0.5,
    pad_to_multiple_of = None,
):
    """
    Resize the tokenizer and add new tokens to the model, excluding untrained
    tokens from the mean calculation.

    pad_to_multiple_of (or UNSLOTH_VOCAB_PAD_MULTIPLE) is opt-in: when the
    embedding has to grow, round its row count up to that multiple (e.g. 64).
    The tokenizer length is unchanged; the extra rows hold the trained mean,
    are never labels, and are added to generation_config.suppress_tokens so HF
    generate cannot emit them. They are also recorded as config.unsloth_vocab_pad_ids,
    which load_vllm reads to bias them out of vLLM sampling (vLLM ignores
    suppress_tokens). config.vocab_size becomes the padded row count.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    assert(isinstance(new_tokens, (list, tuple)))
    assert(len(new_tokens) > 0)
    assert(method == "mean" or method == "interpolation")
    assert(interpolation >= 0 and interpolation <= 1)

    # Vision models hand back a processor; its inner tokenizer owns the vocab.
    if not hasattr(tokenizer, "add_tokens") and hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer

    # Check if tokens already exist
    overlapping_tokens = set(new_tokens) & set(tokenizer.vocab.keys())
    if len(overlapping_tokens) != 0:
        print(
            f"Unsloth: You're adding new_tokens = {new_tokens}\n"\
            f"There are tokens which are overlapping = {list(overlapping_tokens)}\n"\
            f"We shall safely ignore these overlapping tokens."
        )
        new_tokens = [x for x in new_tokens if x not in overlapping_tokens]
    pass
    # add_tokens dedupes; a repeat here would shift every later interpolation row.
    new_tokens = list(dict.fromkeys(new_tokens))


    pieces = None
    if method == "interpolation":
        pieces = [tokenizer(token, add_special_tokens = False).input_ids for token in new_tokens]
    multiple = _vocab_pad_multiple(pad_to_multiple_of)
    # Already present, trained base vocab tokens need no trainable tables. Added tokens, untrained (all zero) rows
    # and a tokenizer that grew separately keep the old resize + train path.
    if not new_tokens and not _existing_tokens_need_training(model, tokenizer, overlapping_tokens):
        return
    _initialize_added_rows(model, len(tokenizer), None, multiple, pieces, interpolation, tokenizer, new_tokens)


def _existing_tokens_need_training(model, tokenizer, tokens, eps = 1e-16):
    head = model.get_output_embeddings()
    embedding_matrix = model.get_input_embeddings().weight
    rows = embedding_matrix.shape[0]
    if head is not None:
        rows = min(rows, head.weight.shape[0])
    if len(tokenizer) > rows:
        return True
    # An added token may come from a separate tokenizer.add_tokens into spare padded rows: indistinguishable from a
    # shipped one, so keep training as before.
    get_added_vocab = getattr(tokenizer, "get_added_vocab", None)
    if callable(get_added_vocab) and any(token in get_added_vocab() for token in tokens):
        return True
    vocab = tokenizer.get_vocab()
    ids = [vocab[token] for token in tokens if token in vocab]
    if not ids:
        return False
    with torch.no_grad():
        picked = embedding_matrix[ids]
        untrained = (torch.amax(picked, axis = 1) <= eps) & (torch.amin(picked, axis = 1) >= -eps)
    return bool(untrained.any())
pass


def _initialize_added_rows(model, old_length, new_vocab_length, pad_to_multiple_of, new_token_pieces, interpolation,
                           tokenizer = None, new_tokens = None):
    mean_embedding, mean_lm_head = mean_of_trained_tokens(model)
    mean_embedding = mean_embedding.to(torch.float32)
    if mean_lm_head is not None:
        mean_lm_head = mean_lm_head.to(torch.float32)

    old_input_embedding  = model.get_input_embeddings ().weight
    head = model.get_output_embeddings()
    old_output_embedding = head.weight if head is not None else None
    old_input_length  = old_input_embedding .shape[0]
    old_output_length = old_output_embedding.shape[0] if head is not None else old_input_length
    # Composite configs (Gemma3Config) keep vocab_size on text_config.
    text_config       = model.config.get_text_config()

    # Check for tied weights as well
    is_tied = head is not None and (
        old_input_embedding.data_ptr() == old_output_embedding.data_ptr() or getattr(model.config, "tie_word_embeddings", False)
    )

    if tokenizer is not None:
        tokenizer.add_tokens(new_tokens)
        new_vocab_length = len(tokenizer)
    # Embedding may be padded past the tokenizer vocab (Gemma3: 262208 rows vs 262145 tokens); never shrink it, grow
    # only on overflow; new_vocab_length already includes the new tokens, so do not add their count again
    resize_target = max(old_input_length, old_output_length, new_vocab_length)
    # Align only when the new tokens overflow the existing rows.
    old_rows = max(old_input_length, old_output_length)
    if pad_to_multiple_of is not None and resize_target > old_rows:
        resize_target = _round_up_vocab(resize_target, pad_to_multiple_of)
    pass
    # lm_head is resized too; grown rows are all overwritten, so skip HF's mean_resizing (fp32
    # copies and a d x d covariance) unless a grown row survives (input and output counts differ).
    grown_lo = min(old_input_length, old_output_length)
    written_hi = resize_target if (pad_to_multiple_of is not None and resize_target > max(old_rows, new_vocab_length)) \
        else new_vocab_length
    rows_all_overwritten = old_length <= grown_lo and written_hi >= resize_target
    # A biased lm_head (Phi) keeps the default: its new bias entries are never overwritten here, and mean_resizing
    # initialises them from the existing bias distribution.
    head_bias = getattr(head, "bias", None)
    del head
    if rows_all_overwritten and head_bias is None and _accepts_mean_resizing(model):
        model.resize_token_embeddings(resize_target, mean_resizing = False)
    else:
        model.resize_token_embeddings(resize_target)

    # A resize within spare vocab rows can keep the packed head; its weight is a fresh decode, so writes would be lost.
    head = model.get_output_embeddings()
    if new_vocab_length > old_length and getattr(head, "_unsloth_packed_lm_head", False):
        del old_output_embedding
        head.unsloth_densify(reason = "new vocabulary rows need a writable lm_head")

    # With method interpolation, new rows blend the mean embedding with the Word2Vec sum of the other vectors.
    embedding_matrix = model.get_input_embeddings ().weight
    lm_head_matrix   = head.weight if head is not None else None

    # Compare sizes against resize_target, not new_vocab_length: padded matrices keep their larger row count; the old
    # check either never fired (masking the silent shrink) or fired spuriously on padded models
    if embedding_matrix.shape[0] != resize_target:
        raise RuntimeError(
            "Unsloth: Embedding matrix size did not get resized properly. Please file a bug report!"
        )
    if lm_head_matrix is not None and lm_head_matrix.shape[0] != resize_target:
        raise RuntimeError(
            "Unsloth: LM Head matrix size did not get resized properly. Please file a bug report!"
        )
    if text_config.vocab_size    != resize_target:
        raise RuntimeError(
            "Unsloth: Model's config vocab_size did not get resized properly. Please file a bug report!"
        )
    pass
    # Inkling-2 sizes its lm_head by unpadded_vocab_size; Inkling cuts the logits of a padded lm_head to it.
    unpadded = getattr(text_config, "unpadded_vocab_size", None)
    if unpadded is not None and lm_head_matrix is not None:
        text_config.unpadded_vocab_size = resize_target if old_output_length == unpadded else max(unpadded, new_vocab_length)

    if new_token_pieces is not None:
        print(
            "Unsloth: You are using interpolation to add new tokens.\n"\
            f"We shall set new tokens = mean(embeddings)*{1-interpolation} + mean(new_tokens)*{interpolation}"
        )
        for j, input_ids in enumerate(new_token_pieces):
            # T5-style tokenizers split whitespace-only strings into no pieces; a mean of none is NaN.
            with torch.no_grad():
                for matrix, mean in ((embedding_matrix, mean_embedding), (lm_head_matrix, mean_lm_head)):
                    if matrix is None:
                        continue
                    piece_mean = matrix[input_ids].mean(axis = 0, dtype = torch.float32) if len(input_ids) else mean
                    matrix[old_length+j] = mean*(1-interpolation) + piece_mean*interpolation
    else:
        # Set only the new rows [old_length:new_vocab_length] to the mean; rows past new_vocab_length are the model's
        # alignment padding and must stay as shipped (the old [old_length:] slice overwrote them too)
        with torch.no_grad():
            embedding_matrix[old_length:new_vocab_length] = mean_embedding
            if lm_head_matrix is not None:
                lm_head_matrix[old_length:new_vocab_length] = mean_lm_head
    pass

    # Deterministic mean init for alignment rows (HF mean_resizing samples them randomly).
    pad_start = max(old_rows, new_vocab_length)
    padded = pad_to_multiple_of is not None and resize_target > pad_start
    if padded:
        with torch.no_grad():
            embedding_matrix[pad_start:resize_target] = mean_embedding
            if lm_head_matrix is not None:
                lm_head_matrix[pad_start:resize_target] = mean_lm_head
    # A later call reuses earlier alignment rows for its new tokens: those ids must not stay suppressed.
    _suppress_padded_rows(
        model, pad_start, resize_target if padded else pad_start, range(old_length, new_vocab_length),
        old_rows = old_rows,
    )
    pass

    # We set a flag to say we need to train embeddings
    internal_model = model
    while hasattr(internal_model, "model"):
        internal_model._need_to_train_embeddings = True
        internal_model = internal_model.model
    pass
    internal_model._need_to_train_embeddings = True

    # Config vocab_size must match the embedding and lm_head row count, so use resize_target not len(tokenizer) (they
    # differ when padded) or save_pretrained/from_pretrained hits a shape mismatch
    current_model = model
    while hasattr(current_model, "model") and hasattr(current_model, "config"):
        if hasattr(current_model.config, "vocab_size"):
            current_model.config.update({"vocab_size" : resize_target})
        current_model = current_model.model
    if hasattr(current_model, "model") and hasattr(current_model, "config"):
        if hasattr(current_model.config, "vocab_size"):
            current_model.config.update({"vocab_size" : resize_target})
    pass

    # Must re-tie lm_head and embed_tokens if they are tied, otherwise saving with save_model raises an error
    if is_tied: model.tie_weights()

    # Sparse adapters save only selected rows: replay this recipe on load instead of copying full matrices.
    history = getattr(model, "_unsloth_added_rows", None)
    if history is not None and new_vocab_length > old_length:
        history.append([old_rows, old_length, new_vocab_length, pad_to_multiple_of, new_token_pieces, float(interpolation)])

    # Clear deleted GPU items
    collect_garbage(after = torch.cuda.empty_cache)
    return
pass


# datasets' own Dataset.map(batched=True) default, so both paths allocate the same size.
_COUNT_INPUT_IDS_BATCH_SIZE = 1000


def _rows_lack_input_ids(train_dataset):
    """datasets.Dataset with no "input_ids" column and no custom transform (which could add one): still raw, and
    fetching a row decodes every column (images, audio) only to skip it."""
    # All Unsloth Zoo code licensed under LGPLv3
    if not isinstance(train_dataset, datasets.Dataset): return False
    try:
        if train_dataset.format.get("type") == "custom": return False
        return "input_ids" not in train_dataset.column_names
    except Exception:
        return False
pass


_COUNT_INPUT_IDS_ARROW_BATCH_ROWS = 10_000
# Ids gathered per bincount: bounds the copy of a batch split over many chunks (a shuffle is one chunk per row)
_COUNT_INPUT_IDS_ARROW_FLUSH_IDS = 1 << 20


def _count_input_ids_arrow(train_dataset, final_counts):
    """Counts input_ids straight from Arrow, skipping .map which builds Python lists of every column of every row.
    Returns False (counting nothing) whenever the result could differ from the .map path; caller then falls back."""
    # All Unsloth Zoo code licensed under LGPLv3
    if type(train_dataset) is not datasets.Dataset: return False
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        dataset_format = train_dataset.format
        if dataset_format.get("type") == "custom": return False
        columns = dataset_format.get("columns")
        if columns is not None and "input_ids" not in columns: return False
        if "input_ids" not in train_dataset.column_names: return False
        counts = np.zeros(len(final_counts), dtype = np.int64)
        pending, n_pending = [], 0
        def flush():
            ids = pending[0] if len(pending) == 1 else np.concatenate(pending)
            pending.clear()
            if int(ids.min()) < 0 or int(ids.max()) >= len(final_counts): return False
            counts[:] += np.bincount(ids.astype(np.int64, copy = False), minlength = len(final_counts))
            return True
        # iter honours select / shuffle / filter indices; flatten per chunk, a whole-batch to_numpy copies the batch.
        for batch in train_dataset.select_columns(["input_ids"]).with_format("arrow").iter(batch_size = _COUNT_INPUT_IDS_ARROW_BATCH_ROWS):
            column = batch["input_ids"]
            if column.null_count != 0: return False
            if not (pa.types.is_list(column.type) or pa.types.is_large_list(column.type)): return False
            if not pa.types.is_integer(column.type.value_type): return False
            for chunk in column.chunks:
                flat = pc.list_flatten(chunk)
                if flat.null_count != 0: return False
                # Sliced to the flush capacity: one in-memory chunk can hold the whole batch.
                start = 0
                while start < len(flat):
                    take = min(len(flat) - start, _COUNT_INPUT_IDS_ARROW_FLUSH_IDS - n_pending)
                    pending.append(flat.slice(start, take).to_numpy())
                    n_pending += take
                    start += take
                    if n_pending >= _COUNT_INPUT_IDS_ARROW_FLUSH_IDS:
                        if not flush(): return False
                        n_pending = 0
                pass
            pass
        pass
        if pending and not flush(): return False
    except Exception:
        return False
    final_counts += counts
    return True
pass


def _count_input_ids(train_dataset, mapping):
    """Only .map is datasets specific; a plain list of rows gets this far. A row with no
    "input_ids" is skipped, as in the checks above."""
    # All Unsloth Zoo code licensed under LGPLv3
    if _rows_lack_input_ids(train_dataset): return
    if hasattr(train_dataset, "map"):
        train_dataset.map(mapping, batched = True, desc = "Counting untrained tokens")
        return
    pass
    # Chunking is exact (map(batched=True) already batches); avoids an O(total tokens) array.
    batch = []
    for row in train_dataset:
        if "input_ids" not in row: continue
        batch.append(row["input_ids"])
        if len(batch) >= _COUNT_INPUT_IDS_BATCH_SIZE:
            mapping({"input_ids" : batch})
            batch = []
        pass
    pass
    if batch: mapping({"input_ids" : batch})
pass


def _requires_arguments(method):
    """True only when binding zero arguments fails. Unreadable metadata counts as callable."""
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError, AttributeError):
        # signature() also raises TypeError for unreadable metadata, so only bind() failing (not the lookup) proves the arguments don't fit
        return False
    try:
        signature.bind()
    except TypeError:
        return True
    return False
pass


_LANGUAGE_CORE_NAMES = frozenset(("language_model", "thinker", "text_model"))


def _get_embedding_modules(model):
    """(input embeddings, lm_head) through headless wrappers (Nemotron-3-Nano-Omni); only arg-requiring or NotImplementedError accessors read as None."""
    def _own(module, name):
        getter = getattr(module, name, None)
        if not callable(getter): return None
        if _requires_arguments(getter): return None
        try: return getter()
        except NotImplementedError: return None
    embeddings = _own(model, "get_input_embeddings")
    lm_head    = _own(model, "get_output_embeddings")
    if lm_head is None:
        candidates = []
        for name, module in model.named_modules():
            if module is model: continue
            nested_head = _own(module, "get_output_embeddings")
            if nested_head is None: continue
            candidates.append((name, nested_head, _own(module, "get_input_embeddings")))
        # Prefer the head beside the top-level embeddings: first-registered may be a vision decoder (silently corrupted).
        for _, nested_head, nested_embeddings in candidates:
            if embeddings is not None and nested_embeddings is embeddings:
                return embeddings, nested_head
        # Several heads (Qwen3-Omni: thinker, talker.code_predictor): only a language-model name disambiguates, else skip.
        if len(candidates) > 1:
            candidates = [c for c in candidates if c[0].rsplit(".", 1)[-1] in _LANGUAGE_CORE_NAMES]
        if len(candidates) == 1:
            _, lm_head, nested_embeddings = candidates[0]
            if nested_embeddings is not None: embeddings = nested_embeddings
    return embeddings, lm_head
pass


def _dtensor_type():
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        try:
            from torch.distributed._tensor import DTensor
        except Exception:
            return None
    return DTensor
pass


@contextlib.contextmanager
def _gathered_dtensor_weights(model, weights):
    """FSDP2 DTensor weights cannot be sliced under inference mode. Swap in full copies (all-gather:
    every rank must call this), then copy each rank's shard back into the same DTensor."""
    # All Unsloth Zoo code licensed under LGPLv3
    owners = []
    for module in model.modules():
        for name, param in list(module._parameters.items()):
            if param is not None and any(param is w for w in weights):
                owners.append((module, name, param))
    full = {}
    with torch.inference_mode(False):
        for weight in weights:
            if id(weight) not in full:
                copy = weight.detach().full_tensor().clone()
                full[id(weight)] = (weight, torch.nn.Parameter(copy, requires_grad = weight.requires_grad))
        for module, name, param in owners:
            module._parameters[name] = full[id(param)][1]
    try:
        yield
    finally:
        with torch.inference_mode(False), torch.no_grad():
            for module, name, param in owners:
                module._parameters[name] = param
            try:
                from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
            except ImportError:  # torch 2.4: only the private namespace has it
                from torch.distributed._tensor._utils import compute_local_shape_and_global_offset
            for weight, copy in full.values():
                shape, offset = compute_local_shape_and_global_offset(
                    copy.shape, weight.device_mesh, weight.placements
                )
                index = tuple(slice(o, o + n) for o, n in zip(offset, shape))
                weight.to_local().copy_(copy.data[index])
pass


def _storage_free(t):
    # Pipeline stand-in for a matrix another rank holds: one element expanded.
    return t.dim() > 0 and t.numel() > 1 and not any(t.stride())


_PER_STAGE_MARK = "_unsloth_pp_preload"


def _per_stage_pipeline(model):
    # Use the loader's mark (shared by all ranks), never local stand-ins: a rank may hold both matrices.
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()):
        return False
    return any(_PER_STAGE_MARK in module.__dict__ for module in model.modules())


def _and_over_ranks(mask, split):
    if not split:
        return mask
    import torch.distributed as dist
    backend = str(dist.get_backend()).lower()
    device = torch.device("cuda", torch.cuda.current_device()) if "nccl" in backend else torch.device("cpu")
    out = mask.to(device = device, dtype = torch.uint8)
    dist.all_reduce(out, op = dist.ReduceOp.MIN)
    return out.to(device = mask.device, dtype = torch.bool)


def _undecorated(module):
    while getattr(module, "base_layer", None) is not None: module = module.base_layer
    return module


@contextlib.contextmanager
def _loaded_offloaded_weights(modules):
    """The modules hold their real weights in RAM inside, and accelerate's empty ones again after; yields False if not."""
    from accelerate.hooks import AlignDevicesHook
    loaded = []
    # Outside inference mode: the parameters put back afterwards take part in training.
    with torch.inference_mode(False):
        try:
            for module in modules:
                hook = getattr(module, "_hf_hook", None)
                if not isinstance(hook, AlignDevicesHook) or not hook.offload: continue
                loaded.append((module, hook, hook.execution_device))
                hook.execution_device = "cpu"
                hook.pre_forward(module)
            yield all(module.weight.device.type != "meta" for module in modules)
        finally:
            for module, hook, device in reversed(loaded):
                hook.post_forward(module, None)
                hook.execution_device = device


@_maybe_inference_mode
def fix_untrained_tokens(model, tokenizer, train_dataset, IGNORED_TOKENIZER_NAMES = [], eps = 1e-16):
    """
    Llama-3 etc have untrained vectors (<|eot_id|>, <|start_header_id|>, ...)
    in the base model. Reset them to the mean of the trained tokens.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    # Not every checkpoint has a single embedding to reset, and `hasattr` does not
    # say so: transformers' base get_input_embeddings raises NotImplementedError
    # for composite models (Qwen3-Omni), and remote code can declare a signature
    # that cannot be called (stepfun-ai/Step-3.7-Flash).
    embeddings, lm_head = _get_embedding_modules(model)
    from unsloth_zoo.fused_losses.packed_head import lm_head_weight_meta, packed_lm_head
    packed_head = packed_lm_head(lm_head) is not None
    if embeddings is None or lm_head is None or getattr(embeddings, "weight", None) is None or \
        (not packed_head and getattr(lm_head, "weight", None) is None):
        # Warning, not info: the logger sits at WARNING by default and this run
        # just lost the NaN guard.
        logger.warning(
            f"Unsloth: Skipping the untrained token fix for "
            f"{type(model).__name__}, which does not expose a single input "
            f"embedding."
        )
        return
    # Case-insensitive; before the gathers below so every rank skips the collectives together.
    model_name = model.config._name_or_path
    ignored_tokenizer_names = {
        name.lower() for name in IGNORED_TOKENIZER_NAMES
    }
    if model_name is not None and model_name.lower() in ignored_tokenizer_names:
        return
    pass
    # DeepSpeed ZeRO-3 partitioned the weights to empty placeholders: gather them outside inference mode
    # (all-gather writes param.data) and let rank 0's reset reach every partition (unsloth#225).
    partitioned = []
    for weight in (embeddings.weight, lm_head_weight_meta(lm_head)):
        status = getattr(getattr(weight, "ds_status", None), "name", None)
        if status == "NOT_AVAILABLE" and all(weight is not w for w in partitioned):
            partitioned.append(weight)
    if partitioned:
        import deepspeed
        with torch.inference_mode(False), \
            deepspeed.zero.GatheredParameters(partitioned, modifier_rank = 0), torch.inference_mode():
            return fix_untrained_tokens(model, tokenizer, train_dataset, IGNORED_TOKENIZER_NAMES, eps)
    DTensor = _dtensor_type()
    sharded = [w for w in (embeddings.weight, lm_head_weight_meta(lm_head))
               if DTensor is not None and isinstance(w, DTensor)]
    if sharded:
        with _gathered_dtensor_weights(model, sharded):
            return fix_untrained_tokens(model, tokenizer, train_dataset, IGNORED_TOKENIZER_NAMES, eps)
    offloaded = [_undecorated(m) for m in (embeddings, lm_head) if not getattr(m, "_unsloth_packed_lm_head", False)
                 and getattr(m.weight, "is_meta", False)]
    if offloaded:
        # accelerate keeps them in RAM or on disk and leaves an empty weight in the module.
        with _loaded_offloaded_weights(offloaded) as loaded:
            if loaded:
                with torch.inference_mode():
                    return fix_untrained_tokens(model, tokenizer, train_dataset, IGNORED_TOKENIZER_NAMES, eps)
        logger.warning("Unsloth: Skipping the untrained token fix: the embedding or lm_head has no weights to read.")
        return
    embedding_matrix = embeddings.weight
    if packed_head:
        meta = lm_head.unsloth_weight_meta()
        lm_head_matrix = torch.empty((), dtype = meta.dtype, device = meta.device).expand(
            int(lm_head.out_features), int(lm_head.in_features))
    else:
        lm_head_matrix = lm_head.weight
    chat_template = getattr(tokenizer, "chat_template", None)
    tokenizer = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer

    # Sometimes the sizes can be different like in vision models
    # Ie <image> is in input, but not in output
    min_size = min(embedding_matrix.shape[0], lm_head_matrix.shape[0])
    embedding_matrix = embedding_matrix[:min_size]
    lm_head_matrix   = lm_head_matrix  [:min_size]
    embedding_free = _storage_free(embedding_matrix)
    if packed_head:
        # lm_head_matrix is a zero-stride stand-in that _storage_free reports as free; check the packed storage.
        packed_storage = getattr(lm_head, "_parameters", {}).get("weight_packed", None)
        lm_head_free = packed_storage is not None and _storage_free(packed_storage)
    else:
        lm_head_free = _storage_free(lm_head_matrix)
    split = _per_stage_pipeline(model)
    if (embedding_free or lm_head_free) and not split:
        logger.warning(
            "Unsloth: Skipping the untrained token fix: this process holds only part of the embedding / "
            "lm_head and no per-stage pipeline group to judge the rest with."
        )
        return

    if embedding_free:
        indicator_untrained1 = torch.ones(min_size, dtype = torch.bool, device = embedding_matrix.device)
    else:
        indicator_untrained1 = (torch.amax(embedding_matrix, axis = 1) <= eps) & \
            (torch.amin(embedding_matrix, axis = 1) >= -eps)
    indicator_untrained1 = _and_over_ranks(indicator_untrained1, split)

    if lm_head_free:
        indicator_untrained2 = torch.ones(min_size, dtype = torch.bool, device = lm_head_matrix.device)
    elif packed_head:
        lm_head_where = torch.where(indicator_untrained1)[0]
        rows = lm_head.unsloth_gather_rows(lm_head_where.to(meta.device)).float() if lm_head_where.numel() else \
            torch.zeros((0, lm_head_matrix.shape[1]))
        zero = ((torch.amax(rows, axis = 1) <= eps) & (torch.amin(rows, axis = 1) >= -eps)).cpu()
        lm_head_bad = rows.cpu().numpy().round(3)
        del rows
        from collections import Counter
        counter = Counter(hash(row.data.tobytes()) for row in lm_head_bad)
        repeated = torch.tensor([counter[hash(row.data.tobytes())] >= 2 for row in lm_head_bad], dtype = torch.bool)
        indicator_untrained2 = torch.zeros(min_size, dtype = torch.bool)
        indicator_untrained2[lm_head_where.cpu()[zero | repeated]] = True
    else:
        # Does NOT work for Llama 3.1!!
        indicator_untrained2 = (torch.amax(lm_head_matrix, axis = 1) <= eps) & \
            (torch.amin(lm_head_matrix, axis = 1) >= -eps)

        # We instead check for repeated vectors
        lm_head_where = torch.where(indicator_untrained1)[0]
        lm_head_bad = lm_head_matrix[lm_head_where.to(lm_head_matrix.device)]
        lm_head_bad = lm_head_bad.cpu().float().numpy().round(3)
        from collections import Counter
        counter = Counter()
        for row in lm_head_bad: counter[hash(row.data.tobytes())] += 1
        counter = Counter({k: c for k, c in counter.items() if c >= 2})

        lm_head_where = lm_head_where.cpu().numpy()
        final_bad_lm_head = []
        for j, row in enumerate(lm_head_bad):
            if hash(row.data.tobytes()) in counter:
                final_bad_lm_head.append(lm_head_where[j])
        indicator_untrained2 = indicator_untrained2 | torch.zeros_like(indicator_untrained2)
        indicator_untrained2[final_bad_lm_head] = True
    indicator_untrained2 = _and_over_ranks(indicator_untrained2, split)

    indicator_untrained = indicator_untrained1.to("cpu") & indicator_untrained2.to("cpu")

    special_tokens = (
        "bos_token",
        "eos_token",
        "unk_token",
        "sep_token",
        "pad_token",
        "cls_token",
        "mask_token",
    )
    for special_token in special_tokens:
        if hasattr(tokenizer, special_token + "_id"):
            token_id = getattr(tokenizer, special_token + "_id")
            if token_id is not None and token_id < indicator_untrained.shape[0]:
                indicator_untrained[token_id] = False
        pass
    pass
    
    where_untrained = torch.where(indicator_untrained)[0]
    n_untrained = where_untrained.shape[0]
    n_trained = embedding_matrix.shape[0] - n_untrained

    where_untrained = where_untrained.tolist()
    if len(where_untrained) == 0: return

    
    where_untrained_set = frozenset(where_untrained)
    actual_bad_tokens = tokenizer.convert_ids_to_tokens(where_untrained)
    actual_bad_tokens = [x for x in actual_bad_tokens if x is not None]

    if_bad_first  = False
    if_bad_second = False
    if chat_template is not None:
        if_bad_first = any(x in chat_template for x in actual_bad_tokens)
    pass

    if isinstance(train_dataset, datasets.IterableDataset):
        return

    # Check the first 250, last 250 input_ids; raw rows would all be skipped, so read none
    size_dataset = 0 if _rows_lack_input_ids(train_dataset) else len(train_dataset)
    size = min(size_dataset, 250)
    for j in range(size):
        input_ids = train_dataset[j]
        if "input_ids" in input_ids:
            input_ids = input_ids["input_ids"]
            if_bad = not where_untrained_set.isdisjoint(input_ids)
            if if_bad:
                if_bad_second = True
                break
            pass
        pass
    pass

    if not if_bad_second:
        left = max(size_dataset-250, 0)
        for j in range(left, size_dataset):
            input_ids = train_dataset[j]
            if "input_ids" in input_ids:
                input_ids = input_ids["input_ids"]
                if_bad = not where_untrained_set.isdisjoint(input_ids)
                if if_bad:
                    if_bad_second = True
                    break
                pass
            pass
        pass
    pass

    if not if_bad_first and not if_bad_second: return

    bad_not_trainable = False
    if not embedding_matrix.requires_grad: bad_not_trainable = True
    if not lm_head_matrix  .requires_grad: bad_not_trainable = True

    if bad_not_trainable:

        final_bad_items = []
        which_locations = []

        size = min(size_dataset, 250)
        for j in range(size):
            input_ids = train_dataset[j]
            if "input_ids" in input_ids:
                input_ids = input_ids["input_ids"]
                for item in input_ids:
                    if item in where_untrained_set:
                        final_bad_items.append(item)
                        which_locations.append(j)
            pass
        pass

        left = max(size_dataset-250, 0)
        for j in range(left, size_dataset):
            input_ids = train_dataset[j]
            if "input_ids" in input_ids:
                input_ids = input_ids["input_ids"]
                for item in input_ids:
                    if item in where_untrained_set:
                        final_bad_items.append(item)
                        which_locations.append(j)
            pass
        pass

        # If no bad tokens, possibly chat template itself has issues?
        if len(final_bad_items) == 0:
            size = min(size_dataset, 2000)
            for j in range(size):
                input_ids = train_dataset[j]
                if "input_ids" in input_ids:
                    input_ids = input_ids["input_ids"]
                    for item in input_ids:
                        if item in where_untrained_set:
                            final_bad_items.append(item)
                            which_locations.append(j)
                pass
            pass

            left = max(size_dataset-2000, 0)
            for j in range(left, size_dataset):
                input_ids = train_dataset[j]
                if "input_ids" in input_ids:
                    input_ids = input_ids["input_ids"]
                    for item in input_ids:
                        if item in where_untrained_set:
                            final_bad_items.append(item)
                            which_locations.append(j)
                pass
            pass
            # Most likely false signal!
            if len(final_bad_items) == 0: return
        pass

        token_ids = list(set(final_bad_items))
        tokens = tokenizer.decode(token_ids)
        raise ValueError(
            f'Unsloth: Untrained tokens in rows [{list(set(which_locations))}] found.\n'\
            f"The token ids are [{token_ids}] and tokens are [{tokens}].\n"\
            f"The issue is the embed_tokens & lm_head not trainable, which will cause NaNs. "\
            'Restart then add `embed_tokens` & `lm_head` to '\
            '`FastLanguageModel.get_peft_model(target_modules = [..., "embed_tokens", "lm_head",]). `'\
            'Are you using the `base` model? Instead, use the `instruct` version to silence this warning.',
        )
    pass

    final_counts = np.zeros(max(len(tokenizer), embedding_matrix.shape[0]), dtype = np.int64)
    def mapping(examples):
        input_ids = examples["input_ids"]
        counter = np.fromiter(itertools.chain.from_iterable(input_ids), dtype = np.int32)
        np.add.at(final_counts, counter, 1)
    pass
    if not _count_input_ids_arrow(train_dataset, final_counts):
        _count_input_ids(train_dataset, mapping)

    sum_embedding = torch.sum(embedding_matrix, dtype = torch.float32, axis = 0)
    sum_lm_head   = torch.sum(lm_head_matrix,   dtype = torch.float32, axis = 0)

    sum_embedding -= torch.sum(embedding_matrix[where_untrained], dtype = torch.float32, axis = 0)
    sum_lm_head   -= torch.sum(lm_head_matrix  [where_untrained], dtype = torch.float32, axis = 0)

    mean_embedding = (sum_embedding / n_trained)
    mean_lm_head   = (sum_lm_head   / n_trained)

    # Scale each to be equal to 1/max_frequency. Also set some to 0 if none seen
    scaling = final_counts[where_untrained] / max(final_counts.max(), 1)
    scaling = torch.tensor(scaling, device = mean_embedding.device).unsqueeze(1)
    mean_embedding = mean_embedding.repeat((n_untrained, 1,)) * scaling
    mean_lm_head   = mean_lm_head  .repeat((n_untrained, 1,)) * scaling
    where_null = scaling.ravel() == 0
    mean_embedding[where_null] = 0
    mean_lm_head  [where_null] = 0

    print(
        "Unsloth: Setting embed_tokens & lm_head untrained tokens to "\
        "mean(trained) to counteract NaNs during training."
    )
    if not embedding_free:
        embedding_matrix[where_untrained] = mean_embedding.to(embedding_matrix.dtype)
    if not lm_head_free:
        lm_head_matrix  [where_untrained] = mean_lm_head  .to(lm_head_matrix  .dtype)

    collect_garbage(after = torch.cuda.empty_cache)
    pass
    return
pass


# Pad-token repair lives in the shared pad_token module (single source of truth for unsloth and unsloth-zoo); re-exported here for backwards compatibility.
from .pad_token import (
    fix_pad_token,
    POSSIBLE_RESERVED_TOKENS,
    VISION_RESERVED_TOKENS,
)

@_maybe_inference_mode
def patch_tokenizer(model, tokenizer):
    """
        Set a sensible pad_token when missing (Phi3 -> <|placeholder...,
        Llama-3 -> <|reserved..., Llama-2 -> <unk>) and ensure it differs from
        eos_token so the loss does not ignore it.
        Fixes https://github.com/unslothai/unsloth/issues/5
    """
    # All Unsloth Zoo code licensed under LGPLv3

    # Guard against None tokenizer (e.g., some VLM processors without tokenizer)
    if tokenizer is None:
        return model, tokenizer

    original_tokenizer = tokenizer

    # Auto-apply chat template when a conversation is passed instead of a string
    if hasattr(tokenizer, "image_processor") and hasattr(tokenizer, "apply_chat_template"):
        patch_processor_call(tokenizer)

    if hasattr(tokenizer, "tokenizer"):
        inner = tokenizer.tokenizer
        if inner is None:
            # Processor exists but inner tokenizer is None - return as-is
            return model, original_tokenizer
        tokenizer = inner

    # Heals bad/missing pad_token via the shared pad_token module: picks a reserved pad-like vocab token (text-only
    # models never reuse a vision token) or adds one and raises if none exists; stamps model.config / generation_config
    # pad_token_id when it changes; fixes unsloth issues 5 and 4104
    model_config = getattr(model, "config", None)
    result = fix_pad_token(original_tokenizer, model = model, model_config = model_config)

    # No-op case: the tokenizer already had a valid pad_token, but model config may still lack pad_token_id, so copy it across.
    if not result["changed"] and model is not None and model_config is not None:
        if getattr(model_config, "pad_token_id", None) is None:
            pad_token_id = getattr(tokenizer, "pad_token_id", None)
            model.config.update({"pad_token_id" : pad_token_id})
            if getattr(model, "generation_config", None) is not None:
                model.generation_config.update(pad_token_id = pad_token_id)
    pass

    if model is not None:
        if getattr(model, "generation_config", None) is not None:
            if hasattr(model.config, "max_position_embeddings"):
                model.generation_config.update(max_length = model.config.max_position_embeddings)
    pass

    return model, original_tokenizer
pass


def _is_conversation_format(text):
    """Return True if text is conversation format (list of dicts with 'role')."""
    # All Unsloth Zoo code licensed under LGPLv3
    if not isinstance(text, list):
        return False
    if len(text) == 0:
        return False
    first = text[0]
    if isinstance(first, dict) and "role" in first:
        return True
    return False
pass


def _patched_processor_reduce_ex(self, protocol):
    # All Unsloth Zoo code licensed under LGPLv3
    # Patched class is not importable by name, so pickle as the stock class (spawn workers, AsyncGRPO).
    state = dict(self.__dict__)
    state.pop("_unsloth_patched_call", None)
    # copyreg.__newobj__ insists on the instance's own class; _reconstructor does not.
    return (copyreg._reconstructor, (type(self)._unsloth_original_class, object, None), state)
pass


def _patched_processor_copy(self):
    # All Unsloth Zoo code licensed under LGPLv3
    # In-process copies keep the patched class (__reduce_ex__ would drop it).
    new = type(self).__new__(type(self))
    new.__dict__.update(self.__dict__)
    return new
pass


def _patched_processor_deepcopy(self, memo):
    # All Unsloth Zoo code licensed under LGPLv3
    new = type(self).__new__(type(self))
    memo[id(self)] = new
    for key, value in self.__dict__.items():
        new.__dict__[key] = copy.deepcopy(value, memo)
    return new
pass


_IMAGE_FILE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".avif", ".heic")


def _is_plain_text(value):
    """True for a string (or list of strings) transformers' image loader refuses: not a URL, a file, a data URI
    or base64 image bytes. A list is judged by its first string, the one the loader reads first."""
    # All Unsloth Zoo code licensed under LGPLv3
    if isinstance(value, (list, tuple)):
        if len(value) == 0 or not all(isinstance(item, str) for item in value):
            return False
        value = value[0]
    elif not isinstance(value, str):
        return False
    if value.startswith(("http://", "https://", "data:image/")):
        return False
    # A mistyped image path keeps the loader's error.
    name = value.strip()
    if name.lower().endswith(_IMAGE_FILE_SUFFIXES) and not any(c.isspace() for c in name):
        return False
    try:
        if os.path.isfile(value):
            return False
    except (OSError, ValueError):
        pass
    try:
        from PIL import Image
        with Image.open(io.BytesIO(base64.decodebytes(value.encode()))):
            return False
    except Exception:
        return True


def patch_processor_call(processor):
    """
    Patch processor's __call__ to auto-apply the chat template when text is in
    conversation format. VLM processors (e.g. Qwen3VL) expect a string; passing
    a list of dicts otherwise raises
    `AttributeError: 'dict' object has no attribute 'replace'`.

    Also lets the tokenizer call `tokenizer([prompt], return_tensors = "pt")` work on
    images-first processors (Gemma 4, Qwen3.5), where the prompt lands in `images` and
    raises `ValueError: Incorrect image source`.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    if not hasattr(processor, "apply_chat_template"):
        return processor

    if hasattr(processor, "_unsloth_patched_call"):
        return processor

    original_call = processor.__class__.__call__
    # Positional order differs per processor: Qwen3-Omni takes (text, images, ...).
    try:
        parameters = list(inspect.signature(original_call).parameters.values())[1:]
    except (TypeError, ValueError):
        parameters = []
    text_index = next(
        (i for i, p in enumerate(parameters)
         if p.name == "text" and p.kind is p.POSITIONAL_OR_KEYWORD),
        None,
    )
    images_index = next(
        (i for i, p in enumerate(parameters)
         if p.name == "images" and p.kind is p.POSITIONAL_OR_KEYWORD),
        None,
    )
    images_first = (
        text_index is not None and images_index is not None and images_index < text_index
    )

    def patched_call(self, *args, **kwargs):
        args = list(args)
        text_in_args = text_index is not None and text_index < len(args)
        text = args[text_index] if text_in_args else kwargs.get("text")
        if (
            text is None
            and images_first
            and images_index < len(args)
            # Only tensor calls: as lists a processor differs from a tokenizer ([[ids]] for one string, Gemma 4 pads).
            and kwargs.get("return_tensors") is not None
            and _is_plain_text(args[images_index])
        ):
            # tokenizer([prompt], return_tensors = "pt"): text that cannot be an image, with no text given.
            text, args[images_index] = args[images_index], None
            if text_in_args:
                args[text_index] = text
            else:
                kwargs["text"] = text
        if text is not None and _is_conversation_format(text):
            add_generation_prompt = kwargs.pop("add_generation_prompt", True)
            text = self.apply_chat_template(
                text,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
            if text_in_args:
                args[text_index] = text
            else:
                kwargs["text"] = text
        return original_call(self, *args, **kwargs)

    # Patch via a dynamic subclass reusing the original class name so save_pretrained writes the correct processor_class (fixes issue 4085).
    original_class = processor.__class__
    patched_class = type(
        original_class.__name__,
        (original_class,),
        {
            "__call__": patched_call,
            "__module__": original_class.__module__,
            "__qualname__": original_class.__qualname__,
            "_unsloth_original_class": original_class,
            "__reduce_ex__": _patched_processor_reduce_ex,
            "__copy__": _patched_processor_copy,
            "__deepcopy__": _patched_processor_deepcopy,
        }
    )
    processor.__class__ = patched_class

    processor._unsloth_patched_call = True
    return processor


# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
