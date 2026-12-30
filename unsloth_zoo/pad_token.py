# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Repairs a missing or bad pad_token: pad == eos makes the loss ignore real pads, so models never learn to stop."""

import contextlib

__all__ = [
    "POSSIBLE_RESERVED_TOKENS",
    "VISION_RESERVED_TOKENS",
    "fix_pad_token",
]

# Candidate pad tokens by priority; exact or prefix match; closed tokens beat open prefixes.
POSSIBLE_RESERVED_TOKENS = (
    "<|finetune_right_pad_id|>",  # Llama-3.1
    "<|finetune_right_pad|>",     # Llama-4
    "<pad>",                      # Mistral Nemo, Gemma
    "[PAD]",                      # Kimi K2
    "<PAD>",                      # Cohere
    "<|endoftext|>",              # Qwen / GPT text pad
    "<fim_pad>",                  # Granite
    "<｜▁pad▁｜>",                # DeepSeek R1
    "[MASK]",                     # GLM
    "<|reserved",                 # Llama-3
    "<|placeholder",              # Phi-3
    "<|dummy_",                   # Phi-4
    "[control",                   # Mistral type models
    "|<EXTRA_TOKENS_",            # Molmo
    "<SPECIAL_",                  # Pixtral
    "<unused",                    # PaliGemma
    "<|EOT|>",                    # DeepSeek Prover
    "<|reject-unknown|>",         # Red Note
    # <|endofprompt|> (Phi-4 mini) is left out: it clashes with GPT-OSS.
)

# Modality pad tokens are valid pads on any model, tried after the curated families.
_MODALITY_PAD_TOKENS = (
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
)
# Re-exported for backwards compatibility; not used to reject pads.
VISION_RESERVED_TOKENS = frozenset(_MODALITY_PAD_TOKENS)

_CLOSERS = (">", "|>", "]", ")")
_MANUAL_PAD_TOKEN = "<｜PAD▁TOKEN｜>"


def _token_content(token):
    # AddedToken on transformers 5.x exposes .content; slow tokenizers use str.
    content = getattr(token, "content", None)
    return content if isinstance(content, str) else str(token)


def _is_pad_named(token):
    """Requires brackets, not the unreliable `.special` flag: Qwen marks <|fim_pad|> non-special."""
    content = _token_content(token)
    return ("pad" in content.lower()
            and content.startswith(("<", "[")) and content.endswith(_CLOSERS))


def _resolve_inner(tokenizer):
    inner = getattr(tokenizer, "tokenizer", None)
    return inner if inner is not None else tokenizer


def _display_name(model, model_config, inner):
    for source in (model_config, getattr(model, "config", None), inner):
        name = getattr(source, "_name_or_path", None) or getattr(source, "name_or_path", None)
        if name:
            return name
    return "Model"


def _eos_id_set(*values):
    """Do not pass the generation_config stop list: valid pads such as Qwen's <|endoftext|> appear there."""
    ids = set()
    for value in values:
        if type(value) is int:
            ids.add(value)
        elif isinstance(value, (list, tuple, set, frozenset)):
            ids.update(v for v in value if type(v) is int)
    return ids


def _text_vocab_size(cfg):
    """Composite configs may size `vocab_size` for something else (Sesame CSM: the audio codebook)."""
    if cfg is None:
        return None
    text_cfg = getattr(cfg, "text_config", None)
    for source, attr in ((text_cfg, "vocab_size"), (cfg, "text_vocab_size")):
        if source is None:
            continue
        value = getattr(source, attr, None)
        if type(value) is int and value > 0:
            return value
    value = getattr(cfg, "vocab_size", None)
    return value if type(value) is int else None


def _classify_bad_pad(inner, vocab_size):
    """Only the tokenizer's own eos makes a pad bad: Qwen's <|endoftext|> pad is also a generation stop id."""
    if not hasattr(inner, "pad_token"):
        return None
    pad = inner.pad_token
    if pad is None:
        return "missing"
    eos = getattr(inner, "eos_token", None)
    if eos is not None and pad == eos:
        return "equals_eos"
    pad_id, eos_id = getattr(inner, "pad_token_id", None), getattr(inner, "eos_token_id", None)
    if pad_id is not None and eos_id is not None and pad_id == eos_id:
        return "equals_eos"
    if vocab_size is not None and pad_id is not None and pad_id >= vocab_size:
        return "out_of_range"
    return None


def _config_declared_pad(inner, cfg, eos_token, eos_token_ids, vocab_size):
    """Reuse the config's declared pad id: Whisper-large-v3 declares a valid one while its tokenizer has pad == eos."""
    if cfg is None:
        return None
    pad_token_id = getattr(cfg, "pad_token_id", None)
    if type(pad_token_id) is not int or pad_token_id < 0:
        return None
    if vocab_size is not None and pad_token_id >= vocab_size:
        return None
    if pad_token_id in eos_token_ids:
        return None

    convert_ids_to_tokens = getattr(inner, "convert_ids_to_tokens", None)
    convert_tokens_to_ids = getattr(inner, "convert_tokens_to_ids", None)
    if not callable(convert_ids_to_tokens) or not callable(convert_tokens_to_ids):
        return None
    try:
        candidate = convert_ids_to_tokens(pad_token_id)
        # Unstable ids are rejected; eos is rejected by name since eos_token_id may be unset.
        if candidate is None or candidate == eos_token:
            return None
        if convert_tokens_to_ids(candidate) != pad_token_id:
            return None
    except Exception:
        return None

    old_pad = getattr(inner, "pad_token", None)
    try:
        inner.pad_token = candidate
        if getattr(inner, "pad_token_id", None) != pad_token_id:
            inner.pad_token = old_pad
            return None
    except Exception:
        try:
            inner.pad_token = old_pad
        except Exception:
            pass
        return None
    return candidate


def _encoder_decoder_pads_with_eos(cfg, vocab_size):
    if cfg is None or not getattr(cfg, "is_encoder_decoder", False):
        return False
    pad_token_id = getattr(cfg, "pad_token_id", None)
    if type(pad_token_id) is not int or pad_token_id < 0:
        return False
    if vocab_size is not None and pad_token_id >= vocab_size:
        return False
    return pad_token_id in _eos_id_set(getattr(cfg, "eos_token_id", None))


def _single_token_id(inner, token, vocab_size, eos_token_ids=frozenset()):
    try:
        ids = inner(token, add_special_tokens=False).input_ids
    except Exception:
        return None
    if len(ids) != 1:
        return None
    token_id = ids[0]
    if vocab_size is not None and token_id >= vocab_size:
        return None
    if token_id in eos_token_ids:
        return None
    return token_id


def _find_reserved_pad(inner, eos_token, vocab_size, eos_token_ids=frozenset()):
    try:
        added = [_token_content(t) for t in inner.added_tokens_decoder.values()]
    except Exception:
        return None
    # Newest tokens last; reverse so reserved blocks are scanned high-id first.
    added = [a for a in added if a][::-1]

    families = POSSIBLE_RESERVED_TOKENS + _MODALITY_PAD_TOKENS
    for reserved in families:
        matches = [a for a in added if a == reserved or a.startswith(reserved)]
        if not matches:
            continue
        closed = [m for m in matches if m.endswith(_CLOSERS)]
        ordered = closed + [m for m in matches if m not in closed]
        for candidate in ordered:
            if candidate == eos_token:
                continue
            if _single_token_id(inner, candidate, vocab_size, eos_token_ids) is not None:
                return candidate

    # Bracketed pad sentinels only: ordinary words like keypad would be masked.
    for candidate in added:
        if candidate == eos_token or not _is_pad_named(candidate):
            continue
        if _single_token_id(inner, candidate, vocab_size, eos_token_ids) is not None:
            return candidate
    return None


def _unk_fallback(inner, eos_token, vocab_size, eos_token_ids=frozenset()):
    unk = getattr(inner, "unk_token", None)
    if not unk or unk == eos_token:
        return None
    if _single_token_id(inner, unk, vocab_size, eos_token_ids) is not None:
        return unk
    return None


def _fits_embedding_rows(model, token_id, vocab_size):
    """The embedding matrix may be padded, so a new token id can already have a row (Phi-4-mini)."""
    if model is None or type(token_id) is not int:
        return False
    try:
        rows = model.get_input_embeddings().weight.shape[0]
    except Exception:
        return False
    return token_id < rows and (vocab_size is None or token_id < vocab_size)


def _pad_only_lacks_its_row(model, inner):
    """A saved LoRA's tokenizer has the pad that training added; a base vocabulary past the rows is a wrong tokenizer."""
    try:
        rows = model.get_input_embeddings().weight.shape[0]
        return inner.vocab_size <= rows <= inner.pad_token_id < len(inner.get_vocab())
    except Exception:
        return False


def fix_pad_token(
    tokenizer,
    model=None,
    model_config=None,
    *,
    is_vision_model=None,
    allow_add=True,
):
    """Heal a bad pad_token in place; allow_add=False never adds a token; is_vision_model is unused."""
    result = {"changed": False, "reason": None, "old_pad": None, "new_pad": None, "added": False}
    if tokenizer is None:
        return result

    inner = _resolve_inner(tokenizer)
    if inner is None:
        return result

    cfg = model_config if model_config is not None else getattr(model, "config", None)
    vocab_size = _text_vocab_size(cfg)
    if type(vocab_size) is not int:
        # A malformed vocab_size (e.g. a string) would crash the range checks.
        vocab_size = None
    eos_token = getattr(inner, "eos_token", None)
    # generation_config is left out: its eos list contains valid pads.
    eos_token_ids = _eos_id_set(
        getattr(inner, "eos_token_id", None),
        getattr(cfg, "eos_token_id", None),
    )

    reason = _classify_bad_pad(inner, vocab_size)
    if reason is None:
        return result
    result["reason"] = reason
    result["old_pad"] = getattr(inner, "pad_token", None)

    new_pad = _find_reserved_pad(inner, eos_token, vocab_size, eos_token_ids)
    if new_pad is None:
        new_pad = _unk_fallback(inner, eos_token, vocab_size, eos_token_ids)

    if new_pad is None:
        config_pad = _config_declared_pad(inner, cfg, eos_token, eos_token_ids, vocab_size)
        if config_pad is not None:
            result.update(changed=True, new_pad=config_pad, added=False)
            pad_token_id = getattr(inner, "pad_token_id", None)
            if model is not None:
                model_cfg = getattr(model, "config", None)
                if model_cfg is not None:
                    model_cfg.update({"pad_token_id": pad_token_id})
                if getattr(model, "generation_config", None) is not None:
                    model.generation_config.update(pad_token_id=pad_token_id)
            name = _display_name(model, model_config, inner)
            print(
                f"Unsloth: {name} had a bad pad_token ({result['old_pad']}). "
                f"Using model config pad_token_id = {pad_token_id} ({config_pad!r})."
            )
            return result

    if (
        new_pad is None
        and reason == "equals_eos"
        and _encoder_decoder_pads_with_eos(cfg, vocab_size)
        and getattr(inner, "pad_token_id", None) == cfg.pad_token_id
    ):
        # Whisper's own config sets pad == eos; seq2seq collators mask labels by attention mask.
        result["reason"] = None
        return result

    added = False
    if new_pad is None:
        if not allow_add:
            # No model here to resize embeddings; let the model-aware call repair.
            return result
        if reason == "out_of_range" and _pad_only_lacks_its_row(model, inner):
            new_pad = _token_content(inner.pad_token)
        else:
            new_pad = _MANUAL_PAD_TOKEN
            vocab = inner.get_vocab()
            while new_pad in vocab:
                new_pad = f"<｜{new_pad}｜>"
        added = True

    inner.add_special_tokens({"pad_token": new_pad})
    inner.pad_token = new_pad
    result.update(changed=True, new_pad=new_pad, added=added)

    fits = added and _fits_embedding_rows(model, inner.pad_token_id, vocab_size)
    resized, resize_note = False, ""
    if model is not None:
        if added and hasattr(model, "resize_token_embeddings"):
            try:
                rows = model.get_input_embeddings().weight.shape[0]
                if rows < len(inner):
                    from .tokenizer_utils import _vocab_pad_multiple, _round_up_vocab, _suppress_padded_rows
                    target = _round_up_vocab(len(inner), _vocab_pad_multiple())
                    # patch_tokenizer runs under inference_mode; rows built there cannot be saved for backward.
                    try:
                        import torch
                        no_inference = (torch.inference_mode(False), torch.no_grad())
                    except ImportError:
                        no_inference = ()
                    with contextlib.ExitStack() as stack:
                        for ctx in no_inference:
                            stack.enter_context(ctx)
                        model.resize_token_embeddings(target)
                    resized = True
                    resize_note = f" The embeddings grew from {rows} to {target} rows."
                    _suppress_padded_rows(model, len(inner), target)
            except Exception:
                pass
            fits = fits or (resized and _fits_embedding_rows(model, inner.pad_token_id, None))
        model_cfg = getattr(model, "config", None)
        if model_cfg is not None:
            model_cfg.update({"pad_token_id": inner.pad_token_id})
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.update(pad_token_id=inner.pad_token_id)

    name = _display_name(model, model_config, inner)
    if new_pad == result["old_pad"]:
        verb = "has no row for its pad_token yet"
    else:
        verb = "has no pad_token" if reason == "missing" else f"had a bad pad_token ({result['old_pad']})"
    print(f"Unsloth: {name} {verb}. Using pad_token = {new_pad}.{resize_note}")

    if added and not fits:
        raise RuntimeError(
            f"Unsloth: Could not find a valid pad token for {name} - please inspect "
            f"the tokenizer. A temporary {new_pad!r} was added."
        )
    return result
