# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""No torch import: Apple Silicon installs have none."""


def _warn_plain_text_without_bos(processing_class, tokenizer, text, dataset_name):
    """Warns only: adding BOS here alone would hurt every prompt without it."""
    bos, bos_id = getattr(tokenizer, "bos_token", None), getattr(tokenizer, "bos_token_id", None)
    template = getattr(processing_class, "chat_template", None) or getattr(tokenizer, "chat_template", None)
    if dataset_name != "train" or not isinstance(text, str) or not bos or text.startswith(bos): return False
    if not isinstance(template, str) or "<|turn>" not in template or "bos_token" not in template: return False
    try:
        if list(tokenizer.encode("a"))[:1] == [bos_id]: return False  # MLX's tokenizer wrapper is not callable
    except Exception:
        return False
    print(f"Unsloth: Your plain-text rows have no {bos}, but GGUF runtimes always add one and will "
          f"read this model worse. Before GGUF export, start each training row with {bos}, and each prompt outside GGUF too, "
          "or train on messages.")
    return True
