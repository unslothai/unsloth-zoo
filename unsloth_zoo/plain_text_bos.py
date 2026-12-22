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

"""Shared by the GPU, CPU and MLX trainers. No torch import: Apple Silicon installs have none."""


def _warn_plain_text_without_bos(processing_class, tokenizer, text, dataset_name):
    """Gemma 4 instruct: the chat template writes BOS, tokenizer("text") does not, and GGUF runtimes always add one.
    A LoRA trained on plain rows without BOS reads worse there. Adding it here alone would hurt every prompt without BOS."""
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
