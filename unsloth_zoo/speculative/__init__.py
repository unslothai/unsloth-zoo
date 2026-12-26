# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Drafter training on a frozen target; transformers is imported lazily so `import unsloth_zoo` is unchanged."""

__all__ = [
    "resolve_text_parts",
    "effective_lm_head_weight",
    "capture_hidden_states",
    "run_frozen_target",
    "chunked_lm_loss",
    "fastmtp_step_weights",
    "Qwen35MTPHead",
    "NextNHead",
    "MTP_FAMILIES",
    "mtp_family_name",
    "build_mtp_head",
    "load_mtp_state_dict",
    "find_mtp_tensor_names",
    "write_mtp_tensors",
    "save_mtp_head",
    "load_saved_mtp_head",
    "MTPTrainingArguments",
    "UnslothMTPTrainer",
    "MTPDataCollator",
    "Qwen3DSparkDrafter",
    "DSparkTrainingArguments",
    "UnslothDSparkTrainer",
    "eagle3_supported",
    "build_eagle3_vocab_map",
    "Eagle3Drafter",
    "build_eagle3_drafter",
    "save_eagle3_drafter",
    "load_eagle3_drafter",
    "convert_eagle3_to_gguf",
    "Eagle3TrainingArguments",
    "UnslothEagle3Trainer",
]

_LOCATIONS = {
    "resolve_text_parts": "capture",
    "effective_lm_head_weight": "capture",
    "capture_hidden_states": "capture",
    "run_frozen_target": "capture",
    "chunked_lm_loss": "losses",
    "fastmtp_step_weights": "losses",
    "Qwen35MTPHead": "mtp",
    "NextNHead": "nextn",
    "MTP_FAMILIES": "mtp_families",
    "mtp_family_name": "mtp",
    "build_mtp_head": "mtp",
    "load_mtp_state_dict": "mtp",
    "find_mtp_tensor_names": "mtp",
    "write_mtp_tensors": "stitch",
    "save_mtp_head": "stitch",
    "load_saved_mtp_head": "stitch",
    "MTPTrainingArguments": "trainer",
    "UnslothMTPTrainer": "trainer",
    "MTPDataCollator": "trainer",
    "Qwen3DSparkDrafter": "dspark",
    "DSparkTrainingArguments": "dspark",
    "UnslothDSparkTrainer": "dspark",
    "eagle3_supported": "eagle3",
    "build_eagle3_vocab_map": "eagle3",
    "Eagle3Drafter": "eagle3",
    "build_eagle3_drafter": "eagle3",
    "save_eagle3_drafter": "eagle3",
    "load_eagle3_drafter": "eagle3",
    "convert_eagle3_to_gguf": "eagle3",
    "Eagle3TrainingArguments": "eagle3",
    "UnslothEagle3Trainer": "eagle3",
}


def __getattr__(name):
    module = _LOCATIONS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    return getattr(importlib.import_module(f".{module}", __name__), name)
