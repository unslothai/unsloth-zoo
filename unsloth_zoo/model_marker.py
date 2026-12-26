# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""After require_model_marker(), zoo patches apply only to models passed to mark_model; else to all."""

__all__ = ["MODEL_MARKER", "mark_model", "require_model_marker", "model_marker_required", "is_unsloth_model"]

MODEL_MARKER = "_unsloth_owned_model"
_REQUIRE_MARKER = [False]


def require_model_marker(enabled: bool = True) -> None:
    _REQUIRE_MARKER[0] = bool(enabled)


def model_marker_required() -> bool:
    return _REQUIRE_MARKER[0]


def mark_model(model) -> None:
    try:
        from transformers import PreTrainedModel  # noqa: PLC0415
        modules = model.modules()
    except Exception:
        return
    for module in modules:
        if isinstance(module, PreTrainedModel):
            try:
                object.__setattr__(module, MODEL_MARKER, True)
            except Exception:
                pass


def is_unsloth_model(module) -> bool:
    return not _REQUIRE_MARKER[0] or getattr(module, MODEL_MARKER, False) is True
