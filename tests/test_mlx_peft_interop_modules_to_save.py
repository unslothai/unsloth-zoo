# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Segment-boundary matching for modules_to_save in MLX PEFT adapter grouping."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from unsloth_zoo.mlx.peft_interop import group_peft_lora_pairs


def _lora_tensors():
    prefix = "base_model.model.model.layers.0.self_attn.q_proj"
    return {
        f"{prefix}.lora_A.weight": torch.zeros((4, 8)),
        f"{prefix}.lora_B.weight": torch.zeros((8, 4)),
    }


@pytest.mark.parametrize(
    "m2s_entry, unrelated_path",
    [
        ("norm", "model.layers.0.input_layernorm"),
        ("norm", "model.layers.0.input_layernorm.sub"),
        ("model.norm", "other_model.norm"),
        ("head", "custom_head"),
        ("embed_tokens", "model.custom_embed_tokens"),
    ],
)
def test_modules_to_save_rejects_partial_identifier_suffix_matches(
    m2s_entry, unrelated_path
):
    """A modules_to_save entry must match dot-delimited path segments, never mid-identifier suffixes."""
    tensors = _lora_tensors()
    bad_key = f"base_model.model.{unrelated_path}.weight"
    tensors[bad_key] = torch.ones((8,))
    _, full_state, rejected = group_peft_lora_pairs(
        tensors, {"modules_to_save": [m2s_entry]}
    )
    assert unrelated_path not in full_state
    assert bad_key in rejected
    assert f"modules_to_save:{m2s_entry}" in rejected


def test_modules_to_save_does_not_credit_missing_entry_from_suffix_collision():
    """Listing both 'input_layernorm' and 'norm' must still report 'norm' missing if only input_layernorm exists."""
    tensors = _lora_tensors()
    tensors["base_model.model.model.layers.0.input_layernorm.weight"] = torch.ones((8,))
    _, full_state, rejected = group_peft_lora_pairs(
        tensors, {"modules_to_save": ["input_layernorm", "norm"]}
    )
    assert "model.layers.0.input_layernorm" in full_state
    assert "modules_to_save:norm" in rejected
    assert "modules_to_save:input_layernorm" not in rejected


def test_modules_to_save_ignores_empty_entry_and_reports_uncredited():
    """An empty string in modules_to_save must not match arbitrary tensors."""
    tensors = _lora_tensors()
    bad_key = "base_model.model.model.layers.0.unexpected.weight"
    tensors[bad_key] = torch.ones((8,))
    _, full_state, rejected = group_peft_lora_pairs(
        tensors, {"modules_to_save": [""]}
    )
    assert "model.layers.0.unexpected" not in full_state
    assert bad_key in rejected
    assert "modules_to_save:" in rejected


@pytest.mark.parametrize(
    "m2s_entry, valid_path",
    [
        ("lm_head", "lm_head"),
        ("norm", "model.norm"),
        ("model.norm", "model.norm"),
        ("model.norm", "language_model.model.norm"),
        ("norm", "norm.sub"),
        ("norm", "model.norm.sub"),
    ],
)
def test_modules_to_save_accepts_segment_bounded_matches(m2s_entry, valid_path):
    """Exact names, dotted suffixes, prefixes, and interior segments continue to match."""
    tensors = _lora_tensors()
    tensors[f"base_model.model.{valid_path}.weight"] = torch.ones((8,))
    _, full_state, rejected = group_peft_lora_pairs(
        tensors, {"modules_to_save": [m2s_entry]}
    )
    assert not rejected
    assert valid_path in full_state
    assert full_state[valid_path]["__origin__"] == "modules_to_save"


def test_wrapper_marker_requires_segment_boundary():
    """Submodules whose names merely start with 'original_module' or 'modules_to_save' are not wrapper keys."""
    tensors = _lora_tensors()
    tensors["base_model.model.block.original_module_proj.weight"] = torch.ones((8, 8))
    tensors["base_model.model.block.modules_to_save_proj.weight"] = torch.ones((8, 8))
    _, full_state, rejected = group_peft_lora_pairs(
        tensors, {"modules_to_save": ["block"]}
    )
    assert not rejected
    assert "block.original_module_proj" in full_state
    assert "block.modules_to_save_proj" in full_state
    assert "block" not in full_state


def test_real_wrapper_markers_still_resolve_to_saved_module():
    """Canonical .modules_to_save.<adapter> and .original_module wrappers continue to bind to the module."""
    tensors = _lora_tensors()
    w = torch.ones((8,))
    tensors["base_model.model.model.norm.modules_to_save.default.weight"] = w
    tensors["base_model.model.model.norm.original_module.weight"] = torch.zeros((8,))
    _, full_state, rejected = group_peft_lora_pairs(
        tensors, {"modules_to_save": ["norm"]}
    )
    assert not rejected
    assert list(full_state.keys()) == ["model.norm"]
    assert torch.equal(full_state["model.norm"]["weight"], w)
    assert full_state["model.norm"]["__origin__"] == "modules_to_save"

