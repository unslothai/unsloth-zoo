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

"""Patched mask builders get position_ids on inputs_embeds' device (`meta` stands in for a second GPU)."""
import inspect

import pytest
import torch
import transformers.masking_utils as masking_utils

from unsloth_zoo.temporary_patches.misc import patch_transformers_masks


@pytest.fixture(scope = "module")
def patched():
    patch_transformers_masks()
    assert hasattr(masking_utils, "_unsloth_original_create_causal_mask")
    return masking_utils


def _extra(params, n):
    # transformers < 5.9 requires cache_position.
    return {"cache_position": torch.arange(n)} if "cache_position" in params else {}


def _config():
    from transformers import AutoConfig
    config = AutoConfig.for_model("llama", num_hidden_layers = 1, hidden_size = 8, num_attention_heads = 2)
    config._attn_implementation = "sdpa"
    return config


@pytest.mark.parametrize("builder", ["create_causal_mask", "create_sliding_window_causal_mask"])
def test_packed_position_ids_follow_the_embeds_device(patched, builder, monkeypatch):
    seen = []

    def spy(position_ids):
        seen.append(position_ids.device)
        return None

    monkeypatch.setattr(masking_utils, "find_packed_sequence_indices", spy)
    # The maskless-causal shortcut reads position_ids values; a meta tensor has none.
    monkeypatch.setenv("UNSLOTH_SKIP_CAUSAL_MASK", "0")
    params = inspect.signature(getattr(masking_utils, "_unsloth_original_" + builder)).parameters
    name = "inputs_embeds" if "inputs_embeds" in params else "input_embeds"
    config = _config()
    if builder == "create_sliding_window_causal_mask":
        config.sliding_window = 2
    embeds = torch.zeros(1, 6, 8, device = "meta")
    # Two packed sequences: positions reset at index 3.
    position_ids = torch.tensor([[0, 1, 2, 0, 1, 2]])
    getattr(patched, builder)(
        config = config, attention_mask = None, past_key_values = None, position_ids = position_ids,
        **{name: embeds}, **_extra(params, 6),
    )
    assert seen, "the packed-sequence path did not run"
    assert all(device.type == "meta" for device in seen), seen
    assert position_ids.device.type == "cpu"


def test_same_device_position_ids_are_passed_through(patched, monkeypatch):
    seen = []

    def spy(position_ids):
        seen.append(position_ids)
        return None

    monkeypatch.setattr(masking_utils, "find_packed_sequence_indices", spy)
    params = inspect.signature(masking_utils._unsloth_original_create_causal_mask).parameters
    name = "inputs_embeds" if "inputs_embeds" in params else "input_embeds"
    position_ids = torch.tensor([[0, 1, 2, 0, 1, 2]])
    patched.create_causal_mask(
        config = _config(), attention_mask = None, past_key_values = None, position_ids = position_ids,
        **{name: torch.zeros(1, 6, 8)}, **_extra(params, 6),
    )
    assert seen and all(p is position_ids or p.data_ptr() == position_ids.data_ptr() for p in seen)


def test_positional_embeds_align_position_ids(patched, monkeypatch):
    # Some callers pass (config, inputs_embeds, attention_mask) positionally and position_ids by keyword.
    seen = []

    def spy(position_ids):
        seen.append(position_ids.device)
        return None

    monkeypatch.setattr(masking_utils, "find_packed_sequence_indices", spy)
    monkeypatch.setenv("UNSLOTH_SKIP_CAUSAL_MASK", "0")
    params = inspect.signature(masking_utils._unsloth_original_create_causal_mask).parameters
    position_ids = torch.tensor([[0, 1, 2, 0, 1, 2]])
    patched.create_causal_mask(
        _config(), torch.zeros(1, 6, 8, device = "meta"), None,
        past_key_values = None, position_ids = position_ids, **_extra(params, 6),
    )
    assert seen and all(device.type == "meta" for device in seen), seen


def test_packed_remap_follows_the_index_device(patched):
    if not hasattr(patched, "remap_positions_for_packed_sequence"):
        pytest.skip("transformers without remap_positions_for_packed_sequence")
    got = []

    def mask_function(batch_idx, head_idx, q_idx, kv_idx):
        got.append((q_idx.device, kv_idx.device))
        return q_idx >= kv_idx

    position_ids = torch.tensor([[0, 1, 2, 0, 1, 2]])
    inner = patched.remap_positions_for_packed_sequence(mask_function, position_ids)
    index = torch.arange(6, device = "meta")
    inner(torch.zeros(1, 1, dtype = torch.long, device = "meta"), 0, index, index)
    assert got and all(q.type == "meta" and k.type == "meta" for q, k in got), got
    assert hasattr(inner, "_unsloth_mask_to_device")
