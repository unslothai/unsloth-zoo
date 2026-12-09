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

"""A `_unsloth_eager_mask_builder` mask interface skips the compiled builder: no graph break, same mask."""
import pytest
import torch
from torch._dynamo.utils import counters

masking_utils = pytest.importorskip("transformers.masking_utils")

MARKED, PLAIN = "unsloth_test_eager_mask_marked", "unsloth_test_eager_mask_plain"


@torch.compiler.disable
def _eager_only(*args, **kwargs):
    return masking_utils.sdpa_mask(*args, **kwargs)


def _marked(*args, **kwargs):
    return _eager_only(*args, **kwargs)


def _plain(*args, **kwargs):
    return _eager_only(*args, **kwargs)


_marked._unsloth_eager_mask_builder = True


@pytest.fixture(scope = "module")
def patched():
    """Patch with the compiled builder: CI sets UNSLOTH_COMPILE_DISABLE=1, under which patch_transformers_masks keeps the
    eager builder and nothing graph-breaks. Compile is switched on the way the compile_enabled fixture does it, and the
    patched modules are restored afterwards, so later tests in the worker see the CI patch state."""
    import transformers.generation.utils as generation_utils
    from conftest import _enable_compile
    from unsloth_zoo.temporary_patches.misc import patch_transformers_masks

    saved = {module: dict(vars(module)) for module in (masking_utils, generation_utils)}
    with pytest.MonkeyPatch.context() as monkeypatch:
        _enable_compile(monkeypatch)
        try:
            masking_utils.__dict__.pop("__unsloth_mask_patch__", None)
            patch_transformers_masks()
            masking_utils.AttentionMaskInterface.register(MARKED, _marked)
            masking_utils.AttentionMaskInterface.register(PLAIN, _plain)
            yield masking_utils
        finally:
            for module, before in saved.items():
                for name in set(vars(module)) - set(before):
                    delattr(module, name)
                for name, value in before.items():
                    if vars(module).get(name, object()) is not value:
                        setattr(module, name, value)


def _build(builder, implementation, padded):
    from transformers import AutoConfig
    import inspect
    config = AutoConfig.for_model(
        "mistral", num_hidden_layers = 1, hidden_size = 8, num_attention_heads = 2, sliding_window = 3,
    )
    config._attn_implementation = implementation
    attention_mask = torch.ones(2, 6, dtype = torch.long)
    if padded:
        attention_mask[1, :2] = 0
    params = inspect.signature(masking_utils._unsloth_original_create_causal_mask).parameters
    kwargs = {
        "inputs_embeds" if "inputs_embeds" in params else "input_embeds": torch.zeros(2, 6, 8),
        "attention_mask": attention_mask,
        "position_ids": torch.arange(6)[None].expand(2, -1),
    }
    kwargs["cache" if "cache" in params else "past_key_values"] = None
    if "cache_position" in params:
        kwargs["cache_position"] = torch.arange(6)
    return builder(config = config, **kwargs)


@pytest.mark.parametrize("name", ["create_causal_mask", "create_sliding_window_causal_mask"])
@pytest.mark.parametrize("padded", [False, True])
def test_marked_interface_skips_the_compiled_builder(patched, name, padded):
    torch._dynamo.reset()
    counters.clear()
    got = _build(getattr(patched, name), MARKED, padded)
    assert sum(counters["graph_break"].values()) == 0
    assert counters["stats"]["calls_captured"] == 0 and counters["stats"]["unique_graphs"] == 0
    want = _build(getattr(patched, f"_unsloth_original_{name}"), MARKED, padded)
    if want is None:
        assert got is None
    else:
        assert torch.equal(got, want)


def test_unmarked_disabled_interface_still_graph_breaks(patched):
    torch._dynamo.reset()
    counters.clear()
    got = _build(patched.create_sliding_window_causal_mask, PLAIN, True)
    assert sum(counters["graph_break"].values()) > 0
    want = _build(patched._unsloth_original_create_sliding_window_causal_mask, PLAIN, True)
    assert torch.equal(got, want)
