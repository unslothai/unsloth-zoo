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

import importlib
import sys

import pytest
import torch

M = pytest.importorskip("transformers.models.gpt_oss.modeling_gpt_oss")


@pytest.fixture
def backbone(monkeypatch, compile_enabled):  # CI sets UNSLOTH_COMPILE_DISABLE, which skips the flex patch
    import unsloth_zoo
    from unsloth_zoo.temporary_patches import gpt_oss

    monkeypatch.setenv("UNSLOTH_MODEL_NAME", "unsloth/gpt-oss-20b")
    monkeypatch.setattr(torch, "compile", lambda model = None, *a, **k: (lambda f: f) if model is None else model)
    if not torch.cuda.is_available():
        # flex_attention reads a device's VRAM at import: reload it with one stub device.
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(unsloth_zoo, "flex_attention", None, raising = False)
        for name in [n for n in sys.modules if n.startswith("unsloth_zoo.flex_attention")]:
            monkeypatch.delitem(sys.modules, name)
        importlib.import_module("unsloth_zoo.flex_attention")
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    for cls in (M.GptOssAttention, M.GptOssModel):
        monkeypatch.setattr(cls, "forward", cls.forward)
    for name in ("create_causal_mask", "create_sliding_window_causal_mask", "apply_rotary_pos_emb"):
        if hasattr(M, name):
            monkeypatch.setattr(M, name, getattr(M, name))
    monkeypatch.setattr(gpt_oss, "_GPT_OSS_FLEX_SINK_ATTENTION_INSTALLED", False)
    # patch_GptOssModel wraps transformers' mask builders for the whole process: later test files need the originals.
    import transformers.generation.utils as generation_utils
    import transformers.masking_utils as masking_utils
    for name in ("create_causal_mask", "create_sliding_window_causal_mask", "create_masks_for_generate"):
        monkeypatch.setattr(masking_utils, name, getattr(masking_utils, name))
    monkeypatch.setattr(generation_utils, "create_masks_for_generate", generation_utils.create_masks_for_generate)
    for name in ("_old_create_causal_mask", "_old_create_sliding_window_causal_mask", "__patched_causal_mask__"):
        monkeypatch.setattr(masking_utils, name, None, raising = False)    # so undo removes what the patch adds
        monkeypatch.delattr(masking_utils, name)
    gpt_oss.patch_GptOssAttention()
    gpt_oss.patch_GptOssModel()
    assert gpt_oss._GPT_OSS_FLEX_SINK_ATTENTION_INSTALLED

    torch.manual_seed(0)
    model = M.GptOssModel(M.GptOssConfig(
        hidden_size = 32, intermediate_size = 32, num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2,
        head_dim = 8, num_local_experts = 2, num_experts_per_tok = 1, vocab_size = 64, sliding_window = 4,
        layer_types = ["sliding_attention", "full_attention"], attn_implementation = "eager",
    )).float()
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.normal_(1.0 if "norm" in name else 0.0, 0.1)
    return model.train()


def _rows(spans, width = 10):
    ids = torch.randint(1, 64, (len(spans), width), generator = torch.Generator().manual_seed(1))
    mask = torch.zeros_like(ids)
    for row, (start, stop) in enumerate(spans):
        mask[row, start:stop] = 1
    return ids, mask


def _layer_masks(model):
    seen = []
    model.layers[0].register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(kwargs["attention_mask"] is not None), with_kwargs = True)
    return seen


@pytest.mark.parametrize("spans, kept", [
    ([(0, 10), (6, 10)], True),
    ([(0, 7), (5, 10)], True),
    ([(0, 10), (0, 6)], False),
    ([(0, 10), (0, 10)], False),
])
@torch.no_grad()
def test_padded_rows_match_the_same_rows_alone(backbone, spans, kept):
    seen = _layer_masks(backbone)
    ids, mask = _rows(spans)
    got = backbone(input_ids = ids, attention_mask = mask, use_cache = False).last_hidden_state
    for row, (start, stop) in enumerate(spans):
        alone = backbone(input_ids = ids[row : row + 1, start:stop], use_cache = False).last_hidden_state
        torch.testing.assert_close(got[row, start:stop], alone[0], atol = 1e-5, rtol = 1e-5)
    assert seen[0] == kept


@torch.no_grad()
def test_one_mask_read_per_mask_and_none_on_a_side_stream(backbone, monkeypatch):
    from unsloth_zoo.flex_attention import flash_sink

    reads = []
    tolist = torch.Tensor.tolist
    monkeypatch.setattr(torch.Tensor, "tolist", lambda self: reads.append(1) or tolist(self))
    seen = _layer_masks(backbone)
    ids, mask = _rows([(0, 10), (0, 6)])
    for _ in range(2):
        backbone(input_ids = ids, attention_mask = mask, use_cache = False)
    assert flash_sink._padding_layout(mask, 10) and len(reads) == 1
    mask[1, 0] = 0    # an in-place edit is a new mask
    backbone(input_ids = ids, attention_mask = mask, use_cache = False)
    assert len(reads) == 2 and seen == [False, False, True]
    # A CUDA graph capture cannot read the mask, so it keeps it.
    monkeypatch.setattr(flash_sink, "_off_default_stream", lambda device: True)
    backbone(input_ids = ids, attention_mask = _rows([(0, 10), (0, 6)])[1], use_cache = False)
    assert len(reads) == 2 and seen[-1]
