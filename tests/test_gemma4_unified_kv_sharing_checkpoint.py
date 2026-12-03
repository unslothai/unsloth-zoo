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

"""Gemma4Unified KV sharing under reentrant gradient checkpointing (CPU, tiny random model).

Reentrant recompute stores detached K/V in shared_kv_states, so the KV-shared layers' gradient
never reaches the writer layers. The zoo kv-shared patches must switch these layers to
non-reentrant checkpointing, and leave models without KV sharing alone.
"""

import pytest
import torch

modeling = pytest.importorskip("transformers.models.gemma4_unified.modeling_gemma4_unified")
configuration = pytest.importorskip("transformers.models.gemma4_unified.configuration_gemma4_unified")


def _apply_kv_shared_patches():
    from unsloth_zoo.temporary_patches import gemma4  # noqa: F401  registers the patches
    from unsloth_zoo.temporary_patches.common import TEMPORARY_PATCHES
    for patch in TEMPORARY_PATCHES:
        if "kv_shared_no_cache" in getattr(patch, "__name__", ""):
            patch()


def _model(num_kv_shared_layers):
    config = configuration.Gemma4UnifiedTextConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 4,
        num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16, global_head_dim = 16,
        layer_types = ["sliding_attention", "full_attention"] * 2, sliding_window = 8,
        num_kv_shared_layers = num_kv_shared_layers, max_position_embeddings = 64,
        tie_word_embeddings = True,
    )
    torch.manual_seed(0)
    model = modeling.Gemma4UnifiedForCausalLM(config).to(torch.float64)
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for _, p in sorted(model.named_parameters()):
            p.add_(torch.randn(p.shape, generator = generator, dtype = torch.float64) * 0.02)
    return model.train()


def _grads(num_kv_shared_layers, checkpointing):
    model = _model(num_kv_shared_layers)
    if checkpointing:
        # Unsloth's default GC is reentrant.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    ids = torch.randint(0, 64, (2, 20), generator = torch.Generator().manual_seed(1))
    model(input_ids = ids, labels = ids, use_cache = False).loss.backward()
    layers = [m for m in model.modules() if isinstance(m, modeling.Gemma4UnifiedTextDecoderLayer)]
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return grads, layers


def test_gemma4_unified_kv_sharing_checkpoint_grads_match_no_checkpoint():
    _apply_kv_shared_patches()
    ref, _ = _grads(2, checkpointing = False)
    got, layers = _grads(2, checkpointing = True)
    assert any(l.self_attn.is_kv_shared_layer for l in layers)
    assert ref.keys() == got.keys()
    wrong = [n for n in ref if not torch.allclose(got[n], ref[n], rtol = 1e-9, atol = 1e-12)]
    assert not wrong, f"{len(wrong)}/{len(ref)} grads differ from the no-checkpoint run: {wrong[:4]}"
    assert all(l._gradient_checkpointing_func.keywords.get("use_reentrant") is False for l in layers)


def test_gemma4_unified_without_kv_sharing_keeps_reentrant_checkpointing():
    _apply_kv_shared_patches()
    _, layers = _grads(0, checkpointing = True)
    assert not any(l.self_attn.is_kv_shared_layer for l in layers)
    assert all(l._gradient_checkpointing_func.keywords.get("use_reentrant") is True for l in layers)
