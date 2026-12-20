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

"""Packed Gemma-3 rows on the non-flex path run one SDPA per document, matching each document alone."""

import pytest
import torch

gemma3 = pytest.importorskip("transformers.models.gemma3.modeling_gemma3")

from unsloth_zoo.temporary_patches import gemma as gemma_patches
from unsloth_zoo.temporary_patches import utils as patch_utils

VOCAB = 64
WINDOW = 4
# Shorter than the window, longer than it, and two equal documents (one batched call).
LENGTHS = [3, 9, 6, 6]
TOTAL = sum(LENGTHS)
WEIGHT_STD = 0.3  # larger than the init so attention is peaked and a leak moves the logits
TOL = dict(rtol = 1e-5, atol = 1e-5)
_ORIGINAL_SDPA = torch.nn.functional.scaled_dot_product_attention


def _model(monkeypatch, forced, packed_documents = "1"):
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1" if forced else "0")
    monkeypatch.setenv("UNSLOTH_GEMMA3_PACKED_DOCUMENTS", packed_documents)
    monkeypatch.setattr(patch_utils, "UNSLOTH_COMPILE_DISABLE", True)
    monkeypatch.setattr(gemma_patches, "torch_compile", lambda function, *args, **kwargs: function)
    monkeypatch.setattr(gemma3.Gemma3Attention, "forward", gemma3.Gemma3Attention.forward)
    before = gemma3.Gemma3Attention.forward
    (gemma_patches.patch_Gemma3Attention if forced else gemma_patches.patch_Gemma3Attention_generic)()
    assert gemma3.Gemma3Attention.forward is not before, "Gemma3 attention patch did not install"
    config = gemma3.Gemma3TextConfig(
        vocab_size = VOCAB, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 2,
        num_attention_heads = 2, num_key_value_heads = 1, head_dim = 8,
        sliding_window = WINDOW, layer_types = ["sliding_attention", "full_attention"],
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = gemma3.Gemma3ForCausalLM(config).float().train()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.normal_(0, WEIGHT_STD)
    return model


def _record_sdpa(monkeypatch):
    query_lengths = []

    def recording_sdpa(query, key, value, *args, **kwargs):
        query_lengths.append(query.shape[-2])
        return _ORIGINAL_SDPA(query, key, value, *args, **kwargs)

    # The patched attention looks SDPA up per call.
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", recording_sdpa)
    return query_lengths


def _documents():
    generator = torch.Generator().manual_seed(1)
    return [torch.randint(0, VOCAB, (1, length), generator = generator) for length in LENGTHS]


def _packed_inputs(documents, reset_positions = True):
    """The padding-free / packing collator's row: one sequence, position ids restarting per document."""
    if reset_positions:
        position_ids = torch.cat([torch.arange(d.shape[1]) for d in documents])[None]
    else:
        position_ids = torch.arange(TOTAL)[None]
    return dict(
        input_ids = torch.cat(documents, dim = 1),
        position_ids = position_ids,
        packed_seq_lengths = torch.tensor(LENGTHS, dtype = torch.int32),
    )


def _logits_and_grads(model, output_grad, **inputs):
    model.zero_grad(set_to_none = True)
    logits = model(**inputs, use_cache = False).logits
    (logits * output_grad).sum().backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


def _alone(model, documents, output_grad):
    """Each document run on its own: logits concatenated, parameter grads summed."""
    logits, grads, start = [], {}, 0
    for document in documents:
        length = document.shape[1]
        doc_logits, doc_grads = _logits_and_grads(model, output_grad[:, start : start + length], input_ids = document)
        logits.append(doc_logits)
        for name, grad in doc_grads.items():
            grads[name] = grads[name] + grad if name in grads else grad
        start += length
    return torch.cat(logits, dim = 1), grads


@pytest.mark.parametrize("forced", [True, False], ids = ["forced_float32", "generic"])
def test_packed_row_runs_per_document_and_matches_each_document_alone(monkeypatch, forced):
    model = _model(monkeypatch, forced)
    documents = _documents()
    output_grad = torch.randn(1, TOTAL, VOCAB, generator = torch.Generator().manual_seed(2))
    reference_logits, reference_grads = _alone(model, documents, output_grad)

    query_lengths = _record_sdpa(monkeypatch)
    logits, grads = _logits_and_grads(model, output_grad, **_packed_inputs(documents))

    assert query_lengths, "the patched attention never called SDPA"
    assert max(query_lengths) <= max(LENGTHS), f"dense SDPA over the packed row: query lengths {query_lengths}"
    torch.testing.assert_close(logits, reference_logits, **TOL)
    assert grads.keys() == reference_grads.keys()
    for name, grad in grads.items():
        torch.testing.assert_close(grad, reference_grads[name], **TOL, msg = name)

    # A row whose documents see each other is far from the reference, so the match above is not vacuous.
    leaky = model(input_ids = torch.cat(documents, dim = 1), use_cache = False).logits.detach()
    assert (leaky - reference_logits).abs().max() > 1e3 * TOL["atol"]


@pytest.mark.parametrize("forced", [True, False], ids = ["forced_float32", "generic"])
def test_kill_switch_keeps_the_dense_call(monkeypatch, forced):
    model = _model(monkeypatch, forced, packed_documents = "0")
    documents = _documents()
    with torch.no_grad():
        reference = torch.cat([model(input_ids = d, use_cache = False).logits for d in documents], dim = 1)
        query_lengths = _record_sdpa(monkeypatch)
        logits = model(**_packed_inputs(documents), use_cache = False).logits
    assert query_lengths == [TOTAL] * model.config.num_hidden_layers
    torch.testing.assert_close(logits, reference, **TOL)


@pytest.mark.parametrize("forced", [True, False], ids = ["forced_float32", "generic"])
def test_lengths_the_mask_does_not_match_keep_the_dense_call(monkeypatch, forced):
    """Positions that never restart give a plain causal mask: the lengths do not describe it, so nothing changes."""
    model = _model(monkeypatch, forced)
    documents = _documents()
    with torch.no_grad():
        reference = model(input_ids = torch.cat(documents, dim = 1), use_cache = False).logits
        query_lengths = _record_sdpa(monkeypatch)
        logits = model(**_packed_inputs(documents, reset_positions = False), use_cache = False).logits
    assert query_lengths == [TOTAL] * model.config.num_hidden_layers
    torch.testing.assert_close(logits, reference, **TOL)
