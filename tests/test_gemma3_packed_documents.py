# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Gemma 3 under flash_attention_2 gets no attention mask; the documents of a packed row must stay apart by
packed_seq_lengths alone (it attended over the whole row)."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.gemma3.modeling_gemma3")

import unsloth_zoo.temporary_patches.gemma as gemma
from unsloth_zoo.temporary_patches import sdpa_gqa

LENGTHS = (21, 33, 9, 34, 1)
# The forced float32 path rounds queries and keys to fp16, so the last bit of a CPU matmul moves a logit by up to 1.4e-4.
# Documents that mix move one by 0.4.
LOGIT_ATOL = 1e-3


@pytest.fixture(params = ["generic", "forced_float32"])
def model(request, monkeypatch):
    attention = transformers.models.gemma3.modeling_gemma3.Gemma3Attention
    monkeypatch.setattr(attention, "forward", attention.forward)
    monkeypatch.setenv("UNSLOTH_MODEL_NAME", "gemma3")
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "0" if request.param == "generic" else "1")
    gemma.patch_Gemma3Attention()
    gemma.patch_Gemma3Attention_generic()
    config = transformers.Gemma3TextConfig(
        vocab_size = 160, hidden_size = 64, intermediate_size = 96, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 16, query_pre_attn_scalar = 16, sliding_window = 16,
        layer_types = ["sliding_attention", "full_attention"], attn_implementation = "sdpa",
    )
    torch.manual_seed(0)
    model = transformers.Gemma3ForCausalLM(config).float().train()
    for module in model.modules():
        if getattr(module, "config", None) is not None:
            module.config._attn_implementation_internal = "flash_attention_2"
    yield model
    for name in [n for n in vars(attention) if n.endswith("_forward") and "original" in n.lower()]:
        delattr(attention, name)


def _documents(seed = 1):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(5, 150, (n,), generator = generator) for n in LENGTHS]


def _packed(model, documents, lengths = LENGTHS, **kwargs):
    return model(
        input_ids = torch.cat(documents)[None], position_ids = torch.cat([torch.arange(len(d)) for d in documents])[None],
        packed_seq_lengths = torch.tensor(lengths, dtype = torch.int32), use_cache = False, **kwargs,
    ).logits[0]


def test_each_document_reads_only_itself(model):
    documents = _documents()
    alone = torch.cat([model(input_ids = d[None], use_cache = False).logits[0] for d in documents])
    packed = _packed(model, documents)
    torch.testing.assert_close(packed, alone, atol = LOGIT_ATOL, rtol = 0)
    changed = _packed(model, [_documents(2)[0]] + documents[1:])
    assert torch.equal(changed[LENGTHS[0]:], packed[LENGTHS[0]:])
    weights = [p for p in model.parameters() if p.requires_grad]
    for got, want in zip(torch.autograd.grad(packed.square().sum(), weights),
                         torch.autograd.grad(alone.square().sum(), weights)):
        # Up to 3e-4 of the largest gradient on AVX2; documents that mix are off by 0.4 of it.
        torch.testing.assert_close(got, want, atol = 1e-3 * float(want.abs().max()), rtol = 0)


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
def test_the_packed_mask_of_other_implementations_takes_the_same_path(model, implementation, monkeypatch):
    documents, shapes, real = _documents(), [], torch.nn.functional.scaled_dot_product_attention
    want = _packed(model, documents)
    for module in model.modules():
        if getattr(module, "config", None) is not None:
            module.config._attn_implementation_internal = implementation

    def spy(query, *args, **kwargs):
        shapes.append(query.shape[2])
        return real(query, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    torch.testing.assert_close(_packed(model, documents), want, atol = 1e-5, rtol = 1e-5)
    assert max(shapes) == max(LENGTHS)


def test_another_mask_is_used_as_it_is(model):
    documents, total = _documents(), sum(LENGTHS)
    hidden = 5  # one more position no query may read
    keep = torch.zeros(total, total, dtype = torch.bool)
    for end, n in zip(torch.tensor(LENGTHS).cumsum(0).tolist(), LENGTHS):
        keep[end - n:end, end - n:end] = torch.ones(n, n, dtype = torch.bool).tril()
    keep[hidden + 1:, hidden] = False
    masks = {kind: keep[None, None] for kind in ("full_attention", "sliding_attention")}

    def run(first):
        ids = torch.cat(documents)[None].clone()
        ids[0, hidden] = first
        return model(
            input_ids = ids, attention_mask = masks, position_ids = torch.cat([torch.arange(n) for n in LENGTHS])[None],
            packed_seq_lengths = torch.tensor(LENGTHS, dtype = torch.int32), use_cache = False,
        ).logits[0, hidden + 1:]
    assert torch.equal(run(7), run(70))


def test_a_padded_tail_is_its_own_document(model):
    documents = _documents()
    packed = _packed(model, documents)
    padded = _packed(model, documents + [torch.zeros(7, dtype = torch.long)])
    torch.testing.assert_close(padded[:sum(LENGTHS)], packed, atol = LOGIT_ATOL, rtol = 0)
    mask = (torch.arange(sum(LENGTHS) + 7) < sum(LENGTHS)).long()[None]
    masked = _packed(model, documents + [torch.zeros(7, dtype = torch.long)], attention_mask = mask)
    assert torch.equal(masked[:sum(LENGTHS)], padded[:sum(LENGTHS)])


def test_lengths_that_do_not_fit_are_refused(model):
    with pytest.raises(ValueError, match = "do not fit"):
        _packed(model, _documents(), (90, 90))


@pytest.mark.parametrize("implementation", ["sdpa", "flash_attention_2"])
def test_an_unpacked_batch_with_one_length_per_row_is_left_alone(model, implementation):
    for module in model.modules():
        if getattr(module, "config", None) is not None:
            module.config._attn_implementation_internal = implementation
    ids = torch.stack([_documents(seed)[1] for seed in (1, 2)])
    want = model(input_ids = ids, use_cache = False).logits
    got = model(input_ids = ids, packed_seq_lengths = torch.tensor([33, 33], dtype = torch.int32), use_cache = False)
    assert torch.equal(got.logits, want)
    if implementation == "flash_attention_2":
        with pytest.raises(ValueError, match = "do not fit"):
            model(input_ids = ids, packed_seq_lengths = torch.tensor([20, 13, 33]), use_cache = False)


def test_empty_documents_are_dropped_from_lengths_read_earlier():
    lengths = torch.tensor([3, 0, 2])
    lengths._unsloth_lengths_tuple = (3, 0, 2)
    assert sdpa_gqa._packed_lengths(lengths) == (3, 2)


def test_similar_documents_share_a_batch():
    groups, back = sdpa_gqa._packed_groups(LENGTHS, torch.device("cpu"))
    assert [(n, longest) for n, longest, _ in groups] == [(2, 34), (1, 21), (1, 9), (1, 1)]
    cells = torch.cat([cells for _, _, cells in groups])
    assert torch.equal(cells[back], torch.arange(sum(LENGTHS)))
