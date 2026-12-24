# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Regression for issue 121: add_new_tokens must not shrink a padded embedding (Gemma3: 262208 rows vs 262145 tokens)
since shrinking silently destroyed trained rows; new rows get the trained mean; ties stay tied; config.vocab_size
equals the real row count so save and reload round-trip."""

import tempfile

import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from unsloth_zoo.tokenizer_utils import add_new_tokens, fix_untrained_tokens

VOCAB_TOK = 100  # real tokens in the tokenizer
PADDED = 128     # embedding rows shipped by the model (padding = [100, 128))


def _build(vocab_tok, padded):
    torch.manual_seed(0)
    vocab = {f"tok{i}": i for i in range(vocab_tok)}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="tok0"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="tok0", pad_token="tok1",
    )
    cfg = LlamaConfig(
        vocab_size=padded, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model, tokenizer


def test_padded_embedding_preserves_trained_rows_and_places_new_tokens():
    model, tokenizer = _build(VOCAB_TOK, PADDED)
    emb = model.get_input_embeddings().weight

    # Snapshot what the fix must preserve, and mark alignment padding rows [VOCAB_TOK, PADDED) with a sentinel so a new token resolving to one is detectable.
    trained_rows = emb.detach()[:VOCAB_TOK].clone()
    with torch.no_grad():
        emb[VOCAB_TOK:PADDED] = 7.0
    sentinel_rows = emb.detach()[VOCAB_TOK:PADDED].clone()
    assert emb.data_ptr() == model.get_output_embeddings().weight.data_ptr()

    new_tokens = ["<newA>", "<newB>"]
    add_new_tokens(model, tokenizer, new_tokens=new_tokens)

    emb2 = model.get_input_embeddings().weight
    head2 = model.get_output_embeddings().weight

    assert emb2.shape[0] == PADDED, "padded embedding must not shrink"
    assert torch.equal(emb2[:VOCAB_TOK], trained_rows), "trained rows corrupted"

    new_len = len(tokenizer)
    for offset, tok in enumerate(new_tokens):
        tid = tokenizer.convert_tokens_to_ids(tok)
        assert tid == VOCAB_TOK + offset
        assert tokenizer(tok, add_special_tokens=False).input_ids == [tid]
        row = emb2[tid]
        assert not torch.allclose(row, torch.full_like(row, 7.0)), \
            "new token resolved to a leftover padding row"
        # Row is real (finite, non-zero), i.e. mean-initialised.
        assert torch.isfinite(row).all() and row.abs().sum() > 0

    # Mean-init touches ONLY the genuinely-new rows; leftover padding beyond the new tokens stays exactly as shipped.
    assert torch.equal(emb2[new_len:PADDED], sentinel_rows[new_len - VOCAB_TOK:]), \
        "alignment padding rows were overwritten"

    assert emb2.data_ptr() == head2.data_ptr(), "tie broken by resize"
    assert torch.equal(emb2[VOCAB_TOK], head2[VOCAB_TOK])

    assert model.config.vocab_size == PADDED
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        reloaded = LlamaForCausalLM.from_pretrained(d)
    assert reloaded.get_input_embeddings().weight.shape[0] == PADDED
    assert reloaded.config.vocab_size == PADDED

    with torch.no_grad():
        logits = model(torch.tensor([[VOCAB_TOK, VOCAB_TOK + 1, 3, 4]])).logits
    assert logits.shape[-1] == PADDED


def test_non_padded_embedding_still_grows_normally():
    # embedding == tokenizer length: the ordinary case must be unaffected.
    model, tokenizer = _build(VOCAB_TOK, VOCAB_TOK)
    trained_rows = model.get_input_embeddings().weight.detach()[:VOCAB_TOK].clone()

    add_new_tokens(model, tokenizer, new_tokens=["<newA>", "<newB>"])

    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    assert emb.shape[0] == VOCAB_TOK + 2, "non-padded model must grow to fit"
    assert torch.equal(emb[:VOCAB_TOK], trained_rows), "trained rows corrupted"
    assert model.config.vocab_size == VOCAB_TOK + 2
    assert emb.data_ptr() == head.data_ptr()
    for offset in range(2):
        row = emb[VOCAB_TOK + offset]
        assert torch.isfinite(row).all() and row.abs().sum() > 0


if __name__ == "__main__":
    test_padded_embedding_preserves_trained_rows_and_places_new_tokens()
    test_non_padded_embedding_still_grows_normally()
    print("ok")


def test_add_new_token_keeps_negative_trained_rows_in_the_mean():
    model, tokenizer = _build(4, 4)
    weight = model.get_input_embeddings().weight
    with torch.no_grad():
        weight[0].fill_(-1)
        weight[1].fill_(-2)
        weight[2].fill_(-3)
        weight[3].zero_()
    expected = torch.full((model.config.hidden_size,), -2.0)
    add_new_tokens(model, tokenizer, new_tokens=["<new>"])
    new_id = tokenizer.convert_tokens_to_ids("<new>")
    torch.testing.assert_close(model.get_input_embeddings().weight[new_id], expected)
    loss = model(torch.tensor([[new_id, 0]]), labels=torch.tensor([[new_id, 0]])).loss
    assert torch.isfinite(loss)


@pytest.mark.parametrize("row_value, untrained", [(-3.0, False), (0.0, True), (1e-18, True), (-1e-18, True)])
def test_frozen_token_validation_uses_magnitude(row_value: float, untrained: bool):
    model, tokenizer = _build(4, 4)
    with torch.no_grad():
        model.get_input_embeddings().weight.fill_(1)
        model.get_input_embeddings().weight[2].fill_(row_value)
    model.requires_grad_(False)
    original = model.get_input_embeddings().weight.clone()
    dataset = Dataset.from_dict({"input_ids": [[2, 3]]})
    if untrained:
        with pytest.raises(ValueError, match="Untrained tokens"):
            fix_untrained_tokens(model, tokenizer, dataset)
    else:
        fix_untrained_tokens(model, tokenizer, dataset)
    torch.testing.assert_close(model.get_input_embeddings().weight, original)


def test_interpolation_mixes_in_the_pieces_the_token_replaces():
    model, tokenizer = _build(8, 8)
    with torch.no_grad():
        for i in range(8):
            model.get_input_embeddings().weight[i].fill_(i + 1)
    assert tokenizer("tok6 tok7", add_special_tokens=False).input_ids == [6, 7]
    add_new_tokens(model, tokenizer, new_tokens=["tok6 tok7"],
                   method="interpolation", interpolation=0.5)
    new_id = tokenizer.convert_tokens_to_ids("tok6 tok7")
    # mean(1..8) = 4.5, mean(7, 8) = 7.5, so 0.5 * 4.5 + 0.5 * 7.5 = 6.0.
    expected = torch.full((model.config.hidden_size,), 6.0)
    torch.testing.assert_close(model.get_input_embeddings().weight[new_id], expected)
    torch.testing.assert_close(model.get_output_embeddings().weight[new_id], expected)


def test_interpolation_token_with_no_pieces_gets_the_trained_mean():
    model, tokenizer = _build(8, 8)
    with torch.no_grad():
        for i in range(8):
            model.get_input_embeddings().weight[i].fill_(i + 1)
    assert tokenizer("  ", add_special_tokens=False).input_ids == []
    add_new_tokens(model, tokenizer, new_tokens=["  "], method="interpolation")
    new_id = tokenizer.convert_tokens_to_ids("  ")
    expected = torch.full((model.config.hidden_size,), 4.5)
    torch.testing.assert_close(model.get_input_embeddings().weight[new_id], expected)


class _Processor:
    """Stands in for a vision processor: no add_tokens, the tokenizer is an attribute."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer


def test_processor_and_composite_config():
    # Gemma 3 vision loads as a processor + Gemma3Config, whose vocab_size lives on text_config.
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration

    _, tokenizer = _build(VOCAB_TOK, PADDED)
    torch.manual_seed(0)
    cfg = Gemma3Config(
        text_config=dict(
            vocab_size=PADDED, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        ),
        vision_config=dict(
            hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            image_size=28, patch_size=14,
        ),
        mm_tokens_per_image=1,
    )
    model = Gemma3ForConditionalGeneration(cfg).eval()
    assert not hasattr(model.config, "vocab_size")
    trained_rows = model.get_input_embeddings().weight.detach()[:VOCAB_TOK].clone()

    processor = _Processor(tokenizer)
    add_new_tokens(model, processor, new_tokens=["<newA>", "<newB>"])

    emb = model.get_input_embeddings().weight
    assert emb.shape[0] == PADDED
    assert model.config.get_text_config().vocab_size == PADDED
    assert torch.equal(emb.detach()[:VOCAB_TOK], trained_rows)
    ids = processor.tokenizer.convert_tokens_to_ids(["<newA>", "<newB>"])
    assert ids == [VOCAB_TOK, VOCAB_TOK + 1]
    out = model(input_ids=torch.tensor([ids]))
    assert torch.isfinite(out.logits).all()


@pytest.mark.parametrize("method", ["mean", "interpolation"])
@pytest.mark.parametrize("rows", [VOCAB_TOK, PADDED])
def test_add_new_tokens_to_reward_model(method, rows):
    from transformers import LlamaForSequenceClassification

    lm, tokenizer = _build(VOCAB_TOK, rows)
    lm.config.num_labels = 1
    model = LlamaForSequenceClassification(lm.config)
    assert model.get_output_embeddings() is None
    before = model.get_input_embeddings().weight.detach().clone()
    score = model.score.weight.detach().clone()
    mean = before[before.abs().amax(1) > 1e-16].mean(0)
    add_new_tokens(model, tokenizer, ["tok3 tok5"], method = method, pad_to_multiple_of = 32)
    after = model.get_input_embeddings().weight.detach()
    assert after.shape[0] == model.config.vocab_size == PADDED
    assert tokenizer.convert_tokens_to_ids("tok3 tok5") == VOCAB_TOK
    assert torch.equal(before[:VOCAB_TOK], after[:VOCAB_TOK])
    expected = mean if method == "mean" else (mean + before[[3, 5]].mean(0)) / 2
    torch.testing.assert_close(after[VOCAB_TOK], expected)
    tail = after[VOCAB_TOK + 1:]
    torch.testing.assert_close(tail, before[VOCAB_TOK + 1:] if rows == PADDED else mean.expand_as(tail))
    assert torch.equal(score, model.score.weight)
    assert model._need_to_train_embeddings


def test_a_composite_config_without_tie_word_embeddings_grows_untied():
    """The top config of Inkling-2 has no `tie_word_embeddings`: adding a token stopped with AttributeError."""
    model, tokenizer = _build(VOCAB_TOK, VOCAB_TOK)
    text_config = LlamaConfig(**{**model.config.to_dict(), "tie_word_embeddings": False})
    model = LlamaForCausalLM(text_config).eval()

    class CompositeConfig(LlamaConfig):
        def __getattribute__(self, name):
            if name == "tie_word_embeddings":
                raise AttributeError(f"'CompositeConfig' object has no attribute '{name}'")
            return super().__getattribute__(name)

        def get_text_config(self, *args, **kwargs):
            return text_config

    embedding = model.get_input_embeddings().weight.detach().clone()
    head = model.get_output_embeddings().weight.detach().clone()
    model.config = CompositeConfig(**{k: v for k, v in text_config.to_dict().items() if k != "tie_word_embeddings"})
    add_new_tokens(model, tokenizer, new_tokens=["<newA>"])

    new_embedding, new_head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    assert new_embedding.shape[0] == new_head.shape[0] == VOCAB_TOK + 1
    assert new_embedding.data_ptr() != new_head.data_ptr(), "an untied model must stay untied"
    assert torch.equal(new_embedding[:VOCAB_TOK], embedding) and torch.equal(new_head[:VOCAB_TOK], head)
    assert torch.allclose(new_embedding[VOCAB_TOK], embedding.mean(0), atol=1e-6)


@pytest.mark.parametrize("rows, head_rows, expected", [
    (VOCAB_TOK, VOCAB_TOK, VOCAB_TOK + 1),
    (PADDED, VOCAB_TOK, PADDED),
    (PADDED, PADDED, VOCAB_TOK + 1),
])
def test_unpadded_vocab_size_covers_the_new_token(rows, head_rows, expected):
    """A stale value reloads a random lm_head (Inkling-2) or cuts off the new token's logit (Inkling)."""
    model, tokenizer = _build(VOCAB_TOK, rows)
    model.config.tie_word_embeddings = False
    model.lm_head = torch.nn.Linear(model.config.hidden_size, head_rows, bias=False)
    model.config.unpadded_vocab_size = VOCAB_TOK
    add_new_tokens(model, tokenizer, new_tokens=["<newA>"])
    assert model.config.unpadded_vocab_size == expected
