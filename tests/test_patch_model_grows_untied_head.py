# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch
from torch import nn

pytest.importorskip("bitsandbytes")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from unsloth_zoo.patching_utils import patch_model_and_tokenizer

ROWS, GROWN = 64, 96
SIZES = dict(
    vocab_size = ROWS, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
    num_attention_heads = 2, num_key_value_heads = 2,
)
IDS = torch.arange(3, 12)[None]


class _Tokenizer:
    def __init__(self, length):
        self.length = length

    def __len__(self):
        return self.length


class _PackedHead(nn.Linear):

    _unsloth_packed_lm_head = True

    def __init__(self, weight):
        super().__init__(weight.shape[1], weight.shape[0], bias = False, device = "meta")
        del self._parameters["weight"]
        self.register_buffer("weight_packed", weight.detach().clone())
        self.densified = 0

    @property
    def weight(self):
        return self.weight_packed.clone()

    def forward(self, x):
        return x @ self.weight_packed.t()

    def unsloth_decode_rows(self, start, stop, dtype = None):
        return self.weight_packed[start:stop]

    def unsloth_densify(self, reason = ""):
        weight = self._buffers.pop("weight_packed")
        self.__class__ = nn.Linear
        self.weight = nn.Parameter(weight, requires_grad = False)
        self.densified += 1


def _llama(tied = False, dtype = torch.float32):
    torch.manual_seed(0)
    config = transformers.LlamaConfig(tie_word_embeddings = tied, **SIZES)
    return transformers.LlamaForCausalLM(config).to(dtype).eval()


def _mixtral():
    # Its loss reshapes by model.vocab_size, not by the config.
    config = transformers.MixtralConfig(num_local_experts = 2, tie_word_embeddings = False, **SIZES)
    return transformers.MixtralForCausalLM(config).eval()


def _llava(tied = False):
    # Its loss reshapes by config.text_config.vocab_size.
    vision = transformers.CLIPVisionConfig(
        hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
        image_size = 28, patch_size = 14,
    )
    config = transformers.LlavaConfig(
        text_config = transformers.LlamaConfig(tie_word_embeddings = tied, **SIZES), vision_config = vision,
        tie_word_embeddings = tied,
    )
    return transformers.LlavaForConditionalGeneration(config).eval()


def _state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _tables(model):
    return model.get_input_embeddings().weight, model.get_output_embeddings().weight


def _patch(model, length):
    patch_model_and_tokenizer(model, _Tokenizer(length), downcast_rope = False)


def _assert_reloads_equal(model, path):
    model.save_pretrained(path)
    again = type(model).from_pretrained(path).to(model.dtype)  # the dtype argument is torch_dtype before 4.56
    saved, loaded = model.state_dict(), again.state_dict()
    assert saved.keys() == loaded.keys()
    assert all(torch.equal(saved[k], loaded[k]) for k in saved)


@pytest.mark.parametrize("build", [
    _llama, lambda: _llama(dtype = torch.bfloat16), _mixtral, _llava,
], ids = ["llama", "llama-bf16", "mixtral", "llava"])
def test_untied_head_grows_with_the_embedding_and_reloads(build, tmp_path):
    model = build()
    old = [w.detach().clone() for w in _tables(model)]
    with torch.no_grad():
        before = model(input_ids = IDS).logits

    _patch(model, GROWN)

    assert model.config.get_text_config().vocab_size == GROWN
    assert model.get_output_embeddings().out_features == GROWN
    for weight, base in zip(_tables(model), old):
        assert weight.shape[0] == GROWN
        assert torch.equal(weight[:ROWS], base)
        # The mean, so a new token never outscores real ones and every load is identical.
        mean = base.mean(0, dtype = torch.float32).to(base.dtype)
        assert torch.equal(weight[ROWS:], mean.expand(GROWN - ROWS, -1))
    with torch.no_grad():
        after = model(input_ids = IDS).logits
    torch.testing.assert_close(after[..., :ROWS], before)
    assert after.argmax(-1).max() < ROWS
    labels = IDS.clone()
    labels[0, -1] = GROWN - 1
    loss = model(input_ids = labels, labels = labels).loss
    loss.backward()
    assert loss.isfinite() and model.get_output_embeddings().weight.grad.isfinite().all()
    _assert_reloads_equal(model, tmp_path)


def test_packed_head_is_decoded_only_to_grow(tmp_path):
    model = _llama()
    dense = model.lm_head.weight.detach().clone()
    model.lm_head = head = _PackedHead(model.lm_head.weight)
    _patch(model, ROWS)
    assert model.lm_head is head and head.densified == 0

    _patch(model, GROWN)
    assert head.densified == 1
    assert model.lm_head.weight.shape[0] == GROWN
    assert torch.equal(model.lm_head.weight[:ROWS], dense)
    _assert_reloads_equal(model, tmp_path)


class _QuantizedWeight(torch.Tensor):

    @classmethod
    def __torch_function__(cls, func, types, args = (), kwargs = None):
        if func in (torch.Tensor.mean, torch.Tensor.__setitem__, torch.Tensor.copy_):
            raise NotImplementedError(func.__name__)
        return super().__torch_function__(func, types, args, kwargs or {})


def test_a_quantized_head_is_left_alone():
    model = _llama()
    weight = model.lm_head.weight.detach().clone().as_subclass(_QuantizedWeight)
    model.lm_head.weight = nn.Parameter(weight, requires_grad = False)
    _patch(model, GROWN)
    assert model.get_input_embeddings().weight.shape[0] == GROWN
    assert type(model.lm_head.weight.data) is _QuantizedWeight and model.lm_head.weight.shape[0] == ROWS
    with torch.no_grad():
        assert model(input_ids = IDS).logits.shape[-1] == ROWS


class _CustomHead(nn.Module):

    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight)

    def forward(self, x):
        return x @ self.weight.t()


def test_a_custom_head_module_does_not_fail_the_load():
    model = _llama()
    dense = model.lm_head.weight.detach().clone()
    model.lm_head = _CustomHead(dense.clone())
    _patch(model, GROWN)
    assert model.get_input_embeddings().weight.shape[0] == GROWN
    assert torch.equal(model.lm_head.weight, dense)


@pytest.mark.parametrize("rows", [ROWS - 8, GROWN + 8], ids = ["shorter", "longer"])
@pytest.mark.parametrize("packed", [False, True], ids = ["dense", "packed"])
def test_a_head_with_its_own_row_count_is_left_alone(rows, packed):
    model = _llama()
    dense = torch.randn(rows, SIZES["hidden_size"])
    model.lm_head = nn.Linear(dense.shape[1], rows, bias = False)
    model.lm_head.weight = nn.Parameter(dense.clone())
    if packed:
        model.lm_head = _PackedHead(dense)
    _patch(model, GROWN)
    assert model.get_input_embeddings().weight.shape[0] == GROWN
    assert torch.equal(model.lm_head.weight, dense)
    assert not packed or model.lm_head.densified == 0


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("length", [ROWS - 8, ROWS])
def test_a_tokenizer_that_fits_changes_nothing(tied, length, monkeypatch):
    model = _llama(tied)
    before = _state(model)
    monkeypatch.setattr(model, "resize_token_embeddings", lambda *a, **k: pytest.fail("resized"))
    _patch(model, length)
    after = _state(model)
    assert model.config.vocab_size == ROWS
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)


def test_a_tied_head_keeps_sharing_the_embedding(monkeypatch):
    model = _llama(tied = True)
    old = model.get_input_embeddings().weight.detach().clone()
    monkeypatch.setattr(model, "resize_token_embeddings", lambda *a, **k: pytest.fail("resized"))
    _patch(model, GROWN)
    embed, head = _tables(model)
    assert embed is head and embed.shape[0] == GROWN and torch.equal(embed[:ROWS], old)


@pytest.mark.parametrize("tied", [False, True])
def test_a_ranks_chunk_of_a_sharded_load_is_not_grown(tied, monkeypatch):
    # Native FSDP2 sharded loading: this rank holds only a chunk of the rows.
    model = _llama(tied)
    embed, head = _tables(model)
    old = embed.detach().clone()
    for weight in {id(embed): embed, id(head): head}.values():
        weight._unsloth_fsdp2_preload = {"shape": (2 * ROWS, 16), "rows": (0, ROWS), "world": 2, "rank": 0}
    monkeypatch.setattr(model, "resize_token_embeddings", lambda *a, **k: pytest.fail("resized"))
    _patch(model, GROWN)
    after = _tables(model)
    assert after[0] is embed and after[1] is head and torch.equal(embed, old)
    assert embed._unsloth_fsdp2_preload["world"] == 2 and model.config.vocab_size == ROWS


@pytest.mark.parametrize("tied", [False, True])
def test_two_loads_grow_the_same_fp16_rows(tied):
    tables = []
    for _ in range(2):
        model = _llama(tied, dtype = torch.float16)
        torch.manual_seed(len(tables))
        _patch(model, GROWN)
        tables.append(_tables(model))
    for one, two in zip(*tables):
        assert one.dtype == torch.float16 and one.isfinite().all() and torch.equal(one, two)


@pytest.mark.parametrize("build", [_llama, _llava], ids = ["llama", "llava"])
def test_a_tied_model_grows_and_reloads(build, tmp_path):
    model = build(tied = True)
    old = model.get_input_embeddings().weight.detach().clone()
    _patch(model, GROWN)
    embed, head = _tables(model)
    assert embed is head and model.config.get_text_config().vocab_size == GROWN
    assert torch.equal(embed[ROWS:], old.mean(0).expand(GROWN - ROWS, -1))
    embed.requires_grad_(True)
    labels = IDS.clone()
    labels[0, -1] = GROWN - 1
    model(input_ids = labels, labels = labels).loss.backward()
    assert embed.grad.isfinite().all()
    _assert_reloads_equal(model, tmp_path)


def _set_table(model, table, two_parameters = False):
    embed = nn.Parameter(table)
    model.model.embed_tokens.weight = embed
    model.lm_head.weight = nn.Parameter(table) if two_parameters else embed


def _mapped(table):
    # A fixed size, as safetensors gives them on the CPU.
    mapped = torch.frombuffer(bytearray(table.numpy().tobytes()), dtype = table.dtype).view_as(table)
    assert not mapped.untyped_storage().resizable()
    return mapped


@pytest.mark.parametrize("config_tied", [True, False])
@pytest.mark.parametrize("two_parameters", [True, False])
@pytest.mark.parametrize("mapped", [True, False])
def test_a_shared_table_grows_as_one_parameter(config_tied, two_parameters, mapped):
    model = _llama(config_tied)
    old = model.get_input_embeddings().weight.detach().clone()
    _set_table(model, _mapped(old) if mapped else old.clone(), two_parameters)
    _patch(model, GROWN)
    embed, head = _tables(model)
    assert embed is head and embed.shape[0] == GROWN and torch.equal(embed[:ROWS], old)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.int8])
def test_stored_fp8_and_int8_rows_grow(dtype):
    model = _llama(tied = True)
    old = (model.get_input_embeddings().weight.detach() * 50).to(dtype)
    embed = nn.Parameter(old.clone(), requires_grad = False)
    model.model.embed_tokens.weight = model.lm_head.weight = embed
    _patch(model, GROWN)
    embed, head = _tables(model)
    rows = old.float().mean(0).to(dtype) if dtype.is_floating_point else torch.zeros(16, dtype = dtype)
    assert embed is head and embed.dtype == dtype and torch.equal(embed[:ROWS].float(), old.float())
    assert torch.equal(embed[ROWS:].float(), rows.float().expand(GROWN - ROWS, -1))


def test_growing_does_not_write_into_the_tensor_behind_the_table():
    model = _llama(tied = True)
    old = model.get_input_embeddings().weight.detach().clone()
    storage = torch.cat((old, torch.full_like(old, 7)))
    _set_table(model, storage[:ROWS])
    _patch(model, GROWN)
    assert torch.equal(_tables(model)[0][:ROWS], old) and bool((storage[ROWS:] == 7).all())


def test_a_remote_vision_config_keeps_its_language_vocabulary_in_step():
    # Remote code names the section language_config or llm_config, which get_text_config() does not find.
    model = _llama(tied = True)
    model.config.language_config = transformers.LlamaConfig(**SIZES)
    _patch(model, GROWN)
    assert model.config.vocab_size == model.config.language_config.vocab_size == GROWN


@pytest.mark.parametrize("length", [ROWS - 8, ROWS])
def test_a_padded_table_keeps_the_nested_vocabulary(length):
    model = _llava(tied = True)
    config = model.config.to_dict()
    embed = _state(model)
    _patch(model, length)
    assert model.config.get_text_config().vocab_size == ROWS
    assert model.config.to_dict().get("vocab_size") == config.get("vocab_size")
    assert _tables(model)[0] is _tables(model)[1]
    assert all(torch.equal(embed[k], v) for k, v in _state(model).items())
