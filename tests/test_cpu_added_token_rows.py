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

import pytest
import torch


def _model(tied, marked = True):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size = 66, hidden_size = 32, intermediate_size = 64,
                                         num_hidden_layers = 1, num_attention_heads = 4, num_key_value_heads = 4,
                                         tie_word_embeddings = tied))
    with torch.no_grad():
        for table in (model.model.embed_tokens.weight, model.lm_head.weight):
            table[64:] = table[:64].mean(0)
    if marked:
        model._need_to_train_embeddings = True
        model.model._need_to_train_embeddings = True
    return model


def _new_rows(model):
    with torch.no_grad():
        inputs = model.get_input_embeddings()(torch.tensor([64, 65]))
        outputs = model.get_output_embeddings()(torch.eye(32))[:, [64, 65]].T
    return inputs.clone(), outputs.clone()


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("indices", [None, [64, 65]])
def test_added_tokens_train_input_and_output_rows(tied, indices):
    from unsloth_zoo.cpu.loader import FastCPUModel
    kwargs = {} if indices is None else {"trainable_token_indices": indices}
    model = FastCPUModel.get_peft_model(_model(tied), r = 4, target_modules = ["q_proj", "v_proj"],
                                        use_gradient_checkpointing = False, **kwargs)
    before = _new_rows(model)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = 1.0)
    ids = torch.tensor([[1, 64, 2, 65, 3, 64, 65, 4]])
    for _ in range(2):
        model(input_ids = ids, labels = ids).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    after = _new_rows(model)
    for side, name in enumerate(("inputs", "outputs")):
        assert all((after[side][i] != before[side][i]).any() for i in range(2)), name
    assert (after[1][0] != after[1][1]).any()
    if tied and indices is None:
        names = [n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
        assert len(names) == 1 and "embed_tokens" in names[0], names


def test_explicit_mapping_and_unmarked_models_are_kept():
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = FastCPUModel.get_peft_model(_model(False), r = 4, target_modules = ["q_proj"],
                                        trainable_token_indices = {"embed_tokens": [64, 65]})
    config = model.peft_config["default"]
    assert config.trainable_token_indices == {"embed_tokens": [64, 65]} and not config.modules_to_save
    plain = FastCPUModel.get_peft_model(_model(False, marked = False), r = 4, target_modules = ["q_proj"])
    config = plain.peft_config["default"]
    assert not config.modules_to_save and not config.trainable_token_indices


@pytest.mark.parametrize("saved", [["lm_head"], ["embed_tokens"]])
def test_tied_model_completing_a_saved_pair_trains_one_table(saved):
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = FastCPUModel.get_peft_model(_model(True), r = 4, target_modules = ["q_proj"],
                                        use_gradient_checkpointing = False, modules_to_save = list(saved))
    names = [n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    assert len(names) == 1 and "embed_tokens" in names[0], names
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight or \
        torch.equal(model.get_input_embeddings().weight, model.get_output_embeddings().weight)


@pytest.mark.parametrize("targets", [["q_proj", "model.embed_tokens"], r"model\.embed_tokens|.*q_proj"])
def test_qualified_lora_embedding_target_is_not_also_saved(targets):
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = FastCPUModel.get_peft_model(_model(False), r = 4, target_modules = targets,
                                        use_gradient_checkpointing = False)
    saved = model.peft_config["default"].modules_to_save or []
    assert not any(str(m).endswith("embed_tokens") for m in saved), saved
    assert any(str(m).endswith("lm_head") for m in saved), saved


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("saved", [None, ["lm_head"]])
def test_gpt2_named_tables_are_trained(tied, saved):
    from transformers import GPT2Config, GPT2LMHeadModel
    from unsloth_zoo.cpu.loader import FastCPUModel
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size = 66, n_embd = 32, n_layer = 1, n_head = 4, n_positions = 16,
                                       tie_word_embeddings = tied))
    with torch.no_grad():
        model.transformer.wte.weight[64:] = model.transformer.wte.weight[:64].mean(0)
        if not tied:
            model.lm_head.weight[64:] = model.lm_head.weight[:64].mean(0)
    model._need_to_train_embeddings = True
    model = FastCPUModel.get_peft_model(model, r = 4, target_modules = ["c_attn"], use_gradient_checkpointing = False,
                                        modules_to_save = saved)
    before = _new_rows(model)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = 1.0)
    ids = torch.tensor([[1, 64, 2, 65, 3, 64, 65, 4]])
    for _ in range(2):
        model(input_ids = ids, labels = ids).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    after = _new_rows(model)
    for side in range(2):
        assert all((after[side][i] != before[side][i]).any() for i in range(2)), side
    names = [n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    # PEFT re-ties only a bare embed_tokens entry, so a tied GPT-2 trains two table copies.
    assert len(names) == 2, names


@pytest.mark.parametrize("targets", [r"model\.embed_tokens|lm_head|.*q_proj", ["q_proj", "embed_tokens", "lm_head"]])
def test_layer_filtered_embedding_targets_still_train_the_tables(targets):
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = FastCPUModel.get_peft_model(_model(False), r = 4, target_modules = targets, layers_to_transform = [0],
                                        use_gradient_checkpointing = False)
    saved = model.peft_config["default"].modules_to_save or []
    for table in ("embed_tokens", "lm_head"):
        assert any(str(m).endswith(table) for m in saved), saved


@pytest.mark.parametrize("exclude", [["model.embed_tokens", "lm_head"], r"model\.embed_tokens|lm_head"])
def test_excluded_embedding_targets_still_train_the_tables(exclude):
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = FastCPUModel.get_peft_model(_model(False), r = 4, target_modules = r"model\.embed_tokens|lm_head|.*q_proj",
                                        exclude_modules = exclude, use_gradient_checkpointing = False)
    saved = model.peft_config["default"].modules_to_save or []
    for table in ("embed_tokens", "lm_head"):
        assert any(str(m).endswith(table) for m in saved), saved


@pytest.mark.parametrize("input_only", [False, True])
def test_sparse_adapter_restores_added_tokens_in_spare_rows(tmp_path, input_only):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from unsloth_zoo.cpu.loader import FastCPUModel
    from unsloth_zoo.tokenizer_utils import add_new_tokens

    base = tmp_path / "base"
    adapter = tmp_path / "adapter"
    _model(False, marked = False).save_pretrained(base)
    backend = Tokenizer(WordLevel({f"t{i}": i for i in range(64)}, unk_token = "t3"))
    PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "t0", eos_token = "t2",
                            unk_token = "t3").save_pretrained(base)
    load = dict(dtype = torch.float32, use_gradient_checkpointing = False, load_in_4bit = False)
    model, tokenizer = FastCPUModel.from_pretrained(str(base), **load)
    # Both tokens fit. PEFT sees an unchanged vocab_size and saves only the trained rows.
    add_new_tokens(model, tokenizer, ["<a>", "<b>"], method = "interpolation", interpolation = 0.75)
    indices = {"embed_tokens": [64, 65]} if input_only else [64]
    model = FastCPUModel.get_peft_model(
        model, r = 4, target_modules = ["q_proj"], trainable_token_indices = indices,
        use_gradient_checkpointing = False,
    )
    model.save_pretrained(adapter)
    tokenizer.save_pretrained(adapter)
    restored, tok = FastCPUModel.from_pretrained(str(adapter), **load)
    assert tok.convert_tokens_to_ids(["<a>", "<b>"]) == [64, 65]
    for actual, expected in zip(_new_rows(restored), _new_rows(model)):
        assert torch.equal(actual, expected)
