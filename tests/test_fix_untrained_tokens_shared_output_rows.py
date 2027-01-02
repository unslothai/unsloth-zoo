# SPDX-License-Identifier: AGPL-3.0-only
import logging
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from transformers import DataCollatorForSeq2Seq, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from unsloth_zoo import tokenizer_utils
from unsloth_zoo.dataset_utils import sft_prepare_dataset

START, END, THINK, PAD, FIRST_ADDED, VOCAB = 40, 41, 42, 6, 40, 64
CHAT = "{% for m in messages %}{{ '<|im_start|>' + m['role'] + ' ' + m['content'] + '<|im_end|>\\n' }}{% endfor %}"
TEXT = "<|im_start|>user hi<|im_end|>\n<|im_start|>assistant yes<|im_end|>\n"
TURNS = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yes"}]


@pytest.fixture
def tokenizer():
    words = {word: i for i, word in enumerate(["<unk>", "user", "assistant", "hi", "yes", *(f"w{i}" for i in range(FIRST_ADDED - 5))])}
    inner = Tokenizer(models.WordLevel(words, unk_token = "<unk>"))
    inner.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = inner, unk_token = "<unk>", eos_token = "w0", pad_token = "w1")
    tokenizer.add_tokens([AddedToken(token, special = True) for token in ("<|im_start|>", "<|im_end|>", "<think>")])
    tokenizer.chat_template = CHAT
    assert tokenizer.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>", "<think>"]) == [START, END, THINK]
    return tokenizer


def _model(tied = True, shared = range(FIRST_ADDED, VOCAB), like = END):
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size = VOCAB, hidden_size = 32, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
        num_key_value_heads = 2, head_dim = 16, tie_word_embeddings = tied, _name_or_path = "test/base",
    ))
    with torch.no_grad():
        model.lm_head.weight[list(shared)] = model.lm_head.weight[like].clone()
    return model


def _lora(model, **kwargs):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"], task_type = "CAUSAL_LM", **kwargs))


def _said(model, tokenizer, rows, caplog, **trainer):
    caplog.clear()
    logger = tokenizer_utils.logger
    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING):
            data = Dataset.from_list(rows)
            tokenizer_utils.fix_untrained_tokens(model, tokenizer, data)
            args = SimpleNamespace(max_length = 256, dataset_num_proc = 1)
            sft_prepare_dataset(SimpleNamespace(_unsloth_model_ref = model, **trainer), data, tokenizer, args, False, None, "train")
    finally:
        logger.removeHandler(caplog.handler)
    return "".join(record.getMessage() for record in caplog.records if "trainable_token_indices" in record.getMessage())


ROW = [START, 1, 3, END, START, 2, THINK, 4, END]
TEXT_WITH_THINK = TEXT.replace("yes", "<think> yes")
PAIR = {"prompt": TURNS[:1], "completion": [{"role": "assistant", "content": "<think> yes"}]}


@pytest.mark.parametrize("tied, advice", [(True, "[41, 42]"), (False, "{'lm_head': [41, 42]}")])
@pytest.mark.parametrize("row", [
    {"text": TEXT_WITH_THINK, "source": "wiki"}, {"messages": PAIR["prompt"] + PAIR["completion"], "tools": [{"name": "f"}]}, PAIR,
    {"completion": PAIR["completion"], "prompt": PAIR["prompt"]}, {"input_ids": ROW}, {"input_ids": [PAD] * 3 + ROW + [PAD] * 3},
], ids = ["text", "messages", "prompt_completion", "completion_first", "input_ids", "padded"])
def test_a_stop_token_without_its_own_row_is_named(tokenizer, caplog, tied, advice, row):
    said = _said(_lora(_model(tied)), tokenizer, [row] * 3, caplog)
    assert "<|im_end|> (its output row is the same as 23 others)" in said and f"trainable_token_indices = {advice}`" in said


@pytest.mark.parametrize("tied, advice", [(True, [END]), (False, {"lm_head": [END]})])
def test_the_advice_lets_a_lora_learn_to_stop(tokenizer, caplog, tied, advice):
    ids = tokenizer(TEXT, return_tensors = "pt")["input_ids"]
    chance = {}
    for name, kwargs in {"as before": {}, "advised": {"trainable_token_indices": advice}}.items():
        model = _lora(_model(tied), **kwargs)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 3e-2)
        for _ in range(60):
            model(input_ids = ids, labels = ids).loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        probs = model(input_ids = ids).logits.softmax(-1)[0]
        if not kwargs:
            shared = probs[:, FIRST_ADDED:]
            assert torch.equal(shared, shared[:, :1].expand_as(shared))
        chance[name] = probs[-2, END].item()
    assert chance["as before"] <= 1 / 24 + 1e-6 and chance["advised"] > 0.5
    assert _said(model, tokenizer, [{"text": TEXT}], caplog) == ""


@pytest.mark.parametrize("row", [{"text": "hi yes"}, {"prompt": "hi ", "completion": "yes"}])
def test_preparation_adds_shared_eos(tokenizer, caplog, row):
    tokenizer.eos_token = "<|im_end|>"
    assert "trainable_token_indices = [41]" in _said(_lora(_model()), tokenizer, [row], caplog)


def test_zero_output_rows_with_trained_inputs(tokenizer, caplog):
    model = _model(False)
    with torch.no_grad():
        model.lm_head.weight[FIRST_ADDED:].zero_()
    assert "'lm_head': [41]" in _said(_lora(model), tokenizer, [{"text": TEXT}], caplog)


@pytest.mark.parametrize("model", [
    lambda: _lora(_model(), trainable_token_indices = [END]),
    lambda: _lora(_model(), modules_to_save = ["lm_head"]),
    lambda: _model(),
    lambda: _lora(_model(shared = [END])),
    lambda: _lora(_model(shared = [START, THINK], like = START)),
], ids = ["trained_row", "trained_head", "full_finetuning", "own_row", "tokens_that_end_no_row"])
def test_nothing_is_said_when_the_token_can_be_learned(tokenizer, caplog, model):
    assert _said(model(), tokenizer, [{"text": TEXT_WITH_THINK}], caplog) == ""


def test_metadata_is_not_training_text(tokenizer, caplog):
    assert _said(_lora(_model()), tokenizer, [{"text": "hi yes", "source": TEXT, "messages": TURNS}], caplog) == ""


@pytest.mark.parametrize("offset, warn", [(15, False), (-15, True)])
def test_bias_distinguishes_equal_weights(tokenizer, caplog, offset, warn):
    model = _model()
    bias = torch.zeros(VOCAB)
    bias[END] = offset
    model.lm_head.bias = torch.nn.Parameter(bias)
    assert bool(_said(_lora(model), tokenizer, [{"text": TEXT}], caplog)) == warn


def test_advice_targets_the_registered_output(tokenizer, caplog):
    model = _model(tied = False)
    model.embed_out = model.lm_head
    del model.lm_head
    model.get_output_embeddings = lambda: model.embed_out
    said = _said(_lora(model), tokenizer, [{"text": TEXT}], caplog)
    assert "trainable_token_indices = {'embed_out': [41]}" in said


def test_only_selected_rows_can_learn(tokenizer, caplog):
    model = _lora(_model(), trainable_token_indices = [THINK])
    said = _said(model, tokenizer, [{"text": TEXT}], caplog)
    assert "same as 22 others" in said and "trainable_token_indices = [41, 42]" in said


def test_frozen_token_adapter_uses_its_actual_rows(tokenizer):
    model = _lora(_model(), trainable_token_indices = [END, THINK])
    delta = model.get_output_embeddings().token_adapter.trainable_tokens_delta["default"]
    delta.requires_grad_(False)
    rows = [{"input_ids": [3, END]}]
    def peers():
        shared, _ = tokenizer_utils._shared_output_rows(model, tokenizer, rows)
        return shared.get("<|im_end|>", 0)

    assert peers() == 23
    delta[1, 0] += 1
    assert peers() == 22
    delta[0, 0] += 2
    assert peers() == 0


def test_advice_keeps_untied_input_rows(tokenizer):
    model = _lora(_model(False), trainable_token_indices = {"embed_tokens": [3], "lm_head": [THINK]})
    _, advice = tokenizer_utils._shared_output_rows(model, tokenizer, [{"input_ids": [3, END]}])
    fixed = _lora(_model(False), trainable_token_indices = advice)
    assert fixed.get_input_embeddings().token_adapter.token_indices["default"] == [3]
    assert fixed.get_output_embeddings().token_adapter.token_indices["default"] == [END, THINK]


def test_tensor_ids(tokenizer):
    rows = [{"input_ids": torch.tensor(ROW)}]
    assert tokenizer_utils._added_tokens_of_rows(rows, tokenizer) == ({END}, {THINK})


def test_masked_prompt_keeps_first_answer_token(tokenizer, caplog):
    row = {"input_ids": ROW, "labels": [-100] * 6 + [THINK, 4, END]}
    assert "trainable_token_indices = [41, 42]" in _said(_lora(_model()), tokenizer, [row], caplog)


def test_only_exposed_columns_affect_targets(tokenizer):
    rows = Dataset.from_list([{"input_ids": [3, 4, END], "labels": [-100, 4, -100]}])
    for show in (False, True):
        data = rows.with_format("torch", columns = ["input_ids"], output_all_columns = show)
        assert tokenizer_utils._added_tokens_of_rows(data, tokenizer)[0] == (set() if show else {END})


@pytest.mark.parametrize("fields", [{"assistant_masks": [0, 1, 1, 0, 0]}, {"seq_lengths": [3, 2]}])
def test_shared_stop_before_a_different_suffix(tokenizer, caplog, fields):
    row = {"input_ids": [3, 4, END, 3, tokenizer.eos_token_id], **fields}
    assert "trainable_token_indices = [41]" in _said(_lora(_model()), tokenizer, [row], caplog)


def test_seq2seq_uses_explicit_labels(tokenizer, caplog):
    row = {"input_ids": [3, 4, END], "labels": [-100, 4, END], "assistant_masks": [0, 1, 0]}
    collator = DataCollatorForSeq2Seq(tokenizer)
    assert "trainable_token_indices = [41]" in _said(_lora(_model()), tokenizer, [row], caplog, data_collator = collator)


def test_the_warning_follows_the_labels_of_trls_own_collator(tokenizer, caplog):
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    row = {"input_ids": [3, 4, END], "labels": [-100, 4, END], "assistant_masks": [0, 1, 0]}
    # Older TRL also applies the mask, so the stop token is not trained there.
    labels = DataCollatorForLanguageModeling(pad_token_id = PAD)([row])["labels"][0].tolist()
    said = _said(_lora(_model()), tokenizer, [row], caplog)
    assert ("trainable_token_indices = [41]" in said) == (labels[-1] == END)


def test_supervised_stop_can_share_the_pad_id(tokenizer, caplog):
    tokenizer.pad_token = "<|im_end|>"
    model = _lora(_model())
    for target in (END, -100):
        row = {"input_ids": [3, 4, END], "labels": [-100, 4, target]}
        assert bool(_said(model, tokenizer, [row], caplog)) == (target == END)


def test_transformers_lm_rebuilds_labels(tokenizer):
    from transformers import DataCollatorForLanguageModeling
    collator = DataCollatorForLanguageModeling(tokenizer, mlm = False)
    trainer = SimpleNamespace(data_collator = collator)
    for pad, target in (("w1", -100), ("<|im_end|>", END)):
        tokenizer.pad_token = pad
        row = {"input_ids": [3, 4, END], "labels": [-100, 4, target]}
        ends, _ = tokenizer_utils._added_tokens_of_rows([row], tokenizer, trainer)
        assert (END in ends) == (collator([row])["labels"][0, -1].item() == END)


def test_stop_matches_the_collated_target(tokenizer):
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    fields = DataCollatorForLanguageModeling.__dataclass_fields__
    kwargs = {"max_length": 2} if "max_length" in fields else {}
    collator = DataCollatorForLanguageModeling(pad_token_id = PAD, **kwargs)
    trainer = SimpleNamespace(data_collator = collator)
    for row in ({"input_ids": [3, END, 4]}, {"input_ids": [3, 4, END]},
                {"input_ids": [3, 4, END], "assistant_masks": [0, 1, 0]}):
        ends, _ = tokenizer_utils._added_tokens_of_rows([row], tokenizer, trainer)
        assert (END in ends) == (collator([row])["labels"][0, -1].item() == END)


def test_collator_installed_after_preparation(tokenizer, monkeypatch):
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    said = []
    monkeypatch.setattr(tokenizer_utils.logger, "warning", said.append)

    class Trainer:
        def __init__(self):
            self._unsloth_model_ref = _lora(_model())
            data_collator = DataCollatorForLanguageModeling(pad_token_id = PAD)
            data = Dataset.from_list([{"input_ids": [3, 4, END], "assistant_masks": [0, 1, 0]}])
            args = SimpleNamespace(max_length = 256, dataset_num_proc = 1)
            rows = sft_prepare_dataset(self, data, tokenizer, args, False, None, "train")
            self.target = data_collator([rows[0]])["labels"][0, -1].item()

    target = Trainer().target
    assert any("trainable_token_indices" in msg for msg in said) == (target == END)


def test_custom_transform_is_not_bypassed(tokenizer):
    rows = Dataset.from_list([{"input_ids": [3, END]}]).with_transform(lambda batch: {"input_ids": [[3, 4]]})
    assert not tokenizer_utils._added_tokens_of_rows(rows, tokenizer)[0]


def test_pictures_are_not_decoded_to_look_for_tokens(tokenizer, monkeypatch):
    from datasets import Image
    row = {"input_ids": ROW, "image": {"bytes": b"no picture", "path": None}}
    rows = Dataset.from_list([row]).cast_column("image", Image())
    monkeypatch.setattr(Image, "decode_example", lambda *a, **k: pytest.fail("decoded"))
    assert tokenizer_utils._added_tokens_of_rows(rows, tokenizer)[0] == {END}


@pytest.mark.parametrize("rows", [
    [("a", "b")], ["text"], [{"input_ids": [ROW]}], [{"input_ids": None}], {"train": []}, iter([{"text": TEXT}]), None,
    Dataset.from_list([{"input_ids": [ROW]}]),
], ids = ["tuples", "strings", "nested", "none_ids", "dict", "stream", "none", "nested_dataset"])
def test_rows_of_another_kind_do_not_stop_the_training(tokenizer, rows):
    tokenizer_utils.warn_shared_output_rows(_lora(_model()), tokenizer, rows)


def test_the_cpu_trainer_says_it_too(tokenizer, monkeypatch):
    from unsloth_zoo.cpu.trainer import _make_cpu_sft_trainer
    said = []
    monkeypatch.setattr(tokenizer_utils, "warn_shared_output_rows", lambda *given: said.append(given))

    class SFT:
        def __init__(self, model = None, args = None, **kwargs):
            self.model, self.processing_class, self.train_dataset = model, tokenizer, ["rows"]
    trainer = _make_cpu_sft_trainer(SFT)(model = None, args = SimpleNamespace(dataset_num_proc = None))
    assert said == [(None, tokenizer, ["rows"], trainer)]
