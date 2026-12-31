# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Preflight figures: Qwen2.5-0.5B student, 3B teacher, vocab 151936, 16 GB Mac."""

import types

import pytest

GB = 1024 ** 3
VOCAB = 151936
RESIDENT = int(2.881 * GB)
SYSTEM_16GB = 16 * GB


@pytest.fixture(autouse=True, scope="module")
def _install_shim():
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()


def _distill():
    import unsloth_zoo.mlx.distill as distill
    return distill


class FakeTokenizer:

    def __init__(self, offset=0):
        self.offset = offset

    def encode(self, text):
        return [ord(c) + self.offset for c in text]


def test_identical_tokenizers_pass():
    d = _distill()
    assert d.assert_tokenizers_compatible(FakeTokenizer(), FakeTokenizer(), VOCAB, VOCAB)


def test_width_mismatch_is_rejected():
    d = _distill()
    with pytest.raises(ValueError, match="logit widths differ"):
        d.assert_tokenizers_compatible(FakeTokenizer(), FakeTokenizer(), 128256, 151936)


def test_width_mismatch_is_rejected_without_tokenizers():
    d = _distill()
    with pytest.raises(ValueError, match="logit widths differ"):
        d.assert_tokenizers_compatible(None, FakeTokenizer(), 128256, 151936)
    with pytest.warns(UserWarning, match="only the logit widths were checked"):
        assert d.assert_tokenizers_compatible(None, FakeTokenizer(), VOCAB, VOCAB)


class VocabTokenizer(FakeTokenizer):

    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab

    def get_vocab(self):
        return dict(self.vocab)

    added_tokens_decoder = get_vocab  # a method on Mistral's tokenizers


def test_unprobed_vocabulary_difference_is_rejected():
    d = _distill()
    student = VocabTokenizer({"a": 0, "b": 1, "c": 2})
    teacher = VocabTokenizer({"a": 0, "b": 2, "c": 1})
    with pytest.raises(ValueError, match="map to different ids"):
        d.assert_tokenizers_compatible(student, teacher, VOCAB, VOCAB)


def test_added_token_difference_is_rejected():
    d = _distill()
    student = VocabTokenizer({"a": 0, "b": 1, "<think>": 2})
    teacher = VocabTokenizer({"a": 0, "b": 1})
    with pytest.raises(ValueError, match="1 tokens map to different ids"):
        d.assert_tokenizers_compatible(student, teacher, VOCAB, VOCAB)


def test_same_vocabulary_with_other_special_tokens_only_warns(monkeypatch):
    d = _distill()
    with pytest.raises(ValueError, match="encodes differently"):
        d.assert_tokenizers_compatible(FakeTokenizer(0), FakeTokenizer(1), VOCAB, VOCAB)
    student, teacher = VocabTokenizer({"a": 0, "<pad>": 1}), VocabTokenizer({"a": 0})
    student.pad_token, student.bos_token_id, student.offset, teacher.bos_token_id = "<pad>", 0, 1, 5
    with pytest.warns(UserWarning, match="bos_token_id student 0 vs teacher 5.*encodes differently"):
        d.assert_tokenizers_compatible(student, teacher, VOCAB, VOCAB)
    monkeypatch.setenv("UNSLOTH_DISTILLATION_SKIP_TOKENIZER_CHECK", "1")
    assert d.assert_tokenizers_compatible(VocabTokenizer({"a": 0}), VocabTokenizer({"a": 1}), VOCAB, VOCAB)
    with pytest.raises(ValueError, match="logit widths differ"):
        d.assert_tokenizers_compatible(None, None, 1, 2)


def test_probe_set_covers_more_than_plain_ascii():
    d = _distill()
    joined = "".join(d.TOKENIZER_PROBES)
    assert len(d.TOKENIZER_PROBES) >= 4
    assert "\n" in joined and "#" in joined


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_valid_beta_accepted(beta):
    assert _distill().validate_gkd_config(beta, 1.0, 0.0)


@pytest.mark.parametrize("beta", [-0.1, 1.1, 2.0])
def test_out_of_range_beta_rejected(beta):
    with pytest.raises(ValueError, match=r"gkd_beta must be in \[0, 1\]"):
        _distill().validate_gkd_config(beta, 1.0, 0.0)


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("nan"), float("inf")])
def test_non_positive_or_non_finite_temperature_rejected(temperature):
    with pytest.raises(ValueError, match="gkd_temperature must be finite and > 0"):
        _distill().validate_gkd_config(0.5, temperature, 0.0)


@pytest.mark.parametrize("options", [{"lmbda": 0.5}, {"gkd_lmbda": 0.5, "teacher_model_name_or_path": "base"}, {"lmbda": 0, "seq_kd": True}])
def test_on_policy_gkd_refuses_masks_that_split_an_answer(options):
    import types
    from unsloth_zoo.mlx.trainer import train_on_responses_only

    trainer = types.SimpleNamespace(args=types.SimpleNamespace(**options), tokenizer=None)
    with pytest.raises(ValueError, match="mask_out_tokens splits an answer"):
        train_on_responses_only(trainer, "u", "a", mask_out_tokens=["x"])


def test_on_policy_gkd_regenerates_each_rows_last_completion(monkeypatch):
    import types
    import mlx.core as mx
    import numpy as np
    from unsloth_zoo.mlx import generate
    from unsloth_zoo.mlx.grpo import GRPOSampling

    prompts, generated, seen, finish, distill = [], [40, 0], {}, types.SimpleNamespace(reason="stop"), _distill()
    def fake(model, tokenizer, requests, defaults):
        seen.update(defaults=defaults, requests=requests, model=model)
        assert defaults.prefill_batch_size <= defaults.completion_batch_size
        return [prompts.append(r.prompt_token_ids) or types.SimpleNamespace(
            token_ids=list(generated), finish_reason=finish.reason, stop_token_id=7 if finish.reason == "stop" else None)
            for r in requests]

    monkeypatch.setattr(generate, "generate_batch", fake)
    tokenizer = types.SimpleNamespace(eos_token_id=2, pad_token_id=0, eos_token_ids=7)
    sampler = lambda lmbda: distill.make_gkd_on_policy_sampler(  # noqa: E731
        None, tokenizer, types.SimpleNamespace(gkd_lmbda=lmbda, gkd_temperature=1.0, seed=0))
    ids = mx.array([[1, 5, 6, 7, 8, 9, 10, 11], [1, 12, 13, 14, 15, 16, 0, 0], [0] * 8])
    labels = mx.array([[-100, -100, 6, -100, -100, 9, 10, 11], [-100, -100, -100, 14, 15, 16, -100, -100], [-100] * 8])
    batch, sampled = sampler(1.0)((ids, mx.array([[0, 8], [3, 6], [0, 0]]), labels), 7)
    new_ids, new_lengths, new_labels = (np.array(x).tolist() for x in batch)
    assert sampled and prompts == [[1, 5, 6, 7, 8], [1, 12, 13]] and new_lengths == [[0, 8], [0, 6], [0, 0]]
    # TRL masks by EOS, so a generated pad id (0) is still supervised.
    assert seen["defaults"].stop_token_ids == (2, 7) and new_ids[1] == [1, 12, 13, 40, 0, 7, 0, 0]
    assert new_labels[:2] == [[-100] * 5 + [40, 0, 7], [-100] * 3 + [40, 0, 7, -100, -100]]
    assert seen["defaults"].logits_warp is None and seen["requests"][0].logits_processors is None
    row = (ids[1:2], mx.array([[3, 6]]), labels[1:2])
    assert 70 < sum(sampler(0.5)(row, step)[1] for step in range(200)) < 130
    distill.make_gkd_on_policy_sampler(types.SimpleNamespace(config=types.SimpleNamespace(eos_token_id=[1, 106])), tokenizer, types.SimpleNamespace(gkd_lmbda=1.0, seed=0))(row, 0)
    assert seen["defaults"].stop_token_ids == (2, 1, 7, 106)
    nested = types.SimpleNamespace(_config={"text_config": {"eos_token_id": [9, None]}})
    assert distill.gkd_stop_ids(tokenizer, nested) == (2, 7, 9)
    processor = types.SimpleNamespace(**vars(tokenizer), stopping_criteria=types.SimpleNamespace(eos_token_ids=[2, 49]))
    assert distill.gkd_stop_ids(processor) == distill.gkd_stop_ids(types.SimpleNamespace(tokenizer=processor, **vars(tokenizer))) == (2, 7, 49)
    finish.reason = "length"
    assert np.array(sampler(1.0)(row, 0)[0][2]).tolist() == [[-100] * 3 + [40, 0]]
    generated.clear()
    assert sampler(1.0)(row, 0)[0] is row
    spec = distill.GKDSpec(0.5, 1.0, 1.0, GRPOSampling(max_tokens=4, top_p=0.9, repetition_penalty=1.2))
    distill.make_gkd_on_policy_sampler(None, tokenizer, spec)(row, 0)
    assert seen["defaults"].max_tokens and len(seen["requests"][0].logits_processors) == 1
    distill.make_gkd_on_policy_sampler(None, tokenizer, spec._replace(sampling=GRPOSampling(max_tokens=4, top_p=0.9)))(row, 0)
    assert seen["requests"][0].logits_processors is None and seen["defaults"].logits_warp is not None and seen["requests"][0].max_tokens == 4
    assert distill.gkd_spec(types.SimpleNamespace(gkd_lmbda=0.0, gkd_max_new_tokens=0)).lmbda == 0
    teacher = types.SimpleNamespace(_tokenizer=types.SimpleNamespace(eos_token_id=8))
    teacher_of = lambda model: __import__("contextlib").nullcontext(teacher)  # noqa: E731
    for lmbda, writer, stops in ((0.0, teacher, (2, 7, 8)), (1.0, "student", (2, 7))):
        distill.make_gkd_on_policy_sampler("student", tokenizer, spec._replace(lmbda=lmbda, seq_kd=True), teacher_of=teacher_of)(row, 0)
        assert seen["model"] == writer and seen["defaults"].stop_token_ids == stops
    teacher = nested
    distill.make_gkd_on_policy_sampler("student", tokenizer, spec._replace(lmbda=0, seq_kd=True), teacher_of=teacher_of)(row, 0)
    assert seen["defaults"].stop_token_ids == (2, 7, 9)
    assert distill.make_gkd_on_policy_sampler("student", tokenizer, spec._replace(lmbda=0.0))(row, 0)[0] is row
    for no_prompt in (None, ids[:1, :4]):
        with pytest.raises(ValueError, match="no prompt"):
            sampler(1.0)((ids[:1, :4], mx.array([[0, 4]]), no_prompt), 0)
    for offset, one_token_prompt in ((1, None), (0, mx.array([[-100, 5, 6, 7]]))):
        prompts.clear()
        sampler(1.0)((ids[:1, :4], mx.array([[offset, 4]]), one_token_prompt), 0)
        assert prompts == [[1]]
    with pytest.raises(ValueError, match="gkd_lmbda must be in"):
        distill.validate_gkd_config(0.5, 1.0, 1.5)


def test_preflight_allows_batch2_seq512():
    d = _distill()
    estimate = d.preflight_memory(2, 512, VOCAB, RESIDENT, SYSTEM_16GB, chunked=True)
    assert estimate < SYSTEM_16GB * d.MEMORY_SAFETY_FRACTION


def test_preflight_rejects_batch4_seq512():
    with pytest.raises(ValueError, match="does not fit in memory"):
        _distill().preflight_memory(4, 512, VOCAB, RESIDENT, SYSTEM_16GB, chunked=True)


def test_preflight_rejects_batch2_seq1024_unchunked():
    with pytest.raises(ValueError, match="does not fit in memory"):
        _distill().preflight_memory(2, 1024, VOCAB, RESIDENT, SYSTEM_16GB, chunked=False)


def test_preflight_message_names_everything_needed_to_act():
    d = _distill()
    with pytest.raises(ValueError) as excinfo:
        d.preflight_memory(4, 512, VOCAB, RESIDENT, SYSTEM_16GB, chunked=True)
    message = str(excinfo.value)
    assert "batch_size=4" in message and "seq_len=512" in message
    assert "2048 tokens" in message
    assert "estimated peak" in message
    assert "16.00 GB" in message
    assert f"vocab {VOCAB}" in message
    assert "tokens (e.g. batch_size=1" in message


def test_chunked_is_cheaper_than_unchunked_in_the_estimate():
    d = _distill()
    chunked = d.estimate_distillation_peak_bytes(2, 1024, VOCAB, RESIDENT, chunked=True)
    naive = d.estimate_distillation_peak_bytes(2, 1024, VOCAB, RESIDENT, chunked=False)
    assert chunked < naive
    assert d.CHUNKED_ACTIVATION_MULTIPLIER < d.NAIVE_ACTIVATION_MULTIPLIER


def test_largest_tokens_that_fit_is_consistent_with_preflight():
    d = _distill()
    budget = int(SYSTEM_16GB * d.MEMORY_SAFETY_FRACTION)
    max_tokens = d.largest_tokens_that_fit(VOCAB, RESIDENT, budget, chunked=True)
    assert max_tokens > 0
    d.preflight_memory(1, max_tokens, VOCAB, RESIDENT, SYSTEM_16GB, chunked=True)
    with pytest.raises(ValueError):
        d.preflight_memory(1, int(max_tokens * 1.5), VOCAB, RESIDENT, SYSTEM_16GB, chunked=True)


def test_skip_override_bypasses_the_raise_and_warns():
    d = _distill()
    with pytest.warns(UserWarning) as record:
        estimate = d.preflight_memory(
            4, 512, VOCAB, RESIDENT, SYSTEM_16GB, chunked=True, skip=True,
        )
    assert estimate > SYSTEM_16GB * d.MEMORY_SAFETY_FRACTION, (
        "override should return the same over-budget estimate, not a fudged one"
    )
    message = str(record[0].message)
    assert "gkd_skip_memory_preflight=True" in message
    assert "Command buffer execution failed" in message
    assert "estimated at" in message


def test_skip_override_does_not_warn_when_it_already_fits():
    import warnings
    d = _distill()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d.preflight_memory(2, 512, VOCAB, RESIDENT, SYSTEM_16GB, chunked=True, skip=True)


def test_skip_defaults_to_false_so_the_guard_is_on():
    d = _distill()
    with pytest.raises(ValueError, match="does not fit in memory"):
        d.preflight_memory(4, 512, VOCAB, RESIDENT, SYSTEM_16GB, chunked=True)


def test_larger_system_memory_allows_more():
    d = _distill()
    with pytest.raises(ValueError):
        d.preflight_memory(4, 512, VOCAB, RESIDENT, SYSTEM_16GB, chunked=True)
    assert d.preflight_memory(4, 512, VOCAB, RESIDENT, 64 * GB, chunked=True)


def test_chunk_size_at_or_above_seq_len_is_budgeted_unchunked():
    """chunk_size >= max_seq_length takes the unchunked loss branch at runtime."""
    from types import SimpleNamespace
    d = _distill()
    def build(chunk):
        args = SimpleNamespace(max_seq_length=1300, gkd_chunk_size=chunk)
        return d.build_gkd_loss_fn(None, args, VOCAB, 1, RESIDENT, SYSTEM_16GB)
    assert callable(build(128))
    for chunk in (0, 1299, 1300, 4096):
        with pytest.raises(ValueError, match="unchunked loss"):
            build(chunk)


@pytest.mark.parametrize("max_seq_length", [129, 140])
def test_single_chunk_batches_are_budgeted_unchunked(max_seq_length):
    """A <=128-position batch runs unchunked even when max_seq_length would chunk."""
    from types import SimpleNamespace
    d = _distill()
    args = SimpleNamespace(max_seq_length=max_seq_length, gkd_chunk_size=128)
    with pytest.raises(ValueError, match="unchunked loss"):
        d.build_gkd_loss_fn(None, args, VOCAB, 10, RESIDENT, SYSTEM_16GB)


def test_config_fields_exist_and_are_inert_by_default():
    import dataclasses
    from unsloth_zoo.mlx.trainer import MLXTrainingConfig, _MLX_CONFIG_OPTIONAL_COPY_FIELDS
    names = [f.name for f in dataclasses.fields(MLXTrainingConfig)]
    for field in ("teacher_model_name_or_path", "gkd_beta", "gkd_temperature",
                  "gkd_lmbda", "gkd_chunk_size", "gkd_skip_memory_preflight"):
        assert field in names
        assert field in _MLX_CONFIG_OPTIONAL_COPY_FIELDS
    config = MLXTrainingConfig()
    assert config.teacher_model_name_or_path is None
    assert config.gkd_lmbda == 0.0
    assert config.gkd_chunk_size > 0
    assert config.gkd_skip_memory_preflight is False
    assert names[-6:] == list(_MLX_CONFIG_OPTIONAL_COPY_FIELDS)[-6:]


def test_evaluate_reports_gkd_loss_without_perplexity():
    """exp(JSD) is not a perplexity, and GKD has no preference stats."""
    import mlx.core as mx
    from unsloth_zoo.mlx.trainer import MLXTrainer

    class Model:
        def eval(self):
            pass

        def train(self, mode=True):
            pass

    trainer = MLXTrainer.__new__(MLXTrainer)
    trainer.model = Model()
    trainer.stop_requested = False

    def loss_fn(_model, _batch, _lengths, _labels):
        return mx.array(0.2), mx.array(4)
    loss_fn._unsloth_gkd = True

    loss, ppl = trainer._evaluate([(None, None, None)], loss_fn, is_vlm=False)
    assert loss == pytest.approx(0.2)
    assert ppl is None
    assert "eval_perplexity" not in trainer._last_eval_metrics
    trainer._global_step, trainer._distillation_eval_sampler = 0, lambda batch, visit: ((mx.array(9), None, None), True)
    loss_fn = lambda _model, ids, *_: (ids * 0.1, mx.array(4))  # noqa: E731
    loss_fn._unsloth_gkd = True
    assert trainer._evaluate([(None, None, None)], loss_fn, is_vlm=False)[0] == pytest.approx(0.9)
    sizes = []
    trainer._distillation_eval_sampler = lambda batch, visit: sizes.append(batch[0]) or ((mx.array(9), None, None), True)
    trainer._pop_distillation_metrics = lambda mode: {"completions/mean_length": sizes.pop() / (len(sizes) + 1)} if sizes else {}
    trainer._evaluate({"a": [(2.0, None, None)], "b": [(5.0, None, None)]}, loss_fn, is_vlm=False)
    assert {k: v for k, v in trainer._last_eval_metrics.items() if "completions" in k} == {
        "eval_a_completions/mean_length": 2.0, "eval_b_completions/mean_length": 5.0}


def test_gkd_caps_aligned_tokens_after_unpadding():
    from datasets import Dataset
    from unsloth_zoo.mlx.trainer import _chatml_rows

    row = {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, -100, 4], "assistant_masks": [0, 0, 0, 1]}
    for data in ([row], Dataset.from_list([row]), iter([row])):
        assert list(_chatml_rows(data, None, 2)) == [{k: v[-2:] for k, v in row.items()}]
    padded = {"input_ids": [1, 2, 3, 4, 0], "attention_mask": [1, 1, 1, 1, 0], "completion_mask": [0, 0, 0, 1, 0]}
    assert _chatml_rows([padded], None, 2) == [{"input_ids": [3, 4], "labels": [-100, 4]}]
    partial = {**padded, "labels": [-100, 2, 3, 4, -100]}
    assert _chatml_rows([partial], None)[0]["labels"] == [-100, -100, -100, 4]
    with pytest.raises(ValueError, match="no prompt tokens"):
        _chatml_rows([padded], None, 1)


@pytest.mark.parametrize("chat", [True, False])
def test_gkd_aligns_retained_prompts_with_token_ids(chat):
    from unsloth_zoo.mlx.trainer import _chatml_rows

    class Tok:
        bos_token_id = 1

        def apply_chat_template(self, messages, add_generation_prompt, tokenize, suffix):
            assert add_generation_prompt and not tokenize
            return messages[0]["content"] + suffix

        def encode(self, text, add_special_tokens):
            return [1] * add_special_tokens + list(map(ord, text))

    prompt = [{"role": "user", "content": "a"}] if chat else "a"
    for prefix in ([], [1]):
        ids = prefix + [97] + [58] * chat + [98, 2]
        row = {"input_ids": ids, "prompt": prompt, "chat_template_kwargs": {"suffix": ":"}}
        assert _chatml_rows([row], Tok())[0]["labels"] == [-100] * (len(ids) - 2) + [98, 2]


def test_gkd_formats_before_staging():
    from unsloth_zoo.mlx.trainer import MLXGKDTrainer

    calls = []
    def format_row(row):
        calls.append(row)
        return {"messages": [{"role": "system", "content": "s"}, *row["messages"]]}

    tokenizer = types.SimpleNamespace(
        chat_template="template", encode=lambda text, **kw: list(map(ord, text)),
        apply_chat_template=lambda turns, **kw: "".join(m["content"] for m in turns),
    )
    row = {"messages": [{"role": "user", "content": "p"}, {"role": "assistant", "content": "a"}]}
    trainer = MLXGKDTrainer(__import__("mlx.nn").nn.Module(), tokenizer, [row], {"dev": [row]},
                            formatting_func=format_row, teacher_model="base")
    expected = [{"input_ids": [115, 112, 97], "labels": [-100, -100, 97]}]
    assert list(trainer.train_dataset) == trainer.eval_dataset["dev"] == expected
    assert calls == [row, row]


def test_gkd_expands_formatted_rows_without_splitting_chats():
    from datasets import Dataset
    from unsloth_zoo.mlx.trainer import _chatml_rows, _distillation_prompt_rows

    tokenizer = types.SimpleNamespace(
        encode=lambda text, **kw: list(map(ord, text)), eos_token_id=9,
        apply_chat_template=lambda turns, **kw: "".join(m["content"] for m in turns),
    )
    data = Dataset.from_list([{"text": "ab"}, {"text": "cd"}])
    for source in (data, list(data), data.to_iterable_dataset(), iter(data)):
        rows = _chatml_rows(source, tokenizer, formatting_func=lambda row: [row["text"], "ef"])
        assert [row["input_ids"] for row in rows] == [[97, 98, 9], [101, 102, 9], [99, 100, 9], [101, 102, 9]]
    chat = [{"role": "user", "content": "p"}, {"role": "assistant", "content": "a"}]
    assert len(_chatml_rows(data, tokenizer, formatting_func=lambda _: chat)) == 2
    prompts = _distillation_prompt_rows(data, tokenizer, formatting_func=lambda row: [row["text"]])
    assert list(prompts["input_ids"]) == [[97, 98, 9], [99, 100, 9]]


def test_gkd_truncates_prompt_completion_pairs():
    from datasets import Dataset
    from unsloth_zoo.mlx.trainer import MLXGKDConfig, MLXGKDTrainer

    tokenizer = types.SimpleNamespace(encode=lambda text, **kw: list(map(ord, text)), eos_token_id=9)
    pair = {"prompt": "abc", "completion": "d"}
    config = MLXGKDConfig(max_length=3, max_seq_length=16)
    for source in ([pair], Dataset.from_list([pair]), iter([pair])):
        rows = MLXGKDTrainer._distillation_dataset(None, source, tokenizer, config)
        assert list(rows) == [{"input_ids": [99, 100, 9], "labels": [-100, 100, 9]}]


def test_gkd_renders_both_sides_with_row_options():
    from unsloth_zoo.mlx.trainer import _chatml_rows

    class Tokenizer:
        def apply_chat_template(self, messages, *, add_generation_prompt, tokenize, enable_thinking=True):
            assert not tokenize
            return ("t" if enable_thinking else "") + ("p" if add_generation_prompt else "pa")

        def encode(self, text, **kwargs):
            return list(map(ord, text))

    row = {"messages": [{"role": "user", "content": "p"}, {"role": "assistant", "content": "a"}],
           "chat_template_kwargs": {"enable_thinking": False, "add_generation_prompt": False}}
    expected = {"input_ids": [112, 97], "labels": [-100, 97]}
    assert _chatml_rows([row, {**row, "input_ids": [112, 97]}], Tokenizer()) == [expected] * 2


def test_gkd_trainer_takes_trl_names_and_defaults(monkeypatch):
    from unsloth_zoo.mlx.trainer import MLXGKDConfig, MLXGKDTrainer, _chatml_rows

    distill = _distill()
    config = MLXGKDConfig(output_dir="/tmp/gkd", seq_kd=True)
    assert (config.temperature, config.lmbda, config.beta, config.max_new_tokens, config.disable_dropout) == (0.9, 0.5, 0.5, 128, True)
    assert (config.max_length, config.learning_rate) == (1024, 2e-5)
    assert MLXGKDConfig(teacher_model_init_kwargs='\n{"dtype": "bfloat16"}').teacher_model_init_kwargs == {"dtype": "bfloat16"}
    parse = __import__("transformers").HfArgumentParser(MLXGKDConfig).parse_args_into_dataclasses
    assert parse(["--output_dir", "o", "--teacher_model_init_kwargs", '{"dtype": "bfloat16"}'])[0].teacher_model_init_kwargs == {"dtype": "bfloat16"}
    padded = {"input_ids": [0, 7, 8, 9], "attention_mask": [0, 1, 1, 1]}
    one = types.SimpleNamespace(encode=lambda *_, **__: [7])
    marked = [{**padded, "completion_mask": [0, 0, 1, 1]}, {**padded, "labels": [-100, -100, 8, 9]}, {**padded, "prompt": "a"}]
    assert _chatml_rows(marked, one) == [{"input_ids": [7, 8, 9], "labels": [-100, 8, 9]}] * 3 and _chatml_rows([padded], None) == [{"input_ids": [7, 8, 9]}]
    assert _chatml_rows([{**padded, "assistant_masks": [0, 0, 1, 1]}], None) == [{"input_ids": [7, 8, 9], "assistant_masks": [0, 1, 1]}]
    masked = [{"input_ids": [7, 8, 9], "completion_mask": [0, 1, 1], "labels": held} for held in (None, [7, 8, -100], [-100, 8, 9], [-100, -100, 9])]
    for rows in (masked, __import__("datasets").Dataset.from_list(masked)):
        assert [row["labels"] for row in _chatml_rows(rows, None)] == [[-100, 8, 9]] * 3 + [[-100, -100, 9]]
    plain = types.SimpleNamespace(encode=lambda text, add_special_tokens: [1] * len(text))
    assert _chatml_rows([{"input_ids": [7, 8, 9], "prompt": "ab", **held} for held in ({}, {"completion_mask": None}, {"labels": None}, {"labels": [7, 8, -100]})], plain) == [
        {"input_ids": [7, 8, 9], "labels": [-100, -100, 9]}] * 4  # the boundary from the tokenized prompt, as TRL's collator
    spec = MLXGKDTrainer._distillation_spec(types.SimpleNamespace(args=config))
    assert (spec.loss_temperature, spec.sampling.temperature, spec.lmbda, spec.beta, spec.seq_kd) == (1.0, 0.9, 0.5, 0.5, True)
    for size in (0, -1):
        unchunked = MLXGKDConfig(output_dir="/tmp/gkd", gkd_chunk_size=size)
        assert MLXGKDTrainer._distillation_spec(types.SimpleNamespace(args=unchunked)).chunk_size == distill.gkd_spec(unchunked).chunk_size == 0
    with pytest.raises(ValueError, match="lmbda and beta in"):
        MLXGKDTrainer._distillation_spec(types.SimpleNamespace(args=MLXGKDConfig(output_dir="/tmp/gkd", lmbda=2.0)))
    # "abcd" is a|bc|d: TRL cuts past the prompt's bytes (2); its token count (1) would supervise "bc".
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {ch: i for i, ch in enumerate(["a", "b", "c", "d", "bc", "ab"])}
    backend = Tokenizer(models.BPE(vocab, [("b", "c"), ("a", "b")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    tokenizer.chat_template = "{{ messages[0].content }}{% if messages|length > 1 %}{% generation %}{{ messages[1].content }}{% endgeneration %}{% endif %}"
    turn = [{"role": "user", "content": "ab"}, {"role": "assistant", "content": "cd"}]
    tokenizer("abcd", truncation=True, max_length=1)  # the backend keeps this truncation, which backend_encoded must clear
    assert list(_chatml_rows(iter([{"messages": turn}]), tokenizer)) == [{"input_ids": [0, 4, 3], "labels": [-100, -100, 3]}]
    assert _chatml_rows([{"messages": turn, "original_prompt_text": "a"}], tokenizer)[0]["labels"] == [-100, 4, 3]
    assert _chatml_rows([{"messages": turn}], tokenizer, 2) == [{"input_ids": [4, 3], "labels": [-100, 3]}]
    from unsloth_zoo.mlx.utils import _tokenize_mlx_assistant_messages_row

    assert _tokenize_mlx_assistant_messages_row(tokenizer, {"messages": turn}, after_generation_prompt=True) == (
        [0, 4, 3], [-100, -100, 3]
    )
    shouted = MLXGKDConfig(output_dir="/tmp/gkd", chat_template="{% for m in messages %}{{ m['content'] }}a{% endfor %}")
    staged = MLXGKDTrainer(__import__("mlx.nn").nn.Module(), tokenizer, [{"messages": turn}], args=shouted, teacher_model=object()).train_dataset
    assert list(staged) == [{"input_ids": [5, 0, 2, 3, 0], "labels": [-100, -100, 2, 3, 0]}]
    with pytest.raises(ValueError, match="no MLX meaning"):
        MLXGKDTrainer(__import__("mlx.nn").nn.Module(), tokenizer, [{"messages": turn}], args=MLXGKDConfig(teacher_model_init_kwargs={"token": "x"}), teacher_model="t")
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    defaulted = MLXGKDConfig(max_seq_length=2048)
    defaulted.max_length, defaulted._unsloth_mlx_max_length_explicit = 2, False  # TRL's default cuts as if passed
    for config in (MLXGKDConfig(max_seq_length=2), MLXGKDConfig(max_length=2), defaulted, MLXGKDConfig(max_length=None)):
        tokenizer.model_max_length = 2 if config.max_length is None else 4
        assert MLXGKDTrainer._distillation_dataset(None, [{"messages": turn}], tokenizer, config)[0]["input_ids"] == [4, 3]
    with pytest.warns(UserWarning, match="max_length=8 is above max_seq_length=2"):
        assert MLXGKDTrainer._distillation_dataset(None, [{"messages": turn}], tokenizer, MLXGKDConfig(max_length=8, max_seq_length=2))[0]["input_ids"] == [4, 3]
    with __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("error")
        tokenizer.model_max_length = 8
        for length in (1024, None, 0):
            config = MLXGKDConfig(max_length=length, max_seq_length=2)
            assert MLXGKDTrainer._distillation_dataset(None, [{"messages": turn}], tokenizer, config)[0]["input_ids"] == [4, 3]
    assert distill.teacher_load_kwargs({"torch_dtype": "bfloat16", "revision": "r"}) == {"revision": "r", "dtype": "bfloat16"}
    with pytest.warns(UserWarning, match="attn_implementation"):
        assert distill.teacher_load_kwargs({"attn_implementation": "sdpa"}, "main") == {"revision": "main", "dtype": None}
    for refused in ({"quantization_config": {}}, {"trust_remote_code": True}, {"dtype": "int8"}):
        with pytest.raises(ValueError):
            distill.teacher_load_kwargs(refused)


def test_distillation_continues_assistant_prefill():
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    from unsloth_zoo.mlx.trainer import _distillation_prompt_rows

    backend = Tokenizer(models.BPE({"u": 0, "a": 1, "|": 2, "{": 3, "!": 4}, []))
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="!")
    tok.chat_template = "{% for m in messages %}{{ m.content }}|{% endfor %}{% if add_generation_prompt %}a{% endif %}"
    turns = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "{"}]
    for options in (None, {"continue_final_message": True}):
        rows = _distillation_prompt_rows([{"prompt": turns}, {"prompt": turns[:1]}], tok, options)
        assert [row["input_ids"] for row in rows] == [[0, 2, 3, 4], [0, 2, 1, 4]]


def test_distillation_rows_with_media_are_refused():
    from unsloth_zoo.mlx.trainer import _chatml_rows, _distillation_prompt_rows

    asked = [{"role": "user", "content": [{"type": "image", "image": "a"}, {"type": "text", "text": "what"}]}]
    clip = [{"role": "user", "content": [{"type": "audio", "audio": "a"}]}]
    table = __import__("datasets").Dataset.from_list
    for row in ({"messages": asked}, {"messages": clip}, {"prompt": asked, "completion": "b"}, {"prompt": "a", "video": "a"},
                {"input_ids": [1, 2], "conversations": [{"from": "user", "value": asked[0]["content"]}]},
                {"input_ids": [1, 2], "labels": [-100, 2], "images": ["a"]}, {"input_ids": [1, 2], "pixel_values": 0}):
        for data in ([row], table([row])):
            with pytest.raises(ValueError, match="holds images"):
                _chatml_rows(data, None)
    pair = {"prompt": "a", "completion": "b"}
    assert list(_chatml_rows(table([pair]), None)) == _chatml_rows([pair], None) == [pair]
    for stage in (
        lambda row: _distillation_prompt_rows([row], types.SimpleNamespace(eos_token_id=0)),
    ):
        with pytest.raises(ValueError, match="holds images"):
            stage({"prompt": asked, "messages": asked})


def test_distillation_trainer_samples_every_prompt_at_its_temperature(monkeypatch, tmp_path):
    import importlib
    import sys

    import mlx.core as mx
    import numpy as np
    vllm_utils = importlib.import_module("unsloth_zoo.mlx.vllm_utils")  # the copy sys.modules hands distill
    import warnings
    from unsloth_zoo.mlx.utils import _is_mlx_lazy_text_source
    from unsloth_zoo.mlx.trainer import (
        MLXDistillationConfig, MLXDistillationTrainer, MLXTrainer, _distillation_prompt_rows, _distillation_sampling,
        _mlx_declared_iterable_length, _resolve_text_dataset_order, _vllm_generation_kwargs, _warn_prompt_room,
    )

    config = MLXDistillationConfig(output_dir="/tmp/distill", temperature=0.7, top_p=0.9, max_completion_length=64)
    spec = MLXDistillationTrainer._distillation_spec(types.SimpleNamespace(args=config))
    assert (spec.lmbda, spec.beta, spec.loss_temperature, spec.sampling.temperature) == (1.0, 1.0, 0.7, 0.7)
    assert (spec.sampling.top_p, spec.sampling.max_tokens, spec.report_entropy, config.disable_dropout) == (0.9, 64, True, False)
    assert _resolve_text_dataset_order(MLXDistillationConfig(shuffle_dataset=False)) == "sequential"
    with pytest.warns(UserWarning, match="leaves 1 prompt.*caps 1 other"):
        _warn_prompt_room([{"input_ids": [1] * 9}, {"input_ids": [1] * 6}], types.SimpleNamespace(max_seq_length=8, max_completion_length=4))

    class Tok:
        eos_token_id = 9

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["add_generation_prompt"] and kwargs.get("enable_thinking") is False
            return [1, len(messages), 5]

        bos_token = "^"

        def encode(self, text, add_special_tokens=True):
            return [2] * len(text) if add_special_tokens else []

    assert _distillation_prompt_rows([{"prompt": "^a"}], Tok())[0]["input_ids"] == [9]  # text that starts with BOS gets no second BOS
    rows = _distillation_prompt_rows(
        [{"prompt": [{"role": "user", "content": "hi"}]}, {"prompt": "abc"}], Tok(), {"enable_thinking": False},
    )
    assert rows == [{"input_ids": [1, 1, 5, 9], "labels": [-100] * 3 + [9]},
                    {"input_ids": [2, 2, 2, 9], "labels": [-100] * 3 + [9]}]
    override = {"prompt": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"enable_thinking": False}}
    assert _distillation_prompt_rows([override], Tok(), {"enable_thinking": True}) == rows[:1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read = []
        stream = _warn_prompt_room(_distillation_prompt_rows((read.append(r) or r for r in [{"prompt": "abc"}]), Tok()), config)
    assert not read and iter(stream) is stream and list(stream) == rows[1:] and read
    epochs, source = [], type("S", (), {"__iter__": lambda self: iter(()), "set_epoch": lambda self, e: epochs.append(e)})
    _distillation_prompt_rows(source(), Tok()).set_epoch(3)
    assert epochs == [3]
    mapped = type("M", (), {"__len__": lambda self: 1, "__getitem__": lambda self, i: [{"prompt": "abc"}][i]})
    assert _distillation_prompt_rows(mapped(), Tok()) == rows[1:]
    sized = type("Z", (), {"__iter__": lambda self: iter([{"prompt": "abc"}]), "__len__": lambda self: 1,
                           "__getitem__": lambda self, i: pytest.fail("advisory __getitem__ read")})
    streamed = _distillation_prompt_rows(sized(), Tok())
    assert _is_mlx_lazy_text_source(streamed) and _mlx_declared_iterable_length(streamed) == 1
    with pytest.warns(UserWarning, match="streamed prompt"):
        list(_warn_prompt_room(_distillation_prompt_rows(iter([{"prompt": "abcdef"}] * 2), Tok()), MLXDistillationConfig(max_seq_length=3)))
    from datasets import Dataset
    stream, trained = Dataset.from_list([{"prompt": "a" * n} for n in range(1, 33)]).to_iterable_dataset(), []
    with monkeypatch.context() as patched:
        patched.setattr(MLXTrainer, "__init__", lambda self, model, tokenizer, train, held, *_, **__: trained.extend(
            [len(row["input_ids"]) - 1 for row in rows] for rows in (train, held["a"])) or 1 / 0)
        other = type("Pipe", (), {"__iter__": lambda self: iter(stream), "shuffle": None})()  # PyTorch's takes no seed
        for source, shuffle in ((stream, True), (stream, False), (other, True)):
            with pytest.raises(ZeroDivisionError):
                MLXDistillationTrainer(None, Tok(), source, {"a": source}, args=MLXDistillationConfig(streaming=True, seed=7, shuffle_dataset=shuffle))
    kept, mixed = [*range(1, 33)], [len(row["prompt"]) for row in stream.shuffle(seed=7)]
    assert trained == [mixed, mixed, kept, mixed, kept, kept] and mixed != kept  # TRL shuffles every evaluation stream
    assert {_distillation_sampling(MLXDistillationConfig(generation_kwargs=g)).top_p for g in ({"do_sample": False}, {"temperature": 0})} == {0}
    vllm = MLXDistillationConfig(use_vllm=True, generation_kwargs={"max_tokens": 64, "top_p": 0.5})
    assert (_vllm_generation_kwargs(vllm), _distillation_sampling(vllm).top_p) == ({"max_tokens": 64}, 0.5)
    assert vllm_utils.rollout_engine(object(), config, "DistillationTrainer") is False
    for refused, match in (({"vllm_mode": "server"}, "server"), ({"vllm_tensor_parallel_size": 2}, "tensor_parallel"),
                           ({}, "from_pretrained")):
        with pytest.raises((NotImplementedError, ValueError), match=match):
            vllm_utils.rollout_engine(types.SimpleNamespace(), types.SimpleNamespace(use_vllm=True, **refused), "x")
    calls = {}
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **kwargs: kwargs))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", types.SimpleNamespace(StructuredOutputsParams=lambda regex: [regex]))
    monkeypatch.setattr(vllm_utils, "generate_with_live_adapter",
                        lambda model, prompts, params: calls.update(prompts=prompts, params=params) or [[40, 7]])
    monkeypatch.setattr(vllm_utils, "rollout_engine", lambda *args: True)
    trainer = MLXDistillationTrainer.__new__(MLXDistillationTrainer)
    trainer.tokenizer = types.SimpleNamespace(eos_token_id=2, pad_token_id=0, eos_token_ids={7})
    row = (mx.array([[1, 12, 13, 14]]), mx.array([[3, 4]]), mx.array([[-100, -100, -100, 14]]))
    for kwargs in ({}, {"temperature": 0}, {"max_tokens": 20}, {"max_tokens": 100, "top_k": -1}, {"ignore_eos": True, "seed": 5}, {"structured_outputs": {"regex": "a|b"}},
                   {"stop_token_ids": [23], "top_p": 0.9, "min_p": 0.1, "presence_penalty": 0.5}):
        trainer.args = MLXDistillationConfig(output_dir="/tmp/d", use_vllm=True, max_seq_length=40, max_completion_length=8,
                                             top_k=5, generation_kwargs=kwargs)
        trl = {"repetition_penalty": 1.0, "temperature": trainer.args.temperature, "top_p": 1.0, "top_k": 5, "min_p": 0.0,
               "max_tokens": 8, **kwargs}
        if "structured_outputs" in kwargs:
            trl["structured_outputs"] = ["a|b"]
        trl["max_tokens"], trl["top_k"] = min(trl["max_tokens"], 40 - 3), trl["top_k"] if trl["top_k"] > 0 else -1
        trl["top_k"] = trl["top_k"] if trl["temperature"] else 1
        trl["stop_token_ids"] = ([] if kwargs.get("ignore_eos") else [2, 7]) + kwargs.get("stop_token_ids", [])
        sampler = _distill().make_gkd_on_policy_sampler(
            "student", trainer.tokenizer, MLXDistillationTrainer._distillation_spec(trainer),
            vllm_params=trainer._distillation_vllm_params("student"))
        batch, _ = sampler(row, 0)
        assert calls["prompts"] == [[1, 12, 13]] and np.array(batch[0]).tolist() == [[1, 12, 13, 40, 7]]
        assert {k: calls["params"][0][k] for k in trl} == trl, kwargs
    trainer.args = MLXDistillationConfig(output_dir="/tmp/d", use_vllm=True, generation_kwargs={"n": 2})
    with pytest.raises(ValueError, match="n=1"):
        trainer._distillation_vllm_params("student")
    monkeypatch.setattr(vllm_utils, "rollout_engine", None)
    trainer._image_prompts = object()
    with pytest.warns(UserWarning, match="samples on MLX"):
        assert trainer._distillation_vllm_params("student") is None
    trainer = MLXDistillationTrainer.__new__(MLXDistillationTrainer)
    trainer.args = MLXDistillationConfig(output_dir=str(tmp_path), log_completions=True, per_device_train_batch_size=4)
    trainer.tokenizer = types.SimpleNamespace(eos_token_id=2, pad_token_id=0, decode=lambda ids, **k: str(ids))
    trainer.model = types.SimpleNamespace(config=types.SimpleNamespace(eos_token_id=7))
    sampled = (mx.array([[1, 5, 7, 0], [1, 5, 6, 6]]), mx.array([[0, 3], [0, 4]]), mx.array([[-100, 5, 7, -100], [-100, 5, 6, 6]]))
    rows, trainer._global_step = [tuple(part[i:i + 1] for part in sampled) for i in (0, 1)], 0
    for mode in ("train", "eval"):
        hook = trainer._distillation_batch_hook(lambda batch, *_: (batch, True), None, mode)
        for visit, row in enumerate(rows):
            hook(row, visit)
    assert trainer._pop_distillation_metrics("train") == {
        "completions/mean_length": 2.5, "completions/min_length": 2.0, "completions/max_length": 3.0,
        "completions/clipped_ratio": 0.5, "completions/mean_terminated_length": 2.0,
        "completions/min_terminated_length": 2.0, "completions/max_terminated_length": 2.0}
    assert trainer._pop_distillation_metrics("eval") == {  # two batches; the clipped one's terminated lengths are 0
        "completions/mean_length": 2.5, "completions/min_length": 2.5, "completions/max_length": 2.5,
        "completions/clipped_ratio": 0.5, "completions/mean_terminated_length": 1.0,
        "completions/min_terminated_length": 1.0, "completions/max_terminated_length": 1.0}
    assert MLXDistillationTrainer._distillation_spec(types.SimpleNamespace(args=MLXDistillationConfig(
        output_dir=str(tmp_path), gkd_chunk_size=0))).chunk_size == 0
    assert len(trainer._distillation_completions) == len(trainer._distillation_eval_completions) == 2
    trainer.args.log_completions = False
    hook = trainer._distillation_batch_hook(lambda batch, visit: (batch, True), None)
    hook(rows[0], 2)
    trainer._global_step = 1
    hook(rows[1], 3)
    assert trainer._pop_distillation_metrics("train")["completions/min_length"] == 2.5
    assert trainer._pop_distillation_metrics("train") == {} and trainer._distillation_completions is None
    trainer, logged = MLXDistillationTrainer.__new__(MLXDistillationTrainer), []
    trainer.args = MLXDistillationConfig(output_dir=str(tmp_path), log_unique_prompts=True)
    trainer._report_to_handles = (types.SimpleNamespace(log=lambda data, step: logged.append((data, step))), None)
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(Table=lambda dataframe: dataframe))
    trainer._save_distillation_completions(7, [("p", "a"), ("p", "b"), ("q", "c")])
    trainer._save_distillation_completions(7, [("eval", "d")], mode="eval")
    import pandas as pd
    saved = pd.read_parquet(tmp_path / "completions" / "completions_00007.parquet").values.tolist()
    assert saved == [[7, "p", "a"], [7, "p", "b"], [7, "q", "c"]]
    assert logged[0][1] == 7 and logged[0][0]["completions"]["completion"].tolist() == ["a", "c"]
    assert logged[1][0]["eval_completions"]["completion"].tolist() == ["d"]


def test_async_distillation_follows_trls_config_and_teacher_wire(monkeypatch):
    import json
    import threading
    import time
    import warnings
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from unsloth_zoo.mlx.distill import TeacherServer
    from unsloth_zoo.mlx.trainer import MLXAsyncDistillationConfig, MLXAsyncDistillationTrainer, MLXServerDistillationTrainer

    config = MLXAsyncDistillationConfig(output_dir="/tmp/a")
    assert (config.learning_rate, config.beta, config.teacher_top_k, config.vllm_server_timeout) == (1e-6, 0.0, 8, 1800.0)
    trainer = MLXAsyncDistillationTrainer(__import__("mlx.nn").nn.Module(), FakeTokenizer(), args=config)
    assert MLXServerDistillationTrainer._averages_micro_batches
    for trainer._unsloth_ga_token_mean in (True, False):
        assert trainer._averages_micro_batches is not trainer._unsloth_ga_token_mean
    trainer.args = MLXAsyncDistillationConfig(output_dir="/tmp/a", teacher_server_urls='{"m": "http://a", "c": "http://b"}')
    rows = trainer._distillation_dataset([{"prompt": "x", "teacher_id": "c"}, {"prompt": "y", "teacher_id": "m"}],
                                         types.SimpleNamespace(eos_token_id=2, encode=lambda t, **k: [5]), trainer.args)
    assert [row["input_ids"] for row in rows] == [[5, 1], [5, 0]]
    split = MLXAsyncDistillationTrainer(trainer.model, FakeTokenizer(), [{"q": "x", "teacher_id": "c"}], args=trainer.args,
                                        formatting_func=lambda row: [{"prompt": row["q"]}, row["q"], {"prompt": "y", "teacher_id": "m"}])
    assert [row["input_ids"][-1] for row in split.train_dataset] == [1, 1, 0]
    with pytest.raises(ValueError, match="teacher_id='z'"):
        trainer._distillation_dataset([{"prompt": "x", "teacher_id": "z"}], None, trainer.args)
    trainer.args = MLXAsyncDistillationConfig(output_dir="/tmp/a", temperature=0.0, top_k=5, gkd_chunk_size=0)
    spec = trainer._distillation_spec()  # vLLM's greedy decoding, and its min-p, which it filters first
    assert (spec.chunk_size, spec.sampling.top_p, spec.sampling.min_p_first) == (0, 0, True)
    trainer.args = MLXAsyncDistillationConfig(output_dir="/tmp/a", top_k=-1, beta=1.0, add_tail_bucket=False)
    with pytest.warns(UserWarning, match="trains nothing"):
        assert trainer._distillation_spec().sampling.top_k is None  # vLLM's top_k=-1: no top-k
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        trainer._distillation_spec()  # warned once per trainer, as CUDA Unsloth does
    for options, match in (({"router_aux_loss_coef": 0.01}, "router logits"), ({"beta": 1.5}, "beta"),
                           ({"teacher_temperature": 0.0}, "teacher_temperature"), ({"teacher_temperature": float("nan")}, "teacher_temperature")):
        trainer.args = MLXAsyncDistillationConfig(output_dir="/tmp/a", **options)
        with pytest.raises(ValueError, match=match):
            trainer._distillation_spec()
    trainer.args = MLXAsyncDistillationConfig(output_dir="/tmp/a", teacher_temperature="2.0")
    with pytest.warns(UserWarning, match="ignore the request's temperature, so teacher_temperature=2.0"):
        assert trainer._distillation_spec().loss_temperature == 2.0
    with pytest.raises(TypeError, match="no evaluation"):
        MLXAsyncDistillationTrainer(None, None, [], [{"prompt": "x"}], args=config)
    # completions/* pool every rollout of the log (TRL's per-rollout rates and extrema); no parquet rows
    import mlx.core as mx
    from unsloth_zoo.mlx import distill

    monkeypatch.setattr(distill, "make_async_distillation_sampler", lambda sampler, *rest: sampler)
    trainer.args = MLXAsyncDistillationConfig(output_dir="/tmp/a", log_completions=True)
    trainer._image_prompts = object()  # a vision student, whose rows are text all the same
    trainer.model, trainer.tokenizer, trainer._global_step = None, types.SimpleNamespace(eos_token_id=7, pad_token_id=0), 0
    hook = trainer._distillation_batch_hook(lambda batch, *_: (batch, True), {"a": None})
    for trainer._global_step, (ids, end) in enumerate((([1, 5, 6, 6], 4), ([1, 5, 6, 0], 3))):  # two windows, both clipped
        hook((mx.array([ids]), mx.array([[0, end]]), mx.array([[-100, *ids[1:end], *[-100] * (4 - end)]])), trainer._global_step)
    assert trainer._pop_distillation_metrics("train") == {"completions/mean_length": 2.5, "completions/min_length": 2.0,
                                                          "completions/max_length": 3.0, "completions/clipped_ratio": 1.0}
    assert getattr(trainer, "_distillation_completions", None) is None

    # "cut": a body shorter than its Content-Length; "open": one read in time but for its end
    replies, paths, logins, cookies = [503, 503, "cut", 200, 400, "open", "cut", 400, 308, 200], [], [], set()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            logins.append(self.headers["Authorization"])
            self._send(200, {"data": [{"id": "t", "max_model_len": 6}]})

        def do_POST(self):
            json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            cookies.add(self.headers["Cookie"])
            self._send(replies.pop(0), {"choices": [{"prompt_logprobs": [None, {
                "4": {"logprob": -2.0, "rank": 2}, "9": {"logprob": float("nan"), "rank": 3}, "8": {"logprob": -0.5, "rank": 1}}]}]})

        def _send(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(200 if isinstance(code, str) else code)
            self.send_header("Set-Cookie", "held=1")
            if code == 308:
                self.send_header("Location", self.path)
            if code != "open":
                self.send_header("Content-Length", str(len(body) + 9 * (code == "cut")))
            self.end_headers()
            for piece in (body[:9], body[9:]):
                self.wfile.write(piece)
                time.sleep(0.08 * (code == "open"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = TeacherServer(f"http://localhost:{server.server_port}", attempts=30, health=False)
        assert paths == ["/v1/models"]  # ready once it lists its model, as TRL's async worker waits
        (stopped := threading.Event()).set()
        with pytest.raises(OSError, match="503"):  # another request failed: no retry
            client.ranked_logprobs([1, 4], 1, 2, 1.0, stopped)
        assert client.ranked_logprobs([1, 4], 1, 2, 1.0) == [[(8, -0.5), (4, -2.0)]]  # after a 503 and a cut body
        assert TeacherServer(client.base_url).attempts == 6  # TRL's urllib3 Retry: five retries
        with pytest.raises(OSError, match="400: .*prompt_logprobs"):  # vLLM's reply body explains a 4xx
            client.ranked_logprobs([1, 4], 1, 2, 1.0)
        with pytest.raises(ValueError, match="max_model_len=6"):  # refused before it is sent
            client.ranked_logprobs([1] * 6, 1, 2, 1.0)
        late = TeacherServer(client.base_url.replace("//", "//:p%C3%A9 %26@"), request_timeout=0.12, attempts=1, health=False, total_timeout=True)
        assert late.base_url == client.base_url  # which is printed, without the password
        with pytest.raises(TimeoutError):
            late.ranked_logprobs([1, 4], 1, 2, 1.0)
        for match in ("ClientPayloadError", "400: .*prompt_logprobs"):  # a transport error, which is retried, and vLLM's reply
            with pytest.raises(Exception, match=match):
                late.ranked_logprobs([1, 4], 1, 2, 1.0)
        assert late.ranked_logprobs([1, 4], 1, 2, 1.0) == [[(8, -0.5), (4, -2.0)]]  # after a redirect
        assert cookies == {"held=1"}  # from its first reply, on either client
        assert replies == [] and logins[2:] == [None, "Basic OnDpICY="]
        assert TeacherServer(client.base_url, health=False, total_timeout=True).fetch.args[0] is not late.fetch.args[0]  # own cookies
    finally:
        server.shutdown()
        server.server_close()
