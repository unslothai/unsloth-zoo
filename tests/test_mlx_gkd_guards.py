# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Preflight figures: Qwen2.5-0.5B student, 3B teacher, vocab 151936, 16 GB Mac."""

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


@pytest.mark.parametrize("options", [{"lmbda": 0.5}, {"gkd_lmbda": 0.5, "teacher_model_name_or_path": "base"}])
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
        seen.update(defaults=defaults, requests=requests)
        assert defaults.prefill_batch_size <= defaults.completion_batch_size  # as mlx-vlm
        return [prompts.append(r.prompt_token_ids) or types.SimpleNamespace(
            token_ids=list(generated), finish_reason=finish.reason, stop_token_id=7 if finish.reason == "stop" else None)
            for r in requests]

    monkeypatch.setattr(generate, "generate_batch", fake)
    tokenizer = types.SimpleNamespace(eos_token_id=2, pad_token_id=0, eos_token_ids=7)
    sampler = lambda lmbda: distill.make_gkd_on_policy_sampler(  # noqa: E731
        None, tokenizer, types.SimpleNamespace(gkd_lmbda=lmbda, gkd_temperature=1.0, seed=0))
    # Row 0's earlier turn stays in its prompt; row 1 is supervised from its offset; row 2 is padding.
    ids = mx.array([[1, 5, 6, 7, 8, 9, 10, 11], [1, 12, 13, 14, 15, 16, 0, 0], [0] * 8])
    labels = mx.array([[-100, -100, 6, -100, -100, 9, 10, 11], [-100, -100, -100, 14, 15, 16, -100, -100], [-100] * 8])
    batch, sampled = sampler(1.0)((ids, mx.array([[0, 8], [3, 6], [0, 0]]), labels), 7)
    new_ids, new_lengths, new_labels = (np.array(x).tolist() for x in batch)
    assert sampled and prompts == [[1, 5, 6, 7, 8], [1, 12, 13]] and new_lengths == [[0, 8], [0, 6], [0, 0]]
    # Stopped on the secondary EOS 7, which is kept and supervised; a generated pad id is supervised (TRL masks by EOS).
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
    finish.reason = "length"  # a length cut keeps no stop token
    assert np.array(sampler(1.0)(row, 0)[0][2]).tolist() == [[-100] * 3 + [40, 0]]
    generated.clear()
    assert sampler(1.0)(row, 0)[0] is row  # nothing sampled: the dataset row stays
    spec = distill.GKDSpec(0.5, 1.0, 1.0, GRPOSampling(max_tokens=4, top_p=0.9, repetition_penalty=1.2))
    distill.make_gkd_on_policy_sampler(None, tokenizer, spec)(row, 0)
    assert seen["defaults"].max_tokens and len(seen["requests"][0].logits_processors) == 1
    distill.make_gkd_on_policy_sampler(None, tokenizer, spec._replace(sampling=GRPOSampling(max_tokens=4, top_p=0.9)))(row, 0)
    assert seen["requests"][0].logits_processors is None and seen["defaults"].logits_warp is not None and seen["requests"][0].max_tokens == 4
    assert distill.gkd_spec(types.SimpleNamespace(gkd_lmbda=0.0, gkd_max_new_tokens=0)).lmbda == 0  # never samples
    for no_prompt in (None, ids[:1, :4]):  # trained on whole rows, by offset or by labels
        with pytest.raises(ValueError, match="no prompt"):
            sampler(1.0)((ids[:1, :4], mx.array([[0, 4]]), no_prompt), 0)
    for offset, one_token_prompt in ((1, None), (0, mx.array([[-100, 5, 6, 7]]))):  # by offset or by labels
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
