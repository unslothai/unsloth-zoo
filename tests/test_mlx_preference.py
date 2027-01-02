# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import re
import sys
import types
import warnings

import pytest


@pytest.fixture(autouse=True, scope="module")
def _install_shim():
    prefixes = ("mlx", "mlx_lm", "mlx_vlm")

    def _owned(name):
        return (
            name == "unsloth_zoo.mlx" or name.startswith("unsloth_zoo.mlx.")
            or any(name == prefix or name.startswith(f"{prefix}.") for prefix in prefixes)
        )

    # Restore unsloth_zoo.mlx.* too: a re-import splits module copies and fails under -n --dist loadfile.
    from mlx_simulation import (
        restore_modules,
        simulate_mlx_on_torch,
        snapshot_modules,
    )
    from mlx_simulation.mlx_stub import _MLXFinder

    real_modules = snapshot_modules(_owned)
    simulate_mlx_on_torch()
    for name in list(sys.modules):
        if name == "unsloth_zoo.mlx" or name.startswith("unsloth_zoo.mlx."):
            sys.modules.pop(name, None)
    yield
    sys.meta_path[:] = [
        finder for finder in sys.meta_path if not isinstance(finder, _MLXFinder)
    ]
    restore_modules(real_modules, _owned)


class Tokenizer:
    bos_token = None
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text, add_special_tokens=True):
        return [3 + (ord(character) % 43) for character in text]

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False,
        continue_final_message=False, **kwargs,
    ):
        rendered = "".join(
            f"<{message['role']}>{message['content']}" for message in messages
        )
        if add_generation_prompt:
            rendered += "<assistant>"
        return rendered


class MappingTokenizer:
    eos_token_id = None
    pad_token_id = 0

    def __init__(self, mapping):
        self.mapping = mapping

    def encode(self, text, add_special_tokens=True):
        return self.mapping[text]


class CapturingTokenizer(Tokenizer):

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return super().apply_chat_template(messages, **kwargs)


class SpecialTokenizer(Tokenizer):
    """add_special_tokens really adds a BOS here; other test tokenizers ignore it, hiding overrides."""

    bos_token = "<bos>"
    bos_token_id = 1
    trailing_special = False

    def encode(self, text, add_special_tokens=True):
        values = super().encode(text, add_special_tokens)
        if add_special_tokens:
            values.insert(0, self.bos_token_id)
            if self.trailing_special:
                values.append(self.eos_token_id)
        return values


class DeclaredOnlyBosTokenizer(Tokenizer):
    """Declares a bos_token_id that add_special_tokens never emits, as Phi-4-mini does."""

    bos_token = None
    bos_token_id = 7


class TrailingSpecialTokenizer(SpecialTokenizer):

    trailing_special = True


class TemplateScriptTokenizer(Tokenizer):
    """A template may re-render the prompt's last turn, and a merge can break token-prefix equality."""

    def __init__(self, renders, merges=()):
        self.renders = list(renders)
        self.merges = tuple(merges)

    def encode(self, text, add_special_tokens=True):
        values = []
        position = 0
        while position < len(text):
            pair = text[position:position + 2]
            if pair in self.merges:
                values.append(46 + self.merges.index(pair))
                position += 2
            else:
                values.append(3 + (ord(text[position]) % 43))
                position += 1
        return values

    def apply_chat_template(self, messages, **kwargs):
        return self.renders.pop(0)


class DecodingTokenizer(Tokenizer):
    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(97 + token) for token in ids if not skip_special_tokens or token != 2)


def rows(count=6):
    return [
        {"prompt": f"question {index}: ",
         "chosen": f"yes{index}", "rejected": f"no{index}"}
        for index in range(count)
    ]


def policy(kind="dpo", **kwargs):
    from unsloth_zoo.mlx.preference import PreferenceLengthPolicy
    options = dict(
        max_length=64, max_prompt_length=None, max_completion_length=None,
        truncation_mode="keep_end",
    )
    options.update(kwargs)
    options.setdefault("max_seq_length", options["max_length"])
    return PreferenceLengthPolicy(kind=kind, **options)


def build_plan(dataset=None, **kwargs):
    from unsloth_zoo.mlx.preference import create_preference_batch_plan
    options = dict(
        batch_size=2, length_policy=policy(), dataset_order="sequential",
        grad_accum=2,
    )
    options.update(kwargs)
    return create_preference_batch_plan(
        rows() if dataset is None else dataset, Tokenizer(), **options)


def test_configs_are_objective_specific_and_keyword_only():
    from unsloth_zoo.mlx.trainer import MLXCPOConfig, MLXDPOConfig, MLXORPOConfig, MLXTrainingConfig

    assert not hasattr(MLXTrainingConfig(), "beta")
    cpo, alphapo = MLXCPOConfig(), MLXCPOConfig(loss_type="alphapo", cpo_alpha=0.5)
    assert (cpo.beta, cpo.label_smoothing, cpo.loss_type, cpo.cpo_alpha, cpo.simpo_gamma, cpo.alpha,
            alphapo.loss_type, alphapo.cpo_alpha) == (0.1, 0.0, "sigmoid", 1.0, 0.5, 0.0, "simpo", 0.0)
    assert MLXORPOConfig(beta=0.2).beta == 0.2
    assert MLXDPOConfig(beta=0.3, label_smoothing=0.1).reference_free is False
    default = MLXDPOConfig()
    assert (default.loss_type, default.loss_weights, default.discopop_tau) == (
        "sigmoid", None, 0.05)
    with pytest.raises(TypeError):
        MLXORPOConfig(*([None] * 100))


@pytest.mark.parametrize(
    "epochs,expected_batches,expected_steps",
    [(0.5, 2, 1), (1.0, 3, 2), (1.5, 5, 3), (2.0, 6, 4)],
)
def test_fractional_epoch_budget_matches_finite_sft_contract(
    epochs, expected_batches, expected_steps,
):
    from unsloth_zoo.mlx.trainer import _resolve_training_steps

    plan = build_plan(num_epochs=epochs, dataset_order="torch_randperm", seed=7)
    args = types.SimpleNamespace(
        max_steps=0, num_train_epochs=epochs, gradient_accumulation_steps=2,
    )
    assert len(plan) == expected_batches
    assert plan.cycle_length == 3
    assert _resolve_training_steps(
        args, plan, None, includes_epochs=True,
    ) == expected_steps


def test_plan_is_lazy_and_concatenates_chosen_then_rejected():
    import mlx.core as mx

    plan = build_plan(num_batches=2)
    assert all(not isinstance(value, mx.array) for value in plan.rows)
    batch, lengths, normalizers = plan[0]
    assert batch.shape[0] == 4
    assert lengths.tolist()[0][0] == lengths.tolist()[2][0]
    assert normalizers.tolist()[1:] == [4, 2]


def test_default_order_randomizes_length_batches_from_first_visit():
    from unsloth_zoo.mlx.preference import create_preference_batch_plan

    dataset = [
        {"prompt": "p", "chosen": "x" * size, "rejected": "y" * size}
        for size in range(1, 8)
    ]
    plan = create_preference_batch_plan(
        dataset, Tokenizer(), batch_size=2, length_policy=policy(),
        num_batches=4, grad_accum=1, dataset_order="default", seed=1,
    )
    assert plan.schedule == ((6,), (4, 5), (0, 1), (2, 3))


def test_a_refused_row_names_its_index():
    from unsloth_zoo.mlx.preference import create_preference_batch_plan

    dataset = rows(3)
    dataset[1] = {"prompt": "", "chosen": "y", "rejected": "n"}
    with pytest.raises(ValueError, match="dataset row 1") as error:
        create_preference_batch_plan(
            dataset, Tokenizer(), batch_size=1, length_policy=policy(max_length=8),
            num_batches=1, grad_accum=1, dataset_order="sequential", append_eos=False,
        )
    assert "anything before it to predict from" in str(error.value)
    assert isinstance(error.value.__cause__, ValueError)


def test_prompt_only_eos_does_not_consume_first_response_token():
    from unsloth_zoo.mlx.preference import tokenize_preference_row

    class PromptEOSTokenizer(Tokenizer):
        def encode(self, text, add_special_tokens=True):
            values = super().encode(text, add_special_tokens)
            if text.endswith(": "):
                values.append(self.eos_token_id)
            return values

    tokenized = tokenize_preference_row(
        PromptEOSTokenizer(), rows(1)[0], length_policy=policy(),
    )
    expected_first = Tokenizer().encode("question 0: yes")[len(
        Tokenizer().encode("question 0: ")
    )]
    assert tokenized.chosen_ids[0] == expected_first


@pytest.mark.parametrize(
    "mapping,row,expected",
    [
        (
            {"ab": [1, 2], "abc": [1, 3, 4], "abd": [1, 5, 6]},
            {"prompt": "ab", "chosen": "c", "rejected": "d"},
            ((1, 3, 4), (1, 5, 6), (1, 1)),
        ),
        (
            {"a": [1], "ac": [2, 3], "ad": [4, 5]},
            {"prompt": "a", "chosen": "c", "rejected": "d"},
            ((2, 3), (4, 5), (0, 0)),
        ),
        (
            {"ab": [1, 2], "abc": [1, 2, 3], "abd": [1, 4, 5]},
            {"prompt": "ab", "chosen": "c", "rejected": "d"},
            ((1, 2, 3), (1, 4, 5), (2, 1)),
        ),
    ],
)
def test_orpo_boundary_merges_preserve_each_branch(mapping, row, expected):
    from unsloth_zoo.mlx.preference import (
        create_preference_batch_plan,
        tokenize_preference_row,
    )

    tokenizer = MappingTokenizer(mapping)
    tokenized = tokenize_preference_row(
        tokenizer, row, length_policy=policy("orpo", max_length=8),
    )
    chosen, rejected, prompt_lengths = expected
    assert tokenized.chosen == chosen
    assert tokenized.rejected == rejected

    _, lengths, _ = create_preference_batch_plan(
        [row], tokenizer, batch_size=1, length_policy=policy("orpo", max_length=8),
        num_batches=1, grad_accum=1, dataset_order="sequential",
    )[0]
    assert lengths.tolist() == [
        [prompt_lengths[0], len(chosen)],
        [prompt_lengths[1], len(rejected)],
    ]


def test_sft_and_preference_share_boundary_merge_tolerance():
    from unsloth_zoo.mlx.utils import _tokenize_mlx_prompt_completion

    input_ids, labels = _tokenize_mlx_prompt_completion(
        MappingTokenizer({"ab": [1, 2], "abc": [1, 3, 4]}),
        "ab", "c", completion_only_loss=True,
    )
    assert input_ids == [1, 3, 4]
    assert labels == [-100, 3, 4]





def test_sft_rejects_a_prompt_mismatch_before_the_boundary():
    from unsloth_zoo.mlx.utils import _tokenize_mlx_prompt_completion

    # SFT re-tokenizes the same text, so an early mismatch is a real error.
    with pytest.raises(ValueError, match="differ before the final prompt token"):
        _tokenize_mlx_prompt_completion(
            MappingTokenizer({"abc": [1, 2, 3], "abcd": [9, 2, 4, 5]}),
            "abc", "d", completion_only_loss=True,
        )


def test_orpo_steps_back_one_token_the_way_trl_does():
    from unsloth_zoo.mlx.preference import tokenize_preference_row

    # build_tokenized_answer steps back one token and checks no further.
    tokenizer = MappingTokenizer(
        {
                "abc": [1, 2, 3],
                "abcd": [9, 2, 4, 5],
                "abce": [8, 2, 6, 7],
        }
    )

    tokenized = tokenize_preference_row(
        tokenizer,
        {"prompt": "abc", "chosen": "d", "rejected": "e"},
        length_policy=policy("orpo", max_length=8),
    )
    assert (tokenized.chosen_prompt_ids, tokenized.chosen_ids) == ((9, 2), (4, 5))
    assert (tokenized.rejected_prompt_ids, tokenized.rejected_ids) == ((8, 2), (6, 7))


def test_orpo_refuses_two_prompts_that_disagree_beyond_a_merge():
    from unsloth_zoo.mlx.preference import tokenize_preference_row

    # Two differing prompt tokens is not a merge, and ORPOTrainer refuses it.
    tokenizer = MappingTokenizer(
        {
            "abc": [1, 2, 3],
            "abcd": [9, 7, 4, 5],
            "abce": [8, 6, 6, 7],
        }
    )

    with pytest.raises(ValueError, match="only the last prompt token may move"):
        tokenize_preference_row(
            tokenizer,
            {"prompt": "abc", "chosen": "d", "rejected": "e"},
            length_policy=policy("orpo", max_length=8),
        )


# Distinct characters, so a head slice can never pass for a tail slice.
PROMPT, CHOSEN, REJECTED = "abcdefghijklmnopqrst", "uvwxyzABCD", "EFGH"
LONG_ROW = {"prompt": PROMPT, "chosen": CHOSEN, "rejected": REJECTED}
SWAPPED = {"prompt": PROMPT, "chosen": REJECTED, "rejected": CHOSEN}
TURN = [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"}]
ANSWER, OTHER = {"role": "assistant", "content": "A2"}, {"role": "assistant", "content": "A3"}


def encoded(text, *, eos=False):
    ids = tuple(Tokenizer().encode(text))
    return ids + (Tokenizer.eos_token_id,) if eos else ids


def tokenize(row=None, kind="dpo", tokenizer=None, append_eos=True, **kwargs):
    from unsloth_zoo.mlx.preference import tokenize_preference_row

    return tokenize_preference_row(
        tokenizer or Tokenizer(), LONG_ROW if row is None else row,
        length_policy=policy(kind, **kwargs), append_eos=append_eos)


def resolved(kind="dpo", **kwargs):
    from unsloth_zoo.mlx.preference import resolve_preference_length_policy

    options = dict(max_length=1024, max_prompt_length=512,
                   max_completion_length=None, truncation_mode="keep_end")
    options.update(kwargs)
    return resolve_preference_length_policy(
        kind, types.SimpleNamespace(**options),
        max_seq_length=options.pop("max_seq_length", 2048))


@pytest.mark.parametrize(
    "kind,options,chosen,rejected,row",
    [
        ("dpo", dict(max_prompt_length=5, max_completion_length=3),
         ((-5, None), (None, 3)), ((-5, None), (None, 3)), LONG_ROW),
        ("dpo", dict(max_length=8),
         ((0, 0), (-8, None)), ((-3, None), (None, None)), LONG_ROW),
        ("orpo", dict(max_length=14, max_prompt_length=8),
         ((-8, None), (None, 6)), ((-8, None), (None, 6)), LONG_ROW),
        ("orpo", dict(max_length=14, max_prompt_length=8),
         ((-8, None), (None, 6)), ((-8, None), (None, 6)), SWAPPED),
        ("orpo", dict(max_length=25, max_prompt_length=8, truncation_mode="keep_start"),
         ((None, 8), (None, None)), ((None, 8), (None, None)), LONG_ROW),
    ],
)
def test_truncation_follows_each_trl_trainer(kind, options, chosen, rejected, row):
    tokenized = tokenize(row, kind, **options)
    for side, (prompt, response) in (("chosen", chosen), ("rejected", rejected)):
        assert getattr(tokenized, side) == encoded(PROMPT)[slice(*prompt)] + \
            encoded(row[side], eos=True)[slice(*response)]


@pytest.mark.parametrize(
    "kind,row,options,message",
    [
        ("dpo", {"prompt": PROMPT, "chosen": CHOSEN, "rejected": CHOSEN[::-1]},
         dict(max_length=15, truncation_mode="keep_start"), "anything before it to predict from"),
        ("dpo", {"prompt": "", "chosen": "y", "rejected": "n"},
         dict(max_length=8, append_eos=False), "anything before it to predict from"),
        ("dpo", {"prompt": "", "chosen": "y", "rejected": "no"},
         dict(max_length=8, append_eos=False), None),
        ("orpo", {"prompt": "", "chosen": "y", "rejected": "no"},
         dict(max_length=8, append_eos=False), "anything before it to predict from"),
        ("orpo", {"prompt": "", "chosen": "no", "rejected": "y"},
         dict(max_length=8, append_eos=False), "anything before it to predict from"),
        ("orpo", {"prompt": "", "chosen": CHOSEN, "rejected": CHOSEN[::-1]},
         dict(max_length=1, max_prompt_length=1), "anything before it to predict from"),
        ("orpo", {"prompt": "p" * 6, "chosen": "c" * 20, "rejected": "d" * 4},
         dict(max_length=8, max_prompt_length=12), "more than the 8 a batch can hold"),
        ("orpo", {"prompt": "p" * 6, "chosen": "d" * 4, "rejected": "c" * 20},
         dict(max_length=8, max_prompt_length=12), "more than the 8 a batch can hold"),
    ],
)
def test_the_length_guards_refuse_only_untrainable_rows(kind, row, options, message):
    if message is None:
        flipped = {**row, "chosen": row["rejected"], "rejected": row["chosen"]}
        assert tokenize(row, kind, **options) and tokenize(flipped, kind, **options)
        return
    with pytest.raises(ValueError, match=message):
        tokenize(row, kind, **options)


@pytest.mark.parametrize(
    "kind,overrides,expected,warning",
    [
        ("orpo", dict(max_length=None), (512, 512), "is not set"),
        ("orpo", dict(max_prompt_length=None), (1024, 128), "is not set"),
        ("dpo", dict(max_length=None, max_prompt_length=None, max_seq_length=300),
         (300, None), None),
        ("orpo", dict(max_seq_length=512), (512, 256), "no longer leaves room"),
        ("orpo", dict(max_seq_length=400), (400, 200), "no longer leaves room"),
        ("orpo", dict(max_length=8, max_prompt_length=12, max_seq_length=4), (4, 12), None),
        ("dpo", dict(max_seq_length=512), (512, 512), None),
        ("cpo", dict(max_seq_length=512), (512, 256), "no longer leaves room"),
        ("cpo", dict(max_length=8, max_prompt_length=8), None, "strictly less"),
    ],
)
def test_the_resolved_budget_matches_each_objectives_arithmetic(
    kind, overrides, expected, warning,
):
    if expected is None:
        with pytest.raises(ValueError, match=warning):
            resolved(kind, **overrides)
        return
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        length_policy = resolved(kind, **overrides)
    said = " ".join(str(record.message) for record in caught)
    assert (length_policy.max_length, length_policy.max_prompt_length) == expected
    assert length_policy.max_seq_length == overrides.get("max_seq_length", 2048)
    assert length_policy.max_completion_length is None
    assert warning in said if warning else "no longer leaves room" not in said


def test_an_inherited_max_length_says_it_narrowed_the_budget():
    from unsloth_zoo.mlx.preference import resolve_preference_length_policy

    def resolve(max_seq_length, explicit, kind="dpo"):
        args = types.SimpleNamespace(
            max_length=1024, max_prompt_length=512,
            max_completion_length=None, truncation_mode="keep_end",
            _unsloth_mlx_max_length_explicit=explicit,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolve_preference_length_policy(
                kind, args, max_seq_length=max_seq_length,
            )
        return [str(item.message) for item in caught]

    said = resolve(2048, explicit=False)
    assert len(said) == 1 and "budgeted more tightly" in said[0]
    assert "max_prompt_length=None" in said[0]
    # ORPO already made an open bound 128, so advising None would cap, not widen.
    orpo = resolve(2048, explicit=False, kind="orpo")
    assert len(orpo) == 1 and "max_prompt_length=None" not in orpo[0]
    assert "resolves to 128" in orpo[0]
    assert resolve(2048, explicit=True) == []
    assert resolve(2048, explicit=False, kind="cpo") == []
    assert resolve(1024, explicit=False) == []


def test_orpo_says_what_an_open_prompt_bound_costs_only_when_it_matters():
    from unsloth_zoo.mlx.preference import tokenize_preference_row

    open_bound = policy("orpo", max_length=64, max_prompt_length=None)
    assert open_bound.max_prompt_length is None
    assert tokenize_preference_row(
        Tokenizer(), {"prompt": "ab", "chosen": "cd", "rejected": "ef"},
        length_policy=open_bound,
    )
    with pytest.raises(ValueError, match="cannot be left open here"):
        tokenize_preference_row(
            Tokenizer(),
            {"prompt": PROMPT, "chosen": CHOSEN, "rejected": CHOSEN[::-1]},
            length_policy=policy("orpo", max_length=8, max_prompt_length=None),
        )


@pytest.mark.parametrize(
    "row,expected",
    [
        ({"chosen": "The sky is blue.", "rejected": "The sky is green."},
         ("The sky is", " blue.", " green.")),
        ({"prompt": "Q1", "chosen": TURN + [ANSWER], "rejected": TURN + [OTHER]},
         (TURN, [ANSWER], [OTHER])),
    ],
)
def test_an_implicit_prompt_is_recovered_the_way_trl_recovers_it(row, expected):
    from unsloth_zoo.mlx.preference import _maybe_extract_prompt

    recovered, was_recovered = _maybe_extract_prompt(dict(row))
    keys = ("prompt", "chosen", "rejected")
    assert (*(recovered[key] for key in keys), was_recovered) == (*expected, True)


def test_dpo_tokenizes_the_prompt_and_each_completion_the_way_trl_does():
    # DPO never tokenizes the pair, so a mid-token recovery splits, not refuses.
    tokenized = tokenize(
        {"chosen": "foobar", "rejected": "foobaz"}, max_length=16,
        tokenizer=MappingTokenizer({"fooba": [1, 2], "foobar": [3], "foobaz": [4],
                                    "r": [5], "z": [6]}),
    )
    assert (tokenized.chosen, tokenized.rejected) == ((1, 2, 5), (1, 2, 6))
    assert tokenized.chosen_prompt_ids == tokenized.rejected_prompt_ids == (1, 2)


def test_encode_honours_an_explicit_special_token_override():
    from unsloth_zoo.mlx.utils import encode_mlx_text

    tokenizer = SpecialTokenizer()
    plain = [3 + (ord(character) % 43) for character in "ab"]
    assert encode_mlx_text(tokenizer, "ab") == [tokenizer.bos_token_id] + plain
    assert encode_mlx_text(tokenizer, "ab", add_special_tokens=False) == plain


# A user-ended prompt, so the template renders prompt, chosen, rejected in order.
SCRIPTED_ROW = {
    "prompt": [{"role": "user", "content": "p"}],
    "chosen": [{"role": "assistant", "content": "c"}],
    "rejected": [{"role": "assistant", "content": "r"}],
}


def test_orpo_scans_for_the_boundary_only_once_the_prompt_stops_being_a_prefix():
    # A strict prefix check would refuse a row that only has to split earlier.
    tokenized = tokenize(
        SCRIPTED_ROW, "orpo", append_eos=False, max_length=8, max_prompt_length=4,
        tokenizer=TemplateScriptTokenizer(["abc", "aXY", "aXZ"]),
    )
    assert tokenized.chosen_prompt_ids == encoded("a")
    assert tokenized.chosen_ids == encoded("XY")
    assert tokenized.rejected_ids == encoded("XZ")


def test_orpo_keeps_only_the_boundary_both_branches_prove_shared():
    tokenized = tokenize(
        SCRIPTED_ROW, "orpo", append_eos=False, max_length=8, max_prompt_length=4,
        tokenizer=TemplateScriptTokenizer(["ab", "abc", "aXc"]),
    )
    assert tokenized.chosen_prompt_ids == tokenized.rejected_prompt_ids == encoded("a")
    assert tokenized.chosen_ids == encoded("bc")
    assert tokenized.rejected_ids == encoded("Xc")


def test_dpo_clips_the_prompt_to_what_both_branches_still_agree_with():
    tokenizer = TemplateScriptTokenizer(
        ["abXc", "abXd", "abXe"], merges=("Xc", "Xd", "Xe"),
    )
    tokenized = tokenize(
        SCRIPTED_ROW, "dpo", tokenizer=tokenizer, append_eos=False, max_length=16,
    )
    assert tokenized.chosen_prompt_ids == tuple(tokenizer.encode("abX"))
    assert tokenized.chosen_ids == tuple(tokenizer.encode("d"))
    assert tokenized.rejected_ids == tuple(tokenizer.encode("e"))


def test_dpo_tokenizes_each_completion_without_special_tokens():
    tokenized = tokenize(
        {"prompt": "ab", "chosen": "cd", "rejected": "ef"}, "dpo",
        tokenizer=SpecialTokenizer(), append_eos=False, max_length=16,
    )
    assert tokenized.chosen_ids == encoded("cd")
    assert tokenized.rejected_ids == encoded("ef")


def test_the_dpo_prompt_keeps_its_bos_and_gains_no_trailing_special():
    tokenizer = TrailingSpecialTokenizer()
    tokenized = tokenize(
        {"prompt": "ab", "chosen": "cd", "rejected": "ef"}, "dpo",
        tokenizer=tokenizer, append_eos=False, max_length=16,
    )
    assert tokenized.chosen_prompt_ids == (tokenizer.bos_token_id,) + encoded("ab")
    assert tokenized.chosen_ids == encoded("cd")


def test_dpo_adds_no_bos_the_tokenizer_itself_would_not_emit():
    """bos_token_id alone does not mean BOS is emitted; SFT, ORPO and TRL's DPOTrainer add none."""
    tokenizer = DeclaredOnlyBosTokenizer()
    rows = {"prompt": "ab", "chosen": "cd", "rejected": "ef"}
    dpo = tokenize(rows, "dpo", tokenizer=tokenizer, append_eos=False,
                   max_length=16)
    orpo = tokenize(rows, "orpo", tokenizer=tokenizer, append_eos=False,
                    max_length=16)
    assert dpo.chosen_prompt_ids[0] != tokenizer.bos_token_id
    assert dpo.chosen_prompt_ids == orpo.chosen_prompt_ids


def test_dpo_still_adds_a_bos_the_tokenizer_does_emit():
    tokenizer = SpecialTokenizer()
    tokenized = tokenize(
        {"prompt": "ab", "chosen": "cd", "rejected": "ef"}, "dpo",
        tokenizer=tokenizer, append_eos=False, max_length=16,
    )
    assert tokenized.chosen_prompt_ids[0] == tokenizer.bos_token_id


def test_an_explicit_partial_assistant_turn_is_finished_by_its_completions():
    from unsloth_zoo.mlx.preference import tokenize_preference_row

    tokenizer = CapturingTokenizer()
    tokenize_preference_row(
        tokenizer,
        {
            "prompt": [{"role": "assistant", "content": "prefix"}],
            "chosen": [{"role": "assistant", "content": " chosen"}],
            "rejected": [{"role": "assistant", "content": " rejected"}],
        },
        length_policy=policy(),
    )
    assert [message["content"] for message in tokenizer.calls[1][0]] == ["prefix chosen"]
    assert [message["content"] for message in tokenizer.calls[2][0]] == ["prefix rejected"]


def test_a_recovered_prompt_never_absorbs_its_completions():
    from unsloth_zoo.mlx.preference import tokenize_preference_row

    tokenizer = CapturingTokenizer()
    tokenize_preference_row(
        tokenizer,
        {"prompt": "Q1", "chosen": TURN + [ANSWER], "rejected": TURN + [OTHER]},
        length_policy=policy(),
    )
    assert [message["content"] for message in tokenizer.calls[1][0]] == ["Q1", "A1", "A2"]
    assert [message["content"] for message in tokenizer.calls[2][0]] == ["Q1", "A1", "A3"]


def test_content_parts_and_chat_template_options_are_preserved():
    from unsloth_zoo.mlx.preference import tokenize_preference_row

    tokenizer = CapturingTokenizer()
    row = {
        "prompt": [{"role": "user", "content": [{"type": "text", "text": "Q"}]}],
        "chosen": [{"role": "assistant", "content": [{"type": "text", "text": "A"}]}],
        "rejected": [{"role": "assistant", "content": "B"}],
        "tools": [],
        "chat_template_kwargs": {"flag": 1},
    }
    result = tokenize_preference_row(tokenizer, row, length_policy=policy())
    assert result.chosen != result.rejected
    assert all(call[1]["tools"] == [] and call[1]["flag"] == 1 for call in tokenizer.calls)
    assert tokenizer.calls[0][0][0]["content"] == "Q"


def test_assistant_ended_prompt_continues_the_same_message():
    from unsloth_zoo.mlx.preference import tokenize_preference_row

    tokenizer = Tokenizer()
    row = {
        "prompt": [{"role": "assistant", "content": "prefix"}],
        "chosen": [{"role": "assistant", "content": " chosen"}],
        "rejected": [{"role": "assistant", "content": " rejected"}],
    }
    result = tokenize_preference_row(tokenizer, row, length_policy=policy())
    assert (
        result.chosen_prompt_ids
        and result.rejected_prompt_ids
        and result.chosen_ids
        and result.rejected_ids
    )


@pytest.mark.parametrize(
    "row",
    [
        {"prompt": "p", "chosen": [{"role": "assistant", "content": "a"}], "rejected": "b"},
        {"prompt": [{"role": "system", "content": "p"}], "chosen": [], "rejected": []},
        {
            "prompt": [{"role": "system", "content": "p"}],
            "chosen": [{"role": "assistant", "content": "a"}],
            "rejected": [{"role": "assistant", "content": "b"}],
        },
    ],
)
def test_ambiguous_rows_are_rejected(row):
    from unsloth_zoo.mlx.preference import tokenize_preference_row

    with pytest.raises(ValueError):
        tokenize_preference_row(Tokenizer(), row, length_policy=policy())


class TinyModel:
    def __init__(self):
        import mlx.nn as nn
        self.embedding = nn.Embedding(64, 8)
        self.output = nn.Linear(8, 64, bias=False)

    def __call__(self, tokens):
        return self.output(self.embedding(tokens))


@pytest.mark.parametrize("objective", ["orpo", "dpo", "cpo"])
def test_microbatch_loss_matches_one_logical_batch(objective):
    from unsloth_zoo.mlx import preference as p

    dataset = rows(3)
    micro = p.create_preference_batch_plan(
        dataset, Tokenizer(), batch_size=2, length_policy=policy(objective),
        num_batches=2, grad_accum=2, dataset_order="sequential",
    )
    whole = p.create_preference_batch_plan(
        dataset, Tokenizer(), batch_size=3, length_policy=policy(objective),
        num_batches=1, grad_accum=1, dataset_order="sequential",
    )
    model = TinyModel()
    loss_fn = getattr(p, f"make_{objective}_loss_fn")(p.resolve_preference_objective(
        objective, beta=0.1, **({"reference_free": True} if objective == "dpo" else {})))
    micro_value = sum(float(loss_fn(model, *micro[index])[0]) for index in range(2)) / 2
    whole_value = float(loss_fn(model, *whole[0])[0])
    assert math.isclose(micro_value, whole_value, rel_tol=2e-5, abs_tol=2e-5)


def test_orpo_odds_term_is_finite_for_perfect_float16_logp():
    import mlx.core as mx
    from unsloth_zoo.mlx.preference import _log_sigmoid, _orpo_log_odds

    value = -_log_sigmoid(_orpo_log_odds(
        mx.array([0.0], dtype=mx.float16),
        mx.array([-1.0], dtype=mx.float16),
    ))
    assert math.isfinite(float(value[0]))
    assert value.dtype == mx.float32


def test_dpo_label_smoothing_matches_conservative_formula():
    from unsloth_zoo.mlx import preference

    plan = build_plan(num_batches=1, grad_accum=1)
    batch, lengths, normalizers = plan[0]
    model = TinyModel()
    epsilon = 0.2
    beta = 0.3
    policy = preference._response_logps(model, batch, lengths)
    pairs = batch.shape[0] // 2
    logits = beta * (policy[:pairs] - policy[pairs:])
    expected = -(
        (1 - epsilon) * preference._log_sigmoid(logits)
        + epsilon * preference._log_sigmoid(-logits)
    ).mean()
    actual, weight, _stats = preference.make_dpo_loss_fn(
        preference.resolve_preference_objective(
            "dpo", beta=beta, label_smoothing=epsilon, reference_free=True),
    )(model, batch, lengths, normalizers)
    assert float(actual) == pytest.approx(float(expected), rel=1e-6)
    assert int(weight) == 1


# Run from TRL 0.23.1's dpo_loss; pair four passes 1/beta, where hinge clamps.
_DPO_FIXTURE = dict(
    chosen=[-1.0, -2.5, -0.4, -0.2], rejected=[-1.8, -0.6, -2.2, -3.6],
    ref_chosen=[-1.3, -2.0, -0.9, -2.4], ref_rejected=[-1.1, -1.4, -2.6, -1.9],
)
_TRL_PAIR_LOSSES = {
    "sigmoid": (0.5993552, 0.8485404, 0.6827597, 0.4458072),
    "robust": (0.4900695, 0.9906118, 0.6718311, 0.0195929),
    "exo_pair": (0.2186689, 0.5223414, 0.3237762, 0.0259403),
    "hinge": (0.7, 1.39, 0.97, 0.0),
    "ipo": (0.4444444, 8.8011111, 2.4544444, 4.9877778),
    "sppo_hard": (2.8022222, 10.7788889, 5.6322222, 0.2855556),
    "nca_pair": (1.3155638, 1.4916006, 1.3839086, 1.1901117),
    "aot_pair": (0.5832604, 0.5993552, 0.6827597, 0.568037),
    "aot": (0.8485404, 0.5755404, 0.527488, 0.5468133),
    "apo_zero": (0.9252073, 1.0971435, 0.9925342, 0.7159331),
    "apo_down": (0.9480423, 1.0588529, 1.0299304, 0.8961154),
    "discopop": (0.7068026, 0.9780284, 0.8352891, 0.3102519),
}


@pytest.mark.parametrize("name", sorted(_TRL_PAIR_LOSSES))
def test_each_dpo_variant_matches_the_trl_formula(name):
    import mlx.core as mx
    from unsloth_zoo.mlx import preference

    assert set(preference._DPO_VARIANTS) == set(_TRL_PAIR_LOSSES)
    assert "discopop" not in preference._DPO_SMOOTHING_WARNINGS
    objective = preference.resolve_preference_objective(
        "dpo", beta=0.3, loss_type=name, discopop_tau=0.2,
        label_smoothing=(
            0.0 if name in preference._DPO_SMOOTHING_WARNINGS else 0.15),
    )
    arrays = {key: mx.array(value, dtype=mx.float32)
              for key, value in _DPO_FIXTURE.items()}
    scored = preference._dpo_pair_loss(objective, preference._DPOTerms(
        chosen_ratio=arrays["chosen"] - arrays["ref_chosen"],
        rejected_ratio=arrays["rejected"] - arrays["ref_rejected"],
        delta=(arrays["chosen"] - arrays["rejected"])
        - (arrays["ref_chosen"] - arrays["ref_rejected"]), **arrays))
    assert scored.tolist() == pytest.approx(_TRL_PAIR_LOSSES[name], rel=1e-5)


@pytest.mark.parametrize("tau", [0.05, 0.5, 1.0])
def test_discopop_extreme_margins_have_finite_loss_and_gradients(tau):
    import mlx.core as mx
    import torch
    from unsloth_zoo.mlx import preference

    objective = preference.resolve_preference_objective(
        "dpo", beta=0.1, loss_type="discopop", discopop_tau=tau,
    )
    values = [-1000.0, -100.0, 0.0, 100.0, 1000.0]

    def loss(delta):
        return preference._dpo_discopop(objective, types.SimpleNamespace(delta=delta)).sum()

    delta = mx.array(values, dtype=mx.float32)
    actual = loss(delta)
    gradient = mx.grad(loss)(delta)
    # Float64 represents both factors of the original formula at these margins.
    reference = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    scaled = 0.1 * reference
    modulation = torch.sigmoid(scaled / tau)
    expected = (torch.nn.functional.softplus(-scaled) * (1 - modulation)
                + torch.exp(-scaled) * modulation).sum()
    expected.backward()

    assert float(actual.item()) == pytest.approx(expected.item(), rel=1e-5)
    assert gradient.tolist() == pytest.approx(reference.grad.tolist(), rel=1e-5, abs=1e-6)


# Run from TRL 0.24.0's cpo_loss at beta 0.3, with smoothing 0.15 where it applies.
_TRL_CPO_LOSSES = {
    ("sigmoid", 0.0): (0.61633, 0.9327215, 0.5401627, 0.4609221),
    ("simpo", 0.0): (0.7925735, 1.204412, 0.6793472, 0.5445731),
    ("hinge", 0.0): (0.76, 1.57, 0.46, 0.0),
    ("ipo", 0.0): (0.7511111, 12.72111, 0.01777781, 3.004444),
    ("sigmoid", 0.25): (0.5882242, 1.077096, 0.4987407, 0.4228372),
    ("simpo", 0.25): (0.7518978, 1.376524, 0.6123767, 0.4441063),
    ("hinge", 0.25): (0.6588559, 1.847694, 0.2463015, 0.0),
    ("ipo", 0.25): (0.2803911, 20.18088, 0.7151434, 15.7344),
}


@pytest.mark.parametrize("name,alpha", sorted(_TRL_CPO_LOSSES))
def test_each_cpo_variant_matches_the_trl_formula(name, alpha):
    import mlx.core as mx
    from unsloth_zoo.mlx import preference

    objective = preference.resolve_preference_objective(
        "cpo", beta=0.3, loss_type=name, alpha=alpha,
        label_smoothing=0.15 if name in ("sigmoid", "simpo") else 0.0)
    chosen, rejected = (preference._cpo_rewards(objective, mx.array(_DPO_FIXTURE[side]))
                        for side in ("chosen", "rejected"))
    scored = preference._CPO_VARIANTS[name](objective, chosen - rejected)
    assert scored.tolist() == pytest.approx(_TRL_CPO_LOSSES[name, alpha], rel=1e-5)


@pytest.mark.parametrize("loss_type,cpo_alpha,alpha", [
    ("sigmoid", 0.7, 0.0), ("simpo", 0.0, 0.25), ("ipo", 1.0, 0.0)])
def test_cpo_adds_a_response_only_nll_and_reports_it(loss_type, cpo_alpha, alpha):
    from unsloth_zoo.mlx import preference

    dataset = [{**row, "chosen": row["chosen"] * (index + 1)}
               for index, row in enumerate(rows(2))]
    batch, lengths, normalizers = build_plan(
        dataset, length_policy=policy("cpo"), num_batches=1, grad_accum=1)[0]
    model = TinyModel()
    objective = preference.resolve_preference_objective(
        "cpo", beta=0.2, loss_type=loss_type, cpo_alpha=cpo_alpha, alpha=alpha)
    actual, _weight, stats = preference.make_cpo_loss_fn(objective)(
        model, batch, lengths, normalizers)
    mask = preference._response_mask(batch[:, 1:], lengths)
    _logits, ce = preference._preference_forward(model, batch, mask)
    pairs = batch.shape[0] // 2
    logps = -(ce * mask).sum(axis=1)
    if loss_type != "sigmoid":
        logps = logps / mask.sum(axis=1)
    rewards = preference._cpo_rewards(objective, logps)
    delta = rewards[:pairs] - rewards[pairs:]
    nll = (ce[:pairs] * mask[:pairs]).sum()
    expected = preference._CPO_VARIANTS[loss_type](objective, delta).mean() \
        + cpo_alpha * nll / mask[:pairs].sum()
    assert float(actual) == pytest.approx(float(expected), rel=1e-6)
    names = preference.PREFERENCE_EVAL_METRICS["cpo"]
    assert float(stats[names.index("nll_loss")]) == pytest.approx(
        float(nll) if cpo_alpha else 0.0, rel=1e-6)
    assert float(stats[names.index("rewards/margins")]) == pytest.approx(
        float(0.2 * delta.sum()), rel=1e-5, abs=1e-6)
    assert float(stats[len(names) + 2]) == float(mask[:pairs].sum())


def test_an_objective_is_valid_however_it_was_built():
    import dataclasses
    from unsloth_zoo.mlx.preference import (
        PreferenceObjective, make_dpo_loss_fn, make_orpo_loss_fn,
        make_preference_eval_fn, resolve_preference_objective)

    for kind, options, match in (
        ("rpo", {}, "unknown objective kind"),
        ("cpo", dict(loss_types=("sigmoid", "hinge")), "exactly one"),
        ("cpo", dict(loss_types=("kto_pair",)), "removed it"),
        ("cpo", dict(loss_types=("robust",)), "unknown loss_type"),
        ("cpo", dict(loss_types=("simpo",), beta=0.0), "divides by beta"),
        ("cpo", dict(label_smoothing=1.5), r"\[0, 1\]"),
        ("cpo", dict(alpha=float("nan")), "alpha must be finite"),
        ("cpo", dict(cpo_alpha=-0.1), "cpo_alpha must be non-negative"),
        ("dpo", dict(loss_types=("bco_pair",)), "running mean"),
        ("dpo", dict(loss_types=("kto_pair",)), "removed it"),
        ("dpo", dict(loss_types=("sigmoidal",)), "unknown loss_type"),
        ("dpo", dict(loss_types=(), weights=()), "at least one"),
        ("dpo", dict(loss_types=["sigmoid", "hinge"], weights=[1.0]),
         "same length"),
        ("dpo", dict(loss_types=("sigmoid", "hinge"),
                     weights=(1.0, float("nan"))), "must all be finite"),
        ("dpo", dict(beta=float("inf")), "finite and non-negative"),
        ("orpo", dict(beta=-1.0), "finite and non-negative"),
        ("dpo", dict(label_smoothing=0.5), r"\[0, 0.5\)"),
        ("dpo", dict(loss_types=("discopop",), discopop_tau=0.0),
         "discopop_tau"),
        ("dpo", dict(loss_types=("aot",), reference_free=True),
         "reference_free never computes"),
        ("kto", dict(loss_types=("kto", "sigmoid")), "loss_type must be one of"),
        ("kto", dict(loss_types=("kto",), undesirable_weight=math.inf), "must be finite"),
    ):
        with pytest.raises(ValueError, match=match):
            PreferenceObjective(kind=kind, **{"beta": 0.1, **options})
    with pytest.raises(ValueError, match="unknown objective kind"):
        resolve_preference_objective("rpo", beta=0.1)
    with pytest.warns(RuntimeWarning, match="Unsloth MLX CPO: ipo ignore"):
        resolve_preference_objective("cpo", beta=0.1, loss_type="ipo",
                                     label_smoothing=0.1)

    kept = PreferenceObjective(
        kind="dpo", beta=0.1, loss_types=["sigmoid", "exo_pair"],
        weights=[0.0, -1.0], discopop_tau=0.0)
    assert (kept.loss_types, kept.weights, kept.discopop_tau) == (
        ("sigmoid", "exo_pair"), (0.0, -1.0), 0.0)
    assert kept.label_smoothing == pytest.approx(1e-3)
    assert PreferenceObjective(
        kind="orpo", beta=0.1, label_smoothing=0.5).label_smoothing == 0.5
    assert {f.name for f in dataclasses.fields(PreferenceObjective)} == {
        "kind", "beta", "label_smoothing", "loss_types", "weights",
        "discopop_tau", "reference_free", "desirable_weight",
        "undesirable_weight", "cpo_alpha", "simpo_gamma", "alpha"}

    dpo = resolve_preference_objective("dpo", beta=0.1)
    assert (dpo.loss_types, dpo.weights, dpo.label_smoothing) == (
        ("sigmoid",), (1.0,), 0.0)
    for build, wrong in ((make_dpo_loss_fn, "orpo"), (make_orpo_loss_fn, "dpo")):
        with pytest.raises(ValueError, match="objective of kind"):
            build(resolve_preference_objective(wrong, beta=0.1))
    for build in (make_dpo_loss_fn, make_preference_eval_fn):
        with pytest.raises(ValueError, match="scores against a reference"):
            build(dpo)
        assert build(dpo, reference_policy=object()) is not None


def _ordered(rewards, weights):
    """TRL's accumulation: one weighted copy of the rewards per list entry."""
    total = rewards * weights[0]
    for weight in weights[1:]:
        total = total + rewards * weight
    return total


def _assert_reported_stats(kind, stats, expected, counts, over):
    from unsloth_zoo.mlx import preference

    names = preference.PREFERENCE_EVAL_METRICS[kind]
    for metric, value in expected.items():
        # Logit sums cancel, so float32 reduction order needs an absolute floor.
        assert float(stats[names.index(metric)]) == pytest.approx(
            float(value), rel=1e-5, abs=1e-5), metric
    assert [float(stats[len(names) + at]) for at in range(len(counts))] == [
        pytest.approx(float(value)) for value in counts]
    named = preference._PREFERENCE_DENOMINATOR_NAMES[kind]
    at = preference.PREFERENCE_EVAL_DENOMINATORS[kind]
    assert {name: named[at[index] - len(names)]
            for index, name in enumerate(names)} == over


def test_the_training_loss_and_its_reported_metrics_follow_the_objective():
    import mlx.core as mx
    from unsloth_zoo.mlx import preference

    # Unlike row lengths, so a count scaled from the first row is wrong.
    batch, lengths, normalizers = build_plan([
        {"prompt": f"question {index}: ", "chosen": "yes " * (index + 1),
         "rejected": "no " * (2 - index)} for index in range(2)],
        num_batches=1, grad_accum=1)[0]
    model = TinyModel()
    beta, weights = 0.3, [0.1, 0.2, -0.3]
    pairs = batch.shape[0] // 2
    # Far enough out that the two pairs order oppositely whatever the model scores.
    held = mx.array([0.0, 60.0, 60.0, 0.0])
    policy = types.SimpleNamespace(forward=lambda *_a: held)
    resolve = preference.resolve_preference_objective
    objective = resolve(
        "dpo", beta=beta, loss_type=["hinge", "apo_down", "sigmoid"],
        loss_weights=weights)
    actual, weight, stats = preference.make_dpo_loss_fn(
        objective, reference_policy=policy)(model, batch, lengths, normalizers)

    logps = preference._response_logps(model, batch, lengths)
    chosen, rejected = logps[:pairs], logps[pairs:]
    ref_chosen, ref_rejected = held[:pairs], held[pairs:]
    terms = preference._DPOTerms(
        chosen=chosen, rejected=rejected, ref_chosen=ref_chosen,
        ref_rejected=ref_rejected, chosen_ratio=chosen - ref_chosen,
        rejected_ratio=rejected - ref_rejected,
        delta=(chosen - rejected) - (ref_chosen - ref_rejected))
    expected = None
    for name, entry in zip(objective.loss_types, weights):
        term = preference._DPO_VARIANTS[name](objective, terms) * entry
        expected = term if expected is None else expected + term
    assert float(actual) == pytest.approx(float(expected.mean()), rel=1e-6)
    assert int(weight) == 1
    assert resolve("dpo", beta=beta,
                   loss_type=["hinge", "sigmoid"]).weights == (1.0, 1.0)

    # Zero-sum weights separate TRL's per-entry copies from one scaled copy.
    reward_chosen = _ordered(beta * (chosen - ref_chosen), weights)
    reward_rejected = _ordered(beta * (rejected - ref_rejected), weights)
    mask = preference._response_mask(batch[:, 1:], lengths)
    logits, _ce = preference._preference_forward(model, batch, mask)
    rows, vocab = logits.astype(mx.float32).sum(axis=-1), logits.shape[-1]
    _assert_reported_stats("dpo", stats, {
        "rewards/chosen": reward_chosen.sum(),
        "rewards/rejected": reward_rejected.sum(),
        "rewards/accuracies": (reward_chosen > reward_rejected).sum(),
        "rewards/margins": (reward_chosen - reward_rejected).sum(),
        "logps/chosen": chosen.sum(), "logps/rejected": rejected.sum(),
        "logits/chosen": (rows[:pairs] * mask[:pairs]).sum(),
        "logits/rejected": (rows[pairs:] * mask[pairs:]).sum(),
    }, (mask[:pairs].sum() * vocab, mask[pairs:].sum() * vocab, pairs), {
        "logits/chosen": "chosen_logits", "logits/rejected": "rejected_logits",
        **{name: "pairs" for name in preference.PREFERENCE_EVAL_METRICS["dpo"]
           if not name.startswith("logits/")}})
    for at, side, reference in ((0, chosen, ref_chosen), (1, rejected, ref_rejected)):
        assert float(stats[at]) != float(
            (beta * (side - reference) * sum(weights)).sum()), at

    free = resolve("dpo", beta=beta, loss_type=["sigmoid", "ipo"],
                   reference_free=True)
    _terms, free_stats = preference._dpo_scores(
        model, batch, lengths, free, reference_policy=policy)
    counts = mx.maximum(mask.sum(axis=1), mx.array(1.0))
    assert float(free_stats[0]) == pytest.approx(float(_ordered(
        beta * logps[:pairs] / counts[:pairs], (1.0, 1.0)).sum()), rel=1e-6)

    scored, ipo_stats = preference._dpo_scores(
        model, batch, lengths,
        resolve("dpo", beta=beta, loss_type=["sigmoid", "ipo"]),
        reference_policy=policy)
    scaled, reference = logps / counts, held / counts
    for got, want in ((scored.chosen, scaled[:pairs]),
                      (scored.rejected, scaled[pairs:]),
                      (scored.ref_chosen, reference[:pairs]),
                      (scored.ref_rejected, reference[pairs:]),
                      (scored.chosen_ratio, scaled[:pairs] - reference[:pairs]),
                      (scored.rejected_ratio, scaled[pairs:] - reference[pairs:]),
                      (scored.delta, (scaled[:pairs] - scaled[pairs:])
                       - (reference[:pairs] - reference[pairs:]))):
        assert got.tolist() == pytest.approx(want.tolist(), rel=1e-6)
    won = [bool(a > b) for a, b in zip(
        (scored.chosen_ratio).tolist(), (scored.rejected_ratio).tolist())]
    assert sorted(won) == [False, True]
    assert float(ipo_stats[2]) == float(sum(won))


def test_orpo_nll_covers_the_full_chosen_sequence():
    import mlx.core as mx
    import mlx.nn as nn
    from unsloth_zoo.mlx import preference

    plan = build_plan(num_batches=1, grad_accum=1)
    batch, lengths, normalizers = plan[0]
    mx.random.seed(0)
    model = TinyModel()
    beta = 0.15
    targets = batch[:, 1:]
    ce = nn.losses.cross_entropy(
        model(batch[:, :-1]), targets, reduction="none",
    ).reshape(targets.shape)
    pairs = batch.shape[0] // 2
    steps = mx.arange(1, targets.shape[1] + 1)
    response_mask = preference._response_mask(targets, lengths)
    response_logp = -(ce * response_mask).sum(axis=1) / mx.maximum(
        response_mask.sum(axis=1), mx.array(1.0),
    )
    odds = -preference._log_sigmoid(preference._orpo_log_odds(
        response_logp[:pairs], response_logp[pairs:],
    )).mean()
    full_mask = (steps < lengths[:pairs, 1:]).astype(mx.float32)
    full_nll = (ce[:pairs] * full_mask).sum() / full_mask.sum()
    response_nll = (
        ce[:pairs] * response_mask[:pairs]
    ).sum() / response_mask[:pairs].sum()
    actual, _weight, stats = preference.make_orpo_loss_fn(
        preference.resolve_preference_objective("orpo", beta=beta))(
        model, batch, lengths, normalizers,
    )
    assert float(actual) == pytest.approx(float(full_nll + beta * odds), rel=1e-6)

    chosen_lp, rejected_lp = response_logp[:pairs], response_logp[pairs:]
    odds_of = lambda logp: logp - mx.log(1.0 - mx.exp(logp))
    log_odds = odds_of(chosen_lp) - odds_of(rejected_lp)
    raw = preference._model_logits(model(batch[:, :-1]))
    rows, half = raw.astype(mx.float32).sum(axis=-1), math.prod(raw.shape) // 2
    _assert_reported_stats("orpo", stats, {
        "rewards/chosen": beta * chosen_lp.sum(),
        "rewards/rejected": beta * rejected_lp.sum(),
        "rewards/accuracies": (chosen_lp > rejected_lp).sum(),
        "rewards/margins": beta * (chosen_lp - rejected_lp).sum(),
        "logps/chosen": chosen_lp.sum(), "logps/rejected": rejected_lp.sum(),
        "logits/chosen": rows[:pairs].sum(), "logits/rejected": rows[pairs:].sum(),
        "nll_loss": (ce[:pairs] * full_mask).sum(),
        "log_odds_ratio": -mx.log1p(mx.exp(-log_odds)).sum(),
        "log_odds_chosen": log_odds.sum(),
    }, (half, half, full_mask.sum(), pairs), {
        "logits/chosen": "chosen_logits", "logits/rejected": "rejected_logits",
        "nll_loss": "nll_tokens",
        **{name: "pairs" for name in preference.PREFERENCE_EVAL_METRICS["orpo"]
           if not name.startswith("logits/") and name != "nll_loss"}})
    assert not math.isclose(
        float(actual), float(response_nll + beta * odds), rel_tol=1e-4,
    )


def test_dropout_context_restores_exact_state():
    from unsloth_zoo.mlx.preference import PreferenceRunContext
    from unsloth_zoo.mlx.utils import _read_mlx_lora_dropout

    class Dropout:
        def __init__(self):
            self._p_1 = 0.75
            self.p = 0.25

    class Model:
        def __init__(self):
            self.dropout = Dropout()
            self.probability = types.SimpleNamespace(p=0.6)

        def named_modules(self):
            return [
                ("", self), ("dropout", self.dropout),
                ("probability", self.probability),
            ]

    model = Model()
    adapter = types.SimpleNamespace(dropout=model.dropout)
    before = (model.dropout._p_1, model.dropout.p)
    context = PreferenceRunContext(model)
    assert model.dropout._p_1 == 1.0
    assert model.probability.p == 0.6
    assert _read_mlx_lora_dropout(adapter) == 0.25
    context.restore()
    assert (model.dropout._p_1, model.dropout.p) == before


def test_adapter_config_keeps_dropout_while_preference_context_is_active():
    import mlx.core as mx
    from unsloth_zoo.mlx.preference import PreferenceRunContext
    from unsloth_zoo.mlx.utils import _enrich_mlx_adapter_config

    class Dropout:
        def __init__(self):
            self._p_1 = 0.7
            self.p = 0.3

    class Adapter:
        def __init__(self):
            self.lora_a = mx.zeros((8, 4))
            self.lora_b = mx.zeros((4, 16))
            self.scale = 2.0
            self.dropout = Dropout()

    class Model:
        def __init__(self):
            self.adapter = Adapter()

        def named_modules(self):
            return [
                ("", self), ("q_proj", self.adapter),
                ("q_proj.dropout", self.adapter.dropout),
            ]

    model = Model()
    context = PreferenceRunContext(model)
    try:
        config = _enrich_mlx_adapter_config(model, {})
        assert config["lora_parameters"]["dropout"] == pytest.approx(0.3)
        assert config["dropout"] == pytest.approx(0.3)
    finally:
        context.restore()


def test_a_precomputed_reference_travels_in_the_batch():
    import mlx.core as mx
    from unsloth_zoo.mlx.preference import (
        make_dpo_loss_fn, make_preference_eval_fn, precompute_reference_logps,
        resolve_preference_objective)

    plan = build_plan(dataset=rows(5), num_batches=3)
    assert plan.reference_logps is None and len(plan[1]) == 3
    chunks = []

    class Scorer:
        def forward(self, model, batch, lengths):
            pairs = batch.shape[0] // 2
            chunks.append(pairs)
            sizes = lengths[:, 1].astype(mx.float32)
            return mx.concatenate([sizes[:pairs], -sizes[pairs:]])

    table = precompute_reference_logps(plan, None, Scorer(), batch_size=2)
    expected = [[len(row.chosen), -len(row.rejected)] for row in plan.rows]
    assert chunks == [2, 2, 1] and table.tolist() == expected
    with pytest.raises(ValueError, match="pair per row"):
        plan.set_reference_logps(expected[1:])
    *_, reference = plan[1]
    held = plan.schedule[1]
    assert reference.tolist() == (
        [expected[i][0] for i in held] + [expected[i][1] for i in held])
    class Refusing:
        def forward(self, *_args):
            raise AssertionError("the reference was scored")

    objective = resolve_preference_objective("dpo", beta=0.1)
    loss_fn = make_dpo_loss_fn(objective, reference_policy=Refusing())
    eval_fn = make_preference_eval_fn(objective, reference_policy=Refusing())
    model = TinyModel()
    loss, evaluated = float(loss_fn(model, *plan[1])[0]), float(eval_fn(model, *plan[1])[0])
    zeroed = build_plan(dataset=rows(5), num_batches=3)
    zeroed.set_reference_logps([[0.0, 0.0]] * 5)
    free = make_dpo_loss_fn(
        resolve_preference_objective("dpo", beta=0.1, reference_free=True))
    zero_loss = float(loss_fn(model, *zeroed[1])[0])
    assert math.isclose(zero_loss, float(free(model, *zeroed[1][:3])[0]))
    assert not math.isclose(loss, zero_loss), "the loss reads the values"
    assert not math.isclose(evaluated, float(eval_fn(model, *zeroed[1])[0]))


def test_a_precomputed_reference_scores_through_the_cce_scorer(monkeypatch):
    import mlx.core as mx
    from unsloth_zoo.mlx import preference as p

    plan = build_plan(dataset=rows(5), num_batches=3)
    calls = []

    def scorer(model, batch, supervised, indices=None, **_):
        calls.append(indices)
        ce = batch[:, 1:].astype(mx.float32) * supervised
        return ce, mx.zeros(ce.shape)

    def full_logits(*_args):
        raise AssertionError("the reference materialized full logits")

    monkeypatch.setattr(p, "_response_logps", full_logits)
    table = p.precompute_reference_logps(
        plan, TinyModel(), p.ReferencePolicy(), batch_size=2, scorer=scorer,
    )
    expected = []
    for row in plan.rows:
        pair = []
        for values, prompt in ((row.chosen, row.chosen_prompt_ids),
                               (row.rejected, row.rejected_prompt_ids)):
            pair.append(-float(sum(values[len(prompt):])))
        expected.append(pair)
    assert calls == [None, None, None]
    assert table.tolist() == expected
    with pytest.raises(AssertionError, match="full logits"):
        p.precompute_reference_logps(plan, TinyModel(), p.ReferencePolicy(), batch_size=2)


def test_repeated_prompt_layout_maps_repeats_to_their_pair_and_softcap_sums_keep_their_chunks(monkeypatch):
    import mlx.core as mx
    import numpy as np
    from unsloth_zoo.mlx import preference as p
    from unsloth_zoo.mlx.cce import runtime_cce
    mx.random.seed(0)
    once, positions = p._repeated_prompt_layout(4, 5, 2, 3)
    grid = np.arange(20).reshape(4, 5)
    assert np.asarray(once).tolist() == [i for i in range(20) if i < 10 or i % 5 >= 3]
    assert np.asarray(once)[np.asarray(positions)].reshape(4, 5).tolist() == np.concatenate([grid[:2], np.concatenate([grid[:2, :3], grid[2:, 3:]], 1)]).tolist()  # noqa: E501
    # Past this budget the vocabulary chunk follows the row count.
    monkeypatch.setattr(runtime_cce, "_CHUNK_BUDGET", 12 * 4 * 2048)
    hidden, weight = mx.random.normal((12, 8)), mx.random.normal((65536, 8))
    widths = []
    real_chunk_matmul = p._chunk_matmul

    def recording_chunk_matmul(rows, chunk, **kwargs):
        widths.append(int(chunk.shape[0]))
        return real_chunk_matmul(rows, chunk, **kwargs)

    monkeypatch.setattr(p, "_chunk_matmul", recording_chunk_matmul)
    whole = p._head_logit_sums(hidden, weight, None, None, {}, 30.0)
    whole_widths, widths[:] = list(widths), []
    part = p._head_logit_sums(hidden[:6], weight, None, None, {}, 30.0, chunk_rows=12)
    # A CPU BLAS may round 6-row and 12-row products differently, so compare chunk widths.
    assert widths == whole_widths == [2048] * 32
    assert np.allclose(np.asarray(part), np.asarray(whole[:6]), rtol=1e-6, atol=0)
    widths[:] = []
    p._head_logit_sums(hidden[:6], weight, None, None, {}, 30.0)
    assert widths == [4096] * 16


@pytest.fixture
def said():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        yield caught


def test_a_pair_plan_recomputes_shared_prompts_when_the_window_sort_layout_switches():
    from unsloth_zoo.mlx import preference as p
    row = lambda prompt, chosen, rejected, part=None: p.TokenizedPreferenceRow(ids := tuple(range(3, 3 + prompt)), tuple(range(500, 500 + chosen)), tuple(2 if i == part else t for i, t in enumerate(ids)), tuple(range(900, 900 + rejected)))  # noqa: E501, E731
    pairs = [row(70, 30, 20), row(97, 10, 25), row(64, 60, 50), row(98, 60, 50), row(98, 60, 50, part=45), row(98, 60, 50, part=10)]  # noqa: E501
    plan = p.FinitePreferenceBatchPlan(pairs, [(0, 1), (2, 3), (4, 3), (5, 3)], normalizers=[(1, 2, 1)] * 4, cycle_length=4, max_seq_length=256, pad_id=0, shared_prompt_ratio=1.0, shared_prompt_notices=set())  # noqa: E501
    flipped = [(5, 3), (4, 3), (2, 3), (0, 1)]
    plan.install_length_sorted_windows(flipped, [plan._raw_width(batch) for batch in flipped])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert [plan.shared_prompt_length(index) for index in range(4)] == [0, 32, 32, 64]
        plan.use_length_sorted_windows(False)
        assert [plan.shared_prompt_length(index) for index in range(4)] == [64, 32, 32, 0]


def test_a_pair_plan_runs_each_shared_prompt_once_where_it_pays_and_says_why_not(said):
    from unsloth_zoo.mlx import preference as p
    row = lambda prompt, chosen, rejected, part=None: p.TokenizedPreferenceRow(ids := tuple(range(3, 3 + prompt)), tuple(range(500, 500 + chosen)), tuple(2 if i == part else t for i, t in enumerate(ids)), tuple(range(900, 900 + rejected)))  # noqa: E501, E731
    pairs = [row(70, 30, 20), row(97, 10, 25), row(64, 60, 50), row(98, 60, 50), row(98, 60, 50, part=45), row(98, 60, 50, part=10)]  # noqa: E501
    plan = lambda ratio, notices=None: p.FinitePreferenceBatchPlan(pairs, [(0, 1), (2, 3), (4, 3), (5, 3)], normalizers=[(1, 2, 1)] * 4, cycle_length=4, max_seq_length=256, pad_id=0, shared_prompt_ratio=ratio, shared_prompt_notices=notices)  # noqa: E501, E731
    off, loose, on = plan(None), plan(1.0, notices := set()), plan(1.3, notices)
    assert [loose.shared_prompt_length(index) for index in range(4)] == [64, 32, 32, 0]
    assert [loose.batch_family(index)[-1] for index in range(3)] == [("shared_prompt", 64)] + [("shared_prompt", 32)] * 2 and off.batch_family(3) == loose.batch_family(3) == off.batch_family(0) == loose.batch_family(0)[:-1]  # noqa: E501
    assert [on.shared_prompt_length(index) for index in range(4)] == [64, 0, 0, 0]  # 2 * 127 padded positions against 64 + 2 * 63 pay 1.34; 32 of 159 do not  # noqa: E501
    assert plan(1.3).shared_prompt_length(3) == 0 and [str(w.message) for w in said] == ["Unsloth MLX: shared_prompt_forward runs some batches per row, since its pairs share too short a prompt to cut the padded tokens by shared_prompt_min_token_ratio."] * 2  # noqa: E501
    with warnings.catch_warnings():  # said only once delivered: an "error" filter raises on every try
        warnings.simplefilter("error", UserWarning)
        for raised in [plan(1.3)] * 2:
            with pytest.raises(UserWarning, match="too short a prompt"):
                raised.shared_prompt_length(3)
    shared, plain = on.materialize(0), off.materialize(0)
    assert len(plain) == 3 and len(shared) == 6 and shared[3] is None and shared[4] is None
    assert shared[5].tolist() == plain[0][:2, :64].tolist() and len(on.materialize(3)) == 3


def test_the_shared_prompt_gate_refuses_inexact_models_and_hints_where_it_applies(monkeypatch, capsys, said):
    from types import SimpleNamespace as NS
    from unsloth_zoo.mlx import preference as p, utils as mlx_utils
    from unsloth_zoo.mlx.trainer import MLXCPOConfig, MLXDPOConfig, MLXORPOConfig, MLXTrainer
    monkeypatch.setattr(p, "_make_preference_cce_scorer", lambda model: getattr(model, "head", print))
    model = lambda kind="qwen3", sliding=False, window=None, keep=1.0, rope="RoPE", **extra: NS(model_type=kind, model=NS(layers=[NS(use_sliding=sliding)], sliding_window=window, named_modules=lambda: [("layers.0.self_attn.rope", type(rope, (), {})())]), named_modules=lambda: [("q_proj", NS(lora_a=0, lora_b=0, dropout=NS(_p_1=keep)))], **extra)  # noqa: E501, E731
    assert not any(p.shared_prompt_problem(m, 512, lora_dropout=drop) for m, drop in ((model("qwen2"), True), (model("llama", True, 512), True), (model(keep=0.9), False)))  # noqa: E501
    assert not any(p.shared_prompt_problem(model(rope=name), 512) for name in ("Llama3RoPE", "EagerRoPE", "YarnRoPE", "ProportionalRoPE", "MRoPERotaryEmbedding", "Qwen3_5RotaryEmbedding"))  # noqa: E501
    assert "DynamicNTKScalingRoPE" in p.shared_prompt_problem(model(rope="DynamicNTKScalingRoPE"), 512) and p.shared_prompt_problem(model(rope="SuScaledRoPE"), 512)  # noqa: E501
    assert "model_type='jina_vlm'" in p.shared_prompt_problem(model("jina_vlm", rope="RoPE"), 512)
    assert all(p.shared_prompt_problem(m, 512) for m in (model(head=None), model("gemma3"), model("qwen3_5"), model("llama", True, 256), model(keep=0.9), model(_unsloth_text_only_vlm=True), model(_is_vlm_model=True))) and not any(config().shared_prompt_forward for config in (MLXORPOConfig, MLXDPOConfig, MLXCPOConfig))  # noqa: E501
    args = lambda **kw: NS(**{"shared_prompt_forward": True, "use_cce": True, "max_seq_length": 512, "disable_dropout": True, "neftune_noise_alpha": 0.0, "shared_prompt_min_token_ratio": 1.5, **kw})  # noqa: E501, E731
    trainer = lambda **kw: NS(**{"_shared_prompt_notices": set(), "is_main_process": True, "_is_vlm": False, "model": model(), "ref_model": None, "preference_kind": "dpo", "distributed_world_size": 1, **kw})  # noqa: E501, E731
    ratio = lambda run=trainer(), options=args(): MLXTrainer._shared_prompt_ratio(run, options)  # noqa: E731
    assert ratio() == ratio(trainer(ref_model=model())) == 1.5 and ratio(options=args(shared_prompt_forward=False)) is None  # noqa: E501
    vlm = lambda kind, moe=False: NS(config=NS(model_type=kind), language_model=NS(model=NS(layers=[NS(enable_moe=moe)], named_modules=lambda: [])), vision_tower=None, named_modules=lambda: [])  # noqa: E501, E731
    assert not any(p.shared_prompt_problem(vlm(kind), 512) for kind in ("qwen3_5", "gemma4")) and all(p.shared_prompt_problem(m, 512) for m in (vlm("qwen2_5_vl"), vlm("gemma4", moe=True), model("qwen3_5"), model("gemma4"))) and ratio(trainer(_is_vlm=True, model=vlm("gemma4"))) == 1.5  # noqa: E501
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for run in [trainer()] * 2:
            with pytest.raises(UserWarning, match="is off, since use_cce=False"):
                ratio(run, args(use_cce=False))
    capsys.readouterr()
    said.clear()
    # A fresh trainer repeats the first run: a plain warnings.warn would stay silent there.
    for run, options, reason in [(trainer(), args(use_cce=False), "use_cce=False"), (trainer(distributed_world_size=2), args(), "distributed processes"), (trainer(), args(neftune_noise_alpha=5.0), "NEFTune"), (trainer(model=model(keep=0.9)), args(disable_dropout=False), "LoRA dropout"), (trainer(ref_model=model("gemma3")), args(), "model_type='gemma3'"), (trainer(), args(use_cce=False), "use_cce=False")]:  # noqa: E501
        results = ratio(run, options), ratio(run, options)
        messages = [(w.category, str(w.message)) for w in said]
        said.clear()
        assert results == (None, None) and len(messages) == 1 and messages[0][0] is UserWarning and messages[0][1].startswith(f"Unsloth MLX DPO: shared_prompt_forward is off, since {reason}")  # noqa: E501
    for run, hint in ((trainer(), "0.63x step time on Qwen3 text DPO"), (trainer(_is_vlm=True, model=vlm("gemma4")), "0.57-0.71x step time on Qwen3.5-0.8B and Gemma 4 E2B DPO"), (trainer(model=model("gemma3")), None), (trainer(ref_model=model(keep=0.9)), None)):  # noqa: E501
        results = ratio(run, off := args(shared_prompt_forward=False, disable_dropout=False)), ratio(run, off)
        printed = capsys.readouterr().out
        assert results == (None, None) and not said and (printed.count(hint) == 1 if hint else printed == "")
    for first, then in ((args(shared_prompt_forward=False), args(use_cce=False)), (args(use_cce=False), args(shared_prompt_forward=False))):  # noqa: E501
        ratio(run := trainer(), first), ratio(run, then)
        printed, messages = capsys.readouterr().out, [str(w.message) for w in said]
        said.clear()
        assert printed.startswith("Unsloth: shared_prompt_forward=True would run") and len(messages) == 1

    class Opaque:
        def __getattr__(self, name):
            raise RuntimeError(name)
    result = ratio(trainer(model=Opaque()), args(shared_prompt_forward=False))
    assert result is None and capsys.readouterr().out == "" and not said
    with pytest.raises(RuntimeError):
        ratio(trainer(model=Opaque()), args())
    run = trainer(is_main_process=False)  # every rank warns a refusal; only the main one prints the hint
    results = ratio(run, args(shared_prompt_forward=False)), ratio(run, args(use_cce=False))
    printed, messages = capsys.readouterr().out, [str(w.message) for w in said]
    assert results == (None, None) and printed == "" and len(messages) == 1 and "since use_cce=False" in messages[0]
    monkeypatch.setattr(mlx_utils, "_shared_kv_slot_count", lambda model: 2)
    assert "own slots" in p.shared_prompt_problem(vlm("gemma4"), 512)


def test_a_vision_pair_plan_keeps_every_image_in_its_shared_prompt(monkeypatch, said):
    from unsloth_zoo.mlx import preference as p
    monkeypatch.setattr(p, "_vision_batch", lambda *args, **options: (*args, options))
    row = lambda at=3, part=70: p.VisionPreferenceRow(ids := tuple(9 if i == at else 10 + i for i in range(70)), (1, 2), ids, (3, 4), images=("cat",), chosen_prompt_arrays=(("mm", ids),), rejected_prompt_arrays=(("mm", ids[:part] + (0,) * (70 - part)),))  # noqa: E501, E731
    plan = lambda config={"image_token_id": 9}, **kw: p.FiniteVisionPreferenceBatchPlan([row(**kw)], [(0,)], normalizers=[(1, 1, 1)], cycle_length=1, max_seq_length=96, pad_id=0, shared_prompt_ratio=1.0, processor=None, model_config=config)  # noqa: E501, E731
    assert [plan(**kw).shared_prompt_length(0) for kw in ({}, {"at": 66}, {"part": 5}, {"config": {}})] == [64, 0, 0, 0]
    assert [str(w.message).partition(", since ")[2] for w in said] == ["an image's tokens reach past the shared prompt.", "a pair's chosen and rejected prompts carry different image inputs within the shared prompt.", "the model config names no image tokens to place inside the shared prompt."]  # noqa: E501
    assert not isinstance((batch := plan().materialize(0))[0], tuple) and batch[-1][4].shape == (1, 64) and len(batch[-1][3][0]) == 1  # noqa: E501
    pairs = lambda second: p.FiniteVisionPreferenceBatchPlan([row(), second], [(0, 1)], normalizers=[(1, 2, 1)], cycle_length=1, max_seq_length=96, pad_id=0, shared_prompt_ratio=1.0, processor=None, model_config={"image_token_id": 9})  # noqa: E501, E731
    late = tuple(9 if i in (3, 66) else 10 + i for i in range(70))
    assert pairs(p.VisionPreferenceRow(row().chosen_prompt_ids, (1, 2), late, (3, 4), images=("cat",), chosen_prompt_arrays=(("mm", row().chosen_prompt_ids),), rejected_prompt_arrays=(("mm", late),))).shared_prompt_length(0) == 0  # noqa: E501
    surveyed = []
    monkeypatch.setattr(p.FiniteVisionPreferenceBatchPlan, "_survey", lambda self, inputs: surveyed.append(inputs[4].shape) or (("family",), False, set()))  # noqa: E501
    (both := pairs(row())).ensure_descriptors()
    assert surveyed == [(2, 64)] and both.materialize(0)[-1][4].shape == (2, 64)
    both._shape_plan = types.SimpleNamespace(allows=lambda *_: True, endpoint_for=lambda family, width: width)
    both.set_reference_logps([[0.0, 0.0]] * 2)
    assert both.materialize(0, phase="train")[-1][-1].get("same_pixels") and surveyed == [(2, 64)] * 2


def test_pairs_assigned_to_the_trainer_later_are_the_ones_that_train(tmp_path):
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer
    args = MLXDPOConfig(reference_free=True, max_steps=1, per_device_train_batch_size=1, output_dir=str(tmp_path))
    trainer = MLXDPOTrainer(_tiny_model(), Tokenizer(), rows(3), args=args)
    trainer.train_dataset = rows(2)
    assert len(trainer._prepare_data(False)[0].rows) == 2


def test_the_trainer_hands_its_shared_prompt_ratio_to_every_pair_plan(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import trainer as trainer_module
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer, MLXTrainer
    ratios, make = [], trainer_module.create_preference_batch_plan
    monkeypatch.setattr(MLXTrainer, "_shared_prompt_ratio", lambda self, args: 1.25)
    monkeypatch.setattr(trainer_module, "create_preference_batch_plan", lambda *a, **kw: ratios.append((kw["shared_prompt_ratio"], kw["shared_prompt_notices"])) or make(*a, **kw))  # noqa: E501
    _run_generation_trainer(run := MLXDPOTrainer(_tiny_model(tail=True), Tokenizer(), rows(3), eval_dataset=rows(2), args=MLXDPOConfig(**_generation_common(tmp_path, generate_during_eval=False))), monkeypatch, [])  # noqa: E501
    assert [ratio for ratio, _ in ratios] == [1.25, 1.25] and all(notices is run._shared_prompt_notices for _, notices in ratios)  # noqa: E501


def test_a_reference_adapter_without_a_scale_scores_at_one(tmp_path):
    import json
    import mlx.core as mx
    from unsloth_zoo.mlx.preference import build_reference_policy

    model = _tiny_model(lora=True)
    model.q_proj.scale = 2.0
    mx.save_safetensors(str(tmp_path / "adapters.safetensors"), {
        "q_proj.lora_a": mx.array([[3.0]]), "q_proj.lora_b": mx.array([[4.0]]),
    })
    for config in (None, {"fine_tune_type": "lora", "lora_parameters": {"rank": 1}}):
        if config is not None:
            (tmp_path / "adapter_config.json").write_text(json.dumps(config))
        policy, _ = build_reference_policy(
            model, reference_free=False, resume_provenance=None,
            ref_adapter_name=str(tmp_path),
        )
        assert [scale for _, scale in policy.scales] == [1.0]
        with policy.activate(model):
            assert model.q_proj.scale == 1.0
            assert model.q_proj.lora_b.tolist() == [[4.0]]
        assert model.q_proj.scale == 2.0


def test_preference_trainers_forward_shared_constructor_state():
    import mlx.nn as nn
    from unsloth_zoo.mlx.trainer import (
        MLXDPOConfig, MLXDPOTrainer, MLXORPOConfig, MLXORPOTrainer,
    )

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self._config = {"model_type": "tiny"}

    def formatter(row):
        return row
    processor = object()
    for trainer_class, config in (
        (MLXORPOTrainer, MLXORPOConfig()),
        (MLXDPOTrainer, MLXDPOConfig(reference_free=True)),
    ):
        original = config.to_dict()
        trainer = trainer_class(
            Model(), Tokenizer(), rows(1), args=config,
            formatting_func=formatter, processor=processor,
            max_seq_length=96,
        )
        assert trainer.args is not config
        assert config.to_dict() == original
        assert trainer.args.beta == config.beta
        assert trainer.args.max_seq_length == 96
        assert config.max_seq_length == original["max_seq_length"] == 2048
        assert trainer.formatting_func is formatter
        assert trainer.processor is processor


@pytest.mark.parametrize("objective", ["orpo", "dpo"])
def test_preference_trainer_runs_through_shared_training_loop(
    objective, monkeypatch, tmp_path,
):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map
    from unsloth_zoo.mlx.trainer import (
        MLXDPOConfig, MLXDPOTrainer, MLXORPOConfig, MLXORPOTrainer,
    )

    def value_and_grad_with_aux(model, fn):
        def wrapped(*args):
            return fn(*args), tree_map(mx.zeros_like, model.trainable_parameters())
        return wrapped

    monkeypatch.setattr(nn, "value_and_grad", value_and_grad_with_aux)
    common = dict(
        max_steps=1,
        gradient_accumulation_steps=2,
        per_device_train_batch_size=2,
        compile=True,
        gradient_checkpointing=False,
        cast_norm_output_to_input_dtype=False,
        disable_memory_limits=True,
        max_grad_norm=0.0,
        max_grad_leaf_norm=0.0,
        logging_steps=1,
        output_dir=str(tmp_path),
    )
    if objective == "orpo":
        trainer = MLXORPOTrainer(
            _tiny_model(), Tokenizer(), rows(3), args=MLXORPOConfig(**common),
        )
    else:
        trainer = MLXDPOTrainer(
            _tiny_model(), Tokenizer(), rows(3),
            args=MLXDPOConfig(reference_free=True, **common),
        )
    trainer._build_optimizer = lambda _steps: types.SimpleNamespace(
        learning_rate=mx.array(1e-5), state={}, update=lambda _model, _grad: None,
    )
    trainer.save_model = lambda *_args, **_kwargs: None
    result = trainer.train()
    assert result["train_steps"] == 1
    assert result["trained_tokens"] > 0


def _window_mean(model, plan, indices, metric="logps/chosen"):
    from unsloth_zoo.mlx import preference

    loss_fn = preference.make_dpo_loss_fn(preference.resolve_preference_objective(
        "dpo", beta=0.1, reference_free=True))
    at = preference.PREFERENCE_EVAL_METRICS["dpo"].index(metric)
    scored = [loss_fn(model, *plan[index])[2] for index in indices]
    return (sum(float(stats[at]) for stats in scored)
            / sum(float(stats[-1]) for stats in scored))


class _StopMidWindow:
    """on_substep_end fires off the accumulation boundary, so call two is mid-window."""

    def __init__(self):
        self.substeps = 0

    def on_substep_end(self, args, state, control, **kwargs):
        self.substeps += 1
        if self.substeps == 2:
            control.should_epoch_stop = True
        return control


@pytest.mark.parametrize("logging_steps,steps,epochs,stop,windows", [
    (1, 2, 1, False, ((0, 1), (2, 3))),
    (2, 2, 1, False, ((0, 1, 2, 3),)),
    (1, 3, 2, True, ((0, 1), (0, 1), (2, 3))),
])
def test_a_logged_window_holds_its_own_metrics_and_nothing_earlier(
    logging_steps, steps, epochs, stop, windows, monkeypatch, tmp_path,
):
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    model = _tiny_model()
    trainer = MLXDPOTrainer(model, Tokenizer(), rows(6), args=MLXDPOConfig(
        **_generation_common(
            tmp_path, reference_free=True, beta=0.1, max_steps=steps,
            num_train_epochs=epochs, per_device_train_batch_size=1,
            logging_steps=logging_steps, generate_during_eval=False,
            eval_steps=0, preserve_dataset_order=True)),
        callbacks=[_StopMidWindow()] if stop else [])
    plan, _ = trainer._prepare_data(False)
    _run_generation_trainer(trainer, monkeypatch, [])

    # The stubbed optimizer never moves the weights, so the plan rescores equal.
    logged = [entry["logps/chosen"] for entry in trainer.state.log_history
              if "logps/chosen" in entry]
    assert len(logged) == len(windows)
    for value, window in zip(logged, windows):
        assert value == pytest.approx(_window_mean(model, plan, window), rel=1e-5)
    if stop:
        assert logged[1] != pytest.approx(
            _window_mean(model, plan, (2, 0, 1)), rel=1e-9)


def test_referenced_dpo_freezes_accidental_norm_before_reference_validation(
    monkeypatch, tmp_path,
):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    class Adapter:
        def __init__(self):
            self.lora_a = mx.array([[1.0]])
            self.lora_b = mx.array([[0.0]])
            self.scale = 1.0

    class Norm:
        def __init__(self):
            self.weight = mx.array([1.0])
            self.frozen = False

        def freeze(self, keys=None, recurse=False):
            assert keys == ["weight"] and recurse is False
            self.frozen = True

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(64, 4)
            self.proj = nn.Linear(4, 64, bias=False)
            self.adapter = Adapter()
            self.norm = Norm()
            self._config = {"model_type": "tiny"}

        def __call__(self, tokens):
            return self.proj(self.embed(tokens))

        def train(self, mode=True):
            return self

        @property
        def state(self):
            return []

        def parameters(self):
            return {
                "q_proj": {
                    "lora_a": self.adapter.lora_a,
                    "lora_b": self.adapter.lora_b,
                },
                "norm": {"weight": self.norm.weight},
            }

        def trainable_parameters(self):
            parameters = self.parameters()
            if self.norm.frozen:
                parameters.pop("norm")
            return parameters

        def named_modules(self):
            return [("", self), ("q_proj", self.adapter), ("norm", self.norm)]

    def value_and_grad_with_aux(model, fn):
        def wrapped(*args):
            return fn(*args), tree_map(mx.zeros_like, model.trainable_parameters())
        return wrapped

    monkeypatch.setattr(nn, "value_and_grad", value_and_grad_with_aux)
    model = Model()
    trainer = MLXDPOTrainer(
        model,
        Tokenizer(),
        rows(2),
        args=MLXDPOConfig(
            max_steps=1,
            gradient_accumulation_steps=1,
            per_device_train_batch_size=1,
            compile=True,
            gradient_checkpointing=False,
            cast_norm_output_to_input_dtype=False,
            disable_memory_limits=True,
            max_grad_norm=0.0,
            max_grad_leaf_norm=0.0,
            logging_steps=1,
            output_dir=str(tmp_path),
        ),
    )
    trainer._build_optimizer = lambda _steps: types.SimpleNamespace(
        learning_rate=mx.array(1e-5), state={}, update=lambda _model, _grad: None,
    )
    trainer.save_model = lambda *_args, **_kwargs: None

    result = trainer.train()

    assert model.norm.frozen is True
    assert result["train_steps"] == 1


def test_final_loss_averages_logical_updates_with_ragged_epoch_tail(
    monkeypatch, tmp_path,
):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map
    from unsloth_zoo.mlx.preference import (
        make_orpo_loss_fn, resolve_preference_objective)
    from unsloth_zoo.mlx.trainer import MLXORPOConfig, MLXORPOTrainer

    def value_and_grad_with_aux(model, fn):
        def wrapped(*args):
            return fn(*args), tree_map(mx.zeros_like, model.trainable_parameters())
        return wrapped

    monkeypatch.setattr(nn, "value_and_grad", value_and_grad_with_aux)
    config = MLXORPOConfig(
        max_steps=2, gradient_accumulation_steps=2,
        per_device_train_batch_size=2, dataset_order="sequential",
        compile=False, gradient_checkpointing=False,
        cast_norm_output_to_input_dtype=False, disable_memory_limits=True,
        max_grad_norm=0.0, max_grad_leaf_norm=0.0, logging_steps=10,
        output_dir=str(tmp_path),
    )
    model = _tiny_model()
    trainer = MLXORPOTrainer(model, Tokenizer(), rows(5), args=config)
    plan, _ = trainer._prepare_data(False)
    objective = make_orpo_loss_fn(
        resolve_preference_objective("orpo", beta=config.beta))
    values = [float(objective(model, *plan[index])[0]) for index in range(3)]
    expected = ((values[0] + values[1]) / 2 + values[2]) / 2
    trainer._build_optimizer = lambda _steps: types.SimpleNamespace(
        learning_rate=mx.array(1e-5), state={}, update=lambda _model, _grad: None,
    )
    trainer.save_model = lambda *_args, **_kwargs: None
    result = trainer.train()
    assert result["train_steps"] == 2
    assert result["train_loss"] == pytest.approx(expected, rel=1e-6)


def test_trainer_applies_preference_formatter_once_per_row():
    import mlx.nn as nn
    from unsloth_zoo.mlx.trainer import MLXORPOConfig, MLXORPOTrainer

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self._config = {"model_type": "tiny"}

    calls = []

    def formatter(row):
        calls.append(row["id"])
        return {
            "prompt": row["prompt"],
            "chosen": row["chosen"],
            "rejected": row["rejected"],
        }

    dataset = [dict(row, id=index) for index, row in enumerate(rows(3))]
    trainer = MLXORPOTrainer(
        _tiny_model(), Tokenizer(), dataset, formatting_func=formatter,
        args=MLXORPOConfig(max_steps=1, gradient_accumulation_steps=1),
    )
    trainer._prepare_data(False)
    assert calls == [0, 1, 2]


@pytest.mark.parametrize("sync", [True, False, "reference_free"])
def test_the_trainer_syncs_the_reference_on_its_cadence(tmp_path, monkeypatch, sync):
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    trainer = MLXDPOTrainer(
        _tiny_model(tail=True), Tokenizer(), rows(3), eval_dataset=rows(2),
        args=MLXDPOConfig(**_generation_common(
            tmp_path, max_steps=4, eval_steps=4, sync_ref_model=bool(sync),
            ref_model_sync_steps=2, ref_model_mixup_alpha=0.25,
            reference_free=sync == "reference_free",
        )),
    )
    synced = []
    build = trainer._build_reference

    def capture(*args, **kwargs):
        policy, provenance = build(*args, **kwargs)
        if policy is not None:
            policy.sync = lambda model, alpha: synced.append(
                (trainer._global_step, alpha, model is trainer.model))
        return policy, provenance

    trainer._build_reference = capture
    _run_generation_trainer(trainer, monkeypatch, [])
    assert synced == ([(2, 0.25, True), (4, 0.25, True)] if sync is True else [])
    if sync == "reference_free":
        assert trainer._preference_reference_provenance == {"kind": "reference_free"}
        return
    for bad, match in (
        ({"ref_model_sync_steps": 0}, "ref_model_sync_steps must be at least 1"),
        ({"ref_model_mixup_alpha": 1.5}, r"ref_model_mixup_alpha must be in \[0, 1\]"),
    ):
        trainer = MLXDPOTrainer(
            _tiny_model(tail=True), Tokenizer(), rows(3), eval_dataset=rows(2),
            args=MLXDPOConfig(**_generation_common(
                tmp_path, sync_ref_model=True, **bad)),
        )
        with pytest.raises(ValueError, match=match):
            _run_generation_trainer(trainer, monkeypatch, [])


def _owned_scorers(monkeypatch, value=lambda model: 0.0):
    import mlx.core as mx
    from unsloth_zoo.mlx import preference

    def make(model, temperature=1.0):
        def score(_model, batch, supervised, indices=None, *, differentiated=True, **_):
            make.calls.append((model, differentiated))
            ce = supervised.astype(mx.float32) * (value(model) * temperature)
            return ce, ce * 0.0
        score.owner, score.vocab, score.compaction = model, 64, False
        return score

    make.calls = []
    monkeypatch.setattr(preference, "_make_preference_cce_scorer", make)
    return make


def test_the_trainer_precomputes_a_reference_model_through_its_own_scorer(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import trainer as trainer_module
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    _owned_scorers(monkeypatch)
    owners, precompute = [], trainer_module.precompute_reference_logps
    monkeypatch.setattr(trainer_module, "precompute_reference_logps", lambda plan, model, policy, **kwargs: (
        owners.append(kwargs["scorer"].owner), precompute(plan, model, policy, **kwargs))[1])
    reference = _tiny_model(tail=True)
    trainer = MLXDPOTrainer(
        _tiny_model(tail=True), Tokenizer(), rows(3), eval_dataset=rows(2), ref_model=reference,
        args=MLXDPOConfig(**_generation_common(
            tmp_path, precompute_ref_log_probs=True, generate_during_eval=False, force_use_ref_model=True)))
    _run_generation_trainer(trainer, monkeypatch, [])
    assert owners == [reference, reference]


def test_grpo_scores_a_reference_model_through_its_own_scorer(monkeypatch):
    import mlx.core as mx
    from unsloth_zoo.mlx import grpo, preference

    policy, reference = TinyModel(), TinyModel()
    make = _owned_scorers(monkeypatch, lambda model: 1.0 if model is reference else 2.0)
    plan = grpo.create_grpo_eval_plan(
        [{"prompt": "a"}], Tokenizer(), num_generations=2, batch_size=2, max_seq_length=16,
        sampling=grpo.GRPOSampling(max_tokens=3), with_reference=True, score_temperature=0.5,
    )
    held = preference.ReferencePolicy(model=reference)
    plan.bind(policy, [], trainer_state=None, reference_policy=held, scorer=make(policy, temperature=0.5))
    tokens, lengths = mx.array([[1, 2, 3]]), mx.array([[1, 3]])
    assert plan._logps(policy, tokens, lengths).tolist() == [[-1.0, -1.0]]
    assert held.forward(policy, tokens, lengths, response_scorer=plan._reference_logps).tolist() == [[-0.5, -0.5]]
    # Neither pass is differentiated, so neither takes the training kernel.
    assert make.calls == [(policy, False), (reference, False)]


@pytest.mark.parametrize("kind", ["dpo", "kto", "grpo"])
def test_a_reference_model_scores_live_through_its_own_scorer(tmp_path, monkeypatch, kind):
    from unsloth_zoo.mlx import trainer as trainer_module
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer, MLXGRPOTrainer, MLXKTOConfig, MLXKTOTrainer

    make, evaluated = _owned_scorers(monkeypatch), []
    build = trainer_module.make_preference_eval_fn

    def watched(*args, **kwargs):
        fn = build(*args, **kwargs)

        def eval_fn(*inner, **options):
            start = len(make.calls)
            out = fn(*inner, **options)
            evaluated.extend(make.calls[start:])
            return out
        eval_fn.__dict__.update(fn.__dict__)
        return eval_fn
    monkeypatch.setattr(trainer_module, "make_preference_eval_fn", watched)
    policy, reference = _tiny_model(tail=True), _tiny_model(tail=True)
    common = dict(compile=False, generate_during_eval=False)
    if kind == "grpo":
        monkeypatch.setattr("unsloth_zoo.mlx.grpo._make_preference_cce_scorer", make)
        trainer = MLXGRPOTrainer(policy, DecodingTokenizer(), _grpo_rows(), args=_grpo_config(
            tmp_path, compile=False, beta=0.04, use_cce=True), reward_funcs=lambda completions, **_: [0.0] * len(completions))
        trainer.ref_model = reference  # GRPO reads it as an attribute; TRL's GRPOTrainer takes no ref_model
    elif kind == "dpo":
        trainer = MLXDPOTrainer(policy, Tokenizer(), rows(3), eval_dataset=rows(2), ref_model=reference,
                                args=MLXDPOConfig(**_generation_common(tmp_path, force_use_ref_model=True, **common)))
    else:
        trainer = MLXKTOTrainer(policy, Tokenizer(), kto_rows(4), eval_dataset=kto_rows(4), ref_model=reference,
                                args=MLXKTOConfig(**_generation_common(tmp_path, **common)))
    _run_generation_trainer(trainer, monkeypatch, [])
    # GRPO scores its reference only in the rollout.
    scored = make.calls if kind == "grpo" else evaluated
    assert (reference, False) in scored and all(owner is reference for owner, _ in scored if owner is not policy)


@pytest.mark.parametrize("sampling", [False, True])
def test_the_trainer_precomputes_the_reference_once_per_split(
    tmp_path, monkeypatch, sampling,
):
    from unsloth_zoo.mlx import trainer as trainer_module
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer
    from unsloth_zoo.mlx.utils import mlx_training_patches_active

    trainer = MLXDPOTrainer(
        _tiny_model(tail=True), Tokenizer(), rows(5),
        eval_dataset={"a": rows(2), "b": rows(3)},
        args=MLXDPOConfig(**_generation_common(
            tmp_path, max_steps=2, eval_steps=2, precompute_ref_log_probs=True,
            precompute_ref_batch_size=2 if sampling else None,
            generate_during_eval=sampling, per_device_eval_batch_size=3,
        )),
    )
    forwards, tables, built = [], [], []
    build = trainer._build_reference

    def capture(*args, **kwargs):
        policy, provenance = build(*args, **kwargs)
        if policy is not None:
            forward = policy.forward

            def counting(model, batch, lengths):
                forwards.append((trainer._global_step, batch.shape[0] // 2))
                return forward(model, batch, lengths)

            policy.forward = counting
            built.append(policy)
        return policy, provenance

    precompute = trainer_module.precompute_reference_logps

    def recording(plan, model, policy, *, batch_size, **kwargs):
        tables.append((
            len(plan.rows), batch_size, mlx_training_patches_active(), model.training,
        ))
        return precompute(plan, model, policy, batch_size=batch_size, **kwargs)

    trainer._build_reference = capture
    monkeypatch.setattr(trainer_module, "precompute_reference_logps", recording)
    _run_generation_trainer(trainer, monkeypatch, [])
    assert trainer._global_step == 2
    chunk = 2 if sampling else 3
    assert tables == [(5, 2, True, True), (2, chunk, False, False), (3, chunk, False, False)]
    assert forwards == [(0, 2), (0, 2), (0, 1)] + [
        (2, n) for n in [2] + ([2, 1] if sampling else [3])]
    assert built[0].released is not sampling
    if sampling:
        assert trainer.last_generation_samples[0]["reference"]
    else:
        assert built[0].values == [] and built[0].targets == ()
    for bad, match in (
        ({"sync_ref_model": True}, "Use one of the two"),
        ({"precompute_ref_batch_size": 0}, "precompute_ref_batch_size must be"),
    ):
        trainer = MLXDPOTrainer(
            _tiny_model(tail=True), Tokenizer(), rows(3), eval_dataset=rows(2),
            args=MLXDPOConfig(**_generation_common(
                tmp_path, precompute_ref_log_probs=True, **bad)),
        )
        with pytest.raises(ValueError, match=match):
            _run_generation_trainer(trainer, monkeypatch, [])


@pytest.mark.parametrize("kind,provenance,message", [
    ("dpo", {"kind": "reference_free"}, "provenance does not match"),
    ("orpo", {"kind": "cpo_no_reference"}, "ORPO: checkpoint objective does not match"),
    ("cpo", {"kind": "orpo_no_reference"}, "CPO: checkpoint objective does not match"),
])
def test_a_mismatched_resume_rejects_before_adapter_hydration(
    tmp_path, kind, provenance, message,
):
    import json
    import mlx.core as mx
    import mlx.nn as nn
    from unsloth_zoo.mlx import trainer as trainer_module

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_a = mx.array([[1.0]])
            self.lora_b = mx.array([[0.0]])
            self.scale = 1.0

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = Adapter()
            self._config = {"model_type": "tiny"}
            self._hf_repo = "base/repo"
            self._unsloth_base_revision = "main"
            self._unsloth_base_commit_hash = "abc123"
            self.loaded = False

        def named_modules(self):
            return [("", self), ("q_proj", self.adapter)]

        def parameters(self):
            return {
                "q_proj": {
                    "lora_a": self.adapter.lora_a,
                    "lora_b": self.adapter.lora_b,
                }
            }

        trainable_parameters = parameters

        def load_weights(self, *_args, **_kwargs):
            self.loaded = True
            self.adapter.lora_b = mx.array([[9.0]])

    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "adapters.safetensors").touch()
    (checkpoint / "optimizer_state.safetensors").touch()
    (checkpoint / "trainer_state.json").write_text(json.dumps({
        "global_step": 1,
        "preference_reference": provenance,
    }))
    model = Model()
    trainer = getattr(trainer_module, f"MLX{kind.upper()}Trainer")(
        model, Tokenizer(), rows(1),
        args=getattr(trainer_module, f"MLX{kind.upper()}Config")(
            max_steps=2, compile=False, gradient_checkpointing=False,
            cast_norm_output_to_input_dtype=False, disable_memory_limits=True,
            output_dir=str(tmp_path / "output"),
        ),
    )
    trainer._build_optimizer = lambda _steps: types.SimpleNamespace(
        learning_rate=mx.array(1e-5), state={}, update=lambda *_args: None,
    )
    with pytest.raises(ValueError, match=message):
        trainer.train(resume_from_checkpoint=str(checkpoint))
    assert model.loaded is False
    assert model.adapter.lora_b.tolist() == [[0.0]]


def _tiny_model(lora=False, tail=False):
    import mlx.core as mx
    import mlx.nn as nn

    class Adapter:
        def __init__(self):
            self.lora_a = mx.array([[1.0]])
            self.lora_b = mx.array([[0.0]])
            self.scale = 1.0

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(64, 4)
            self.proj = nn.Linear(4, 64, bias=False)
            self._config = {"model_type": "tiny"}
            if lora:
                self.q_proj = Adapter()
            if tail:
                self.tail = mx.array([1.0])

        def __call__(self, tokens):
            return self.proj(self.embed(tokens))

        training = True

        def train(self, mode=True):
            self.training = mode
            return self

        def eval(self):
            self.training = False

        @property
        def state(self):
            return []

        if lora:
            def named_modules(self):
                return [("", self), ("q_proj", self.q_proj)]

        if lora or tail:
            def parameters(self):
                values = {"q_proj": {
                    "lora_a": self.q_proj.lora_a, "lora_b": self.q_proj.lora_b,
                }} if lora else nn.Module.parameters(self)
                if tail:
                    values["tail"] = self.tail
                return values

            def trainable_parameters(self):
                return self.parameters()

    return Model()


def _generation_common(tmp_path, **overrides):
    common = dict(
        max_steps=1, gradient_accumulation_steps=2, per_device_train_batch_size=2,
        compile=True, gradient_checkpointing=False, disable_memory_limits=True,
        cast_norm_output_to_input_dtype=False,
        max_grad_norm=0.0, max_grad_leaf_norm=0.0, logging_steps=1,
        output_dir=str(tmp_path), max_seq_length=64, generate_during_eval=True,
        num_generation_prompts=2, generation_max_tokens=8, eval_steps=1,
        generation_temperature=0.25,
    )
    common.update(overrides)
    return common


def _run_generation_trainer(
    trainer, monkeypatch, calls, generate_batch=None, probe=None,
):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map
    from unsloth_zoo.mlx import generate as generate_module
    from unsloth_zoo.mlx.utils import iter_mlx_lora_modules

    def fake_generate_batch(model, tokenizer, requests, *, defaults=None):
        call = len(calls) + 1
        calls.append({
            "requests": list(requests),
            "defaults": defaults,
            "model": model,
            "scales": [module.scale for _, module in iter_mlx_lora_modules(model)],
        })
        if probe is not None:
            probe(model)
        # Distinct per call and per row, so a mis-mapped sample reads wrong.
        return [
            types.SimpleNamespace(
                token_ids=[1, 2], text=f"c{call}r{index}", logprobs=[0.0, 0.0],
                finish_reason="length", stop_match=None,
            )
            for index, _ in enumerate(requests)
        ]

    monkeypatch.setattr(
        generate_module, "generate_batch", generate_batch or fake_generate_batch,
    )

    def value_and_grad_with_aux(model, fn):
        def wrapped(*args):
            return fn(*args), tree_map(mx.zeros_like, model.trainable_parameters())
        return wrapped

    monkeypatch.setattr(nn, "value_and_grad", value_and_grad_with_aux)
    trainer._build_optimizer = lambda _steps: types.SimpleNamespace(
        learning_rate=mx.array(1e-5), state={}, update=lambda _model, _grad: None,
    )
    trainer.save_model = lambda *_args, **_kwargs: None
    return trainer.train()


@pytest.mark.parametrize("config_cls_name", [
    "MLXDPOConfig", "MLXORPOConfig", "MLXKTOConfig", "MLXCPOConfig"])
def test_a_preference_field_a_dump_predates_still_reads_as_a_wholesale_copy(
        config_cls_name):
    """An unregistered appended field flips the copy detection, losing warmup_ratio."""
    import dataclasses
    from unsloth_zoo.mlx import trainer as trainer_module

    config_cls = getattr(trainer_module, config_cls_name)
    fields = dataclasses.fields(config_cls)
    shared = {f.name for f in dataclasses.fields(trainer_module.MLXTrainingConfig)}
    baseline = config_cls()
    appended = [f.name for f in fields if f.name not in shared]
    assert appended
    for dropped in appended:
        config = config_cls(warmup_ratio=0.25, **{
            f.name: getattr(baseline, f.name)
            for f in fields if f.name not in (dropped, "warmup_ratio")})
        assert config._unsloth_mlx_warmup_steps_explicit is False, dropped
        assert config.warmup_ratio == 0.25, dropped


def test_callback_requested_eval_samples_without_a_step_cadence(
    tmp_path, monkeypatch,
):
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    trainer = MLXDPOTrainer(
        _tiny_model(), Tokenizer(), rows(3), eval_dataset=rows(2),
        args=MLXDPOConfig(
            **_generation_common(tmp_path, reference_free=True, eval_steps=0)
        ),
    )

    class RequestEval:
        def on_step_end(self, args, state, control, **kwargs):
            control.should_evaluate = True

    assert trainer.last_generation_samples == [], "readable before the first eval"
    trainer.add_callback(RequestEval())
    calls = []
    _run_generation_trainer(trainer, monkeypatch, calls)
    assert len(calls) == 1


@pytest.mark.parametrize("overrides,with_eval,error,message", [
    ({}, False, ValueError, "needs an eval_dataset"),
    ({"generation_max_tokens": 64}, True, ValueError,
     "smaller than max_seq_length"),
    ({"num_generation_prompts": 0}, True, ValueError,
     "num_generation_prompts must be at least 1"),
    ({"generation_max_tokens": 0}, True, ValueError,
     "generation_max_tokens is invalid"),
    ({"generation_max_tokens": 8.5}, True, TypeError,
     "generation_max_tokens is invalid"),
    ({"generation_temperature": -1.0}, True, ValueError,
     "generation_temperature is invalid"),
])
def test_generate_during_eval_rejects_a_configuration_it_cannot_honour(
    tmp_path, overrides, with_eval, error, message,
):
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    trainer = MLXDPOTrainer(
        _tiny_model(), Tokenizer(), rows(3),
        eval_dataset=rows(2) if with_eval else None,
        args=MLXDPOConfig(**_generation_common(
            tmp_path, reference_free=True, **overrides)),
    )
    with pytest.raises(error, match=message):
        trainer._prepare_data(False)


def test_generation_prompt_is_the_standalone_encoding_not_the_training_boundary():
    """Only ORPO merges the seam, since DPO tokenizes completions apart from the prompt."""
    from unsloth_zoo.mlx.preference import (
        encode_generation_prompt, tokenize_preference_row,
    )

    tokenizer = MappingTokenizer({"ab": [1, 2], "abc": [1, 3, 4], "abd": [1, 5, 6]})
    row = {"prompt": "ab", "chosen": "c", "rejected": "d"}
    trained = tokenize_preference_row(
        tokenizer, row, length_policy=resolved("orpo", max_seq_length=16),
    )
    assert trained.chosen_prompt_ids == (1,)

    _text, prompt_ids = encode_generation_prompt(
        tokenizer, row, max_seq_length=16, max_new_tokens=4,
    )
    assert prompt_ids == (1, 2)


def test_generation_prompt_reserves_room_for_the_sample():
    from unsloth_zoo.mlx.preference import encode_generation_prompt

    tokenizer = MappingTokenizer({"p": [1, 2, 3, 4, 5, 6, 7, 8]})
    row = {"prompt": "p", "chosen": "", "rejected": ""}
    _text, prompt_ids = encode_generation_prompt(
        tokenizer, row, max_seq_length=10, max_new_tokens=6,
    )
    assert prompt_ids == (5, 6, 7, 8)


def test_referenced_dpo_samples_the_reference_with_scales_zeroed(
    tmp_path, monkeypatch,
):
    import mlx.core as mx
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer
    from unsloth_zoo.mlx.utils import iter_mlx_lora_modules

    model = _tiny_model(lora=True, tail=True)
    trainer = MLXDPOTrainer(
        model, Tokenizer(), rows(3), eval_dataset=rows(2),
        args=MLXDPOConfig(**_generation_common(tmp_path)),
    )
    calls = []
    tails = []

    def probe(model):
        tails.append(model.tail.tolist())
        model.tail = mx.array([9.0])

    _run_generation_trainer(trainer, monkeypatch, calls, probe=probe)

    assert len(calls) == 2, "policy and reference"
    assert all(scale != 0.0 for scale in calls[0]["scales"])
    assert all(scale == 0.0 for scale in calls[1]["scales"])
    assert tails == [[1.0], [1.0]], "the reference decodes at the starting value"
    assert model.tail.tolist() == [9.0], "the replaced tensor stays replaced"
    assert all(
        module.scale != 0.0 for _, module in iter_mlx_lora_modules(model)
    ), "scales restored after sampling"
    samples = trainer.last_generation_samples
    assert [row["policy"] for row in samples] == ["c1r0", "c1r1"]
    assert [row["reference"] for row in samples] == ["c2r0", "c2r1"], (
        "each row reports its own reference, from the reference call"
    )
    # The reference must decode under the budget the prompt was truncated for.
    for call in calls:
        assert call["defaults"].max_tokens == 8
        assert call["defaults"].sampling.temperature == 0.25


@pytest.mark.parametrize("objective", ["orpo", "dpo"])
def test_unreferenced_objectives_sample_the_policy_only(
    tmp_path, monkeypatch, objective,
):
    from unsloth_zoo.mlx.trainer import (
        MLXDPOConfig, MLXDPOTrainer, MLXORPOConfig, MLXORPOTrainer,
    )

    common = _generation_common(tmp_path, generation_max_tokens=56)
    if objective == "orpo":
        cls, args = MLXORPOTrainer, MLXORPOConfig(**common)
    else:
        cls, args = MLXDPOTrainer, MLXDPOConfig(reference_free=True, **common)
    trainer = cls(
        _tiny_model(lora=True), Tokenizer(), rows(3), eval_dataset=rows(2),
        args=args,
    )
    calls = []
    _run_generation_trainer(trainer, monkeypatch, calls)
    assert len(calls) == 1
    assert trainer.last_generation_samples[0]["reference"] is None

    from unsloth_zoo.mlx.preference import encode_generation_prompt
    samples = trainer.last_generation_samples
    for index, row in enumerate(rows(2)):
        request = calls[0]["requests"][index]
        text, expected = encode_generation_prompt(
            Tokenizer(), row, max_seq_length=64, max_new_tokens=56,
        )
        # Token ids, not text: the engine adds no special tokens, so text would drop what training adds.
        assert request.prompt is None
        assert tuple(request.prompt_token_ids) == expected
        assert len(request.prompt_token_ids) == 64 - 56
        assert samples[index]["prompt"] == text
    assert calls[0]["defaults"].max_tokens == 56
    assert calls[0]["defaults"].sampling.temperature == 0.25


def test_generation_samples_every_split_of_a_dict_eval_dataset(
    tmp_path, monkeypatch,
):
    """Each split has more rows than num_generation_prompts, so the per-split cap applies."""
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    trainer = MLXDPOTrainer(
        _tiny_model(), Tokenizer(), rows(3),
        eval_dataset={"a": rows(3), "b": rows(3)},
        args=MLXDPOConfig(**_generation_common(tmp_path, reference_free=True)),
    )
    calls = []
    _run_generation_trainer(trainer, monkeypatch, calls)
    assert len(calls) == 1
    assert len(calls[0]["requests"]) == 4, "two prompts from each split"
    assert [row["split"] for row in trainer.last_generation_samples] == [
        "a", "a", "b", "b",
    ]


@pytest.mark.parametrize("eval_steps,expected", [(0, True), (0.5, False), (2, False)])
def test_sampling_without_a_cadence_says_so(tmp_path, capsys, eval_steps, expected):
    """eval_steps is an HF interval, so a ratio in (0, 1) is a real cadence."""
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    trainer = MLXDPOTrainer(
        _tiny_model(), Tokenizer(), rows(3), eval_dataset=rows(2),
        args=MLXDPOConfig(**_generation_common(
            tmp_path, reference_free=True, eval_steps=eval_steps)),
    )
    trainer._prepare_data(False)
    said = "no evaluation cadence" in capsys.readouterr().out
    assert said is expected


def test_a_reused_trainer_does_not_report_the_previous_run_samples(
    tmp_path, monkeypatch,
):
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    trainer = MLXDPOTrainer(
        _tiny_model(), Tokenizer(), rows(3), eval_dataset=rows(2),
        args=MLXDPOConfig(**_generation_common(tmp_path, reference_free=True)),
    )
    _run_generation_trainer(trainer, monkeypatch, [])
    assert trainer.last_generation_samples

    trainer.args.eval_steps = 0
    _run_generation_trainer(trainer, monkeypatch, [])
    assert trainer.last_generation_samples == []


def test_sampling_runs_in_eval_mode_and_restores_training_mode(
    tmp_path, monkeypatch,
):
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    trainer = MLXDPOTrainer(
        _tiny_model(), Tokenizer(), rows(3), eval_dataset=rows(2),
        args=MLXDPOConfig(**_generation_common(tmp_path, reference_free=True)),
    )
    # The shim's eval() is a no-op with no `training` attribute, so assert call order, not the flag.
    order = []
    _eval, _train = trainer.model.eval, trainer.model.train
    trainer.model.eval = lambda: (order.append("eval"), _eval())[1]
    trainer.model.train = lambda: (order.append("train"), _train())[1]

    calls = []
    _run_generation_trainer(trainer, monkeypatch, calls)

    assert calls, "the sampler never ran"
    assert order[-1] == "train", f"run did not end in training mode: {order}"
    # Scoring makes one eval/train pair, the sampler a second.
    assert order.count("eval") >= 2, (
        f"sampling did not enter eval mode of its own: {order}"
    )


def test_a_failing_sampler_does_not_take_the_run_down(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import generate as generate_module
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    trainer = MLXDPOTrainer(
        _tiny_model(), Tokenizer(), rows(3), eval_dataset=rows(2),
        args=MLXDPOConfig(**_generation_common(tmp_path, reference_free=True)),
    )

    class Exploding:
        # Not generate_batch: _run_generation_trainer substitutes its own, overwriting an injected failure.
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("engine out of memory")

    monkeypatch.setattr(generate_module, "GenerationRequest", Exploding)
    result = _run_generation_trainer(trainer, monkeypatch, [])

    assert result is not None, "the run was aborted by a failed sampler"
    assert trainer._last_eval_metrics, "the evaluation was discarded"
    assert any(
        "eval_loss" in entry for entry in trainer.state.log_history
    ), "the completed evaluation never reached the log"


def test_prompt_preparation_runs_inside_the_rng_guard(tmp_path, monkeypatch):
    import random
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    held_out = [{"prompt": f"eval {index}: ", "chosen": "yes", "rejected": "no"}
                for index in range(4)]

    def training_draws(evaluating):
        drawn, calls = [], []
        random.seed(11)
        trainer = MLXDPOTrainer(
            _tiny_model(), Tokenizer(), rows(4),
            eval_dataset=held_out if evaluating else None,
            formatting_func=lambda row: (random.random(), row)[1],
            args=MLXDPOConfig(**_generation_common(
                tmp_path, reference_free=True, max_steps=2, eval_steps=1,
                generate_during_eval=evaluating)))
        # After each step, so the second lands past the first evaluation.
        trainer.add_step_callback(lambda *_a, **_k: drawn.append(random.random()))
        _run_generation_trainer(trainer, monkeypatch, calls)
        return drawn, calls

    evaluated, calls = training_draws(True)
    control, no_calls = training_draws(False)
    assert calls and not no_calls, "one run evaluated and the other did not"
    assert len(evaluated) == len(control) == 2
    assert evaluated == control, "building eval batches moved the training draws"


def test_generation_prompt_rejects_a_budget_with_no_room():
    from unsloth_zoo.mlx.preference import encode_generation_prompt

    with pytest.raises(ValueError, match="at least one"):
        encode_generation_prompt(
            MappingTokenizer({"p": [1, 2]}),
            {"prompt": "p", "chosen": "", "rejected": ""},
            max_seq_length=8, max_new_tokens=8,
        )


@pytest.mark.parametrize("objective", ["orpo", "dpo", "cpo"])
def test_evaluation_reports_the_trl_metric_set(objective, tmp_path, monkeypatch):
    """No perplexity: a preference loss is not a per-token likelihood."""
    from unsloth_zoo.mlx.preference import PREFERENCE_EVAL_METRICS
    from unsloth_zoo.mlx import trainer as trainer_module
    from unsloth_zoo.mlx.trainer import _preference_metric_values

    # A window sum over its named denominator; TRL averages per-batch means.
    batches = [[4.0, 9.0, 2.0, 3.0], [1.0, 1.0, 1.0, 1.0]]
    summed = [sum(column) for column in zip(*batches)]
    weighted = _preference_metric_values(("a", "b"), {0: 2, 1: 3}, summed)
    assert weighted == {"a": 5 / 3, "b": 10 / 4}
    assert weighted["a"] != pytest.approx((4 / 2 + 1 / 1) / 2)
    assert set(_preference_metric_values(
        ("a", "b"), {0: 2, 1: 3}, [0.0] * 4).values()) == {0.0}

    cls, config = (getattr(trainer_module, f"MLX{objective.upper()}{part}")
                   for part in ("Trainer", "Config"))
    common = _generation_common(
        tmp_path, max_steps=1, eval_steps=1, generate_during_eval=False)
    if objective == "dpo":
        common["reference_free"] = True
    trainer = cls(_tiny_model(), Tokenizer(), rows(4), eval_dataset=rows(3),
                  args=config(**common))
    _run_generation_trainer(trainer, monkeypatch, [])
    metrics = trainer._last_eval_metrics
    assert not [name for name in PREFERENCE_EVAL_METRICS[objective]
                if f"eval_{name}" not in metrics]
    assert "eval_loss" in metrics and "eval_perplexity" not in metrics
    if objective != "dpo":
        # Resume compares against exactly this, so a run must write it.
        assert trainer._preference_reference_provenance == {"kind": f"{objective}_no_reference"}
    assert any("eval_loss" in entry for entry in trainer.state.log_history)


# Config fields, then the objective fields they must arrive as.
_CARRIED_FIELDS = {
    "dpo": (dict(reference_free=True, loss_type=["sigmoid", "robust"], loss_weights=[0.25, 0.5],
                 discopop_tau=0.2, label_smoothing=0.2),
            dict(reference_free=True, loss_types=("sigmoid", "robust"), weights=(0.25, 0.5),
                 discopop_tau=0.2, label_smoothing=0.2)),
    "cpo": (dict(loss_type="simpo", label_smoothing=0.2, cpo_alpha=0.3, simpo_gamma=0.7, alpha=0.4),
            dict(loss_types=("simpo",), label_smoothing=0.2, cpo_alpha=0.3, simpo_gamma=0.7, alpha=0.4)),
}


@pytest.mark.parametrize("kind", sorted(_CARRIED_FIELDS))
@pytest.mark.parametrize("use_cce", [False, True])
def test_the_config_carries_every_objective_field_into_the_run(tmp_path,
                                                               monkeypatch, use_cce, kind):
    from unsloth_zoo.mlx import trainer as trainer_module

    captured = {}
    factory = f"make_{kind}_cce_loss_fn" if use_cce else f"make_{kind}_loss_fn"
    for name in (factory, "make_preference_eval_fn"):
        build = getattr(trainer_module, name)
        monkeypatch.setattr(trainer_module, name, (
            lambda *args, build=build, name=name, **kwargs: (
                captured.setdefault(name, args[-1]),
                build(*args, **kwargs))[1]))
    fields, expected = _CARRIED_FIELDS[kind]
    common = _generation_common(
        tmp_path, max_steps=1, eval_steps=1, generate_during_eval=False,
        use_cce=use_cce, **fields)
    trainer = getattr(trainer_module, f"MLX{kind.upper()}Trainer")(
        _tiny_model(), Tokenizer(), rows(4), eval_dataset=rows(3),
        args=getattr(trainer_module, f"MLX{kind.upper()}Config")(**common))
    _run_generation_trainer(trainer, monkeypatch, [])
    objective = captured[factory]
    assert {name: getattr(objective, name) for name in expected} == expected
    assert captured["make_preference_eval_fn"] == objective


def test_eval_loss_weights_every_pair_once_across_a_ragged_tail():
    from unsloth_zoo.mlx.preference import (
        create_preference_batch_plan, make_preference_eval_fn,
        resolve_preference_objective,
    )

    options = dict(length_policy=resolved(max_seq_length=64), num_epochs=1,
                   grad_accum=1, preserve_dataset_order=True)
    split = create_preference_batch_plan(
        rows(3), Tokenizer(), batch_size=2, **options)
    whole = create_preference_batch_plan(
        rows(3), Tokenizer(), batch_size=3, **options)
    assert len(split) == 2 and len(whole) == 1
    model = TinyModel()
    eval_fn = make_preference_eval_fn(resolve_preference_objective(
        "dpo", beta=0.1, reference_free=True))
    total, weight = 0.0, 0
    for index in range(len(split)):
        loss, pairs, _stats = eval_fn(model, *split[index])
        total += float(loss) * int(pairs)
        weight += int(pairs)
    assert weight == 3, "every pair is weighted once"
    assert math.isclose(total / weight, float(eval_fn(model, *whole[0])[0]),
                        rel_tol=2e-5, abs_tol=2e-5)


def test_the_orpo_logit_sum_is_accumulated_in_float32():
    """mx.sum does not promote; this shim is float32, so assert on the dtype."""
    import mlx.core as mx
    from unsloth_zoo.mlx import preference as pref

    logits = mx.random.uniform(shape=(2, 16, 64)) * 2.0
    for dtype in (mx.bfloat16, mx.float16):
        summed, count = pref._orpo_logit_sum(logits.astype(dtype))
        assert summed.dtype == mx.float32
        assert float(count) == 2 * 16 * 64
        assert float(summed) == pytest.approx(
            float(logits.astype(dtype).astype(mx.float32).sum()), rel=1e-3)


def test_a_token_mean_is_taken_over_every_token_not_every_batch():
    """By-pair weighting would give 4 and equal-batch 5.5; the token mean is 7."""
    import mlx.core as mx
    from unsloth_zoo.mlx import preference as pref
    from unsloth_zoo.mlx.trainer import MLXTrainer

    names = pref.PREFERENCE_EVAL_METRICS["dpo"]
    at = names.index("logits/chosen")
    over = pref.PREFERENCE_EVAL_DENOMINATORS["dpo"][at]

    def scored(logit_sum, tokens, pairs):
        values = [0.0] * pref.PREFERENCE_EVAL_STATS_WIDTH["dpo"]
        values[at], values[over] = logit_sum, tokens
        return mx.array(0.0), mx.array(pairs), mx.array(values)

    batches = {"full": scored(2.0, 2.0, 2), "tail": scored(40.0, 4.0, 1)}
    loss_fn = lambda _m, name, _l, _labels=None: batches[name]
    loss_fn._unsloth_preference_metrics = names
    loss_fn._unsloth_preference_denominators = pref.PREFERENCE_EVAL_DENOMINATORS["dpo"]
    loss_fn._unsloth_preference_stats_width = pref.PREFERENCE_EVAL_STATS_WIDTH["dpo"]

    trainer = MLXTrainer.__new__(MLXTrainer)
    trainer.model, trainer.stop_requested = _tiny_model(), False
    trainer._evaluate(
        [("full", None, None), ("tail", None, None)], loss_fn, is_vlm=False)
    assert trainer._last_eval_metrics["eval_logits/chosen"] == pytest.approx(7.0)


@pytest.mark.parametrize("eval_dataset,overrides,message", [
    pytest.param(None, {"load_best_model_at_end": True},
                 "need an eval_dataset", id="nothing-to-select-on"),
    pytest.param({}, {"load_best_model_at_end": True},
                 "at least one eval split", id="empty-mapping"),
    pytest.param([], {}, "eval dataset is empty", id="empty-split"),
    pytest.param({"a": rows(1), "b": []}, {}, "eval dataset is empty",
                 id="one-empty-split"),
    pytest.param(iter(rows(2)), {}, "requires a finite", id="unsized"),
    pytest.param(rows(2), {"max_eval_batches": 1}, "max_eval_batches",
                 id="capped-by-batch-count"),
])
def test_an_evaluation_that_cannot_be_trusted_is_rejected_before_the_run(
    eval_dataset, overrides, message, tmp_path,
):
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    trainer = MLXDPOTrainer(
        _tiny_model(), Tokenizer(), rows(4), eval_dataset=eval_dataset,
        args=MLXDPOConfig(**_generation_common(
            tmp_path, reference_free=True, generate_during_eval=False,
            **overrides)))
    with pytest.raises(ValueError, match=message):
        trainer._prepare_data(False)


def test_the_best_metric_direction_reaches_callbacks_that_read_it(tmp_path):
    """HF's EarlyStoppingCallback reads args.greater_is_better directly."""
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    trainer = MLXDPOTrainer(
        _tiny_model(), Tokenizer(), rows(4), eval_dataset=rows(2),
        args=MLXDPOConfig(**_generation_common(
            tmp_path, reference_free=True, generate_during_eval=False,
            metric_for_best_model="eval_rewards/accuracies")))
    assert trainer.args.greater_is_better is True


def test_sampled_text_cannot_drive_the_terminal(tmp_path, monkeypatch, capsys):
    """str.split() leaves ESC and BEL intact in untrusted prompts and completions."""
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    trainer = MLXDPOTrainer(
        _tiny_model(), Tokenizer(), rows(3),
        eval_dataset={"ev\x1b[2Kil": rows(2)},
        args=MLXDPOConfig(**_generation_common(tmp_path, reference_free=True)),
    )

    def hostile_generate_batch(model, tokenizer, requests, *, defaults=None):
        return [
            types.SimpleNamespace(
                token_ids=[1, 2],
                text="ok\x1b]52;c;U0VDUkVU\x07forged‮desrever",
                logprobs=[0.0, 0.0], finish_reason="length", stop_match=None,
            )
            for _ in requests
        ]

    _run_generation_trainer(
        trainer, monkeypatch, [], generate_batch=hostile_generate_batch,
    )

    printed = capsys.readouterr().out
    assert "forged" in printed, "the text itself still shows"
    for raw in ("\x1b]52", "\x07", "‮", "\x1b[2K"):
        assert raw not in printed, f"{raw!r} reached the terminal"
    assert "\\x1b" in printed, "the escape is shown, not executed"


def test_a_failing_decode_joins_the_rank_consensus(tmp_path, monkeypatch):
    """A failing rank must join the stop consensus before unwinding, or a healthy peer is stranded."""
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    trainer = MLXDPOTrainer(
        _tiny_model(), Tokenizer(), rows(3), eval_dataset=rows(2),
        args=MLXDPOConfig(**_generation_common(tmp_path, reference_free=True)),
    )

    joined = []
    original = trainer._distributed_any_flag
    monkeypatch.setattr(
        trainer, "_distributed_any_flag",
        lambda flag: (joined.append(bool(flag)), original(flag))[1],
    )

    def exploding_generate_batch(model, tokenizer, requests, *, defaults=None):
        raise RuntimeError("engine out of memory")

    result = _run_generation_trainer(
        trainer, monkeypatch, [], generate_batch=exploding_generate_batch,
    )

    assert result is not None, "the run was aborted by a failed sampler"
    assert True in joined, "the failing rank never joined the consensus"
    assert trainer.last_generation_samples == []
    assert trainer._last_eval_metrics, "the evaluation was discarded"


def test_a_failed_reference_decode_publishes_no_samples(
    tmp_path, monkeypatch, capsys,
):
    """reference=None is what ORPO and reference-free DPO publish, so partial samples would look legitimate."""
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer
    from unsloth_zoo.mlx.utils import iter_mlx_lora_modules

    model = _tiny_model(lora=True)
    trainer = MLXDPOTrainer(
        model, Tokenizer(), rows(3), eval_dataset=rows(2),
        args=MLXDPOConfig(**_generation_common(tmp_path)),
    )

    seen = []

    def failing_reference(model, tokenizer, requests, *, defaults=None):
        seen.append(1)
        if len(seen) > 1:
            raise RuntimeError("engine out of memory")
        return [
            types.SimpleNamespace(
                token_ids=[1, 2], text=f"policy{index}", logprobs=[0.0, 0.0],
                finish_reason="length", stop_match=None,
            )
            for index, _ in enumerate(requests)
        ]

    result = _run_generation_trainer(
        trainer, monkeypatch, [], generate_batch=failing_reference,
    )

    assert result is not None, "the run was aborted by a failed sampler"
    assert len(seen) == 2, "the policy decode ran, then the reference one failed"
    assert trainer.last_generation_samples == [], (
        "a policy-only set was published for a failed reference pass"
    )
    printed = capsys.readouterr().out
    assert "reference generation failed" in printed
    assert "policy0" not in printed, "samples printed after saying they are skipped"
    assert all(
        module.scale != 0.0 for _, module in iter_mlx_lora_modules(model)
    ), "scales restored after the failure"
    assert trainer._last_eval_metrics, "the evaluation itself still stands"


def test_best_model_without_a_cadence_says_so(tmp_path, capsys):
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    def _notice(eval_strategy=None, **overrides):
        trainer = MLXDPOTrainer(
            _tiny_model(), Tokenizer(), rows(3), eval_dataset=rows(2),
            args=MLXDPOConfig(**_generation_common(
                tmp_path, reference_free=True, generate_during_eval=False,
                load_best_model_at_end=True, **overrides)),
        )
        # Not a config field; _ensure_callback_args_compat attaches it to args.
        if eval_strategy is not None:
            trainer.args.eval_strategy = eval_strategy
        trainer._prepare_data(False)
        return "no evaluation cadence is set" in capsys.readouterr().out

    assert _notice(eval_steps=0) is True
    assert _notice(eval_steps=1) is False
    assert _notice(eval_steps=0, eval_strategy="epoch") is False


def test_the_sampling_cadence_notice_understands_an_epoch_strategy(
    tmp_path, capsys,
):
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    trainer = MLXDPOTrainer(
        _tiny_model(), Tokenizer(), rows(3), eval_dataset=rows(2),
        args=MLXDPOConfig(**_generation_common(
            tmp_path, reference_free=True, eval_steps=0)),
    )
    trainer.args.eval_strategy = "epoch"
    trainer._prepare_data(False)
    assert "no evaluation cadence" not in capsys.readouterr().out


def test_an_eval_split_is_held_to_the_length_it_declares(tmp_path, monkeypatch):
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    class LyingSplit:

        def __init__(self, rows_):
            self._rows = rows_

        def __len__(self):
            return len(self._rows) - 1

        def __iter__(self):
            return iter(self._rows)

    trainer = MLXDPOTrainer(
        _tiny_model(), Tokenizer(), rows(3), eval_dataset=LyingSplit(rows(3)),
        args=MLXDPOConfig(**_generation_common(
            tmp_path, reference_free=True, max_steps=1, eval_steps=1,
            generate_during_eval=False)),
    )
    # The plan is built at the first evaluation, not at _prepare_data.
    with pytest.raises(ValueError, match="more rows than the 2 it declares"):
        _run_generation_trainer(trainer, monkeypatch, [])


def test_a_step_cadence_under_eval_strategy_no_is_no_cadence(tmp_path, capsys):
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

    trainer = MLXDPOTrainer(
        _tiny_model(), Tokenizer(), rows(3), eval_dataset=rows(2),
        args=MLXDPOConfig(**_generation_common(
            tmp_path, reference_free=True, generate_during_eval=False,
            load_best_model_at_end=True, eval_steps=1)),
    )
    trainer.args.eval_strategy = "no"
    trainer._prepare_data(False)
    assert "no evaluation cadence is set" in capsys.readouterr().out

@pytest.mark.parametrize("objective", ["orpo", "dpo"])
def test_evaluation_accepts_a_wrapped_model_output(objective):
    """mlx-vlm wrappers return a LanguageModelOutput where mlx_lm returns the array."""
    from unsloth_zoo.mlx.preference import (
        create_preference_batch_plan, make_preference_eval_fn,
        resolve_preference_objective,
    )

    class Wrapped(TinyModel):
        def __call__(self, tokens):
            class LanguageModelOutput:
                def __init__(self, logits):
                    self.logits = logits
            return LanguageModelOutput(super().__call__(tokens))

    plan = create_preference_batch_plan(
        rows(2), Tokenizer(), batch_size=2,
        length_policy=resolved(max_seq_length=64),
        num_epochs=1, grad_accum=1, preserve_dataset_order=True)
    eval_fn = make_preference_eval_fn(resolve_preference_objective(
        objective, beta=0.1, reference_free=True))

    bare = TinyModel()
    wrapped = Wrapped()
    wrapped.embedding, wrapped.output = bare.embedding, bare.output

    from_bare = eval_fn(bare, *plan[0])
    from_wrapped = eval_fn(wrapped, *plan[0])
    assert math.isclose(float(from_bare[0]), float(from_wrapped[0]),
                        rel_tol=1e-6, abs_tol=1e-6)
    assert int(from_bare[1]) == int(from_wrapped[1])


def kto_plan(dataset, **kwargs):
    from unsloth_zoo.mlx.preference import create_kto_batch_plan
    options = dict(
        batch_size=3, kl_batch_size=3, num_epochs=1, grad_accum=1, dataset_order="sequential",
        length_policy=policy("kto", max_prompt_length=32),
    )
    options.update(kwargs)
    return create_kto_batch_plan(dataset, Tokenizer(), **options)


def test_kto_pairs_are_mixed_once_as_trl_does():
    datasets = pytest.importorskip("datasets")
    pairs = [{"prompt": f"p{i}", "chosen": f"c{i}", "rejected": f"r{i}"} for i in range(40)]
    in_order = kto_plan(pairs).rows
    assert [row.label for row in in_order] == [True] * 40 + [False] * 40
    shuffled = datasets.Dataset.from_dict({"row": range(80)}).shuffle(seed=3)["row"]
    plan = kto_plan(pairs, dataset_order="default", seed=3, num_epochs=2)
    assert [row.sequence for row in plan.rows] == [in_order[index].sequence for index in shuffled]
    answers = [row.completion_ids for row in plan.rows]
    assert [row.kl_completion_ids for row in plan.rows[:3]] == [answers[2], answers[0], answers[1]]
    assert plan.schedule[:27] == plan.schedule[27:] == tuple(tuple(range(80))[i:i + 3] for i in range(0, 80, 3))


def test_kto_defaults_to_the_cuda_learning_rate():
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXKTOConfig
    assert MLXKTOConfig().learning_rate == 5e-5 and MLXKTOConfig(learning_rate=1e-6).learning_rate == 1e-6
    assert MLXDPOConfig().learning_rate == 2e-4


def test_kto_unpairs_in_trl_blocks_and_pairs_kl_within_each_chunk(monkeypatch):
    from unsloth_zoo.mlx import preference

    monkeypatch.setattr(preference, "_UNPAIR_BLOCK", 2)
    encode = Tokenizer().encode
    plan = kto_plan([
        {"prompt": f"p{i}", "chosen": f"c{i}", "rejected": f"r{i}"} for i in range(3)
    ])
    order = [("p0", "c0"), ("p1", "c1"), ("p0", "r0"), ("p1", "r1"), ("p2", "c2"), ("p2", "r2")]
    assert [row.label for row in plan.rows] == [True, True, False, False, True, False]
    # The previous row in its chunk of three, the first taking the chunk's last.
    for row, (prompt, answer), partner in zip(plan.rows, order, [2, 0, 1, 5, 3, 4]):
        assert row.sequence == (*encode(prompt + answer), 2)
        assert row.kl == (*encode(prompt + order[partner][1]), 2)
        assert row.kl_prompt_ids == row.prompt_ids == tuple(encode(prompt))
    assert plan.schedule == ((0, 1, 2), (3, 4, 5))


@pytest.mark.parametrize("bos,mode,prompt,answer,expected", [
    (None, "keep_end", 8, 6, ((14, 15, 16, 17), (20, 21, 22, 23, 2))),
    (1, "keep_start", 8, 6, ((1, 10, 11, 12, 13), (20, 21, 22, 23, 2))),
    # TRL reserves a BOS slot unless one leads, even when there is none to add.
    (10, "keep_end", 4, 5, ((10, 11, 12, 13), (20, 21, 22, 23, 24, 2))),
    (None, "keep_end", 4, 5, ((10, 11, 12, 13), (20, 21, 22, 23, 2))),
    # The answer cut spends the whole prompt bound, not the prompt's real length.
    (None, "keep_end", 2, 12, ((10, 11), (20, 21, 22, 23, 2))),
])
def test_kto_truncates_the_way_trl_processes_tokens(bos, mode, prompt, answer, expected):
    from unsloth_zoo.mlx.preference import _truncate_kto

    length_policy = policy("kto", max_length=10, max_prompt_length=4, truncation_mode=mode)
    assert _truncate_kto(
        list(range(10, 10 + prompt)), list(range(20, 20 + answer)), length_policy,
        bos_id=bos, eos_id=2,
    ) == expected


def test_a_kl_pair_joins_the_processed_prompt_to_the_raw_answer():
    plan = kto_plan(
        [{"prompt": "abcde", "completion": "x" * 10, "label": True},
         {"prompt": "fg", "completion": "y", "label": False},
         {"prompt": "p", "completion": "x" * 7, "label": True},
         {"prompt": "abcde", "completion": "y", "label": False}],
        batch_size=2, kl_batch_size=2,
        length_policy=policy("kto", max_length=10, max_prompt_length=3),
    )
    # A prompt its own answer cut stays cut, though its KL answer is short.
    assert plan.rows[0].kl_prompt_ids == plan.rows[0].prompt_ids == tuple(
        Tokenizer().encode("cde"))
    # The partner's answer before its EOS: with one it would keep a sixth token.
    assert plan.rows[3].kl_completion_ids == (*Tokenizer().encode("x" * 5), 2)
    # The KL row masks its own, shorter prompt.
    assert plan[1][1].tolist()[3] == [3, len(plan.rows[3].kl)]


class SpelledSpecialsTokenizer(Tokenizer):

    bos_token_id = 1

    def encode(self, text, add_special_tokens=True):
        plain = super().encode
        return [{"^": 1, "$": 2}.get(c) or plain(c)[0] for c in text]


@pytest.mark.parametrize("tokenizer,append_eos,expected_max_length,expected", [
    # The BOS and EOS each lose a token to the cut and return, past the room TRL reserved.
    (SpelledSpecialsTokenizer(), True, 8, (1, *Tokenizer().encode("defgxxxx"), 2)),
    # With no EOS appended only the BOS comes back.
    (SpelledSpecialsTokenizer(), False, 9, (1, *Tokenizer().encode("defgxxxxx"))),
    # Without a BOS the prompt always spends a slot: TRL's budget stands.
    (Tokenizer(), True, 10, (*Tokenizer().encode("defgxxxx"), 2)),
])
def test_a_kto_row_fits_the_batch_with_the_tokens_trl_adds_past_max_length(
    tokenizer, append_eos, expected_max_length, expected,
):
    from unsloth_zoo.mlx.preference import (
        create_kto_batch_plan, resolve_preference_length_policy,
    )

    args = types.SimpleNamespace(
        max_length=10, max_prompt_length=4, append_eos=append_eos,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        length_policy = resolve_preference_length_policy(
            "kto", args, max_seq_length=10, tokenizer=tokenizer,
        )
    assert length_policy.max_length == expected_max_length
    assert any(
        f"using {expected_max_length}" in str(w.message) for w in caught
    ) == (expected_max_length < 10)
    dataset = [{"prompt": "^abcdefg", "completion": "x" * 8 + "$", "label": True}]
    plan = create_kto_batch_plan(
        dataset, tokenizer, batch_size=2, kl_batch_size=2,
        length_policy=length_policy, num_epochs=1, append_eos=append_eos,
    )
    assert plan.rows[0].sequence == expected


def test_kto_lengths_resolve_only_against_a_tokenizer():
    from unsloth_zoo.mlx.preference import resolve_preference_length_policy

    args = types.SimpleNamespace(max_length=10, max_prompt_length=4)
    with pytest.raises(ValueError, match="needs the tokenizer"):
        resolve_preference_length_policy("kto", args, max_seq_length=10)


def test_a_kto_plan_refuses_a_policy_resolved_without_its_eos():
    from unsloth_zoo.mlx.preference import (
        create_kto_batch_plan, resolve_preference_length_policy,
    )

    args = types.SimpleNamespace(max_length=10, max_prompt_length=4, append_eos=False)
    with pytest.warns(RuntimeWarning, match="using 9"):
        length_policy = resolve_preference_length_policy(
            "kto", args, max_seq_length=10, tokenizer=SpelledSpecialsTokenizer(),
        )
    with pytest.raises(ValueError, match="resolve the length policy"):
        create_kto_batch_plan(
            [{"prompt": "p", "completion": "c", "label": True}],
            SpelledSpecialsTokenizer(), batch_size=2, kl_batch_size=2,
            length_policy=length_policy, num_epochs=1, append_eos=True,
        )


def test_kto_labels_are_parsed_not_truth_tested():
    import numpy as np
    values = ("false", "0", "0.0", "no", " TRUE ", "yes", "1", "1.0", True, 0, 1.0, np.int64(0), np.float32(1), np.bool_(False))
    plan = kto_plan([{"prompt": "p", "completion": "c", "label": v} for v in values])
    assert [row.label for row in plan.rows] == [False] * 4 + [True] * 5 + [False, True, False, True, False]
    with pytest.raises(ValueError, match="dataset row 0 .*boolean"):
        kto_plan([{"prompt": "p", "completion": "c", "label": "maybe"}])


def test_a_shuffled_kto_plan_moves_whole_batches():
    rows = [{"prompt": f"p{i}", "completion": "c" * (i + 1), "label": True} for i in range(11)]
    from unsloth_zoo.mlx.preference import _torch_randperm_order
    shuffled = dict(dataset_order="torch_randperm", seed=3, num_epochs=3)
    fixed = [tuple(range(start, min(start + 3, 11))) for start in range(0, 11, 3)]
    assert kto_plan(rows, **shuffled).schedule == tuple(
        fixed[index] for epoch in range(3) for index in _torch_randperm_order(4, 3 + epoch))
    for unshuffled in (dict(num_epochs=3), dict(shuffled, preserve_dataset_order=True)):
        assert kto_plan(rows, **unshuffled).schedule == tuple(fixed * 3)
    with pytest.raises(ValueError, match="unsupported dataset_order 'shuffle'"):
        kto_plan(rows, dataset_order="shuffle")


@pytest.mark.parametrize("with_kl", [True, False])
def test_a_kto_batch_holds_completions_then_kl_rows_and_their_reference(with_kl):
    import mlx.core as mx
    from unsloth_zoo.mlx.preference import precompute_reference_logps

    plan = kto_plan(
        [{"prompt": f"q{i}", "completion": "a" * (i + 1), "label": i != 1} for i in range(3)],
        batch_size=2, kl_batch_size=2, with_kl=with_kl,
    )
    batch, lengths, normalizers, labels = plan[0]
    first, second, third = plan.rows
    sequences = [first.sequence, second.sequence]
    sequences += [first.kl, second.kl] if with_kl else []
    assert [row[:len(sequence)] for row, sequence in zip(batch.tolist(), sequences)] == [
        list(sequence) for sequence in sequences]
    assert len(batch.tolist()) == len(sequences)
    assert lengths.tolist()[0] == [2, len(first.sequence)]
    assert labels.tolist() == [True, False] and normalizers.tolist() == [0, 2, 1]

    class Scorer:
        def forward(self, model, batch, lengths):
            return lengths[:, 1].astype(mx.float32)

    table = precompute_reference_logps(plan, None, Scorer(), batch_size=2)
    kl_sizes = [len(row.kl) if with_kl else 0 for row in plan.rows]
    assert table.tolist() == [[len(row.sequence), kl] for row, kl in zip(plan.rows, kl_sizes)]
    assert plan[1][4].tolist() == [len(third.sequence)] + ([len(third.kl)] if with_kl else [])


def test_kto_compaction_indexes_each_rows_completion_and_kl_positions():
    from unsloth_zoo.mlx.preference import FiniteKTOBatchPlan, TokenizedKTORow

    rows = [TokenizedKTORow((1,) * (100 + 7 * i), (2,) * (40 + 9 * i), True, (1,) * (90 - i), (3,) * (30 + i))
            for i in range(2)] + [TokenizedKTORow((), (2,) * 20, False, (), (3,) * 25)]
    plan = FiniteKTOBatchPlan(rows, [(0, 1, 2)], with_kl=True, normalizers=[(0, 3, 1)], cycle_length=1,
                              max_seq_length=256, pad_id=0)
    plan.configure_cce_compaction()
    *head, reference, completion, kl = plan.prepare_cce_batch(0, plan[0])
    width = head[0].shape[1]
    # Each row uses its own prompt length and grid; an empty prompt starts at the first next-token position.
    steps = lambda spans, width=width: [
        row * (width - 1) + step - 1 for row, span in enumerate(spans) for step in range(*span)]
    spans = [(100, 140), (107, 156), (1, 20)], [(90, 120), (89, 120), (1, 25)]
    assert len(head) == 4 and reference is None and completion.shape == kl.shape == (256,)
    assert [[i for i in half.tolist() if i >= 0] for half in (completion, kl)] == [steps(half) for half in spans]
    # The shape plan's endpoint width is planned too.
    plan.set_shape_plan(types.SimpleNamespace(report=types.SimpleNamespace(action="bucket"),
                                              endpoint_for=lambda family, raw: raw + 32))
    plan.configure_cce_compaction()
    padded = plan.prepare_cce_batch(0, plan.materialize(0, phase="train"))
    assert padded[0].shape[1] == width + 32 and len(padded) == 7
    assert [[i for i in half.tolist() if i >= 0] for half in padded[5:]] == [steps(half, width + 32) for half in spans]
    # A grid with fewer positions than one capacity stays uncompacted.
    small = FiniteKTOBatchPlan(rows[2:], [(0,)], with_kl=True, normalizers=[(0, 1, 1)], cycle_length=1,
                               max_seq_length=256, pad_id=0)
    small.configure_cce_compaction()
    assert len(small.prepare_cce_batch(0, small[0])) == 4


@pytest.mark.parametrize("labels,weights,warns", [
    ([True] * 3 + [False], (1.0, 1.0), True),
    ([True] * 3 + [False], (0.4, 1.0), False),
    ([True] * 3 + [False], (1.0, 3.0), False),
    ([True, False], (1.0, 5.0), False),
])
def test_kto_warns_when_neither_weight_balances_the_labels(labels, weights, warns):
    from unsloth_zoo.mlx.preference import warn_kto_weight_balance

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_kto_weight_balance(labels, *weights)
    assert bool(caught) == warns


@pytest.mark.parametrize("loss_type,labels", [
    ("kto", [True, False, True]), ("kto", [False] * 3),
    ("apo_zero_unpaired", [True, False, True]),
])
def test_the_kto_loss_is_trls_weighted_row_mean(loss_type, labels):
    from unsloth_zoo.mlx.preference import (
        ReferencePolicy, _response_logps, make_kto_loss_fn,
        make_preference_eval_fn, precompute_reference_logps,
        resolve_preference_objective)
    objective = resolve_preference_objective(
        "kto", beta=0.5, loss_type=loss_type, desirable_weight=1.5, undesirable_weight=0.7)
    # TinyModel's logits see one token, so alike answer starts would give KL rows the completions' logps.
    dataset = [{"prompt": f"p{i}", "completion": ("a", "bc", "def")[i], "label": label}
               for i, label in enumerate(labels)]
    plan = kto_plan(dataset, with_kl=objective.with_kl)
    n = len(labels)
    policy, reference = TinyModel(), ReferencePolicy(model=TinyModel())
    own, ref = (_response_logps(m, *plan[0][:2]).tolist() for m in (policy, reference.model))
    ratios = [a - b for a, b in zip(own, ref)]
    raw_kl = sum(ratios[n:]) / n if objective.with_kl else None
    local_kl = max(raw_kl or 0.0, 0.0)

    def expected(kl):
        sig = lambda x: 1 / (1 + math.exp(-x))
        kto = loss_type == "kto"
        return sum(
            1.5 * (1 - sig(0.5 * (r - kl if kto else r))) if label
            else 0.7 * (1 - sig(0.5 * (kl - r)) if kto else sig(0.5 * r))
            for r, label in zip(ratios, labels)) / n

    def loss_fn(kl_mean):
        return make_kto_loss_fn(objective, reference_policy=reference, kl_mean=kl_mean)

    # The cross-process reducer takes the unclamped estimate over the KL rows.
    shared = 0.0 if raw_kl is None else raw_kl + 100
    loss, _, stats = loss_fn(lambda kl: kl + 100)(policy, *plan[0])
    assert [float(loss), float(stats[6])] == pytest.approx([expected(shared), shared], rel=1e-5)
    assert float(loss_fn(lambda kl: kl - 100)(policy, *plan[0])[2][6]) == 0.0
    eval_loss, rows, eval_stats = make_preference_eval_fn(
        objective, reference_policy=reference)(policy, *plan[0])
    assert (float(eval_loss), int(rows)) == (pytest.approx(expected(local_kl), rel=1e-5), n)
    side = lambda values, want: sum(v for v, l in zip(values, labels) if l == want)
    logits = [sum(map(sum, row[:end - 1])) for row, (_, end) in zip(
        policy(plan[0][0][:n, :-1]).tolist(), plan[0][1].tolist())]
    assert eval_stats.tolist() == pytest.approx([
        0.5 * side(ratios, True), 0.5 * side(ratios, False), side(own, True),
        side(own, False), side(logits, True), side(logits, False), local_kl,
        sum(labels), n - sum(labels), 1.0], rel=1e-4, abs=1e-4)
    micro = kto_plan(dataset, with_kl=objective.with_kl, batch_size=2, grad_accum=2)
    assert sum(float(loss_fn(lambda kl: kl * 0 + 0.3)(policy, *micro[i])[0])
               for i in range(2)) / 2 == pytest.approx(expected(0.3), rel=1e-5)
    precompute_reference_logps(plan, policy, reference, batch_size=2)
    reference.forward = None  # read from the batch from here on
    assert float(make_preference_eval_fn(objective, reference_policy=reference)(
        policy, *plan[0])[0]) == pytest.approx(expected(local_kl), rel=1e-5)


def test_kto_metrics_average_each_side_over_its_own_rows():
    from unsloth_zoo.mlx.preference import kto_metric_values
    # A side without rows is left out, and so is the margin between the sides.
    assert kto_metric_values([0, 3.0, 0, -9.0, 0, 30.0, 0.6, 0, 3, 4]) == pytest.approx({
        "rewards/rejected": 1.0, "logps/rejected": -3.0, "logits/rejected": 10.0, "kl": 0.15})
    assert kto_metric_values([4.0, 3.0, 0, 0, 0, 0, 0, 2, 3, 1])["rewards/margins"] == 1.0


def kto_rows(n):
    return [{"prompt": f"question {i}: ", "completion": f"answer{'!' * i}", "label": i % 3 != 1} for i in range(n)]


@pytest.mark.parametrize("loss_type,precompute", [("kto", False), ("kto", True), ("apo_zero_unpaired", False)])
def test_the_kto_trainer_trains_and_evaluates_against_its_reference(
        tmp_path, monkeypatch, loss_type, precompute):
    from unsloth_zoo.mlx import trainer as trainer_module
    from unsloth_zoo.mlx.trainer import MLXKTOConfig, MLXKTOTrainer
    built, plans, calls = [], [], []
    for name in ("make_kto_loss_fn", "make_kto_cce_loss_fn"):
        make = getattr(trainer_module, name)
        monkeypatch.setattr(trainer_module, name, lambda *a, make=make, **kw: (
            built.append((a[-1], kw["reference_policy"])), make(*a, **kw))[1])
    plan = trainer_module.create_kto_batch_plan
    monkeypatch.setattr(trainer_module, "create_kto_batch_plan", lambda *a, **kw: (
        plans.append((kw, plan(*a, **kw))) or plans[-1][1]))
    trainer = MLXKTOTrainer(
        _tiny_model(tail=True), Tokenizer(), kto_rows(6), eval_dataset=kto_rows(5),
        args=MLXKTOConfig(**_generation_common(
            tmp_path, generate_during_eval=precompute, loss_type=loss_type,
            desirable_weight=1.25, undesirable_weight=2.0, per_device_eval_batch_size=5,
            precompute_ref_log_probs=precompute,
            dataset_order="torch_randperm" if precompute else "default")))
    _run_generation_trainer(trainer, monkeypatch, calls)
    # The training plan takes the run's order; evaluation keeps dataset order.
    order = ("torch_randperm" if precompute else "default", False, trainer.args.seed)
    assert [tuple(map(p.get, ("dataset_order", "preserve_dataset_order", "seed"))) for p, _ in plans] == [order, (None, True, None)]
    (objective, reference), = built
    assert reference is not None and (objective.loss_types, objective.desirable_weight,
                                      objective.undesirable_weight) == ((loss_type,), 1.25, 2.0)
    # Eval rows pair for the KL term in chunks of the training batch size.
    with_kl = loss_type == "kto"
    assert [(p["batch_size"], p["kl_batch_size"], p["with_kl"],
             made._reference is not None) for p, made in plans] == [
        (2, 2, with_kl, precompute), (5, 2, with_kl, precompute)]
    assert len(calls) == 2 * precompute and all(
        sample["reference"] for sample in trainer.last_generation_samples)
    logged = next(e for e in trainer.state.log_history if "rewards/chosen" in e)
    evaluated = trainer._last_eval_metrics
    for name in ("rewards/chosen", "rewards/rejected", "rewards/margins", "logps/chosen",
                 "logps/rejected", "logits/chosen", "logits/rejected", "kl"):
        assert name in logged and f"eval_{name}" in evaluated, name
    assert with_kl or evaluated["eval_kl"] == logged["kl"] == 0


@pytest.mark.parametrize("overrides,trainer_kwargs,match", [
    ({"per_device_train_batch_size": 1}, {}, "needs per_device_train_batch_size > 1"),
    ({}, {"model_adapter_name": "policy"}, "model_adapter_name names one of several"),
    ({}, {"ref_adapter_name": "ref"}, "ref_adapter_name replaces"),
])
def test_the_kto_trainer_refuses_a_run_trl_would_not_train(
        tmp_path, monkeypatch, overrides, trainer_kwargs, match):
    from unsloth_zoo.mlx.trainer import MLXKTOConfig, MLXKTOTrainer
    trainer = MLXKTOTrainer(
        _tiny_model(), Tokenizer(), kto_rows(4), **trainer_kwargs,
        args=MLXKTOConfig(**_generation_common(
            tmp_path, generate_during_eval=False, **overrides)))
    with pytest.raises(ValueError, match=match):
        _run_generation_trainer(trainer, monkeypatch, [])
    # Without a KL term a single-row batch is fine; the config and eval dataset are positional.
    trainer = MLXKTOTrainer(
        _tiny_model(), Tokenizer(), kto_rows(4), MLXKTOConfig(**_generation_common(
            tmp_path, generate_during_eval=False, loss_type="apo_zero_unpaired",
            per_device_train_batch_size=1)), kto_rows(3))
    _run_generation_trainer(trainer, monkeypatch, [])
    assert (trainer._global_step, trainer.args.loss_type, len(trainer.eval_dataset)) == (1, "apo_zero_unpaired", 3)


class VisionModel(TinyModel):
    """Token 64 is an image placeholder past the 64-entry output head."""

    extra = 0

    def __call__(self, tokens, pixel_values, mask, **kwargs):
        import mlx.core as mx
        self.pixels, self.kwargs = pixel_values, kwargs
        tokens = mx.where(tokens >= 64, 0, tokens)
        if self.extra:
            tokens = mx.concatenate([tokens[:, :self.extra], tokens], axis=1)
        return super().__call__(tokens)


@pytest.mark.parametrize("objective", ["orpo", "dpo", "dpo_referenced"])
def test_a_vision_batch_scores_through_the_vision_forward(objective, monkeypatch):
    from unsloth_zoo.mlx import preference
    from unsloth_zoo.mlx.preference import (
        ReferencePolicy, make_preference_eval_fn, resolve_preference_objective)

    kind = objective.split("_")[0]
    referenced = objective == "dpo_referenced"
    text, vision = TinyModel(), VisionModel()
    vision.embedding, vision.output = text.embedding, text.output

    def score(model, batch):
        reference = ReferencePolicy(model=model) if referenced else None
        eval_fn = make_preference_eval_fn(resolve_preference_objective(
            kind, beta=0.1, reference_free=not referenced), reference_policy=reference)
        return eval_fn(model, batch, *plan[0][1:])

    import mlx.core as mx
    plan = build_plan(dataset=rows(2))
    ids, lengths = plan[0][:2]
    pairs = ids.shape[0] // 2
    # A placeholder in the rejected prompts, which no objective scores.
    placed = lambda token: mx.concatenate([ids[:, :1], mx.concatenate(
        [ids[:pairs, 1:2], 0 * ids[pairs:, 1:2] + token]), ids[:, 2:]], axis=1)
    expected = score(text, placed(0))
    image_ids = placed(64)
    gathered, cross_entropy = [], preference.nn.losses.cross_entropy
    monkeypatch.setattr(preference.nn.losses, "cross_entropy",
                        lambda logits, targets, **kw: gathered.append(targets)
                        or cross_entropy(logits, targets, **kw))
    got = score(vision, {"input_ids": image_ids, "pixel_values": "pixels",
                         "image_grid_thw": "grid", "_unsloth_marker": True})
    assert vision.pixels == "pixels" and vision.kwargs == {"image_grid_thw": "grid"}
    scored = preference._response_mask(image_ids[:, 1:], lengths) > 0
    if kind == "orpo":  # the chosen NLL spans the whole sequence
        whole = mx.arange(1, ids.shape[1]) < lengths[:, 1:]
        scored = mx.concatenate([whole[:pairs], scored[pairs:]])
    assert gathered and all(
        t.tolist() == mx.where(scored, image_ids[:, 1:], 0).tolist() for t in gathered)
    assert math.isclose(float(expected[0]), float(got[0]), rel_tol=1e-6, abs_tol=1e-6)
    assert expected[2].tolist() == pytest.approx(got[2].tolist(), rel=1e-5, abs=1e-5)
    vision.extra = 1
    with pytest.raises(ValueError, match="cannot be located"):
        score(vision, {"input_ids": ids})


class VisionProcessor:

    chat_template = "parts"
    image_token = "<img>"

    def __init__(self):
        self.tokenizer = Tokenizer()
        self.tokenizer.image_token_id = 60
        self.tokenizer.bos_token_id = 1  # declared, never emitted

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False,
                            continue_final_message=False, **kwargs):
        def text(content):
            if isinstance(content, str):
                return content
            return "".join(
                {"image": "<img>", "video": "<vid>", "audio": "<aud>"}.get(part.get("type"), part.get("text", ""))
                for part in content)
        rendered = "".join(f"<{m['role']}>{text(m['content'])}" for m in messages)
        return rendered + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text=None, images=None, videos=None, **kwargs):  # a clip: three tokens; its pixels, its shade
        import re
        import numpy as np
        rows = []
        for sample in text:
            ids, types = [], []
            for piece in re.split("(<img>|<vid>|<aud>)", sample):
                encoded = {"<img>": [60, 61], "<vid>": [62] * 3, "<aud>": [63] * 3}.get(piece) or self.tokenizer.encode(
                    piece, add_special_tokens=False)
                ids += encoded
                types += [int(piece == "<img>")] * len(encoded)
            rows.append((ids, types))
        width = max(len(ids) for ids, _ in rows)
        pad = lambda values: values + [0] * (width - len(values))
        flat = [image for group in images or [] for image in (
            group if isinstance(group, list) else [group])]
        return {**({"pixel_values_videos": np.array([[float(np.asarray(v).flat[0])] for v in videos]),
                    "second_per_grid_ts": [0.5] * len(videos)} if videos else {}),
            "input_ids": np.array([pad(ids) for ids, _ in rows]),
            "attention_mask": np.array([pad([1] * len(ids)) for ids, _ in rows]),
            "token_type_ids": np.array([pad(types) for _, types in rows]),
            "pixel_values": np.array([[float(image.width)] for image in flat]),
        }


def vision_row(**extra):
    from PIL import Image
    return {
        "images": [Image.new("RGB", (4, 4))],
        "prompt": [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": "hi"}]}],
        "chosen": [{"role": "assistant", "content": "yes"}],
        "rejected": [{"role": "assistant", "content": "no"}],
        **extra,
    }


def test_an_image_row_encodes_its_prompt_through_the_processor():
    from unsloth_zoo.mlx.preference import tokenize_vision_preference_row

    encode = Tokenizer().encode
    prompt = encode("<user>") + [60, 61] + encode("hi<assistant>")
    types = [0] * 6 + [1, 1] + [0] * 13

    def tokenize(row=vision_row(), processor=VisionProcessor(), **options):
        return tokenize_vision_preference_row(
            processor, row, length_policy=policy(**options), media_token_ids={60})

    row = tokenize()
    assert row.chosen_prompt_ids == row.rejected_prompt_ids == tuple(prompt)
    assert row.chosen_ids == tuple(encode("yes") + [2])
    assert row.chosen_prompt_arrays == (("token_type_ids", tuple(types)),)
    cut = tokenize(max_prompt_length=len(prompt) - 3)
    assert cut.chosen_prompt_ids == tuple(prompt[3:])
    assert cut.rejected_prompt_arrays == (("token_type_ids", tuple(types[3:])),)
    with pytest.raises(ValueError, match="image tokens"):
        tokenize(max_prompt_length=len(prompt) - 7)

    class NegativePlaceholders(VisionProcessor):
        def __call__(self, **kwargs):
            outputs = super().__call__(**kwargs)
            ids = outputs["input_ids"]
            return {**outputs, "input_ids": ids * (1 - 2 * (ids >= 60))}

    with pytest.raises(ValueError, match="image tokens"):
        tokenize_vision_preference_row(
            NegativePlaceholders(), vision_row(),
            length_policy=policy(max_prompt_length=len(prompt) - 7))
    assert tokenize_vision_preference_row(
        NegativePlaceholders(), vision_row(), length_policy=policy()).chosen_prompt_ids[6] == -60
    longer = tokenize(vision_row(rejected=[{"role": "assistant", "content": "nooo"}]),
                      max_length=len(prompt) + 4)
    assert longer.chosen_prompt_arrays == (("token_type_ids", tuple(types)),)
    assert longer.rejected_prompt_arrays == (("token_type_ids", tuple(types[1:])),)
    bos = VisionProcessor()
    bos.tokenizer.bos_token_id = 1
    bos.tokenizer.encode = lambda text, add_special_tokens=True: (
        [1] * add_special_tokens + encode(text))
    row = tokenize(processor=bos)
    assert row.chosen_prompt_ids == (1, *prompt)
    assert row.chosen_prompt_arrays == (("token_type_ids", (0, *types)),)


def test_a_vision_plan_repeats_the_pixels_for_both_branches():
    from unsloth_zoo.mlx.preference import (
        create_preference_batch_plan, precompute_reference_logps,
        tokenize_preference_row)

    text_row = rows(1)[0]
    plan = create_preference_batch_plan(
        [vision_row(), text_row], None, batch_size=2, length_policy=policy(),
        dataset_order="sequential", grad_accum=1,
        processor=VisionProcessor(), model_config={})
    batch, lengths, _ = plan[0]
    image, text = plan.rows
    assert text.chosen == tokenize_preference_row(
        Tokenizer(), text_row, length_policy=policy()).chosen
    assert batch["input_ids"][1, :len(text.chosen)].tolist() == list(text.chosen)
    assert batch["pixel_values"].tolist() == [[4.0], [4.0]] and batch["_unsloth_image_copies"] == 2
    types = batch["token_type_ids"].tolist()
    assert types[0][:21] == types[2][:21] == list(image.chosen_prompt_arrays[0][1])
    assert not any(types[1] + types[3])
    assert batch["attention_mask"].sum(axis=1).tolist() == lengths[:, 1].tolist()
    plan.configure_cce_compaction(True)
    assert plan.prepare_cce_batch(0, plan[0])[0] is not None

    class CropsAndWholeImages(VisionProcessor):
        def __call__(self, **kwargs):
            import numpy as np
            outputs = super().__call__(**kwargs)
            return {**outputs, "pixel_values": [np.zeros((3, 2)), outputs["pixel_values"]]}

    pixels = create_preference_batch_plan(
        [vision_row()], None, batch_size=1, length_policy=policy(), grad_accum=1,
        processor=CropsAndWholeImages(), model_config={"model_type": "deepseekocr"},
    )[0][0]["pixel_values"]
    assert [part.shape[0] for part in pixels] == [6, 2]
    named_on_processor = VisionProcessor()
    del named_on_processor.tokenizer.image_token_id
    named_on_processor.image_token, named_on_processor.image_token_id = None, 60
    for processor in (VisionProcessor(), named_on_processor):
        with pytest.raises(ValueError, match="image tokens"):
            create_preference_batch_plan(
                [vision_row()], None, batch_size=1, length_policy=policy(max_prompt_length=12),
                grad_accum=1, processor=processor, model_config={})

    seen = []

    class Scorer:
        model = None
        def forward(self, model, batch, lengths, **_cce):
            import mlx.core as mx
            seen.append("pixel_values" in batch)
            return mx.zeros((lengths.shape[0],))

    precompute_reference_logps(plan, None, Scorer(), batch_size=1, scorer=object())
    assert seen == [True, False]


@pytest.mark.parametrize("trainer", ["grpo", "dpo", "kto"])
@pytest.mark.parametrize("key", [
    "pixel_values", "images", "image_position_ids", "pixel_attention_mask",
    "cross_attention_mask", "wider_marks", "token_marks", "image_bound", "audio_bounds", "audio_attention_mask", "feature_attention_mask", "input_features_mask",
])
def test_an_image_with_as_many_patches_as_prompt_tokens_is_not_token_data(trainer, key):
    import numpy as np
    from unsloth_zoo.mlx.grpo import _grpo_vision_batch
    from unsloth_zoo.mlx.preference import create_kto_batch_plan, create_preference_batch_plan

    class Processor(VisionProcessor):
        def __call__(self, **kwargs):
            outputs = super().__call__(**kwargs)
            rows, width = outputs["input_ids"].shape
            if key == "images":
                del outputs["pixel_values"]
            shape = (rows, width + (key == "wider_marks"))
            if key in ("pixel_values", "images", "image_position_ids"):
                shape += (2,)
            elif key == "cross_attention_mask":
                shape += (1, 2)
            elif key in ("image_bound", "audio_bounds"):
                shape = (rows, 1, 2)
            self.lengths = outputs["attention_mask"].sum(axis=1)
            self.payload = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
            return {**outputs, key: self.payload}

    processor = Processor()
    options = dict(batch_size=2, grad_accum=1, processor=processor, model_config={})

    def batches():
        if trainer == "kto":
            rows = [kto_vision_row("yes"), kto_vision_row("no", False)]
            rows[1]["prompt"][0]["content"] = "hello"
            data = create_kto_batch_plan(rows, None, kl_batch_size=2, num_epochs=1,
                                         length_policy=policy("kto", max_seq_length=66), **options)[0]
            return data[0], data[-1]
        rows = [vision_row(), vision_row()]
        rows[1]["prompt"][0]["content"][1]["text"] = "hello"
        if trainer == "dpo":
            plan = create_preference_batch_plan(rows, None, length_policy=policy(), dataset_order="sequential", **options)
            return [plan[0][0]]
        media = [(processor.apply_chat_template(row["prompt"]), row["images"]) for row in rows]
        encoded = VisionProcessor.__call__(processor, text=[text for text, _ in media], images=[images for _, images in media])
        ends = encoded["attention_mask"].sum(axis=1)
        assert ends[0] < ends[1]
        ids = np.pad(encoded["input_ids"], ((0, 0), (0, 2)))
        return [_grpo_vision_batch(processor, {}, ids, np.stack([ends, ends + 2], axis=1), media)]

    if key == "cross_attention_mask" and trainer == "dpo":
        options["model_config"]["model_type"] = "mllama"
        with pytest.raises(ValueError, match="multiple Mllama"):
            batches()
        options["model_config"].clear()
    if key == "token_marks":
        with pytest.raises(NotImplementedError, match=f"{key}' aligned with the prompt"):
            batches()
        return
    for batch in batches():
        expected = processor.payload
        assert expected.shape[0] == 2
        if trainer == "dpo":
            expected = np.concatenate([expected, expected])
        if key == "cross_attention_mask":
            for i, row in enumerate(np.asarray(batch[key])):
                last = processor.lengths[i % 2] - 1
                np.testing.assert_array_equal(row[last + 1], expected[i, last])
            continue
        np.testing.assert_array_equal(np.asarray(batch["pixel_values" if key == "images" else key]), expected)


def test_phi_image_prompt_expands_once(monkeypatch):
    from unsloth_zoo.mlx import compile as mc
    from unsloth_zoo.mlx.preference import _prepare_scoring_batch, _prompt_inputs
    import numpy as np
    def processor(**_):
        return dict(input_ids=np.array([[1, -200, 2], [3, -200, 4]]), pixel_attention_mask=np.array([[1, 1], [1, 0]]))
    processor._unsloth_model_type = "phi4-siglip"
    from unsloth_zoo.mlx.trainer import MLXDPOTrainer, MLXTrainer
    trainer = object.__new__(MLXDPOTrainer)
    trainer.model = types.SimpleNamespace(_config={"model_type": "phi4mm"})
    trainer.ref_model = types.SimpleNamespace(_base_weights={"w": 1})
    trainer.args, trainer._is_vlm, trainer._resolve_vlm_processor = None, True, lambda: processor
    decision = mc.ResolvedTrainingCompileDecision("phi4mm", True, "strict", False, True, False, "", None)
    monkeypatch.setattr("unsloth_zoo.mlx.trainer.resolve_training_compile", lambda model, policy: decision)
    with pytest.raises(ValueError, match="strict mx.compile"):
        trainer._training_compile_decision(trainer.model, policy=mc.MLXVLMCompilePolicy(mode="strict"))
    decision = dataclasses.replace(decision, strict_requested=False, policy_mode="best_effort")
    resolved = trainer._training_compile_decision(trainer.model, policy=mc.MLXVLMCompilePolicy())
    assert not resolved.enabled and not resolved.should_raise
    sft = object.__new__(MLXTrainer)
    sft.args = None
    ours, native = dict(_config={"model_type": "phi4mm"}), dict(config=types.SimpleNamespace(model_type="phi4mm"))
    for loaded, held, compiled in ((ours, {"w": 1}, False), (native, {"w": 1}, False), (ours, {}, True)):
        sft.model = types.SimpleNamespace(**loaded, _base_weights=held)
        assert sft._training_compile_decision(sft.model, policy=mc.MLXVLMCompilePolicy()).enabled == compiled
    with pytest.raises(ValueError, match="per batch"):
        _prompt_inputs(processor, ["p", "q"], [[1], []], trainer._preference_vision_options()["model_config"])
    monkeypatch.setattr(mc, "_PATCHED_ARCHES", set())
    with pytest.raises(ValueError, match="patch_mode"):
        _prompt_inputs(processor, ["p", "q"], [[1], [2]])
    monkeypatch.setattr(mc, "_PATCHED_ARCHES", {"phi4_siglip"})
    inputs = _prompt_inputs(processor, ["p", "q"], [[1], [2]])
    assert inputs["input_ids"].tolist() == [[1, -200, -200, 2], [3, -200, 4, 0]]
    scored = _prepare_scoring_batch(inputs, {"model_type": "phi4-siglip"}, processor)
    assert scored["input_ids"].tolist() == inputs["input_ids"].tolist()


def test_media_bounds_move_with_cropped_prompts():
    import numpy as np
    from unsloth_zoo.mlx.preference import _branch_spans
    def bounds(limit):
        return _branch_spans([[[2, 4]], [[4, 6]]], np.array([[0, 1, 2, 3, 4], [3, 4, 5, 6, 7]]),
                             np.array([[limit], [5]]), np.array([[1] * 7, [0] + [1] * 6]))
    assert [r.tolist() for r in bounds(5)] == [[[3, 5]], [[1, 3]]]
    with pytest.raises(ValueError, match="cut"):
        bounds(4)

    from unsloth_zoo.mlx.preference import _generation_prompt_inputs
    pixels = np.ones((1, 3, 4))
    raw = dict(input_ids=np.array([[9, 60, 61]]), image_bound=[[[1, 3]]], pixel_values=pixels,
               cross_attention_mask=np.ones((1, 3, 1, 1)), position_ids=np.arange(3)[None, :])
    shifted = _generation_prompt_inputs(raw, [1, 9, 60, 61], {})
    assert shifted["image_bound"][0].tolist() == [[2, 4]]
    assert shifted["cross_attention_mask"].ravel().tolist() == [0, 1, 1, 1]
    assert shifted["position_ids"].tolist() == [[0, 1, 2, 3]]
    assert shifted["pixel_values"] is pixels
    assert _generation_prompt_inputs(raw, [9, 60, 61], {}) is raw


def test_a_vision_plan_reads_its_images_back_instead_of_holding_them(tmp_path):
    import io
    import mlx.core as mx
    import numpy as np
    from PIL import Image
    from unsloth_zoo.mlx.preference import create_preference_batch_plan, precompute_reference_logps
    from datasets import Dataset, Image as ImageFeature, Sequence

    class Sized(VisionProcessor):  # left-pads; pixels report red and green; a wider image takes one more token
        def __call__(self, text=None, images=None, **kwargs):
            out = super().__call__(text=text, images=images, **kwargs)
            rows = []
            for ids, mask, group in zip(out["input_ids"], out["attention_mask"], images):
                widths, expanded = iter(image.width for image in group), []
                for token in ids[:mask.sum()].tolist():
                    expanded += [token, 62] if token == 61 and next(widths) > 4 else [token]
                rows.append(expanded)
            pad = lambda values: [0] * (max(map(len, rows)) - len(values)) + values
            return {"input_ids": np.array([pad(ids) for ids in rows]),
                    "attention_mask": np.array([pad([1] * len(ids)) for ids in rows], np.float32),
                    "token_type_ids": np.array([pad([int(token >= 60) for token in ids]) for ids in rows]),
                    "pixel_values": np.array([[float(np.asarray(image)[0, 0, :2] @ (10, 1))]
                                              for group in images for image in group])}

    def paint(index, shade=0, width=4):
        Image.new("RGB", (width, 4), (shade, index, 0)).save(tmp_path / f"{index}.png")

    def decoding():
        for index in (0, 1):
            paint(index)
        return Dataset.from_dict({
            "images": [[str(tmp_path / f"{index}.png")] for index in (0, 1)],
            **{key: [vision_row()[key]] * 2 for key in ("prompt", "chosen", "rejected")},
        }).cast_column("images", Sequence(ImageFeature()))

    def plan_for(data, size=2, **kwargs):
        return create_preference_batch_plan(
            data, None, batch_size=size, length_policy=policy(), dataset_order="sequential",
            grad_accum=1, processor=Sized(), model_config={}, **kwargs)

    class Reference:
        def forward(self, model, batch, lengths, **options):
            return mx.zeros(lengths.shape[0])

    plan = plan_for(decoding())
    assert plan[0][0]["pixel_values"].tolist() == [[0.0], [1.0]] * 2
    paint(0, 9), paint(1, 9)
    assert plan[0][0]["pixel_values"].tolist() == [[90.0], [91.0]] * 2
    paint(0)  # only the later row differs, so a check of the first alone misses it
    with pytest.raises(ValueError, match="other pixels than the policy"):
        precompute_reference_logps(plan, None, Reference(), batch_size=2)
    paint(1)
    precompute_reference_logps(plan, None, Reference(), batch_size=2)
    paint(1, 9)
    with pytest.raises(ValueError, match="other pixels than the policy"):
        plan[0]
    plan = plan_for(decoding())
    paint(1, width=8)
    with pytest.raises(ValueError, match="different tokens"):
        plan[0]
    data = decoding()
    paint(1, width=8)
    assert plan_for(data)[0][0]["pixel_values"].tolist() == [[0.0], [1.0]] * 2
    paint(0, width=8), paint(1)  # two images trading sizes keep the count, not the layout
    pair = Dataset.from_dict({
        "images": [[str(tmp_path / "0.png"), str(tmp_path / "1.png")]],
        "prompt": [[{"role": "user", "content": [{"type": "image", "text": None}] * 2}]],
        **{key: [vision_row()[key]] for key in ("chosen", "rejected")},
    }).cast_column("images", Sequence(ImageFeature()))
    plan = plan_for(pair, size=1)
    paint(0), paint(1, width=8)
    with pytest.raises(ValueError, match="different tokens"):
        plan[0]

    def encoded(shade):
        buffer = io.BytesIO()
        Image.new("RGB", (4, 4), (shade, 0, 0)).save(buffer, format="PNG")
        return buffer.getvalue()
    def cache():  # images the caller owns, and closes once the plan is built
        return [vision_row(images=[Image.open(io.BytesIO(encoded(shade)))], index=index)
                for index, shade in enumerate((1, 2))]
    cached = cache()
    class Stored:
        def __len__(self):
            return 2
        def __getitem__(self, index):
            return cached[index]
    class Formatted(list):  # only a Hugging Face dataset's format is read
        format = "pil"
    transformed = Dataset.from_dict({"index": [0, 1]}).with_transform(
        lambda batch: {key: [cached[index][key] for index in batch["index"]] for key in cached[0]})
    for data, formatting_func in (
            (Stored, None), (lambda: Formatted(cached), None), (lambda: transformed, None),
            (lambda: Dataset.from_dict({"index": [0, 1]}), lambda row: cached[row["index"]])):
        plan = plan_for(data(), formatting_func=formatting_func)
        for row in cached:
            row["images"][0].close()
        assert plan[0][0]["pixel_values"].tolist() == [[10.0], [20.0]] * 2, data
        cached[:] = cache()
    from unsloth_zoo.mlx.preference import create_kto_batch_plan
    kto = create_kto_batch_plan(decoding(), None, batch_size=4, kl_batch_size=4, with_kl=False, num_epochs=1,
                                dataset_order="sequential", length_policy=policy("kto", max_seq_length=66), processor=Sized(), model_config={})
    paint(0, 9), paint(1, 9)
    assert kto[0][0]["pixel_values"].tolist() == [[90.0], [91.0]] * 2

    def rewritten():  # one row object, rewritten per row
        row = vision_row()
        for shade in (3, 5):
            row["images"] = [encoded(shade)]
            yield row
    assert plan_for(rewritten())[0][0]["pixel_values"].tolist() == [[30.0], [50.0]] * 2
    image = Image.new("RGB", (4, 4))
    def repainted():  # one image, repainted per row: decoded rows keep their copies
        for shade in (3, 5):
            image.paste((shade, 0, 0), (0, 0, 4, 4))
            yield vision_row(images=[image])
    assert plan_for(repainted())[0][0]["pixel_values"].tolist() == [[30.0], [50.0]] * 2

    path = tmp_path / "scratch.png"
    def scratch():  # one file, rewritten per row: rows outside a Hugging Face dataset keep copies
        for shade in (3, 5):
            Image.new("RGB", (4, 4), (shade, 0, 0)).save(path)
            yield vision_row(images=[Image.open(path)])
    assert plan_for(scratch())[0][0]["pixel_values"].tolist() == [[30.0], [50.0]] * 2


@pytest.mark.parametrize("kind,row,message", [
    ("dpo", vision_row(chosen=[{"role": "assistant", "content": [
        {"type": "image"}, {"type": "text", "text": "yes"}]}]), "belong to the prompt"),
    ("dpo", vision_row(chosen=[{"role": "assistant", "content": [{"type": "audio"}]}]), "belong to the prompt"),
    ("dpo", vision_row(video_url="clip.mp4"), "does not place"),
    ("dpo", vision_row(images=None, image=__import__("PIL.Image").Image.new("RGB", (4, 4)), prompt=[{"role": "user", "content": [{"type": "video", "video": __import__("numpy").zeros((2, 3, 8, 8), "uint8")}]}]), "does not place"),  # noqa: E501
    ("dpo", vision_row(videos=[__import__("numpy").zeros((2, 3, 8, 8), "uint8")]), "does not place"),  # no video part
    ("dpo", vision_row(prompt=[{"role": "user", "content": [{"type": "video", "video": __import__("numpy").zeros((2, 3, 8, 8), "uint8")}]}]), "does not place"),  # noqa: E501
    ("dpo", vision_row(prompt=[{"role": "user", "content": [{"type": "video"}]}]), "or video should in content"),
    ("dpo", vision_row(chosen=[{"role": "assistant", "content": [{"type": "input_video", "input_video": "c.mp4"}]}]), "belong to the prompt"),
    ("dpo", vision_row(rejected=[{"role": "assistant", "content": [{"type": "image"}]}]),
     "belong to the prompt"),
    ("dpo", {**rows(1)[0], "image_url": "cat.png"}, "does not place"),
    ("orpo", {**rows(1)[0], "pixel_values": [[1.0]]}, "does not place"),
    ("dpo", vision_row(images=None, prompt=[{"role": "user", "content": [
        {"type": "text", "text": "hi", "pixel_values": [[1.0]]}]}]), "does not place"),
])
def test_vision_rows_refuse_media_the_cuda_path_does_not_condition_on(kind, row, message):
    from unsloth_zoo.mlx.preference import tokenize_vision_preference_row

    with pytest.raises(ValueError, match=message):
        tokenize_vision_preference_row(
            VisionProcessor(), row, length_policy=policy(kind))


@pytest.fixture
def video_prompt(monkeypatch):  # "<n>.mp4" decodes to 4 frames of shade n at 2 fps.
    import numpy as np
    import unsloth_zoo.vision_utils as vision_utils
    monkeypatch.setattr(vision_utils, "fetch_video", lambda info, **_: (np.full((4, 3, 8, 8), int(info["video"][0]), np.uint8), 2.0))
    return lambda clip, text="hi": [{"role": "user", "content": [{"type": "video", "video": clip}, {"type": "text", "text": text}]}]


def test_dpo_rows_carry_their_own_clips(video_prompt):
    from unsloth_zoo.mlx.preference import create_preference_batch_plan
    pairs = [{"prompt": video_prompt(f"{n}.mp4"), **{k: [{"role": "assistant", "content": k}] for k in ("chosen", "rejected")}} for n in (1, 2)]
    dpo = create_preference_batch_plan(pairs, None, batch_size=2, length_policy=policy(), dataset_order="sequential",
                                       grad_accum=1, processor=VisionProcessor(), model_config={})
    assert dpo._rows[1].chosen_prompt_ids.count(62) == 3 and dpo._rows[1].images.load()[0].fps == 2.0
    assert dpo[0][0]["pixel_values_videos"].tolist() == [[1.0], [2.0]] * 2
    from unsloth_zoo.mlx.preference import tokenize_vision_preference_row
    processor = VisionProcessor()
    processor._unsloth_model_type = "gemma4"
    both = tokenize_vision_preference_row(processor, dict(pairs[1], image=vision_row()["images"][0]), length_policy=policy())
    assert both.chosen_prompt_ids.count(60) == 1 and both.chosen_prompt_ids.count(62) == 3
    from PIL import Image
    for part, width in (({"type": "image"}, 4), ({"type": "image", "image": Image.new("RGB", (7, 4))}, 7)):
        row = dict(pairs[1], prompt=video_prompt("2.mp4"), image=vision_row()["images"][0])
        row["prompt"][0]["content"].insert(0, part)
        encoded = tokenize_vision_preference_row(processor, row, length_policy=policy())
        assert encoded.images.load()[0].width == width


@pytest.mark.parametrize("task", ["dpo", "kto", "grpo"])
def test_qwen25_clips_keep_their_own_speed(monkeypatch, video_prompt, task):
    import numpy as np
    import unsloth_zoo.mlx.utils as mlx_utils
    from unsloth_zoo.mlx.generate import GenerationRequest, _prepared_vlm_inputs
    from unsloth_zoo.mlx.grpo import _encode_grpo_prompt, _grpo_vision_batch
    from unsloth_zoo.mlx.preference import create_kto_batch_plan, create_preference_batch_plan

    monkeypatch.setattr(mlx_utils, "_qwen2_5_vl_spaces_video_by_time", lambda: True)

    class Processor(VisionProcessor):
        def __call__(self, videos=None, **kwargs):
            out = super().__call__(videos=videos, **kwargs)
            out["video_grid_thw"] = np.array([[3, 2, 2]] * len(videos))
            out["second_per_grid_ts"] = [float(np.asarray(clip).flat[0]) for clip in videos]
            return out

    config = {"model_type": "qwen2_5_vl", "image_token_id": 60, "video_token_id": 62,
              "vision_config": {"spatial_merge_size": 2, "tokens_per_second": 2}}
    processor = Processor()
    prompts = [video_prompt(f"{n}.mp4") for n in (1, 5)]
    answer = [{"role": "assistant", "content": "yes"}]
    options = dict(batch_size=2, grad_accum=1, processor=processor, model_config=config, dataset_order="sequential")
    if task == "grpo":
        encoded = [_encode_grpo_prompt(None, {"prompt": prompt}, processor, vision=True) for prompt in prompts]
        rollout = _prepared_vlm_inputs([
            GenerationRequest(prompt_token_ids=ids, vision_inputs=media) for ids, _, _, media in encoded
        ])
        assert rollout["second_per_grid_ts"].tolist() == [1.0, 5.0]
        ids = np.array([(*row[0], 7) for row in encoded], np.int32)
        lengths = np.array([[ids.shape[1] - 1, ids.shape[1]]] * 2)
        batch = _grpo_vision_batch(processor, config, ids, lengths, [row[1:3] for row in encoded])
    elif task == "dpo":
        rows = [{"prompt": prompt, "chosen": answer, "rejected": answer} for prompt in prompts]
        batch = create_preference_batch_plan(rows, None, length_policy=policy(), **options)[0][0]
    else:
        rows = [{"prompt": prompt, "completion": answer, "label": label} for prompt, label in zip(prompts, (True, False))]
        batch = create_kto_batch_plan(rows, None, kl_batch_size=2, num_epochs=1, length_policy=policy("kto"), **options)[0][0]
    assert "_unsloth_second_per_grid_ts" not in batch
    times = np.asarray(batch["position_ids"][0])[np.asarray(batch["input_ids"]) == 62].reshape(-1, 3)
    assert (times - times[:, :1]).tolist() == [[0, 2, 4], [0, 10, 20]] * (2 if task == "dpo" else 1)


def test_dpo_trains_and_evaluates_image_rows_on_a_vision_language_model(monkeypatch, tmp_path):
    from mlx_vlm import prompt_utils
    from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer
    monkeypatch.setattr(prompt_utils, "get_message_json", lambda *_a, **_k: None, raising=False)
    class Model(type(_tiny_model())):
        _is_vlm_model, pixels = True, []
        def __call__(self, tokens, pixel_values=None, mask=None, **kwargs):
            return Model.pixels.append(pixel_values is not None) or super().__call__(tokens)
    from datasets import Dataset
    from unsloth_zoo.mlx import preference
    readers, read_from = [], preference._dataset_image_reader
    monkeypatch.setattr(preference, "_dataset_image_reader",
                        lambda *args: readers.append(read_from(*args)) or readers[-1])
    data = [vision_row(), rows(1)[0]]
    split = Dataset.from_list([vision_row()])  # read back by eval; the train list is held
    processor = VisionProcessor()
    processor.tokenizer = SpecialTokenizer()
    processor.tokenizer.image_token_id = 60
    run = MLXDPOTrainer(Model(), Tokenizer(), data, eval_dataset=split, processor=processor,
                        args=MLXDPOConfig(**_generation_common(tmp_path, reference_free=True)))
    run.args.include_num_input_tokens_seen = "non_padding"
    calls = []
    assert _run_generation_trainer(run, monkeypatch, calls)["train_steps"] == 1 and sum(Model.pixels) == 2
    request = calls[0]["requests"][-1]
    assert request.vision_inputs["pixel_values"].tolist() == [[4.0]]
    assert request.prompt_token_ids[0] == processor.tokenizer.bos_token_id
    assert request.vision_inputs["token_type_ids"].tolist() == [[int(i in (60, 61)) for i in request.prompt_token_ids]]
    assert [reader is not None for reader in readers] == [False, True]
    guard, tokens = run._compile_shape_guard_report, run.state.num_input_tokens_seen
    assert (guard.action, guard.reason) == ("not_applicable", "vlm_compile_unqualified")
    assert tokens > 0 and run._compile_decision is not None


def kto_vision_row(completion, label=True):
    from PIL import Image
    return {"images": [Image.new("RGB", (4, 4))], "prompt": [{"role": "user", "content": "hi"}],
            "completion": [{"role": "assistant", "content": completion}], "label": label}


def test_a_vision_kto_plan_follows_trls_vision_collator():
    import mlx.core as mx
    from unsloth_zoo.mlx.preference import _with_trl_image_parts, create_kto_batch_plan, precompute_reference_logps

    encode = lambda text: tuple(Tokenizer().encode(text))
    prompt = (*encode("<user>"), 60, 61, *encode("hi<assistant>"))  # placed as TRL does
    answers = [encode("yes"), encode("plain"), encode("noooo")]
    text = {"images": [], "prompt": "q", "completion": "plain", "label": False}

    def plan(dataset, max_length=len(prompt) + 3, **options):
        return create_kto_batch_plan(
            dataset, None, batch_size=3, kl_batch_size=2, num_epochs=1, grad_accum=1, dataset_order="sequential",
            length_policy=policy("kto", max_length=max_length, max_prompt_length=4, max_seq_length=max_length + 2),
            processor=VisionProcessor(), model_config={}, **options)

    made = plan([kto_vision_row("yes"), text, kto_vision_row("noooo", False)])
    # No BOS or EOS is added; max_length cuts the whole sequence, keeping its start.
    assert [(row.prompt_ids, row.completion_ids) for row in made.rows] == [
        (prompt, answers[0]), (encode("q"), answers[1]), (prompt, answers[2][:3])]
    # KL pairs roll within the batch, not within kl_batch_size chunks.
    assert [row.kl for row in made.rows] == [
        prompt + answers[2][:3], encode("q") + answers[0], prompt + answers[1][:3]]
    batch, _, _, labels, *_, kl = made[0]
    assert batch["pixel_values"].tolist() == kl["pixel_values"].tolist() == [[4.0]] * 2
    assert labels.tolist() == [True, False, False]
    assert [sum(row) for part in (batch, kl) for row in part["token_type_ids"].tolist()] == [2, 0, 2, 2, 0, 2]
    assert [ids[:len(row.kl)] for ids, row in zip(kl["input_ids"].tolist(), made.rows)] == [list(row.kl) for row in made.rows]
    single = plan([{**text, "image": kto_vision_row("")["images"][0], "prompt": "<img>q"}], with_kl=False)
    assert single.rows[0].prompt_ids == (60, 61, *encode("q")) and single[0][0]["pixel_values"].size
    turns = plan([{**kto_vision_row("yes"), "prompt": [{"role": "user", "content": "hi"}, *tail]} for tail in (  # as TRL 1.13
        [{"role": "assistant", "content": "r"}], [{"role": "assistant", "tool_calls": []}, {"role": "tool", "content": "r"}])],
        max_length=64, with_kl=False)
    assert [row.completion_ids for row in turns.rows] == [encode("<assistant>yes"), encode("yes")]
    text_part = lambda text: {"type": "text", "text": text}
    parts = _with_trl_image_parts({**kto_vision_row("yes"), "prompt": [{"role": "system", "content": "s"}, *({"role": "user", "content": t} for t in ("hi", "u"))]})
    assert [m["content"] for m in parts["prompt"] + parts["completion"]] == [
        [text_part("s")], [{"type": "image"}, text_part("hi")], [text_part("u")], [text_part("yes")]]
    scorer = types.SimpleNamespace(forward=lambda _, batch, n: mx.full(batch["input_ids"].shape[:1], float("pixel_values" in batch)))
    assert precompute_reference_logps(made, None, scorer, batch_size=3).tolist() == [[1, 1]] * 3
    with pytest.raises(ValueError, match="row 0 .* no completion token"):
        plan([kto_vision_row("yes")], max_length=len(prompt))
    shared = {}
    late = plan([dict(prompt="q", completion="plain", label=False), kto_vision_row("yes"), kto_vision_row("no", False)],
                formatting_func=lambda row: shared.update(row) or shared)
    assert late.rows[0].completion_ids == answers[1]
    assert late.rows[1].kl == prompt + answers[1][:3]
    assert late[0][-1]["pixel_values"].tolist() == [[4.0]] * 2


def test_a_surveyed_vision_kto_plan_compacts_like_its_text_layout():
    # KTO admission sizes a batch by its labels' row count, even with a surveyed vision family.
    from unsloth_zoo.mlx.preference import create_kto_batch_plan

    def admitted(sizes):
        made = create_kto_batch_plan(
            [kto_vision_row("y" * size, label=size != 4) for size in sizes], None, batch_size=4, kl_batch_size=4,
            num_epochs=1, grad_accum=1, length_policy=policy("kto", max_length=160, max_prompt_length=8, max_seq_length=162),  # noqa: E501
            processor=VisionProcessor(), model_config={})
        made.configure_cce_compaction()
        text = list(made._cce_capacities.values())
        made.ensure_descriptors()
        made.configure_cce_compaction()
        assert list(made._cce_capacities.values()) == text and all(len(family) == 6 for family, _ in made._cce_capacities)  # noqa: E501
        return text
    # 159 next-token positions x 4 rows: 512 slots per half fit under that grid, 768 do not.
    assert admitted((150, 100, 100, 4)) == [(512, 512)] and admitted((150, 150, 150, 150)) == []


def test_a_vision_kto_row_keeps_the_whole_length_budget():
    from unsloth_zoo.mlx.preference import create_kto_batch_plan, resolve_preference_length_policy

    encode = lambda text: tuple(Tokenizer().encode(text))
    prompt = (*encode("<user>"), 60, 61, *encode("hi<assistant>"))
    args = types.SimpleNamespace(max_length=None, max_prompt_length=4, append_eos=True)
    with pytest.warns(RuntimeWarning, match="special token"):
        length_policy = resolve_preference_length_policy(
            "kto", args, max_seq_length=len(prompt) + 1, tokenizer=VisionProcessor().tokenizer)

    def build(rows):
        return create_kto_batch_plan(
            rows, None, batch_size=1, kl_batch_size=1, num_epochs=1, grad_accum=1, with_kl=False,
            length_policy=length_policy, processor=VisionProcessor(), model_config={})
    # TRL's vision collator adds no special token past max_length, so none is reserved.
    assert build([kto_vision_row("yes")]).rows[0].completion_ids == encode("yes")[:1]
    assert build([{"prompt": "q", "completion": "a", "label": True}]).rows[0].completion_ids


def test_a_vision_kto_batch_scores_its_kl_rows_in_their_own_forward():
    import numpy as np
    import mlx.core as mx
    from unsloth_zoo.mlx.preference import (
        ReferencePolicy, make_kto_loss_fn, resolve_preference_objective)

    objective = resolve_preference_objective("kto", beta=0.5, loss_type="kto")
    ids, *rest = kto_plan([{"prompt": f"p{i}", "completion": ("a", "bc", "def")[i],
                            "label": i != 1} for i in range(3)])[0]

    class Scaled(TinyModel):
        scale = 1.0
        def __call__(self, tokens):
            return super().__call__(tokens) * self.scale

    sizes = []

    class ScaledVision(VisionModel, Scaled):
        def __call__(self, tokens, *args, **kwargs):
            sizes.append(tokens.shape[0])
            return super().__call__(tokens, *args, **kwargs)

    models = [(Scaled(), ScaledVision()) for _ in range(2)]
    for text, vision in models:
        vision.embedding, vision.output = text.embedding, text.output

    def run(side, batch, *kl):
        policy, reference = (pair[side] for pair in models)
        # Shifted so the clamp keeps the raw KL estimate in the stats.
        fn = make_kto_loss_fn(objective, reference_policy=ReferencePolicy(model=reference), kl_mean=lambda kl: kl + 100)

        def loss(scale):
            policy.scale = scale
            return fn(policy, batch, *rest, *kl)[0]

        # KL rows add nothing to the gradient, as under TRL's no_grad.
        gradient = mx.grad(loss)(mx.array(1.5))
        policy.scale = 1.5
        return [*fn(policy, batch, *rest, *kl)[::2], gradient]

    half = lambda rows: {"input_ids": rows, "pixel_values": "pixels"}
    text, vision = run(0, ids), run(1, half(ids[:3]), None, None, None, half(ids[3:]))
    assert sizes and set(sizes) == {3}
    for expected, got in zip(text, vision):
        assert np.allclose(np.asarray(got.tolist()), np.asarray(expected.tolist()), rtol=1e-5)
    assert float(text[-1]) != 0


@pytest.mark.parametrize("mode, seen", [("all", 132), ("non_padding", 94)])
def test_kto_trains_and_evaluates_image_rows_on_a_vision_language_model(monkeypatch, tmp_path, mode, seen):
    from mlx_vlm import prompt_utils
    from unsloth_zoo.mlx.trainer import MLXKTOConfig, MLXKTOTrainer
    monkeypatch.setattr(prompt_utils, "get_message_json", lambda *_a, **_k: None, raising=False)
    class Model(type(_tiny_model())):
        _is_vlm_model, pixels = True, []
        def __call__(self, tokens, pixel_values=None, mask=None, **kwargs):
            return Model.pixels.append(pixel_values is not None) or super().__call__(tokens)
    from datasets import Dataset
    from unsloth_zoo.mlx import preference
    readers, read_from = [], preference._dataset_image_reader
    monkeypatch.setattr(preference, "_dataset_image_reader", lambda *a: readers.append(read_from(*a)) or readers[-1])
    split = Dataset.from_list([vision_row()])
    run = MLXKTOTrainer(  # KTO's length budget reads the processor's inner tokenizer.
        Model(), VisionProcessor(), [kto_vision_row("yes"), kto_vision_row("no", False)],
        eval_dataset=split, args=MLXKTOConfig(**_generation_common(
            tmp_path, generate_during_eval=False, precompute_ref_log_probs=True)))
    run.args.include_num_input_tokens_seen = mode
    assert _run_generation_trainer(run, monkeypatch, [])["train_steps"] == 1
    # Both halves count: 2 x 2 x 33 positions, 94 of them not padding.
    assert run.state.num_input_tokens_seen == seen
    assert sum(Model.pixels) == 8 and [reader is not None for reader in readers] == [False, True]


def test_cpo_trains_and_evaluates_text_rows_on_a_vision_language_model(monkeypatch, tmp_path):
    from mlx_vlm import prompt_utils
    from unsloth_zoo.mlx.trainer import MLXCPOConfig, MLXCPOTrainer
    monkeypatch.setattr(prompt_utils, "get_message_json", lambda *_a, **_k: None, raising=False)
    class Model(type(_tiny_model())):
        _is_vlm_model = True
        def __call__(self, tokens, pixel_values=None, mask=None, **kwargs):
            return super().__call__(tokens)
    class Bypassed(Tokenizer):
        def encode(self, *args, **kwargs):
            raise AssertionError("tokenized outside the processor")
    def run(data):
        trainer = MLXCPOTrainer(
            Model(), Bypassed(), data, eval_dataset=data, processor=VisionProcessor(),
            args=MLXCPOConfig(**_generation_common(tmp_path, generate_during_eval=False)))
        return trainer, _run_generation_trainer(trainer, monkeypatch, [])
    trainer, result = run(rows(2))
    assert result["train_steps"] == 1
    assert any("eval_loss" in entry for entry in trainer.state.log_history)
    assert run([vision_row(), rows(1)[0]])[1]["train_steps"] == 1


@pytest.mark.parametrize("sampler_kl,entropy", [(kl, entropy) for kl in (None, "k1", "k3") for entropy in (None, (0.5, 0.05))])  # noqa: E501
@pytest.mark.parametrize("loss_type", ["grpo", "bnpo", "dr_grpo", "dapo", "cispo", "sapo", "vespo", "luspo", "reinforce"])  # noqa: E501
@pytest.mark.parametrize("level,beta,with_old,delta,trl1,per_token_adv", [
    ("token", 0.0, False, None, None, False), ("token", 0.04, True, 1.3, None, False), ("sequence", 0.04, True, None, None, False),
    ("token", 0.04, True, None, -0.1, False), ("sequence", 0.04, True, None, 0.0, False),
    ("token", 0.04, True, 1.3, -0.1, True), ("sequence", 0.04, True, None, None, True),
])
def test_grpo_loss_gradient_and_metrics_match_unsloth_cuda(loss_type, level, beta, with_old, delta, trl1, per_token_adv, sampler_kl, entropy):  # noqa: E501
    import inspect
    import numpy as np
    import torch
    import mlx.core as mx
    from unsloth_zoo.rl_replacements import grpo_compute_loss, grpo_entropy_bonus_weights
    from unsloth_zoo.mlx.grpo import GRPOObjective, _reduce, entropy_terms, grpo_metric_names, grpo_stats, grpo_terms

    gamma_weights, mlx_trl1 = None, dict(use_bias_correction_kl=True, off_policy_mask_threshold=trl1, kl_cap="linear" if trl1 else "none") if trl1 is not None else {}  # noqa: E501
    helper = getattr(pytest.importorskip("trl.trainer.grpo_trainer").GRPOTrainer, "get_off_policy_mask", None) if trl1 is not None else None  # noqa: E501
    if trl1 is not None and (helper is None or "nan_to_num" not in inspect.getsource(helper)):
        pytest.skip(reason="this TRL's get_off_policy_mask is missing or counts NaN tokens")
    cuda_trl1 = dict(mlx_trl1, get_off_policy_mask=helper) if mlx_trl1 else {}
    if loss_type == "vespo":
        pytest.importorskip("trl", minversion="1.0")
        from trl.trainer.grpo_trainer import GRPOTrainer
        gamma_weights = GRPOTrainer.get_gamma_weights
    g = torch.Generator().manual_seed(0)
    rows, width, k, spg, items = 4, 6, 2, 3, 17.0
    new = torch.randn(rows, width, generator=g) * 0.3 - 2
    old = new + 0.5 * torch.randn(rows, width, generator=g)
    ref = new + 0.3 * torch.randn(rows, width, generator=g)
    ref[1, 0], ref[0, 0] = new[1, 0] + 100, new[0, 0] + 4  # past the log-ratio clamp, and past the k3 clamp only
    old[1, 1], old[1, 3] = new[1, 1] - 25, new[1, 3] + 19  # torch 2.14's clamp passes no gradient at 20 itself
    mask = (torch.rand(rows, width, generator=g) > 0.3).float()
    mask[:, 0], mask[2] = 1, 0  # row 2 is a truncated row TRL masked
    mask[1, 1] = mask[1, 3] = 1
    adv = torch.randn(rows, generator=g)
    adv[3] = 0.0
    if per_token_adv:
        adv = adv[:, None] + torch.randn(rows, width, generator=g)
    adv_t = adv if per_token_adv else adv[:, None]
    sampling = None
    if sampler_kl and with_old and (level == "token") == (sampler_kl == "k1"):
        sampling = new + 0.4 * torch.randn(rows, width, generator=g)
        sampling[0, 1], sampling[1, 2], sampling[3, 3] = float("nan"), new[1, 2] - 40, new[3, 3] + 40  # noqa: E501
        mask[0, 1] = mask[1, 2] = mask[3, 3] = 1
    eps_high = 1.1 if loss_type == "cispo" else 0.28
    custom = dict(sapo_temperature_pos=0.9, sapo_temperature_neg=1.2, vespo_k_pos=1.5, vespo_lambda_pos=2.5, vespo_k_neg=2.5,  # noqa: E501
                  vespo_lambda_neg=1.5, **(dict(sampler_kl_coef=0.3, sampler_kl_estimator=sampler_kl) if sampler_kl else {}))  # noqa: E501
    ent, (quantile, entropy_coef) = torch.rand(rows, width, generator=g).requires_grad_(), entropy or (1.0, 0.0)
    entropy_mask = (ent * mask >= torch.quantile(ent[mask.bool()], 1 - quantile)) & mask.bool() if entropy else None
    leaf = new.clone().requires_grad_()
    loss, length, kl, _, _, cuda_coef, _ = grpo_compute_loss(
        ref, leaf, old if with_old else None, sampling, torch.zeros(rows, width, dtype=torch.long),
        mask, beta, adv, loss_type=loss_type, epsilon_low=0.2, epsilon_high=eps_high, delta=delta,
        importance_sampling_level=level, max_completion_length=8, num_items_in_batch=items,
        current_gradient_accumulation_steps=k, steps_per_generation=spg, get_gamma_weights=gamma_weights, entropy_mask=entropy_mask, **custom, **cuda_trl1,  # noqa: E501
    )
    loss = loss + (ent * grpo_entropy_bonus_weights(mask, entropy_mask, entropy_coef, dict(loss_type=loss_type, current_gradient_accumulation_steps=k), trl_version="1.18.2")).sum()  # noqa: E501
    loss.backward()
    objective = GRPOObjective(loss_type, beta, 0.2, eps_high, delta, level, max_completion_length=8, top_entropy_quantile=quantile, entropy_coef=entropy_coef, **custom, **mlx_trl1)  # noqa: E501
    as_mx = lambda t: mx.array(t.detach().numpy())  # noqa: E731
    A, M, O, R = as_mx(adv), as_mx(mask), as_mx(old) if with_old else None, as_mx(ref)
    S, E = None if sampling is None else as_mx(sampling), as_mx(ent)
    bonus = lambda entropies: entropy_terms(objective, entropies, M) if entropy else (None, 0.0)  # noqa: E731

    def scaled(values):
        per_token, *_ = grpo_terms(objective, values, A, M, old=O, ref=R, sampling=S, entropy_mask=bonus(E)[0])
        return _reduce(objective, per_token, M, mx.array([float(spg), items])) + bonus(E)[1]

    assert scaled(as_mx(new)).item() == pytest.approx(k * loss.item(), rel=1e-5, abs=1e-7)
    grad = np.array(mx.grad(scaled)(as_mx(new)))
    assert np.abs(leaf.grad.numpy()).max() > 0
    assert np.allclose(grad, k * leaf.grad.numpy(), rtol=1e-4, atol=1e-7)
    assert not entropy or np.allclose(np.array(mx.grad(lambda e: bonus(e)[1])(E)), k * ent.grad.numpy(), rtol=1e-5, atol=1e-8)  # noqa: E501
    _, mx_kl, coef_1, _ = grpo_terms(objective, as_mx(new), A, M, old=O, ref=R)
    stats = np.array(grpo_stats(objective, mx_kl, coef_1, A, M, E if entropy else None))
    mean = lambda x: (x.float().mean() if x.shape[1] == 1 else (x * mask).sum() / mask.sum()).item()  # noqa: E731
    low, high = (cuda_coef < 0.8) & (adv_t < 0), (cuda_coef > 1.28) & (adv_t > 0)
    expected = {"cispo": [mean((cuda_coef > eps_high) & (adv_t > 0))], "sapo": [], "vespo": [], "reinforce": []}
    expected = expected.get(loss_type, [mean(low), mean(high), mean(low | high)]) + ([(ent * mask).sum().item() / mask.sum().item()] if entropy else [])  # noqa: E501
    assert len(stats) == len(grpo_metric_names(objective)) + 1 and stats == pytest.approx([kl.item(), length.item(), *expected, 1.0], rel=1e-5, abs=1e-7)  # noqa: E501



@pytest.mark.parametrize("loss_type,level,mode,clip,old", [
    *((loss_type, "token", "token_truncate", (0.0, 2.0), "bypass") for loss_type in ("grpo", "bnpo", "dr_grpo", "dapo", "cispo", "sapo")),  # noqa: E501
    ("grpo", "sequence", "token_truncate", (0.0, 2.0), "bypass"), ("luspo", "sequence", "token_truncate", (0.0, 2.0), "bypass"),  # noqa: E501
    *(("reinforce", "token", f"{level}_{kind}", {"geometric_mask": (None, 2.0), "sequence_mask": (0.5, None)}.get(f"{level}_{kind}", (0.5, 2.0)), "bypass")  # noqa: E501
      for level in ("token", "sequence", "geometric") for kind in ("truncate", "mask")),
    *(("grpo", "token", mode, (0.5, 2.0), "scored") for mode in ("token_mask", "sequence_truncate", "sequence_mask", "geometric_mask")),  # noqa: E501
    *((loss_type, "token", "token_truncate", (0.0, 2.0), "scored") for loss_type in ("dapo", "cispo", "sapo", "reinforce", "vespo")),  # noqa: E501
    ("luspo", "sequence", "token_mask", (0.5, 2.0), "scored"), ("vespo", "token", "token_mask", (0.5, 2.0), "scored"),
    ("reinforce", "token", "geometric_truncate", (0.5, 2.0), "aligned"), ("dapo", "token", "token_mask", (0.5, 2.0), "aligned"),  # noqa: E501
])
@pytest.mark.parametrize("rs,retained,cap", [(None, False, "linear"), (rs := ("token_k3,seq_mean_k1", "0.3,0.75_1.45"), False, "clamp"), (rs, True, "none")])  # verl rollout rejection, rows rejected in part and whole  # noqa: E501
def test_grpo_rollout_weights_match_unsloth_cuda(loss_type, level, mode, clip, old, rs, retained, cap):
    import dataclasses, numpy as np, torch, mlx.core as mx  # noqa: E401
    from unsloth_zoo.rl_replacements import grpo_compute_loss, grpo_entropy_bonus_weights, grpo_parse_rollout_rs, grpo_rollout_old_fill_unscored
    from unsloth_zoo.mlx.grpo import GRPOObjective, _reduce, entropy_terms, grpo_rollout_rs_keep, grpo_stats, grpo_terms
    from unsloth_zoo.mlx.grpo import parse_rollout_rs
    gamma = pytest.importorskip("trl", minversion="1.0") and pytest.importorskip("trl.trainer.grpo_trainer").GRPOTrainer.get_gamma_weights if loss_type == "vespo" else None  # noqa: E501
    g = torch.Generator().manual_seed(1)
    rows, width, k, spg, items = 4, 6, 2, 3, 17.0
    new, (rollout, ref) = torch.randn(rows, width, generator=g) * 0.3 - 2, torch.randn(2, rows, width, generator=g) * 0.5
    rollout, ref, eps_high = new + rollout, new + ref, 1.1 if loss_type == "cispo" else 0.28
    rollout[1, 1], rollout[1, 3], rollout[2, 2] = new[1, 1] - 100, new[1, 3] + 30, new[2, 2] - 0.9  # noqa: E501
    mask, adv, leaf = (torch.rand(rows, width, generator=g) > 0.3).float(), torch.randn(rows, generator=g), new.clone().requires_grad_()  # noqa: E501
    mask[:, 0] = mask[1, 1] = mask[1, 3] = mask[2, 2] = mask[0, 2] = mask[3, 1] = 1
    ref[0, 0] = new[0, 0] + 3.0
    pi_old = {"bypass": rollout.clone(), "scored": new + 0.2 * torch.randn(rows, width, generator=g), "aligned": new}[old]
    pi_old[0, 2], pi_old[3, 1] = (math.nan, -math.inf) if old == "bypass" else (pi_old[0, 2], pi_old[3, 1])  # unscored: ratio 1, no sampler KL  # noqa: E501
    filled, unscored = grpo_rollout_old_fill_unscored(pi_old, new) if old == "bypass" else (pi_old, None)
    weights = dict(vllm_importance_sampling_mode=mode, vllm_importance_sampling_clip_min=clip[0], vllm_importance_sampling_clip_max=clip[1])  # noqa: E501
    cuda = dict(rollout_logps_as_old=True) if old == "bypass" else dict(use_vllm=True, vllm_importance_sampling_correction=True)  # noqa: E501
    loss, _, cuda_kl, *_ = grpo_compute_loss(
        ref, leaf, filled, filled.masked_fill(unscored, math.nan) if old == "bypass" else rollout, torch.zeros(rows, width, dtype=torch.long), mask, 0.04, adv,  # noqa: E501
        loss_type=loss_type, epsilon_low=0.2, epsilon_high=eps_high, delta=3.0, importance_sampling_level=level, max_completion_length=8,  # noqa: E501
        num_items_in_batch=items, current_gradient_accumulation_steps=k, steps_per_generation=spg, get_gamma_weights=gamma, sampler_kl_coef=0.3 * (old == "bypass"), rollout_rs=rs and grpo_parse_rollout_rs(*rs), rollout_rs_retained=retained, kl_cap=cap, **weights, **cuda)  # noqa: E501
    loss.backward()
    objective = GRPOObjective(loss_type, 0.04, 0.2, eps_high, 3.0, level, rollout_rs_retained=retained, kl_cap=cap, max_completion_length=8, rollout_logps_as_old=old == "bypass", importance_sampling_correction=True, rollout_metrics=True, sampler_kl_coef=0.3 * (old == "bypass"), rollout_rs=rs and parse_rollout_rs(*rs), **weights)  # noqa: E501
    A, M, O, R, S = (mx.array(t.detach().numpy()) for t in (adv, mask, pi_old, ref, rollout))
    keep = lambda values: grpo_rollout_rs_keep(objective, values, M, None if old == "aligned" else O, S + float(old == "bypass"))  # noqa: E731
    terms = lambda values: grpo_terms(objective, values, A, M, old=None if old == "aligned" else O, ref=R, sampling=S + float(old == "bypass"), rs_keep=keep(values))[0]  # bypass batches ignore it  # noqa: E501, E731
    scaled = lambda values: _reduce(objective, terms(values), M, mx.array([float(spg), items]), keep=keep(values))  # noqa: E731
    assert np.isfinite(loss.item()) and scaled(mx.array(new.numpy())).item() == pytest.approx(k * loss.item(), rel=1e-5, abs=1e-7)  # noqa: E501
    assert np.allclose(np.array(mx.grad(scaled)(mx.array(new.numpy()))), k * leaf.grad.numpy(), rtol=1e-4, atol=1e-7)
    assert rs is None or 0 < np.array(kept := keep(mx.array(new.numpy()))).mean() < 1
    if rs:
        bonus = lambda e: entropy_terms(dataclasses.replace(objective, entropy_coef=0.1), e, M, keep=kept)[1]  # noqa: E731
        counted, dropped = torch.from_numpy(np.array(kept)) if retained else torch.ones(rows, width), ~torch.from_numpy(np.array(kept))
        want = grpo_entropy_bonus_weights(mask * counted, None, 0.1, dict(loss_type=loss_type, current_gradient_accumulation_steps=k), trl_version="1.18.2").masked_fill(dropped, 0)  # noqa: E501
        assert np.allclose(np.array(mx.grad(bonus)(M)), k * want.numpy(), rtol=1e-5, atol=1e-8)
    run = lambda kept: grpo_terms(objective, mx.array(new.numpy()), A, M, old=None if old == "aligned" else O, ref=R, sampling=S + float(old == "bypass"), rs_keep=kept)  # noqa: E501, E731
    (_, kl, coef_1, rollout), full = run(keep(mx.array(new.numpy()))), run(None)[3]
    assert grpo_stats(objective, kl, coef_1, A, M)[0].item() == pytest.approx(cuda_kl.item(), rel=1e-5)
    assert (rollout is None) == (full is None) and (rs is None or full is None or np.array_equal(np.array(rollout[2]), np.where(np.array(keep(mx.array(new.numpy()))), np.array(full[2]), 0)))  # noqa: E501


def test_grpo_rollout_rejection_parses_and_warns_as_unsloth_cuda(monkeypatch, tmp_path):
    from unsloth_zoo.rl_replacements import grpo_parse_rollout_rs
    from unsloth_zoo.mlx.grpo import GRPOObjective, grpo_objective, grpo_retained_rs, make_grpo_loss_fn
    from unsloth_zoo.mlx.grpo import parse_rollout_rs
    from unsloth_zoo.mlx.trainer import MLXGRPOConfig, MLXGRPOTrainer
    config = MLXGRPOConfig(loss_type="dapo")
    for spec in (("", ""), ("token_k3, seq_mean_k1,token_k3", "2.0, 0.5_1.5"), ("seq_max_k2", "3"), ("seq_sum_k1", "4")):
        assert parse_rollout_rs(*spec) == grpo_parse_rollout_rs(*spec)
    for spec in (("token_k4", "1"), ("token_k3", ""), ("token_k3,seq_mean_k1", "1,2,3"), ("seq_mean_k1", "2_1"), ("token_k2", "0.5_1"), ("token_k3", "-1")):  # noqa: E501
        pytest.raises(ValueError, parse_rollout_rs, *spec)
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS", "token_k3"), monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS_THRESHOLD", "2")
    assert grpo_objective(MLXGRPOConfig(loss_type="grpo")).rollout_rs == (rs := (("token_k3", None, 2.0),))
    with pytest.warns(UserWarning, match="ROLLOUT_RS needs"):
        make_grpo_loss_fn(GRPOObjective("grpo", rollout_rs=rs, rollout_logps_as_old=False))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        make_grpo_loss_fn(GRPOObjective("grpo", rollout_rs=rs, rollout_logps_as_old=True))
    assert not [w for w in caught if "ROLLOUT_RS" in str(w.message)]
    objective = lambda loss_type="dapo", correct=True, **kw: grpo_objective(MLXGRPOConfig(loss_type=loss_type), importance_sampling=correct, **kw)  # noqa: E501, E731
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE", "kept"), pytest.raises(ValueError, objective)
    assert (objective(correct=False).rollout_rs_retained, objective(correct=False).kl_cap) == (False, "clamp")
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE", " Retained "), monkeypatch.setenv("UNSLOTH_GRPO_KL_CAP", "Linear")
    assert objective().kl_cap == "linear" and [grpo_retained_rs(config, objective(kind)) for kind in ("dapo", "grpo")] == [rs, None]
    with pytest.raises(ValueError, match="not rollout_logprobs_as_old"): grpo_retained_rs(config, objective("cispo", False, rollout_logps_as_old=True))  # noqa: E501, E701
    with pytest.raises(ValueError, match="sample weights"): grpo_retained_rs(MLXGRPOConfig(zero_variance_exclude=True, loss_type="bnpo"), objective("bnpo"))  # noqa: E501, E701
    trainer = MLXGRPOTrainer(_tiny_model(), DecodingTokenizer(), _grpo_rows(), args=_grpo_config(tmp_path, loss_type="dapo", vllm_importance_sampling_correction=True), reward_funcs=len)  # noqa: E501
    assert (plan := trainer._create_grpo_plan(trainer.train_dataset, None, 1)).retained_rs == rs and plan.with_old_logps and not plan._first_pass_slots  # noqa: E501
    monkeypatch.setenv("UNSLOTH_GRPO_KL_CAP", "tight"), pytest.raises(ValueError, objective)


@pytest.mark.parametrize("loss_type", ["dapo", "cispo", "vespo"])
def test_grpo_eval_normalizes_by_the_tokens_it_keeps(loss_type):
    import mlx.core as mx
    from unsloth_zoo.mlx.grpo import GRPOObjective, make_grpo_eval_fn, parse_rollout_rs

    def model(ids):
        return mx.zeros((*ids.shape, 2))

    evaluate = make_grpo_eval_fn(GRPOObjective(
        loss_type, beta=0, importance_sampling_correction=True,
        rollout_rs=parse_rollout_rs("token_k1", "0.5_2"), rollout_rs_retained=True,
    ))

    def loss(logps):
        n = len(logps)
        return evaluate(model, mx.zeros((1, n + 1), mx.int32), mx.array([[1, n + 1]]),
                        mx.array([1., n]), mx.ones((1,)), mx.ones((1,)),
                        None, None, None, None, None, mx.array([logps]))[0].item()

    aligned = -math.log(2)
    assert loss([aligned]) != 0
    assert loss([aligned, -10.]) == pytest.approx(loss([aligned]))
    assert loss([-10.]) == 0


@pytest.mark.parametrize("masked", [False, True])
def test_grpo_retained_count_is_the_tokens_the_loss_keeps(monkeypatch, masked):
    import numpy as np, torch  # noqa: E401
    from unsloth_zoo.mlx import generate as generate_module, grpo
    from unsloth_zoo.rl_replacements import grpo_parse_rollout_rs, grpo_rollout_rs_keep
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, tokenizer, requests, defaults=None: [types.SimpleNamespace(
        token_ids=[1] * (1 + row % 3), finish_reason="stop" if row % 2 else "length", logprob_array=grpo.mx.arange(1 + row % 3 + row % 2) * -1.0 - row) for row in range(len(requests))])  # noqa: E501
    spec = ("token_k1,seq_mean_k2", "0.05_20,4")
    plan = grpo.create_grpo_batch_plan(
        [{"prompt": "a" * (index + 1)} for index in range(2)], DecodingTokenizer(), num_generations=3, batch_size=2, steps_per_generation=3,
        num_iterations=1, grad_accum=3, sampling=grpo.GRPOSampling(max_tokens=3), max_seq_length=12, shuffle=False, num_batches=3, skip_zero_advantage=True,  # noqa: E501
        mask_truncated_completions=masked, sampler_logprobs=True, retained_rs=grpo.parse_rollout_rs(*spec))
    plan.bind(TinyModel(), [lambda completions, **_: [0.0] * len(completions)], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))  # noqa: E501
    kept = total = 0
    for micro in [plan.materialize(index) for index in range(3)]:
        old, sampling = (torch.from_numpy(np.array(micro[slot])) for slot in (5, -1))
        mask = torch.from_numpy(np.array(grpo._response_mask(micro[0][:, 1:], micro[1]) * micro[4][:, None])).float()
        kept, total = kept + (grpo_rollout_rs_keep(old - sampling, mask, grpo_parse_rollout_rs(*spec)) & (mask > 0)).sum().item(), total + mask.sum().item()  # noqa: E501
        assert old[mask > 0].all()
    assert micro[2][1].item() == kept and 0 < kept < total


def test_grpo_token_advantages_keep_sequence_ratio_out_of_rollout_metrics():
    import torch
    import mlx.core as mx
    from unsloth_zoo.mlx.grpo import GRPOObjective, grpo_terms
    from unsloth_zoo.rl_replacements import grpo_compute_loss, grpo_rollout_as_old_ratio_metrics

    # The two policy gradients differ, but the geometric mean is one row weight.
    new = torch.tensor([[-1.0, -3.0]])
    old = torch.full_like(new, -2.0)
    mask = torch.ones_like(new)
    adv = torch.tensor([[1.0, -1.0]])
    opts = dict(importance_sampling_level="sequence", rollout_logps_as_old=True)
    coef = grpo_compute_loss(
        None, new, old, None, torch.zeros_like(mask, dtype=torch.long), mask, 0.0, adv,
        loss_type="grpo", max_completion_length=2, **opts,
    )[5]
    torch.testing.assert_close(coef, torch.ones(1, 1))
    assert grpo_rollout_as_old_ratio_metrics(coef, mask, new - old) == (None, None)

    objective = GRPOObjective("grpo", 0.0, **opts)
    n, a, m, o = (mx.array(t.numpy()) for t in (new, adv, mask, old))
    _, _, ratio, rollout = grpo_terms(objective, n, a, m, old=o)
    assert ratio.shape == (1, 1) and ratio.item() == pytest.approx(1.0)
    assert rollout is None


@pytest.mark.parametrize("old,mode,clip,level", [
    ("scored", "token_mask", (None, 1.2), "token"), ("scored", "token_truncate", (0.0, 2.0), "token"),
    ("scored", "sequence_truncate", (0.5, 3.0), "sequence"), ("aligned", "token_truncate", (0.0, 2.0), "token"),
    ("bypass", "token_truncate", (0.0, 2.0), "token"), ("scored", "geometric_truncate", (0.5, 3.0), "token"),
    ("bypass", "token_truncate", (0.0, 2.0), "sequence"),
])
def test_grpo_rollout_mismatch_metrics_match_unsloth_cuda(monkeypatch, tmp_path, old, mode, clip, level):
    import numpy as np, torch, mlx.core as mx, unsloth_zoo.rl_replacements as cuda  # noqa: E401
    from unsloth_zoo.mlx.grpo import GRPOObjective, grpo_layout_options, grpo_objective, grpo_rollout_stats, grpo_terms, make_grpo_loss_fn  # noqa: E501
    from unsloth_zoo.mlx.trainer import _empty_preference_stats, _pool_stats
    weights = dict(vllm_importance_sampling_mode=mode, vllm_importance_sampling_clip_min=clip[0], vllm_importance_sampling_clip_max=clip[1])  # noqa: E501
    objective = GRPOObjective("grpo", 0.0, importance_sampling_level=level, rollout_logps_as_old=old == "bypass", importance_sampling_correction=old != "bypass", **weights)  # noqa: E501
    metrics = lambda r: {k: v for k, v in {**cuda.grpo_rollout_mismatch_metrics(r[:28]), **cuda.grpo_rollout_bucket_metrics(r[28:])}.items()}  # noqa: E501, E731
    loss_fn = make_grpo_loss_fn(objective)  # the loss's stats: its means and their count, the sums, then the maxima

    def micro(new, sampling, pi_old, mask, adv, entropies):
        out = cuda.grpo_compute_loss(
            pi_old, new, pi_old, None if old == "bypass" else sampling, torch.zeros(mask.shape, dtype=torch.long), mask, 0.0, adv, loss_type="grpo",  # noqa: E501
            importance_sampling_level=level, max_completion_length=8, num_items_in_batch=10.0, **weights,
            **(dict(rollout_logps_as_old=True) if old == "bypass" else dict(use_vllm=True, vllm_importance_sampling_correction=True)))  # noqa: E501
        flat = cuda.grpo_rollout_as_old_ratio_metrics(out[5], mask, new - pi_old)[1] if old == "bypass" else out[4]
        inputs, kwargs, bucket = ((new - pi_old, torch.zeros_like(new)), dict(logps=False), (new, pi_old)) if old == "bypass" else ((pi_old, sampling), dict(clip_min=clip[0], clip_max=clip[1]), (pi_old, sampling))  # noqa: E501
        N, A, M, O, S, E = (mx.array(t.numpy()) for t in (new, adv, mask, pi_old, sampling, entropies))
        ours = grpo_rollout_stats(objective, grpo_terms(objective, N, A, M, old=None if old == "aligned" else O, sampling=None if old == "bypass" else S)[3], M, E)  # noqa: E501
        gap, ratio = ((new - pi_old).abs() * mask, flat) if old == "bypass" else out[3:5]
        if flat is not None:
            per_row = torch.where(mask.sum(-1) > 0, ratio.sum(-1) / mask.sum(-1).clamp(min=1), 1.0)
            gap, ratio = gap[mask > 0], per_row if not mode.startswith("token") and old != "bypass" else ratio[mask > 0]
            trl.append([f(x).item() if x.numel() else 0.0 for x, f in ((gap, torch.mean), (gap, torch.max), (ratio, torch.min), (ratio, torch.mean), (ratio, torch.max))])  # noqa: E501
        ours = np.concatenate([np.array(x) for x in ours])
        ours = mx.array(np.concatenate([np.ones(loss_fn._unsloth_preference_stats_width - len(ours)), ours]), mx.float32)
        return ours, None if flat is None else torch.cat([cuda.grpo_rollout_mismatch_stats(*inputs, mask, flat, **kwargs), cuda.grpo_rollout_bucket_stats(*bucket, mask, entropies)])  # noqa: E501
    g, pooled, stats, trl = torch.Generator().manual_seed(3), _empty_preference_stats(loss_fn, [0.0]), [], []
    for rows in (3, 5):  # two micro-batches pool as sums, not as a mean of means
        new, sampling, entropies = torch.randn(rows, 6, generator=g) * 0.3 - 1.5, torch.randn(rows, 6, generator=g) * 0.4, torch.rand(rows, 6, generator=g)  # noqa: E501
        sampling, pi_old, mask, adv = new + sampling, new + 0.3 * torch.randn(rows, 6, generator=g), (torch.rand(rows, 6, generator=g) > 0.3).float(), torch.randn(rows, generator=g)  # noqa: E501
        mask[0], mask[1, :2], sampling[1, 1] = 0, 1, sampling[1, 1] - 30
        pi_old = {"bypass": sampling, "aligned": new}.get(old, pi_old)
        ours, theirs = micro(new, sampling, pi_old, mask, adv, entropies)
        pooled, stats = _pool_stats(loss_fn, pooled, ours), stats + ([] if theirs is None else [theirs])
    report = lambda x, fn=loss_fn: {k: v for k, v in fn._unsloth_preference_report(np.array(x)).items() if k.startswith("sampling/")}  # noqa: E501, E731
    five = [f"sampling/{k}" for k in ("sampling_logp_difference/mean", "sampling_logp_difference/max", "importance_sampling_ratio/min", "importance_sampling_ratio/mean", "importance_sampling_ratio/max")]  # noqa: E501
    means = lambda rows: dict(zip(five, np.mean(rows, 0))) if rows else {}  # noqa: E731
    expected = metrics(cuda.grpo_rollout_stats_reduce(torch.stack(stats))) if stats else {}
    assert report(pooled) == pytest.approx({**expected, **means(trl)}, rel=1e-4, abs=1e-6) and (mode != "token_mask" or expected["sampling/importance_sampling_rejected_frac"] > 0)  # noqa: E501
    trl.clear()
    ours, theirs = micro(new, sampling, pi_old, mask * 0, adv, entropies)
    assert report(ours) == pytest.approx({} if theirs is None else {**metrics(theirs), **means(trl)}, abs=1e-6)
    silent = make_grpo_loss_fn(dataclasses.replace(objective, rollout_metrics=False))
    assert set(report(pooled, silent)) == set(five if stats else ())
    for value, logged, every_row in ((None, True, False), ("1", True, True), ("on", True, True), ("0", False, False)):
        monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_METRICS", value) if value else monkeypatch.delenv("UNSLOTH_GRPO_ROLLOUT_METRICS", raising=False)  # noqa: E501
        built = grpo_objective(_grpo_config(tmp_path, importance_sampling_level=level), rollout_logps_as_old=old == "bypass", importance_sampling=old != "bypass")  # noqa: E501
        assert built.rollout_metrics is logged and grpo_layout_options(built)["forward_zero_advantage"] is (every_row and bool(stats))
        assert not grpo_layout_options(grpo_objective(_grpo_config(tmp_path)))["forward_zero_advantage"]


def test_the_grpo_trainer_pools_rollout_extremes_by_max(tmp_path, monkeypatch):
    import mlx.core as mx
    from unsloth_zoo.mlx import generate as generate_module, grpo
    from unsloth_zoo.mlx.trainer import MLXGRPOTrainer
    calls, warned = [], []
    _grade_grpo_micro_steps(monkeypatch, [])
    # Call n reports -n and n; a micro-step keeps the stats of its second call.
    monkeypatch.setattr(grpo, "rollout_extremes", lambda *_: calls.append(1) or mx.array([-1.0 * len(calls), len(calls), 0.0, 0.0, 0.0]))
    monkeypatch.setattr(grpo.GRPOBatchPlan, "warn_rollout_mismatch", lambda self, logs: warned.append(logs.get("sampling/rollout_kl_k3/max")))
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, tokenizer, requests, defaults=None: [types.SimpleNamespace(token_ids=[1 + row % 3], finish_reason="length", logprob_array=mx.array([-1.0 - row])) for row in range(len(requests))])  # noqa: E501
    reward = lambda completion_ids, trainer_state, **_: [ids[0] * (trainer_state.global_step == 0) for ids in completion_ids]  # noqa: E731
    trainer = MLXGRPOTrainer(_tiny_model(), DecodingTokenizer(), _grpo_rows(), eval_dataset=_grpo_rows(2), reward_funcs=reward, args=_grpo_config(
        tmp_path, loss_type="dapo", beta=0.0, gradient_accumulation_steps=2, max_steps=2, eval_steps=2, vllm_importance_sampling_correction=True))
    trainer._build_optimizer = lambda _steps: types.SimpleNamespace(learning_rate=mx.array(1e-5), state={}, update=lambda *_: None)
    trainer.save_model = lambda *_args, **_kwargs: None
    trainer.train()
    first, second = (entry for entry in trainer.state.log_history if "completions/clipped_ratio" in entry and "loss" in entry)
    evaluated = next(entry for entry in trainer.state.log_history if "eval_loss" in entry)
    assert first["sampling/rollout_kl_k3/max"] == -2 == warned[0] and first["sampling/importance_sampling_weight/max"] == 4
    assert "sampling/rollout_kl_k3/max" not in second
    assert evaluated["eval_sampling/rollout_kl_k3/max"] == -5 and evaluated["eval_sampling/importance_sampling_weight/max"] == len(calls)  # noqa: E501


def test_grpo_warns_on_a_large_mismatch_and_on_truncation_as_unsloth_cuda(monkeypatch, said):
    import unsloth_zoo.rl_replacements as cuda
    from unsloth_zoo.mlx.grpo import GRPOBatchPlan
    monkeypatch.setattr(cuda.logger, "warning", lambda message: theirs.append(message))
    plan = lambda **kw: types.SimpleNamespace(**{**dict(_mismatch_warned=False, _all_masked_warned=False, _truncation_warned=None, counts_tokens=True, mask_truncated_completions=False, sampling=types.SimpleNamespace(max_tokens=8), _trainer_state=types.SimpleNamespace(global_step=0)), **kw})  # noqa: E501, E731
    warnings.simplefilter("always")
    caught = lambda call, *args: said.clear() or call(*args) or [str(w.message) for w in said]  # noqa: E731
    for ess, chi2 in ((0.2, 0.0), (0.3, 1.0), (0.9, 1.5), (0.0, 0.0), (0.1, 9.0)):
        theirs, run, trainer, metrics = [], plan(), types.SimpleNamespace(), {"sampling/importance_sampling_ess": ess, "sampling/rollout_chi2_token": chi2}  # noqa: E501
        cuda.grpo_warn_rollout_mismatch(trainer, metrics)
        ours = caught(GRPOBatchPlan.warn_rollout_mismatch, run, metrics)
        reasons = lambda text: re.search(r"mismatch \((.*?)\)", text)[1]  # noqa: E731
        assert [reasons(m) for m in ours] == [reasons(m) for m in theirs] and not caught(GRPOBatchPlan.warn_rollout_mismatch, run, metrics)
    assert not caught(GRPOBatchPlan.warn_rollout_mismatch, plan(), {})
    theirs, run, trainer = [], plan(), types.SimpleNamespace()
    for share, count in ((0.49, 0), (0.6, 1), (0.9, 0), (1.0, 1), (1.0, 0)):
        metrics = {"sampling/importance_sampling_rejected_frac": share, "sampling/rollout_kl_k3/mean": 0.02}
        theirs.clear()
        cuda.grpo_warn_rollout_mismatch(trainer, metrics)
        ours = caught(GRPOBatchPlan.warn_rollout_mismatch, run, metrics)
        assert len(ours) == len(theirs) == count and all("KL per token 0.0200" in m for m in ours + theirs)
    monkeypatch.delenv("UNSLOTH_GRPO_TRUNCATION_WARN", raising=False)
    truncation = lambda run, rate, step=0: setattr(run._trainer_state, "global_step", step) or caught(GRPOBatchPlan._warn_truncation, run, rate)  # noqa: E501, E731
    assert not truncation(run := plan(), 0.1) and "mask_truncated_completions=True" in truncation(run, 0.25, 3)[0]
    assert not truncation(run, 0.25, 52) and "25% of completions hit their length limit (up to 8 tokens within max_seq_length) at step 53" in truncation(run, 0.25, 53)[0]
    assert "learns nothing" in truncation(masked := plan(mask_truncated_completions=True), 1.0)[0] and not truncation(masked, 1.0, 99) and " or set" not in truncation(masked, 0.5)[0]
    assert not truncation(plan(counts_tokens=False), 1.0)
    for value, warns in (("0", False), ("0.5", False), ("0.2", True), ("nonsense", True)):
        monkeypatch.setenv("UNSLOTH_GRPO_TRUNCATION_WARN", value)
        assert bool(truncation(plan(), 0.25)) is warns


@pytest.mark.parametrize("mode,clip", [(None, None), ("token_truncate", (0.0, 2.0)), ("token_mask", (0.9, 1.1)), ("sequence_mask", (0.5, None))])  # noqa: E501
def test_grpo_score_centering_matches_unsloth_cuda(mode, clip):
    import numpy as np, torch, mlx.core as mx, unsloth_zoo.rl_replacements as cuda  # noqa: E401
    from unsloth_zoo.mlx.grpo import GRPOObjective, _reduce, grpo_score_centering, grpo_terms
    from unsloth_zoo.mlx.grpo import score_centering_metrics
    g, (rows, width, k, vocab) = torch.Generator().manual_seed(5), (3, 5, 4, 9)
    logits = torch.randn(rows, width, vocab, generator=g) * 2
    ids = torch.rand(rows, width, vocab, generator=g).argsort(-1)[..., :k]
    ids[0, 1, 3], ids[1, 4] = -1, -1  # a missing slot; a scored token without a head
    gather = lambda t: torch.log_softmax(t, -1).gather(-1, ids.clamp(min=0))  # noqa: E731
    head, sampler_head = gather(logits).requires_grad_(), gather(logits + 0.7 * torch.randn(logits.shape, generator=g))
    sampler_head[2, 3, 0] = -math.inf  # outside the sampler's support: no q w, p still counted
    sampler_head[1, 2] = head.data[1, 2] = torch.tensor([0.4, 0.3, 0.2, 0.1]).log()
    head.data[2, 0, 1], sampler_head[0, 1, 0] = -math.inf, math.nan
    sampler_head[1, 1, 0] = head.data[1, 1, 0] - 25
    new, mask, adv = torch.randn(rows, width, generator=g) * 0.3 - 1, (torch.rand(rows, width, generator=g) > 0.2).float(), torch.tensor([1.0, -0.5, 2.0])  # noqa: E501
    mask[0, 1] = mask[2, 3] = mask[2, 0] = mask[1, 4] = mask[1, 1] = 1
    old, leaf = new + 0.3 * torch.randn(rows, width, generator=g), new.clone().requires_grad_()
    weights = {} if mode is None else dict(vllm_importance_sampling_mode=mode, vllm_importance_sampling_clip_min=clip[0], vllm_importance_sampling_clip_max=clip[1])  # noqa: E501
    trainer = types.SimpleNamespace(_metrics={"train": {}, "eval": {}})
    correction = cuda.grpo_score_centering_term(trainer, weights, [head], ids, sampler_head, mask, rollout_logps_as_old=mode is not None)  # noqa: E501
    entropy_mask = (torch.rand(rows, width, generator=g) > 0.3) & mask.bool()
    loss, *_ = cuda.grpo_compute_loss(old, leaf, old, None, torch.zeros(rows, width, dtype=torch.long), mask, 0.0, adv, loss_type="reinforce", max_completion_length=8, num_items_in_batch=10.0, current_gradient_accumulation_steps=2, score_centering_correction=correction, entropy_mask=entropy_mask, **weights, **(dict(rollout_logps_as_old=True) if mode else {}))  # noqa: E501
    loss.backward()
    objective = GRPOObjective("reinforce", 0.0, rollout_logps_as_old=mode is not None, score_centering=k, **weights)
    I, Q, A, M, O, E = (mx.array(t.detach().numpy()) for t in (ids.int(), sampler_head, adv, mask, old, entropy_mask.float()))

    def scaled(values, train_head):
        correction, _ = grpo_score_centering(objective, train_head, (I, Q), M, bypass=mode is not None)
        return _reduce(objective, grpo_terms(objective, values, A, M, old=O, correction=correction, entropy_mask=E)[0], M, mx.array([1.0, 10.0]))  # noqa: E501
    N, H = mx.array(new.numpy()), mx.array(head.detach().numpy())
    assert scaled(N, H).item() == pytest.approx(2 * loss.item(), rel=1e-5, abs=1e-7) and np.abs(head.grad.numpy()).max() > 0
    assert all(np.allclose(np.array(ours), 2 * theirs.grad.numpy(), rtol=1e-4, atol=1e-7) for ours, theirs in zip(mx.grad(scaled, argnums=(0, 1))(N, H), (leaf, head)))  # noqa: E501
    sums = np.array(grpo_score_centering(objective, H, (I, Q), M, bypass=mode is not None)[1])
    assert score_centering_metrics(sums) == pytest.approx({name: values[0] for name, values in trainer._metrics["train"].items()}, rel=1e-5, abs=1e-7)  # noqa: E501


@pytest.mark.parametrize("weights", [[1.5e-4, 1e-4], [1 + 1e-4, 1 - 1e-4]])  # far below 1, and near it
def test_grpo_rollout_weight_spread_survives_float32(weights):
    import numpy as np, torch, mlx.core as mx, unsloth_zoo.rl_replacements as cuda  # noqa: E401
    from unsloth_zoo.mlx.grpo import rollout_extremes, rollout_mismatch_metrics, rollout_mismatch_sums
    zeros, mask, w = torch.zeros(2, 128), torch.ones(2, 128), torch.tensor(weights)[:, None]
    expected = cuda.grpo_rollout_mismatch_metrics(cuda.grpo_rollout_mismatch_stats(zeros, zeros, mask, w.double()))
    got = rollout_mismatch_metrics(np.array(rollout_mismatch_sums(*(mx.array(t.numpy()) for t in (zeros, zeros, mask, w)))), [0] * 5)
    assert all(got[k] == pytest.approx(expected[k], rel=1e-3) for k in ("sampling/importance_sampling_ess", "sampling/importance_sampling_weight/std"))  # noqa: E501
    ones, w = mx.ones((2, 128)), mx.array(w.numpy())
    for old, sampling in ((500, 0), (-500, 0), (0, -500)):
        for stats in (rollout_mismatch_sums, rollout_extremes):
            assert np.isfinite(np.array(stats(ones * old, ones * sampling, ones, w))).all()


def test_grpo_rollout_bypass_resolves_delta_and_importance_sampling_as_cuda(monkeypatch, tmp_path):
    from unsloth_zoo.mlx.grpo import grpo_objective
    config = _grpo_config(tmp_path, loss_type="reinforce")
    bounds = lambda: (lambda o: (o.delta, o.vllm_importance_sampling_mode, o.vllm_importance_sampling_clip_min, o.vllm_importance_sampling_clip_max))(grpo_objective(config, rollout_logps_as_old=True))  # noqa: E501, E731
    assert grpo_objective(config).delta is None is grpo_objective(config, importance_sampling=True).delta and bounds() == (3.0, "token_truncate", 0.0, 2.0)  # noqa: E501
    import numpy as np, mlx.core as mx, unsloth_zoo.mlx.grpo as objectives  # noqa: E401
    assert np.allclose(np.array(objectives.importance_weights(mx.array([[0.5, math.inf], [math.inf, -math.inf]]), mx.array([[1.0, 0.0], [1.0, 1.0]]), "sequence_mask", 0.5, 2.0)), [[math.exp(0.5)], [1.0]])  # noqa: E501
    config.vllm_importance_sampling_clip_max, config.vllm_importance_sampling_mode, config.delta = 4.0, "sequence_mask", 1.5
    assert bounds() == (1.5, "sequence_mask", None, 4.0) and (lambda o: (o.vllm_importance_sampling_mode, o.vllm_importance_sampling_clip_max))(grpo_objective(config, importance_sampling=True)) == ("sequence_mask", 4.0)  # noqa: E501
    monkeypatch.setenv("UNSLOTH_GRPO_VLLM_IS_MODE", "sequence"), monkeypatch.setenv("UNSLOTH_GRPO_VLLM_IS_CLIP", "_")
    assert grpo_objective(config).vllm_importance_sampling_mode == "token_truncate"
    with pytest.raises(ValueError, match="unknown vLLM importance sampling mode"): bounds()  # noqa: E701
    monkeypatch.setenv("UNSLOTH_GRPO_VLLM_IS_MODE", "token_mask"), monkeypatch.setenv("UNSLOTH_GRPO_VLLM_IS_CLIP", "0.9_")
    assert bounds() == (1.5, "token_mask", 0.9, None)
    monkeypatch.delenv("UNSLOTH_GRPO_VLLM_IS_CLIP"), setattr(config, "vllm_importance_sampling_clip_min", 4.5)
    with pytest.raises(ValueError, match="must increase"): bounds()  # noqa: E701
    from unsloth_zoo.mlx.grpo import GRPOObjective
    with pytest.raises(ValueError, match="VESPO loss requires"): GRPOObjective("vespo", importance_sampling_correction=True, vllm_importance_sampling_mode="sequence_mask")  # noqa: E501, E701


def test_grpo_entropy_mask_takes_torch_quantile():
    import torch
    import mlx.core as mx
    from unsloth_zoo.mlx.grpo import high_entropy_mask
    top = lambda e, m, q: ((e * m >= torch.quantile(e[m.bool()], 1 - q)) & m.bool() if m.any() else m.bool()).float().tolist()  # TRL's get_high_entropy_mask  # noqa: E501, E731
    ent = (torch.rand(3, 4, generator=torch.Generator().manual_seed(0)) * 4).round() / 4
    for n, q in [(n, q) for n in range(13) for q in (0.0, 0.2, 0.5, 0.75, 1.0)]:
        mask = (torch.arange(12) * 5 % 12 < n).float().reshape(3, 4)
        assert high_entropy_mask(mx.array(ent.numpy()), mx.array(mask.numpy()), q).tolist() == top(ent, mask, q)



def test_grpo_scores_old_logps_apart_under_either_env_name(monkeypatch):
    from unsloth_zoo.mlx.grpo import grpo_scores_old_apart

    for name, value in (("UNSLOTH_GRPO_SCORE_OLD_LOGPS", "1"), ("UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY", "0")):
        monkeypatch.delenv("UNSLOTH_GRPO_SCORE_OLD_LOGPS", raising=False), monkeypatch.delenv("UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY", raising=False)  # noqa: E501
        assert not grpo_scores_old_apart() and not monkeypatch.setenv(name, value) and grpo_scores_old_apart()

def test_grpo_kl_is_a_mean_over_completion_tokens():
    import mlx.core as mx
    from unsloth_zoo.mlx.grpo import grpo_objective, grpo_stats
    from unsloth_zoo.mlx.trainer import MLXGRPOConfig

    objective = grpo_objective(MLXGRPOConfig(loss_type="grpo", beta=0.1))
    kl, mask = mx.array([[4.0, 9.0, 9.0], [1.0, 1.0, 1.0], [9.0, 9.0, 9.0]]), mx.array([[1.0, 0, 0], [1, 1, 1], [0, 0, 0]])
    stats = lambda kl, mask: grpo_stats(objective, kl, mx.ones(mask.shape), mx.ones((3,)), mask)[0].item()  # noqa: E731
    assert stats(kl, mask) == 7 / 4
    assert stats(kl, mx.zeros(mask.shape)) == stats(mx.zeros((3, 1)), mask) == 0


def test_grpo_objective_and_metrics_follow_the_config_and_loss_type():
    import numpy as np
    import mlx.core as mx
    from unsloth_zoo.mlx.grpo import _reduce, grpo_metric_names, grpo_objective, grpo_terms, make_grpo_loss_fn
    from unsloth_zoo.mlx.trainer import MLXGRPOConfig, MLXGRPOTrainer

    fields = dict(sapo_temperature_pos=0.9, sapo_temperature_neg=1.2, vespo_k_pos=1.5, vespo_lambda_pos=2.5,
                  vespo_k_neg=2.5, vespo_lambda_neg=1.5, unsloth_sampler_kl_coef=0.2, unsloth_sampler_kl_estimator="k3", top_entropy_quantile=0.5, entropy_coef=0.1)  # noqa: E501
    objective = grpo_objective(MLXGRPOConfig(loss_type="vespo", **fields))
    trl1 = grpo_objective(MLXGRPOConfig(**fields, use_adaptive_entropy=True, use_bias_correction_kl=True, off_policy_mask_threshold=1))
    assert (trl1.entropy_coef, trl1.use_bias_correction_kl, trl1.off_policy_mask_threshold) == (0.1, True, 1.0)
    reads = lambda centering: MLXGRPOTrainer._grpo_reads_sampler(types.SimpleNamespace(_grpo_vllm=False), MLXGRPOConfig(loss_type="reinforce", off_policy_mask_threshold=0.1), centering)  # noqa: E501, E731
    assert reads(32) and not reads(0)
    assert {name: getattr(objective, name.replace("unsloth_", "")) for name in fields} == fields
    assert grpo_metric_names(objective) == ("kl", "completion_length", "entropy")
    cispo = grpo_objective(MLXGRPOConfig(loss_type="cispo"))
    assert grpo_metric_names(cispo) == ("kl", "completion_length", "cispo_clip_ratio")
    report = lambda objective, summed: make_grpo_loss_fn(objective)._unsloth_preference_report(summed)  # noqa: E731
    assert report(cispo, [0.1, 3.0, 0.5, 2.0]) == {"kl": 0.05, "completion_length": 1.5, "cispo_clip_ratio": 0.25}
    # Without a reference (beta 0) there is no KL to report.
    free = grpo_objective(MLXGRPOConfig(loss_type="cispo", beta=0.0))
    assert report(free, [0.0, 3.0, 0.5, 2.0]) == {"completion_length": 1.5, "cispo_clip_ratio": 0.25}
    clipped = grpo_objective(MLXGRPOConfig(loss_type="grpo"))
    assert report(clipped, [0.0, 2.0, 0.2, 0.4, 0.6, 2.0])["clip_ratio/high_max"] == 0.2
    new, A, M = mx.array([[-1.0, -2.0], [-0.5, -3.0]]), mx.array([1.0, -2.0]), mx.array([[1.0, 1.0], [1.0, 0.0]])
    vespo = grpo_objective(MLXGRPOConfig(loss_type="vespo", beta=0.0))
    assert np.allclose(np.array(_reduce(vespo, grpo_terms(vespo, new, A, M)[0], M, mx.array([2.0, 4.0]))), 2 * (3.0 - 1.0) / 4)  # noqa: E501


def test_grpo_loss_and_metrics_leave_out_truncated_rows():
    import numpy as np
    import mlx.core as mx
    from unsloth_zoo.mlx.grpo import GRPOObjective, GRPOSampling, _response_mask, completion_logps, grpo_metric_values, grpo_score_centering, make_grpo_loss_fn  # noqa: E501
    from unsloth_zoo.mlx.grpo import score_centering_metrics

    class Model:
        def __call__(self, ids):
            return mx.stack([ids.astype(mx.float32) * 0.1, -ids.astype(mx.float32) * 0.1, ids.astype(mx.float32) * 0], axis=-1)  # noqa: E501

    objective = GRPOObjective("dapo", beta=0.0, temperature=0.7)
    loss_fn = make_grpo_loss_fn(objective)
    batch, lengths = mx.array([[1, 2, 0, 1], [2, 1, 1, 0]]), mx.array([[2, 4], [1, 3]])
    advantages, normalizers = mx.array([1.0, -1.0]), mx.array([2.0, 5.0])
    both = loss_fn(Model(), batch, lengths, normalizers, advantages, mx.array([1, 1]))
    first = loss_fn(Model(), batch, lengths, normalizers, advantages, mx.array([1, 0]))
    assert both[0].item() == pytest.approx(0.0, abs=1e-6)
    assert first[0].item() == pytest.approx(2 * -2 / 5)
    assert [grpo_metric_values(out[2].tolist())["completion_length"] for out in (both, first)] == [2.0, 1.0]
    assert loss_fn._unsloth_supervised_tokens((batch, lengths)).item() == 4
    logits = np.array(Model()(batch[:, :-1])) / 0.7
    expected = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    assert np.allclose(np.array(completion_logps(Model(), batch, 0.7, True)[1]), -(np.exp(expected) * expected).sum(-1), atol=1e-5)  # noqa: E501
    head = mx.array([[[2, 0], [1, -1], [0, 2]], [[1, 2], [2, 1], [0, 1]]])
    assert np.allclose(np.array(completion_logps(Model(), batch, 0.7, True, head)[1]), np.take_along_axis(expected, np.maximum(np.array(head), 0), -1), atol=1e-5)  # noqa: E501
    expected = np.take_along_axis(expected, np.array(batch[:, 1:])[..., None], -1)[..., 0]
    assert np.allclose(np.array(completion_logps(Model(), batch, 0.7)), expected, atol=1e-5)
    kept = GRPOObjective("dapo", beta=0.0, temperature=0.7, truncated_support=GRPOSampling(top_k=1))  # noqa: E501
    assert np.allclose(np.array(make_grpo_loss_fn(kept, report_logps=True)(Model(), batch, lengths, normalizers, advantages, mx.array([1, 1]))[2][1]), np.array(completion_logps(Model(), batch, 0.7, support=kept.truncated_support))) and make_grpo_loss_fn(kept, scorer=object())._unsloth_grpo_scorer is None  # noqa: E501
    centered = GRPOObjective("reinforce", beta=0.0, temperature=0.7, score_centering=2)  # noqa: E501
    train_head = completion_logps(Model(), batch, 0.7, None, head)[1]
    term, sums = grpo_score_centering(centered, train_head, (head, train_head - 0.5), _response_mask(batch[:, 1:], lengths), bypass=False)  # noqa: E501
    out, plain = (make_grpo_loss_fn(centered)(Model(), batch, lengths, normalizers, advantages, mx.array([1, 1]), None, None, None, None, None, None, h) for h in ((head, train_head - 0.5), None))  # noqa: E501
    assert out[0].item() == pytest.approx(plain[0].item() + (advantages[:, None] * term * _response_mask(batch[:, 1:], lengths)).sum().item() / 2, abs=1e-6) and abs(term).max() > 0.01 and np.array_equal(np.array(out[2][-5:]), np.array(sums))  # noqa: E501
    assert {k: v for k, v in make_grpo_loss_fn(centered)._unsloth_preference_report(np.array(out[2])).items() if k.startswith("score_centering/")} == score_centering_metrics(np.array(sums)) and make_grpo_loss_fn(centered, scorer=object())._unsloth_grpo_scorer is None  # noqa: E501
    bypass, old = GRPOObjective("reinforce", beta=0.0, temperature=0.7, score_centering=2, rollout_logps_as_old=True), completion_logps(Model(), batch, 0.7) - 0.3  # noqa: E501
    with_head, without = (make_grpo_loss_fn(bypass)(Model(), batch, lengths, normalizers, advantages, mx.array([1, 1]), old, None, None, None, None, None, h)[0].item() for h in ((head, train_head - 0.5), None))  # noqa: E501
    term_b = grpo_score_centering(bypass, train_head, (head, train_head - 0.5), _response_mask(batch[:, 1:], lengths), bypass=True)[0]  # noqa: E501
    assert with_head - without == pytest.approx((advantages[:, None] * term_b * _response_mask(batch[:, 1:], lengths)).sum().item() / 2, abs=1e-6) and not np.allclose(np.array(term_b), np.array(term), atol=1e-3)  # noqa: E501
    report = (paired := make_grpo_loss_fn(GRPOObjective("reinforce", beta=0.0, importance_sampling_correction=True, score_centering=2)))._unsloth_preference_report(np.concatenate([np.ones(paired._unsloth_preference_stats_width - 10), np.array(sums), np.ones(5)]))  # rollout sums, centering's, then the maxima  # noqa: E501
    assert {k: v for k, v in report.items() if k.startswith("score_centering/")} == score_centering_metrics(np.array(sums)) and report["sampling/rollout_kl_k1/mean"] == 1.0  # noqa: E501
    kl = make_grpo_loss_fn(GRPOObjective("dapo", beta=0.0, temperature=0.7, sampler_kl_coef=1.0))
    assert kl(Model(), batch, lengths, normalizers, advantages, mx.array([1, 1]), mx.array(expected, mx.float32), sampling=mx.array(expected, mx.float32) - 1.0)[0].item() == pytest.approx(both[0].item() - 2 * 4 / 5, abs=1e-5)  # noqa: E501
    entropic = make_grpo_loss_fn(GRPOObjective("dapo", beta=0.0, temperature=0.7, entropy_coef=0.1))(Model(), batch, lengths, normalizers, advantages, mx.array([1, 1]))  # noqa: E501
    assert entropic[0].item() == pytest.approx(both[0].item() - 0.1 * entropic[2][-2].item(), abs=1e-6)


def _dense_scorer(model, batch, supervised, indices=None, *, logit_sums, differentiated, hidden=None):
    import mlx.core as mx
    from unsloth_zoo.mlx.grpo import completion_logps
    from unsloth_zoo.mlx.preference import _scatter_rows
    _dense_scorer.calls.append(indices is not None)
    flat = (-completion_logps(model, batch, 1.0) * supervised).reshape(-1)
    flat = flat if indices is None else _scatter_rows(mx.take(flat, mx.maximum(indices, 0)), indices, flat.shape[0])
    return flat.reshape(supervised.shape), None


def _grpo_window(monkeypatch, objective, rewards, *, iterations=1, compact=False, sizes=(4, 17, 30, 43), keep=False, **plan):  # noqa: E501
    """keep hands each run micro-step's log-probs back as the trainer does."""
    import numpy as np
    import mlx.core as mx
    from unsloth_zoo.mlx import generate as generate_module
    from unsloth_zoo.mlx.grpo import GRPOSampling, create_grpo_batch_plan, make_grpo_loss_fn
    model = type("Model", (), {"scale": 1.0, "__call__": lambda self, ids: ids.astype(mx.float32)[..., None] * mx.arange(16).astype(mx.float32) * 0.01 * self.scale})()  # noqa: E501
    reference = types.SimpleNamespace(forward=lambda model, batch, lengths, *, response_scorer: response_scorer(model, batch, lengths) - 0.1)  # noqa: E501
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, tokenizer, requests, defaults=None: [types.SimpleNamespace(token_ids=[3 + row % 5] * sizes[row % len(sizes)], finish_reason="length") for row in range(len(requests))])  # noqa: E501
    plan = create_grpo_batch_plan([{"prompt": "a" * n} for n in (130, 170, 120, 150)], DecodingTokenizer(), **{"num_generations": 2, "batch_size": 2, "steps_per_generation": 2, "num_iterations": iterations, "grad_accum": 2, "sampling": GRPOSampling(max_tokens=60), "max_seq_length": 256, "with_reference": objective.beta != 0, "shuffle": False, "num_batches": 8, **plan})  # noqa: E501
    plan.configure_cce_compaction(compact)
    _dense_scorer.calls = []
    batches, loss_fn = [], make_grpo_loss_fn(objective, scorer=_dense_scorer)
    plan.bind(model, [lambda completion_ids, **_: rewards[:len(completion_ids)]], reference_policy=reference, scorer=_dense_scorer, trainer_state=types.SimpleNamespace(num_input_tokens_seen=0), loss_metrics=loss_fn._unsloth_preference_metrics)  # noqa: E501
    for index in range(plan._repeats):
        batches.append(plan[index])
        if keep and plan.skipped_stats(index) is None:
            plan.keep_old_logps(index, make_grpo_loss_fn(objective, scorer=_dense_scorer, report_logps=True)(model, *batches[-1])[2][1])  # noqa: E501

    def score(chosen):
        window = lambda scale: setattr(model, "scale", scale) or sum(loss_fn(model, *batch)[0] for batch in chosen)  # noqa: E731
        loss = window(mx.array(1.3))
        stats = sum(loss_fn(model, *batch)[2] for batch in chosen)
        return [np.array(value) for value in (loss, mx.grad(window)(mx.array(1.3)), stats)]

    return batches, score, plan


@pytest.mark.parametrize("loss_type", ["grpo", "bnpo", "dr_grpo", "dapo"])
@pytest.mark.parametrize("beta,iterations", [(0.0, 1), (0.04, 2)])
def test_grpo_cce_compaction_matches_the_full_head(monkeypatch, loss_type, beta, iterations):
    import numpy as np
    from unsloth_zoo.mlx.grpo import GRPOObjective
    run = lambda compact: _grpo_window(monkeypatch, GRPOObjective(loss_type, beta, max_completion_length=60), [0.0, 1.0, 3.0, 1.0], iterations=iterations, compact=compact)  # noqa: E501, E731
    (full, score, _), (compact, compacted, _) = run(False), run(True)
    assert all(len(batch) == 7 for batch in full) and all(batch[7].shape == (256,) for batch in compact)
    assert all(_dense_scorer.calls) and bool(_dense_scorer.calls) == (beta != 0)  # old and reference log-probs, scored when generated  # noqa: E501
    assert all(np.allclose(got, want, rtol=1e-6) for got, want in zip(compacted(compact), score(full)))  # noqa: E501


@pytest.mark.parametrize("loss_type", ["grpo", "dr_grpo", "dapo", "cispo", "sapo", "vespo", "luspo", "reinforce"])
@pytest.mark.parametrize("spg", [2, 4])
def test_grpo_length_grouping_keeps_every_window_gradient(monkeypatch, loss_type, spg):
    import numpy as np
    from unsloth_zoo.mlx.grpo import GRPOObjective, grpo_layout_options
    objective = GRPOObjective(loss_type, 0.0, max_completion_length=60)
    (random, score, _), (grouped, regrouped, _) = (_grpo_window(monkeypatch, objective, [0.0, 1.0, 3.0, 1.0, 2.0, 0.5, 1.0, 4.0], iterations=2, steps_per_generation=spg, group_by_length=flag) for flag in (False, True))  # noqa: E501
    for start in range(0, spg, 2):
        assert all(np.allclose(got, want, rtol=1e-5) for got, want in zip(regrouped(grouped[start:start + 2])[:2], score(random[start:start + 2])[:2]))  # noqa: E501
    widths = [[batch[0].shape[1] for batch in batches] for batches in (random, grouped)]
    assert sum(widths[1]) < sum(widths[0]) if spg == 4 else sum(widths[1]) <= sum(widths[0])
    assert [grpo_layout_options(GRPOObjective(name))["group_by_length"] for name in ("grpo", "bnpo", "dr_grpo", "dapo", "cispo", "sapo", "vespo", "luspo", "reinforce")] == [True, False, *[True] * 7]  # noqa: E501


@pytest.mark.parametrize("loss_type", ["grpo", "dr_grpo", "dapo", "cispo", "sapo", "vespo", "luspo", "reinforce"])
@pytest.mark.parametrize("iterations", [1, 2])
def test_grpo_skips_only_micro_steps_without_gradient(monkeypatch, loss_type, iterations):
    import numpy as np
    from unsloth_zoo.mlx.grpo import GRPOObjective, grpo_layout_options
    tiny = float(np.nextafter(np.float32(0.01), np.float32(1)))  # zero std to TRL, yet a nonzero advantage
    run = lambda skip: _grpo_window(monkeypatch, GRPOObjective(loss_type, 0.0, max_completion_length=60), [1.0, 1.0, 0.01, tiny], iterations=iterations, group_by_length=True, skip_zero_advantage=skip)  # noqa: E501, E731
    (skipping, rescore, plan), (full, score, _) = run(True), run(False)
    forwarded = _grpo_window(monkeypatch, GRPOObjective(loss_type, 0.0, max_completion_length=60), [1.0, 1.0, 0.01, tiny], iterations=iterations, group_by_length=True, skip_zero_advantage=True, forward_zero_advantage=True)  # noqa: E501
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[3], b[3]) and forwarded[2].skipped_stats(i) is None for i, (a, b) in enumerate(zip(forwarded[0], skipping))) and forwarded[2].pop_metrics()["frac_rows_skipped"] == 0 and np.allclose(forwarded[1](forwarded[0])[1], rescore(skipping)[1], rtol=1e-6)  # noqa: E501
    skipped = [index for index in range(len(skipping)) if plan.skipped_stats(index) is not None]
    assert skipped == [1, 3][:iterations] and plan.pop_metrics()["frac_rows_skipped"] == 0.5
    for start in range(0, len(skipping), 2):
        got = rescore([batch for index, batch in enumerate(skipping) if start <= index < start + 2 and index not in skipped])
        assert all(np.allclose(a, b, rtol=1e-6, atol=0) for a, b in zip(got[:2], score(full[start:start + 2])[:2]))
        assert np.array_equal(plan.skipped_stats(start + 1), rescore([skipping[start + 1]])[2]) and np.abs(got[1]) > 0
    options = [grpo_layout_options(GRPOObjective(name, beta), distributed=name == "dr_grpo")["skip_zero_advantage"] for name, beta in (("grpo", 0.0), ("bnpo", 0.0), ("dapo", 0.04), ("grpo", 0.04), ("dapo", 0.0), ("dr_grpo", 0.0))]  # noqa: E501
    assert options == [True, False, False, False, True, False]
    assert all(grpo_layout_options(GRPOObjective(name, 0.0))["skip_zero_advantage"] for name in ("cispo", "sapo", "vespo", "luspo", "reinforce"))  # noqa: E501
    assert not grpo_layout_options(GRPOObjective("dapo", 0.0, sampler_kl_coef=0.1))["skip_zero_advantage"]
    assert not any(any(grpo_layout_options(GRPOObjective("dapo", 0.0, **entropy)).values()) for entropy in ({"entropy_coef": 0.1}, {"top_entropy_quantile": 0.5}))  # entropies normalize per micro-batch  # noqa: E501


def test_grpo_first_passes_leave_old_log_probs_unknown_until_kept(monkeypatch):
    from unsloth_zoo.mlx.grpo import GRPOObjective
    objective = GRPOObjective("dapo", 0.0, max_completion_length=60)
    batches, _, plan = _grpo_window(monkeypatch, objective, [0.0, 1.0, 3.0, 1.0], grad_accum=1, first_pass_old_logps=True)
    assert plan.needs_step_logps is False and [batch[5][1].item() for batch in batches] == [False, True]
    with pytest.raises(RuntimeError, match="were not kept"):
        _grpo_window(monkeypatch, objective, [0.0, 1.0, 3.0, 1.0], iterations=2, first_pass_old_logps=True)
    with pytest.raises(RuntimeError, match="not the current one"):
        plan.keep_old_logps(2, batches[0][5][0])


def test_grpo_skipped_first_pass_micro_steps_keep_their_zero_old_log_probs(monkeypatch):
    import numpy as np
    from unsloth_zoo.mlx.grpo import GRPOObjective
    run = lambda kept: _grpo_window(monkeypatch, GRPOObjective("dapo", 0.0, max_completion_length=60), [1.0, 1.0, 0.01, 3.0], iterations=2, group_by_length=True, skip_zero_advantage=True, first_pass_old_logps=kept, keep=kept)  # noqa: E501, E731
    (kept, _, plan), (scored, _, _) = run(True), run(False)
    assert plan.needs_step_logps and [index for index in range(4) if plan.skipped_stats(index) is not None] == [1, 3]
    assert [batch[5][1].item() for batch in kept] == [False, True, True, True]
    assert all(np.allclose(np.array(got[5][0]), np.array(want[5]), rtol=1e-6, atol=0) for got, want in zip(kept[2:], scored[2:]))  # noqa: E501
    assert not np.array(kept[3][5][0]).any()


@pytest.mark.parametrize("spg,iterations,accum", [(4, 2, 6), (3, 2, 4), (2, 2, 2), (4, 3, 2), (2, 1, 3), (2, 4, 12)])
def test_grpo_first_pass_micro_steps_precede_every_update_the_trainer_applies(spg, iterations, accum):
    from unsloth_zoo.mlx.grpo import GRPOSampling, create_grpo_batch_plan
    plan = create_grpo_batch_plan([{"prompt": "a" * 5}] * 6, DecodingTokenizer(), num_generations=2, batch_size=2, steps_per_generation=spg, num_iterations=iterations, grad_accum=accum, sampling=GRPOSampling(max_tokens=8), max_seq_length=64, shuffle=False, num_epochs=5, first_pass_old_logps=True)  # noqa: E501
    epoch, total = plan.cycle_length, len(plan)

    def updates(origin):
        done, filled = [], 0
        for step in range(origin, total):
            filled += 1
            if filled == accum or (step + 1) % epoch == 0 or step + 1 == total:
                done.append(step)
                filled = 0
        return done

    def slots_before_an_update(origin):
        plan.start_at(origin)
        after = updates(origin)
        starts = sorted({plan._generation_start(step) for step in range(origin, total - spg + 1)})
        return [min(spg, next(u for u in after if u >= start) - start + 1) for start in starts]

    counts = [count for origin in [0] + [u + 1 for u in updates(0)[:-1]] for count in slots_before_an_update(origin)]
    assert min(spg, plan._first_pass_slots) == min(counts) > 0


def test_grpo_old_log_probs_not_yet_known_are_the_steps_own():
    import math
    import numpy as np
    import mlx.core as mx
    from unsloth_zoo.mlx.grpo import GRPOObjective, completion_logps, make_grpo_loss_fn

    class Model:
        scale = 1.0

        def __call__(self, ids):
            ids = ids.astype(mx.float32) * self.scale
            return mx.stack([ids * 0.1, -ids * 0.3, ids * 0], axis=-1)

    objective, model, unknown = GRPOObjective("dapo", beta=0.0, temperature=0.7), Model(), mx.full((2, 3), float("nan"))
    loss_fn, reporting = make_grpo_loss_fn(objective), make_grpo_loss_fn(objective, report_logps=True)
    batch = (mx.array([[1, 2, 0, 1], [2, 1, 1, 0]]), mx.array([[1, 4], [1, 3]]), mx.array([2.0, 5.0]), mx.array([1.0, -1.0]), mx.array([1, 1]))  # noqa: E501

    def run(*old):
        loss = lambda scale: setattr(model, "scale", scale) or loss_fn(model, *batch, *old)[0]  # noqa: E731
        return loss(mx.array(1.3)).item(), mx.grad(loss)(mx.array(1.3)).item()

    on_policy = run()
    assert on_policy[1] != 0 and run((unknown, mx.array(False))) == on_policy
    assert math.isnan(run((unknown, mx.array(True)))[0])
    stats, logps = reporting(model, *batch)[2]
    assert np.array_equal(stats, loss_fn(model, *batch)[2]) and np.allclose(logps, completion_logps(model, batch[0], 0.7), atol=1e-6)  # noqa: E501


@pytest.mark.parametrize(("rewards", "lengths", "exclude", "expected", "excluded"), [
    ([0, 1, 1, 0, 0, 2], [3, 5, 0, 0, 2, 4], False, [1 / 16, 1 / 16, 0, 0, 1 / 12, 1 / 12], 0.0),
    ([0, 1, 1, 0, 0, 2], [0, 0, 3, 0, 2, 4], False, [0, 0, 1 / 6, 1 / 6, 1 / 12, 1 / 12], 0.0),
    ([1, 1, 1, 0, 0, 2], [3, 5, 0, 0, 2, 4], True, [0, 0, 0, 0, 1 / 6, 1 / 6], 1 / 3),
    ([0, 1, 1, 0, 0, 2], [0] * 6, False, [0] * 6, 0.0),
])
def test_grpo_prompt_mean_counts_only_prompts_with_loss_tokens(rewards, lengths, exclude, expected, excluded):
    import numpy as np
    from unsloth_zoo.mlx.grpo import scalerl_sample_weights

    weights, share = scalerl_sample_weights(np.array(rewards, np.float32), 2, np.array(lengths), exclude, True)
    assert np.allclose(weights, expected, rtol=1e-6) and share == pytest.approx(excluded)


def test_grpo_scalerl_weights_follow_unsloth_cuda(monkeypatch):
    import numpy as np
    from unsloth_zoo.mlx.grpo import GRPOObjective
    run = lambda rewards, weighting, sizes=(10,), beta=0.0: _grpo_window(monkeypatch, GRPOObjective("dapo", beta, max_completion_length=60), rewards, sizes=sizes, sample_weighting=weighting)  # noqa: E501, E731
    (plain, score, _), (excluded, rescore, plan) = run([1.0, 1.0, 0.0, 2.0], None, beta=0.04), run([1.0, 1.0, 0.0, 2.0], (True, False), beta=0.04)  # noqa: E501
    # Half the groups excluded, equal lengths: the rest's gradient, KL included, exactly doubles.
    rest = [(*batch[:4], batch[4] * (batch[3] != 0), *batch[5:]) for batch in plain]
    assert np.allclose(rescore(excluded)[1], 2 * score(rest)[1], rtol=1e-6) and plan.pop_metrics()["frac_reward_zero_std_excluded"] == 0.5  # noqa: E501
    (plain, score, _), (varied, rescore, _) = run([0.0, 1.0, 3.0, 1.0], None), run([0.0, 1.0, 3.0, 1.0], (True, False))
    assert all(np.allclose(got, want, rtol=1e-6) for got, want in zip(rescore(varied)[:2], score(plain)[:2]))  # no degenerate group: dapo  # noqa: E501
    for dropped in ([1.0] * 3 + [None], [12345.678] * 3 + [None], [1.0] + [None] * 3, [None] * 4):
        unscored = _grpo_window(monkeypatch, GRPOObjective("dapo", 0.0, max_completion_length=60), dropped + [0.0, 1.0, 3.0, 1.0], num_generations=4, batch_size=4, sample_weighting=(True, False))[2]  # noqa: E501
        assert unscored.pop_metrics()["frac_reward_zero_std_excluded"] == 0.5
    batches = run([0.0, 1.0, 3.0, 1.0], (False, True), sizes=(4, 17, 30, 43))[0]  # Group tokens are 21 and 73.
    assert all(np.allclose(np.array(batch[8]), [1 / (2 * (21 if prompt == 130 else 73)) for prompt, _ in batch[1].tolist()]) for batch in batches)  # noqa: E501


def _grade_grpo_micro_steps(monkeypatch, forwards):
    import mlx.core as mx, mlx.nn as nn  # noqa: E401
    from mlx.utils import tree_flatten
    value_and_grad = nn.value_and_grad

    # The simulation's tree differs from trainable_parameters(); one call per micro-step.
    def graded(model, fn):
        def run(*args):
            forwards.append(1)
            grads = dict(tree_flatten(value_and_grad(model, fn)(*args)[1]))
            return fn(*args), {k: grads.get(k, mx.zeros_like(v)) for k, v in model.trainable_parameters().items()}
        return run
    monkeypatch.setattr(nn, "value_and_grad", graded)


@pytest.mark.parametrize("loss_type", ["dapo", "cispo"])
@pytest.mark.parametrize("opening", [False, True])
def test_the_grpo_trainer_counts_a_skipped_micro_step_as_a_trained_one(tmp_path, monkeypatch, opening, loss_type):
    import numpy as np
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from unsloth_zoo.mlx import generate as generate_module, trainer as trainer_module
    from unsloth_zoo.mlx.grpo import GRPOBatchPlan
    from unsloth_zoo.mlx.trainer import MLXGRPOTrainer
    scorer = lambda *args, **kwargs: _dense_scorer(*args, **kwargs)  # noqa: E731
    scorer.compaction, _dense_scorer.calls, plans, forwards, rewarded = True, [], [], [], []
    _grade_grpo_micro_steps(monkeypatch, forwards)
    monkeypatch.setattr("unsloth_zoo.mlx.grpo._make_preference_cce_scorer", lambda model, temperature: scorer)
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, tokenizer, requests, defaults=None: [types.SimpleNamespace(token_ids=[1 + row % 3, 2], finish_reason="length") for row in range(len(requests))])  # noqa: E501
    for name in ("create_grpo_batch_plan", "create_grpo_eval_plan"):
        monkeypatch.setattr(trainer_module, name, lambda *a, make=getattr(trainer_module, name), **kw: plans.append(make(*a, **kw)) or plans[-1])  # noqa: E501
    # Closing skips step 1's second micro-step and all of step 2; opening skips the first generation.
    reward = lambda completion_ids, answer, trainer_state, **_: [ids[0] * (a == 0 and trainer_state.global_step == 0) for ids, a in zip(completion_ids, answer)]  # noqa: E501, E731
    if opening:
        reward = lambda completion_ids, **_: rewarded.append(1) or [ids[0] * (len(rewarded) > 1) for ids in completion_ids]  # noqa: E731
    shape = dict(gradient_accumulation_steps=4, steps_per_generation=2, max_steps=1) if opening else dict(eval_steps=2)

    def run():
        rows = [{**row, "prompt": "a" * 150 + row["prompt"]} for row in _grpo_rows()]  # long enough that compaction saves
        mx.random.seed(0)
        forwards.clear(), rewarded.clear()
        updates, trainer = [], MLXGRPOTrainer(_tiny_model(), DecodingTokenizer(), rows, eval_dataset=None if opening else rows[:2], reward_funcs=reward, args=_grpo_config(tmp_path, loss_type=loss_type, beta=0.0, loss_aggregation="prompt", use_cce=True, compile=False, shuffle_dataset=False, per_device_eval_batch_size=4, max_seq_length=256, **shape))  # noqa: E501
        trainer._build_optimizer = lambda _steps: types.SimpleNamespace(learning_rate=mx.array(1e-5), state={}, update=lambda _model, grad: updates.append(np.concatenate([np.array(g).ravel() for _, g in tree_flatten(grad)])))  # noqa: E501
        trainer.save_model = lambda *_args, **_kwargs: None
        trainer.train()
        logged = [entry for entry in trainer.state.log_history if "frac_rows_skipped" in entry]
        assert all(("cispo_clip_ratio" in entry) == (loss_type == "cispo") != ("clip_ratio/low_mean" in entry) for entry in logged)  # noqa: E501
        return updates, [entry["loss"] for entry in logged], [entry["frac_rows_skipped"] for entry in logged], len(forwards)

    skipping = run()
    assert skipping[2] == ([0.5] if opening else [0.5, 1.0]) and skipping[3] == (2 if opening else 1)
    assert plans[0].sample_weighting[1] and len(plans) == 1 + (not opening) and all(plan._cce_bounds for plan in plans) and all(_dense_scorer.calls)  # noqa: E501
    assert all(plan.sample_weighting is None and plan.sampling is plans[0].sampling for plan in plans[1:])  # noqa: E501
    monkeypatch.setattr(GRPOBatchPlan, "skipped_stats", lambda self, index: None)
    full = run()
    assert full[3] == 4 and len(skipping[0]) == len(full[0]) == 2 - opening and np.abs(full[0][0]).max() > 0 and bool(full[0][-1].any()) == opening  # noqa: E501
    assert all(np.allclose(a, b, rtol=1e-6, atol=0) for a, b in zip(skipping[0], full[0])) and np.allclose(skipping[1], full[1])  # noqa: E501


def test_grpo_scalerl_options_read_unsloth_cuda_environment(monkeypatch):
    from unsloth_zoo.mlx.grpo import grpo_sample_weighting
    from unsloth_zoo.mlx.trainer import MLXGRPOConfig
    monkeypatch.setenv("UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE", "1")
    with pytest.warns(UserWarning) as caught:
        weighting = grpo_sample_weighting(MLXGRPOConfig(loss_type="dapo"))
    messages = " ".join(str(warning.message) for warning in caught)
    assert "UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE=1 sets" in messages
    assert weighting == (True, False) and grpo_sample_weighting(MLXGRPOConfig(loss_type="dapo", zero_variance_exclude=False)) is None  # noqa: E501
    with pytest.warns(UserWarning, match="ignored for loss_type='grpo'"):
        assert grpo_sample_weighting(MLXGRPOConfig(loss_type="grpo")) is None
    assert grpo_sample_weighting(MLXGRPOConfig(loss_type="grpo", loss_aggregation="prompt")) == (True, True)
    monkeypatch.setenv("UNSLOTH_GRPO_LOSS_AGGREGATION", "sequence")
    with pytest.raises(ValueError, match="UNSLOTH_GRPO_LOSS_AGGREGATION must be 'prompt'"):
        MLXGRPOConfig()


@pytest.mark.parametrize("loss_type", ["grpo", "dr_grpo", "dapo", "sapo", "luspo"])
def test_grpo_prefix_grouping_keeps_whole_groups_and_every_window_gradient(monkeypatch, loss_type):
    import numpy as np
    from unsloth_zoo.mlx import grpo
    seen = []
    monkeypatch.setattr(grpo, "_shared_prefix_hidden", lambda model, batch, prefix: seen.append(prefix))
    objective, rewards = grpo.GRPOObjective(loss_type, 0.0, max_completion_length=60), [0.0, 1.0, 3.0, 1.0, 2.0, 0.5, 1.0, 4.0]  # noqa: E501
    # Sorted by length alone, rows of the two prompts would interleave.
    run = lambda flag, **kw: _grpo_window(monkeypatch, objective, rewards, sizes=(4, 60, 30, 10), group_by_length=True, prefix_grouping=flag, **kw)  # noqa: E501, E731
    (random, score, _), (grouped, regrouped, _) = run(False, iterations=2), run(True, iterations=2)
    assert len(seen) == 2 and all(len(batch) == 10 and np.array_equal(np.array(seen[index % 2]), np.array(batch[9])) for index, batch in enumerate(grouped))  # noqa: E501
    for ids, lengths, prefix in ((np.array(batch[0]), np.array(batch[1]), np.array(batch[9])) for batch in grouped):
        assert (lengths[0::2, 0] == lengths[1::2, 0]).all() and np.array_equal(prefix, ids[::2, :prefix.shape[1]])
        assert prefix.shape[1] % 32 == 0 and 0 < prefix.shape[1] < lengths[:, 0].min()
    for start in (0, 2):  # Clip ratios are per-micro-batch means, so they follow the layout.
        # atol: grpo's loss nearly cancels, so fp32 reassociation exceeds rtol 1e-6.
        assert all(np.allclose(got, want, rtol=1e-6, atol=1e-7) for got, want in zip(regrouped(grouped[start:start + 2])[:2], score(random[start:start + 2])[:2]))  # noqa: E501
    monkeypatch.setenv("UNSLOTH_GRPO_PREFIX_GROUPER_TOKR", "2")
    assert all(batch[9] is None for batch in run(True)[0])


def test_grpo_prefix_grouping_gates_layouts_and_models(monkeypatch, capsys):
    from types import SimpleNamespace
    from unsloth_zoo.mlx import grpo, utils as mlx_utils
    from unsloth_zoo.mlx.grpo import grpo_prefix_grouping, grpo_prefix_problem
    from unsloth_zoo.mlx.trainer import MLXGRPOConfig
    monkeypatch.delenv("UNSLOTH_GRPO_PREFIX_GROUPER", raising=False)
    config = lambda **kw: MLXGRPOConfig(**{"loss_type": "dapo", "num_generations": 2, "per_device_train_batch_size": 2, "gradient_accumulation_steps": 2, "prefix_grouper": True, **kw})  # noqa: E501, E731
    assert MLXGRPOConfig(loss_type="dapo").prefix_grouper is None and grpo_prefix_grouping(config()) and grpo_prefix_grouping(config(num_iterations=2))  # noqa: E501
    with pytest.warns(UserWarning, match="entropies"):
        assert not grpo_prefix_grouping(config(use_adaptive_entropy=True))
    refused = [config(loss_type="bnpo"), config(num_generations=4, steps_per_generation=2), config(steps_per_generation=4), config(neftune_noise_alpha=5.0), config(entropy_coef=0.1), config(top_entropy_quantile=0.5)]  # noqa: E501
    with pytest.warns(UserWarning, match="prefix_grouper is off"):
        assert not any(grpo_prefix_grouping(c) for c in refused) and not grpo_prefix_grouping(config(), distributed=True)
    assert not grpo_prefix_grouping(config(prefix_grouper=False))
    monkeypatch.setenv("UNSLOTH_GRPO_PREFIX_GROUPER", "1")
    with pytest.warns(UserWarning, match="UNSLOTH_GRPO_PREFIX_GROUPER=1 sets"):
        assert MLXGRPOConfig(loss_type="dapo").prefix_grouper is True
    monkeypatch.setenv("UNSLOTH_GRPO_PREFIX_GROUPER", "0")
    assert MLXGRPOConfig(loss_type="dapo").prefix_grouper is False
    layers = lambda sliding: [SimpleNamespace(use_sliding=sliding)] * 2  # noqa: E731
    lora = lambda keep: [("q_proj", SimpleNamespace(lora_a=0, lora_b=0, dropout=SimpleNamespace(_p_1=keep)))]  # noqa: E731
    ropes = lambda *names: lambda: [(name, type(name, (), {})()) for name in names]  # noqa: E731
    model = lambda kind, sliding=False, window=None, keep=1.0, rope="RoPE": SimpleNamespace(model_type=kind, model=SimpleNamespace(layers=layers(sliding), sliding_window=window, named_modules=ropes(rope)), named_modules=lambda: lora(keep))  # noqa: E501, E731
    assert grpo_prefix_problem(model("qwen2"), print, 512) is None
    assert grpo_prefix_problem(model("llama", True, 512, rope="Llama3RoPE"), print, 512) is None
    assert grpo_prefix_problem(model("qwen2", keep=0.95), print, 512, dropout_disabled=True) is None
    assert all(grpo_prefix_problem(m, scorer, 512) for m, scorer in ((model("qwen2"), None), (model("gemma3"), print), (model("qwen3_moe"), print), (model("llama", True, 256), print), (model("qwen2", keep=0.95), print), (model("llama", rope="DynamicNTKScalingRoPE"), print)))  # noqa: E501
    monkeypatch.setattr(grpo, "_make_preference_cce_scorer", lambda *_, **__: print)
    assert grpo_prefix_grouping(config(disable_dropout=True), model=model("qwen2", keep=0.95))
    with pytest.warns(UserWarning, match="prefix_grouper is off, since model_type='gemma3'"):
        assert not grpo_prefix_grouping(config(), model=model("gemma3"))
    vlm = lambda kind, moe=False, rope="ProportionalRoPE": SimpleNamespace(model_type=kind, language_model=SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(enable_moe=moe)] * 2, named_modules=ropes("RoPE", rope))), vision_tower=None, named_modules=lambda: lora(1.0))  # noqa: E501, E731
    assert grpo_prefix_problem(vlm("qwen3_5", rope="Qwen3_5RotaryEmbedding"), print, 512) is None
    assert grpo_prefix_problem(vlm("gemma4"), print, 512) is None
    assert all(grpo_prefix_problem(m, print, 512) for m in (vlm("qwen2_5_vl"), vlm("gemma4", moe=True), vlm("gemma4", rope="SuScaledRoPE"), model("qwen3_5"), model("gemma4")))  # noqa: E501
    capsys.readouterr()
    monkeypatch.delenv("UNSLOTH_GRPO_PREFIX_GROUPER")
    assert not grpo_prefix_grouping(config(prefix_grouper=None), model=vlm("gemma4"))
    assert "each shared prompt and its images once" in capsys.readouterr().out
    assert not grpo_prefix_grouping(config(prefix_grouper=None), model=vlm("gemma4", moe=True))
    assert capsys.readouterr().out == ""
    monkeypatch.setattr(mlx_utils, "_shared_kv_slot_count", lambda model: 2)
    assert "own slots" in grpo_prefix_problem(vlm("gemma4"), print, 512)


def test_shared_prompts_of_every_length_add_a_bounded_number_of_compiled_shapes():
    import numpy as np
    from unsloth_zoo.mlx import grpo
    from unsloth_zoo.mlx.preference import shared_prompt_rung

    rungs = [shared_prompt_rung(tokens) for tokens in range(-1, 8193)]
    assert all(rung % 32 == 0 and max(tokens, 0) - rung < max(32, tokens / 4) for tokens, rung in enumerate(rungs, -1))
    assert rungs == sorted(rungs) and len(set(rungs) - {0}) == 28
    # GRPO learns widths while sampling: past the limit, new pairs reuse a seen shape or get none.
    plan = object.__new__(grpo.GRPOBatchPlan)
    plan._prefix, plan._prefix_shapes, plan._prefix_tokr, plan._processor, plan.num_generations = True, set(), 1.0, None, 2
    ids = lambda prompt, width: plan._prefix_ids(np.zeros((2, width), np.int32), np.array([[prompt, width]] * 2))  # noqa: E731
    assert ids(129, 200).shape == (1, 128) and plan._prefix_shapes == {(128, 200)}
    plan._prefix_shapes.update((32, width) for width in range(1000, 1000 + grpo._PREFIX_MAX_SHAPES))
    assert ids(193, 200).shape == (1, 128) and ids(129, 200).shape == (1, 128) and ids(97, 200) is None
    assert ids(193, 300) is None and (192, 200) not in plan._prefix_shapes


def test_grpo_prefix_grouper_is_on_for_text_models_it_fits_and_gives_each_message_once_per_trainer(monkeypatch, capsys):
    import warnings
    from types import SimpleNamespace
    from unsloth_zoo.mlx import grpo
    from unsloth_zoo.mlx.trainer import MLXGRPOConfig

    monkeypatch.delenv("UNSLOTH_GRPO_PREFIX_GROUPER", raising=False)
    monkeypatch.setattr(grpo, "_make_preference_cce_scorer", lambda *_, **__: print)
    config = lambda **kw: MLXGRPOConfig(**{"loss_type": "dapo", "num_generations": 2, "per_device_train_batch_size": 2, "gradient_accumulation_steps": 2, **kw})  # noqa: E501, E731
    backbone = SimpleNamespace(layers=[SimpleNamespace(use_sliding=False)] * 2, named_modules=lambda: [])
    model = lambda kind: SimpleNamespace(model_type=kind, model=backbone, named_modules=lambda: [])  # noqa: E731
    vision = SimpleNamespace(model_type="gemma4", language_model=SimpleNamespace(model=backbone), vision_tower=None, named_modules=lambda: [])  # noqa: E501
    hint = "would run each shared prompt and its images once for its 2 completions"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        refusals = lambda: [w.category for w in caught if "prefix_grouper is off" in str(w.message)]  # noqa: E731
        assert grpo.grpo_prefix_grouping(config(), model=model("qwen3"))
        assert not grpo.grpo_prefix_grouping(config(prefix_grouper=False), model=model("qwen3"))
        assert not grpo.grpo_prefix_grouping(config(prefix_grouper=False), model=vision)
        assert not grpo.grpo_prefix_grouping(config(), model=model("gemma3"))
        assert not grpo.grpo_prefix_grouping(config(loss_type="bnpo"), model=model("qwen3"))
        assert capsys.readouterr().out == "" and refusals() == []
        announced = set()
        for _ in range(2):
            assert not grpo.grpo_prefix_grouping(config(), model=vision, announced=announced)
            assert not grpo.grpo_prefix_grouping(config(prefix_grouper=True, loss_type="bnpo"), model=model("qwen3"), announced=announced)  # noqa: E501
        assert capsys.readouterr().out.count(hint) == 1 and refusals() == [UserWarning]
        announced = set()
        assert not grpo.grpo_prefix_grouping(config(prefix_grouper=True, loss_type="bnpo"), model=model("qwen3"), announced=announced)  # noqa: E501
        assert not grpo.grpo_prefix_grouping(config(), model=vision, announced=announced)
        assert capsys.readouterr().out.count(hint) == 1 and refusals() == [UserWarning] * 2
        # hint=False (a non-main process) still warns but never hints.
        for _ in range(2):
            grpo.grpo_prefix_grouping(config(prefix_grouper=True), model=model("gemma3"))
        assert refusals() == [UserWarning] * 4
        assert not grpo.grpo_prefix_grouping(config(prefix_grouper=True), model=model("gemma3"), hint=False)
        assert not grpo.grpo_prefix_grouping(config(), model=vision, hint=False)
        assert refusals() == [UserWarning] * 5 and capsys.readouterr().out == ""


def test_grpo_prefix_problem_refuses_vision_loads_of_admitted_text_types():
    from types import SimpleNamespace
    from unsloth_zoo.mlx.grpo import grpo_prefix_problem

    def qwen3(**flags):
        backbone = SimpleNamespace(layers=[SimpleNamespace(use_sliding=False)] * 2, named_modules=lambda: [])
        return SimpleNamespace(model_type="qwen3", model=backbone, named_modules=lambda: [], **flags)

    assert grpo_prefix_problem(qwen3(), print, 512) is None
    assert "vision model" in grpo_prefix_problem(qwen3(_is_vlm_model=True), print, 512)
    assert "vision model" in grpo_prefix_problem(qwen3(_unsloth_text_only_vlm=True), print, 512)


def test_grpo_bind_refuses_an_engaged_plan_without_a_scorer():
    from types import SimpleNamespace
    from unsloth_zoo.mlx.grpo import GRPOBatchPlan

    with pytest.raises(ValueError, match="shared-prompt plan needs"):
        GRPOBatchPlan.bind(SimpleNamespace(with_reference=False, _prefix=True), None, [], trainer_state=None)


def test_grpo_shared_prefix_vision_batches_hold_each_groups_images():
    from types import SimpleNamespace
    import numpy as np
    from unsloth_zoo.mlx import grpo
    from unsloth_zoo.mlx.grpo import GRPOBatchPlan
    calls = []
    plan = SimpleNamespace(_prefix=True, num_generations=2, _prefix_tokr=1.0, _prefix_shapes=set(), _processor=object(), _model_config={"image_token_id": 9}, _inputs=lambda *args, **_: calls.append(args) or "vision")  # noqa: E501
    batch, lengths = np.repeat(np.arange(256, dtype=np.int32).reshape(2, 128) + 10, 2, axis=0), np.array([[70, 100]] * 4, dtype=np.int32)  # noqa: E501
    batch[:, 3], batch[:, 90] = 9, 9
    media = [("a", ("cat",)), ("a", ("cat",)), ("b", ("dog",)), ("b", ("dog",))]
    assert GRPOBatchPlan._prefix_ids(plan, batch, lengths, media) == "vision"
    (prefix, sizes, held), = calls
    assert (prefix == batch[::2, :64]).all() and (sizes == 64).all() and sizes.shape == (2, 2) and held == media[::2]
    batch[2:, 69] = 9
    assert GRPOBatchPlan._prefix_ids(plan, batch, lengths, media) is None
    batch[2:, 69] = 0
    assert GRPOBatchPlan._prefix_ids(SimpleNamespace(**{**vars(plan), "_model_config": {}}), batch, lengths, media) is None  # noqa: E501
    assert len(calls) == 1 and not GRPOBatchPlan.ensure_descriptors(SimpleNamespace(_families=None, _processor=object(), _prefix=True))  # noqa: E501
    # Image tokens exceed the 256 a prompt this long would share, and all text shapes are taken.
    batch, lengths = np.full((4, 400), 10, dtype=np.int32), np.array([[300, 390]] * 4, dtype=np.int32)
    batch[:, 5:280] = 9
    plan._prefix_shapes.update((32, width) for width in range(1000, 1000 + grpo._PREFIX_MAX_SHAPES))
    assert GRPOBatchPlan._prefix_ids(plan, batch, lengths, media) == "vision" and calls[-1][0].shape == (2, 288)


def test_grpo_shared_prompt_rows_skip_the_processor():
    import numpy as np
    from unsloth_zoo.mlx.grpo import GRPOBatchPlan, _Generation

    calls = []

    def inputs(batch, lengths, media, ids_only=False, features=None, held=None, key=None):
        calls.append((batch.shape[1], None if ids_only else media))
        return "batch"

    plan = object.__new__(GRPOBatchPlan)
    vars(plan).update(
        _prefix=True, num_generations=2, _prefix_tokr=1.0, _prefix_shapes=set(), _processor=object(), _model_config={"image_token_id": 9},
        batch_size=4, steps_per_generation=1, _anchor=0, _repeats=1, _families=None, _shape_plan=None,
        _cce_bounds=None, max_seq_length=512, pad_id=0, _inputs=inputs, _features=None, sampler_logps=False, sampler_head=0,
    )
    sequences = [tuple(range(10 + 100 * (row // 2), 80 + 100 * (row // 2))) + (5,) * (3 + row) for row in range(4)]
    media, lengths = [("a", ("cat",))] * 2 + [("b", ("dog",))] * 2, np.full(4, 70)
    plan._current = _Generation(
        visit=0, sequences=sequences, prompt_lengths=lengths, advantages=np.ones(4, np.float32),
        kept=np.ones(4, np.int32), old=None, ref=None, generation_tokens=18, media=media,
    )
    width = plan._width(76)

    def scorer(inputs, lengths, indices, prefix):
        return np.zeros((4, width - 1), np.float32)

    assert plan.materialize(0)[-1] == "batch"
    assert len(plan._score(scorer, 0, sequences, lengths, media)) == 4
    assert calls == [(64, media[::2]), (width, None)] * 2
    calls.clear()
    plan._current.sequences = sequences = [s[:66] + (9,) + s[67:] for s in sequences]
    assert plan.materialize(0)[-1] is None
    assert len(plan._score(scorer, 0, sequences, lengths, media)) == 4
    assert calls == [(width, media)] * 2


def test_the_grpo_trainer_warns_each_refusal_once_on_every_rank_and_hints_on_main(tmp_path, monkeypatch, capsys):
    import warnings
    from unsloth_zoo.mlx import grpo, trainer as mlx_trainer

    monkeypatch.delenv("UNSLOTH_GRPO_PREFIX_GROUPER", raising=False)
    reward = lambda completions, **_: [0.0] * len(completions)  # noqa: E731

    def trainer_for(**overrides):
        args = _grpo_config(tmp_path, beta=0.0, **overrides)
        return mlx_trainer.MLXGRPOTrainer(_tiny_model(), DecodingTokenizer(), _grpo_rows(), args=args,
                                          reward_funcs=reward)

    def refusals(trainer, settings):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("default")
            for prefix_grouper in settings:
                trainer.args.prefix_grouper = prefix_grouper
                trainer._create_grpo_plan(trainer.train_dataset, None, 1)
        return [str(w.message).split("since ")[1] for w in caught if "prefix_grouper is off" in str(w.message)]

    bnpo = "loss_type='bnpo' normalizes each micro-batch by its own tokens."
    assert refusals(trainer_for(loss_type="bnpo"), (False, True, True)) == [bnpo]
    # Only the model's own check finds that the tiny model's head has no runtime CCE.
    (reason,) = refusals(trainer_for(loss_type="dapo"), (True, True))
    assert reason.startswith("it scores through the runtime CCE head")
    main, other = (trainer_for(loss_type="bnpo", prefix_grouper=True) for _ in range(2))
    other._distributed_is_main_process = False
    assert other.is_main_process is False
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for trainer in (main, other):
            for _ in range(2):
                with pytest.raises(UserWarning, match="prefix_grouper is off"):
                    trainer._create_grpo_plan(trainer.train_dataset, None, 1)
    for trainer in (main, other):
        assert refusals(trainer, (True,)) == [bnpo] and refusals(trainer, (True,)) == []
    monkeypatch.setattr(grpo, "grpo_prefix_problem", lambda *_, **__: None)
    monkeypatch.setattr(grpo, "_is_vlm_model", lambda model: True)
    main, other = (trainer_for(loss_type="dapo") for _ in range(2))
    other._distributed_is_main_process = False
    assert other.is_main_process is False
    for trainer in (main, main, other):
        trainer._create_grpo_plan(trainer.train_dataset, None, 1)
    assert capsys.readouterr().out.count("prefix_grouper=True would run") == 1


def test_grpo_reward_models_are_scored_as_trl_scores_them(monkeypatch):
    import numpy as np
    import torch
    import transformers
    from unsloth_zoo.mlx.grpo import _RewardModel, calculate_rewards, grpo_reward_funcs, reward_function_name, reward_prompts_and_completions

    class Judge(torch.nn.Module):
        def __init__(self, nested=True):
            super().__init__()
            self.embed = torch.nn.Embedding(128, 2, _weight=torch.linspace(-1, 1, 256).reshape(128, 2))
            text = types.SimpleNamespace(pad_token_id=None)
            self.config = types.SimpleNamespace(_name_or_path="org/judge", pad_token_id=None, **({"get_text_config": lambda: text} if nested else {}))  # noqa: E501

        def forward(self, input_ids, attention_mask):
            assert torch.is_inference_mode_enabled()
            return types.SimpleNamespace(logits=(self.embed(input_ids) * attention_mask[..., None]).sum(1))

    class JudgeTokenizer:
        pad_token_id, eos_token, calls, template_kwargs = None, "~", [], {}
        pad_token = property(lambda self: None, lambda self, token: setattr(self, "pad_token_id", ord(token)))

        def apply_chat_template(self, messages, tools, tokenize, **kwargs):
            assert tokenize is False and {"tools": tools, **kwargs} == {"tools": None, **self.template_kwargs}
            return "|".join(f"{message['role']}:{message['content']}" for message in messages)

        def __call__(self, text, **kwargs):
            self.calls.append(kwargs)
            width = max(map(len, text))
            ids = torch.tensor([[ord(c) for c in row] + [self.pad_token_id] * (width - len(row)) for row in text])
            return {"input_ids": ids, "attention_mask": torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in text])}

    loaded = []
    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained", lambda name, **kw: loaded.append((name, kw)) or Judge(nested=False))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda name, **kw: loaded.append((name, kw)) or JudgeTokenizer())
    placed = []
    monkeypatch.setattr("unsloth_zoo.mlx.grpo._torch_accelerator", lambda: torch.device("cpu"))
    monkeypatch.setattr(Judge, "to", lambda self, device: placed.append((self, device)) or self, raising=False)
    judge, tokenizer = Judge().train(), JudgeTokenizer()
    funcs = grpo_reward_funcs([lambda completions, **_: [1.0] * len(completions), judge], [None, tokenizer])
    assert reward_function_name(funcs[1]) == "judge" and judge.config.get_text_config().pad_token_id == tokenizer.pad_token_id == ord("~") and not judge.training and placed == []  # noqa: E501
    shared = dict(token=False, local_files_only=True, trust_remote_code=False, subfolder="judge")
    options = dict(shared, revision="policy-ref", dtype="bfloat16", num_labels=1)
    by_id = grpo_reward_funcs("org/judge", model_init_kwargs=options, trust_remote_code=True)[0]
    assert loaded == [("org/judge", dict(shared, num_labels=1, dtype="bfloat16")), ("org/judge", shared)]
    assert options["revision"] == "policy-ref"
    assert by_id.model.config.pad_token_id == ord("~") and placed == [(by_id.model, torch.device("cpu"))]

    by_id.model.hf_device_map = {}
    assert _RewardModel(by_id.model, tokenizer, place=True).model is by_id.model and len(placed) == 1
    grpo_reward_funcs("org/judge", model_init_kwargs={"use_auth_token": False})
    assert all(kwargs.get("token") is False for _, kwargs in loaded[-2:])

    chat = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "It is "}]
    for raw, texts in (
        ([chat, chat], ["user:2+2?|assistant:It is 4", "user:2+2?|assistant:It is seven"]),
        ([chat[1:], chat[1:]], ["assistant:It is 4", "assistant:It is seven"]),
        (["2+2?", "1+1 is"], ["2+2?4", "1+1 isseven"]),
        (["2+2?", chat], ["2+2?4", "user:2+2?|assistant:It is seven"]),
        ([chat, "1+1 is"], ["user:2+2?|assistant:It is 4", "1+1 isseven"]),
    ):
        prompts, completions = reward_prompts_and_completions(raw, ["4", "seven"])
        rewards = calculate_rewards(
            funcs, [{"prompt": prompt} for prompt in raw], prompts=prompts, completions=completions,
            completion_ids=[[1], [2]], trainer_state=None)
        with torch.inference_mode():
            expected = judge(**tokenizer(texts)).logits[:, 0]
        assert np.allclose(rewards, np.stack([np.ones(2), expected.numpy()], axis=1)) and expected[0] != expected[1]
    assert set(map(repr, tokenizer.calls[:-1:2])) == {repr(dict(return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False))}
    funcs[1].chat_template_kwargs = tokenizer.template_kwargs = {"enable_thinking": False, "tools": [len]}
    funcs[1](prompts=[chat[:1]], completions=[chat[1:]])


def test_grpo_async_rewards_can_reuse_a_buffer():
    from functools import partial
    from unsloth_zoo.mlx.grpo import calculate_rewards

    buffer = [None, None]

    async def score(value, **kwargs):
        buffer[:] = [value, -value]
        return buffer

    rewards = calculate_rewards(
        [partial(score, 1.0), partial(score, 2.0)], [{"prompt": "q"}] * 2,
        prompts=["q", "q"], completions=["a", "b"], completion_ids=[[1], [2]], trainer_state=None,
    )
    assert rewards.tolist() == [[1.0, 2.0], [-1.0, -2.0]]


def test_grpo_rewards_advantages_and_reward_inputs_follow_trl(monkeypatch):
    import asyncio
    import functools
    import numpy as np
    import torch
    from unsloth_zoo.mlx.grpo import GRPOObjective, GRPOSampling, calculate_rewards, create_grpo_batch_plan, cut_completion, group_advantages, reward_prompts_and_completions  # noqa: E501

    seen = {}

    def correct(prompts, completions, completion_ids, answer, trainer_state, **kwargs):
        seen.update(completion_ids=completion_ids, answer=answer, state=trainer_state, extra=kwargs)
        return [None if i == 1 else float(c[0]["content"].endswith("4")) for i, c in enumerate(completions)]

    prompt = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "It is "}]
    prompts, completions = reward_prompts_and_completions([prompt] * 4, ["4", "5", "4", "4"])
    assert prompts[0] == prompt[:1] and len(prompt) == 2 and completions[1][0]["content"] == "It is 5"
    assert reward_prompts_and_completions(["2+2?"], ["4"]) == (["2+2?"], ["4"])
    structured = [prompt[0], {"role": "assistant", "content": [{"type": "text", "text": "It is "}]}]
    assert reward_prompts_and_completions(["q", structured], ["a", "4"])[1] == ["a", [{"role": "assistant", "content": "It is 4"}]]
    structured[-1]["content"] = ["It", {"type": "text", "text": " is"}, " "]
    assert reward_prompts_and_completions([structured], ["4"])[1][0][0]["content"] == "It is 4"
    rows = [{"prompt": prompt, "answer": "4", "level": i} for i in range(4)]
    rows[0]["image"], rows[2]["audio"] = "a", "b"
    with pytest.warns(UserWarning, match="every reward function returned None"):
        rewards = calculate_rewards(
            [correct, lambda completions, **_: [None, None, 0.5, None]], rows, prompts=prompts, completions=completions,
            completion_ids=[[1]] * 4, trainer_state="state",
        )
    assert seen["answer"] == ["4"] * 4 and seen["state"] == "state"
    assert seen["extra"] == dict(level=[0, 1, 2, 3], image=["a", None, None, None], audio=[None, None, "b", None])
    rows = [{"prompt": prompt, "answer": "4", "level": i} for i in range(4)]
    logged, extra = [], {}

    async def graded(completions, log_metric, log_extra, **_):
        log_metric("graded/calls", 1.0)
        log_extra("why", ["ok"] * len(completions))
        return [2.0] * len(completions)
    both = calculate_rewards([graded, correct], rows, prompts=prompts, completions=completions, completion_ids=[[1]] * 4, trainer_state=None, log_extra=extra.__setitem__, log_metric=lambda *a: logged.append(a))  # noqa: E501
    assert both[:, 0].tolist() == [2.0] * 4 and np.array_equal(both[:, 1], rewards[:, 0], equal_nan=True)
    assert logged == [("graded/calls", 1.0)] and extra == {"why": ["ok"] * 4}
    met = []

    async def meet(completions, score, **_):
        met.append(score)
        await asyncio.sleep(0)
        return [score * len(met)] * len(completions)

    class Meets:
        async def __call__(self, completions, score, **_):
            return await meet(completions, score)

    async def notebook():
        return calculate_rewards([functools.partial(meet, score=3.0), lambda completions, **_: [1.0] * len(completions), functools.partial(Meets(), score=5.0)], rows, prompts=prompts, completions=completions, completion_ids=[[1]] * 4, trainer_state=None)  # noqa: E501
    assert asyncio.run(notebook()).tolist() == [[6.0, 1.0, 10.0]] * 4
    cache = []
    yields = lambda completions, **_: (cache.append(1) or 1.0 for _ in completions)  # noqa: E731
    assert calculate_rewards([yields, lambda completions, **_: [float(len(cache))] * 4], rows, prompts=prompts, completions=completions, completion_ids=[[1]] * 4, trainer_state=None)[:, 1].tolist() == [4.0] * 4  # noqa: E501
    shared = torch.zeros(4)
    reuse = lambda value: lambda completions, **_: shared.fill_(value)  # noqa: E731
    assert calculate_rewards([reuse(1.0), reuse(2.0)], rows, prompts=prompts, completions=completions, completion_ids=[[1]] * 4, trainer_state=None).tolist() == [[1.0, 2.0]] * 4  # noqa: E501
    def legacy(prompts, completions, completion_ids, trainer_state, answer, level):
        return [1.0] * len(completions)
    assert calculate_rewards([legacy], rows, prompts=prompts, completions=completions, completion_ids=[[1]] * 4, trainer_state=None, log_extra=extra.__setitem__, log_metric=print).tolist() == [[1.0]] * 4  # noqa: E501
    advantages, stats = group_advantages(rewards, [1.0, 2.0], 2, "group")
    assert np.allclose(advantages, np.array([0.0, 0.0, 0.5, -0.5]) / (np.sqrt(0.5) + 1e-4), rtol=1e-6)
    assert stats == pytest.approx({"reward": 4 / 3, "reward_std": 0.7071, "frac_reward_zero_std": 0.0}, rel=1e-3)
    assert group_advantages(np.ones((4, 1), np.float32), [1.0], 2, "group")[1]["frac_reward_zero_std"] == 1.0
    assert np.allclose(group_advantages(rewards, [1.0, 2.0], 2, "none")[0], [0.0, 0.0, 0.5, -0.5])
    assert np.allclose(group_advantages(rewards, [1.0, 2.0], 2, "batch")[0], np.array([0.0, 0.0, 0.5, -0.5]) / (np.sqrt(1 / 3) + 1e-4), rtol=1e-6)  # noqa: E501
    with pytest.raises(ValueError, match="returned 1 rewards for 4"):
        calculate_rewards([lambda **_: [0.0]], rows, prompts=prompts, completions=completions, completion_ids=[[1]] * 4, trainer_state=None)  # noqa: E501
    assert cut_completion([5, 9, 7], "stop", eos_id=9, pad_id=0) == ([5, 9], False)
    assert cut_completion([5, 6], "stop", eos_id=9, pad_id=0) == ([5, 6, 9], False)
    assert cut_completion([5, 6], "length", eos_id=9, pad_id=0) == ([5, 6], True)
    assert cut_completion([5, 0], "length", eos_id=9, pad_id=0) == ([5, 0], False)
    assert cut_completion([5, 7, 9], "length", eos_id=(9, 7), pad_id=0) == ([5, 7], False)
    assert cut_completion([5, 6], "stop", eos_id=(9, 7), pad_id=0, stop_id=7) == ([5, 6, 7], False)
    assert cut_completion([9, 5], None, eos_id=(9, 7), pad_id=0, whole=True) == ([9, 5], True)
    class TurnTokenizer(DecodingTokenizer):
        apply_chat_template = lambda self, messages, **kwargs: "".join(f"<{m['role']}>{m['content']}~{kwargs.get('end', '')}\n" for m in messages) + "^\n" * self.opens(messages[-1]["role"], kwargs["add_generation_prompt"])  # noqa: E501, E731
        opens = lambda self, last, asked: asked  # noqa: E731
        decode = lambda self, ids, **kwargs: "".join(" " if token == 13 else "x" for token in ids)  # noqa: E731
        get_added_vocab = lambda self: {"~": 43, "|": 41, "^": 11}  # noqa: E731
    class TurnProcessor:
        tokenizer = TurnTokenizer()
        apply_chat_template = lambda self, messages, **kwargs: "".join(part["text"] for m in messages for part in m["content"]) + "~" + "^" * kwargs.get("add_generation_prompt", True)  # noqa: E501, E731
    plan = lambda dataset, **options: create_grpo_batch_plan(dataset, TurnTokenizer(), **options, num_generations=2, batch_size=2, steps_per_generation=1, num_iterations=1, grad_accum=1, sampling=GRPOSampling(max_tokens=3), max_seq_length=64, shuffle=False, num_batches=1, chat_template_kwargs={"end": "|"}).stop_ids_for(None)  # noqa: E501, E731
    chat = [{"prompt": [{"role": "user", "content": "a"}]}] * 2
    with pytest.warns(UserWarning, match="end-of-turn token 'x' .id 41."):
        assert (plan(chat), plan([{"prompt": "a"}] * 2)) == ((2, 41), (2,))  # noqa: E501
    assert plan(chat, processor=TurnProcessor(), model_config={}) == (2, 43)
    TurnProcessor.apply_chat_template = lambda self, messages, **kwargs: "".join(m["content"] + "~" for m in messages) + "^" * kwargs["add_generation_prompt"]  # noqa: E501
    assert plan(chat, processor=TurnProcessor(), model_config={}) == (2, 43)
    assert plan([{"prompt": "a"}, *chat], processor=TurnProcessor(), model_config={}) == (2, 43)
    TurnProcessor.apply_chat_template = None
    assert plan(chat, processor=TurnProcessor(), model_config={}) == (2, 41)
    for opens, stops in ((lambda self, last, asked: 1 + asked, (2,)),  # noqa: E501
                         (lambda self, last, asked: last == "user", (2, 41)), (lambda self, last, asked: asked and last == "user", (2, 41))):
        TurnTokenizer.opens = opens
        assert plan(chat) == stops
    TurnTokenizer.get_added_vocab = lambda self: {"~": 43, "^": 11}
    assert plan(chat) == (2,)
    TurnTokenizer.get_added_vocab = lambda self: {"|": 41}
    monkeypatch.setenv("UNSLOTH_RL_END_OF_TURN_STOP", "0")
    assert plan(chat) == (2,)
    assert GRPOObjective(epsilon=0.3).epsilon_high == 0.3
    with pytest.raises(ValueError, match="CUDA Unsloth supports"):
        GRPOObjective(loss_type="gspo")


@pytest.mark.parametrize("scale_rewards", ["group", "batch", "none"])
def test_grpo_leaves_an_unscored_completion_out(scale_rewards):
    import numpy as np
    from unsloth_zoo.mlx.grpo import group_advantages

    def advantages(*rewards):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return group_advantages(np.array(rewards, np.float32)[:, None], [1.0], 4, scale_rewards)

    nan = np.nan
    for alike in ((-1, -1, -1, nan), (1, 1, 1, nan), (1, nan, nan, nan), (nan, nan, nan, nan)):
        assert not advantages(*alike)[0].any()
    uneven, stats = advantages(12345.678, 12345.678, 12345.678, nan)
    assert not uneven.any() and stats["reward_std"] == 0.0 and stats["frac_reward_zero_std"] == 1.0
    mixed, stats = advantages(1, -1, 1, nan)
    assert np.allclose(mixed, np.array([2, -4, 2, 0]) / 3 / (1 if scale_rewards == "none" else np.sqrt(4 / 3) + 1e-4), rtol=1e-6)  # noqa: E501
    assert stats == pytest.approx({"reward": 1 / 3, "reward_std": np.sqrt(4 / 3), "frac_reward_zero_std": 0.0})
    assert np.allclose(advantages(11, 9, 11, nan)[0], mixed, rtol=1e-6)


def test_grpo_logs_the_reward_of_the_generations_that_were_scored(monkeypatch):
    from unsloth_zoo.mlx.grpo import GRPOObjective

    rewards = [None] * 4
    plan = _grpo_window(monkeypatch, GRPOObjective("grpo", 0.0), rewards)[2]
    rewards[:] = [0.0, 1.0, 2.0, 5.0]
    plan.materialize(2)
    metrics = plan.pop_metrics()
    assert metrics["reward"] == metrics["rewards/<lambda>/mean"] == 2.0
    assert metrics["reward_std"] == pytest.approx(2 ** 0.5)
    rewards[:] = [None] * 4
    plan.materialize(4)
    assert math.isnan(plan.pop_metrics()["reward"])


@pytest.mark.parametrize("settings", [
    dict(repetition_penalty=1.3, temperature=0.7, top_k=4),
    dict(temperature=1.4, min_p=0.15), dict(top_p=0.6), dict(top_p=0.0),
    dict(top_k=3, top_p=0.9, min_p=0.2),
])
def test_grpo_rollout_warper_matches_hf_sampling_processors(settings):
    import torch
    from transformers.generation import logits_process as hf
    from unsloth_zoo.mlx.grpo import GRPOSampling, _rollout_sampling, hf_logits_warper

    sampling = GRPOSampling(**settings)
    prompt, generated = [5, 1, 5, 7], [2, 9]
    logits = torch.randn(1, 12, generator=torch.Generator().manual_seed(1)) * 3
    ours = hf_logits_warper(sampling, prompt)(torch.tensor(prompt[-1:] + generated), logits.clone())
    expected = hf.LogitsProcessorList([
        hf.RepetitionPenaltyLogitsProcessor(sampling.repetition_penalty),
        hf.TemperatureLogitsWarper(sampling.temperature), *(
            [hf.TopKLogitsWarper(sampling.top_k)] if sampling.top_k else []),
        hf.TopPLogitsWarper(sampling.top_p), *(
            [hf.MinPLogitsWarper(sampling.min_p)] if sampling.min_p else []),
    ])(torch.tensor([prompt + generated]), logits.clone())
    assert torch.equal(torch.isinf(ours), torch.isinf(expected)) and 0 < torch.isinf(ours).sum() < 12
    assert torch.allclose(ours[~torch.isinf(ours)], expected[~torch.isinf(expected)], rtol=1e-5)
    penalized, scores = GRPOSampling(repetition_penalty=2.0), torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    plain = hf_logits_warper(penalized, [1, 2])(torch.tensor([2]), scores.clone())
    for placeholder in (-2, 9):
        assert torch.equal(hf_logits_warper(penalized, [placeholder, 1, placeholder])(torch.tensor([placeholder, 2]), scores.clone()), plain)
    tied =hf_logits_warper(GRPOSampling(top_p=0.5), [1])(torch.tensor([1]), torch.tensor([[0.0, 1.0, 1.0, 1.0]]))
    assert torch.isfinite(tied).sum() == 2  # HF keeps two of the three tied logits
    tied = hf_logits_warper(GRPOSampling(top_p=0), [1])(torch.tensor([1]), torch.tensor([[0.0, 2.0, 2.0]]))
    assert torch.isfinite(tied).tolist() == [[False, True, False]]
    plain, rows = GRPOSampling(**{**settings, "repetition_penalty": 1.0}), torch.randn(3, 12) * 3
    batched = _rollout_sampling(plain, ())[1](rows[:, None])[:, 0]
    assert torch.allclose(batched, torch.cat([hf_logits_warper(plain, [1])(torch.tensor([1]), row[None]) for row in rows]))


@pytest.mark.parametrize("rows,active,expected", [(16, 0, 32), (64, 0, 48), (64, 16384 * 2 * 40, 32), (40, 0, 40)])
def test_grpo_rollouts_decode_the_whole_generation_when_its_cache_fits(monkeypatch, rows, active, expected):
    from unsloth_zoo.mlx import grpo

    monkeypatch.setattr(grpo.mx, "device_info", lambda *_: {"max_recommended_working_set_size": 16384 * 2 * 48}, raising=False)
    monkeypatch.setattr(grpo.mx, "get_active_memory", lambda: active, raising=False)
    config = types.SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2, num_attention_heads=4, hidden_size=16)
    assert grpo._rollout_rows(types.SimpleNamespace(args=config), rows, 10) == expected  # one 256-position block, 16384 bytes
    assert grpo._rollout_rows(types.SimpleNamespace(), rows, 10) == 32


def test_grpo_rollout_rows_are_sized_by_every_layer_or_more_where_the_made_caches_hold_more():
    from unsloth_zoo.mlx.grpo import _cache_bytes_per_row

    full, linear, sliding = types.SimpleNamespace(keys=None), types.SimpleNamespace(cache=[None, None]), types.SimpleNamespace(keys=None, max_size=1024)  # noqa: E501
    model = lambda caches, **config: types.SimpleNamespace(config={"text_config": config}, language_model=types.SimpleNamespace(make_cache=lambda: caches))  # noqa: E501, E731
    gemma_4_31b = dict(num_hidden_layers=60, num_attention_heads=32, num_key_value_heads=16, num_global_key_value_heads=4, head_dim=256, global_head_dim=512)  # noqa: E501
    qwen3_5_0_8b = model([linear if i % 4 < 3 else full for i in range(24)], num_hidden_layers=24, num_attention_heads=8, num_key_value_heads=2, head_dim=256, linear_num_key_heads=16, linear_key_head_dim=128, linear_num_value_heads=16, linear_value_head_dim=128, linear_conv_kernel_dim=4)  # noqa: E501
    assert _cache_bytes_per_row(model([sliding if i % 6 < 5 else full for i in range(60)], **gemma_4_31b), 2048) == 32768 * (10 * 2048 + 50 * 1024)  # noqa: E501
    assert _cache_bytes_per_row(qwen3_5_0_8b, 256) == 6 * 2048 * 256 + 18 * 4 * (16 * 128 * 128 + 3 * 6144) and _cache_bytes_per_row(qwen3_5_0_8b, 2048) == 24 * 2048 * 2048  # noqa: E501


@pytest.mark.parametrize("dtype,element", [("bfloat16", 2), ("float32", 4)])
def test_grpo_rollout_rows_count_the_cache_dtype_the_embedding_gives(dtype, element):
    import mlx.core as mx
    import mlx.nn as nn
    from unsloth_zoo.mlx.grpo import _cache_bytes_per_row

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(8, 4)
            self.model.embed_tokens.weight = self.model.embed_tokens.weight.astype(getattr(mx, dtype))
            self.args = types.SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2, num_attention_heads=4, hidden_size=16)  # noqa: E501

    assert _cache_bytes_per_row(Model(), 10) == _cache_bytes_per_row(Model(), 256) == 2 * element * 2 * 2 * 4 * 256


@pytest.mark.parametrize("bsz,spg,iterations,shuffle", [(4, 2, 1, True), (2, 3, 2, True), (6, 1, 1, False)])
def test_grpo_plan_order_follows_trl_repeat_sampler(bsz, spg, iterations, shuffle):
    from trl.trainer.utils import RepeatSampler
    from unsloth_zoo.mlx.grpo import GRPOSampling, create_grpo_batch_plan

    dataset = [{"prompt": f"q{index}"} for index in range(11)]
    plan = create_grpo_batch_plan(
        dataset, Tokenizer(), num_generations=2, batch_size=bsz, steps_per_generation=spg,
        num_iterations=iterations, grad_accum=2, sampling=GRPOSampling(max_tokens=4),
        max_seq_length=32, shuffle=shuffle, seed=7, num_epochs=2,
    )
    sampler = RepeatSampler(dataset, 2, bsz * spg // 2, iterations * spg, shuffle, seed=7)
    expected = [index for _ in range(2) for index in sampler][::2]
    visits = [prompt for entry in plan.schedule for prompt in entry]
    assert visits == expected and plan.cycle_length * 2 == len(plan.schedule)
    assert plan.with_old_logps == (2 % (spg * iterations) != 0)


def test_grpo_no_positive_resampling_follows_unsloth_cuda(monkeypatch):
    import numpy as np
    import torch
    import mlx.core as mx
    from unsloth_zoo.mlx import generate as generate_module
    from unsloth_zoo.mlx.grpo import GRPOSampling, _npr_row_key, create_grpo_batch_plan

    monkeypatch.setenv("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", "1")
    monkeypatch.setenv("UNSLOTH_GRPO_NPR_PASS_RATE", "0.5")
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, tokenizer, requests, defaults=None: [
        types.SimpleNamespace(token_ids=[3], finish_reason="length") for _ in requests])
    dataset = [{"prompt": "q" * (1 + 20 * (index % 5)), "answer": index, "passes": passes}
               for index, passes in enumerate((0, 2, 0, 2, 1, 2))]
    reward = lambda completion_ids, passes, **_: [float(row % 2 < count) for row, count in enumerate(passes)]  # noqa: E731

    def build(state=None, **length):
        plan = create_grpo_batch_plan(
            dataset, DecodingTokenizer(), num_generations=2, batch_size=2, steps_per_generation=1, num_iterations=1,
            grad_accum=1, sampling=GRPOSampling(max_tokens=2), max_seq_length=128, shuffle=True, seed=1, **length)
        plan.load_npr_state(json.loads(json.dumps(state)))
        plan.bind(lambda ids: mx.zeros((*ids.shape, 8)), [reward], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))
        return plan

    plan = build(num_epochs=3)
    first = [prompt for entry in plan.schedule[:6] for prompt in entry]
    for index in range(6):
        plan[index]
    assert plan.pop_metrics()["npr/batch_pass_rate"] == pytest.approx(3.5 / 6) and plan.schedule[6:12] == plan.schedule[:6]
    plan[6]
    generator = torch.Generator()
    generator.manual_seed(1)
    assert first == torch.randperm(6, generator=generator).tolist()
    kept = [index for index in torch.randperm(6, generator=generator).tolist() if index not in (1, 3, 4, 5)]
    pool = sorted(kept)
    while len(kept) < 6:
        kept.extend(pool[j] for j in torch.randperm(len(pool), generator=generator).tolist())
    assert [entry[0] for entry in plan.schedule[6:12]] == kept[:6] and plan.schedule[12:] == plan.schedule[:6]
    assert {plan.width_rungs(index) for index in range(len(plan.schedule))} == {(33, 65, 97)}
    short = build(num_batches=8)
    for index in range(7):
        short[index]
    resumed = build(short.npr_state(), num_epochs=3)
    assert resumed.schedule[6:12] == plan.schedule[6:12] and resumed._npr_stats == plan._npr_stats
    for index in range(7, 12):
        plan[index], resumed[index]
    at_end = build(plan.npr_state(), num_epochs=3)
    for run in (plan, resumed, at_end):
        run[12]
    assert plan.schedule[12:] == resumed.schedule[12:] == at_end.schedule[12:] != plan.schedule[6:12]
    assert plan.npr_state() == resumed.npr_state() == at_end.npr_state()
    keys = [_npr_row_key({"prompt": "q", "rubric": value}) for value in (
        {"a": 1, "b": ["x"]}, {"b": ["x"], "a": 1}, {"a": 1, "b": ["y"]}, '{"a":1,"b":["x"]}')]
    assert keys[0] == keys[1] and len(set(keys)) == 3
    tensors = [torch.zeros(2), torch.ones(2), torch.tensor(1), torch.tensor(2, dtype=torch.bfloat16)]
    for row in (lambda value: {"prompt": "q", "image": value}, lambda value: {"prompt": [{"content": [value]}]}):
        assert len({_npr_row_key(row(value)) for value in tensors}) == 4
        assert _npr_row_key(row(tensors[0])) == _npr_row_key(row(tensors[0].clone().requires_grad_()))
    one, two = tensors[2:]
    assert len({_npr_row_key({"prompt": "q", "answer": a, "low": b, "high": c}) for a, b, c in (
        (one, one, two), (two, one, two), (one, two, one))}) == 3
    assert _npr_row_key({"prompt": "q", "images": [one, two]}) != _npr_row_key({"prompt": "q", "images": [two, one]})
    rubric = lambda answer, held: _npr_row_key({"prompt": "q", "rubric": {"value": held, "answer": answer}})  # noqa: E731
    assert rubric("yes", one) != rubric("no", one) and rubric("1", one) != rubric(1, one)
    assert rubric("yes", [object(), lambda: 0]) == rubric("yes", [object(), lambda: 0])
    words = lambda *parts: rubric("yes", np.array(["".join(part) for part in parts], dtype=object))  # noqa: E731
    assert words("ab", "c") == words("ab", "c") != words("ab", "d")
    assert rubric("yes", np.array([-1], np.int8)) != rubric("yes", np.array([255], np.uint8))


def test_grpo_prompts_render_as_trl_and_unsloth_pass_them(monkeypatch):
    from unsloth_zoo.mlx.grpo import GRPOSampling, create_grpo_batch_plan, render_grpo_prompt

    tokenizer = CapturingTokenizer()
    tokenizer.chat_template = "{{ reasoning_effort }}{{ label }}"
    user, assistant = {"role": "user", "content": "hi"}, {"role": "assistant", "content": "so"}
    render_grpo_prompt(tokenizer, {"prompt": [user], "reasoning_effort": "low", "label": "x", "level": 3})
    render_grpo_prompt(tokenizer, {"prompt": [user, assistant]})
    assert [kwargs for _, kwargs in tokenizer.calls] == [
        {"tokenize": False, "add_generation_prompt": True, "reasoning_effort": "low"},
        {"tokenize": False, "continue_final_message": True},
    ]
    render_grpo_prompt(tokenizer, {"prompt": [user], "reasoning_effort": "low"}, chat_template_kwargs={"reasoning_effort": "high"})
    assert tokenizer.calls[-1][1]["reasoning_effort"] == "high"
    with pytest.raises(ValueError, match="user or assistant"):
        render_grpo_prompt(tokenizer, {"prompt": [{"role": "system", "content": "s"}]})
    options = dict(num_generations=2, batch_size=2, steps_per_generation=1, num_iterations=1, grad_accum=1,
                   sampling=GRPOSampling(max_tokens=2), max_seq_length=4)
    with pytest.raises(ValueError, match="row 1 encodes to a 4-token"):
        create_grpo_batch_plan([{"prompt": "a"}, {"prompt": "abcd"}], Tokenizer(), **options)
    with pytest.warns(UserWarning, match="1 prompt.*max_prompt_length=1"):
        create_grpo_batch_plan([{"prompt": "a"}, {"prompt": "ab"}], Tokenizer(), max_prompt_length=1, **options)
    with pytest.raises(ValueError, match="fewer than the 2"):
        create_grpo_batch_plan([{"prompt": "a"}], Tokenizer(), **{**options, "batch_size": 4})
    with pytest.raises(ValueError, match="row 0 has no prompt"):
        create_grpo_batch_plan([{"text": "a"}], Tokenizer(), **options)
    tokenizer = type("Unpadded", (Tokenizer,), {"pad_token_id": None})()
    plan = create_grpo_batch_plan([{"prompt": "a" * 32}, {"prompt": "a" * 40}], tokenizer, **{
        **options, "batch_size": 4, "max_seq_length": 200, "sampling": GRPOSampling(max_tokens=30)})
    assert plan.pad_id == 2 and plan.width_rungs(0) == (65, 97)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.warns(UserWarning, match="numpy instead of TRL's torch.randperm"):
        orders = [create_grpo_batch_plan([{"prompt": "a"}] * 4, Tokenizer(), **{**options, "seed": 5}).schedule for _ in "ab"]
    assert orders[0] == orders[1] == ((3,), (1,), (2,), (0,))


def test_grpo_chat_template_kwargs_reach_prompts_and_reward_models(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import trainer as mlx_trainer
    from unsloth_zoo.mlx.grpo import GRPOSampling, _RewardModel, create_grpo_eval_plan

    tokenizer = CapturingTokenizer()
    reward_model, own = _RewardModel.__new__(_RewardModel), type("Own", (), {"chat_template_kwargs": {"x": 1}, "__call__": len})()  # noqa: E501
    args = _grpo_config(tmp_path, chat_template_kwargs='{"enable_thinking": false}', model_init_kwargs='{"dtype": "x"}', trust_remote_code=True)  # noqa: E501
    wrap, wrapped = mlx_trainer.grpo_reward_funcs, []
    monkeypatch.setattr(mlx_trainer, "grpo_reward_funcs", lambda *a, **kw: wrapped.append(kw) or wrap(*a, **kw))
    trainer = mlx_trainer.MLXGRPOTrainer(_tiny_model(), tokenizer, [{"prompt": [{"role": "user", "content": "q"}]}] * 4, args=args, reward_funcs=[own, reward_model])  # noqa: E501
    assert own.chat_template_kwargs == {"x": 1}
    assert wrapped == [{"model_init_kwargs": {"dtype": "x"}, "trust_remote_code": True}]
    tokenizer.calls.clear()
    create_grpo_eval_plan(trainer.train_dataset, tokenizer, num_generations=1, batch_size=1, sampling=GRPOSampling(max_tokens=2), max_seq_length=64, chat_template_kwargs=args.chat_template_kwargs)  # noqa: E501
    plan = trainer._create_grpo_plan(trainer.train_dataset, num_batches=2, num_epochs=None)
    assert args.chat_template_kwargs == reward_model.chat_template_kwargs == plan.chat_template_kwargs == {"enable_thinking": False}  # noqa: E501
    assert tokenizer.calls and all(kwargs["enable_thinking"] is False for _, kwargs in tokenizer.calls)
    processor, trainer._is_vlm, trainer._resolve_vlm_processor = CapturingTokenizer(), True, lambda: processor
    processor.tokenizer, processor.additional_eos_token_ids = tokenizer, [5]
    model = types.SimpleNamespace(_config={"text_config": {"eos_token_id": [4, None]}}, config=types.SimpleNamespace(text_config=types.SimpleNamespace(eos_token_id=9)))  # noqa: E501
    assert trainer._create_grpo_plan(trainer.train_dataset, num_batches=2, num_epochs=None).stop_ids_for(model) == (2, 4, 5)  # noqa: E501


def test_grpo_evaluates_with_num_generations_eval(tmp_path, monkeypatch):
    import numpy as np
    from unsloth_zoo.mlx import trainer as mlx_trainer
    from unsloth_zoo.mlx.grpo import group_advantages, scalerl_sample_weights

    rewards = np.array([[1.0], [3.0]], np.float32)
    advantages, stats = group_advantages(rewards, [1.0], 1, "group")
    assert not advantages.any() and stats["frac_reward_zero_std"] == 1.0
    assert group_advantages(rewards[:1], [1.0], 1, "batch")[0].tolist() == [0.0]
    weights, excluded = scalerl_sample_weights(rewards[:, 0], 1, np.array([4, 4]), True, False)
    assert (weights.tolist(), excluded) == ([0.0, 0.0], 1.0)
    plans, create = [], mlx_trainer.create_grpo_eval_plan
    monkeypatch.setattr(mlx_trainer, "create_grpo_eval_plan", lambda *a, **kw: plans.append(create(*a, **kw)) or plans[-1])
    args = _grpo_config(tmp_path, max_steps=2, eval_steps=2, per_device_eval_batch_size=1, num_generations_eval=1, chat_template_kwargs={"x": 1})  # noqa: E501
    trainer = mlx_trainer.MLXGRPOTrainer(_tiny_model(), DecodingTokenizer(), _grpo_rows(), eval_dataset=_grpo_rows(2), args=args, reward_funcs=lambda completions, **_: [1.0] * len(completions))  # noqa: E501
    _run_generation_trainer(trainer, monkeypatch, [])
    assert [(plan.num_generations, plan.chat_template_kwargs) for plan in plans] == [(1, {"x": 1})]


def test_grpo_prompts_are_tokenized_without_special_tokens_as_trl():
    from unsloth_zoo.mlx.grpo import GRPOSampling, create_grpo_batch_plan

    class SpecialTokenizer(Tokenizer):
        bos_token = "<s>"

        def encode(self, text, add_special_tokens=True):
            ids = super().encode(text)
            return [1, *ids, 2] if add_special_tokens else ids

    tokenizer = SpecialTokenizer()
    plan = create_grpo_batch_plan(
        [{"prompt": "ab"}, {"prompt": [{"role": "user", "content": "c"}]}], tokenizer,
        num_generations=2, batch_size=2, steps_per_generation=1, num_iterations=1, grad_accum=1,
        sampling=GRPOSampling(max_tokens=2), max_seq_length=64,
    )
    assert plan._prompt_ids == [
        tuple(tokenizer.encode("ab", add_special_tokens=False)),
        tuple(tokenizer.encode("<user>c<assistant>", add_special_tokens=False)),
    ]


def test_grpo_plan_generates_scores_and_replays_each_generation(monkeypatch):
    import numpy as np
    import mlx.core as mx
    from unsloth_zoo.mlx import generate as generate_module
    from unsloth_zoo.mlx.grpo import GRPOSampling, completion_logps, create_grpo_batch_plan, format_completions

    class Model:
        _config = {"eos_token_id": [9, 2]}

        def __call__(self, ids):
            return ids.astype(mx.float32)[..., None] * mx.arange(16).astype(mx.float32) * 0.01

    class Reference:
        def forward(self, model, batch, lengths, *, response_scorer):
            seen["width"] = batch.shape[1]
            return response_scorer(model, batch, lengths) - 1.0

    calls, seen = [], {}

    def fake_generate_batch(model, tokenizer, requests, *, defaults=None):
        calls.append((requests, defaults))
        return [
            types.SimpleNamespace(token_ids=[1] * r.max_tokens, finish_reason="length") if row % 2 else
            types.SimpleNamespace(token_ids=[1], finish_reason="stop", stop_token_id=9 if row == 2 else None)
            for row, r in enumerate(requests)
        ]

    def stopped(completions, completion_ids, answer, log_metric, log_extra, **kwargs):
        log_extra("tokens", [len(ids) for ids in completion_ids])
        seen.update(completions=completions, ids=completion_ids, answer=answer)
        [log_metric("stopped/length", len(ids)) for ids in completion_ids]
        return [float(ids[-1] in (2, 9)) for ids in completion_ids]

    monkeypatch.setattr(generate_module, "generate_batch", fake_generate_batch)
    monkeypatch.setattr("unsloth_zoo.mlx.grpo._rollout_rows", lambda model, rows, tokens: 7)
    dataset = [{"prompt": "a" * (index + 1), "answer": index} for index in range(4)]
    with pytest.warns(UserWarning, match="1 prompt"):
        plan = create_grpo_batch_plan(
            dataset, DecodingTokenizer(), num_generations=2, batch_size=2, steps_per_generation=2,
            num_iterations=2, grad_accum=1, sampling=GRPOSampling(max_tokens=3, temperature=0.5), score_temperature=0.7,
            max_seq_length=6, mask_truncated_completions=True, with_reference=True,
            shuffle=False, num_batches=8,
        )
    plan.bind(Model(), [stopped], reference_policy=Reference(), trainer_state=types.SimpleNamespace(num_input_tokens_seen=0), keep_completions=True)
    first = plan.materialize(0)
    assert [line.split(" | ")[2] for line in format_completions(plan.completions, 1).split("\n")[1:]] == ["tokens", "2", "3", "2", "3"]
    replayed = [plan[index][0].tolist() for index in (1, 2, 3)]
    assert replayed[1:] == [first[0].tolist(), replayed[0]] != [replayed[0]] * 2 and len(calls) == 1
    requests, defaults = calls[0]
    assert defaults.stop_token_ids == (2, 9) and defaults.token_ids_only and defaults.share_prompt_prefill and defaults.prefill_batch_size == 7 and [r.max_tokens for r in requests] == [3] * 4
    assert len({r.sampling.seed for r in requests}) == 4 and not GRPOSampling().warps
    assert defaults.batched_draws and defaults.logits_warp is not None and requests[0].logits_processors is None
    assert [r.prompt_token_ids for r in requests] == [(14,), (14,), (14, 14), (14, 14)]
    assert seen["ids"] == [[1, 2], [1, 1, 1], [1, 9], [1, 1, 1]]
    assert seen["completions"][:2] == ["b", "bbb"] and seen["answer"] == [0, 0, 1, 1]
    tokens, lengths, normalizers, advantages, kept, old, ref = first
    assert normalizers.tolist() == [2.0, 4.0] and tokens.shape == (2, 6)
    assert plan[1][4].tolist() == [0, 1]  # the seeded shuffle moved a truncated row ahead of a stopped one
    for micro in (first, plan[1]):
        ends = [end for _, end in micro[1].tolist()]
        assert [bool(flag) for flag in micro[4].tolist()] == [row[end - 1] in (2, 9) for row, end in zip(micro[0].tolist(), ends)]  # noqa: E501
        assert np.allclose(np.array(micro[3]), [(0.5 if flag else -0.5) / (np.sqrt(0.5) + 1e-4) for flag in micro[4].tolist()])  # noqa: E501
    ends = [end for _, end in lengths.tolist()]
    logps = np.array(completion_logps(Model(), tokens, 0.7))
    positions = np.arange(1, 6)[None, :] < np.array(ends)[:, None]
    assert np.allclose(np.array(old)[positions], logps[positions]) and np.allclose(np.array(ref)[positions], logps[positions] - 1)  # noqa: E501
    metrics = plan.pop_metrics()
    assert metrics["completions/clipped_ratio"] == 0.5 and metrics["completions/mean_terminated_length"] == 2.0
    assert metrics["completions/mean_length"] == 2.5 and metrics["rewards/stopped/std"] == pytest.approx(3 ** -0.5)
    assert metrics["rewards/stopped/mean"] == 0.5 and metrics["num_tokens"] == 16 and plan.pop_metrics() == {}
    assert metrics["stopped/length"] == 2.5
    plan.materialize(4)
    assert len(calls) == 2 and calls[1][0][0].prompt_token_ids == (14, 14, 14)
    assert [r.max_tokens for r in calls[1][0]] == [3, 3, 2, 2]
    plan.start_at(6)
    plan.set_shape_plan(types.SimpleNamespace(report=types.SimpleNamespace(action="bucket"), endpoint_for=lambda family, width: 8))
    planned = plan[6]  # an eager fetch, as after a compile fallback
    assert len(calls) == 3 and calls[2][0][0].sampling.seed != calls[1][0][0].sampling.seed and plan.width_rungs(6) == (6,)
    assert planned[0].shape == (2, 8) and planned[5].shape == planned[6].shape == (2, 7) and seen["width"] == 8
    assert calls[0][1].completion_batch_size == 7


@pytest.mark.parametrize("rows,rope,shared", [(4, "RoPE", True), (3, "RoPE", False), (4, "SuScaledRoPE", False)])
def test_grpo_rollout_shares_prompt_prefill_only_in_one_wave_with_position_only_rope(monkeypatch, rows, rope, shared):
    import mlx.core as mx
    import mlx.nn as nn
    from unsloth_zoo.mlx import generate as generate_module
    from unsloth_zoo.mlx.grpo import GRPOSampling, create_grpo_batch_plan

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.rope = type(rope, (nn.Module,), {})()

        def __call__(self, ids):
            return mx.zeros((*ids.shape, 16))

    seen = []
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, tokenizer, requests, *, defaults=None: seen.append(
        defaults) or [types.SimpleNamespace(token_ids=[1], finish_reason="stop") for _ in requests])
    monkeypatch.setattr("unsloth_zoo.mlx.grpo._rollout_rows", lambda model, count, tokens: rows)
    plan = create_grpo_batch_plan(
        [{"prompt": "a" * (index + 1)} for index in range(2)], DecodingTokenizer(), num_generations=2, batch_size=2,
        steps_per_generation=2, num_iterations=1, grad_accum=1, sampling=GRPOSampling(max_tokens=3), score_temperature=1.0,
        max_seq_length=6, shuffle=False, num_batches=2,
    )
    plan.bind(Model(), [lambda completions, **_: [0.0] * len(completions)], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))  # noqa: E501
    plan.materialize(0)
    assert seen[0].share_prompt_prefill is shared
    assert seen[0].prefill_batch_size == (rows if shared else generate_module.GenerationDefaults.prefill_batch_size)


def test_grpo_plan_drops_the_previous_generation_before_generating_the_next(monkeypatch):
    from unsloth_zoo.mlx import generate as generate_module
    from unsloth_zoo.mlx.grpo import GRPOSampling, create_grpo_batch_plan

    monkeypatch.setattr(generate_module, "generate_batch", lambda model, tokenizer, requests, *, defaults=None: [
        types.SimpleNamespace(token_ids=[1], finish_reason="stop") for _ in requests])
    plan = create_grpo_batch_plan(
        [{"prompt": "a" * (index + 1)} for index in range(2)], DecodingTokenizer(), num_generations=2, batch_size=2,
        steps_per_generation=1, num_iterations=1, grad_accum=1, sampling=GRPOSampling(max_tokens=3), score_temperature=1.0,
        max_seq_length=6, shuffle=False, num_batches=2,
    )
    plan.bind(TinyModel(), [lambda completions, **_: [0.0] * len(completions)], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))  # noqa: E501
    generate, held = plan._generate, []
    monkeypatch.setattr(plan, "_generate", lambda start: held.append(plan._current) or generate(start))
    plan.materialize(0)
    plan.materialize(1)
    assert len(held) == 2 and held == [None, None]


def test_grpo_old_logps_come_from_the_rollout_only_when_asked(monkeypatch, tmp_path):
    import numpy as np
    from unsloth_zoo.mlx import generate as generate_module, grpo
    seen, sampled = [], [-0.5, -0.25, -0.125]  # a stopped row also scores its EOS
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, tokenizer, requests, defaults=None: seen.append(defaults) or [
        types.SimpleNamespace(token_ids=[1, 1], finish_reason="stop" if row % 2 else "length", logprob_array=grpo.mx.array(sampled[:2 + row % 2]),  # noqa: E501
                              logprob_head=(grpo.mx.array(head(2 + row % 2, len(requests[row].prompt_token_ids))), grpo.mx.array(head(2 + row % 2, len(requests[row].prompt_token_ids)), grpo.mx.float32) * -0.5)) for row in range(len(requests))])  # noqa: E501
    head = lambda n, prompt: [[100 * prompt + 10 * n + t, -1 * (t == 0)] for t in range(n)]  # noqa: E501, E731
    build = lambda sampling={}, **kwargs: grpo.create_grpo_batch_plan(
        [{"prompt": "a" * (index + 1)} for index in range(2)], DecodingTokenizer(), num_generations=2, batch_size=2,
        steps_per_generation=2, num_iterations=2, sampling=grpo.GRPOSampling(max_tokens=3, **sampling), max_seq_length=8,
        shuffle=False, num_batches=4, **{"grad_accum": 1, "rollout_logprobs_as_old": True, **kwargs})
    for case in ({"processor": _grpo_vision_processor()}, {"score_temperature": 0.7}, *({"sampling": dict([filter])} for filter in (("top_k", 1), ("top_p", 0.9), ("min_p", 0.1), ("repetition_penalty", 1.1)))):  # noqa: E501
        assert build(**case).rollout_old is True
    (plan := build()).bind(lambda ids: pytest.fail("scored by a forward"), [lambda completions, **_: [0.0] * len(completions)], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))  # noqa: E501
    for tokens, lengths, *_, old, _ in (plan[0], plan[1]):
        for row, (start, end) in zip(old.tolist(), lengths.tolist()):
            assert row[start - 1:end - 1] == sampled[:end - start] and not any(row[:start - 1])
    assert seen[0].logprob_arrays and seen[0].logits_warp is not None
    aligned = build(grad_accum=4)
    assert aligned.rollout_old and aligned.with_old_logps and not build(first_pass_old_logps=True)._first_pass_slots
    noisy = lambda **kwargs: build(grad_accum=4, rollout_logprobs_as_old=False, sampler_logprobs=True, score_old_logps=True, first_pass_old_logps=True, **kwargs)  # noqa: E501, E731
    assert noisy().with_old_logps and not noisy()._first_pass_slots and not build(grad_accum=4, rollout_logprobs_as_old=False).with_old_logps  # noqa: E501
    assert grpo.grpo_stochastic_forward(None, types.SimpleNamespace(neftune_noise_alpha=5.0)) and not grpo.grpo_stochastic_forward(_tiny_model(lora=True), types.SimpleNamespace())  # noqa: E501
    from unsloth_zoo.mlx.utils import iter_mlx_lora_modules
    assert (lora := _tiny_model(lora=True)) and [setattr(module, "dropout", types.SimpleNamespace(_p_1=0.9)) for _, module in iter_mlx_lora_modules(lora)] and grpo.grpo_stochastic_forward(lora, types.SimpleNamespace()) and not grpo.grpo_stochastic_forward(lora, types.SimpleNamespace(disable_dropout=True))  # noqa: E501
    evaluate = lambda **kwargs: grpo.create_grpo_eval_plan([{"prompt": "a"}] * 2, DecodingTokenizer(), num_generations=2, batch_size=2, max_seq_length=8, **{"rollout_logprobs_as_old": True, **kwargs})  # noqa: E501, E731
    assert (eligible := evaluate(sampling=grpo.GRPOSampling(max_tokens=3))).rollout_old and eligible.with_old_logps and evaluate(sampling=grpo.GRPOSampling(max_tokens=3), processor=_grpo_vision_processor()).with_old_logps  # noqa: E501
    # A sampler KL without the bypass carries the sampler's log-probs in a trailing slot instead.
    (plan := build(grad_accum=4, rollout_logprobs_as_old=False, sampler_logprobs=True)).bind(lambda ids: pytest.fail("scored by a forward"), [lambda completions, **_: [0.0] * len(completions)], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))  # noqa: E501
    (_, lengths, *_, old, _, _, _, _, sampling), family = plan[0], plan.batch_family(0)
    assert old is None and family[-1] == ((2, "sequence-1"), "float32") and seen[-1].logprob_arrays and seen[-1].logits_warp is not None  # noqa: E501
    assert all(row[start - 1:end - 1] == sampled[:end - start] for row, (start, end) in zip(sampling.tolist(), lengths.tolist()))
    assert (vision := build(rollout_logprobs_as_old=False, sampler_logprobs=True, sampler_head=2, processor=_grpo_vision_processor())).sampler_logps and vision.sampler_head == 2 and not build(sampler_logprobs=True).sampler_logps and evaluate(rollout_logprobs_as_old=False, sampler_logprobs=True, sampling=grpo.GRPOSampling(max_tokens=3)).sampler_logps  # noqa: E501
    for untruncated in (False, True):  # noqa: E501
        (plan := build(grad_accum=4, rollout_logprobs_as_old=False, sampler_logprobs=True, sampling={"top_p": 0.6, "temperature": 0.5}, untruncated_logprobs=untruncated)).bind(lambda ids: pytest.fail("scored by a forward"), [lambda completions, **_: [0.0] * len(completions)], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))  # noqa: E501
        recorded = (plan[0], np.array(seen[-1].logits_warp(grpo.mx.array([[1.0, 0.0, -3.0]]))))[1]
        assert np.allclose(recorded, [[2.0, 0.0, -6.0]] if untruncated else [[2.0, -np.inf, -np.inf]]) and (seen[-1].draw_filter is None) != untruncated  # noqa: E501
        assert not untruncated or np.array_equal(np.array(seen[-1].draw_filter(grpo.mx.array(recorded))), [[2.0, -np.inf, -np.inf]])  # noqa: E501
    (plan := build(grad_accum=4, rollout_logprobs_as_old=False, sampler_head=2)).bind(lambda ids: pytest.fail("scored by a forward"), [lambda completions, **_: [0.0] * len(completions)], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))  # noqa: E501
    (_, lengths, *_, sampling, (ids, logps)), family = plan[1], plan.batch_family(1)
    assert sampling is None and family[-2:] == (None, (((2, "sequence-1", 2), "int32"), ((2, "sequence-1", 2), "float32"))) and seen[-1].logprob_top_k == 2 and seen[-1].logits_warp is not None and plan.forward_zero_advantage  # noqa: E501
    assert all(row[start - 1:end - 1] == head(end - start, start) and row[:start - 1] == [[-1, -1]] * (start - 1) and np.allclose(values[start - 1:end - 1], np.array(head(end - start, start)) * -0.5) for row, values, (start, end) in zip(ids.tolist(), np.array(logps), lengths.tolist()))  # noqa: E501
    assert evaluate(rollout_logprobs_as_old=False, sampler_head=2, sampling=grpo.GRPOSampling(max_tokens=3)).sampler_head == 2 and build().sampler_head == 0 and not build().forward_zero_advantage  # noqa: E501
    reinforce = lambda **kw: _grpo_config(tmp_path, loss_type="reinforce", **kw)  # noqa: E731
    monkeypatch.delenv("UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD", raising=False), monkeypatch.delenv("UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS", raising=False)  # noqa: E501
    for value, k in (("0", 0), ("on", 32), ("+7", 7)):
        monkeypatch.setenv("UNSLOTH_GRPO_SCORE_CENTERING", value)
        assert grpo.grpo_score_centering_k(reinforce()) == k and grpo.grpo_score_centering_k(reinforce(vllm_importance_sampling_correction=True, rollout_logprobs_as_old=True)) == k  # noqa: E501
    with pytest.warns(UserWarning, match="score centering scores the full logits"): assert not grpo.grpo_prefix_grouping(reinforce(prefix_grouper=True), score_centering=k)  # noqa: E501, E701
    refused = reinforce(prefix_grouper=True, per_device_train_batch_size=8, num_generations=4, gradient_accumulation_steps=1, steps_per_generation=1, repetition_penalty=1.1)  # noqa: E501
    assert grpo.grpo_prefix_grouping(refused, score_centering=grpo.grpo_score_centering_k(refused, warn=False))  # noqa: E501
    for config, kw in ((_grpo_config(tmp_path), {}), (reinforce(vllm_importance_sampling_correction=True), {}), (reinforce(repetition_penalty=1.1), {}), (reinforce(generation_kwargs={"temperature": 0.5}), {}), (reinforce(vllm_importance_sampling_correction=True, rollout_logprobs_as_old=True, top_p=0.9), {})):  # noqa: E501
        with pytest.warns(UserWarning, match="score centering"): assert grpo.grpo_score_centering_k(config, **kw) == 0  # noqa: E701
    assert grpo.grpo_score_centering_k(reinforce(top_k=5, min_p=0.1)) == k
    monkeypatch.setenv("UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS", "0")
    assert grpo.grpo_score_centering_k(reinforce(vllm_importance_sampling_correction=True, rollout_logprobs_as_old=True, top_p=0.9)) == k  # noqa: E501
    assert not grpo.grpo_untruncated_logprobs(reinforce(vllm_importance_sampling_correction=True)) and monkeypatch.delenv("UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS") is None and grpo.grpo_untruncated_logprobs(reinforce(vllm_importance_sampling_correction=True))  # noqa: E501
    assert grpo.grpo_score_centering_k(reinforce(), vllm=True) == k
    for kw, vllm in ((dict(repetition_penalty=1.2), False), (dict(vllm_sampling_params=VLLMSamplingParams(repetition_penalty=1.2)), True), (dict(vllm_sampling_params=VLLMSamplingParams(bad_words=["no"])), True)):  # noqa: E501
        for read in (dict(vllm_importance_sampling_correction=True), dict(off_policy_mask_threshold=0.5), dict(unsloth_sampler_kl_coef=0.1)):  # noqa: E501
            with pytest.warns(UserWarning, match="also corrects for it, and"): grpo.grpo_warn_unreplayed_penalties(reinforce(**read, **kw), vllm)  # noqa: E501, E701
        with pytest.warns(UserWarning, match="score centering"): assert grpo.grpo_score_centering_k(reinforce(**kw), vllm=vllm) == 0  # noqa: E701
    with pytest.raises(ValueError, match="head size k >= 2"): grpo.grpo_score_centering_k(monkeypatch.setenv("UNSLOTH_GRPO_SCORE_CENTERING", "-3") or reinforce())  # noqa: E501, E701
    monkeypatch.delenv("UNSLOTH_GRPO_SCORE_CENTERING")
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD", "1")
    assert _grpo_config(tmp_path).rollout_logprobs_as_old and not _grpo_config(tmp_path, rollout_logprobs_as_old=False).rollout_logprobs_as_old
    with pytest.warns(UserWarning, match="off for loss_type='vespo'"):
        assert not _grpo_config(tmp_path, loss_type="vespo").rollout_logprobs_as_old


def test_grpo_kept_set_scoring_follows_unsloth_cuda(monkeypatch, tmp_path):
    import numpy as np
    import torch
    from unsloth_zoo.mlx import grpo
    from unsloth_zoo.rl_replacements import _truncated_support_logps
    # Value and gradient as CUDA Unsloth's; a scored token outside the kept set joins it.
    rows = [[2.0, 1.0, 1.0, 1.0, -1.0], [0.0, 0.0, 4.0, 0.0, 0.0]]
    support, keep = grpo.GRPOSampling(top_p=0.5), np.array(grpo.hf_logits_filter(grpo.GRPOSampling(top_p=0.5), grpo.mx.array(rows))) > -np.inf  # noqa: E501
    targets = [next(t for t in (1, 2, 3) if not keep[0, t]), 4]
    mlx_value, mlx_grad = grpo.mx.value_and_grad(lambda z: grpo.kept_set_logps(z, grpo.mx.array(targets)[:, None], support).sum())(grpo.mx.array(rows)[:, None])  # noqa: E501
    (torch_logits := torch.tensor(rows, requires_grad=True)), (cuda := _truncated_support_logps(torch_logits, torch.tensor(targets), 0, 0.5, 0.0)).sum().backward()  # noqa: E501
    assert keep.sum(-1).tolist() == [2, 1] and np.allclose(float(mlx_value), float(cuda.sum()), atol=1e-6) and np.allclose(np.array(mlx_grad)[:, 0], torch_logits.grad.numpy(), atol=1e-6)  # noqa: E501
    # vLLM's rollouts apply min-p first, which leaves top-p another set.
    logits, picks = np.random.default_rng(0).normal(size=(64, 12)).astype(np.float32), np.arange(64) % 12
    ours = lambda first: np.array(grpo.kept_set_logps(grpo.mx.array(logits)[:, None], grpo.mx.array(picks)[:, None], grpo.GRPOSampling(top_k=6, top_p=0.7, min_p=0.2, min_p_first=first)))[:, 0]  # noqa: E501, E731
    vllm = _truncated_support_logps(torch.tensor(logits), torch.tensor(picks), 6, 0.7, 0.2).numpy()
    assert np.allclose(ours(True), vllm, atol=1e-5) and not np.allclose(ours(False), vllm, atol=1e-2)
    monkeypatch.delenv("UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS", raising=False), monkeypatch.delenv("UNSLOTH_GRPO_SCORE_CENTERING", raising=False)  # noqa: E501
    config = lambda **kw: _grpo_config(tmp_path, **{"beta": 0.0, "top_k": 5, **kw})  # noqa: E731
    assert all(monkeypatch.setenv("UNSLOTH_GRPO_TRUNCATED_SUPPORT", value) or grpo.grpo_truncated_support(config()) is None for value in ("", "0"))  # noqa: E501
    monkeypatch.setenv("UNSLOTH_GRPO_TRUNCATED_SUPPORT", "1")
    assert grpo.grpo_truncated_support(config(top_p=0.9)) == grpo.GRPOSampling(top_k=5, top_p=0.9) and grpo.grpo_truncated_support(config(top_k=None)) is None  # noqa: E501
    assert grpo.grpo_truncated_support(config(vllm_importance_sampling_correction=True)) is None  # noqa: E501
    assert grpo.grpo_truncated_support(config(vllm_sampling_params=VLLMSamplingParams(min_p=0.1)), vllm=True) == grpo.GRPOSampling(top_k=5, min_p=0.1, min_p_first=True)  # noqa: E501
    for kw, extra in ((dict(repetition_penalty=1.1), {}), (dict(generation_kwargs={"temperature": 0.5}), {}), (dict(beta=0.1), {}), (dict(gradient_accumulation_steps=2, steps_per_generation=2, num_iterations=2), {}), (dict(vllm_sampling_params=VLLMSamplingParams(logit_bias={3: 1.0})), dict(vllm=True))):  # noqa: E501
        with pytest.warns(UserWarning, match="ignoring UNSLOTH_GRPO_TRUNCATED_SUPPORT=1"): assert grpo.grpo_truncated_support(config(**kw), **extra) is None  # noqa: E701, E501
    with pytest.warns(UserWarning, match="kept-set scoring is on"): assert grpo.grpo_score_centering_k(monkeypatch.setenv("UNSLOTH_GRPO_SCORE_CENTERING", "4") or config(loss_type="reinforce"), kept_set=True) == 0  # noqa: E701, E501
    with pytest.warns(UserWarning, match="kept-set scoring scores the full logits"): assert not grpo.grpo_prefix_grouping(config(prefix_grouper=True, loss_type="dapo", per_device_train_batch_size=8, num_generations=4, gradient_accumulation_steps=1, steps_per_generation=1), truncated_support=support)  # noqa: E701, E501
    plan = lambda **kw: types.SimpleNamespace(**{"sampling": grpo.GRPOSampling(top_k=5), "sampler_logps": True, "rollout_old": False, "untruncated_logps": False, **kw})  # noqa: E501, E731
    monkeypatch.setenv("UNSLOTH_GRPO_TRUNCATED_SUPPORT", "")
    for kw, case in ((dict(vllm_importance_sampling_correction=True), plan()), (dict(off_policy_mask_threshold=0.5), plan()), ({}, plan(sampler_logps=False, rollout_old=True))):  # noqa: E501
        with pytest.warns(UserWarning, match="systematic gap"): grpo.grpo_warn_full_vocabulary_scoring(config(**kw), case)  # noqa: E701
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for case, setting in ((plan(untruncated_logps=True), ""), (plan(), "0"), (plan(), "1"), (plan(sampler_logps=False), "")):  # noqa: E501
            grpo.grpo_warn_full_vocabulary_scoring(monkeypatch.setenv("UNSLOTH_GRPO_TRUNCATED_SUPPORT", setting) or config(vllm_importance_sampling_correction=True), case)  # noqa: E501
    # pi_old is scored over the same kept set as the loss's policy.
    plan = grpo.create_grpo_batch_plan([{"prompt": "a"}, {"prompt": "b"}], DecodingTokenizer(), num_generations=2, batch_size=2, steps_per_generation=1, num_iterations=1, grad_accum=1, sampling=grpo.GRPOSampling(max_tokens=3), max_seq_length=8, num_batches=1, truncated_support=support)  # noqa: E501
    plan.bind(model := _tiny_model(), [lambda completions, **_: [0.0] * len(completions)], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))  # noqa: E501
    tokens, scored = grpo.mx.array([[1, 2, 3, 4], [4, 3, 2, 1]]), lambda **kw: np.array(grpo.mx.stop_gradient(grpo.completion_logps(model, tokens, 1.0, **kw)))  # noqa: E731
    assert np.allclose(old := np.array(grpo.mx.stop_gradient(plan._logps(model, tokens, None))), scored(support=support)) and not np.allclose(old, scored())  # noqa: E501


def _grpo_vision_processor():
    processor = VisionProcessor()  # a string content renders apart from a text part, as real templates may
    processor.apply_chat_template = lambda messages, **kwargs: VisionProcessor.apply_chat_template(processor, [
        {**m, "content": "!" + m["content"] if isinstance(m["content"], str) else m["content"]} for m in messages], **kwargs)
    processor.tokenizer = DecodingTokenizer()
    processor.tokenizer.image_token_id = 60
    return processor


class _VisionLanguageModel(TinyModel):
    _is_vlm_model = True

    def __call__(self, tokens, pixel_values, mask, **kwargs):  # required, as LLaVA's are
        import mlx.core as mx
        logits = super().__call__(mx.where(tokens >= 60, 0, tokens))
        return logits if pixel_values is None else logits * (1 + pixel_values.sum() / 100)


class _NegativeIdsModel(_VisionLanguageModel):
    def __call__(self, tokens, pixel_values, mask, **kwargs):
        import mlx.core as mx
        return super().__call__(mx.where(tokens < 0, 60, tokens), pixel_values, mask, **kwargs)


def test_grpo_image_prompts_roll_out_and_score_with_their_pixels(monkeypatch):
    import numpy as np
    import mlx.core as mx
    from PIL import Image
    from unsloth_zoo.mlx import generate as generate_module, vllm_utils
    from unsloth_zoo.mlx.grpo import (
        GRPOObjective, GRPOSampling, _grpo_vision_batch, completion_logps, create_grpo_batch_plan,
        hf_logits_filter, kept_set_logps, make_grpo_loss_fn)

    calls, seen, reads = [], {}, []
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, processor, requests, defaults=None: calls.append(
        (processor, requests, model, defaults)) or [types.SimpleNamespace(token_ids=[1] * (1 + row % 3), finish_reason="stop", logprob_array=mx.arange(2 + row % 3) * -0.5 - row) for row in range(len(requests))])  # noqa: E501
    Rows = type("Rows", (list,), {"__getitem__": lambda self, index: reads.append(index) or list.__getitem__(self, index)})
    user = lambda text: [{"role": "user", "content": text}]
    image = lambda width: Image.new("RGB", (width, 4))
    data = Rows([{"prompt": user("hi"), "image": image(4)}, {"prompt": user("yo"), "image": None},
                 {"prompt": user("ok"), "image": [image(6), image(8)]}])
    processor, encode = _grpo_vision_processor(), Tokenizer().encode
    template = processor.apply_chat_template
    processor.apply_chat_template = lambda messages, *, thinking, **kwargs: template(messages, **kwargs)
    build = lambda rows, **options: create_grpo_batch_plan(
        rows, None, num_generations=2, batch_size=2, steps_per_generation=3, num_iterations=1, grad_accum=1,
        sampling=GRPOSampling(max_tokens=3), max_seq_length=64, shuffle=False, num_batches=9, processor=processor, model_config={},
        chat_template_kwargs={"thinking": False}, **options)
    assert not build(data, prefix_grouping=True, token_advantages=True)._prefix
    plan, model = build(data), _VisionLanguageModel()
    model.language_model, model.config = types.SimpleNamespace(named_modules=lambda: []), {"model_type": "gemma4"}
    assert plan._prompt_ids[:2] == [tuple(encode("<user>") + [60, 61] + encode("hi<assistant>")), tuple(encode("<user>yo<assistant>"))]
    plan.bind(model, [lambda prompts, completions, **_: seen.update(prompts=prompts) or [float(len(c)) for c in completions]],
              trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))
    reads.clear()
    micros = [plan.materialize(index) for index in range(3)]
    assert reads == [0, 1, 2] and calls[0][0] is processor
    assert calls[0][3].token_ids_only and calls[0][3].batched_draws and calls[0][3].share_prompt_prefill
    assert [None if r.vision_inputs is None else r.vision_inputs["pixel_values"].tolist() for r in calls[0][1][::2]] == [[[4.0]], None, [[6.0], [8.0]]]
    parts = lambda count, text: [{"role": "user", "content": [{"type": "image"}] * count + [{"type": "text", "text": text}]}]
    assert seen["prompts"][::2] == [parts(1, "hi"), parts(0, "yo"), parts(2, "ok")]
    for batch, lengths, *rest in micros:
        ids = batch["input_ids"]
        prompts = [plan._prompt_ids.index(tuple(row[:start])) for row, (start, _) in zip(ids.tolist(), lengths.tolist())]
        widths = {0: [[4.0]], 1: [], 2: [[6.0], [8.0]]}
        pixels = [] if batch.get("pixel_values") is None else batch["pixel_values"].tolist()
        assert pixels == [w for prompt in prompts for w in widths[prompt]]
        assert batch["token_type_ids"].tolist() == (np.array(ids) >= 60).astype(int).tolist()
        scored = np.arange(ids.shape[1] - 1)[None, :] < np.array(lengths[:, 1:]) - 1
        assert np.allclose(np.array(rest[3])[scored], np.array(mx.stop_gradient(completion_logps(model, batch, 1.0)))[scored], atol=1e-6)
        assert make_grpo_loss_fn(GRPOObjective(beta=0.0))(model, batch, lengths, *rest[:4])[2][4].item() == 0  # ratio 1
    held = next(index for index, micro in enumerate(micros) if micro[0].get("pixel_values") is not None)
    again = plan.materialize(held)[0]
    assert again is not micros[held][0] and again["pixel_values"] is micros[held][0]["pixel_values"]
    text = plan._inputs(np.array(micros[0][0]["input_ids"]), np.array(micros[0][1]), [("yo", ())] * 2)
    assert text.get("pixel_values") is None and completion_logps(model, text, 1.0).shape[0] == 2  # bare ids fail the stub
    media = plan._current.media
    filtered = GRPOSampling(max_tokens=3, temperature=0.5, top_k=2)
    for untruncated, options in ((True, {"sampler_logprobs": True}), (False, {"sampler_logprobs": True}), (False, {"truncated_support": filtered})):  # noqa: E501
        capture = create_grpo_batch_plan(data, None, num_generations=2, batch_size=2, steps_per_generation=3, num_iterations=1, grad_accum=1, sampling=filtered, chat_template_kwargs={"thinking": False}, max_seq_length=64, shuffle=False, num_batches=3, processor=processor, model_config={}, untruncated_logprobs=untruncated, **options)  # noqa: E501
        capture.bind(model, [lambda completions, **_: [0.0] * len(completions)], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))
        slots = [(ids[:start], row[start - 1:end - 1]) for index in range(3) for micro in [capture.materialize(index)] if "sampler_logprobs" in options for ids, row, (start, end) in zip(micro[0]["input_ids"].tolist(), micro[-1].tolist(), micro[1].tolist())]  # noqa: E501
        kept, defaults, shaped = [[-np.inf, -np.inf, 4.0, 6.0]], calls[-1][3], calls[-1][1][1].logits_processors[0](mx.array([1]), mx.array([[0.0, 1.0, 2.0, 3.0]]))  # noqa: E501
        assert sorted(slots) == sorted((list(capture._prompt_ids[row // 2]), [-row - 0.5 * t for t in range(2 + row % 3)]) for row in range(6 * defaults.logprob_arrays)) and defaults.logprob_arrays == ("sampler_logprobs" in options) and defaults.logits_warp is None  # noqa: E501
        assert (shaped.tolist(), defaults.draw_filter(shaped).tolist()) == ([[0.0, 2.0, 4.0, 6.0]], kept) if untruncated else (shaped.tolist(), defaults.draw_filter) == (kept, None)  # noqa: E501
    sent, expand = [], lambda ids: [token for i in ids for token in ([60, 61] if i == 60 else [i])]
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **kwargs: types.SimpleNamespace(**kwargs)))
    monkeypatch.setattr(vllm_utils, "load_lora", lambda model, load_tensors: None)
    monkeypatch.setattr(vllm_utils, "release_lora", lambda model, used: None)
    monkeypatch.setattr(processor.tokenizer, "encode", lambda text, **_: [
        i for n, piece in enumerate(text.split("<img>")) for i in [60] * bool(n) + encode(piece)])
    model.vllm_engine = types.SimpleNamespace(generate=lambda prompts, params, **_: sent.append((prompts, params)) or [types.SimpleNamespace(
        prompt_token_ids=expand(p["prompt_token_ids"]), outputs=[types.SimpleNamespace(token_ids=[1])]) for p in prompts])
    (served := build(data, truncated_support=GRPOSampling(top_k=2), vllm_placeholders=(60, 61))).bind(
        model, [lambda completions, **_: [0.0] * 6], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0), vllm_params={"logit_bias": {5: 1.0}, "stop_token_ids": [9]})
    calls.clear()
    served.materialize(0)
    (prompts, params), = sent
    assert not calls and [len(p.get("multi_modal_data", {"image": ()})["image"]) for p in prompts[::2]] == [1, 0, 2]
    assert [p["prompt_token_ids"].count(60) for p in prompts[::2]] == [1, 0, 2]
    assert all(p.logit_bias == {5: 1.0, 60: -math.inf, 61: -math.inf} for p in params)
    logits = mx.array([[[0.0, 1.0, *[-9.0] * 58, 5.0, 5.0]]])
    assert kept_set_logps(logits, mx.array([[1]]), served.truncated_support).item() == pytest.approx(-math.log1p(math.exp(-1)))
    served.materialize(1)
    served._generate_vllm(0, [1], {})
    assert sent.pop()[1][0].logit_bias[60] == -math.inf
    text_split = build([data[1]] * 3, vllm_placeholders=(60, 61))
    assert not text_split.vision and text_split.sampling.suppressed == (60, 61) and GRPOSampling(suppressed=(3,)).warps
    native = GRPOSampling(top_k=2, min_p=0.5, min_p_first=True, suppressed=(3,))
    assert (hf_logits_filter(native, mx.array([[0.0, 1.0, 1.1, 5.0]])) > -mx.inf).tolist() == [[False, True, True, False]]
    assert not served._vllm_takes({0: ((), "", (image(4), object()), {})})
    expand = lambda ids: ids  # noqa: E731
    with pytest.warns(UserWarning, match="expands these image prompts to other tokens"):
        served.materialize(3)
    with pytest.warns(UserWarning, match="on MLX ignore vllm_sampling_params' stop_token_ids, logit_bias"):
        served.materialize(6)
    assert len(calls) == len(sent) == 2
    served._vllm_placeholders, pending, released = (60, 61), [], []
    monkeypatch.setattr(vllm_utils, "release_lora", lambda *_: released.append(True))
    monkeypatch.setattr(sys.modules["vllm"], "SamplingParams", lambda **_: (_ for _ in ()).throw(RuntimeError("too long")))
    model.vllm_engine.llm_engine = types.SimpleNamespace(has_unfinished_requests=lambda: bool(pending))
    with pytest.warns(UserWarning, match=r"refuses these image prompts \(too long\)"):
        served.materialize(0)
    with pytest.raises(RuntimeError, match="too long"):
        served._generate_vllm(0, [1], {})
    def fail(prompts, *_, **__):
        pending.extend(prompts)
        raise RuntimeError("too long")
    monkeypatch.setattr(sys.modules["vllm"], "SamplingParams", lambda **_: None)
    model.vllm_engine.generate = fail
    with pytest.raises(RuntimeError, match="too long"):
        served._generate_vllm(0, [0], {0: ((), "", (image(4),), {})})
    assert len(released) == 3
    data[2]["prompt"] = user("changed")
    with pytest.raises(ValueError, match="row 2 encodes to a different prompt"):
        plan.materialize(3)
    blank = build([{"prompt": user("yo"), "images": []}] * 3)
    assert blank.vision is False and blank._prompt_ids[0] == tuple(encode("<user>!yo<assistant>"))
    blank.bind(model, [lambda completions, **_: [0.0] * len(completions)], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))
    blank.materialize(0)
    assert calls[-1][2]._target is model.language_model and calls[-1][0] is processor.tokenizer and calls[-1][3].token_ids_only and calls[0][2] is model
    assert completion_logps(model, {"input_ids": mx.array([[1, 64, 2]])}, 1.0).shape == (1, 2)  # a placeholder past the head
    # Phi-3 Vision's processor places images as negative ids, which a tokenizer cannot decode.
    phi3 = _grpo_vision_processor()
    phi3.__class__ = type("Phi3Processor", (VisionProcessor,), {"__call__": lambda self, *args, **kwargs: (
        lambda out: {**out, "input_ids": np.where(np.asarray(out["input_ids"]) == 60, -1, out["input_ids"])})(
        VisionProcessor.__call__(self, *args, **kwargs))})
    phi3.tokenizer.decode = lambda ids, **_: "".join(chr(97 + token) for token in ids if token >= 0 or 1 / 0)
    negative = create_grpo_batch_plan(
        [data[0], data[1], data[0]], None, num_generations=2, batch_size=2, steps_per_generation=3, num_iterations=1,
        grad_accum=1, sampling=GRPOSampling(max_tokens=3), max_seq_length=64, shuffle=False, num_batches=3,
        processor=phi3, model_config={})
    assert -1 in negative._prompt_ids[0]
    negative.bind(_NegativeIdsModel(), [lambda completions, **_: [0.0] * len(completions)], keep_completions=True,
                  trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))
    negative.materialize(0)
    assert negative.completions["prompt"][0] == phi3.tokenizer.decode(i for i in negative._prompt_ids[0] if i >= 0)
    from collections import UserDict
    late = build([{"prompt": user("yo")}, UserDict(prompt=user("hi"), image=image(4)), {"prompt": user("ok")}])
    assert late.vision and late._prompt_ids[1] == plan._prompt_ids[0]
    source = [{"prompt": user("yo"), "messages": [{"role": "user", "content": [{"type": "image"}]}]}] * 3
    assert not build(source).vision

    def left_padded(self, *args, **kwargs):  # falcon / deepseek_vl_v2 left-pad whatever side is asked for
        out = VisionProcessor.__call__(self, *args, **kwargs)
        shift = (out["attention_mask"] == 0).sum(axis=1)
        return {**out, **{key: np.stack([np.roll(row, n) for row, n in zip(out[key], shift)])
                          for key in ("input_ids", "attention_mask", "token_type_ids")}}
    falcon = _grpo_vision_processor()
    falcon.__class__ = type("FalconProcessor", (VisionProcessor,), {"__call__": left_padded})
    padded = create_grpo_batch_plan(
        data[:2] + [data[0]], None, num_generations=2, batch_size=6, steps_per_generation=1, num_iterations=1,
        grad_accum=1, sampling=GRPOSampling(max_tokens=3), max_seq_length=64, shuffle=False, num_batches=1,
        processor=falcon, model_config={})
    padded.bind(model, [lambda completions, **_: [0.0] * len(completions)],
                trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))
    batch, lengths = padded.materialize(0)[:2]
    assert len({start for start, _ in lengths.tolist()}) == 2
    assert batch["token_type_ids"].tolist() == (np.array(batch["input_ids"]) >= 60).astype(int).tolist()
    index = next(index for index, micro in enumerate(micros) if micro[0].get("pixel_values") is not None)
    shifted = np.array(micros[index][0]["input_ids"])
    monkeypatch.setattr("unsloth_zoo.mlx.grpo._right_pad_vlm_rows", lambda out, _: {**out, "pixel_values": np.ones((*np.shape(out["input_ids"]), 3))})
    typed = _grpo_vision_batch(processor, {"model_type": "paligemma"}, shifted, np.array(micros[index][1]), media[2 * index:2 * index + 2])
    assert typed["token_type_ids"][0, micros[index][1][0, 0].item()].item() == 1
    shifted[1] += 1
    with pytest.raises(ValueError, match="differently beside others"):
        _grpo_vision_batch(processor, {}, shifted, np.array(micros[index][1]), media[2 * index:2 * index + 2])


class AudioProcessor(VisionProcessor):
    feature_extractor = types.SimpleNamespace(sampling_rate=16000)

    def __init__(self):
        super().__init__()
        self.tokenizer.audio_token_id = 63

    def __call__(self, text, audio=None, **kwargs):
        import numpy as np
        out = super().__call__(text, **kwargs)
        if audio:
            out["input_features"] = np.stack(audio)
        return out


def audio_row(value):
    import numpy as np
    return vision_row(images=None, audio=dict(array=np.full(8, value, dtype="f"), sampling_rate=16000),
                      prompt=[{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "hi"}]}])


def test_text_models_do_not_drop_media_parts():
    from unsloth_zoo.mlx import grpo, preference
    for value in (vision_row(), audio_row(3)):
        with pytest.raises(ValueError, match="processor"):
            grpo.render_grpo_prompt(Tokenizer(), value)
        with pytest.raises(ValueError, match="processor"):
            preference.prepare_preference_row(Tokenizer(), value)
    for row in (vision_row(chosen="yes", rejected="no"), vision_row(prompt=vision_row()["chosen"], rejected=audio_row(3)["prompt"])):
        with pytest.raises(ValueError, match="processor"):
            preference.prepare_preference_row(Tokenizer(), row)


def test_orpo_media_preserves_prompt_and_truncation():
    from unsloth_zoo.mlx.preference import tokenize_vision_preference_row
    def encode(**kwargs):
        return tokenize_vision_preference_row(VisionProcessor(), vision_row(), media_token_ids=(60, 61),
                                              length_policy=policy("orpo", max_prompt_length=10, **kwargs))
    assert len(encode().chosen_prompt_ids) > 10
    first = encode(max_length=13, truncation_mode="keep_start")
    assert first.chosen_prompt_ids == first.rejected_prompt_ids == encode().chosen_prompt_ids[:10]
    assert len(first.chosen_ids) == 3
    with pytest.raises(ValueError, match="cuts into"):
        encode(max_length=13, truncation_mode="keep_end")


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
def test_prompt_media_slots(kind, monkeypatch):
    import numpy as np
    from PIL import Image
    from unsloth_zoo.mlx import grpo, preference, utils
    monkeypatch.setattr(utils, "_check_audio_family_gate", lambda _: None)
    processor = AudioProcessor()
    make = {"image": lambda n: Image.new("RGB", (n, 4)), "video": lambda n: np.full((4, 3, 8, 8), n, np.uint8),
            "audio": lambda n: audio_row(n)["audio"]}[kind]
    key = {"image": "pixel_values", "video": "pixel_values_videos", "audio": "input_features"}[kind]
    bare, inline = {"type": kind}, {"type": kind, kind: make(7)}
    for parts, expected in (([inline, bare, bare], [7, 3, 5]), ([bare, bare, inline], [3, 5, 7])):
        content = [parts[0], "a", parts[1], "b", parts[2]]
        row = {"prompt": [{"role": "user", "content": content}], kind + "s": [make(3), make(5)]}
        assert grpo._encode_grpo_prompt(None, row, processor, True)[3][key][:, 0].tolist() == expected
        media = preference._vision_prompt_media(row, None, processor)[1]
        assert [x.width if kind == "image" else np.asarray(x).flat[0] for x in media] == expected
        assert bare == {"type": kind}
        row[kind + "s"] = [make(n) for n in (9, 10, 11)]
        assert grpo._encode_grpo_prompt(None, row, processor, True)[3][key][:, 0].tolist() == [9, 10, 11]
        for count in (1, 4):
            row[kind + "s"] = [make(3)] * count
            with pytest.raises(ValueError, match=kind):
                preference._vision_prompt_media(row, None, processor)


def test_prompt_clips_keep_their_own_hints(monkeypatch):
    from unsloth_zoo.mlx.grpo import _grpo_media
    seen = []
    keys = ("video", "fps", "nframes")
    monkeypatch.setattr("unsloth_zoo.vision_utils.fetch_video",
                        lambda info, **_: (seen.append({k: info[k] for k in keys if k in info}), 2.0))
    frames, inline = ("a.jpg", "b.jpg"), {"type": "video", "video": "c.mp4", "fps": 5}
    row = {"prompt": [{"role": "user", "content": [{"type": "video"}]}], "video": frames}
    _grpo_media(row, VisionProcessor())
    assert seen == [{"video": list(frames)}]
    seen.clear()
    row["prompt"][0]["content"] = [inline, {"type": "video", "nframes": 6}]
    _grpo_media(row, VisionProcessor())
    assert seen == [{"video": "c.mp4", "fps": 5}, {"video": list(frames), "nframes": 6}]
    seen.clear()
    row["video"] = [{"type": None, "video": "d.mp4", "nframes": 4, "fps": None}, {"type": None, "video": None, "path": "e.mp4"}]
    _grpo_media(row, VisionProcessor())
    assert seen == [{"video": "d.mp4", "nframes": 4}, {"video": "e.mp4", "nframes": 6}]
    seen.clear()
    row["prompt"][0]["content"] = [{"type": "video"}, {"type": "video", "nframes": 6}]
    _grpo_media(row, VisionProcessor())
    assert seen == [{"video": "d.mp4", "nframes": 4}, {"video": "e.mp4", "nframes": 6}]
    assert row["video"][0]["fps"] is None


def test_preference_audio_rows(monkeypatch):
    from unsloth_zoo.mlx import preference, utils
    monkeypatch.setattr(utils, "_check_audio_family_gate", lambda _: None)
    kwargs = dict(batch_size=2, dataset_order="sequential", grad_accum=1,
                  processor=AudioProcessor(), model_config={}, num_epochs=1)
    data = [audio_row(value) for value in (2, 5)]
    data[1]["image"] = vision_row()["images"][0]
    assert len(preference._preference_row_images(data[1], None, kwargs["processor"])) == 2
    pair = preference.create_preference_batch_plan(data, None, length_policy=policy(), **kwargs)
    assert 60 in pair._rows[1].chosen_prompt_ids
    assert pair[0][0]["input_features"][:, 0].tolist() == [2, 5, 2, 5]
    kto = preference.create_kto_batch_plan(data[::-1], None, kl_batch_size=2, length_policy=policy("kto"), **kwargs)
    assert 60 in kto.rows[0].prompt_ids
    assert kto[0][0]["input_features"][:, 0].tolist() == kto[0][-1]["input_features"][:, 0].tolist() == [5, 2]


def test_grpo_audio_prompt_inputs(monkeypatch):
    import numpy as np
    from unsloth_zoo.mlx import grpo, utils
    monkeypatch.setattr(utils, "_check_audio_family_gate", lambda _: None)
    processor = AudioProcessor()
    processor.tokenizer.decode = lambda ids, **_: "x"
    def generate(model, processor, batch, **kwargs):
        assert [r.vision_inputs["input_features"][0, 0] for r in batch] == [2, 2, 5, 5]
        return [types.SimpleNamespace(token_ids=[1], finish_reason="stop") for _ in batch]

    monkeypatch.setattr(grpo.generate_module, "generate_batch", generate)
    from collections import UserDict
    config = {"thinker_config": {"img_context_token_id": 18, "video_context_token_id": 100, "vocab_size": 64}}
    plan = grpo.create_grpo_batch_plan(
        [UserDict(audio_row(2)), audio_row(5)], None, num_generations=2, batch_size=4, steps_per_generation=1,
        num_iterations=1, grad_accum=1, sampling=grpo.GRPOSampling(max_tokens=3),
        max_seq_length=64, shuffle=False, num_batches=1, processor=processor, model_config=config)
    import mlx.core as mx
    evaluation = grpo.create_grpo_eval_plan(
        [{"prompt": "text"}], None, num_generations=2, batch_size=2, sampling=grpo.GRPOSampling(),
        max_seq_length=64, processor=processor, model_config=config, truncated_support=grpo.GRPOSampling(top_k=2))
    assert plan.sampling.suppressed == (18, 60, 63)
    assert evaluation.truncated_support.suppressed == evaluation.sampling.suppressed == plan.sampling.suppressed
    scores = grpo.hf_logits_filter(plan.sampling, mx.zeros((1, 64)))
    assert scores[0, 63].item() == -float("inf") and scores[0, 62].item() == 0
    plan.bind(_VisionLanguageModel(), [lambda **_: [0., 1.] * 2], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))
    plan.materialize(0)
    assert plan.runs_eager(0)
    encode = lambda row: grpo._encode_grpo_prompt(processor.tokenizer, row, processor, True)
    combined = encode({**audio_row(2), "images": vision_row()["images"]})
    assert 60 in combined[0] and 63 in combined[0]
    rows = [encode(audio_row(value)) for value in (2, 5)]
    assert [r[3]["input_features"][0, 0] for r in rows] == [2, 5]
    batch = np.array([r[0] for r in reversed(rows)])
    inputs = grpo._grpo_vision_batch(processor, {}, batch, np.full((2, 2), batch.shape[1]), [r[1:3] for r in reversed(rows)])
    assert inputs["input_features"][:, 0].tolist() == [5, 2]
    with pytest.raises(ValueError, match="audio"):
        encode({**audio_row(3), "prompt": "missing placeholder"})


def test_grpo_video_prompts_score_with_their_clips(monkeypatch, video_prompt):
    import mlx.core as mx
    from unsloth_zoo.mlx import generate as generate_module
    from unsloth_zoo.mlx.grpo import GRPOSampling, _encode_grpo_prompt, create_grpo_batch_plan
    monkeypatch.setattr(generate_module, "generate_batch", lambda m, p, batch, defaults=None: [types.SimpleNamespace(token_ids=[1], finish_reason="stop", logprob_array=mx.array([-0.5, -0.25]))] * len(batch))
    plan = create_grpo_batch_plan(  # no images column: the first row's video part makes the dataset vision
        [{"prompt": video_prompt(f"{n}.mp4", "a" * n) + [{"role": "user", "content": "go"}]} for n in (1, 2)], None, num_generations=2, batch_size=2,
        steps_per_generation=2, num_iterations=1, grad_accum=1, sampling=GRPOSampling(max_tokens=3), max_seq_length=64,
        shuffle=False, num_batches=2, processor=_grpo_vision_processor(), model_config={}, sampler_logprobs=True)
    for clip in (None, "1.mp4"):
        prompt = video_prompt("1.mp4")
        if clip is None:
            del prompt[0]["content"][0]["video"]
        encoded = _encode_grpo_prompt(None, {"prompt": prompt, "videos": ["2.mp4"]}, _grpo_vision_processor(), True)
        assert encoded[3]["second_per_grid_ts"].tolist() == [0.5]
        assert encoded[2][0].fps == 2.0 and encoded[2][0].frames.max() == (2 if clip is None else 1)
    model, shade = _VisionLanguageModel(), {ids: float(n) for n, ids in enumerate(plan._prompt_ids, 1)}
    seen = []  # A clip is no image, so the later string turn gains no image part.
    plan.bind(model, [lambda prompts, completions, **_: seen.extend(prompts) or [0.0] * len(completions)], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))
    for batch, lengths, *_, sampled in (plan.materialize(index) for index in range(2)):
        assert [row[start - 1:end - 1] for row, (start, end) in zip(sampled.tolist(), lengths.tolist())] == [[-0.5, -0.25]] * 2
        assert batch["pixel_values_videos"].tolist() == [[shade[tuple(r[:s])]] for r, (s, _) in zip(batch["input_ids"].tolist(), lengths.tolist())]
    assert seen and all(m["content"] == [{"type": "text", "text": "go"}] for p in seen for m in p[1:])
    inline = [{"role": "user", "content": [{"image": __import__("PIL.Image").Image.new("RGB", (4, 4))}, *video_prompt("1.mp4")[0]["content"]]}]
    for row in ({"prompt": video_prompt("1.mp4"), "images": ["image"]}, {"prompt": inline}):  # rollouts would embed only the images; an untyped part is an image too
        with pytest.raises(ValueError, match="both images and clips"):
            _encode_grpo_prompt(None, row, _grpo_vision_processor(), vision=True)
    processor = _grpo_vision_processor()
    processor._unsloth_model_type = "gemma4"
    ids, _, media, _ = _encode_grpo_prompt(None, {"prompt": inline}, processor, vision=True)
    assert len(media) == 2 and ids.count(60) == 1 and ids.count(62) == 3


def test_grpo_trains_and_evaluates_image_prompts_on_a_vision_language_model(tmp_path, monkeypatch):
    from mlx_vlm import prompt_utils
    from PIL import Image
    from unsloth_zoo.mlx.trainer import MLXGRPOTrainer
    monkeypatch.setattr(prompt_utils, "get_message_json", lambda *_a, **_k: None, raising=False)
    data = [{"prompt": [{"role": "user", "content": f"q{index}"}], "image": Image.new("RGB", (4 + index, 4))} for index in range(4)]
    class Model(type(_tiny_model())):
        _is_vlm_model, forwards = True, []
        def __call__(self, tokens, pixel_values=None, mask=None, **kwargs):
            return Model.forwards.append((tokens.shape[0], pixel_values is None)) or super().__call__(tokens)
    model, calls = Model(), []
    trainer = MLXGRPOTrainer(model, Tokenizer(), data, eval_dataset=data[:2], processor=_grpo_vision_processor(),
                             args=_grpo_config(tmp_path, eval_steps=1, per_device_eval_batch_size=2),
                             reward_funcs=lambda completions, **_: [0.0] * len(completions))
    _run_generation_trainer(trainer, monkeypatch, calls)
    guard = trainer._compile_shape_guard_report
    assert (guard.action, guard.reason) == ("not_applicable", "grpo_vision_eager") and trainer._global_step == 2
    assert all(r.vision_inputs["pixel_values"].shape == (1, 1) for call in calls for r in call["requests"])
    # The loader's one-row arity probes carry no pixels, so only two-row forwards are checked.
    assert {missing for rows, missing in model.forwards if rows == 2} == {False} and len(calls) == 6


@pytest.mark.parametrize("drifted", [False, True])
def test_grpo_vision_family_drift_scores_a_generation_as_it_trains(monkeypatch, drifted):
    import mlx.core as mx
    from PIL import Image
    from unsloth_zoo.mlx import generate as generate_module, compile as compile_module, grpo, trainer
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, processor, requests, defaults=None: [
        types.SimpleNamespace(token_ids=[1] * (1 + row * 7 % 40), finish_reason="stop") for row in range(len(requests))])
    monkeypatch.setattr(grpo.GRPOBatchPlan, "_vision_family", lambda self, inputs: (tuple(map(tuple, inputs["pixel_values"].tolist())), True, frozenset()))  # noqa: E501
    scored = []
    monkeypatch.setattr(grpo, "_scored_as_step", lambda logps, step_compiled: lambda *a: scored.append(step_compiled()) or mx.stop_gradient(logps(*a)))  # noqa: E501
    data = [{"prompt": [{"role": "user", "content": f"q{i}"}], "image": Image.new("RGB", (4 + i, 4))} for i in range(4)]
    plan = grpo.create_grpo_batch_plan(data, None, num_generations=2, batch_size=2, steps_per_generation=4, num_iterations=2, grad_accum=4, sampling=grpo.GRPOSampling(max_tokens=40),  # noqa: E501
                                       max_seq_length=128, shuffle=False, num_batches=8, processor=_grpo_vision_processor(), model_config={}, with_reference=True)  # noqa: E501
    assert plan.with_old_logps
    args = trainer.MLXTrainingConfig(max_steps=2, gradient_accumulation_steps=4, max_grad_norm=1.0)
    report = trainer._plan_single_process_text_shapes(plan, None, args=args, total_steps=2, is_vlm=True, distributed_world_size=1, compile_policy=compile_module.MLXVLMCompilePolicy(), vlm_compile_decision=types.SimpleNamespace(enabled=True))[1]  # noqa: E501
    assert report.action in ("exact", "bucket")
    reference = types.SimpleNamespace(forward=lambda model, batch, lengths, response_scorer: response_scorer(model, batch, lengths))  # noqa: E501
    plan.bind(_VisionLanguageModel(), [lambda completions, **_: [float(len(c)) for c in completions]], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0), reference_policy=reference, step_compiled=lambda: True)  # noqa: E501
    if drifted:  # the generation's last micro-batch, which trains after the first one is fetched
        plan._families = tuple(() if index == 3 else family for index, family in enumerate(plan._families))
    assert plan.materialize(0, phase="single")
    assert scored
    assert set(scored) == {not drifted}
    assert plan.materialize(3, phase="single")
    assert plan.runs_eager(0) is plan.runs_eager(3) is drifted
    drift = plan.pop_family_drift()
    assert (drift or "").startswith("batch 3: ") is drifted


def test_grpo_vision_compile_plans_stable_families_for_verified_arches(monkeypatch):
    from PIL import Image
    from unsloth_zoo.mlx import generate as generate_module, compile as compile_module, grpo, trainer
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, processor, requests, defaults=None: [
        types.SimpleNamespace(token_ids=[1] * (1 + row * 7 % 40), finish_reason="stop") for row in range(len(requests))])
    import numpy as np
    gridded = _grpo_vision_processor()  # a patch grid of width // 2, so two raw sizes share each grid
    gridded.__class__ = type("Gridded", (VisionProcessor,), {"__call__": lambda self, *a, **k: (lambda out: {**out, "image_grid_thw": np.array([[1, int(p[0]) // 2, 1] for p in out["pixel_values"]])})(VisionProcessor.__call__(self, *a, **k))})  # noqa: E501
    surveys, forbidden = [], frozenset({33, 34, 65})  # the shim has no array captures: a family is pixel shapes and grids in row order
    monkeypatch.setattr(grpo.GRPOBatchPlan, "_vision_family", lambda self, inputs: surveys.append(1) or ((tuple(inputs["pixel_values"].shape), repr(getattr(inputs["image_grid_thw"], "tolist", lambda: inputs["image_grid_thw"])())), True, forbidden))  # noqa: E501
    data = [{"prompt": [{"role": "user", "content": f"q{i}"}], "image": Image.new("RGB", (4 + i, 4))} for i in range(4)]
    policy, args = compile_module.MLXVLMCompilePolicy(), trainer.MLXTrainingConfig(max_steps=2, gradient_accumulation_steps=4, max_grad_norm=1.0)
    build = lambda rows: grpo.create_grpo_batch_plan(rows, None, num_generations=2, batch_size=2, steps_per_generation=4, num_iterations=1, grad_accum=4, sampling=grpo.GRPOSampling(max_tokens=40),  # noqa: E501, E731
                                                     max_seq_length=128, shuffle=False, num_batches=8, processor=gridded, model_config={}, group_by_length=True, skip_zero_advantage=True)  # noqa: E501
    shapes = lambda plan, arch: trainer._plan_single_process_text_shapes(plan, None, args=args, total_steps=2, is_vlm=True, distributed_world_size=1, compile_policy=policy, vlm_compile_decision=types.SimpleNamespace(enabled=arch in compile_module._VERIFIED_TRAINING_ARCHES))[1]  # noqa: E501, E731
    reward, state = [lambda prompts, completion_ids, **_: [float(len(c)) * ("q0" not in str(p)) for p, c in zip(prompts, completion_ids)]], types.SimpleNamespace(num_input_tokens_seen=0)  # noqa: E501
    for arch, admitted in (("florence2", False), ("qwen2_5_vl", True)):
        plan = build(data)
        assert (shapes(plan, arch).action in ("exact", "bucket")) is admitted is (plan._families is not None)
    assert len(surveys) == 8 and plan.ensure_descriptors() and len(surveys) == 8
    eager, compiled = build(same := [{**row, "image": Image.new("RGB", (4 + i % 2, 4))} for i, row in enumerate(data)]), build(same)
    loose, apart = build(alone := [{**row, "image": Image.new("RGB", (4 + 2 * bool(i), 4))} for i, row in enumerate(data)]), build(alone)
    for each in (eager, compiled, plan, loose, apart):
        each.bind(_VisionLanguageModel(), reward, trainer_state=state)
    assert shapes(apart, "qwen2_5_vl").action in ("exact", "bucket") and loose.materialize(0) and apart.materialize(0, phase="single") and apart.runs_eager(0) and not loose.runs_eager(0)  # noqa: E501
    assert apart._current.sequences == loose._current.sequences and apart._current.skipped.keys() == loose._current.skipped.keys() != set() and apart.pop_family_drift() is None  # noqa: E501
    assert shapes(compiled, "qwen2_5_vl").action in ("exact", "bucket") and eager.materialize(0) and compiled.materialize(0) and eager._current.sequences == compiled._current.sequences and eager._current.skipped.keys() == compiled._current.skipped.keys() != set() and not compiled.runs_eager(0)  # alike images: eager's layout, dead rows skipped  # noqa: E501
    alike = compiled._media_class(0, [same[0]["image"]]) == compiled._media_class(1, [same[1]["image"]])
    compiled._media_signatures = None  # outputs unavailable: raw sizes class apart
    assert alike and compiled._media_class(0, [same[0]["image"]]) != compiled._media_class(1, [same[1]["image"]])
    for index in (*range(8), *range(8)):
        width = plan.materialize(index, phase="single")[0]["input_ids"].shape[1]
        assert width in plan.width_rungs(index) and not forbidden & {width, *plan.width_rungs(index)} and plan.pop_family_drift() is None
    plan._families = ((),) * 8
    plan.materialize(1, phase="single")
    assert plan.pop_family_drift().startswith("batch 1: ") and plan.pop_family_drift() is None


@pytest.mark.parametrize("overrides,expected,warns", [
    ({}, dict(loss_type="dapo", beta=0.0, mask_truncated_completions=False, epsilon_high=None, scale_rewards="group", per_device_train_batch_size=2, steps_per_generation=4, generation_batch_size=8), None),  # noqa: E501
    ({"beta": 0.04}, dict(loss_type="dapo", beta=0.04, mask_truncated_completions=False, epsilon_high=None), None), ({"loss_type": "bnpo"}, dict(beta=0.001, mask_truncated_completions=False, epsilon_high=None), None),  # noqa: E501
    ({"loss_type": "DAPO"}, dict(loss_type="dapo", beta=0.0, mask_truncated_completions=True, epsilon_high=0.28), "dapo' sets mask_truncated"), ({"loss_type": "dr_grpo"}, dict(scale_rewards="none", beta=0.0), "does not scale"),  # noqa: E501
    ({"loss_type": "dapo", "mask_truncated_completions": False, "epsilon_high": 0.3, "beta": 0.01}, dict(mask_truncated_completions=False, epsilon_high=0.3), "keeps its KL term"),  # noqa: E501
    ({"loss_type": "dr_grpo", "scale_rewards": True}, dict(scale_rewards="none"), "does not scale"),
    ({"loss_type": "dr_grpo", "scale_rewards": None}, dict(scale_rewards="group"), None),
    ({"num_generations": 3}, dict(per_device_train_batch_size=3, generation_batch_size=12), "set to 3"),
    ({"generation_batch_size": 6, "num_generations": 3}, dict(steps_per_generation=3), None),
    ({"steps_per_generation": 3, "num_generations": 3}, dict(generation_batch_size=6), None),
    ({"loss_type": "CISPO"}, dict(loss_type="cispo", epsilon_high=5.0, beta=0.001), "recommends epsilon_high=5.0"),
    ({"loss_type": "cispo", "epsilon_high": 0.5}, dict(epsilon_high=0.5), "caps every weight below 1"),
    ({"loss_type": "luspo"}, dict(importance_sampling_level="token"), "defined with importance_sampling_level"),
    ({"loss_type": "luspo", "importance_sampling_level": "sequence"}, {}, None),
    ({"loss_type": "luspo", "importance_sampling_level": "sequence", "loss_aggregation": "prompt", "zero_variance_exclude": True}, dict(loss_aggregation="token", zero_variance_exclude=False), "does not support loss_type='luspo'"),  # noqa: E501
    ({"top_entropy_quantile": 0.5}, {}, None),
    ({"use_adaptive_entropy": True, "entropy_coef": 0.1, "beta": 0.0}, dict(use_adaptive_entropy=True, entropy_coef=0.1), None),
    ({"loss_type": "vespo", "rollout_logprobs_as_old": True}, dict(rollout_logprobs_as_old=False), "off for loss_type='vespo'"),  # noqa: E501
    ({"loss_type": "cispo", "epsilon_high": 5.0, "rollout_logprobs_as_old": True}, dict(rollout_logprobs_as_old=True), None),  # noqa: E501
])
def test_grpo_config_resolves_as_cuda_unsloth(overrides, expected, warns):
    from unsloth_zoo.mlx.grpo import grpo_sampling
    from unsloth_zoo.mlx.trainer import MLXGRPOConfig

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        config = MLXGRPOConfig(**overrides)
    notice = [w for w in caught if "defaults to TRL's 'dapo'" in str(w.message)]
    assert len(notice) == ("loss_type" not in overrides and "beta" not in overrides)
    caught = [w for w in caught if w not in notice]
    assert [str(w.message) for w in caught if warns and warns in str(w.message)] or not warns
    assert not caught or warns and not [w for w in caught for name in overrides if f"sets {name}=" in str(w.message)]
    assert {name: getattr(config, name) for name in expected} == expected
    assert grpo_sampling(MLXGRPOConfig(top_k=-1)).top_k is None and not grpo_sampling(MLXGRPOConfig(top_k=-1)).warps
    config = MLXGRPOConfig(temperature=0.7, generation_kwargs={"max_new_tokens": 5, "top_k": 3})
    assert (grpo_sampling(config).max_tokens, grpo_sampling(config).top_k,
            grpo_sampling(config).temperature) == (5, 3, 0.7)


@pytest.mark.parametrize("overrides,match", [
    ({"num_generations": 1, "per_device_train_batch_size": 1}, "at least 2"),
    ({"num_generations_eval": -1}, "num_generations_eval"),
    ({"num_generations_eval": 0}, "num_generations_eval"),
    ({"temperature": 10.0}, "between 0 and 10"),
    ({"loss_type": "gspo"}, "loss_type='gspo'"),
    ({"use_liger_loss": True}, "use_liger_loss"),
    ({"generation_kwargs": {"num_beams": 2}}, r"^Unsloth MLX: generation_kwargs \['num_beams'\] are not supported"),
    ({"generation_kwargs": {"do_sample": False}}, "do_sample must be True"),
    ({"top_p": 1.5}, "top_p=1.5 is out of range"),
    ({"generation_batch_size": 4, "steps_per_generation": 2}, "not both"),
    ({"generation_batch_size": 5, "num_generations": 5}, "not divisible by per_device_train_batch_size"),
    ({"generation_batch_size": 6, "num_generations": 4}, "not divisible by num_generations=4"),
    ({"scale_rewards": "row"}, "scale_rewards must be one of"),
    ({"unsloth_sampler_kl_estimator": "k2"}, "must be 'k1' or 'k3'"),
    ({"unsloth_sampler_kl_coef": -0.1}, "finite float >= 0"),
])
def test_grpo_config_refuses_what_trl_refuses(overrides, match):
    from unsloth_zoo.mlx.trainer import MLXGRPOConfig

    with pytest.raises(ValueError, match=match):
        MLXGRPOConfig(**overrides)


class VLLMSamplingParams:
    def __init__(self, temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, seed=None, max_tokens=16, n=1, stop=None,
                 include_stop_str_in_output=False, repetition_penalty=1.0, logit_bias=None, logprobs=None, logprob_token_ids=None,
                 bad_words=None, allowed_token_ids=None, min_tokens=0, stop_token_ids=None):
        vars(self).update(locals())
        del self.self


def test_vllm_rollout_params_let_vllm_sampling_params_override_all_but_what_grpo_config_owns(tmp_path):
    from unsloth_zoo.mlx.grpo import GRPOSampling, grpo_sampling, vllm_rollout_params

    sampling = GRPOSampling(max_tokens=8, temperature=0.9, top_p=0.95)
    base = dict(temperature=0.9, top_p=0.95, top_k=-1, min_p=0.0, repetition_penalty=1.0, stop_token_ids=[5])
    assert vllm_rollout_params(sampling, 5) == base
    # A notebook's vllm_sampling_params: top_p=1.0 and top_k=-1 are vLLM's defaults, so the config's stay.
    user = VLLMSamplingParams(temperature=0.1, top_p=1.0, min_p=0.1, seed=3407, max_tokens=99, n=4,
                              stop=["</s>"], include_stop_str_in_output=True)
    assert vllm_rollout_params(sampling, 5, user) == {
        **base, "min_p": 0.1, "stop": ["</s>"], "include_stop_str_in_output": True,
    }
    # Unsloth's vLLMSamplingParams records what was passed, so an explicit default still overrides.
    user._set_kwargs = dict(top_p=1.0, seed=1, bogus=2, stop_token_ids=[7, 5, 7])
    assert vllm_rollout_params(sampling, 5, user) == {**base, "top_p": 1.0, "stop_token_ids": [5, 7]}
    zero = GRPOSampling(max_tokens=8, top_p=0.0, top_k=5)
    assert vllm_rollout_params(zero, 5) == {**base, "temperature": 0.0, "top_p": 1.0, "top_k": 1}
    assert vllm_rollout_params(zero, 5, user)["top_k"] == 5
    config = _grpo_config(tmp_path, top_k=7, vllm_sampling_params=VLLMSamplingParams(top_p=0.5, min_p=0.1, logprob_token_ids=[4]))
    assert grpo_sampling(config, True) == GRPOSampling(max_tokens=4, top_k=7, top_p=0.5, min_p=0.1, min_p_first=True)
    greedy = grpo_sampling(_grpo_config(tmp_path, top_p=0.0, vllm_sampling_params=(user := VLLMSamplingParams(top_k=50))), True)
    assert greedy.top_k == 1 == vllm_rollout_params(greedy, 5, user)["top_k"]
    assert vllm_rollout_params(greedy, 5, user)["temperature"] == 0.0
    assert grpo_sampling(_grpo_config(tmp_path, temperature=0.001), True).temperature == 0.01
    assert grpo_sampling(config) == GRPOSampling(max_tokens=4, top_k=7) and vllm_rollout_params(sampling, 5, config.vllm_sampling_params)["logprob_token_ids"] == [4]  # noqa: E501
    with pytest.warns(UserWarning, match="ignoring vllm_sampling_params.logprob_token_ids"):
        assert "logprob_token_ids" not in vllm_rollout_params(sampling, 5, config.vllm_sampling_params, captures=True)


def test_grpo_distillation_refuses_rollouts_whose_sampler_it_cannot_score(tmp_path):
    from unsloth_zoo.mlx.grpo import grpo_distillation_sampler_problem, grpo_sampling

    def problem(terminal=None, vllm=False, recorded=False, untruncated=False, **options):
        config = _grpo_config(tmp_path, unsloth_distillation_coef=1.0, **options)
        plan = types.SimpleNamespace(sampling=grpo_sampling(config, vllm), rollout_old=False, sampler_logps=recorded, untruncated_logps=untruncated)
        return grpo_distillation_sampler_problem(config, plan, vllm=vllm, terminal=terminal) or ""

    biased = dict(vllm=True, vllm_sampling_params=VLLMSamplingParams(logit_bias={3: 1.0}))
    assert problem() == problem(vllm=True, vllm_sampling_params=VLLMSamplingParams(stop=["</s>"])) == ""
    for name, options in (("top_k", dict(top_k=5)), ("top_p", dict(top_p=0.9)), ("min_p", dict(min_p=0.1)),
                          ("repetition_penalty", dict(repetition_penalty=1.1)), ("logit_bias", biased),
                          ("rollout temperature", dict(generation_kwargs={"temperature": 0.3}))):
        assert name in problem(**options) and problem(recorded=True, **options) == ""
        assert name in problem(terminal=(1, 2), recorded=True, **options)
    assert "UNTRUNCATED" in problem(recorded=True, untruncated=True, top_k=5) and problem(recorded=True, untruncated=True) == ""


def test_grpo_plan_samples_through_the_vllm_engine_with_the_live_adapter(monkeypatch):
    from unsloth_zoo.mlx import generate as generate_module
    from unsloth_zoo.mlx import vllm_utils
    from unsloth_zoo.mlx.grpo import GRPOSampling, create_grpo_batch_plan, vllm_rollout_params

    class SamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    events, request, seen = [], types.SimpleNamespace(lora_int_id=7), {}
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=SamplingParams))
    monkeypatch.setattr(generate_module, "generate_batch", lambda *args, **kwargs: pytest.fail("sampled on MLX"))
    monkeypatch.setattr(vllm_utils, "load_lora", lambda model, load_tensors: events.append(("load", load_tensors)) or request)
    monkeypatch.setattr(vllm_utils, "release_lora", lambda model, used: events.append(("release", used)))
    finishes = [("stop", None, [1, 2]), ("length", None, [1, 1, 1]), ("stop", "\n\n", [1, 1]), ("stop", 77, [1, 77])]

    class Engine:
        def generate(self, prompts, params, *, lora_request, use_tqdm):
            events.append(("generate", lora_request))
            self.prompts, self.params = prompts, params
            flat = lambda ids, k: types.SimpleNamespace(  # noqa: E731
                token_ids=[token for step, i in enumerate(ids) for token in (i, *range(10 + sum(ids) + step, 10 + sum(ids) + step + k))],
                logprobs=[value for step, _ in enumerate(ids) for value in (-1.0 - sum(ids) - step, *(-0.5 - n - sum(ids) - step for n in range(k)))])
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(
                token_ids=ids, finish_reason=reason, stop_reason=stop, logprobs=flat(ids, param.kwargs.get("logprobs", 0)))])
                for (reason, stop, ids), param in zip(finishes, params)]

    def reward(completion_ids, **_):
        seen["ids"] = completion_ids
        return [0.0] * len(completion_ids)

    model = types.SimpleNamespace(vllm_engine=Engine(), config={"eos_token_id": 77})
    tokenizer = DecodingTokenizer()
    tokenizer.eos_token_ids = {0, 2}
    plan = create_grpo_batch_plan(
        [{"prompt": "a"}, {"prompt": "aaaa"}], tokenizer, num_generations=2, batch_size=2,
        steps_per_generation=2, num_iterations=1, grad_accum=2, sampling=GRPOSampling(max_tokens=3),
        max_seq_length=6, shuffle=False, num_batches=2,
    )
    params = vllm_rollout_params(plan.sampling, plan.stop_ids_for(model))
    plan.bind(model, [reward], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0), vllm_params=params)
    plan.materialize(0)
    assert events == [("load", True), ("generate", request), ("release", request)]
    assert model.vllm_engine.prompts == [{"prompt_token_ids": list(plan._prompt_ids[row // 2])} for row in range(4)]
    assert [param.kwargs["max_tokens"] for param in model.vllm_engine.params] == [3, 3, 2, 2]
    assert len({param.kwargs["seed"] for param in model.vllm_engine.params}) == 4
    assert all(param.kwargs.items() >= params.items() for param in model.vllm_engine.params)
    assert seen["ids"] == [[1, 2], [1, 1, 1], [1, 1], [1, 77]] and "logprobs" not in model.vllm_engine.params[0].kwargs
    assert params["stop_token_ids"] == [2, 0, 77]
    assert plan.pop_metrics()["completions/clipped_ratio"] == 0.5
    finishes[1:], rows = [("error", None, [1, 1]), ("stop", "\n", [1]), ("length", None, [77, 9])], []
    monkeypatch.setattr(vllm_utils, "untruncated_logprobs", lambda: rows.append("untruncated") or contextlib.nullcontext())
    model.vllm_engine.llm_engine = types.SimpleNamespace(model_config=types.SimpleNamespace(max_logprobs=1))
    for head, filters in ((0, {}), (2, dict(top_p=0.9))):
        plan = create_grpo_batch_plan(
            [{"prompt": "a"}, {"prompt": "aaaa"}], DecodingTokenizer(), num_generations=2, batch_size=4, steps_per_generation=1,
            num_iterations=1, grad_accum=1, sampling=GRPOSampling(max_tokens=3, **filters), max_seq_length=6, shuffle=False,
            num_batches=1, sampler_logprobs=True, sampler_head=head, untruncated_logprobs=True)
        params = vllm_rollout_params(plan.sampling, plan.stop_ids_for(model), captures=plan.captures)
        plan.bind(model, [reward], trainer_state=types.SimpleNamespace(num_input_tokens_seen=0), vllm_params=params)
        ids, lengths, *_, sampled = plan.materialize(0)[:11]
        assert {(p.kwargs["logprobs"], p.kwargs["flat_logprobs"]) for p in model.vllm_engine.params} == {(head, True)}
        assert plan.pop_metrics()["completions/clipped_ratio"] == 0.25 and rows == ["untruncated"] * bool(filters)
        for row, scored, (start, end) in zip(ids.tolist(), sampled.tolist(), lengths.tolist()):
            first = {(1, 2): -4.0, (1, 1): -3.0, (1,): -2.0, (77,): -87.0}[tuple(row[start:end])]
            assert scored[start - 1:end - 1] == [first - step for step in range(end - start)] and not any(scored[:start - 1])  # noqa: E501
    head_ids, head_logps = plan.materialize(0)[-1]
    for scored, ids, logps, (start, end) in zip(sampled.tolist(), head_ids.tolist(), head_logps.tolist(), lengths.tolist()):
        first = 9 - int(scored[start - 1])
        assert ids[start - 1:end - 1] == [[first + step, first + step + 1] for step in range(end - start)]
        assert logps[start - 1:end - 1] == [[9.5 - first - step, 8.5 - first - step] for step in range(end - start)]
    assert model.vllm_engine.llm_engine.model_config.max_logprobs == 2 and [77] in seen["ids"]


@pytest.mark.parametrize("engine, adapted, use_vllm, outcome", [
    (False, True, True, "this model has none"),
    (True, False, True, "needs plain LoRA training"),
    (True, True, False, True),
    (True, False, False, False),
    (False, True, False, False),
    ("copy", True, True, "loaded its own copy"),
    ("copy", True, False, False),
])
def test_grpo_samples_through_a_vllm_engine_only_with_lora(tmp_path, monkeypatch, engine, adapted, use_vllm, outcome):
    from unsloth_zoo.mlx import vllm_utils
    from unsloth_zoo.mlx.trainer import MLXGRPOTrainer

    monkeypatch.setattr(vllm_utils, "plain_lora", lambda model: adapted)
    model = _tiny_model()
    if engine:
        model.vllm_engine, model._unsloth_vllm_shared = object(), engine is True

    def build(**overrides):
        config = _grpo_config(tmp_path, compile=False, use_vllm=use_vllm, **overrides)
        return MLXGRPOTrainer(model, DecodingTokenizer(), _grpo_rows(), args=config,
                              reward_funcs=lambda completions, **_: [0.0] * len(completions))
    if isinstance(outcome, str):
        with pytest.raises(ValueError, match=outcome):
            build()
        return
    # As in TRL and CUDA Unsloth, vLLM rollouts are corrected unless asked not to be; the MLX engine's only when asked.
    settings = lambda **kw: (lambda t: t._create_grpo_plan(t.train_dataset, None, 1))(build(**kw))  # noqa: E731
    assert settings().sampler_logps is outcome and not settings(vllm_importance_sampling_correction=False).sampler_logps
    assert settings(vllm_importance_sampling_correction=False, off_policy_mask_threshold=0.5).sampler_logps is outcome
    # Rows over an allowed set are not the trainer's full vocabulary, so they correct nothing unasked.
    for ban in (dict(allowed_token_ids=[1]), dict(logit_bias={1: -math.inf}), dict(min_tokens=2)):
        assert not settings(vllm_sampling_params=VLLMSamplingParams(**ban)).sampler_logps
    assert settings(rollout_logprobs_as_old=True).rollout_old and settings(unsloth_sampler_kl_coef=0.1).sampler_logps
    trainer = build()
    assert trainer._grpo_vllm is outcome
    model.config = types.SimpleNamespace(eos_token_id=[2, 9])
    plan = trainer._create_grpo_plan(trainer.train_dataset, 2, None)
    params = trainer._grpo_vllm_params(plan)
    assert (params is not None) is outcome and (not params or params["stop_token_ids"] == [2, 9])

    if not outcome:
        return

    class Params:
        def __init__(self, ignore_eos=False, stop_token_ids=None):
            self.ignore_eos, self.stop_token_ids = ignore_eos, stop_token_ids

    for own, stops in ((None, []), ([77], [77])):
        trainer.args.vllm_sampling_params = Params(True, own)
        params = trainer._grpo_vllm_params(plan)
        assert params["stop_token_ids"] == stops and params["ignore_eos"]


def test_grpo_trains_and_evaluates_through_the_vllm_engine(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import grpo as grpo_module, vllm_utils
    from unsloth_zoo.mlx.trainer import MLXGRPOTrainer

    plans = []

    def fake_vllm(self, visit, prompts, encoded):
        plans.append(id(self))
        return [grpo_module._VLLMRollout(types.SimpleNamespace(token_ids=[1, 2], logprobs=types.SimpleNamespace(
            token_ids=[1, 2], logprobs=[-1.0, -2.0])), head=0) for _ in prompts]
    monkeypatch.setattr(grpo_module.GRPOBatchPlan, "_generate_vllm", fake_vllm)
    monkeypatch.setattr(vllm_utils, "plain_lora", lambda model: True)  # the stand-in LoRA module is not mlx-lm's LoRALinear
    model, calls = _tiny_model(lora=True), []
    model.vllm_engine, model._unsloth_vllm_shared = object(), True
    trainer = MLXGRPOTrainer(model, DecodingTokenizer(), _grpo_rows(), eval_dataset=_grpo_rows(2),
                             reward_funcs=lambda completions, **_: [0.0] * len(completions),
                             args=_grpo_config(tmp_path, max_steps=2, eval_steps=2, per_device_eval_batch_size=4))
    _run_generation_trainer(trainer, monkeypatch, calls)
    assert calls == [] and len(set(plans)) == 2
    logged = {name for entry in trainer.state.log_history for name in entry}
    assert {"sampling/importance_sampling_ratio/mean", "eval_sampling/importance_sampling_ratio/mean"} <= logged


def _grpo_config(tmp_path, **overrides):
    from unsloth_zoo.mlx.trainer import MLXGRPOConfig

    common = _generation_common(tmp_path, max_steps=2, num_generations=2, max_completion_length=4)
    common.update(loss_type="bnpo", beta=0.001)
    for name in ("generate_during_eval", "num_generation_prompts", "generation_max_tokens",
                 "eval_steps", "generation_temperature"):
        common.pop(name)
    return MLXGRPOConfig(**{**common, **overrides})


def _grpo_rows(count=6):
    return [{"prompt": f"q{index}", "answer": index} for index in range(count)]


@pytest.mark.parametrize("overrides,trainer_kwargs,match", [
    ({}, {"reward_processing_classes": [Tokenizer(), Tokenizer()]}, "2 reward_processing_classes for 1"),
    ({}, {"reward_funcs": 3}, "neither a callable nor a torch reward model"),
    ({}, {"reward_funcs": []}, "at least one"),
    ({}, {"reward_funcs": type("MLXModel", (), {"__call__": print, "parameters": print})()}, "Wrap an MLX model in a function"),
    ({"reward_weights": [1.0, 2.0]}, {}, "2 reward_weights for 1"),
    ({"per_device_eval_batch_size": 3}, {"eval_dataset": _grpo_rows(2)}, "per_device_eval_batch_size=3 must be divisible"),
    ({"max_completion_length": 64}, {}, "leave no room"),
    ({"dataset_order": "sequential"}, {}, "RepeatSampler"),
    ({"sync_ref_model": True, "ref_model_sync_steps": 0}, {}, "GRPO: ref_model_sync_steps must be at least 1"),
])
def test_the_grpo_trainer_refuses_a_run_it_cannot_train(tmp_path, monkeypatch, overrides, trainer_kwargs, match):
    from unsloth_zoo.mlx.trainer import MLXGRPOTrainer

    kwargs = {"reward_funcs": lambda completions, **_: [0.0] * len(completions), **trainer_kwargs}
    with pytest.raises(ValueError, match=match):
        _run_generation_trainer(MLXGRPOTrainer(
            _tiny_model(), DecodingTokenizer(), _grpo_rows(), args=_grpo_config(tmp_path, **overrides),
            **kwargs), monkeypatch, [])


@pytest.mark.parametrize("model,beta,provenance,synced", [
    ("lora", 0.04, "plain_lora_base", []), ("full", 0.04, "parameter_snapshot", [2, 4]), ("full", 0.0, "reference_free", []),
])
def test_the_grpo_trainer_trains_logs_and_syncs_as_trl(tmp_path, monkeypatch, capsys, model, beta, provenance, synced):
    from unsloth_zoo.mlx import trainer as trainer_module
    from unsloth_zoo.mlx.trainer import MLXGRPOTrainer
    from unsloth_zoo.mlx.utils import mlx_training_patches_active

    seen, active, syncs, plans = [], [], [], []
    make = trainer_module.create_grpo_batch_plan
    monkeypatch.setattr(trainer_module, "create_grpo_batch_plan", lambda *a, **kw: plans.append(kw) or make(*a, **kw))
    monkeypatch.setattr(trainer_module, "grpo_untruncated_logprobs", lambda args: "the run's own")
    from unsloth_zoo.mlx.grpo import GRPOSampling
    make_objective, objectives, support = trainer_module.grpo_objective, [], GRPOSampling(top_k=7)
    monkeypatch.setattr(trainer_module, "grpo_truncated_support", lambda args, **_: support)
    monkeypatch.setattr(trainer_module, "grpo_objective", lambda *a, **kw: objectives.append(made := make_objective(*a, **kw)) or made)  # noqa: E501

    def length(prompts, completions, completion_ids, trainer_state, **kwargs):
        seen.append((trainer_state, trainer_state.global_step, trainer_state.num_input_tokens_seen, kwargs["answer"]))
        return [float(len(text)) for text in completions]

    args = _grpo_config(tmp_path, max_steps=4, beta=beta, log_completions=True, num_completions_to_print=1,
                        sync_ref_model=True, ref_model_sync_steps=2, ref_model_mixup_alpha=0.25,
                        reward_weights=[2.0], max_completion_length=40,
                        scale_rewards="batch", shuffle_dataset=False, seed=5, top_k=7,
                        generation_kwargs={"temperature": 0.5})
    args.include_num_input_tokens_seen, args.unsloth_sampler_kl_coef = True, "0.0"  # zero as the loss reads it: no capture
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer = MLXGRPOTrainer(_tiny_model(lora=model == "lora", tail=model == "full"),
                                 DecodingTokenizer(), _grpo_rows(), args=args, reward_funcs=[length])
    assert any("sync_ref_model has no effect" in str(w.message) for w in caught) is (not synced)
    build = trainer._build_reference

    def capture(*args, **kwargs):
        policy, made = build(*args, **kwargs)
        if policy is not None:
            policy.sync = lambda model, alpha: syncs.append((trainer._global_step, alpha))
        return policy, made

    trainer._build_reference = capture
    calls = []
    _run_generation_trainer(trainer, monkeypatch, calls,
                            probe=lambda _: active.append(mlx_training_patches_active()))
    assert syncs == [(step, 0.25) for step in synced]
    made = trainer._preference_reference_provenance
    assert (made["kind"], made["objective"]) == (provenance, "grpo")
    assert len(calls) == len(seen) == 4 and active == [False] * 4
    assert all(state is trainer.state for state, *_ in seen) and [step for _, step, *_ in seen] == [0, 1, 2, 3]
    assert seen[0][3] == [0, 0, 1, 1]
    logged = [entry for entry in trainer.state.log_history if "loss" in entry]
    # Rewards see the count that already includes their own generation, as in TRL.
    assert [entry["num_tokens"] for entry in logged] == [tokens for _, _, tokens, _ in seen] == [
        16, 32, 48, trainer.state.num_input_tokens_seen]
    for name in ("reward", "reward_std", "frac_reward_zero_std", "rewards/length/mean",
                 "completions/mean_length", "completions/clipped_ratio", "clip_ratio/region_mean",
                 "completion_length"):
        assert name in logged[0], name
    assert all(("kl" in entry) is (beta != 0) for entry in logged)
    printed = capsys.readouterr().out
    assert printed.count("Prompt | Completion | length | Advantage") == 4
    assert re.search(r"Step 1\nPrompt \| Completion \| length \| Advantage\n'[^\n]+' \| 'b' \| 1\.00 \| 0\.00\n  Step 2/", printed)
    report = trainer._compile_shape_guard_report
    assert report.action in ("exact", "bucket") and report.raw_widths == 2  # rungs 32 and 64
    assert logged[0]["reward"] == 2.0 and plans[0]["sampling"].top_k == 7 and plans[0]["truncated_support"] is support and any(o.truncated_support is support for o in objectives)  # noqa: E501
    # TRL samples at generation_kwargs' temperature but scores at args.temperature.
    assert (plans[0]["sampling"].temperature, plans[0]["score_temperature"], plans[0]["rollout_logprobs_as_old"], plans[0]["sampler_logprobs"], plans[0]["untruncated_logprobs"]) == (0.5, 1.0, False, False, "the run's own")  # noqa: E501
    assert (plans[0]["scale_rewards"], plans[0]["shuffle"], plans[0]["seed"], plans[0]["with_reference"], plans[0]["group_by_length"]) == (  # noqa: E501
        "batch", False, 5, beta != 0, False)  # bnpo keeps its random grouping


def test_grpo_adaptive_entropy_updates_once_per_window_and_resumes(tmp_path, monkeypatch):
    import json
    from unsloth_zoo.mlx.trainer import MLXGRPOTrainer

    def build():
        args = _grpo_config(
            tmp_path, beta=0.0, save_steps=1, eval_steps=1, use_adaptive_entropy=True,
            entropy_target=100.0, entropy_coef_delta=0.1, entropy_coef_max=0.15,
        )
        return MLXGRPOTrainer(
            _tiny_model(), DecodingTokenizer(), _grpo_rows(), args=args, eval_dataset=_grpo_rows(2),
            reward_funcs=lambda completions, **_: [0.0] * len(completions),
        )

    trainer = build()
    _run_generation_trainer(trainer, monkeypatch, [])
    steps = [row for row in trainer.state.log_history if "entropy_coef" in row]
    assert [row["entropy_coef"] for row in steps] == [0.1, 0.15]
    evaluated = [row for row in trainer.state.log_history if "eval_loss" in row]
    assert [-row["eval_loss"] / row["eval_entropy"] for row in evaluated] == pytest.approx([0.1, 0.15])
    assert steps[0]["loss"] == 0.0 and steps[1]["loss"] == pytest.approx(-0.1 * steps[1]["entropy"], abs=1e-4)
    checkpoint = tmp_path / "checkpoint-1"
    assert json.loads((checkpoint / "trainer_state.json").read_text())["grpo_entropy"]["coefficient"] == 0.1
    resumed = build()
    train = resumed.train
    resumed.train = lambda: train(resume_from_checkpoint=str(checkpoint))
    _run_generation_trainer(resumed, monkeypatch, [])
    last = [row for row in resumed.state.log_history if "entropy_coef" in row][-1]
    assert last["entropy_coef"] == 0.15 and last["loss"] < 0


def test_a_grpo_run_resumes_by_generating_afresh_and_refuses_another_objective(tmp_path, monkeypatch):
    import json
    from unsloth_zoo.mlx.trainer import MLXGRPOTrainer

    monkeypatch.setenv("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", "1")
    attempts = lambda step: sum(tried for _, tried in json.loads(  # noqa: E731
        (tmp_path / f"checkpoint-{step}/trainer_state.json").read_text())["no_positive_resampling"]["stats"].values())

    def build(beta=0.0):
        args = _grpo_config(tmp_path, max_steps=3, save_steps=1, num_iterations=2, beta=beta)
        return MLXGRPOTrainer(_tiny_model(), DecodingTokenizer(), _grpo_rows(), args=args,
                              reward_funcs=lambda completions, **_: [0.0] * len(completions))

    def resume(trainer, calls):
        trainer.train = (lambda train: lambda: train(resume_from_checkpoint=str(checkpoint)))(trainer.train)
        _run_generation_trainer(trainer, monkeypatch, calls)
        return trainer

    fresh, resumed, checkpoint = [], [], tmp_path / "checkpoint-1"
    _run_generation_trainer(build(), monkeypatch, fresh)
    trainer = resume(build(), resumed)
    assert len(fresh) == 2 and len(resumed) == 1 and trainer.state.num_input_tokens_seen == 32
    assert resumed[0]["requests"][0].sampling.seed != fresh[0]["requests"][0].sampling.seed
    assert attempts(3) == 2 * attempts(1) > 0
    state_file = checkpoint / "trainer_state.json"
    state = json.loads(state_file.read_text())
    for provenance, match in (({"kind": "parameter_snapshot", "objective": "grpo"}, "reference mode"),
                              ({"kind": "reference_free", "objective": "kto"}, "GRPO: checkpoint objective")):
        state_file.write_text(json.dumps({**state, "preference_reference": provenance}))
        with pytest.raises(ValueError, match=match):
            resume(build(), [])


def test_grpo_evaluation_follows_trl_eval_sampler(monkeypatch):
    from trl.trainer.utils import RepeatSampler
    from unsloth_zoo.mlx import generate as generate_module
    from unsloth_zoo.mlx.grpo import GRPOObjective, GRPOSampling, _derived_seed, create_grpo_eval_plan, make_grpo_eval_fn

    calls = []
    monkeypatch.setattr(generate_module, "generate_batch", lambda model, tokenizer, requests, defaults=None: calls.append(
        requests) or [types.SimpleNamespace(token_ids=[1] * (1 + row % 2), finish_reason="stop") for row in range(len(requests))])
    dataset, state = [{"prompt": "a" * (index + 1)} for index in range(5)], types.SimpleNamespace(num_input_tokens_seen=40)
    plan = create_grpo_eval_plan(dataset, DecodingTokenizer(), num_generations=2, batch_size=4,
                                 sampling=GRPOSampling(max_tokens=3), max_seq_length=16, seed=7)
    plan.bind(TinyModel(), [lambda completions, **_: [float(len(c)) for c in completions]], trainer_state=state)
    batches = list(plan)
    assert [len(batch[0]) for batch in batches] == [4, 4, 2] and all(batch[5] is None for batch in batches)
    assert [r.prompt_token_ids for requests in calls for r in requests] == [plan._prompt_ids[i] for i in RepeatSampler(dataset, 2, seed=7)]
    # dapo counts each batch's completion tokens, a stop's eos included.
    assert [batch[2].tolist() for batch in batches] == [[1.0, 10.0], [1.0, 10.0], [1.0, 5.0]]
    assert state.num_input_tokens_seen == (metrics := plan.pop_metrics())["num_tokens"] == 40 and metrics["completions/mean_length"] == 2.5
    list(plan)
    assert len(calls) == 6 and calls[3][0].sampling.seed == calls[0][0].sampling.seed != _derived_seed(7, 0, 0, 0)
    assert make_grpo_eval_fn(GRPOObjective(beta=0.0))(TinyModel(), *batches[2][:5])[1].item() == 2  # weighted by rows
    weighted = create_grpo_eval_plan(dataset, DecodingTokenizer(), num_generations=2, batch_size=4, sample_weighting=(True, True),
                                     sampling=GRPOSampling(max_tokens=3), max_seq_length=16, seed=7)
    weighted.bind(TinyModel(), [lambda completions, **_: [float(len(c)) for c in completions]], trainer_state=state)
    assert all(len(batch) > len(plain) and batch[-1].shape == (len(batch[0]),) for batch, plain in zip(weighted, batches))


def test_the_grpo_trainer_evaluates_without_changing_its_training_run(tmp_path, monkeypatch, capsys):
    from unsloth_zoo.mlx import grpo as grpo_module
    from unsloth_zoo.mlx.trainer import MLXGRPOTrainer

    built = []  # A CCE scorer scoring 0: a log-prob taken off the logits instead makes kl nonzero.
    monkeypatch.setattr("unsloth_zoo.mlx.grpo._make_preference_cce_scorer", lambda model, temperature: built.append(temperature) or (lambda model, batch, supervised, indices=None, *, logit_sums, **_: (supervised * 0.0, None)))  # noqa: E501

    modes = []
    monkeypatch.setattr("unsloth_zoo.mlx.grpo._scored_as_step", lambda logps, step_compiled, scored=grpo_module._scored_as_step: scored(logps, lambda: modes.append(step_compiled()) or modes[-1]))  # noqa: E501
    evaluate, scorers = MLXGRPOTrainer._evaluate, []
    monkeypatch.setattr(MLXGRPOTrainer, "_evaluate", lambda self, batches, fn, **kw: scorers.append(fn) or evaluate(self, batches, fn, **kw))

    def run(eval_dataset):
        calls = []
        trainer = MLXGRPOTrainer(
            _tiny_model(lora=True), DecodingTokenizer(), _grpo_rows(), eval_dataset=eval_dataset,
            reward_funcs=lambda completions, **_: [float(len(c)) for c in completions],
            args=_grpo_config(tmp_path, max_steps=4, eval_steps=2, per_device_eval_batch_size=4, log_completions=True, beta=0.04, use_cce=True, temperature=0.7))
        _run_generation_trainer(trainer, monkeypatch, calls)
        return trainer, [[(r.prompt_token_ids, r.sampling.seed) for r in call["requests"]] for call in calls]

    trainer, calls = run({"a": _grpo_rows(3), "b": _grpo_rows(2)})
    assert modes == [True] * 8
    printed = capsys.readouterr().out
    baseline, training = run(None)
    # Each evaluation samples split a (4 + 2 completions) and split b (4) afresh.
    assert [len(call) for call in calls] == [4, 4, 4, 2, 4] * 2 and calls[:2] + calls[5:7] == training
    assert trainer.state.num_input_tokens_seen == baseline.state.num_input_tokens_seen
    assert {fn.__qualname__ for fn in scorers} == {"make_grpo_eval_fn.<locals>.eval_fn"} and built == [0.7, 0.7]
    names = ("loss", "reward", "kl", "completions/mean_length", "clip_ratio/region_mean", "rewards/<lambda>/mean")
    assert {f"eval_{split}_{name}" for split in "ab" for name in names} <= set(evaluated := trainer._last_eval_metrics)
    assert evaluated["eval_a_num_tokens"] == evaluated["eval_b_num_tokens"] == trainer.state.num_input_tokens_seen
    assert [entry["kl"] for entry in trainer.state.log_history if "kl" in entry] == [0.0] * 4 == [evaluated[f"eval_{s}_kl"] for s in "aabb"]
    assert "| a_Reward: 1.0000 | b_Reward: 1.0000" in printed and printed.count("Prompt | Completion | <lambda> | Advantage") == 4 + 4
