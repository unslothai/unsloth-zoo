# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

import collections
import contextlib
import functools
import inspect
import json
import os
import time
import types

import numpy as np
import pytest


mx = pytest.importorskip("mlx.core")
if "mlx_simulation" in str(getattr(mx, "__file__", "")):
    pytest.skip("requires real MLX runtime", allow_module_level=True)


def _skip_if_mlx_core_was_replaced():
    import mlx.core as current_mx
    if current_mx is not mx:
        pytest.skip("requires real MLX runtime without mlx_simulation monkeypatch")


class _TinyTokenizer:
    pad_token_id = 2
    eos_token_id = 2
    unk_token_id = -1
    image_token_id = 200

    def encode(self, text):
        return [int(part) for part in str(text).split()]

    def convert_tokens_to_ids(self, token):
        if isinstance(token, list):
            return [self.convert_tokens_to_ids(item) for item in token]
        return {"<image>": 200, "<|image_pad|>": 201}.get(token, self.unk_token_id)


class _ContentProcessor:
    tokenizer = _TinyTokenizer()
    image_processor = object()

    def __call__(self, text, **_kwargs):
        rows = [[int(item), 200, 2] for item in text]
        masks = [[1, 1, 1] for _ in rows]
        return {
            "input_ids": np.array(rows, dtype=np.int32),
            "attention_mask": np.array(masks, dtype=np.int32),
        }


def test_vlm_ignore_ids_exclude_pad_even_when_pad_is_eos():
    from unsloth_zoo.mlx.utils import _get_vlm_ignore_token_ids

    ids = _get_vlm_ignore_token_ids(
        processor=_ContentProcessor(),
        config={"pad_token_id": 2, "image_token_id": 200},
    )

    assert 200 in ids
    assert 2 not in ids


def test_vlm_label_mask_keeps_in_sequence_pad_eos_token():
    from unsloth_zoo.mlx.utils import _apply_vlm_label_masks

    batch = {
        "input_ids": mx.array([[101, 2, 200, 2]], dtype=mx.int32),
        "attention_mask": mx.array([[1, 1, 1, 0]], dtype=mx.int32),
    }
    out = _apply_vlm_label_masks(
        batch,
        labels=batch["input_ids"],
        ignore_token_ids=[200],
    )

    assert out.tolist() == [[101, 2, -100, -100]]


def test_manual_weight_decay_accepts_scalar_lr_and_preserves_dtype():
    from mlx.utils import tree_flatten
    from unsloth_zoo.mlx.trainer import MLXTrainer

    class TinyModel:
        def __init__(self):
            self.params = {
                "layer": {
                    "weight": mx.array([10.0], dtype=mx.bfloat16),
                    "bias": mx.array([10.0], dtype=mx.bfloat16),
                },
                "norm": {"weight": mx.array([10.0], dtype=mx.float32)},
            }

        def trainable_parameters(self):
            return self.params

        def update(self, updates):
            def merge(dst, src):
                for key, value in src.items():
                    if isinstance(value, dict):
                        merge(dst[key], value)
                    else:
                        dst[key] = value
            merge(self.params, updates)

    class TinyOptimizer:
        learning_rate = 0.1

    model = TinyModel()
    grad = {
        "layer": {
            "weight": mx.array([1.0], dtype=mx.bfloat16),
            "bias": mx.array([1.0], dtype=mx.bfloat16),
        },
        "norm": {"weight": mx.array([1.0], dtype=mx.float32)},
    }
    trainer = object.__new__(MLXTrainer)
    trainer._manual_weight_decay = 0.1

    trainer._apply_manual_weight_decay(model, TinyOptimizer(), grad)
    flat = dict(tree_flatten(model.trainable_parameters()))

    assert flat["layer.weight"].dtype == mx.bfloat16
    assert flat["layer.weight"].item() < 10.0
    assert flat["layer.bias"].item() == pytest.approx(10.0)
    assert flat["norm.weight"].item() == pytest.approx(10.0)


def test_nf4_dense_zero_group_dequantizes_to_zero_without_epsilon_scale():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.loader import _nf4_dense_dequantize_weight

    weight = mx.zeros((1, 4), dtype=mx.float32)
    out = _nf4_dense_dequantize_weight(weight, group_size=4)

    assert out.tolist() == [[0.0, 0.0, 0.0, 0.0]]


def test_ordered_text_batches_raise_clear_error_when_all_rows_drop():
    from unsloth_zoo.mlx.utils import create_ordered_batches

    with pytest.raises(ValueError, match="no trainable token sequences"):
        create_ordered_batches(
            dataset=[{"text": "1"}],
            tokenizer=_TinyTokenizer(),
            batch_size=1,
            max_seq_length=1,
            dataset_order="sequential",
        )


def test_ordered_streaming_batches_drop_one_token_rows():
    from unsloth_zoo.mlx.utils import iterate_training_batches

    stream = ({"text": text} for text in ["1", "2 3"])
    batch, lengths, _labels = next(iterate_training_batches(
        stream, _TinyTokenizer(), 1, 4,
        dataset_order="sequential", append_eos=False,
    ))

    assert (batch.tolist()[0][:2], lengths.tolist()[0]) == ([2, 3], [0, 2])


def test_ordered_text_torch_randperm_can_materialize_multiple_epochs():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import create_ordered_batches

    batches = create_ordered_batches(
        dataset=[{"text": f"{i} {i + 10}"} for i in range(5)],
        tokenizer=_TinyTokenizer(),
        batch_size=1,
        max_seq_length=4,
        seed=None,
        dataset_order="torch_randperm",
        num_epochs=2,
    )

    first_epoch = [int(batch[0, 0].item()) for batch, _lengths, _labels in batches[:5]]
    second_epoch = [int(batch[0, 0].item()) for batch, _lengths, _labels in batches[5:]]
    assert len(batches) == 10
    assert sorted(first_epoch) == [0, 1, 2, 3, 4]
    assert sorted(second_epoch) == [0, 1, 2, 3, 4]
    assert first_epoch != second_epoch


def test_ordered_text_fractional_num_epochs_builds_the_partial_pass():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import create_ordered_batches

    def plan_for(num_epochs):
        return create_ordered_batches(
            dataset=[{"text": f"{i} {i + 10}"} for i in range(5)],
            tokenizer=_TinyTokenizer(),
            batch_size=1,
            max_seq_length=4,
            seed=None,
            dataset_order="torch_randperm",
            num_epochs=num_epochs,
        )

    assert len(plan_for(0.5)) == 3
    assert len(plan_for(1.5)) == 8
    assert len(plan_for(2)) == 10


def test_ordered_text_fractional_epochs_match_transformers_step_budget():
    # transformers.Trainer quantizes fractional epochs to whole accumulation windows.
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import create_ordered_batches

    def rows_for(n_rows, batch_size, grad_accum, num_epochs):
        batches = create_ordered_batches(
            dataset=[{"text": f"{i} {i + 10}"} for i in range(n_rows)],
            tokenizer=_TinyTokenizer(),
            batch_size=batch_size,
            max_seq_length=4,
            seed=None,
            dataset_order="torch_randperm",
            num_epochs=num_epochs,
            grad_accum=grad_accum,
        )
        return sum(int(lengths.shape[0]) for _b, lengths, _l in batches)

    # (rows, batch, accum, epochs): rows consumed by transformers.Trainer
    assert rows_for(5, 2, 2, 0.5) == 4
    assert rows_for(5, 2, 2, 1.0) == 5
    assert rows_for(5, 2, 2, 1.5) == 9
    assert rows_for(10, 2, 2, 0.75) == 10
    assert rows_for(10, 2, 2, 1.5) == 18


def test_vlm_torch_randperm_seed_none_and_multi_epoch_batches():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import create_vlm_batches

    batches = create_vlm_batches(
        dataset=[{"text": str(i)} for i in range(5)],
        processor=_ContentProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
        seed=None,
        dataset_order="torch_randperm",
        num_epochs=2,
    )

    first_epoch = [int(batch["input_ids"][0, 0].item()) for batch in batches[:5]]
    second_epoch = [int(batch["input_ids"][0, 0].item()) for batch in batches[5:]]
    assert len(batches) == 10
    assert sorted(first_epoch) == [0, 1, 2, 3, 4]
    assert sorted(second_epoch) == [0, 1, 2, 3, 4]
    assert first_epoch != second_epoch


def test_compiler_review_guards_are_present():
    import unsloth_zoo.compiler as compiler
    import unsloth_zoo.mlx.compile as mlx_compile

    compiler_source = inspect.getsource(compiler)
    mlx_compile_source = inspect.getsource(mlx_compile)

    assert (
        "_can_fuse_loss(self.loss_function) "
        "and labels is not None and NOT_RETURN_LOGITS"
    ) in compiler_source
    assert '"weight" in norm' not in mlx_compile_source
    assert '"bias" in norm' not in mlx_compile_source
    assert 'getattr(norm, "weight", None)' in mlx_compile_source


def test_norm_output_cast_discovers_custom_norms_from_loaded_model():
    _skip_if_mlx_core_was_replaced()
    import mlx.nn as nn

    gemma3_text = pytest.importorskip("mlx_lm.models.gemma3_text")
    stablelm = pytest.importorskip("mlx_lm.models.stablelm")
    fastvlm_vision = pytest.importorskip("mlx_vlm.models.fastvlm.vision")
    import unsloth_zoo.mlx.trainer as trainer_mod

    class StableScale(nn.RMSNorm):
        def __call__(self, x):
            return x.astype(mx.float32)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = gemma3_text.RMSNorm(4)
            self.q_layernorm = stablelm.LayerNormPerHead(
                head_dim=4, num_heads=2, eps=1e-5
            )
            self.norm = fastvlm_vision.LayerNormChannel(num_features=4)
            self.scale = StableScale(4)

    trainer_mod._set_norm_output_cast_to_input_dtype(False)
    model = TinyModel()
    cases = [
        (model.input_layernorm, mx.ones((2, 4), dtype=mx.bfloat16)),
        (
            model.q_layernorm,
            mx.ones((1, 3, 2, 4), dtype=mx.bfloat16),
        ),
        (
            model.norm,
            mx.ones((1, 2, 2, 4), dtype=mx.bfloat16),
        ),
        (model.scale, mx.ones((2, 4), dtype=mx.bfloat16)),
    ]

    norm_classes = trainer_mod._iter_norm_output_cast_classes(model)
    for norm, x in cases:
        assert type(norm) in norm_classes
        raw = norm(x)
        assert raw.dtype == mx.float32

    try:
        trainer_mod._set_norm_output_cast_to_input_dtype(True, model)
        for norm, x in cases:
            out = norm(x)
            assert out.dtype == x.dtype
    finally:
        trainer_mod._set_norm_output_cast_to_input_dtype(False)


def test_norm_output_cast_does_not_double_patch_inherited_norm_call():
    _skip_if_mlx_core_was_replaced()
    import mlx.nn as nn
    import unsloth_zoo.mlx.trainer as trainer_mod
    import unsloth_zoo.mlx.utils as utils_mod

    class CustomRMSNorm(nn.RMSNorm):
        pass

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = CustomRMSNorm(4)

    trainer_mod._set_norm_output_cast_to_input_dtype(False)
    model = TinyModel()
    x = mx.ones((2, 4), dtype=mx.bfloat16)

    try:
        trainer_mod._set_norm_output_cast_to_input_dtype(True, model)
        patched_classes = utils_mod.mlx_norm_output_cast_patched_classes()
        assert nn.RMSNorm in patched_classes
        assert CustomRMSNorm not in patched_classes
        assert model.input_layernorm(x).dtype == x.dtype

        state = utils_mod.snapshot_mlx_norm_output_cast_state(
            trainer_mod._iter_norm_output_cast_classes(model)
        )
        trainer_mod._set_norm_output_cast_to_input_dtype(False, model)
        utils_mod.restore_mlx_norm_output_cast_state(state)
        assert "__call__" not in CustomRMSNorm.__dict__
    finally:
        trainer_mod._set_norm_output_cast_to_input_dtype(False)

    patched_classes = utils_mod.mlx_norm_output_cast_patched_classes()
    assert nn.RMSNorm not in patched_classes
    assert CustomRMSNorm not in patched_classes
    assert not getattr(
        CustomRMSNorm.__call__,
        "_unsloth_norm_output_cast_wrapper",
        False,
    )


class _CountingProcessor(_ContentProcessor):
    def __init__(self):
        self.calls = 0

    def __call__(self, text, **kwargs):
        self.calls += 1
        return super().__call__(text, **kwargs)


def _digest_vlm_batches(batches):
    """The serialization must match the frozen goldens."""
    out = []
    for batch in batches:
        entry = []
        for key in sorted(batch.keys()):
            value = batch[key]
            if isinstance(value, mx.array):
                def _tuplify(x):
                    return (
                        tuple(_tuplify(item) for item in x)
                        if isinstance(x, list) else x
                    )
                entry.append((
                    key, str(value.dtype), tuple(value.shape),
                    _tuplify(value.tolist()),
                ))
            else:
                entry.append((key, "const", repr(value)))
        out.append(tuple(entry))
    return tuple(out)


class _MultiModalityStyleProcessor(_ContentProcessor):

    def __call__(self, text, **kwargs):
        rows = [[int(t), 250, 2] for t in text]
        return {
            "input_ids": np.array(rows, dtype=np.int64),
            "attention_mask": np.array([[1, 1, 1]] * len(rows), dtype=np.int32),
            "pixel_values": np.full((len(rows), 2), 0.5, dtype=np.float32),
        }


class _FakeWorld:
    def __init__(self, rank): self._rank = rank
    def rank(self): return self._rank
    def size(self): return 2


def test_finite_vlm_plan_reproduces_merged_main_goldens():
    """The goldens are frozen from the eager builder, as an independent oracle."""
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    GOLDENS = {
        "default_epoch_replay": ((('attention_mask', 'mlx.core.int32', (1, 3), ((1, 1, 1),)), ('input_ids', 'mlx.core.int32', (1, 3), ((0, 200, 2),)), ('labels', 'mlx.core.int32', (1, 3), ((0, -100, 2),))), (('attention_mask', 'mlx.core.int32', (1, 3), ((1, 1, 1),)), ('input_ids', 'mlx.core.int32', (1, 3), ((1, 200, 2),)), ('labels', 'mlx.core.int32', (1, 3), ((1, -100, 2),))), (('attention_mask', 'mlx.core.int32', (1, 3), ((1, 1, 1),)), ('input_ids', 'mlx.core.int32', (1, 3), ((2, 200, 2),)), ('labels', 'mlx.core.int32', (1, 3), ((2, -100, 2),))), (('attention_mask', 'mlx.core.int32', (1, 3), ((1, 1, 1),)), ('input_ids', 'mlx.core.int32', (1, 3), ((3, 200, 2),)), ('labels', 'mlx.core.int32', (1, 3), ((3, -100, 2),))), (('attention_mask', 'mlx.core.int32', (1, 3), ((1, 1, 1),)), ('input_ids', 'mlx.core.int32', (1, 3), ((4, 200, 2),)), ('labels', 'mlx.core.int32', (1, 3), ((4, -100, 2),)))),
        "multi_modality_expansion": ((('attention_mask', 'mlx.core.int32', (1, 5), ((1, 1, 1, 1, 1),)), ('input_ids', 'mlx.core.int32', (1, 5), ((0, 250, 250, 250, 2),)), ('labels', 'mlx.core.int64', (1, 5), ((0, -100, -100, -100, 2),)), ('pixel_values', 'mlx.core.float32', (1, 2), ((0.5, 0.5),))), (('attention_mask', 'mlx.core.int32', (1, 5), ((1, 1, 1, 1, 1),)), ('input_ids', 'mlx.core.int32', (1, 5), ((1, 250, 250, 250, 2),)), ('labels', 'mlx.core.int64', (1, 5), ((1, -100, -100, -100, 2),)), ('pixel_values', 'mlx.core.float32', (1, 2), ((0.5, 0.5),)))),
    }
    cfg = {"image_size": 16, "image_token_id": 200}
    ds5 = [{"text": str(i)} for i in range(5)]
    cases = {
        "default_epoch_replay": (dict(dataset=ds5, batch_size=1, max_seq_length=8), _ContentProcessor(), cfg),
        "multi_modality_expansion": (dict(dataset=[{"text": str(i)} for i in range(2)], batch_size=1, max_seq_length=16, dataset_order="sequential"), _MultiModalityStyleProcessor(), {"image_size": 16, "image_token_id": 200, "image_token_index": 250, "num_image_tokens": 3, "model_type": "multi_modality"}),
    }
    assert sorted(cases) == sorted(GOLDENS)
    for name, (kwargs, processor, config) in cases.items():
        kwargs = dict(kwargs)
        dataset = kwargs.pop("dataset")
        plan = _create_vlm_batch_plan(
            dataset=dataset, processor=processor, config=config, **kwargs,
        )
        assert plan.visit_policy == "identity", name
        assert [plan.batch_index_for_visit(v) for v in range(2 * len(plan))] \
            == [v % len(plan) for v in range(2 * len(plan))], name
        assert _digest_vlm_batches(plan.materialize_all()) == GOLDENS[name], name


def test_checker_reaches_collective_without_materialization_on_fake_rank(monkeypatch):
    _skip_if_mlx_core_was_replaced()
    import mlx.core as mx_core
    from unsloth_zoo.mlx.trainer import _check_vlm_all_masked
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    processor = _CountingProcessor()
    plan = _create_vlm_batch_plan(
        dataset=[{"text": str(i)} for i in range(5)],
        processor=processor,
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
        comm_group=_FakeWorld(1),
        distributed_pad_mode="empty",
    )
    assert plan.supervision_counts(100) == (1, 2)  # pad slot counts bad

    def poisoned(self, *_a, **_k):
        raise AssertionError("checker must not invoke the processor")

    # Special methods resolve on the type: poison the class, not the instance.
    monkeypatch.setattr(_CountingProcessor, "__call__", poisoned)
    calls_before_check = processor.calls
    collective_calls = []
    real_all_sum = mx_core.distributed.all_sum

    def spy_all_sum(value, **kwargs):
        collective_calls.append(value.tolist())
        return value

    monkeypatch.setattr(mx_core.distributed, "all_sum", spy_all_sum)
    try:
        _check_vlm_all_masked(
            plan, max_check=100, comm_group=_FakeWorld(1), world_size=2,
        )
    finally:
        monkeypatch.setattr(mx_core.distributed, "all_sum", real_all_sum)
    assert collective_calls == [[1, 2]]
    assert processor.calls == calls_before_check




def test_vlm_family_invariant_against_live_mx_compile_traces():
    _skip_if_mlx_core_was_replaced()
    import collections

    from unsloth_zoo.mlx.utils import (
        _vlm_batch_family as family,
        _vlm_family_is_plannable as plannable,
    )

    ids = mx.zeros((2, 3), dtype=mx.int32)
    Point = collections.namedtuple("Point", "a b")

    class _LyingList(list):
        def __iter__(self):
            return iter([])

    cases = [
        ("merge", {"flag": True, "x": ids}, {"flag": 1, "x": ids}),
        ("merge", {"x": ids, "t": _LyingList([1])}, {"x": ids, "t": [1]}),
        ("split", {"x": ids, "y": 1}, {"y": 1, "x": ids}),
        # Traces differ only on mlx >= 0.33 (ml-explore/mlx#5113).
        ("kind", {"x": [ids, 1]}, {"x": (ids, 1)}),
        ("split", {"x": mx.zeros((2, 4), dtype=mx.int32)},
                  {"x": mx.zeros((2, 5), dtype=mx.int32)}),
        ("split", {"x": ids.astype(mx.int16)}, {"x": ids}),
        ("split", {"x": ids, "y": 0.0}, {"x": ids, "y": -0.0}),
        ("split", {"x": ids, "y": "a"}, {"x": ids, "y": "b"}),
        ("split", {"x": ids, b"a": 0}, {"x": ids, b"b": 0}),
        ("split", {"x": ids, (1, "k"): 0}, {"x": ids, (2, "k"): 0}),
        ("guard", {"x": ids, "t": Point(1, 2)}, {"x": ids, "t": Point(3, 4)}),
    ]
    for kind, left, right in cases:
        fam_left, fam_right = family(left), family(right)
        traces = []
        # The probe body ignores its input: mx.compile keys on the walk.
        compiled = mx.compile(lambda d: (traces.append(1), mx.ones(1))[1])
        compiled(left)
        compiled(right)
        same_key = len(traces) == 1
        if fam_left == fam_right and plannable(fam_left):
            assert same_key, (kind, left, right)
        if kind == "merge":
            assert same_key and fam_left == fam_right and plannable(fam_left)
        elif kind == "split":
            # Marking common constants unplannable would regress ordinary batches to eager.
            assert not same_key and fam_left != fam_right
            assert plannable(fam_left) and plannable(fam_right)
        elif kind == "kind":
            assert fam_left != fam_right
            assert plannable(fam_left) and plannable(fam_right)
        else:
            assert not plannable(fam_left) and not plannable(fam_right)
    rejected = [
        {"x": ids, "n": np.zeros((1,))},
        {"x": ids, "big": 2 ** 63},
        collections.UserDict({"x": ids}),
    ]
    for tree in rejected:
        assert not plannable(family(tree))
        with pytest.raises(Exception):
            mx.compile(lambda d: mx.ones(1))(tree)
    edge = {"x": ids, "lo": -(2 ** 63), "hi": 2 ** 63 - 1}
    assert plannable(family(edge))
    mx.compile(lambda d: mx.ones(1))(edge)
    assert family({"t": Point(1, 2)}) != family({"t": (1, 2)})


def test_per_row_audio_spans_stay_plannable():
    """Audio spans are one array per row: clip counts differ and stacking raises."""
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import (
        _to_mx_vlm_batch,
        _vlm_batch_family as family,
        _vlm_family_is_plannable as plannable,
    )

    cases = [
        ([np.zeros((0, 2), np.int32)] * 2, [[], []]),
        ([np.array([[1, 3]]), np.array([[1, 3], [4, 7]])],
         [[[1, 3]], [[1, 3], [4, 7]]]),
    ]
    for spans, expected in cases:
        batch = _to_mx_vlm_batch({
            "input_ids": np.zeros((2, 8), dtype=np.int32),
            "audio_bounds": spans,
        })
        # Check values: generic conversion stacks equal rows and keeps only the first of ragged ones.
        assert [np.asarray(row).tolist() for row in batch["audio_bounds"]] == expected
        assert plannable(family(batch))


def test_clips_of_different_lengths_keep_their_own_patch_positions():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import _to_mx_vlm_batch

    frames = (6, 4)
    batch = _to_mx_vlm_batch({
        "input_ids": np.zeros((2, 8), dtype=np.int32),
        "pixel_values_videos": [np.zeros((t, 5, 3), np.float32) for t in frames],
        "video_position_ids": [np.full((t, 5, 2), i, np.int32) for i, t in enumerate(frames)],
    })
    for key in ("pixel_values_videos", "video_position_ids"):
        assert [entry.shape[0] for entry in batch[key]] == list(frames), key
    assert [int(entry[0, 0, 0]) for entry in batch["video_position_ids"]] == [0, 1]


class _VarWidthProcessor(_CountingProcessor):

    def __call__(self, text, **kwargs):
        self.calls += 1
        width = 3 + max(int(item) % 3 for item in text)
        rows = [([int(item), 200] + [2] * width)[:width] for item in text]
        masks = [[1] * width for _ in rows]
        batch = {
            "input_ids": np.array(rows, dtype=np.int32),
            "attention_mask": np.array(masks, dtype=np.int32),
        }
        if width % 2:
            batch["row_flags"] = np.ones((len(rows), 1), dtype=np.int32)
        return batch


def test_vlm_plan_survey_is_lazy_idempotent_per_index_and_cache_free():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import (
        _create_vlm_batch_plan,
        _vlm_batch_family,
    )

    processor = _VarWidthProcessor()
    plan = _create_vlm_batch_plan(
        dataset=[{"text": str(i)} for i in range(6)],
        processor=processor,
        config={"image_size": 16, "image_token_id": 200},
        batch_size=2,
        max_seq_length=8,
    )
    assert processor.calls == 0
    with pytest.raises(RuntimeError, match="ensure_descriptors"):
        plan.batch_family(0)
    cached_batch = plan.materialize(0)
    assert processor.calls == 1 and plan._mru is not None
    descriptors = plan.ensure_descriptors()
    assert processor.calls == 1 + len(plan) == 4
    assert plan._mru is None
    assert plan.ensure_descriptors() is descriptors
    assert processor.calls == 4
    from unsloth_zoo.mlx.utils import _vlm_width_survey

    for index in range(len(plan)):
        rebuilt = plan._build_batch(index)
        width, axes, padable, _forbidden = _vlm_width_survey(rebuilt)
        assert padable and plan._padable[index]
        assert plan.batch_width(index) == width
        assert descriptors[index] == _vlm_batch_family(
            rebuilt, symbolic_axes=axes,
        )
    assert len(set(descriptors)) == 2
    assert plan.batch_family(1) == descriptors[1]
    assert len(descriptors) == 3
    assert plan._padable == (True, True, True)
    assert plan.materialize(0)["input_ids"].tolist() == (
        cached_batch["input_ids"].tolist()
    )


def test_vlm_plan_survey_does_not_consume_preprocessing_rng():
    _skip_if_mlx_core_was_replaced()
    import random as _random

    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    class _AugmentingProcessor(_VarWidthProcessor):
        """Shapes must not depend on call order; only pixel content is random."""

        def __call__(self, text, **kwargs):
            batch = super().__call__(text, **kwargs)
            batch["pixel_values"] = np.stack([
                np.random.randint(0, 255, size=(4,)) for _ in text
            ]).astype(np.float32)
            return batch

    def _stream(survey):
        np.random.seed(4321)
        _random.seed(4321)
        plan = _create_vlm_batch_plan(
            dataset=[{"text": str(i)} for i in range(6)],
            processor=_AugmentingProcessor(),
            config={"image_size": 16, "image_token_id": 200},
            batch_size=2,
            max_seq_length=8,
        )
        if survey:
            plan.ensure_descriptors()
        return [
            plan.materialize(index)["pixel_values"].tolist()
            for index in range(len(plan))
        ], (np.random.randint(0, 1 << 30), _random.random())

    unsurveyed, unsurveyed_tail = _stream(False)
    surveyed, surveyed_tail = _stream(True)
    assert surveyed == unsurveyed
    assert surveyed_tail == unsurveyed_tail


def test_vlm_plan_survey_releases_each_batch_before_the_next_build(monkeypatch):
    _skip_if_mlx_core_was_replaced()
    import gc
    import weakref

    from unsloth_zoo.mlx.utils import FiniteVLMBatchPlan, _create_vlm_batch_plan

    plan = _create_vlm_batch_plan(
        dataset=[{"text": str(i)} for i in range(6)],
        processor=_ContentProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=2,
        max_seq_length=8,
    )

    live = []
    inner_build = FiniteVLMBatchPlan._build_batch

    def _array_leaves(node):
        if isinstance(node, mx.array):
            yield node
        elif isinstance(node, dict):
            for value in node.values():
                yield from _array_leaves(value)
        elif isinstance(node, (list, tuple)):
            for item in node:
                yield from _array_leaves(item)

    def tracked_build(self, index):
        gc.collect()
        assert [ref for ref in live if ref() is not None] == [], (
            "previous survey batch's tensors still alive at next build"
        )
        batch = inner_build(self, index)
        batch["nested"] = [{"probe": mx.zeros((2, 2), dtype=mx.int32)}]
        tracked = 0
        for leaf in _array_leaves(batch):
            live.append(weakref.ref(leaf))
            tracked += 1
        assert tracked >= 3
        return batch

    monkeypatch.setattr(FiniteVLMBatchPlan, "_build_batch", tracked_build)
    plan.ensure_descriptors()
    gc.collect()
    assert len(live) >= 2 * len(plan)
    assert all(ref() is None for ref in live)


def _open_fd_count():
    import os

    for probe in ("/proc/self/fd", "/dev/fd"):
        if os.path.isdir(probe):
            try:
                return len(os.listdir(probe))
            except OSError:
                pass
    return None


def test_vlm_plan_padding_free_admits_sparse_shapes_and_keeps_fallbacks_padded(monkeypatch):
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import FiniteVLMBatchPlan, _create_vlm_batch_plan

    def batch(lengths, width):
        mask = np.arange(width) < np.array(lengths)[:, None]
        return {"input_ids": mx.array(np.where(mask, 5, 0).astype(np.int32)),
                "attention_mask": mx.array(mask.astype(np.int32))}

    built = {0: batch((40, 5), 96), 1: batch((64, 60), 64), 2: batch((40, 5), 96)}
    plan = _create_vlm_batch_plan(dataset=[{"text": str(i)} for i in range(6)], processor=_ContentProcessor(),
                                  config={"image_size": 16, "image_token_id": 200}, batch_size=2, max_seq_length=8)
    monkeypatch.setattr(FiniteVLMBatchPlan, "_build_batch", lambda self, index, target_width=None: built[index])
    assert plan.configure_padding_free() == (1, 2) and set(plan._padding_free_capacities.values()) == {128}
    assert "_unsloth_padding_free_slots" in plan.prepare_cce_batch(0, built[0])
    assert plan.prepare_cce_batch(1, built[1]) is built[1]
    left = {k: v[:, ::-1] for k, v in built[2].items()}  # a left-padded build falls back and stays padded after
    assert plan.prepare_cce_batch(2, left) is left and plan.prepare_cce_batch(2, built[2]) is built[2]


def test_vlm_plan_does_not_pin_one_file_descriptor_per_row(tmp_path):
    """PIL.Image.open holds files open, and macOS's soft descriptor limit is 256."""
    Image = pytest.importorskip("PIL.Image")
    import gc

    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    n_rows = 64
    paths = []
    for i in range(n_rows):
        path = tmp_path / f"row{i}.png"
        Image.fromarray(np.full((8, 8, 3), i % 251, dtype=np.uint8)).save(path)
        paths.append(str(path))

    class _LazyImageRows:

        def __len__(self):
            return n_rows

        def __getitem__(self, index):
            return {
                "text": str(index % 7),
                "images": [Image.open(paths[index])],
            }

    gc.collect()
    before = _open_fd_count()
    if before is None:
        pytest.skip("no portable descriptor count on this platform")

    plan = _create_vlm_batch_plan(
        dataset=_LazyImageRows(),
        processor=_ContentProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=2,
        max_seq_length=8,
    )
    gc.collect()
    growth = _open_fd_count() - before

    assert len(plan) == n_rows // 2
    assert growth <= 8, (
        f"the plan pinned {growth} descriptors for {n_rows} rows; a stored "
        f"row must not keep its image file open until materialization"
    )

    batch = plan[0]
    assert batch["input_ids"].shape[0] == 2


def test_vlm_family_drift_check_fails_hard_with_location():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    plan = _create_vlm_batch_plan(
        dataset=[{"text": str(i)} for i in range(6)],
        processor=_VarWidthProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=2,
        max_seq_length=8,
    )
    plan.ensure_descriptors()
    batch = plan.materialize(1)
    assert plan.check_family_drift(1, batch) is None
    with pytest.raises(RuntimeError, match=r"batch 1 drifted.*'extra'"):
        plan.check_family_drift(1, {**batch, "extra": 1})
    retyped = {**batch, "input_ids": batch["input_ids"].astype(mx.int16)}
    with pytest.raises(RuntimeError, match=r"'input_ids'.*int16"):
        plan.check_family_drift(1, retyped)
    # A consistent width change is not drift (symbolic text axis); narrowing one array is.
    narrowed = {**batch, "input_ids": batch["input_ids"][:, :-1]}
    with pytest.raises(RuntimeError, match=r"batch 1 drifted"):
        plan.check_family_drift(1, narrowed)
    uniformly_narrowed = {
        key: (
            value[:, :-1]
            if isinstance(value, mx.array)
            and value.ndim == 2
            and value.shape[1] == batch["input_ids"].shape[1]
            else value
        )
        for key, value in batch.items()
    }
    assert plan.check_family_drift(1, uniformly_narrowed) is None
    other_key = next(
        key for key, value in batch.items()
        if key != "input_ids" and isinstance(value, mx.array)
    )
    remasked = {**batch, other_key: batch[other_key].astype(mx.float16)}
    with pytest.raises(RuntimeError, match=rf"'{other_key}'.*float16"):
        plan.check_family_drift(1, remasked)
    reordered = dict(reversed(list(batch.items())))
    with pytest.raises(RuntimeError, match="drifted"):
        plan.check_family_drift(1, reordered)
    assert plan.batch_family(0) != plan.batch_family(1)
    with pytest.raises(RuntimeError, match="batch 0 drifted"):
        plan.check_family_drift(0, batch)


class _WidthOnlyProcessor(_CountingProcessor):
    """One family; widths 5 vs 40 stay distinct after event-width rounding."""

    def __call__(self, text, **kwargs):
        self.calls += 1
        width = 5 + 35 * (max(int(item) % 2 for item in text))
        rows = [([int(item), 200] + [2] * width)[:width] for item in text]
        return {
            "input_ids": np.array(rows, dtype=np.int32),
            "attention_mask": np.array(
                [[1] * width for _ in rows], dtype=np.int32,
            ),
        }


def _vlm_planner_fixtures(processor=None, rows=6):
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    return _create_vlm_batch_plan(
        dataset=[{"text": str(i)} for i in range(rows)],
        processor=processor or _WidthOnlyProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
    )


def test_vlm_should_raise_decision_aborts_inside_the_coordinated_block():
    _skip_if_mlx_core_was_replaced()
    from types import SimpleNamespace

    from unsloth_zoo.mlx.trainer import _plan_single_process_vlm_shapes

    plan = _vlm_planner_fixtures(rows=2)
    with pytest.raises(RuntimeError, match="compile cannot be enabled"):
        _plan_single_process_vlm_shapes(
            plan, None,
            args=SimpleNamespace(compile_max_variants=None,
                                 gradient_accumulation_steps=1),
            total_steps=2, distributed_world_size=2,
            compile_policy=SimpleNamespace(mode="strict"),
            compile_decision=SimpleNamespace(
                enabled=False, should_raise=True, arch="tiny",
                reason="unsupported architecture",
            ),
        )


def test_vlm_shape_planning_follows_the_resolved_override_mode():
    _skip_if_mlx_core_was_replaced()
    from types import SimpleNamespace

    from unsloth_zoo.mlx.compile import (
        MLXVLMCompilePolicy,
        get_compile_qualification,
        resolve_training_compile,
    )
    from unsloth_zoo.mlx.trainer import _plan_single_process_vlm_shapes

    arch = "qwen2_vl"
    qualification = get_compile_qualification(arch)
    if qualification is None or not qualification.training_compile:
        pytest.skip(f"{arch} is not training-compile qualified here")

    class _UnstableFamilyProcessor(_CountingProcessor):

        def __call__(self, text, **kwargs):
            batch = dict(super().__call__(text, **kwargs))
            batch[object()] = 1
            return batch

    plan = _vlm_planner_fixtures(processor=_UnstableFamilyProcessor(), rows=2)
    args = SimpleNamespace(
        compile_max_variants=None, gradient_accumulation_steps=1,
    )

    strict_override = MLXVLMCompilePolicy(
        mode="best_effort", arch_overrides=((arch, "strict"),),
    )
    decision = resolve_training_compile(arch, policy=strict_override)
    assert decision.enabled and decision.policy_mode == "strict"
    assert not decision.fallback_allowed and not decision.should_raise
    with pytest.raises(RuntimeError, match="not stable enough"):
        _plan_single_process_vlm_shapes(
            plan, None, args=args, total_steps=len(plan),
            distributed_world_size=1, compile_policy=strict_override,
            compile_decision=decision,
        )

    lenient_override = MLXVLMCompilePolicy(
        mode="strict", arch_overrides=((arch, "best_effort"),),
    )
    lenient_decision = resolve_training_compile(arch, policy=lenient_override)
    assert lenient_decision.enabled and lenient_decision.fallback_allowed
    _shape_plan, report, allowed, _frontier = _plan_single_process_vlm_shapes(
        plan, None, args=args, total_steps=len(plan),
        distributed_world_size=1, compile_policy=lenient_override,
        compile_decision=lenient_decision,
    )
    assert not allowed and report.reason == "vlm_unplannable_family"


class _TailUnplannableProcessor(_ContentProcessor):

    def __init__(self, poison_call):
        self.poison_call = poison_call
        self.calls = 0

    def __call__(self, text, **kwargs):
        batch = dict(super().__call__(text, **kwargs))
        self.calls += 1
        if self.calls == self.poison_call:
            batch[object()] = 1
        return batch


def test_vlm_admission_covers_only_the_batches_the_loop_visits():
    _skip_if_mlx_core_was_replaced()
    from types import SimpleNamespace

    from unsloth_zoo.mlx.trainer import _plan_single_process_vlm_shapes

    # Batches 8 and 9 are surveyed but never trained: 2 steps x 4 accumulation.
    args = SimpleNamespace(
        compile_max_variants=None, gradient_accumulation_steps=4,
    )

    def _plan(poison_call):
        return _plan_single_process_vlm_shapes(
            _vlm_planner_fixtures(
                processor=_TailUnplannableProcessor(poison_call), rows=10,
            ),
            None, args=args, total_steps=2, distributed_world_size=1,
            compile_policy=SimpleNamespace(mode="strict"),
            compile_decision=SimpleNamespace(enabled=True, policy_mode="strict"),
        )

    for poison_call in (9, 10):      # calls are 1-based: batches 8 and 9
        _shape_plan, report, allowed, _frontier = _plan(poison_call)
        assert allowed and report.reason != "vlm_unplannable_family"

    with pytest.raises(RuntimeError, match="cannot plan VLM batch 3"):
        _plan(4)


def test_vlm_automatic_planning_stays_exact_below_ceiling():
    _skip_if_mlx_core_was_replaced()
    from types import SimpleNamespace

    from unsloth_zoo.mlx.trainer import _plan_single_process_vlm_shapes

    class _SteppedWidthProcessor(_CountingProcessor):
        def __call__(self, text, **kwargs):  # 32-step widths: distinct signatures

            self.calls += 1
            width = 5 + 32 * max(int(item) for item in text)
            rows = [([int(item), 200] + [2] * width)[:width] for item in text]
            return {"input_ids": np.array(rows, dtype=np.int32),
                    "attention_mask": np.array(
                        [[1] * width for _ in rows], dtype=np.int32)}

    plan = _vlm_planner_fixtures(processor=_SteppedWidthProcessor(), rows=40)
    _shape_plan, report, allowed, _frontier = _plan_single_process_vlm_shapes(
        plan, None,
        args=SimpleNamespace(compile_max_variants=None,
                             gradient_accumulation_steps=1),
        total_steps=len(plan), distributed_world_size=1,
        compile_policy=SimpleNamespace(mode="strict"),
        compile_decision=SimpleNamespace(enabled=True),
    )
    assert allowed and report.action == "exact"
    assert report.raw_signatures == report.planned_signatures == 40
    assert (report.cap_selection, report.budget_satisfied) == ("exact", True)
    assert (report.padding_work_fraction, report.max_width_stretch) == (0.0, 1.0)


class _ProcessorNativeLimitProcessor:

    def __init__(self, native_width=12):
        self.tokenizer = _TinyTokenizer()
        self.image_processor = object()
        self.native_width = native_width
        self.seen_max_length = []

    def __call__(self, text, **kwargs):
        self.seen_max_length.append(kwargs.get("max_length", "<absent>"))
        width = self.native_width
        if kwargs.get("max_length") is not None:
            width = min(width, int(kwargs["max_length"]))
        rows = [([int(item), 200] + [7] * width)[:width] for item in text]
        masks = [[1] * width for _ in rows]
        return {
            "input_ids": np.array(rows, dtype=np.int32),
            "attention_mask": np.array(masks, dtype=np.int32),
        }


def test_vlm_batches_keep_unbounded_max_seq_length_as_none():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan, create_vlm_batches

    processor = _ProcessorNativeLimitProcessor(native_width=12)
    batches = create_vlm_batches(
        dataset=[{"text": str(i)} for i in range(4)],
        processor=processor,
        config={"image_size": 16, "image_token_id": 200},
        batch_size=2,
        max_seq_length=None,
        dataset_order="sequential",
    )

    assert set(processor.seen_max_length) == {"<absent>"}
    assert len(batches) == 2
    assert all(batch["input_ids"].shape == (2, 12) for batch in batches)

    plan = _create_vlm_batch_plan(
        dataset=[{"text": str(i)} for i in range(4)],
        processor=_ProcessorNativeLimitProcessor(native_width=12),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=2,
        max_seq_length=None,
        dataset_order="sequential",
    )
    assert plan.max_seq_length is None

    capped_processor = _ProcessorNativeLimitProcessor(native_width=12)
    capped = create_vlm_batches(
        dataset=[{"text": str(i)} for i in range(4)],
        processor=capped_processor,
        config={"image_size": 16, "image_token_id": 200},
        batch_size=2,
        max_seq_length=5,
        dataset_order="sequential",
    )
    assert set(capped_processor.seen_max_length) == {5}
    assert all(batch["input_ids"].shape == (2, 5) for batch in capped)


def test_vlm_plan_refreshes_visit_dependent_formatting_per_occurrence():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    visits = {}

    def formatting_func(item):
        row = int(item["row"])
        visit = visits.get(row, 0)
        visits[row] = visit + 1
        return {"text": str(10 * visit + row)}

    plan = _create_vlm_batch_plan(
        dataset=[{"row": i} for i in range(3)],
        processor=_ContentProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
        num_batches=6,
        dataset_order="sequential",
        formatting_func=formatting_func,
    )

    assert visits == {0: 2, 1: 2, 2: 2}
    heads = [int(plan[i]["input_ids"][0, 0].item()) for i in range(len(plan))]
    assert heads == [0, 1, 2, 10, 11, 12]

    plan.materialize_all()
    plan.ensure_descriptors()
    assert visits == {0: 2, 1: 2, 2: 2}
    assert [int(plan[i]["input_ids"][0, 0].item()) for i in range(len(plan))] == heads


class _RandomAugmentingProcessor(_ContentProcessor):

    def __init__(self, log=None):
        self.log = log

    def __call__(self, text, **_kwargs):
        import random

        draw = random.random()
        stamp = 300 + int(draw * 1e9) % 997
        rows = [[int(item), 200, stamp, 2] for item in text]
        if self.log is not None:
            self.log.append(([str(item) for item in text], draw))
        return {
            "input_ids": np.array(rows, dtype=np.int32),
            "attention_mask": np.array([[1] * 4 for _ in rows], dtype=np.int32),
        }


def _train_stochastic_vlm(monkeypatch, tmp_path, *, resume_step=0,
                          eval_dataset=None, grad_accum=1, max_steps=4,
                          seed=3407, processor_log=None, unread=False):
    import os
    import random
    import mlx.nn as nn
    from mlx.utils import tree_map
    import unsloth_zoo.mlx.trainer as trainer_mod
    import unsloth_zoo.mlx.utils as utils_mod
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    consumed = []

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(4096, 4)
            self._config = {"image_size": 16, "image_token_id": 200,
                            "model_type": "tinyvlm"}
            self._hf_repo = None

        def __call__(self, input_ids, **_kwargs):
            return self.embed(input_ids)

        def train(self, mode=True):
            return self

        def load_weights(self, *_args, **_kwargs):
            return None

    processor = _RandomAugmentingProcessor(log=processor_log)
    output_dir = str(tmp_path)
    trainer = MLXTrainer(
        model=Model(),
        tokenizer=processor,
        train_dataset=[{"text": str(i)} for i in range(8)],
        eval_dataset=eval_dataset,
        args=MLXTrainingConfig(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=grad_accum,
            max_steps=max_steps,
            max_seq_length=16,
            seed=seed,
            output_dir=output_dir,
            report_to="none",
            logging_steps=10 ** 6,
            save_steps=0,
            use_cce=False,
            compile=False,
            gradient_checkpointing=False,
            cast_norm_output_to_input_dtype=False,
            max_grad_norm=0.0,
            max_grad_leaf_norm=0.0,
            disable_memory_limits=True,
            # Large eval_steps keeps evaluation from firing inside the loop.
            eval_steps=(10 ** 6 if eval_dataset is not None else 0),
        ),
        processor=processor,
    )
    trainer._is_vlm = True
    if unread:
        trainer.model.vision_tower = nn.Linear(4, 4).freeze()
        trainer.model._unsloth_unread_modules = frozenset({"vision_tower"})

    def fake_value_and_grad(model, loss_fn):
        params = model.trainable_parameters()

        def wrapped(*args):
            training.append(True)
            try:
                return loss_fn(*args), tree_map(mx.zeros_like, params)
            finally:
                training.pop()

        return wrapped

    training = []  # a training step's loss, not an evaluation's
    monkeypatch.setattr(trainer_mod, "make_vlm_baseline_loss_fn", lambda *_a, **_k: lambda _model, batch_data, *_rest: (
        training and consumed.append(batch_data["input_ids"].tolist())) or (mx.array(1.0), mx.array(4)))
    monkeypatch.setattr(nn, "value_and_grad", fake_value_and_grad)
    monkeypatch.setattr(trainer_mod.nn, "value_and_grad", fake_value_and_grad)

    class _Optimizer:
        def __init__(self):
            self.learning_rate = mx.array(1e-4)
            self.state = {}

        def update(self, *_args, **_kwargs):
            return None

    trainer._build_optimizer = lambda _total_steps: _Optimizer()
    trainer.save_model = lambda *_args, **_kwargs: None
    trainer._install_neftune = lambda *_args, **_kwargs: None

    checkpoint = None
    if resume_step:
        checkpoint = os.path.join(output_dir, f"checkpoint-{resume_step}")
        os.makedirs(checkpoint, exist_ok=True)
        # The trainer refuses a checkpoint missing resume state, even with loaders stubbed.
        mx.save_safetensors(
            os.path.join(checkpoint, "adapters.safetensors"),
            {"placeholder": mx.zeros((1,))},
        )
        mx.save_safetensors(
            os.path.join(checkpoint, "optimizer_state.safetensors"),
            {"placeholder": mx.zeros((1,))},
        )
        with open(os.path.join(checkpoint, "trainer_state.json"), "w") as f:
            json.dump({"global_step": resume_step}, f)
        monkeypatch.setattr(
            trainer_mod, "load_optimizer_state", lambda *a, **k: None,
        )
        monkeypatch.setattr(
            trainer_mod, "load_trainer_state",
            lambda *a, **k: {"global_step": resume_step,
                             "train_loss_history": []},
        )

    # Warm lazy imports first, since some draw from the global RNG when loaded.
    utils_mod.create_vlm_batches(
        dataset=[{"text": "0"}, {"text": "1"}],
        processor=_RandomAugmentingProcessor(),
        config=trainer.model._config,
        batch_size=2,
        max_seq_length=16,
        dataset_order="sequential",
    )

    random.seed(seed)
    trainer.train(resume_from_checkpoint=checkpoint)
    return consumed


@pytest.mark.parametrize("unread", [False, True])
def test_vlm_resume_replays_the_skipped_preprocessing_stream(
    monkeypatch, tmp_path, unread,
):
    _skip_if_mlx_core_was_replaced()

    full = _train_stochastic_vlm(
        monkeypatch, tmp_path / "full", grad_accum=2, max_steps=4,
    )
    resumed = _train_stochastic_vlm(
        monkeypatch, tmp_path / "resumed", grad_accum=2, max_steps=4,
        resume_step=2, unread=unread,
    )

    assert len(full) == 8 and len(resumed) == 4
    assert resumed == full[4:]


def _count_this_file_as_library_code(monkeypatch):
    import unsloth_zoo.mlx.utils as utils_mod

    for name in ("_VLM_LIBRARY_PACKAGES", "_VLM_DECORATOR_PACKAGES"):
        packages = getattr(utils_mod, name, frozenset())
        monkeypatch.setattr(utils_mod, name, packages | {__name__.partition(".")[0]}, raising=False)


def _user_function(wrapped=lambda *args, **_kwargs: args[0]):
    def user(*args, **kwargs):
        return wrapped(*args, **kwargs)

    user = types.FunctionType(user.__code__, {"__name__": "my_project"}, "user", None, user.__closure__)
    return functools.wraps(wrapped)(user)


def _skipped_visits_case(monkeypatch, kind, surveyed=True):
    import random
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    calls = []

    class Processor(_RandomAugmentingProcessor if kind == "draws" else _ContentProcessor):
        def __call__(self, text, **kwargs):
            calls.append(list(text))
            if kind == "seeds itself":
                np.random.seed(len(calls) % 4)
            return super().__call__(text, **kwargs)

    _count_this_file_as_library_code(monkeypatch)
    Processor.tokenizer = _TinyTokenizer()
    Processor.image_processor = None
    processor = Processor()
    if kind == "custom":
        Processor.__module__ = "transformers_modules.my_model.processing"
    elif kind == "patched part":
        processor.tokenizer.pad = _user_function()
    elif kind == "patched class":
        Processor.__call__ = _user_function(Processor.__call__)
    elif kind == "patched with an object":
        processor.tokenizer.pad = type("Pad", (), {"__module__": "my_project", "__call__": lambda self: None})()
    elif kind == "own generator":
        processor.tokenizer.pad = np.random.RandomState(0).permutation
    random.seed(7)
    np.random.seed(0)
    plan = _create_vlm_batch_plan(
        dataset=[{"text": str(i)} for i in range(4)],
        processor=processor,
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
        dataset_order="sequential",
        image_size=_user_function() if kind == "own resize" else None,
    )
    if surveyed:
        plan.ensure_descriptors()
    del calls[:]
    plan.advance_preprocessing(2)
    replayed = len(calls)
    return replayed, [plan.materialize(i)["input_ids"].tolist() for i in (2, 3)]


def test_vlm_resume_does_not_rebuild_trained_batches_when_the_survey_drew_nothing(monkeypatch):
    _skip_if_mlx_core_was_replaced()

    replayed, batches = _skipped_visits_case(monkeypatch, "draws nothing")
    assert replayed == 0
    assert batches == _skipped_visits_case(monkeypatch, "draws nothing", surveyed=False)[1]


@pytest.mark.parametrize("kind, surveyed", [
    ("draws", True), ("seeds itself", True), ("draws nothing", False), ("custom", True), ("patched part", True),
    ("patched class", True), ("patched with an object", True), ("own generator", True), ("own resize", True),
])
def test_vlm_resume_still_replays_what_may_have_drawn(monkeypatch, kind, surveyed):
    _skip_if_mlx_core_was_replaced()

    replayed, batches = _skipped_visits_case(monkeypatch, kind, surveyed)
    assert replayed == 2
    if kind == "draws":
        assert batches == _skipped_visits_case(monkeypatch, kind, False)[1]


@pytest.mark.parametrize("library", [True, False])
@pytest.mark.parametrize("masked", [True, False])
def test_vlm_survey_and_label_filter_skip_the_slow_resize_with_the_same_result(monkeypatch, library, masked):
    _skip_if_mlx_core_was_replaced()
    from PIL import Image
    import unsloth_zoo.mlx.utils as utils_mod

    seen = []

    class Processor(_ContentProcessor):
        def __call__(self, text, images=None, **_kwargs):
            pictures = [row[0] if isinstance(row, (list, tuple)) else row for row in images]
            seen.append([(p.mode, p.size, p.tobytes()) for p in pictures])
            rows = [[int(t), *[200] * (p.width // 8), int(t) + 1] for t, p in zip(text, pictures)]
            width = max(map(len, rows))
            return {
                "input_ids": np.array([r + [2] * (width - len(r)) for r in rows], dtype=np.int32),
                "attention_mask": np.array([[1] * len(r) + [0] * (width - len(r)) for r in rows], dtype=np.int32),
            }

    def mask_fn(batch):
        return {"labels": [[-100] * len(r) if r[0] == 13 else list(r) for r in batch["input_ids"]]}

    if library:
        _count_this_file_as_library_code(monkeypatch)
        Processor.image_processor = None
    noise = np.random.RandomState(0)
    pictures = [Image.fromarray(noise.randint(0, 255, (h, w, 3), dtype=np.uint8))
                for w, h in ((64, 32), (32, 64), (100, 7), (9, 16))]
    pictures.append(pictures[0].convert("P"))
    pictures.append(pictures[0].convert("RGBA"))
    dataset = [{"text": str(10 + i), "images": [p]} for i, p in enumerate(pictures)]

    def run(real_pixels):
        if real_pixels:
            monkeypatch.setattr(utils_mod, "_vlm_sizes_only", lambda *a: contextlib.nullcontext(), raising=False)
        del seen[:]
        plan = utils_mod._create_vlm_batch_plan(
            dataset, Processor(), {"image_token_id": 200}, 2, 64, image_size=16,
            response_mask_fn=mask_fn if masked else None, dataset_order="sequential",
        )
        plan.ensure_descriptors()
        before_training = list(seen)
        del seen[:]
        batches = [{k: v.tolist() for k, v in plan.materialize(i).items()} for i in range(len(plan))]
        facts = (plan.schedule, plan._descriptors, plan._widths, plan._real_tokens, plan._padable, plan._forbidden,
                 [row.checker_good for row in plan.rows])
        return before_training, list(seen), batches, facts

    fast, slow = run(False), run(True)
    assert fast[1:] == slow[1:]
    assert len(fast[2]) == 3
    sizes = [[[(mode, size) for mode, size, _ in call] for call in arm[0]] for arm in (fast, slow)]
    assert sizes[0] == sizes[1]
    assert (fast[0] == slow[0]) is (not library)


def test_vlm_eval_batches_leave_the_training_preprocessing_stream_alone(
    monkeypatch, tmp_path,
):
    _skip_if_mlx_core_was_replaced()

    without_eval = _train_stochastic_vlm(
        monkeypatch, tmp_path / "plain", max_steps=4,
    )
    with_eval = _train_stochastic_vlm(
        monkeypatch, tmp_path / "with_eval", max_steps=4,
        eval_dataset=[{"text": str(100 + i)} for i in range(4)],
    )

    assert len(without_eval) == 4
    assert with_eval == without_eval


def test_vlm_eval_splits_each_draw_their_own_augmentation_stretch(
    monkeypatch, tmp_path,
):
    """Preserve RNG once around all eval splits; restoring per split replays identical draws."""
    _skip_if_mlx_core_was_replaced()

    without_eval = _train_stochastic_vlm(
        monkeypatch, tmp_path / "plain", max_steps=4,
    )
    calls = []
    with_splits = _train_stochastic_vlm(
        monkeypatch, tmp_path / "splits", max_steps=4,
        eval_dataset={
            "alpha": [{"text": str(100 + i)} for i in range(4)],
            "beta": [{"text": str(200 + i)} for i in range(4)],
            "gamma": [{"text": str(300 + i)} for i in range(4)],
        },
        processor_log=calls,
    )

    assert len(without_eval) == 4
    assert with_splits == without_eval

    per_split = {}
    for rows, draw in calls:
        head = int(rows[0])
        if head >= 100:
            per_split.setdefault(head // 100, []).append(draw)
    assert sorted(per_split) == [1, 2, 3]
    assert [len(draws) for draws in per_split.values()] == [2, 2, 2]

    eval_draws = [draw for draws in per_split.values() for draw in draws]
    assert len(set(eval_draws)) == len(eval_draws)


def test_vlm_plan_pins_each_visit_against_an_in_place_formatting_func():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    dataset = [{"text": str(i)} for i in range(3)]

    def formatting_func(item):
        item["text"] = str(int(item["text"]) + 10)
        return item

    plan = _create_vlm_batch_plan(
        dataset=dataset,
        processor=_ContentProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
        num_batches=6,
        dataset_order="sequential",
        formatting_func=formatting_func,
    )

    heads = [int(plan[i]["input_ids"][0, 0].item()) for i in range(len(plan))]
    assert heads == [10, 11, 12, 20, 21, 22]


def test_vlm_plan_reads_scheduled_rows_only_once_per_occurrence():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    seen = []

    def formatting_func(item):
        seen.append(int(item["row"]))
        return {"text": str(item["row"])}

    plan = _create_vlm_batch_plan(
        dataset=[{"row": i} for i in range(6)],
        processor=_ContentProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
        num_batches=4,
        dataset_order="sequential",
        formatting_func=formatting_func,
    )
    assert seen == [0, 1, 2, 3]
    assert len(plan.rows) == 4

    reads = []

    class _ReadCountingDataset:
        def __len__(self):
            return 4

        def __getitem__(self, index):
            reads.append(int(index))
            return {"text": str(index)}

    plain = _create_vlm_batch_plan(
        dataset=_ReadCountingDataset(),
        processor=_ContentProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
        num_batches=6,
        dataset_order="sequential",
    )
    assert reads == [0, 1, 2, 3, 0, 1]
    assert (len(plain), len(plain.rows)) == (6, 6)
    plain.materialize_all()
    assert reads == [0, 1, 2, 3, 0, 1]


def test_vlm_plan_resamples_a_visit_dependent_dataset_per_occurrence():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    class _AugmentingDataset:
        def __init__(self, size):
            self.size = size
            self.visits = [0] * size

        def __len__(self):
            return self.size

        def __getitem__(self, index):
            visit = self.visits[index]
            self.visits[index] += 1
            return {"text": str(10 * index + visit)}

    dataset = _AugmentingDataset(3)
    plan = _create_vlm_batch_plan(
        dataset=dataset,
        processor=_ContentProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
        num_batches=6,
        dataset_order="sequential",
    )

    assert dataset.visits == [2, 2, 2]
    heads = [int(plan[i]["input_ids"][0, 0].item()) for i in range(len(plan))]
    assert heads == [0, 10, 20, 1, 11, 21]

    plan.materialize_all()
    assert dataset.visits == [2, 2, 2]
    assert [int(plan[i]["input_ids"][0, 0].item()) for i in range(len(plan))] == heads


def test_vlm_plan_keeps_one_copy_of_a_picture_that_reads_the_same_every_epoch():
    _skip_if_mlx_core_was_replaced()
    from PIL import Image
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    class _DecodingDataset:
        """Like a datasets.Dataset: a new picture object per read; row 1 is a random crop."""

        def __init__(self):
            self.reads = 0

        def __len__(self):
            return 3

        def __getitem__(self, index):
            self.reads += 1
            tone = self.reads if index == 1 else index
            return {"text": str(index), "meta": [{"image": Image.new("RGB", (8, 8), (tone, 0, 0))}],
                    "array": np.full((2, 2), index)}

    dataset = _DecodingDataset()
    plan = _create_vlm_batch_plan(
        dataset=dataset,
        processor=_ContentProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
        num_batches=9,
        dataset_order="sequential",
    )
    assert dataset.reads == len(plan.rows) == 9
    for index, copies in ((0, 1), (1, 3), (2, 1)):
        assert len({id(row.item["meta"][0]["image"]) for row in plan.rows[index::3]}) == copies
    assert [row.item["meta"][0]["image"].getpixel((0, 0))[0] for row in plan.rows] == [0, 2, 2, 0, 5, 2, 0, 8, 2]

    from unsloth_zoo.mlx.utils import _same_vlm_value

    turned = Image.new("RGB", (8, 8))
    turned.info["exif"] = b"turned"
    edited = Image.new("RGB", (8, 8))
    edited.getexif()[0x0112] = 6
    clear, solid = Image.new("P", (8, 8)), Image.new("P", (8, 8))
    clear.putpalette(bytes([9, 9, 9, 0]), "RGBA")
    solid.putpalette(bytes([9, 9, 9, 255]), "RGBA")
    tall = Image.new("RGB", (1024, 600))
    tall_edit = tall.copy()
    tall_edit.putpixel((1023, 599), (0, 0, 1))
    assert _same_vlm_value(tall, tall.copy())
    assert _same_vlm_value(clear, clear.copy()) and _same_vlm_value(float("nan"), float("nan"))
    for a, b in ((turned, Image.new("RGB", (8, 8))), (Image.new("L", (8, 8)), Image.new("P", (8, 8))),
                 (edited, Image.new("RGB", (8, 8))), (clear, solid), (tall, tall_edit), (0.0, -0.0),
                 (1, True), (np.zeros(2), np.zeros(2, np.float32)), ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
                 (object(), object()), ([1], [1, 2]), ("a", "b")):
        assert not _same_vlm_value(a, b)


def test_vlm_plan_pins_each_visit_against_a_nested_in_place_formatting_func():
    """Pinning must reference row payloads, not copy them."""
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    payload = object()
    dataset = [
        {"holder": {"text": str(i)}, "media": [payload]} for i in range(3)
    ]

    def formatting_func(item):
        item["holder"]["text"] = str(int(item["holder"]["text"]) + 10)
        return {
            "text": item["holder"]["text"],
            "holder": item["holder"],
            "media": item["media"],
        }

    plan = _create_vlm_batch_plan(
        dataset=dataset,
        processor=_ContentProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
        num_batches=6,
        dataset_order="sequential",
        formatting_func=formatting_func,
    )

    assert [row.item["holder"]["text"] for row in plan.rows] == [
        "10", "11", "12", "20", "21", "22",
    ]
    heads = [int(plan[i]["input_ids"][0, 0].item()) for i in range(len(plan))]
    assert heads == [10, 11, 12, 20, 21, 22]
    assert all(row.item["media"][0] is payload for row in plan.rows)


class _AugProcessor:

    def __init__(self):
        self.calls = 0
        self.tokenizer = type("T", (), {"pad_token_id": 7})()

    def __call__(self, text, **kwargs):
        self.calls += 1
        width = 4 if max(int(t) for t in text) < 2 else 40
        rows = [([int(t), 200] + [3] * width)[:width] for t in text]
        return {
            "input_ids": np.array(rows, dtype=np.int32),
            "attention_mask": np.ones((len(rows), width), dtype=np.int32),
            "labels": np.array(rows, dtype=np.int32),
            # Extent 6 never equals a text width, so batches stay padable.
            "pixel_values": np.stack([
                np.random.randint(0, 255, size=(6,)) for _ in text
            ]).astype(np.float32),
        }


def _make_plan():
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    np.random.seed(4321)
    return _create_vlm_batch_plan(
        dataset=[{"text": str(i)} for i in range(6)],
        processor=_AugProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=2,
        max_seq_length=64,
    )


def _install(plan):
    from unsloth_zoo.mlx import shape_guard as SG

    plan.ensure_descriptors()
    widths = plan.planned_event_widths()
    counts = {}
    for i in range(len(plan)):
        key = (plan.batch_family(i), widths[i], "full_step", len(plan.schedule[i]))
        counts[key] = counts.get(key, 0) + 1
    events = tuple(
        SG.TextShapeEvent(
            family=f, width=w, phase=p, frequency=n, local_batch_size=b,
        )
        for (f, w, p, b), n in counts.items()
    )
    plan.set_shape_plan(
        SG.select_text_shape_padding_budget(
            SG.build_text_shape_frontier(
                events, compile_scope=SG.FULL_STEP_SCOPE,
            ),
            exact_signature_threshold=SG.AUTOMATIC_TEXT_COMPILE_CEILING,
        ),
        widths,
    )
    return widths


def _pixels(batch):
    return np.asarray(batch["pixel_values"]).tolist()


def test_vlm_plan_is_excluded_from_eager_fallback_refetch():
    """Only free, RNG-less rebuilds are refetched; the VLM plan would rerun the processor."""
    from unsloth_zoo.mlx import trainer as trainer_module
    from unsloth_zoo.mlx.utils import FiniteTextBatchPlan, FiniteVLMBatchPlan

    assert FiniteTextBatchPlan in trainer_module._FINITE_BATCH_PLAN_TYPES
    assert FiniteVLMBatchPlan in trainer_module._FINITE_BATCH_PLAN_TYPES
    refetchable = getattr(
        trainer_module,
        "_EAGER_REFETCHABLE_PLAN_TYPES",
        trainer_module._FINITE_BATCH_PLAN_TYPES,
    )
    assert FiniteTextBatchPlan in refetchable
    assert FiniteVLMBatchPlan not in refetchable


def test_vlm_fallback_refetch_would_shift_the_augmentation_stream():
    plan = _make_plan()
    eager = [_pixels(plan[i]) for i in range(len(plan))]
    eager_tail = int(np.random.randint(0, 1 << 30))

    plan = _install_and_get()
    calls_before = plan._processor.calls
    plan.materialize(0, phase="full_step")
    refetched = [_pixels(plan[0])]
    refetched += [_pixels(plan[i]) for i in range(1, len(plan))]
    refetch_tail = int(np.random.randint(0, 1 << 30))
    assert plan._processor.calls - calls_before == len(plan) + 1, (
        "the refetch is an extra processor call"
    )
    assert sum(a != b for a, b in zip(refetched, eager)) == len(eager), (
        "every batch from the fallback batch onward diverges from an eager run"
    )
    assert refetch_tail != eager_tail

    plan = _install_and_get()
    calls_before = plan._processor.calls
    reused = [_pixels(plan.materialize(0, phase="full_step"))]
    reused += [_pixels(plan[i]) for i in range(1, len(plan))]
    reuse_tail = int(np.random.randint(0, 1 << 30))
    assert plan._processor.calls - calls_before == len(plan)
    assert reused == eager, "reuse keeps the compiled run bit-identical to eager"
    assert reuse_tail == eager_tail


def _install_and_get():
    plan = _make_plan()
    _install(plan)
    return plan


def test_reused_padded_vlm_batch_is_loss_equivalent():
    plan = _make_plan()
    widths = _install(plan)
    raw = [plan.batch_width(i) for i in range(len(plan))]
    assert widths != tuple(raw), "fixture must actually exercise padding"

    def masked_ce(batch):
        ids, lab = batch["input_ids"], batch["labels"]
        base = mx.arange(256, dtype=mx.float32).reshape(1, 1, 256)
        logits = ids.astype(mx.float32)[..., None] * 0.01 + base * 0.001
        mask = lab != -100
        safe = mx.where(mask, lab, mx.zeros_like(lab))
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        picked = mx.take_along_axis(lp, safe[..., None], axis=-1)[..., 0]
        total = mx.sum(mx.where(mask, -picked, mx.zeros_like(picked)))
        return float(total.item()), int(mx.sum(mask).item())

    for index in range(len(plan)):
        padded = plan.materialize(index, phase="full_step")
        plan._mru = None
        unpadded = plan[index]
        assert masked_ce(padded) == masked_ce(unpadded), (
            f"batch {index}: planned padding changed the masked loss"
        )

class _NoPadTokenizer:
    pad_token_id = None
    eos_token_id = 2
    unk_token_id = -1
    image_token_id = 200

    def encode(self, text):
        return [int(part) for part in str(text).split()]

    def convert_tokens_to_ids(self, token):
        if isinstance(token, list):
            return [self.convert_tokens_to_ids(item) for item in token]
        return {"<image>": 200, "<|image_pad|>": 201}.get(token, self.unk_token_id)


class _UniformNoPadProcessor:

    image_processor = object()

    def __init__(self, width=32, narrowed=None):
        self.tokenizer = _NoPadTokenizer()
        self.width = width
        self.narrowed = narrowed
        self.training = False
        self.calls = 0

    def __call__(self, text, **kwargs):
        self.calls += 1
        width = self.narrowed if self.training else self.width
        rows = [([int(item), 200] + [2] * width)[:width] for item in text]
        return {
            "input_ids": np.array(rows, dtype=np.int32),
            "attention_mask": np.array(
                [[1] * width for _ in rows], dtype=np.int32,
            ),
        }


def _plan_for(processor, rows=6):
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    return _create_vlm_batch_plan(
        dataset=[{"text": str(i)} for i in range(rows)],
        processor=processor,
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=None,
    )


def _vlm_shape_plan(plan, mode, args=None):
    from types import SimpleNamespace

    from unsloth_zoo.mlx.trainer import _plan_single_process_vlm_shapes

    args = args or SimpleNamespace(
        compile_max_variants=None, gradient_accumulation_steps=1,
    )
    return _plan_single_process_vlm_shapes(
        plan, None, args=args, total_steps=len(plan),
        distributed_world_size=1,
        compile_policy=SimpleNamespace(mode=mode),
        compile_decision=SimpleNamespace(enabled=True, policy_mode=mode),
    )


class _WideningNoPadProcessor(_UniformNoPadProcessor):

    def __init__(self, widths=(40, 32, 32, 32, 32, 32)):
        super().__init__(width=widths[0])
        self.widths = widths
        self.row = 0

    def __call__(self, text, **kwargs):
        self.width = self.widths[self.row % len(self.widths)]
        self.row += 1
        return super().__call__(text, **kwargs)


def test_vlm_exact_plan_compiles_without_a_pad_token():
    """The built plan needs a pad id only if some admitted endpoint widens a batch."""
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.shape_guard import FULL_STEP_SCOPE, phase_for_microstep

    for mode in ("best_effort", "strict"):
        processor = _UniformNoPadProcessor()
        plan = _plan_for(processor)
        shape_plan, report, allowed, _frontier = _vlm_shape_plan(plan, mode)
        assert allowed, mode
        assert (report.action, report.reason) == ("exact", "schedule_within_cap")
        assert plan.pad_token_id is None
        raw = tuple(plan.batch_width(index) for index in range(len(plan)))
        endpoints = tuple(
            shape_plan.endpoint_for(plan.batch_family(index), width)
            for index, width in enumerate(plan.planned_event_widths())
        )
        assert endpoints == raw == (32,) * len(plan)
        batch = plan.materialize(0, phase=phase_for_microstep(
            FULL_STEP_SCOPE, 1, 0,
        ))
        assert batch["input_ids"].shape[1] == 32


def test_vlm_declined_only_plan_compiles_without_a_pad_token():
    """A sidecar sharing the text extent declines every batch, so no pad id is consulted."""
    _skip_if_mlx_core_was_replaced()

    class _DeclinedNoPadProcessor(_UniformNoPadProcessor):
        def __call__(self, text, **kwargs):
            batch = super().__call__(text, **kwargs)
            width = batch["input_ids"].shape[1]
            batch["pixel_values"] = np.zeros(
                (len(batch["input_ids"]), width), dtype=np.float32,
            )
            return batch

    processor = _DeclinedNoPadProcessor()
    plan = _plan_for(processor)
    _shape_plan, report, allowed, _frontier = _vlm_shape_plan(plan, "strict")
    assert allowed
    assert report.action == "exact"
    assert not any(plan._padable)


def test_vlm_widening_plan_still_requires_a_pad_token():
    _skip_if_mlx_core_was_replaced()

    processor = _WideningNoPadProcessor()
    plan = _plan_for(processor)
    _shape_plan, report, allowed, _frontier = _vlm_shape_plan(
        plan, "best_effort",
    )
    assert not allowed
    assert (report.action, report.reason) == ("eager", "vlm_pad_token_unavailable")
    raw = tuple(plan.batch_width(index) for index in range(len(plan)))
    planned = plan.planned_event_widths()
    assert raw == (40, 32, 32, 32, 32, 32)
    # Identical raw widths are bumped off a forbidden extent.
    assert planned == (40, 33, 33, 33, 33, 33)

    strict_plan = _plan_for(_WideningNoPadProcessor())
    with pytest.raises(RuntimeError, match="without a tokenizer pad id"):
        _vlm_shape_plan(strict_plan, "strict")


def test_vlm_planned_width_steps_above_the_surveyed_maximum_on_collision():
    """The forbidden-extent bump outranks the surveyed-maximum cap."""
    _skip_if_mlx_core_was_replaced()

    class _ForeignExtentProcessor(_UniformNoPadProcessor):
        # The last two sidecars match the widest text width, forbidding it for every batch.
        _ROWS = ((20, 6), (32, 6), (20, 6), (32, 6), (20, 32), (20, 32))

        def __init__(self):
            super().__init__(width=20)
            self.tokenizer.pad_token_id = 7
            self.row = 0

        def __call__(self, text, **kwargs):
            self.width, sidecar = self._ROWS[self.row % len(self._ROWS)]
            self.row += 1
            batch = super().__call__(text, **kwargs)
            batch["pixel_values"] = np.zeros(
                (len(batch["input_ids"]), sidecar), dtype=np.float32,
            )
            return batch

    plan = _plan_for(_ForeignExtentProcessor())
    plan.ensure_descriptors()
    raw = tuple(plan.batch_width(index) for index in range(len(plan)))
    surveyed_max = max(
        width for width, padable in zip(raw, plan._padable) if padable
    )
    planned = plan.planned_event_widths()

    assert raw == (20, 32, 20, 32, 20, 20)
    assert surveyed_max == 32
    assert planned == (33,) * len(plan)
    assert all(width > surveyed_max for width in planned)
    assert [
        int(
            plan.materialize(index, target_width=planned[index])
            ["input_ids"].shape[1]
        )
        for index in range(len(plan))
    ] == [33] * len(plan)


def test_vlm_plan_rejects_a_rebuild_that_leaves_its_frozen_endpoint():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.shape_guard import FULL_STEP_SCOPE, phase_for_microstep

    phase = phase_for_microstep(FULL_STEP_SCOPE, 1, 0)
    for pad_token_id, rebuilt, message in (
        (0, 36, "is below this batch's prepared width"),
        (None, 30, "pad id is required to pad"),
    ):
        processor = _UniformNoPadProcessor(width=32, narrowed=rebuilt)
        processor.tokenizer.pad_token_id = pad_token_id
        plan = _plan_for(processor)
        _shape_plan, _report, allowed, _frontier = _vlm_shape_plan(
            plan, "best_effort",
        )
        assert allowed
        processor.training = True
        plan._mru = None
        with pytest.raises(ValueError, match=message):
            plan.materialize(0, phase=phase)

    # A uniform narrowing is not family drift, so nothing earlier catches it.
    processor = _UniformNoPadProcessor(width=32, narrowed=30)
    plan = _plan_for(processor)
    plan.ensure_descriptors()
    processor.training = True
    assert plan.check_family_drift(0, plan._build_batch(0)) is None
def test_vlm_drift_error_names_the_survey_for_privately_owned_draw_state():
    """The survey preserves only process RNGs, so privately owned draw state drifts."""
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    class _PrivateCounterProcessor(_ContentProcessor):

        def __init__(self):
            self.calls = 0

        def __call__(self, text, **kwargs):
            batch = dict(super().__call__(text, **kwargs))
            self.calls += 1
            if self.calls % 5 == 0:
                batch["extra_mask"] = np.ones((len(text), 2), dtype=np.int32)
            return batch

    processor = _PrivateCounterProcessor()
    plan = _create_vlm_batch_plan(
        dataset=[{"text": str(i)} for i in range(4)],
        processor=processor,
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
    )
    plan.ensure_descriptors()
    assert processor.calls == 4

    rebuilt = plan._build_batch(0)
    assert processor.calls == 5 and "extra_mask" in rebuilt
    with pytest.raises(RuntimeError) as excinfo:
        plan.check_family_drift(0, rebuilt)
    message = str(excinfo.value)
    assert "shape survey" in message and "compile disabled" in message


def test_vlm_plan_releases_the_previous_batch_before_building_the_next(
    monkeypatch,
):
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import FiniteVLMBatchPlan, _create_vlm_batch_plan

    processor = _CountingProcessor()
    plan = _create_vlm_batch_plan(
        dataset=[{"text": str(i)} for i in range(4)],
        processor=processor,
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
        num_batches=4,
        dataset_order="sequential",
    )

    alive = {"now": 0, "peak": 0}

    class _Marker:
        def __init__(self):
            alive["now"] += 1
            alive["peak"] = max(alive["peak"], alive["now"])

        def __del__(self):
            alive["now"] -= 1

    class _TrackedBatch(dict):

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.marker = _Marker()

    live_at_build_start = []
    build_batch = FiniteVLMBatchPlan._build_batch

    def _tracked_build(self, index, target_width=None):
        live_at_build_start.append(alive["now"])
        return _TrackedBatch(
            build_batch(self, index, target_width=target_width)
        )

    monkeypatch.setattr(FiniteVLMBatchPlan, "_build_batch", _tracked_build)

    batch_data = None
    for index in range(len(plan)):
        batch_data = None      # what the training loop does before a fetch
        batch_data = plan.materialize(index)
    del batch_data

    assert live_at_build_start == [0, 0, 0, 0]
    assert alive["peak"] == 1

    calls_before = processor.calls
    again = plan.materialize(len(plan) - 1)
    assert processor.calls == calls_before
    del again



def _reused_buffer_vlm_datasets():
    from PIL import Image

    class _SameArray:
        def __init__(self): self.buffer = np.zeros((4, 4, 3), np.uint8)
        def __len__(self): return 4
        def __getitem__(self, index):
            self.buffer[:] = index + 1
            return {"text": str(index), "images": [self.buffer]}

    class _SharedMemoryView:
        def __init__(self): self.raw = bytearray(4 * 4 * 3)
        def __len__(self): return 4
        def __getitem__(self, index):
            self.raw[:] = bytes([index + 1]) * len(self.raw)
            return {
                "text": str(index),
                "images": [np.frombuffer(memoryview(self.raw), np.uint8).reshape(4, 4, 3)],
            }

    class _MutatedImage:
        def __init__(self): self.image = Image.new("RGB", (4, 4))
        def __len__(self): return 4
        def __getitem__(self, index):
            self.image.paste((index + 1,) * 3, (0, 0, 4, 4))
            return {"text": str(index), "images": [self.image]}

    class _TupleWrapped:
        def __init__(self): self.buffer = np.zeros((4, 4, 3), np.uint8)
        def __len__(self): return 4
        def __getitem__(self, index):
            self.buffer[:] = index + 1
            return {"text": str(index), "images": (self.buffer,)}

    return [_SameArray(), _SharedMemoryView(), _MutatedImage(), _TupleWrapped()]


def test_vlm_plan_reports_a_dataset_that_overwrites_a_media_buffer():
    """The plan only probes for reused buffers, since copying payloads costs one image per slot."""
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    for dataset in _reused_buffer_vlm_datasets():
        with pytest.raises(ValueError, match="changed after the row"):
            _create_vlm_batch_plan(
                dataset=dataset,
                processor=_ContentProcessor(),
                config={"image_size": 16, "image_token_id": 200},
                batch_size=2,
                max_seq_length=8,
                num_batches=2,
                dataset_order="sequential",
            )


def test_vlm_plan_rechecks_media_between_setup_and_the_batch_that_uses_it():
    _skip_if_mlx_core_was_replaced()
    import numpy as np
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    class _OwnArrayPerRow:
        def __init__(self):
            self.arrays = [np.full((4, 4, 3), i + 1, np.uint8) for i in range(4)]
        def __len__(self): return 4
        def __getitem__(self, index):
            return {"text": str(index), "images": [self.arrays[index]]}

    dataset = _OwnArrayPerRow()
    plan = _create_vlm_batch_plan(
        dataset=dataset,
        processor=_ContentProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=2,
        max_seq_length=8,
        num_batches=2,
        dataset_order="sequential",
    )
    assert plan.materialize(0) is not None

    dataset.arrays[2][:] = 99
    with pytest.raises(ValueError, match="between trainer setup and the batch"):
        plan.materialize(1)
    assert plan.materialize(0) is not None


def test_vlm_plan_keeps_referencing_media_payloads_it_does_not_own():
    _skip_if_mlx_core_was_replaced()
    from PIL import Image

    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    dataset = [
        {"text": str(i), "images": [Image.new("RGB", (4, 4), (i + 1,) * 3)]}
        for i in range(3)
    ]
    plan = _create_vlm_batch_plan(
        dataset=dataset,
        processor=_ContentProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
        num_batches=9,
        dataset_order="sequential",
    )

    assert len(plan.rows) == 9
    stored = [row.item["images"][0] for row in plan.rows]
    assert len({id(image) for image in stored}) == 3
    assert all(image is dataset[i % 3]["images"][0] for i, image in enumerate(stored))


def test_vlm_plan_accepts_a_dataset_that_returns_a_fresh_image_per_read():
    _skip_if_mlx_core_was_replaced()
    from PIL import Image

    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    class _FreshImages:
        def __len__(self): return 4
        def __getitem__(self, index):
            return {
                "text": str(index),
                "images": [Image.new("RGB", (4, 4), (index + 1,) * 3)],
            }

    plan = _create_vlm_batch_plan(
        dataset=_FreshImages(),
        processor=_ContentProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=2,
        max_seq_length=8,
        num_batches=2,
        dataset_order="sequential",
    )
    plan.materialize_all()
    assert [int(np.asarray(row.item["images"][0]).reshape(-1)[0]) for row in plan.rows] \
        == [1, 2, 3, 4]


def test_vlm_media_probe_sees_a_change_that_a_sparse_sample_would_miss():
    # The digest must read every byte; a sampled probe misses mutations between samples.
    Image = pytest.importorskip("PIL.Image")
    from unsloth_zoo.mlx.utils import _vlm_media_fingerprint

    original = np.random.RandomState(0).randint(
        0, 255, (64, 64, 3), dtype=np.uint8,
    )
    mutated = original.copy()
    flat = mutated.reshape(-1)
    stride = max(1, flat.size // 16)
    off_sample = next(i for i in range(flat.size) if i % stride)
    flat[off_sample] = (int(flat[off_sample]) + 7) % 256

    sampled = original.reshape(-1)[::stride][:16].tobytes()
    assert sampled == mutated.reshape(-1)[::stride][:16].tobytes(), (
        "the mutation must be invisible to a 16-sample probe, or this test "
        "is not exercising the gap it exists for"
    )
    assert _vlm_media_fingerprint(original) != _vlm_media_fingerprint(mutated)
    assert _vlm_media_fingerprint(original) == _vlm_media_fingerprint(
        original.copy()
    )
    assert _vlm_media_fingerprint(Image.fromarray(original)) \
        != _vlm_media_fingerprint(Image.fromarray(mutated))
    # A sum alone is blind to a change that cancels; the xor half is not.
    cancelling = original.copy().reshape(-1)
    cancelling[1] = (int(cancelling[1]) + 3) % 256
    cancelling[2] = (int(cancelling[2]) - 3) % 256
    assert _vlm_media_fingerprint(original) != _vlm_media_fingerprint(
        cancelling.reshape(original.shape)
    )


def test_vlm_media_probe_sees_an_in_place_byte_permutation():
    """The digest must be order sensitive; byte sum and xor miss permutations."""
    Image = pytest.importorskip("PIL.Image")
    torch = pytest.importorskip("torch")
    from unsloth_zoo.mlx.utils import _vlm_media_fingerprint

    rows, cols = np.mgrid[0:48, 0:48]
    base = np.stack(
        [(cols * 3 + rows).astype(np.uint8), (rows * 5).astype(np.uint8),
         ((cols ^ rows) * 2).astype(np.uint8)], axis=-1,
    )
    base = (base + np.random.RandomState(0).randint(0, 12, base.shape)).astype(
        np.uint8,
    )
    permutations = {
        "hflip": base[:, ::-1],
        "vflip": base[::-1],
        "rot90": np.rot90(base),
        "transpose": base.transpose(1, 0, 2),
        "roll_rows": np.roll(base, 7, axis=0),
        "channel_swap": base[..., ::-1],
    }
    for name, view in permutations.items():
        mutated = np.ascontiguousarray(view)
        assert np.array_equal(
            np.sort(base.reshape(-1)), np.sort(mutated.reshape(-1)),
        ), f"{name} must be a byte permutation, or it is not the gap under test"
        assert _vlm_media_fingerprint(base) != _vlm_media_fingerprint(mutated), name

    # Flipping floats moves whole 4-byte groups, so the byte multiset survives.
    tensor = torch.from_numpy(base.astype(np.float32) / 255.0)
    assert _vlm_media_fingerprint(tensor) != _vlm_media_fingerprint(
        torch.flip(tensor, dims=[1]).contiguous()
    )
    assert _vlm_media_fingerprint(Image.fromarray(base)) != _vlm_media_fingerprint(
        Image.fromarray(np.ascontiguousarray(base[:, ::-1]))
    )


def test_vlm_plan_reports_an_in_place_augmentation_over_a_reused_buffer():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    class _FlipInPlace:

        def __init__(self):
            self.buffer = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
            self.returned = []

        def __len__(self):
            return 6

        def __getitem__(self, index):
            self.buffer[:] = (
                self.buffer[:, ::-1] if index % 2 else self.buffer[::-1]
            ).copy()
            self.returned.append(self.buffer.copy())
            return {"text": str(index), "images": [self.buffer]}

    dataset = _FlipInPlace()
    with pytest.raises(ValueError, match="changed after the row"):
        _create_vlm_batch_plan(
            dataset=dataset,
            processor=_ContentProcessor(),
            config={"image_size": 16, "image_token_id": 200},
            batch_size=2,
            max_seq_length=8,
            num_batches=3,
            dataset_order="sequential",
        )
    sums = {int(np.asarray(image).sum()) for image in dataset.returned}
    assert len(dataset.returned) == 6 and len(sums) == 1


def test_vlm_plan_releases_image_handles_nested_in_a_tuple(tmp_path):
    # The snapshot walker traverses tuples, so image handle release and restore must too.
    Image = pytest.importorskip("PIL.Image")
    from unsloth_zoo.mlx.utils import (
        _release_vlm_row_image_handles,
        _restore_vlm_row_image_handles,
    )

    paths = []
    for index in range(24):
        path = tmp_path / f"tuple_{index}.png"
        Image.fromarray(
            np.full((8, 8, 3), index + 1, dtype=np.uint8)
        ).save(path)
        paths.append(str(path))

    before = _open_fd_count()
    released = [
        _release_vlm_row_image_handles({"images": (Image.open(path),)})
        for path in paths
    ]
    held = _open_fd_count() - before
    assert held <= 2, (
        f"the plan pinned {held} descriptors for {len(paths)} tuple-nested "
        f"rows; a stored row must not keep its image file open"
    )

    restored = _restore_vlm_row_image_handles(released[5])
    assert isinstance(restored["images"], tuple)
    assert int(np.asarray(restored["images"][0]).reshape(-1)[0]) == 6

    holder = collections.namedtuple("holder", "left right")
    row = {"media": holder(left=Image.open(paths[0]), right="caption")}
    out = _release_vlm_row_image_handles(row)
    assert type(out["media"]) is holder
    assert out["media"].right == "caption"
    back = _restore_vlm_row_image_handles(out)
    assert int(np.asarray(back["media"].left).reshape(-1)[0]) == 1

    plain = {"images": ("a", "b")}
    assert _release_vlm_row_image_handles(plain)["images"] is plain["images"]


def test_vlm_plan_reports_a_dataset_that_reuses_one_temporary_image_path(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    shared = tmp_path / "row.png"

    class _OneSharedPath:

        def __init__(self):
            self.written = []

        def __len__(self):
            return 6

        def __getitem__(self, index):
            Image.fromarray(
                np.full((8, 8, 3), index + 1, dtype=np.uint8)
            ).save(shared)
            self.written.append(index + 1)
            return {"text": str(index), "images": [Image.open(str(shared))]}

    dataset = _OneSharedPath()
    with pytest.raises(ValueError, match="file backing a dataset image changed"):
        _create_vlm_batch_plan(
            dataset=dataset,
            processor=_ContentProcessor(),
            config={"image_size": 16, "image_token_id": 200},
            batch_size=2,
            max_seq_length=8,
            num_batches=3,
            dataset_order="sequential",
        )

    assert dataset.written == [1, 2, 3, 4, 5, 6]
    assert int(np.asarray(Image.open(str(shared))).reshape(-1)[0]) == 6


def test_vlm_plan_materializes_per_row_image_files_unchanged(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    paths = []
    for index in range(6):
        path = tmp_path / f"row_{index}.png"
        Image.fromarray(np.full((8, 8, 3), index + 1, dtype=np.uint8)).save(path)
        paths.append(str(path))

    class _PerRowPath:
        def __len__(self):
            return len(paths)

        def __getitem__(self, index):
            return {"text": str(index), "images": [Image.open(paths[index])]}

    seen = []

    class _RecordingProcessor(_ContentProcessor):
        def __call__(self, text, images=None, **kwargs):
            for image in images or []:
                for one in (image if isinstance(image, (list, tuple)) else [image]):
                    seen.append(int(np.asarray(one.convert("RGB")).reshape(-1)[0]))
            return _ContentProcessor.__call__(self, text, **kwargs)

    plan = _create_vlm_batch_plan(
        dataset=_PerRowPath(),
        processor=_RecordingProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=2,
        max_seq_length=8,
        num_batches=3,
        dataset_order="sequential",
    )
    plan.materialize_all()

    assert seen == [1, 2, 3, 4, 5, 6]


def test_vlm_plan_reports_an_image_file_rewritten_after_the_plan_was_built(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    paths = []
    for index in range(4):
        path = tmp_path / f"late_{index}.png"
        Image.fromarray(np.full((8, 8, 3), index + 1, dtype=np.uint8)).save(path)
        paths.append(str(path))

    class _PerRowPath:
        def __len__(self):
            return len(paths)

        def __getitem__(self, index):
            return {"text": str(index), "images": [Image.open(paths[index])]}

    plan = _create_vlm_batch_plan(
        dataset=_PerRowPath(),
        processor=_ContentProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=2,
        max_seq_length=8,
        num_batches=2,
        dataset_order="sequential",
    )

    Image.fromarray(np.full((8, 8, 3), 99, dtype=np.uint8)).save(paths[2])
    with pytest.raises(ValueError, match="file backing a dataset image changed"):
        plan.materialize_all()


def test_stream_grid_widens_vlm_batches_at_the_consumer_width_seam():
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.shape_guard import StreamShapeGrid
    from unsloth_zoo.mlx.utils import _build_response_masked_vlm_batch

    class _ExpandingProcessor(_ContentProcessor):
        def __call__(self, text, **_kwargs):  # noqa: D401
            width = 40 + 7 * max(int(item) for item in text)
            rows = [[int(item), 200] + [2] * (width - 2) for item in text]
            return {
                "input_ids": np.array(rows, dtype=np.int32),
                "attention_mask": np.array(
                    [[1] * width for _ in rows], dtype=np.int32,
                ),
                "image_grid_thw": np.array([[1, 2, 2]] * len(text), np.int32),
            }

    grid = StreamShapeGrid()
    config = {"model_type": "qwen3_5", "image_size": 16, "image_token_id": 200,
              "video_token_id": 201, "vision_config": {"spatial_merge_size": 2}}
    items = [{"text": "5"}]
    plain = _build_response_masked_vlm_batch(
        items, _ExpandingProcessor(), config, 8, 16,
    )
    guarded = _build_response_masked_vlm_batch(
        items, _ExpandingProcessor(), config, 8, 16,
        width_policy=grid.endpoint_for,
    )

    raw_width = int(plain["input_ids"].shape[1])
    assert raw_width > 8
    guarded_width = int(guarded["input_ids"].shape[1])
    assert guarded_width == grid.endpoint_for(raw_width)
    assert guarded["input_ids"][:, :raw_width].tolist() == plain["input_ids"].tolist()
    assert guarded["attention_mask"][:, raw_width:].sum().item() == 0
    assert int(guarded["position_ids"].shape[-1]) == guarded_width
    assert (guarded["position_ids"][..., :raw_width].tolist()
            == plain["position_ids"].tolist())

    from unsloth_zoo.mlx.utils import _resolve_stream_vlm_target

    class _NoPadTokenizer(_TinyTokenizer):
        pad_token_id = None

    class _NoPadProcessor(_ExpandingProcessor):
        tokenizer = _NoPadTokenizer()

    assert _resolve_stream_vlm_target(
        plain, config, _NoPadProcessor(), grid.endpoint_for,
    ) is None
    bumped = dict(plain)
    bumped["media_extent"] = mx.zeros((1, guarded_width), dtype=mx.int32)
    target = _resolve_stream_vlm_target(
        bumped, config, _ExpandingProcessor(), grid.endpoint_for,
    )
    assert target is not None and target > guarded_width


# Rebindings: (module, class, attr[, mc attr]); merge: (class, attr, exact counts) or None if delegating.
HOST_GRID_FAMILIES = [
    ("dots_ocr",
     [("vision", "VisionModel", "__call__"),
      ("vision", "VisionModel", "get_pos_ids_by_grid"),
      ("vision", "VisionModel", "rot_pos_emb"),
      ("vision", "VisionAttention", "__call__"),
      ("model", "Model", "merge_input_ids_with_image_features",
       "_merge_exclusive_special_token_features")],
     ("Model", "merge_input_ids_with_image_features", False)),
    ("muse_glimmer",
     [("vision", "VisionModel", "__call__"),
      ("model", "Model", "get_input_embeddings")],
     ("Model", "get_input_embeddings", True)),
    ("minimax_m3_vl",
     [("vision", "MiniMaxVisionTransformer", "__call__"),
      ("vision", "MiniMaxVisionTransformer", "_segment_grid_thw"),
      ("vision", "MiniMaxVisionAttention", "__call__"),
      ("model", "Model", "_merge_visual_tokens"),
      ("model", "Model", "merge_input_ids_with_visual_features")],
     ("Model", "merge_input_ids_with_visual_features", True)),
    ("kimi_k3",
     [("model", "Model", "_prepare_inputs_for_multimodal")],
     ("Model", "_prepare_inputs_for_multimodal", True)),
    ("ernie4_5_moe_vl",
     [("vision", "VisionModel", "__call__"),
      ("vision", "VisionModel", "rot_pos_emb"),
      ("vision", "VisionAttention", "__call__"),
      ("model", "VariableResolutionResamplerModel", "__call__"),
      ("model", "Model", "_merge_input_ids_with_image_features")],
     None),
    ("glm5_next",
     [("vision", "VisionModel", "__call__"),
      ("vision", "VisionModel", "_rotary_embeddings"),
      ("vision", "VisionAttention", "__call__"),
      ("model", "Model", "_video_grid"),
      ("model", None, "_replace_features")],
     (None, "_replace_features", True)),
    *[(arch,
       [("vision", f"{prefix}VisionRotaryEmbedding", "__call__"),
        ("vision", "VisionModel", "rot_pos_emb"),
        ("vision", "VisionModel", "__call__"),
        *attention,
        ("model", "Model", "get_input_embeddings"),
        ("model", "Model", "merge_input_ids_with_image_features",
         "_merge_exclusive_special_token_features")],
       ("Model", "merge_input_ids_with_image_features", False))
      for arch, prefix, attention in (
          ("glm4v", "Glm4v", [("vision", "Glm4vVisionAttention", "__call__")]),)],
]


_UPSTREAM_COPIES = {}


def _upstream_member(module, owner_name, name):
    """Re-exec mlx-vlm's module privately: an earlier VLM load may have patched the original."""
    import importlib.util

    copy = _UPSTREAM_COPIES.get(module.__name__)
    if copy is None:
        package, _, leaf = module.__name__.rpartition(".")
        spec = importlib.util.spec_from_file_location(f"{package}._unsloth_upstream_{leaf}", module.__file__)
        copy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(copy)
        _UPSTREAM_COPIES[module.__name__] = copy
    return vars(copy if owner_name is None else getattr(copy, owner_name))[name]


@contextlib.contextmanager
def _installer_patches_restored(arch):
    """Installers rebind methods and module names that later tests would otherwise see."""
    import importlib

    import unsloth_zoo.mlx.compile as mc

    pytest.importorskip(f"mlx_vlm.models.{arch}.{arch}")
    modules = {
        "vision": importlib.import_module(f"mlx_vlm.models.{arch}.vision"),
        "model": importlib.import_module(f"mlx_vlm.models.{arch}.{arch}"),
    }
    owners = list(modules.values()) + [
        obj for module in modules.values()
        for obj in vars(module).values() if isinstance(obj, type)]
    snapshot = {owner: dict(vars(owner)) for owner in owners}
    patched, bindings = set(mc._PATCHED_ARCHES), set(mc._PATCH_BINDINGS)
    try:
        yield mc, modules
    finally:
        for owner, members in snapshot.items():
            for name in set(vars(owner)) - set(members):
                delattr(owner, name)
            for name, member in members.items():
                if vars(owner).get(name) is not member:
                    setattr(owner, name, member)
        mc._PATCHED_ARCHES.clear()
        mc._PATCHED_ARCHES.update(patched)
        mc._PATCH_BINDINGS.clear()
        mc._PATCH_BINDINGS.update(bindings)


@pytest.mark.parametrize("arch,bindings,merge", HOST_GRID_FAMILIES)
def test_each_host_grid_family_is_qualified_and_really_patched(arch, bindings, merge):
    _skip_if_mlx_core_was_replaced()
    import ast
    import inspect
    import textwrap
    from types import SimpleNamespace

    from unsloth_zoo.mlx.compile import (
        MLXVLMCompilePolicy,
        _matching_pattern_bundles,
        resolve_training_compile,
    )

    installer = f"{arch}_vision_compile_runtime"
    with _installer_patches_restored(arch) as (mc, modules):
        model = type("Model", (), {"__module__": f"mlx_vlm.models.{arch}.{arch}"})()
        model.config = SimpleNamespace(model_type=arch)
        decision = resolve_training_compile(
            model, policy=MLXVLMCompilePolicy(mode="best_effort"))
        assert decision.enabled, decision.reason
        assert installer in {
            name for bundle in _matching_pattern_bundles(arch)
            for name in bundle.runtime_primitive_names}

        owners = [modules[binding[0]] if binding[1] is None
                  else getattr(modules[binding[0]], binding[1]) for binding in bindings]
        for owner, binding in zip(owners, bindings):
            setattr(owner, binding[2], _upstream_member(modules[binding[0]], binding[1], binding[2]))
        mc._PATCHED_ARCHES.discard(arch)
        originals = [getattr(owner, b[2]) for owner, b in zip(owners, bindings)]

        mc._runtime_patch_primitive_installers()[installer]()

        assert arch in mc._PATCHED_ARCHES
        for owner, binding, original in zip(owners, bindings, originals):
            bound = getattr(owner, binding[2])
            assert bound is not original, binding[2]
            if len(binding) == 4:
                assert bound is getattr(mc, binding[3]), binding[2]

        if merge is None:
            # Image placeholders fill before video ones, and a surplus row is ignored.
            owner, binding = owners[-1], bindings[-1]
            merged = getattr(owner, binding[2])(
                SimpleNamespace(config=SimpleNamespace(image_token_id=10, video_token_id=20)),
                mx.array([[1.0], [2.0]]), mx.zeros((1, 3, 1)), mx.array([[20, 10, 5]]))
            assert merged.tolist() == [[[0.0], [1.0], [0.0]]], binding[2]
            return
        cls, method, exact = merge
        owner = modules["model"] if cls is None else getattr(modules["model"], cls)
        source = inspect.getsource(getattr(owner, method))

    # Parsed rather than matched as text, so a commented-out call cannot pass.
    calls = [
        node for node in ast.walk(ast.parse(textwrap.dedent(source)))
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "_raise_on_feature_count_mismatch"]
    assert len(calls) == 1, method
    # Three args: the embeddings' width turns the feature block into a placeholder count.
    assert len(calls[0].args) == 3, method
    relaxed = any(
        keyword.arg == "exact" and keyword.value.value is False
        for keyword in calls[0].keywords)
    assert relaxed is not exact, method


def test_qwen3_omni_thinker_merges_on_device_and_trains_without_eval(monkeypatch):
    from types import SimpleNamespace as NS

    import unsloth_zoo.mlx.compile as mc

    assert "qwen3_omni_moe" in mc._VERIFIED_TRAINING_ARCHES
    assert "qwen3_family_multimodal_runtime" in {
        name for bundle in mc._matching_pattern_bundles("qwen3_omni_moe")
        for name in bundle.runtime_primitive_names}
    monkeypatch.setattr(mc, "_PATCHED_ARCHES", set())
    monkeypatch.setattr(mc, "_PATCH_BINDINGS", set())
    upstream = lambda self, input_ids=None, pixel_values=None, **kwargs: kwargs
    model_cls = type("Model", (), {"get_input_embeddings": upstream,
                                   "__call__": lambda self, *a, **k: "thinker"})
    backbone_cls = type("Backbone", (), {"__call__": lambda self, *a, **k: "original",
                                         "_deepstack_process": lambda self, h, m, e: h + e})
    lm_cls = type("LanguageModel", (), {"__call__": lambda self, *a, **k: "upstream lm"})
    language = NS(Qwen3VLMoEModel=backbone_cls, create_attention_mask=lambda h, c: None,
                  LanguageModel=lm_cls, LanguageModelOutput=NS)
    vision = NS(**{name: type(name, (), {}) for name in
                   ("Attention", "Qwen3VLMoEVisionBlock", "VisionModel")})
    features_cls = type("Features", (NS,), {"to_dict": lambda self: dict(vars(self))})
    thinker = NS(masked_scatter=None, InputEmbeddingsFeatures=features_cls)
    mc._install_qwen3_omni_compile_patches(
        NS(Model=model_cls), thinker, vision, language, (upstream,) * 5)
    assert thinker.masked_scatter is mc._masked_scatter_no_numpy

    vision_tower = lambda pixels, grid: (pixels, [pixels * 10])
    vision_tower.patch_embed = NS(proj=NS(weight=mx.zeros(1)))
    model = model_cls()
    model.training = True
    language_model = lambda ids, mask=None, cache=None, **kwargs: kwargs
    language_model.model = NS(embed_tokens=lambda ids: mx.zeros((*ids.shape, 1)))
    model.thinker = NS(config=NS(image_token_id=10, video_token_id=20),
                       language_model=language_model, vision_tower=vision_tower)
    images, video = mx.array([[1.0], [2.0]]), mx.array([[3.0]])
    out = model.get_input_embeddings(
        mx.array([[10, 5, 20, 10]]), images, pixel_values_videos=video, position_ids="P")
    assert out.inputs_embeds.tolist() == [[[1.0], [0.0], [3.0], [2.0]]]
    assert out.position_ids == "P" and len(out.visual_pos_masks) == 2
    with pytest.raises(ValueError, match="tokens=3, features=2"):
        model.get_input_embeddings(mx.array([[10, 10, 10]]), images, position_ids="P")
    audio = model.get_input_embeddings(mx.array([[10]]), images, input_features=video,
                                       position_ids="P", image_grid_thw=((1, 2, 2),))
    assert audio["image_grid_thw"].tolist() == [[1, 2, 2]]
    routed = model(mx.array([[10, 5, 20, 10]]), images, video, position_ids="P")
    assert routed["inputs_embeds"].tolist() == [[[1.0], [0.0], [3.0], [2.0]]]
    model.training = False
    assert model(mx.array([[10]]), images, position_ids="P") == "thinker"
    model.training = True

    lm = lm_cls()
    lm.training, lm.args = True, NS(tie_word_embeddings=False)
    lm.model, lm.lm_head = (lambda inputs, **kw: kw["inputs_embeds"]), (lambda h: h * 2)
    assert mx.compile(lambda h: lm(None, h, position_ids="P").logits)(mx.ones((1, 1, 1))).tolist() == [[[2.0]]]
    lm.training = False
    assert lm(None, position_ids="P") == "upstream lm"

    backbone = backbone_cls()
    backbone.training = False
    assert backbone(None) == "original"
    backbone.training, backbone.norm = True, lambda h: h + 1
    backbone.layers = [lambda h, *args: h] * 2
    # Compiled, so a per-layer eval would raise; deepstack rows are vision rows * 10.
    trained = mx.compile(lambda h: backbone(
        None, inputs_embeds=h, mask="m", visual_pos_masks=out.visual_pos_masks,
        deepstack_visual_embeds=out.deepstack_visual_embeds))
    assert trained(out.inputs_embeds).tolist() == [[[12.0], [1.0], [34.0], [23.0]]]
    # Upstream's full-length residuals are added in place, never gathered as rows.
    full = mx.array([[[0.0], [0.0], [5.0], [7.0]]])
    assert backbone._deepstack_process(
        mx.zeros((1, 4, 1)), mx.array([[False, False, True, True]]), full
    ).tolist() == [[[0.0], [0.0], [5.0], [7.0]]]
    backbone.layers = [lambda h, *args: h, lambda h, *args: h * 2]
    assert backbone(
        None, inputs_embeds=mx.zeros((1, 4, 1)), mask="m",
        visual_pos_masks=mx.array([[False, False, True, True]]),
        deepstack_visual_embeds=mx.stack([full, full * 100], axis=2),
    ).tolist() == [[[1.0], [1.0], [511.0], [715.0]]]


def test_the_glm5_next_merge_really_refuses_a_count_mismatch():
    _skip_if_mlx_core_was_replaced()

    with _installer_patches_restored("glm5_next") as (mc, modules):
        mc._install_glm5_next_compile_patches()
        replace = modules["model"]._replace_features
        features = mx.array([[1.0, 1.0], [2.0, 2.0]])

        with pytest.raises(ValueError, match="tokens=1, features=2"):
            replace(mx.zeros((1, 3, 2)), mx.array([[True, False, False]]),
                    features, "Image")
        with pytest.raises(ValueError, match="tokens=3, features=2"):
            replace(mx.zeros((1, 3, 2)), mx.array([[True, True, True]]),
                    features, "Image")
        merged = replace(mx.zeros((1, 3, 2)), mx.array([[True, False, True]]),
                         features, "Image")
        assert merged[0, 0].tolist() == [1.0, 1.0]


def test_glm4v_moe_is_patched_but_not_qualified_for_compiled_training():
    """The decoder does not compile on MLX 0.32 (uncaught IndexError), so it stays eager."""
    _skip_if_mlx_core_was_replaced()
    from types import SimpleNamespace

    from unsloth_zoo.mlx.compile import MLXVLMCompilePolicy, resolve_training_compile

    with _installer_patches_restored("glm4v_moe") as (mc, modules):
        assert "glm4v_moe" not in mc._VERIFIED_TRAINING_ARCHES
        tower = modules["vision"].VisionModel.__call__
        mc._runtime_patch_primitive_installers()["glm4v_moe_vision_compile_runtime"]()
        assert modules["vision"].VisionModel.__call__ is not tower
        model = type("Model", (), {"__module__": "mlx_vlm.models.glm4v_moe.glm4v_moe"})()
        model.config = SimpleNamespace(model_type="glm4v_moe")
        decision = resolve_training_compile(
            model, policy=MLXVLMCompilePolicy(mode="best_effort"))
        assert not decision.enabled


def test_glm5_next_on_an_older_tower_contract_stays_eager(monkeypatch):
    """mlx-vlm 0.7.0 glm5_next lacks VisionAttention; raising would abort every family's install."""
    _skip_if_mlx_core_was_replaced()

    with _installer_patches_restored("glm5_next") as (mc, modules):
        monkeypatch.setattr(mc, "_VERIFIED_TRAINING_ARCHES", set(mc._VERIFIED_TRAINING_ARCHES))
        mc._PATCHED_ARCHES.discard("glm5_next")
        vision_call = modules["vision"].VisionModel.__call__
        monkeypatch.delattr(modules["vision"], "VisionAttention")
        mc._install_glm5_next_compile_patches()
        assert "glm5_next" not in mc._VERIFIED_TRAINING_ARCHES
        assert "glm5_next" not in mc._PATCHED_ARCHES
        assert modules["vision"].VisionModel.__call__ is vision_call


@pytest.mark.parametrize("arch", ["kimi_vl", "moondream2"])
def test_a_family_qualified_without_a_patch_still_has_to_clear_the_gate(arch):
    _skip_if_mlx_core_was_replaced()
    from types import SimpleNamespace

    from unsloth_zoo.mlx.compile import (
        _VERIFIED_TRAINING_ARCHES,
        MLXVLMCompilePolicy,
        build_compile_trait_reports,
        get_compile_trait_report,
        resolve_training_compile,
    )

    pytest.importorskip(f"mlx_vlm.models.{arch}.{arch}")

    def decide(name):
        model = type("Model", (), {"__module__": f"mlx_vlm.models.{name}.{name}"})()
        model.config = SimpleNamespace(model_type=name)
        return resolve_training_compile(
            model, policy=MLXVLMCompilePolicy(mode="best_effort"),
        )

    assert get_compile_trait_report(arch).blocker_categories
    decision = decide(arch)
    assert decision.enabled, decision.reason
    assert not decision.backend_qualifications

    unqualified = sorted(
        name for name, report in build_compile_trait_reports().items()
        if report.blocker_categories and name not in _VERIFIED_TRAINING_ARCHES
    )
    if not unqualified:
        pytest.skip("every architecture the scan blocks is training-qualified")
    refused = decide(unqualified[0])
    assert not refused.enabled
    assert "blockers" in refused.reason


@pytest.mark.parametrize("parent, decoder", [
    ("gemma4", "gemma4_text"), ("qwen3_5", "qwen3_5_text"), ("qwen3_5_moe", "qwen3_5_moe_text"),
    ("mage_vl", "qwen3"),
])
def test_nested_text_decoder_qualification_decides_its_parent(parent, decoder):
    _skip_if_mlx_core_was_replaced()
    from types import SimpleNamespace

    from unsloth_zoo.mlx.compile import (
        _VERIFIED_TRAINING_ARCHES,
        MLXVLMCompilePolicy,
        discover_architectures,
        resolve_training_compile,
    )

    pytest.importorskip(f"mlx_vlm.models.{parent}.{parent}")

    def parent_over(nested):
        model = type("Model", (), {"__module__": f"mlx_vlm.models.{parent}.{parent}"})()
        model.config = SimpleNamespace(
            model_type=parent, text_config=SimpleNamespace(model_type=nested),
        )
        return model

    policy = MLXVLMCompilePolicy(mode="best_effort")

    decision = resolve_training_compile(parent_over(decoder), policy=policy)
    assert decision.enabled, decision.reason
    decoders = [decoder] if decoder in discover_architectures() else []
    assert [q.arch for q in decision.backend_qualifications] == decoders
    assert all(q.training_compile for q in decision.backend_qualifications)

    unqualified = sorted(set(discover_architectures()) - _VERIFIED_TRAINING_ARCHES)
    if not unqualified:
        pytest.skip("every discovered architecture is training-qualified")
    refused = resolve_training_compile(parent_over(unqualified[0]), policy=policy)
    assert not refused.enabled
    assert unqualified[0] in refused.reason


def test_gemma4_loss_masks_follow_the_reference_without_a_host_read(monkeypatch):
    _skip_if_mlx_core_was_replaced()
    from functools import partial
    from types import SimpleNamespace as NS

    import unsloth_zoo.mlx.compile as mc
    from unsloth_zoo.mlx.utils import _SharedKVSlot

    language = pytest.importorskip("mlx_vlm.models.gemma4.language")
    from mlx_vlm.models.cache import BatchKVCache, KVCache
    text_model = language.Gemma4TextModel
    upstream = text_model._make_masks
    monkeypatch.setattr(text_model, "_make_masks", upstream)
    monkeypatch.setattr(mc, "_PATCHED_ARCHES", set())
    monkeypatch.setattr(mc, "_PATCH_BINDINGS", set())
    assert "gemma4_vision_masks_runtime" in {
        name for bundle in mc._matching_pattern_bundles("gemma4")
        for name in bundle.runtime_primitive_names}
    mc._runtime_patch_primitive_installers()["gemma4_vision_masks_runtime"]()
    patched = text_model._make_masks

    def stack(bidirectional, training=True):
        model = NS(config=NS(use_bidirectional_attention=bidirectional), window_size=2,
                   training=training, layers=[NS(layer_type="sliding_attention"),
                                              NS(layer_type="full_attention")])
        for name in ("_apply_blockwise_bidirectional_overlay", "_block_sequence_ids_for_mask"):
            setattr(model, name, partial(getattr(text_model, name), model))
        return model

    def arrays(masks):
        return [m.tolist() if isinstance(m, mx.array) else m for m in masks]

    def reference(types, window=2):
        types = np.asarray(types)
        vision = (types == 1) | (types == 2)
        block = np.cumsum(vision & ~np.pad(vision, ((0, 0), (1, 0)))[:, :-1], axis=1) * vision
        q, k = np.indices((types.shape[1],) * 2)
        same = (block[:, :, None] == block[:, None, :]) & (block[:, :, None] > 0)
        return (((k <= q) | same) & (k > q - window))[:, None].tolist()

    h = mx.zeros((2, 6, 1))
    ids = mx.array([[0, 1, 1, 1, 1, 0], [1, 1, 0, 2, 2, 0]])
    text_only = mx.zeros((2, 6), dtype=mx.int32)
    for loss_cache in ([None, None], [_SharedKVSlot(), None]):
        for types in (ids, text_only):
            want = [reference(types), "causal"]
            for training in (True, False):
                assert arrays(patched(stack("vision", training), h, loss_cache, types)) == want
            traced = mx.compile(lambda h, t: patched(stack("vision"), h, loss_cache, t)[0])
            assert traced(h, types).tolist() == want[0]
    from unsloth_zoo.mlx.utils import _PaddingFreeLayout, _padding_free_scope
    with _padding_free_scope(_PaddingFreeLayout(mx.arange(12), 2, 6)):
        assert arrays(patched(stack("vision"), mx.zeros((1, 12, 1)), [None, None], ids))[0] == reference(ids)
    want = arrays(upstream(stack(None), h, [None, None], ids))
    traced = mx.compile(lambda h, t: [
        m for m in patched(stack(None), h, [None, None], t) if isinstance(m, mx.array)])
    assert arrays(traced(h, ids)) == [m for m in want if not isinstance(m, str)]
    prefix = KVCache()
    prefix.update_and_fetch(mx.zeros((2, 1, 3, 1)), mx.zeros((2, 1, 3, 1)))
    _, full = arrays(upstream(stack("vision"), h, [KVCache(), None], None))
    assert arrays(patched(stack("vision"), h, [KVCache(), None], ids)) == [reference(ids), full]
    q, k = np.indices((6, 6))
    for held in ([prefix, None], [BatchKVCache([1, 0]), None],
                 [BatchKVCache([1, 0]), BatchKVCache([0, 2])]):
        sliding, _ = upstream(stack("vision"), h, held, ids)
        if sliding.shape[-2:] == (6, 6):
            sliding = sliding & mx.array(k > q - 2)
        _, full = arrays(upstream(stack("vision"), h, held, None))
        assert arrays(patched(stack("vision"), h, held, ids)) == [sliding.tolist(), full]


def test_gemma4_unified_call_hands_image_token_types_to_the_text_model(monkeypatch):
    from types import SimpleNamespace as NS

    import unsloth_zoo.mlx.compile as mc

    module = pytest.importorskip("mlx_vlm.models.gemma4_unified.gemma4_unified")
    for name in ("__call__", "_update_chunked_prefill_mode"):
        monkeypatch.setattr(module.Model, name, _upstream_member(module, "Model", name))
    monkeypatch.setattr(module, "_compact_prefix_rows", getattr(module, "_compact_prefix_rows", None))
    monkeypatch.setattr(mc, "_PATCHED_ARCHES", set())
    monkeypatch.setattr(mc, "_PATCH_BINDINGS", set())
    from unsloth_zoo.mlx.utils import _call_forwards_mm_token_type_ids

    install = mc._runtime_patch_primitive_installers()["gemma4_unified_multimodal_runtime"]
    stock = module.Model.__call__
    assert not _call_forwards_mm_token_type_ids(stock)
    install()
    patched = module.Model.__call__
    install()
    assert module.Model.__call__ is patched
    assert _call_forwards_mm_token_type_ids(patched)

    def forwarding_upstream(self, input_ids=None, mm_token_type_ids=None, **kwargs):
        return mm_token_type_ids

    monkeypatch.setattr(module.Model, "__call__", forwarding_upstream)
    install()
    assert module.Model.__call__ is forwarding_upstream
    monkeypatch.setattr(module.Model, "__call__", patched)

    seen = {}
    model = NS(
        get_input_embeddings=lambda **kw: seen.update(embed=sorted(kw)) or NS(
            inputs_embeds="embeds", per_layer_inputs="per_layer"),
        language_model=lambda *a, **kw: seen.update(lm=(a, kw)) or "out",
    )
    types, pair = object(), object()
    out = patched(model, "ids", "pixels", mask="mask", cache="cache", mm_token_type_ids=types,
                  token_type_ids=pair, logits_to_keep=1, image_position_ids="pos")
    assert out == "out"
    assert seen["embed"] == ["image_position_ids", "input_ids", "logits_to_keep",
                             "mm_token_type_ids", "pixel_values", "token_type_ids"]
    assert seen["lm"] == ((None,), dict(
        cache="cache", inputs_embeds="embeds", mask="mask", per_layer_inputs="per_layer",
        logits_to_keep=1, mm_token_type_ids=types))


def test_cce_only_compile_family_is_refused_on_the_standard_loss():
    """ernie's use_cce=False forward reads on the host."""
    _skip_if_mlx_core_was_replaced()
    from types import SimpleNamespace as NS

    import unsloth_zoo.mlx.compile as mc

    ernie = type("Model", (), {"__module__": "mlx_vlm.models.ernie4_5_moe_vl.ernie4_5_moe_vl"})()
    ernie.config = NS(model_type="ernie4_5_moe_vl")
    policy = mc.MLXVLMCompilePolicy(mode="best_effort")
    assert mc.resolve_training_compile(ernie, policy=policy, args=NS(use_cce=True)).enabled
    refused = mc.resolve_training_compile(ernie, policy=policy, args=NS(use_cce=False))
    assert not refused.enabled and refused.fallback_allowed
    assert "use_cce=False" in refused.reason
    # A CCE factory fallback (e.g. LoRA-wrapped lm_head) hits this forward.
    fell_back = mc.resolve_training_compile(ernie, policy=policy, args=NS(use_cce=True), use_cce=False)
    assert not fell_back.enabled and "use_cce=False" in fell_back.reason
    import unsloth_zoo.mlx.trainer as mt
    assert "use_cce=bool(use_cce)" in inspect.getsource(mt)
    other = type("Model", (), {"__module__": "mlx_vlm.models.glm_ocr.glm_ocr"})()
    other.config = NS(model_type="glm_ocr")
    assert mc.resolve_training_compile(other, policy=policy, args=NS(use_cce=False)).enabled


def test_vision_preference_plan_is_excluded_from_eager_fallback_refetch():
    from unsloth_zoo.mlx import trainer as trainer_module
    from unsloth_zoo.mlx.preference import (
        FinitePreferenceBatchPlan, FiniteVisionKTOBatchPlan, FiniteVisionPreferenceBatchPlan,
    )

    text = FinitePreferenceBatchPlan.__new__(FinitePreferenceBatchPlan)
    vision = FiniteVisionPreferenceBatchPlan.__new__(FiniteVisionPreferenceBatchPlan)
    assert trainer_module._eager_refetchable(text)
    assert not trainer_module._eager_refetchable(vision)
    assert not trainer_module._eager_refetchable(FiniteVisionKTOBatchPlan.__new__(FiniteVisionKTOBatchPlan))


def test_qwen4_ngram_tables_stay_resident(monkeypatch):
    storage = pytest.importorskip("mlx_vlm.models.qwen4_exp.ple_storage")
    if not hasattr(storage, "offload_ngram_embeddings"):
        pytest.skip("this mlx-vlm keeps n-gram tables as parameters")
    from unsloth_zoo.mlx import loader

    def offload(model, weights, sources):
        raise AssertionError("n-gram tables offloaded")
    monkeypatch.setattr(storage, "offload_ngram_embeddings", offload)
    loader._materialize_mlx_vlm_config_override(None, {"model_type": "qwen3_5"})
    assert storage.offload_ngram_embeddings is offload
    loader._materialize_mlx_vlm_config_override(None, {"model_type": "Qwen4_moe"})   # mlx-vlm lowercases it
    weights = {"key": None}
    storage.offload_ngram_embeddings(None, weights, {"key": ("key", 0)})
    assert weights == {"key": None}


def test_qwen4_exp_ngram_table_gathers_on_device_while_training_as_upstream(monkeypatch):
    _skip_if_mlx_core_was_replaced()
    from types import SimpleNamespace
    language = pytest.importorskip("mlx_vlm.models.qwen4_exp.language")
    import unsloth_zoo.mlx.compile as mc
    from unsloth_zoo.mlx.compile import MLXVLMCompilePolicy, resolve_training_compile

    native = getattr(language.ShardedEmbedding.__call__, "_unsloth_native", language.ShardedEmbedding.__call__)   # an earlier load may have patched it
    monkeypatch.setattr(language.ShardedEmbedding, "__call__", native)
    monkeypatch.setattr(mc, "_PATCHED_ARCHES", set(mc._PATCHED_ARCHES))
    mx.random.seed(0)
    table = language.ShardedEmbedding(100, 8, 7)
    mx.eval(table.parameters())   # unevaluated init would fuse into the compiled gather and round differently
    ranges = ((0, 31), (31, 70), (70, 100))
    edges = [[i for edge in table.shard_offsets for i in (edge - 1, edge) if low <= i < high] for low, high in ranges]
    ids = mx.stack([mx.concatenate([mx.array(edge), mx.random.randint(low, high, (26 - len(edge),))])
                    for edge, (low, high) in zip(edges, ranges)], axis=-1).reshape(2, 13, 3).astype(mx.int64)
    expected = native(table, ids)
    owner = SimpleNamespace(ngram_embedding=table, ngram_heads_offsets=mx.array([0, 31, 70]),
                            ngram_heads_vocab_sizes=mx.array([31, 39, 30]))
    mc.prepare_sharded_ngram_tables(SimpleNamespace(modules=lambda: [owner]))
    assert vars(table)["_unsloth_column_ranges"] == ranges

    mc._runtime_patch_primitive_installers()["qwen4_exp_ngram_compile_runtime"]()
    table.train()
    gathered = mx.compile(lambda indices: table(indices))
    for _ in range(2):
        actual = gathered(ids)
        assert actual.dtype == expected.dtype and mx.array_equal(actual, expected)
        vars(table).pop("_unsloth_column_ranges", None)
        gathered = mx.compile(lambda indices: table(indices))
    table.eval()
    with pytest.raises(ValueError, match = "eval"):
        mx.compile(lambda indices: table(indices))(ids)

    # Unsloth Studio may serve oMLX's qwen4_exp, whose table takes column ranges.
    from mlx.utils import tree_flatten
    calls = []
    class OMLXTable(language.ShardedEmbedding):
        def __call__(self, indices, column_ranges=None):
            calls.append(column_ranges)
            return native(self, indices)
    monkeypatch.setattr(language, "ShardedEmbedding", OMLXTable)
    mc._runtime_patch_primitive_installers()["qwen4_exp_ngram_compile_runtime"]()
    omlx = OMLXTable(100, 8, 7)
    omlx.load_weights(list(tree_flatten(table.parameters())))
    omlx.train()
    assert mx.array_equal(omlx(ids, ranges), expected) and calls == [ranges]
    omlx.fused = lambda indices: native(table, indices)
    assert mx.array_equal(omlx(ids), expected) and calls == [ranges, None]

    model = type("Model", (), {"__module__": "mlx_vlm.models.qwen4_exp.qwen4_exp"})()
    model.config = SimpleNamespace(model_type="qwen4_moe", text_config=SimpleNamespace(ple_storage=None))
    assert resolve_training_compile(model, policy=MLXVLMCompilePolicy(mode="best_effort")).enabled
    model.config.text_config.ple_storage = {"manifest": "ple/manifest.json"}
    assert not resolve_training_compile(model, policy=MLXVLMCompilePolicy(mode="best_effort")).enabled
    model.config = SimpleNamespace(model_type="qwen4_moe_text", ple_storage={"manifest": "ple/manifest.json"})
    assert not resolve_training_compile(model, policy=MLXVLMCompilePolicy(mode="best_effort")).enabled


def test_vlm_sizes_only_shrinks_to_the_processor_size_without_the_slow_filter():
    from PIL import Image
    from unsloth_zoo.mlx.utils import _get_vlm_image_size, _resize_vlm_images, _vlm_sizes_only

    image_processor = types.SimpleNamespace(
        do_resize=True, size={"height": 16, "width": 16}, resample=Image.Resampling.BICUBIC)
    shrink = _get_vlm_image_size({"model_type": "gemma3"}, types.SimpleNamespace(image_processor=image_processor))
    picture = Image.fromarray(np.random.RandomState(0).randint(0, 255, (90, 70, 3), dtype=np.uint8))
    for sizes_only, filter_ in ((True, Image.Resampling.NEAREST), (False, Image.Resampling.BICUBIC)):
        with _vlm_sizes_only(sizes_only):
            (shrunk,) = _resize_vlm_images([picture], shrink)
        assert shrunk.tobytes() == picture.resize((16, 16), filter_).tobytes()


_QWEN_WORDS = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|video_pad|>", "<|vision_start|>",
               "<|vision_end|>", "user", "assistant", "look", *map(str, range(8))]
_QWEN_IDS = {word: i for i, word in enumerate(_QWEN_WORDS)}


def _tiny_qwen_processor(draws=False):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2_5_VLProcessor, Qwen2VLImageProcessor, Qwen2VLVideoProcessor

    template = (
        "{% for m in messages %}<|im_start|> {{ m['role'] }} {% for c in m['content'] %}{% if c['type'] == 'image' %}"
        "<|vision_start|><|image_pad|><|vision_end|>{% else %} {{ c['text'] }} {% endif %}{% endfor %}<|im_end|> "
        "{% endfor %}")
    backend = Tokenizer(models.WordLevel(_QWEN_IDS, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>", eos_token="<|im_end|>",
        additional_special_tokens=[w for w in _QWEN_WORDS if w.startswith("<|")])
    pixels = {"min_pixels": 28 * 28, "max_pixels": 112 * 112}
    built = Qwen2_5_VLProcessor(Qwen2VLImageProcessor(**pixels), tokenizer, Qwen2VLVideoProcessor(**pixels),
                                chat_template=template)
    if draws:
        inner = built.image_processor.preprocess

        def brighten(*args, **kwargs):
            out = inner(*args, **kwargs)
            out["pixel_values"] = out["pixel_values"] * (1 + np.random.rand())
            return out
        built.image_processor.preprocess = brighten
    return built


def _tiny_qwen_model():
    from mlx_vlm.models.qwen2_5_vl import config as configs, qwen2_5_vl
    from unsloth_zoo.mlx.compile import install_mlx_compile_patches
    from unsloth_zoo.mlx.loader import FastMLXModel

    install_mlx_compile_patches()
    config = {
        "model_type": "qwen2_5_vl", "vocab_size": len(_QWEN_WORDS), "image_token_id": _QWEN_IDS["<|image_pad|>"],
        "video_token_id": _QWEN_IDS["<|video_pad|>"], "vision_start_token_id": _QWEN_IDS["<|vision_start|>"],
        "vision_end_token_id": _QWEN_IDS["<|vision_end|>"],
    }
    model = qwen2_5_vl.Model(configs.ModelConfig(
        **config,
        text_config=configs.TextConfig(
            model_type="qwen2_5_vl", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
            num_attention_heads=2, rms_norm_eps=1e-6, vocab_size=len(_QWEN_WORDS), num_key_value_heads=1,
            max_position_embeddings=256, rope_scaling={"type": "mrope", "mrope_section": [4, 2, 2]}),
        vision_config=configs.VisionConfig(
            depth=2, hidden_size=32, intermediate_size=64, out_hidden_size=32, num_heads=2, patch_size=14,
            window_size=56, fullatt_block_indexes=[1])))
    model._config = config
    return FastMLXModel.get_peft_model(model, r=4, lora_alpha=4, random_state=3407)


def _picture_rows(count):
    from PIL import Image

    noise = np.random.RandomState(0)
    return [{
        "messages": [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "look"}]},
            {"role": "assistant", "content": [{"type": "text", "text": str(i)}]},
        ],
        "images": [Image.fromarray(noise.randint(0, 255, (200 + 90 * (i % 3), 240, 3), dtype=np.uint8))],
    } for i in range(count)]


@pytest.mark.parametrize("draws", [False, True])
def test_vlm_training_stopped_and_resumed_ends_with_the_same_weights(monkeypatch, tmp_path, draws):
    _skip_if_mlx_core_was_replaced()
    pytest.importorskip("torchvision")
    from mlx.utils import tree_flatten
    import unsloth_zoo.mlx.utils as utils_mod
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    dataset = _picture_rows(6)
    built, visits = utils_mod.FiniteVLMBatchPlan._build_batch, []
    monkeypatch.setattr(utils_mod.FiniteVLMBatchPlan, "_build_batch",
                        lambda self, index, **kw: visits.append(index) or built(self, index, **kw))

    def train(name, resume=None):
        mx.random.seed(0)
        np.random.seed(0)
        model, proc = _tiny_qwen_model(), _tiny_qwen_processor(draws)
        trainer = MLXTrainer(model=model, tokenizer=proc, processor=proc, train_dataset=dataset, args=MLXTrainingConfig(
            per_device_train_batch_size=1, gradient_accumulation_steps=2, max_steps=6, save_steps=3, logging_steps=1,
            learning_rate=1e-2, max_seq_length=128, image_size=112, compile=True, compile_mode="strict",
            use_cce=False, seed=3407, report_to="none", output_dir=str(tmp_path / name)))
        del visits[:]
        trainer.train(resume_from_checkpoint=resume)
        return trainer._train_loss_history, dict(tree_flatten(model.trainable_parameters())), len(visits)

    losses, weights, built_full = train("full")
    resumed_losses, resumed_weights, built_resumed = train("resumed", str(tmp_path / "full" / "checkpoint-3"))
    assert len(set(losses)) == 6 and resumed_losses == losses
    assert all(mx.array_equal(weights[name], resumed_weights[name]).item() for name in weights)
    assert (built_full, built_resumed) == (24, 24 if draws else 18)


def _eval_rows(kind, tmp_path):
    import base64
    import io
    from PIL import Image

    def given(picture, name):
        if kind == "pil":
            return picture
        if kind == "transparent":
            return picture.convert("RGBA")
        if kind == "palette":
            return picture.convert("P")
        data = io.BytesIO()
        picture.save(data, "PNG")
        if kind.startswith("bytes"):
            return {"bytes": data.getvalue(), "path": None}
        if kind == "data uri":
            return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
        path = tmp_path / f"{name}.png"
        if not path.exists():
            path.write_bytes(data.getvalue())
        return str(path) if kind == "path" else Image.open(path)

    rows = _picture_rows(5)
    if kind == "text only":
        for row in rows:
            row["messages"][0]["content"].pop(0)
            del row["images"]
        return rows
    for number, row in enumerate(rows):
        parts = row["messages"][0]["content"]
        pictures = row.pop("images")
        if number == 3:
            pictures = pictures * 2
            parts.insert(0, {"type": "image"})
        pictures = [given(picture, f"{number}-{i}") for i, picture in enumerate(pictures)]
        if kind == "bytes in a column" or kind == "pil" and number % 2:
            row["images"] = pictures
        else:
            for part, picture in zip(parts, pictures):
                part["image"] = picture
        if kind == "prompt and completion":
            row["images"] = pictures
            row["prompt"], row["completion"] = [[turn] for turn in row.pop("messages")]
    return rows


def _batch_values(batches):
    return [{key: (value.dtype, value.tolist()) if hasattr(value, "tolist") else value for key, value in batch.items()}
            for batch in batches]


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("kind", ["pil", "transparent", "palette", "open file", "path", "bytes",
                                  "bytes in a column", "data uri",
                                  "text only", "prompt and completion"])
def test_vlm_evaluation_batches_equal_the_prepared_list_on_every_visit(monkeypatch, tmp_path, kind, masked):
    _skip_if_mlx_core_was_replaced()
    pytest.importorskip("torchvision")
    import unsloth_zoo.mlx.utils as utils_mod

    _count_this_file_as_library_code(monkeypatch)

    def mask_fn(batch):
        return {"labels": [[-100] * len(r) if _QWEN_IDS["2"] in r else list(r) for r in batch["input_ids"]]}

    class Rows:
        def __len__(self):
            return 5

        def __getitem__(self, index):
            return _eval_rows(kind, tmp_path)[index]

    def batches(create):
        return create(Rows(), _tiny_qwen_processor(), {"image_token_id": _QWEN_IDS["<|image_pad|>"]}, 2, 128,
                      image_size=100, response_mask_fn=mask_fn if masked else None)

    wanted = _batch_values(batches(utils_mod.create_vlm_batches))
    for room in (0, 1 << 30):
        monkeypatch.setattr(utils_mod, "_vlm_eval_room", lambda: room)
        plan = batches(utils_mod.create_vlm_eval_batches)
        assert isinstance(plan, utils_mod.VLMEvalBatchPlan)
        for _ in range(3):
            assert _batch_values(plan) == wanted
        from_pictures = room == 0 and kind not in ("bytes", "text only", "prompt and completion")
        assert len(plan._pictures) == (len(plan) if from_pictures else 0)
        assert len(plan._kept) == len(plan) - len(plan._pictures)


@pytest.mark.parametrize("source", ["processor", "dataset", "custom processor"])
def test_vlm_evaluation_keeps_the_list_when_random_numbers_are_drawn(monkeypatch, source):
    _skip_if_mlx_core_was_replaced()
    import random
    import unsloth_zoo.mlx.utils as utils_mod

    class Processor(_ContentProcessor if source == "dataset" else _RandomAugmentingProcessor):
        log = None
        tokenizer = _TinyTokenizer()
        image_processor = None

    if source != "custom processor":
        _count_this_file_as_library_code(monkeypatch)

    class Rows:
        def __len__(self):
            return 6

        def __getitem__(self, index):
            return {"text": str(random.randrange(100) if source == "dataset" else index)}

    def batches(create):
        random.seed(7)
        made = create(Rows(), Processor(), {"image_size": 16, "image_token_id": 200}, 2, 8)
        return made, _batch_values(made), random.random()

    listed, drawn = batches(utils_mod.create_vlm_batches), batches(utils_mod.create_vlm_eval_batches)
    assert isinstance(drawn[0], list)
    assert drawn[1:] == listed[1:]


@pytest.mark.parametrize("source", ["processor", "later rows"])
def test_vlm_evaluation_with_random_pictures_draws_the_numbers_of_the_list(monkeypatch, source):
    _skip_if_mlx_core_was_replaced()
    pytest.importorskip("torchvision")
    import random
    import unsloth_zoo.mlx.utils as utils_mod

    _count_this_file_as_library_code(monkeypatch)
    monkeypatch.setattr(utils_mod, "_vlm_eval_room", lambda: 0)

    class Rows:
        def __len__(self):
            return 5

        def __getitem__(self, index):
            row = _picture_rows(5)[index]
            if source == "later rows" and index:
                row["images"] = [row["images"][0].rotate(random.randrange(360))]
            return row

    def batches(create, **options):
        random.seed(7)
        np.random.seed(7)
        splits = [create(Rows(), _tiny_qwen_processor(draws=source == "processor"),
                         {"image_token_id": _QWEN_IDS["<|image_pad|>"]}, 1, 128, image_size=100, **options)
                  for _ in range(2)]
        random.seed(8)
        return splits, [_batch_values(split) for split in splits]

    batches(utils_mod.create_vlm_batches)
    wanted, (made, first) = batches(utils_mod.create_vlm_batches)[1], batches(utils_mod.create_vlm_eval_batches, draws=[])
    assert [isinstance(split, list) for split in made] == [source == "processor"] * 2
    assert wanted[0] != wanted[1]
    assert first == wanted == [_batch_values(split) for split in made]


def test_vlm_evaluation_prepares_a_batch_when_it_is_scored_and_holds_small_pictures(monkeypatch, tmp_path):
    _skip_if_mlx_core_was_replaced()
    pytest.importorskip("torchvision")
    import weakref
    import unsloth_zoo.mlx.utils as utils_mod
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    opened = []

    class Rows:
        def __len__(self):
            return 6

        def __getitem__(self, index):
            row = _picture_rows(6)[index]
            opened.append(weakref.ref(row["images"][0]))
            return row

    events = []
    built = utils_mod._build_response_masked_vlm_batch
    monkeypatch.setattr(utils_mod, "_build_response_masked_vlm_batch",
                        lambda *a, **kw: events.append("prepare") or built(*a, **kw))

    def train(name, room, stop=False):
        monkeypatch.setattr(utils_mod, "_vlm_eval_room", lambda: room, raising=False)
        mx.random.seed(0)
        np.random.seed(0)
        proc = _tiny_qwen_processor()
        trainer = MLXTrainer(
            model=_tiny_qwen_model(), tokenizer=proc, processor=proc, train_dataset=_picture_rows(4),
            eval_dataset=Rows(), args=MLXTrainingConfig(
                per_device_train_batch_size=1, per_device_eval_batch_size=1, max_steps=4, eval_steps=2, logging_steps=1,
                learning_rate=1e-2, max_seq_length=128, image_size=112, compile=False, use_cce=False, seed=3407,
                report_to="none", output_dir=str(tmp_path / name)))
        scored, losses = [], []
        fire, evaluate = trainer._fire_prediction_step, trainer._evaluate

        def note():
            events.append("score")
            scored.append(sum(ref() is not None for ref in opened))
            trainer.stop_requested = stop
            fire()

        def evaluation(*args, **kwargs):
            del events[:]
            losses.append(evaluate(*args, **kwargs))
            return losses[-1]

        trainer._fire_prediction_step, trainer._evaluate = note, evaluation
        del opened[:]
        trainer.train()
        return losses, trainer._train_loss_history, list(events), scored

    kept = train("kept", 1 << 30)
    small = train("small", 0)
    assert kept[:2] == small[:2]
    assert len(small[0]) == 2 and small[0][0] != small[0][1]
    assert kept[2] == ["score"] * 6
    assert small[2] == ["prepare", "score"] * 6
    assert max(small[3]) <= 1
    stopped = train("stopped", 0, stop=True)
    assert stopped[2].count("score") == 1 and stopped[2].count("prepare") <= 1


def _train_with_batches_ahead(monkeypatch, tmp_path, ahead, case="plain", resume=None):
    import threading
    import unsloth_zoo.mlx.trainer as trainer_mod
    import unsloth_zoo.mlx.utils as utils_mod
    from mlx.utils import tree_flatten
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig, train_on_responses_only

    monkeypatch.setenv("UNSLOTH_BATCH_PREFETCH", "auto" if ahead else "0")
    monkeypatch.setattr(utils_mod.VLMBatchAhead, "MIN_SECONDS", 0)
    monkeypatch.setattr(utils_mod.VLMBatchAhead, "MIN_SHARE", 0)
    made, built_on, busy = [], [], []

    class Ahead(utils_mod.VLMBatchAhead):
        def __init__(self, plan):
            super().__init__(plan)
            made.append(self)

    monkeypatch.setattr(trainer_mod, "VLMBatchAhead", Ahead)
    collate = utils_mod._collate_vlm_batch

    def spied(*args, **kwargs):
        built_on.append(threading.current_thread() is threading.main_thread())
        return collate(*args, **kwargs)

    monkeypatch.setattr(utils_mod, "_collate_vlm_batch", spied)

    class Watch:
        def __getattr__(self, name):
            if not name.startswith("on_"):
                raise AttributeError(name)
            return lambda *args, **kwargs: busy.extend(
                t.name for t in threading.enumerate() if t.name == "unsloth-mlx-vision-batch")

    mx.random.seed(0)
    np.random.seed(0)
    rows = _picture_rows(10)
    if case == "broken row":
        rows[7]["images"] = [str(tmp_path / "gone.png")]
    proc = _tiny_qwen_processor(draws=case == "draws")
    if case.startswith("mlx arrays"):
        def call(self, *args, _call=type(proc).__call__, **kwargs):
            return {key: mx.array(np.asarray(value)) for key, value in _call(self, *args, **kwargs).items()}

        _count_this_file_as_library_code(monkeypatch)
        proc.__class__ = type("Processor", (type(proc),), {"__call__": call, "__module__": "mlx_vlm.models.tiny"})
    model = _tiny_qwen_model()
    name = ("ahead" if ahead else "inline") + ("-resumed" if resume else "")
    trainer = MLXTrainer(
        model=model, tokenizer=proc, processor=proc, train_dataset=rows, callbacks=[Watch()],
        eval_dataset=_picture_rows(3) if case == "evaluation" else None,
        args=MLXTrainingConfig(
            per_device_train_batch_size=1, gradient_accumulation_steps=2 if case == "accumulation" else 1, max_steps=12,
            save_steps=6, eval_steps=4, logging_steps=1, learning_rate=1e-2, max_seq_length=128, image_size=112,
            compile=case == "compiled", use_cce=False, seed=3407, report_to="none", output_dir=str(tmp_path / name)))
    if case.endswith("responses only"):
        trainer = train_on_responses_only(
            trainer, instruction_part="<|im_start|> user", response_part="<|im_start|> assistant")
    del built_on[:]
    error = None
    try:
        trainer.train(resume_from_checkpoint=resume)
    except Exception as raised:
        error = type(raised), str(raised)
    assert not busy
    weights = {key: value.tolist() for key, value in tree_flatten(model.trainable_parameters())}
    return (trainer._train_loss_history, weights, error), made[0].used, len(built_on), built_on.count(False)


@pytest.mark.parametrize("case", ["plain", "compiled", "accumulation", "evaluation", "responses only", "draws",
                                  "broken row", "mlx arrays", "mlx arrays, responses only"])
def test_vlm_batches_prepared_during_the_step_train_the_same(monkeypatch, tmp_path, case):
    _skip_if_mlx_core_was_replaced()
    pytest.importorskip("torchvision")

    inline, used, calls, threaded = _train_with_batches_ahead(monkeypatch, tmp_path, False, case)
    assert (used, threaded) == (0, 0)
    ahead, used, calls_ahead, threaded = _train_with_batches_ahead(monkeypatch, tmp_path, True, case)
    assert ahead == inline
    assert (inline[2] is not None) == (case == "broken row")
    if case == "draws":
        assert (used, threaded) == (0, 0)
    elif case != "broken row":
        assert used == threaded == (24 if case == "accumulation" else 12) - 4
        assert calls_ahead == calls


def test_vlm_batches_prepared_during_the_step_resume_at_the_same_step(monkeypatch, tmp_path):
    _skip_if_mlx_core_was_replaced()
    pytest.importorskip("torchvision")

    full = _train_with_batches_ahead(monkeypatch, tmp_path, True)
    resumed = _train_with_batches_ahead(monkeypatch, tmp_path, True, resume=str(tmp_path / "ahead" / "checkpoint-6"))
    assert resumed[0] == full[0] and resumed[1] == 2


def test_vlm_evaluation_keeps_the_original_of_a_picture_used_in_two_sizes(monkeypatch):
    from PIL import Image
    import unsloth_zoo.mlx.utils as utils_mod

    picture, other = Image.new("RGB", (64, 32)), Image.new("RGB", (64, 32))
    pictures = {id(picture): None, id(other): None}
    with utils_mod._vlm_kept_pictures(pictures):
        sizes = [utils_mod._resize_vlm_images([picture, other], size)[0].size for size in (None, 16)]
        first = utils_mod._resize_vlm_images([Image.new("RGB", (64, 32))], 16)[0]
    assert sizes == [(64, 32), (16, 8)] and first.size == (16, 8)
    assert not pictures


def test_vlm_evaluation_holds_neither_open_files_nor_the_compressed_pictures(monkeypatch, tmp_path):
    _skip_if_mlx_core_was_replaced()
    pytest.importorskip("torchvision")
    import io
    from PIL import Image
    import unsloth_zoo.mlx.utils as utils_mod

    _count_this_file_as_library_code(monkeypatch)
    monkeypatch.setattr(utils_mod, "_vlm_eval_room", lambda: 0)
    Image.new("RGB", (8, 8)).save(tmp_path / "mask.png")
    row = _picture_rows(1)[0]
    data = io.BytesIO()
    row["images"][0].save(data, "PNG")

    class Rows:
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return {**row, "images": [{"bytes": data.getvalue(), "path": None}], "mask": Image.open(tmp_path / "mask.png")}

    def batches(create):
        return create(Rows(), _tiny_qwen_processor(), {"image_token_id": _QWEN_IDS["<|image_pad|>"]}, 1, 128, image_size=100)

    wanted = _batch_values(batches(utils_mod.create_vlm_batches))
    plan = batches(utils_mod.create_vlm_eval_batches)
    assert _batch_values(plan) == wanted == _batch_values(plan)
    assert isinstance(plan._rows[0]["images"][0], Image.Image)
    assert isinstance(plan._rows[0]["mask"], utils_mod._LazyVLMImage)


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_vlm_batch_thread_ends_when_the_step_is_interrupted(error):
    import threading
    import unsloth_zoo.mlx.utils as utils_mod

    started, finished = threading.Event(), []

    class Plan:
        _mru = _ahead = None

        def _is_library_code(self):
            return True

        def batch_index_for_visit(self, visit):
            return visit

        def _collate(self, index, on_thread):
            started.set()
            time.sleep(0.05)
            finished.append(index)
            raise error("in the thread")

    ahead = utils_mod.VLMBatchAhead(Plan())
    ahead.slow = ahead.SLOW_BATCHES
    with pytest.raises(error, match="in the step"):
        with ahead.during_step(4):
            assert started.wait(10)
            raise error("in the step")
    assert finished == [4] and ahead.ready is None and not ahead.usable
    assert not any(thread.name == "unsloth-mlx-vision-batch" for thread in threading.enumerate())


class _FreshPictures:
    """Decodes each picture on each read, as a datasets.Dataset does, and remembers which ones are still in memory."""

    def __init__(self, read, size):
        self.read, self.size, self.seen = read, size, []

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        import weakref
        from PIL import Image
        from unsloth_zoo.mlx.utils import _map_vlm_row

        row = self.read(index)

        def note(value):
            if isinstance(value, Image.Image):
                self.seen.append((weakref.ref(value), value.size))
            return value

        _map_vlm_row(row, note)
        return row

    def alive(self, larger_than):
        return sum(picture() is not None and max(size) > larger_than for picture, size in self.seen)


_PICTURE_ROWS = {
    "column": lambda row, picture: {**row, "images": [picture]},
    "one picture column": lambda row, picture: {**row, "image": picture},
    "inline": lambda row, picture: {"messages": [
        {"role": "user", "content": [{"type": "image", "image": picture}, {"type": "text", "text": "look"}]},
        row["messages"][1]]},
    "twice": lambda row, picture: {"messages": [
        {"role": "user", "content": [{"type": "image", "image": picture}, {"type": "text", "text": "look"},
                                     {"type": "image", "image": picture}]},
        row["messages"][1]]},
    "own size": lambda row, picture: {"messages": [
        {"role": "user", "content": [{"type": "image", "image": picture, "max_pixels": 90 * 90},
                                     {"type": "text", "text": "look"}]},
        row["messages"][1]]},
    "prompt and completion": lambda row, picture: {
        "prompt": row["messages"][:1], "completion": row["messages"][1:], "images": [picture]},
    "prompt and completion as text": lambda row, picture: {
        "prompt": "<|vision_start|> <|image_pad|> <|vision_end|> look", "completion": "3", "images": [picture]},
    "tuple": lambda row, picture: {**row, "images": (picture,)},
    "list in a list": lambda row, picture: {**row, "images": [[picture]]},
    "own size for the column": lambda row, picture: {"images": [picture], "messages": [
        {"role": "user", "content": [{"type": "image", "image": picture}, {"type": "text", "text": "look"},
                                     {"type": "image", "max_pixels": 90 * 90}]},
        row["messages"][1]]},
}
# The batch uses their pictures at the original size, or at a size of their own.
_ROWS_AT_ORIGINAL_SIZE = ("own size", "own size for the column", "tuple", "list in a list")


def _large_picture(index, mode="RGB", size=(260, 200)):
    from PIL import Image

    noise = np.random.RandomState(index).randint(0, 255, (size[1], size[0], 4), dtype=np.uint8)
    return Image.fromarray(noise).convert(mode)


def _picture_plan(dataset, monkeypatch, original=False, **options):
    import unsloth_zoo.mlx.utils as utils_mod

    with monkeypatch.context() as patch:
        if original:
            patch.setattr(utils_mod, "_vlm_rows_at_training_size", lambda image_size: lambda read: read())
        return utils_mod._create_vlm_batch_plan(
            dataset, _tiny_qwen_processor(), {"image_token_id": _QWEN_IDS["<|image_pad|>"]}, 2, 128,
            **{"image_size": 100, **options})


@pytest.mark.parametrize("size, mode, kept", [
    ((260, 200), "RGB", 0), ((260, 200), "RGBA", 0), ((400, 300), "L", 0), ((60, 1500), "RGB", 0),
    ((260, 200), "P", 1), ((260, 200), "1", 1), ((100, 60), "RGB", 1), ((9000, 40), "RGB", 1)])
@pytest.mark.parametrize("shape", list(_PICTURE_ROWS))
def test_vlm_training_keeps_pictures_at_training_size(monkeypatch, shape, size, mode, kept):
    _skip_if_mlx_core_was_replaced()
    pytest.importorskip("torchvision")
    text = _picture_rows(4)

    def read(index):
        return _PICTURE_ROWS[shape]({"messages": text[index]["messages"]}, _large_picture(index, mode, size))

    def values(original):
        dataset = _FreshPictures(read, 4)
        plan = _picture_plan(dataset, monkeypatch, original)
        return dataset.alive(0), [_batch_values(plan) for _ in range(2)] if min(size) > 40 else None

    (alive, wanted), (left, got) = values(True), values(False)
    assert alive == (8 if shape in ("twice", "own size for the column") else 4)
    assert left == (alive if kept or shape in _ROWS_AT_ORIGINAL_SIZE else 0)
    assert got == wanted


@pytest.mark.parametrize("image_size, kept", [(100, 0), ((100, 80), 0), ("max", 4), (lambda image: image, 4)])
def test_vlm_training_shrinks_only_where_the_size_is_known(monkeypatch, image_size, kept):
    _skip_if_mlx_core_was_replaced()
    pytest.importorskip("torchvision")
    rows = _picture_rows(4)
    dataset = _FreshPictures(lambda i: {**rows[i], "images": [_large_picture(i)]}, 4)
    plan = _picture_plan(dataset, monkeypatch, image_size=image_size)
    assert dataset.alive(100) == kept
    assert _batch_values(plan) == _batch_values(_picture_plan(dataset, monkeypatch, True, image_size=image_size))


def test_vlm_training_shrinks_to_the_size_of_the_processor(monkeypatch):
    """Every size of the pair, as Gemma 4 can shrink a picture twice."""
    _skip_if_mlx_core_was_replaced()
    from unsloth_zoo.mlx.utils import _resize_vlm_images, _vlm_rows_at_training_size
    from unsloth_zoo.vlm_tokens import _shrink_to_processor_size
    import functools
    import unsloth_zoo.vlm_tokens as tokens_mod

    def budget(_processor, width, height):
        scale = (100 * 100 / (width * height)) ** 0.5
        return max(16, round(width * scale / 16) * 16), max(16, round(height * scale / 16) * 16)

    monkeypatch.setattr(tokens_mod, "_processor_image_size", budget)
    image_size = functools.partial(_shrink_to_processor_size, types.SimpleNamespace(resample=3))
    smaller = 0
    for number in range(60):
        size = 120 + 13 * number, 700 - 9 * number
        fit = _vlm_rows_at_training_size(image_size)
        picture = fit(lambda: {"image": _large_picture(number, size=size)})["image"]
        smaller += picture.size != size
        wanted, got = (_resize_vlm_images([p], image_size)[0] for p in (_large_picture(number, size=size), picture))
        assert (wanted.size, wanted.tobytes()) == (got.size, got.tobytes())
    assert smaller > 30


def test_vlm_training_leaves_pictures_that_the_dataset_holds(monkeypatch):
    _skip_if_mlx_core_was_replaced()
    pytest.importorskip("torchvision")
    import unsloth_zoo.mlx.utils as utils_mod

    rows = [{**row, "images": [_large_picture(i)]} for i, row in enumerate(_picture_rows(4))]
    resize, calls = utils_mod._resize_vlm_images, []
    monkeypatch.setattr(utils_mod, "_resize_vlm_images", lambda *a: calls.append(1) or resize(*a))
    plan = _picture_plan(rows, monkeypatch)
    assert [row.item["images"][0] for row in plan.rows] == [row["images"][0] for row in rows]
    assert len(calls) == 2  # the first picture only

    # One placeholder for missing pictures does not stop the others.
    text, missing = _picture_rows(4), _large_picture(9)
    dataset = _FreshPictures(lambda i: {**text[i], "images": [missing if i == 2 else _large_picture(i)]}, 4)
    plan = _picture_plan(dataset, monkeypatch)
    assert dataset.alive(100) == 1 and plan.rows[2].item["images"][0] is missing


def test_vlm_training_takes_pictures_that_a_list_decodes_on_each_read():
    from PIL import Image
    from unsloth_zoo.mlx.utils import _vlm_rows_at_training_size

    class Decoded(list):
        def __iter__(self):
            return (Image.new("RGB", (260, 200), color) for color in super().__iter__())

    row = _vlm_rows_at_training_size(100)(lambda: {"images": Decoded(range(30))})
    assert [picture.getpixel((0, 0))[0] for picture in row["images"]] == list(range(30))


@pytest.mark.parametrize("draws", [False, True])
def test_vlm_training_at_training_size_stops_and_resumes(monkeypatch, tmp_path, draws):
    _skip_if_mlx_core_was_replaced()
    pytest.importorskip("torchvision")
    from mlx.utils import tree_flatten
    import unsloth_zoo.mlx.utils as utils_mod
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    rows = _picture_rows(6)

    def train(name, original, resume=None):
        mx.random.seed(0)
        np.random.seed(0)
        model, proc = _tiny_qwen_model(), _tiny_qwen_processor(draws)
        dataset = _FreshPictures(lambda i: {**rows[i], "images": [_large_picture(i)]}, 6)
        with monkeypatch.context() as patch:
            if original:
                patch.setattr(utils_mod, "_vlm_rows_at_training_size", lambda image_size: lambda read: read())
            trainer = MLXTrainer(
                model=model, tokenizer=proc, processor=proc, train_dataset=dataset, args=MLXTrainingConfig(
                    per_device_train_batch_size=1, gradient_accumulation_steps=2, max_steps=6, save_steps=3,
                    logging_steps=1, learning_rate=1e-2, max_seq_length=128, image_size=112, compile=False,
                    use_cce=False, seed=3407, report_to="none", output_dir=str(tmp_path / name)))
            trainer.train(resume_from_checkpoint=resume)
        return trainer._train_loss_history, dict(tree_flatten(model.trainable_parameters()))

    losses, weights = train("before", True)
    assert len(set(losses)) == 6 and train("after", False)[0] == losses
    for name in ("before", "after"):  # "before" is a checkpoint of an older version
        resumed, got = train("resumed", False, str(tmp_path / name / "checkpoint-3"))
        assert resumed == losses
        assert all(mx.array_equal(weights[key], got[key]).item() for key in weights)


def test_vlm_training_reports_a_broken_picture_where_it_did_before(monkeypatch):
    _skip_if_mlx_core_was_replaced()
    pytest.importorskip("torchvision")
    import io
    from PIL import Image

    data = io.BytesIO()
    _large_picture(0).save(data, "PNG")
    rows = _picture_rows(4)

    def read(index):
        blob = data.getvalue()[:20000] if index == 2 else data.getvalue()
        return {**rows[index], "images": [Image.open(io.BytesIO(blob))]}

    errors = []
    for original in (True, False):
        plan = _picture_plan(_FreshPictures(read, 4), monkeypatch, original)
        plan.materialize(0)
        with pytest.raises(Exception) as raised:
            plan.materialize(1)
        errors.append((type(raised.value), str(raised.value)))
    assert errors[0] == errors[1]


@pytest.mark.parametrize("case", ["plain", "compiled", "responses only", "responses only, formatted", "formatted"])
def test_vlm_training_at_training_size_ends_with_the_same_weights(monkeypatch, tmp_path, case):
    _skip_if_mlx_core_was_replaced()
    pytest.importorskip("torchvision")
    datasets = pytest.importorskip("datasets")
    import io
    from mlx.utils import tree_flatten
    import unsloth_zoo.mlx.utils as utils_mod
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig, train_on_responses_only

    def encoded(index):
        data = io.BytesIO()
        _large_picture(index).save(data, "PNG")
        return {"bytes": data.getvalue(), "path": None}

    rows = _picture_rows(5)
    table = datasets.Dataset.from_dict(
        {"messages": [row["messages"] for row in rows], "images": [[encoded(i)] for i in range(5)]},
        features=datasets.Features({
            "messages": [{"role": datasets.Value("string"),
                          "content": [{"type": datasets.Value("string"), "text": datasets.Value("string")}]}],
            "images": [datasets.Image()]}))

    def formatted(row):
        return {**row, "images": [picture.rotate(90 * np.random.randint(4), expand=True) for picture in row["images"]]}

    def train(original):
        mx.random.seed(0)
        np.random.seed(0)
        model, proc = _tiny_qwen_model(), _tiny_qwen_processor()
        with monkeypatch.context() as patch:
            if original:
                patch.setattr(utils_mod, "_vlm_rows_at_training_size", lambda image_size: lambda read: read())
            plans, build = [], utils_mod.FiniteVLMBatchPlan.__init__
            patch.setattr(utils_mod.FiniteVLMBatchPlan, "__init__",
                          lambda self, *a, **k: plans.append(self) or build(self, *a, **k))
            trainer = MLXTrainer(
                model=model, tokenizer=proc, processor=proc, train_dataset=table,
                formatting_func=formatted if "formatted" in case else None,
                args=MLXTrainingConfig(
                    per_device_train_batch_size=2, gradient_accumulation_steps=1, num_train_epochs=3, max_steps=-1,
                    logging_steps=1, learning_rate=1e-2, max_seq_length=128, image_size=112, compile=case == "compiled",
                    use_cce=False, seed=3407, report_to="none", output_dir=str(tmp_path / str(original))))
            if "responses only" in case:
                trainer = train_on_responses_only(
                    trainer, instruction_part="<|im_start|> user", response_part="<|im_start|> assistant")
            trainer.train()
        sizes = {picture.size for row in plans[0].rows for picture in row.item["images"]}
        return sizes, trainer._train_loss_history, dict(tree_flatten(model.trainable_parameters()))

    (large, wanted, weights), (small, losses, got) = train(True), train(False)
    assert max(max(size) for size in large) == 260 and max(max(size) for size in small) == 112
    assert len(set(losses)) == 9 and losses == wanted
    assert all(mx.array_equal(weights[name], got[name]).item() for name in weights)
