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

import random
import types

import pytest

mx = pytest.importorskip("mlx.core")
keep = pytest.importorskip("unsloth_zoo.mlx._keep_layers")

from mlx_simulation import mlx_is_simulated

real_mlx = pytest.mark.skipif(mlx_is_simulated(), reason="needs real mlx, not the simulation shim")

SIZES = (1024, 16, 2048, 1024, 12 * 3072)


@pytest.fixture
def machine(monkeypatch):
    state = types.SimpleNamespace(active=2.0e9, peak=2.0e9)
    monkeypatch.setattr(keep.mx, "get_active_memory", lambda: state.active)
    monkeypatch.setattr(keep._PEAK, "before", 0)
    monkeypatch.setattr(keep, "_get_peak_memory", lambda: state.peak)
    monkeypatch.setattr(keep, "_reset_peak_memory", lambda: setattr(state, "peak", state.active))
    monkeypatch.setattr(keep.mx, "get_peak_memory", keep.mx.get_peak_memory)
    monkeypatch.setattr(keep.mx, "reset_peak_memory", keep.mx.reset_peak_memory)
    return state


def _run(state, planner, shapes, layer_bytes, rest=8e8, extra=0.0):
    kept, over = [], 0.0
    for step, shape in enumerate(shapes):
        layer = shape[0] * shape[1] * layer_bytes
        kept.append(planner.choose(shape, len(shapes) - step))
        need = state.active + rest + layer
        state.peak = max(state.peak, need + kept[-1] * layer)
        over = max(over, state.peak - max(planner.budget, need))
        planner.observe(shape)
    return kept, over


def test_a_dense_text_model_keeps_layers_from_its_first_step(machine):
    kept, over = _run(machine, keep.KeepLayers(28, "auto", 12e9, 16, SIZES), [(2, 601, 0)] * 40, 6e4)
    assert kept == [28] * 40 and over <= 0
    kept, over = _run(machine, keep.KeepLayers(28, "auto", 3.0e9, 16, SIZES), [(2, 601, 0)] * 40, 6e4)
    assert max(kept) < 14 and over <= 0


def test_a_measured_model_starts_checkpointed_and_never_passes_the_budget(machine):
    shapes = [(2, 32 * random.Random(i).randint(2, 40) + 1, 0) for i in range(60)]
    for budget in (3.2e9, 5e9, 9e9):
        for layer_bytes in (4e4, 2e5):
            planner = keep.KeepLayers(28, "auto", budget, 16)
            kept, over = _run(machine, planner, shapes, layer_bytes)
            assert kept[0] == 0 and over <= 0
    assert max(kept) > 14


def test_an_estimate_too_low_is_corrected_by_the_first_peak(machine):
    planner = keep.KeepLayers(28, "auto", 6e9, 16, SIZES)
    kept, _ = _run(machine, planner, [(2, 601, 0)] * 40, 3e5)
    assert kept[1] < kept[0] and machine.active + 8e8 + (kept[1] + 1) * 1202 * 3e5 < 6e9 * 1.15


def test_a_batch_short_enough_to_store_its_scores_needs_more_than_a_longer_one(machine):
    long, short = (2, 2048, 0), (2, 2047, 0)
    planner = keep.KeepLayers(28, "auto", 60e9, 16)
    planner.layer = 4e8
    assert planner._layer_at(planner.layer, long, short) > planner.layer + 4 * 16 * 2 * 2046 ** 2
    planner = keep.KeepLayers(28, "auto", 60e9)
    kept, over = _run(machine, planner, [long] * 5 + [short] * 40, 6e4)
    assert set(kept[5:]) == {0} and over <= 0


def test_the_first_estimate_of_long_rows_counts_scores_and_the_measurement_raises_it(machine):
    first = [keep.KeepLayers(28, "auto", 12e9, 16, SIZES).choose((2, width, 0), 40) for width in (2046, 2047, 2048, 4096)]
    assert first == sorted(first, reverse=True) and first[0] > first[-1]
    kept, over = _run(machine, keep.KeepLayers(28, "auto", 12e9, 16, SIZES), [(2, 2048, 0)] * 40, 6e4)
    assert kept[0] < kept[-1] and over <= 0


def test_a_measured_bound_too_low_is_raised(machine):
    planner = keep.KeepLayers(28, "auto", 9e9, 16)
    _run(machine, planner, [(2, 601, 0)] * 40, 4e4)
    before = planner.kept[(2, 601, 0)]
    kept, _ = _run(machine, planner, [(2, 601, 0)] * 5, 3e5)
    assert kept[0] == before > kept[1] and machine.active + 8e8 + (kept[1] + 1) * 1202 * 3e5 < 9e9 * 1.15


@real_mlx
@pytest.mark.parametrize("sizes", [None, SIZES])
def test_a_batch_that_shares_its_prompt_does_not_set_the_bound_for_one_that_does_not(machine, sizes):
    ids, shape = mx.zeros((4, 601), mx.int32), (4, 601, 0)
    batch = (ids, mx.zeros((4, 2)), None, mx.zeros((1, 512), mx.int32))
    ratio = keep.shared_prompt_ratio(batch)
    assert ratio == pytest.approx(2404 / (512 + 4 * 89))
    assert keep.shared_prompt_ratio((ids, batch[1], ids)) == keep.shared_prompt_ratio({"input_ids": ids}) == 1
    planner, layer = keep.KeepLayers(28, "auto", 9e9, 16, sizes), 2404 * 1.5e5
    for step in range(20):
        kept = planner.choose(shape, 60 - step)
        machine.peak = machine.active + 8e8 + (1 + kept) * layer / ratio
        planner.observe(shape, ratio)
    kept = planner.choose(shape, 40)
    assert (kept > 0 or sizes is None) and machine.active + 8e8 + (1 + kept) * layer <= 9e9


@real_mlx
def test_the_estimate_counts_trained_weights_and_needs_half_precision():
    import mlx.nn as nn

    first = [keep.KeepLayers(28, "auto", 12e9, 16, SIZES, trained) for trained in (0, 3e9)]
    for planner in first:
        planner._estimate((2, 601, 0))
    assert first[1].rest - first[0].rest == 3e9
    layer = nn.Linear(4, 8, bias=False)
    assert keep.trained_bytes(layer) == 32 * 16 and keep.computes_in_fp32(layer)
    layer.set_dtype(mx.bfloat16)
    layer.lora_a, layer.norm = mx.zeros((4, 2)), nn.RMSNorm(4)
    assert not keep.computes_in_fp32(layer)


def test_settings_and_short_runs(machine, monkeypatch):
    for value, expected in (("0", 0), ("3", 3), ("max", "max"), ("", "auto"), ("AUTO", "auto")):
        monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS", value)
        assert keep.keep_layers_setting() == expected
    monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS", "many")
    with pytest.warns(UserWarning, match="ignored"):
        assert keep.keep_layers_setting() == "auto"
    assert keep.KeepLayers(28, "max").choose((2, 9, 0), 1) == 28 and keep.KeepLayers(2, 3).choose((2, 9, 0), 1) == 2
    assert keep.KeepLayers(28, "auto", None).fixed == 0
    assert keep.KeepLayers(28, "auto", 12e9, 16, SIZES).choose((2, 601, 0), 3) == 0


def test_a_step_peak_leaves_the_users_peak_counter_as_it_was(machine):
    machine.peak = 5e9
    peak = keep._Peak()
    peak.get, peak.reset = peak.get, peak.reset
    peak.restart()
    assert machine.peak == machine.active and keep.mx.get_peak_memory() == 5e9
    machine.peak = 6e9
    assert keep.mx.get_peak_memory() == 6e9
    keep.mx.reset_peak_memory()
    assert keep.mx.get_peak_memory() == machine.active


def test_only_dense_text_models_are_estimated():
    dense = dict(model_type="qwen3", hidden_size=1024, num_attention_heads=16, num_key_value_heads=8, head_dim=128, intermediate_size=3072)
    assert keep.layer_sizes(dense) == SIZES
    assert keep.layer_sizes({**dense, "num_experts": 8}) is keep.layer_sizes({"text_config": dense}) is None
    assert keep.layer_sizes({**dense, "model_type": "mamba"}) is keep.layer_sizes({"model_type": "llama"}) is keep.layer_sizes(None) is None


@pytest.mark.parametrize("config, rows, width, held", [  # bytes one kept layer held on an M1, per token
    (dict(model_type="qwen3", hidden_size=1024, num_attention_heads=16, num_key_value_heads=8, head_dim=128, intermediate_size=3072), 2, 500, 78_280),
    (dict(model_type="llama", hidden_size=2048, num_attention_heads=32, num_key_value_heads=8, intermediate_size=8192), 2, 500, 183_700),
    (dict(model_type="gemma3_text", hidden_size=1152, num_attention_heads=4, num_key_value_heads=1, head_dim=256, intermediate_size=6912), 2, 500, 182_660),
    (dict(model_type="qwen3", hidden_size=2560, num_attention_heads=32, num_key_value_heads=8, head_dim=128, intermediate_size=9728), 2, 500, 219_450),
])
def test_the_estimate_is_above_what_layers_held(config, rows, width, held):
    planner = keep.KeepLayers(28, "auto", 12e9, None, keep.layer_sizes(config))
    planner._estimate((rows, width, 0))
    assert held < planner.layer / (rows * width) < 2 * held


@real_mlx
def test_media_needs_its_own_measurement(machine):
    planner = keep.KeepLayers(28, "auto", 12e9, 16)
    _run(machine, planner, [(2, 601, 0)] * 3, 6e4)
    assert planner.choose((2, 601, 10**6), 40) == 0
    batch = {"input_ids": mx.zeros((2, 7), mx.int32), "pixel_values": mx.zeros((3, 100)), "attention_mask": mx.zeros((2, 7))}
    assert keep.batch_shape(batch) == keep.batch_shape((batch, None)) == (2, 7, 300)
    assert keep.batch_shape((mx.zeros((2, 7), mx.int32), None)) == (2, 7, 0)
    assert keep.batch_shape((mx.zeros((2, 7), mx.int32), None, batch)) == (2, 7, 300)


@real_mlx
@pytest.mark.parametrize("compiled", [False, True])
def test_kept_layers_change_no_loss_or_gradient(compiled):
    pytest.importorskip("mlx_lm")
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models import llama
    from unsloth_zoo.mlx import utils

    mx.random.seed(0)
    model = llama.Model(llama.ModelArgs(model_type="llama", hidden_size=32, num_hidden_layers=4, intermediate_size=64,
                                        num_attention_heads=4, rms_norm_eps=1e-5, vocab_size=64))
    ids, calls = mx.random.randint(0, 64, (2, 9)), []
    layer_class, original = type(model.layers[0]), type(model.layers[0]).__call__
    layer_class.__call__ = lambda self, *args, **kwargs: (calls.append(self._unsloth_layer_index), original(self, *args, **kwargs))[1]

    def step(kept):
        with utils.checkpointed_layers(4 - kept):
            return nn.value_and_grad(model, lambda: nn.losses.cross_entropy(model(ids[:, :-1]), ids[:, 1:]).mean())()

    utils.apply_gradient_checkpointing(model)
    try:
        run = mx.compile(step, inputs=[model.state], outputs=[model.state]) if compiled else step
        results = {}
        for kept in (0, 1, 4):
            calls.clear()
            loss, grads = run(kept)
            mx.eval(loss, grads)
            assert sorted(calls) == sorted([*range(4), *range(4 - kept)])
            results[kept] = [loss, *(value for _, value in tree_flatten(grads))]
    finally:
        utils.remove_gradient_checkpointing(model)
        layer_class.__call__ = original
    for kept in (1, 4):
        assert all(mx.allclose(a, b, rtol=1e-5, atol=1e-7).item() for a, b in zip(results[0], results[kept]))


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Apple Silicon Metal")
@pytest.mark.parametrize("use_cce", [True, False])
def test_the_trainer_keeps_layers_within_the_budget(monkeypatch, tmp_path, use_cce):
    pytest.importorskip("mlx_lm")
    from unsloth_zoo.mlx import trainer as trainer_module
    from unsloth_zoo.mlx.loader import FastMLXModel

    budget, losses = 3e9, []
    monkeypatch.setattr(trainer_module, "memory_budget", lambda limit: budget)
    for setting in ("0", "auto"):
        monkeypatch.setenv("UNSLOTH_GC_KEEP_LAYERS", setting)
        model, tokenizer = FastMLXModel.from_pretrained("mlx-community/SmolLM-135M-Instruct-4bit", max_seq_length=256)
        model = FastMLXModel.get_peft_model(model, r=8, lora_alpha=16, lora_dropout=0, random_state=3407,
                                            use_gradient_checkpointing="unsloth")
        trainer = trainer_module.MLXTrainer(
            model=model, tokenizer=tokenizer, train_dataset=[{"text": "one two three four " * 40}] * 32,
            args=trainer_module.MLXTrainingConfig(
                per_device_train_batch_size=2, max_steps=16, learning_rate=5e-4, logging_steps=1, seed=3407,
                output_dir=str(tmp_path / setting), report_to="none", use_cce=use_cce, gradient_checkpointing=True))
        mx.reset_peak_memory()
        trainer.train()
        losses.append(trainer._train_loss_history)
    planner = trainer._keep_layers
    assert (planner.sizes is not None) == use_cce
    assert max(planner.kept.values()) > 0 and mx.get_peak_memory() < budget
    assert losses[0] == pytest.approx(losses[1], rel=1e-3)
