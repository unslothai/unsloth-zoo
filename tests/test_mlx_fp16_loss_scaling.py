# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import types

import pytest

mx = pytest.importorskip("mlx.core")
if "mlx_simulation" in str(getattr(mx, "__file__", "")):
    pytest.skip("requires real MLX runtime", allow_module_level=True)

import mlx.nn as nn
from mlx.utils import tree_flatten

import unsloth_zoo.mlx.trainer as trainer_mod
import unsloth_zoo.mlx.utils as mlx_utils


_NAN_TOKEN = 62


class _TinyLM(nn.Module):
    def __init__(self, compute=mx.float16, dim=8):
        super().__init__()
        self.embed = nn.Embedding(64, dim)
        self.drop = nn.Dropout(0.1)
        self.proj = nn.Linear(dim, 64, bias=False)
        self.frozen_norm = mx.ones((dim,), dtype=compute)
        self.compute = compute
        self._config = {"model_type": "tiny"}
        self.freeze(keys=["frozen_norm"])

    def __call__(self, input_ids):
        h = self.embed(input_ids)
        h = mx.where((input_ids == _NAN_TOKEN)[..., None], mx.array(float("nan"), h.dtype), h)
        h = self.drop(h.astype(self.compute) * self.frozen_norm)
        return h @ self.proj.weight.astype(self.compute).T


_CLIPS = {
    "none": dict(max_grad_norm=0.0, max_grad_leaf_norm=0.0),
    "leaf": dict(max_grad_norm=0.0, max_grad_leaf_norm=1.0),
    "global": dict(max_grad_norm=1.0, max_grad_leaf_norm=0.0),
    "value_leaf": dict(max_grad_norm=0.0, max_grad_leaf_norm=1.0, max_grad_value=1.0),
}


def _batches(firsts, width=10):
    # A plain list of batches would never compile.
    rows = [mlx_utils._FiniteTextRow(tuple(range(first, first + width)), offset=0) for first in firsts]
    return mlx_utils.FiniteTextBatchPlan(rows, [(i,) for i in range(len(rows))], max_seq_length=64, pad_id=0)


def _trainer(out_dir, steps, compile_, save_steps=0, clip="none", compute=mx.float16, accum=1, dim=8, firsts=None,
             **config):
    mx.random.seed(0)
    args = trainer_mod.MLXTrainingConfig(
        max_steps=steps, gradient_accumulation_steps=accum, logging_steps=1, save_steps=save_steps,
        learning_rate=1e-2, warmup_steps=0, use_cce=False, compile=compile_, gradient_checkpointing=False,
        cast_norm_output_to_input_dtype=False, disable_memory_limits=True, output_dir=str(out_dir),
        **_CLIPS[clip], **config,
    )
    trainer = trainer_mod.MLXTrainer(_TinyLM(compute, dim), types.SimpleNamespace(pad_token_id=0, eos_token_id=2),
                                     [{"text": f"row {i}"} for i in range(4)], args=args)
    trainer._prepare_data = lambda _is_vlm: (_batches(firsts or [1] * (steps * accum)), None)
    trainer.save_model = lambda *_a, **_kw: None
    train = trainer.train

    def checked(**kw):
        result = train(**kw)
        assert (result["compile_scope"] == "full_step") == compile_
        return result

    trainer.train = checked
    return trainer


def _optimizer_state(trainer):
    return dict(tree_flatten(trainer.callback_handler.optimizer.state))


def _same(a, b):
    return a.keys() == b.keys() and all(mx.array_equal(a[k], b[k]).item() for k in a)


def _record_fits(monkeypatch):
    """The scale before and after each batch that may search for one."""
    scales, fit = [], trainer_mod._Float16LossScaler.fit

    def recorded(self, *args):
        before = self.state_dict()["scale"]
        out = fit(self, *args)
        scales.append((before, self.state_dict()["scale"]))
        return out

    monkeypatch.setattr(trainer_mod._Float16LossScaler, "fit", recorded)
    return scales


def _params(trainer):
    return {k: mx.array(v) for k, v in tree_flatten(trainer.model.trainable_parameters())}


@pytest.fixture
def cpu():
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(old)


@pytest.fixture(params=["fused", "snapshot"])
def gate(request, monkeypatch):
    if request.param == "snapshot":
        monkeypatch.setattr(trainer_mod, "_donate_optimizer_state", lambda optimizer: optimizer)
    return request.param


@pytest.fixture
def init_scale(monkeypatch):
    def set_scale(value, tries=None):
        if tries is not None:
            monkeypatch.setattr(trainer_mod._Float16LossScaler, "first_step_tries", tries)
        defaults = trainer_mod._Float16LossScaler.__init__.__defaults__
        monkeypatch.setattr(trainer_mod._Float16LossScaler.__init__, "__defaults__", (value, *defaults[1:]))
    return set_scale


@pytest.mark.parametrize("compute, config, on", [
    (mx.float16, {}, True), (mx.bfloat16, {}, False), (mx.float32, {}, False),
    (mx.float16, {"fp16_loss_scaling": False}, False), (mx.bfloat16, {"fp16_loss_scaling": True}, True)])
def test_loss_scaling_follows_the_compute_dtype(cpu, tmp_path, compute, config, on):
    trainer = _trainer(tmp_path, 1, False, compute=compute, **config)
    trainer.train()
    assert (trainer._fp16_loss_scaler is not None) == on


@pytest.mark.parametrize("accum", [1, 2])
@pytest.mark.parametrize("clip", sorted(_CLIPS))
@pytest.mark.parametrize("compile_", [False, True])
def test_overflow_step_is_skipped(cpu, gate, init_scale, tmp_path, compile_, clip, accum):
    init_scale(2.0 ** 24, tries=0)
    trainer = _trainer(tmp_path, 1, compile_, clip=clip, accum=accum)
    before = _params(trainer)
    trainer.train()
    after = _params(trainer)
    assert all(mx.array_equal(before[k], after[k]).item() for k in before)
    assert trainer.callback_handler.optimizer.state["step"].item() == 0
    assert trainer._fp16_loss_scaler.state_dict() == {"scale": 2.0 ** 23, "good_steps": 0, "skipped": 1}


def test_skipped_update_keeps_packed_8bit_moment(cpu):
    from unsloth_zoo.mlx.optimizers_quantized import QuantizedMomentAdamW
    opt = trainer_mod._donate_optimizer_state(QuantizedMomentAdamW(learning_rate=1e-2))
    params = {"w": mx.random.normal((64, 128))}
    opt.init(params)
    opt._unsloth_update_gate = mx.array(True)
    params = opt.apply_gradients({"w": mx.random.normal((64, 128))}, params)
    mx.eval(params, opt.state)
    m_before = [mx.array(a) for a in opt.state["w"]["m"]]
    v_before, w_before = mx.array(opt.state["w"]["v"]), mx.array(params["w"])
    assert isinstance(opt.state["w"]["m"], (list, tuple))
    opt._unsloth_update_gate = mx.array(False)
    params = opt.apply_gradients({"w": mx.full((64, 128), float("inf"))}, params)
    mx.eval(params, opt.state)
    assert all(mx.array_equal(a, b).item() for a, b in zip(opt.state["w"]["m"], m_before))
    assert mx.array_equal(opt.state["w"]["v"], v_before).item()
    assert mx.array_equal(params["w"], w_before).item()


@pytest.mark.parametrize("gate_on", [True, False])
def test_gate_reads_a_resumed_per_row_packed_moment(cpu, gate_on):
    from unsloth_zoo.mlx.optimizers_quantized import QuantizedMomentAdamW
    opt = trainer_mod._donate_optimizer_state(QuantizedMomentAdamW(learning_rate=1e-2))
    params = {"w": mx.random.normal((64, 128))}
    opt.init(params)
    m = mx.random.normal((64, 128)) * 1e-3
    opt.state["w"]["m"] = list(mx.quantize(m, group_size=opt.group_size, bits=opt.bits))
    opt.state["w"]["v"] = mx.full((64, 128), 1e-6)
    legacy = opt._unpack(opt.state["w"]["m"], (64, 128))
    opt._unsloth_update_gate = mx.array(gate_on)
    params = opt.apply_gradients({"w": mx.random.normal((64, 128))}, params)
    mx.eval(params, opt.state)
    kept = mx.allclose(opt._unpack(opt.state["w"]["m"], (64, 128)), legacy, atol=5e-5).item()
    assert kept is (not gate_on)


@pytest.mark.parametrize("gate_on", [True, False])
def test_snapshot_restore_reads_a_resumed_per_row_packed_moment(cpu, gate_on):
    from unsloth_zoo.mlx.optimizers_quantized import QuantizedMomentAdamW
    opt = QuantizedMomentAdamW(learning_rate=1e-2)
    params = {"w": mx.random.normal((64, 128))}
    opt.init(params)
    opt.state["w"]["m"] = list(mx.quantize(mx.random.normal((64, 128)) * 1e-3, group_size=opt.group_size, bits=opt.bits))
    opt.state["w"]["v"] = mx.full((64, 128), 1e-6)
    legacy = opt._unpack(opt.state["w"]["m"], (64, 128))
    snapshot = trainer_mod._shallow_tree_copy(opt.state)
    opt.apply_gradients({"w": mx.random.normal((64, 128))}, params)
    trainer_mod._select_tree_inplace(mx.array(gate_on), opt.state, snapshot, opt)
    mx.eval(opt.state)
    kept = mx.allclose(opt._unpack(opt.state["w"]["m"], (64, 128)), legacy, atol=5e-5).item()
    assert kept is (not gate_on)


class _MixedPrecisionLM(nn.Module):
    """float16 embedding, packed uint8 linears and many fp32 norms, like an MXFP4 model after training's norm cast."""

    def __init__(self):
        super().__init__()
        self.embed = mx.zeros((8, 64), dtype=mx.float16)
        self.layers = [{"input_layernorm": {"weight": mx.ones((64,))}, "post_attention_layernorm": {"weight": mx.ones((64,))},
                        "proj": {"weight": mx.zeros((64, 32), dtype=mx.uint8)}} for _ in range(8)]
        self.lora = nn.Linear(64, 8)
        self.freeze(keys=["embed", "layers"])


def test_float16_detection_ignores_fp32_norms():
    assert trainer_mod._model_computes_in_float16(_MixedPrecisionLM())


@pytest.mark.parametrize("master, on", [("embedding", True), ("linear_head", False), (None, False)])
def test_float16_detection_honors_full_module_output_cast(master, on):
    from unsloth_zoo.mlx.loader import _cast_embedding_output
    model = _MixedPrecisionLM()
    model.embed = nn.Embedding(8, 64)
    if master is not None:
        # A plain Linear head gets the dtype mark but no output cast, so the decoder keeps the base dtype.
        _cast_embedding_output(model.embed if master == "embedding" else model.lora, mx.float16)
    model.freeze(keys=["layers"])
    assert trainer_mod._model_computes_in_float16(model) is on


def test_scale_backs_off_below_one():
    scaler = trainer_mod._Float16LossScaler(init_scale=1.0)
    scaler.advance(mx.array(False))
    assert scaler.state_dict()["scale"] == 0.5


@pytest.mark.parametrize("clip", sorted(_CLIPS))
@pytest.mark.parametrize("compile_", [False, True])
def test_clean_steps_update(cpu, gate, init_scale, tmp_path, compile_, clip):
    init_scale(1024.0)
    trainer = _trainer(tmp_path, 3, compile_, clip=clip)
    before = _params(trainer)
    trainer.train()
    after = _params(trainer)
    assert not all(mx.array_equal(before[k], after[k]).item() for k in before)
    assert all(mx.all(mx.isfinite(v)).item() for v in after.values())
    assert trainer._fp16_loss_scaler.state_dict() == {"scale": 1024.0, "good_steps": 3, "skipped": 0}


@pytest.mark.parametrize("compile_", [False, True])
def test_skips_back_off_until_training_resumes(cpu, gate, init_scale, tmp_path, compile_):
    init_scale(2.0 ** 24, tries=0)
    trainer = _trainer(tmp_path, 12, compile_)
    before = _params(trainer)
    trainer.train()
    after = _params(trainer)
    ls = trainer._fp16_loss_scaler.state_dict()
    assert 1 <= ls["skipped"] < 12 and ls["scale"] < 2.0 ** 24
    assert not all(mx.array_equal(before[k], after[k]).item() for k in before)
    assert all(mx.all(mx.isfinite(v)).item() for v in after.values())


def test_skipped_updates_hold_the_lr_schedule(cpu, init_scale, tmp_path, monkeypatch):
    init_scale(2.0 ** 24, tries=0)
    trainer = _trainer(tmp_path, 8, False)
    seen, set_lr = [], trainer._set_optimizer_lr_for_step
    monkeypatch.setattr(trainer, "_set_optimizer_lr_for_step", lambda opt, step: (seen.append(step), set_lr(opt, step)))
    trainer.train()
    skipped = trainer._fp16_loss_scaler.state_dict()["skipped"]
    assert 1 <= skipped < 8 and seen[:2] == [seen[0], seen[0]]
    assert seen[-1] == seen[0] + 7 - skipped


@pytest.mark.parametrize("accum", [1, 3])
@pytest.mark.parametrize("clip", sorted(_CLIPS))
@pytest.mark.parametrize("compile_", [False, True])
def test_no_batch_is_lost_while_the_scale_is_found(cpu, gate, init_scale, tmp_path, compile_, clip, accum):
    init_scale(2.0 ** 24)
    found = _trainer(tmp_path / "a", 4, compile_, clip=clip, accum=accum)
    seen, set_lr = [], found._set_optimizer_lr_for_step
    found._set_optimizer_lr_for_step = lambda opt, step: (seen.append(step), set_lr(opt, step))
    found.train()
    key, scale = mx.random.state[0].tolist(), found._fp16_loss_scaler.state_dict()
    assert scale["skipped"] == 0 and scale["good_steps"] == 4 and scale["scale"] < 2.0 ** 24
    assert seen == [seen[0] + i for i in range(4)]
    # The same run as one that knew the scale from the start, also in its random numbers.
    init_scale(scale["scale"], tries=0)
    known = _trainer(tmp_path / "b", 4, compile_, clip=clip, accum=accum)
    known.train()
    assert known._fp16_loss_scaler.state_dict() == scale and mx.random.state[0].tolist() == key
    assert _same(_params(found), _params(known)) and _same(_optimizer_state(found), _optimizer_state(known))


@pytest.mark.parametrize("compile_", [False, True])
def test_micro_batches_that_fit_at_different_scales_keep_their_weight(cpu, init_scale, tmp_path, monkeypatch, compile_):
    def run(name):
        trainer = _trainer(tmp_path / name, 1, compile_, accum=3, firsts=[1, 40, 20])
        trainer.model.embed.weight[40:50] *= 256.0
        trainer.train()
        return trainer

    init_scale(2.0 ** 24)
    scales = _record_fits(monkeypatch)
    found = run("a")
    first, second, third = scales
    assert first[1] > second[1] == third[1] and found._fp16_loss_scaler.state_dict()["skipped"] == 0
    init_scale(second[1], tries=0)
    known = run("b")
    # Powers of two scale float16 gradients exactly, down to its subnormals.
    a, b = _optimizer_state(found), _optimizer_state(known)
    assert a.keys() == b.keys() and any(mx.any(v != 0).item() for k, v in a.items() if k.endswith(".m"))
    assert all(mx.allclose(a[k], b[k], rtol=1e-3, atol=1e-7).item() for k in a)


@pytest.mark.parametrize("compile_", [False, True])
def test_only_batches_before_the_first_update_search(cpu, init_scale, tmp_path, monkeypatch, compile_):
    init_scale(1024.0)
    scales = _record_fits(monkeypatch)
    _trainer(tmp_path / "a", 4, compile_, accum=2).train()
    assert scales == [(1024.0, 1024.0)] * 2
    for compute in (mx.bfloat16, mx.float32):
        _trainer(tmp_path / str(compute), 4, compile_, compute=compute).train()
    assert len(scales) == 2


def test_the_search_needs_no_more_memory_than_a_step(cpu, init_scale, tmp_path):
    init_scale(2.0 ** 24)
    trainer = _trainer(tmp_path, 3, True, dim=8192)
    peaks = []
    trainer.add_step_callback(lambda *a, **k: (peaks.append(mx.get_peak_memory()), mx.reset_peak_memory()))
    mx.eval(trainer.model.parameters())
    mx.reset_peak_memory()
    held = mx.get_active_memory()
    trainer.train()
    assert peaks[0] - held < 1.2 * (peaks[2] - held), peaks


def test_a_compiled_step_that_fails_searches_eagerly(cpu, init_scale, tmp_path, monkeypatch):
    def broken(fn, *_a, **_kw):
        def call(*args):
            raise RuntimeError("[compile] broken")
        return call

    init_scale(2.0 ** 24)
    monkeypatch.setattr(trainer_mod, "compile_step", broken)
    trainer = _trainer(tmp_path, 4, False)
    trainer.args.compile = True
    trainer.train()
    state = trainer._fp16_loss_scaler.state_dict()
    assert state["skipped"] == 0 and state["good_steps"] == 4


@pytest.mark.parametrize("compile_", [False, True])
def test_a_nan_batch_is_skipped_as_before(cpu, init_scale, tmp_path, compile_):
    runs = []
    for tries in (0, 12):
        init_scale(1024.0, tries=tries)
        trainer = _trainer(tmp_path / str(tries), 4, compile_, firsts=[_NAN_TOKEN - 8, 1, 1, 1])
        seen, set_lr = [], trainer._set_optimizer_lr_for_step
        trainer._set_optimizer_lr_for_step = lambda opt, step: (seen.append(step), set_lr(opt, step))
        trainer.train()
        runs.append((trainer._fp16_loss_scaler.state_dict(), mx.random.state[0].tolist(), seen, trainer))
    assert runs[0][:3] == runs[1][:3] and runs[0][0] == {"scale": 512.0, "good_steps": 3, "skipped": 1}
    assert _same(_params(runs[0][3]), _params(runs[1][3]))
    assert _same(_optimizer_state(runs[0][3]), _optimizer_state(runs[1][3]))


def test_a_batch_no_scale_helps_is_skipped_as_before(cpu, init_scale, tmp_path):
    runs = []
    for tries in (0, 2):
        init_scale(2.0 ** 24, tries=tries)
        trainer = _trainer(tmp_path / str(tries), 12, False)
        trainer.train()
        runs.append((trainer._fp16_loss_scaler.state_dict(), _params(trainer)))
    assert runs[0][0] == runs[1][0] and runs[0][0]["skipped"] > 2
    assert all(mx.array_equal(runs[0][1][k], runs[1][1][k]).item() for k in runs[0][1])


def test_resume_matches_an_uninterrupted_run(cpu, init_scale, tmp_path, monkeypatch):
    init_scale(2.0 ** 24, tries=0)
    straight = _trainer(tmp_path / "a", 8, False)
    straight.train()
    _trainer(tmp_path / "b", 8, False, save_steps=4).train()
    ckpt = tmp_path / "b" / "checkpoint-4"
    assert "loss_scale" in json.loads((ckpt / "trainer_state.json").read_text())
    init_scale(2.0 ** 24, tries=12)
    scales = _record_fits(monkeypatch)
    resumed = _trainer(tmp_path / "c", 8, False)
    resumed.train(resume_from_checkpoint=str(ckpt))
    assert not scales  # the saved scale is kept
    assert resumed._fp16_loss_scaler.state_dict() == straight._fp16_loss_scaler.state_dict()
    a, c = _params(straight), _params(resumed)
    assert all(mx.allclose(a[k], c[k]).item() for k in a)


@pytest.mark.parametrize("compute, config, off", [
    (mx.float16, {}, True), (mx.bfloat16, {}, False), (mx.bfloat16, {"fp16_loss_scaling": True}, False)])
def test_fp32_route_is_off_only_while_fp16_loss_scaling_trains(cpu, tmp_path, compute, config, off):
    seen = []
    trainer = _trainer(tmp_path, 2, False, compute=compute, **config)
    trainer.add_step_callback(lambda *a, **k: seen.append(mlx_utils._MLX_LOSS_SCALED_TRAINING.get()))
    trainer.train()
    assert seen == [off, off]
    assert mlx_utils._MLX_LOSS_SCALED_TRAINING.get() is False


_DDP_SCRIPT = r"""
import json, sys, types
from pathlib import Path
import mlx.core as mx, mlx.nn as nn
from mlx.utils import tree_flatten
import unsloth_zoo.mlx.trainer as trainer_mod

class TinyLM(nn.Module):
    def __init__(self):
        super().__init__(); self.embed = nn.Embedding(64, 8); self.proj = nn.Linear(8, 64, bias=False)
        self._config = {"model_type": "tiny"}
    def __call__(self, input_ids):
        return self.embed(input_ids).astype(mx.float16) @ self.proj.weight.astype(mx.float16).T

defaults = trainer_mod._Float16LossScaler.__init__.__defaults__
trainer_mod._Float16LossScaler.__init__.__defaults__ = (2.0 ** 24, *defaults[1:])
world = mx.distributed.init()
mx.random.seed(0)
rank = int(world.rank())
ids = mx.array([list(range(1 + rank, 11 + rank))], dtype=mx.int32)
batches = [(ids, mx.array([[0, 9]], dtype=mx.int32), None) for _ in range(8)]
args = trainer_mod.MLXTrainingConfig(
    max_steps=8, gradient_accumulation_steps=1, logging_steps=1, save_steps=0, learning_rate=1e-2, warmup_steps=0,
    use_cce=False, compile=sys.argv[2] == "1", gradient_checkpointing=False, cast_norm_output_to_input_dtype=False,
    max_grad_norm=0.0, max_grad_leaf_norm=0.0, disable_memory_limits=True, fp16_loss_scaling=True,
    output_dir=str(Path(sys.argv[1], "out")))
trainer = trainer_mod.MLXTrainer(TinyLM(), types.SimpleNamespace(pad_token_id=0, eos_token_id=2), [{"text": "x"}] * 4,
                                 args=args)
trainer._prepare_data = lambda _is_vlm: (list(batches), None)
trainer.save_model = lambda *_a, **_kw: None
trainer.train()
params = {k: v.astype(mx.float32).sum().item() for k, v in tree_flatten(trainer.model.trainable_parameters())}
Path(sys.argv[1], f"rank{rank}.json").write_text(json.dumps(
    {"size": int(world.size()), "ls": trainer._fp16_loss_scaler.state_dict(), "params": params}))
"""


@pytest.mark.parametrize("compile_", [False, True])
def test_ddp_ranks_skip_together(tmp_path, compile_):
    # The skip check sees summed grads, so every rank skips the same steps.
    import subprocess
    import sys
    from pathlib import Path

    launcher = Path(sys.executable).with_name("mlx.launch")
    if not launcher.exists():
        pytest.skip("mlx.launch not found beside current Python executable")
    script = tmp_path / "ddp_loss_scale.py"
    script.write_text(_DDP_SCRIPT, encoding="utf-8")
    env = os.environ.copy()
    repo_root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = str(repo_root) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [str(launcher), "-n", "2", "--backend", "ring", "--cwd", str(repo_root),
           sys.executable, str(script), str(tmp_path), "1" if compile_ else "0"]
    proc = subprocess.run(cmd, capture_output=True, env=env, text=True, timeout=180)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ranks = [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in (0, 1)]
    assert [r["size"] for r in ranks] == [2, 2]
    assert ranks[0]["ls"] == ranks[1]["ls"], ranks
    assert 1 <= ranks[0]["ls"]["skipped"] < 8
    assert ranks[0]["params"] == ranks[1]["params"]
