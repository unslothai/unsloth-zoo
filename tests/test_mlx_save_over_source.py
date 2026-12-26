# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import stat

import pytest

mx = pytest.importorskip("mlx.core")

# On Linux, mlx.core may be the torch-backed simulation, which saves eagerly.
if mx.__name__ != "mlx.core":
    pytest.skip(
        "needs real mlx, not the torch-backed simulation", allow_module_level=True
    )


def _adapter_tensors():
    return {
        "layers.0.self_attn.q_proj.lora_a": mx.zeros((1, 4, 8)),
        "layers.0.self_attn.q_proj.lora_b": mx.ones((1, 8, 4)),
    }


# No bare save-over-source test: on Metal it poisons the graph and fails a later evaluation.


def test_saving_adapters_back_over_their_source_survives(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import utils as mlx_utils
    from unsloth_zoo.mlx.utils import _save_adapter_artifacts

    # Config enrichment needs mlx_lm and a live model.
    monkeypatch.setattr(
        mlx_utils, "_enrich_mlx_adapter_config", lambda model, config: config
    )

    model = None
    _save_adapter_artifacts(model, tmp_path, _adapter_tensors())
    target = tmp_path / "adapters.safetensors"
    assert target.exists()

    # mx.load is lazy, so these tensors are still backed by target.
    reloaded = mx.load(str(target))
    _save_adapter_artifacts(model, tmp_path, reloaded)

    round_tripped = mx.load(str(target))
    mx.eval(*round_tripped.values())
    assert set(round_tripped) == set(_adapter_tensors())
    assert not list(tmp_path.glob("*.tmp.safetensors")), "a temp file was left beside the adapter"


def test_saving_optimizer_state_back_over_its_source_survives(tmp_path):
    from unsloth_zoo.mlx.utils import load_optimizer_state, save_optimizer_state

    class _Optimizer:
        def __init__(self, state):
            self.state = state

    original = {"step": mx.array(3), "m": {"w": mx.zeros((2, 2))}}
    optimizer = _Optimizer(original)
    save_optimizer_state(optimizer, str(tmp_path))

    load_optimizer_state(optimizer, str(tmp_path))
    save_optimizer_state(optimizer, str(tmp_path))

    reread = _Optimizer({})
    load_optimizer_state(reread, str(tmp_path))
    assert int(reread.state["step"].item()) == 3
    assert not list(tmp_path.glob("*.tmp.safetensors")), "a temp file was left beside the checkpoint"


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


@pytest.mark.parametrize("failure", [None, TypeError, AttributeError])
def test_vlm_processor_failure_preserves_finished_adapter(tmp_path, failure):
    from pathlib import Path
    from types import SimpleNamespace
    import mlx.nn as nn
    from mlx_lm.tuner.lora import LoRALinear
    from unsloth_zoo.mlx.trainer import MLXTrainer

    processor = SimpleNamespace()
    def broken_save(directory):
        (Path(directory) / "processor_config.json").write_text('{"broken":')
        raise failure("processor runtime state is not serializable")
    if failure is not None:
        processor.save_pretrained = broken_save
    model = nn.Module()
    model.q_proj = LoRALinear.from_base(nn.Linear(4, 4, bias=False), r=2, scale=2)
    model.q_proj.lora_b = mx.ones_like(model.q_proj.lora_b) * 3
    trainer = MLXTrainer.__new__(MLXTrainer)
    trainer.model, trainer.processor, trainer.tokenizer = model, processor, processor
    trainer.args = SimpleNamespace(output_dir=str(tmp_path / "saved"), learning_rate=1e-3,
                                   max_steps=2, max_seq_length=8, use_cce=True)
    trainer._save_model_impl()
    saved = Path(trainer.args.output_dir)
    assert mx.array_equal(mx.load(str(saved / "adapters.safetensors"))["q_proj.lora_b"], model.q_proj.lora_b)

@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_resaving_adapters_keeps_the_targets_permissions(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import utils as mlx_utils
    from unsloth_zoo.mlx.utils import _save_adapter_artifacts

    monkeypatch.setattr(
        mlx_utils, "_enrich_mlx_adapter_config", lambda model, config: config
    )

    _save_adapter_artifacts(None, tmp_path, _adapter_tensors())
    target = tmp_path / "adapters.safetensors"
    os.chmod(target, 0o600)

    _save_adapter_artifacts(None, tmp_path, _adapter_tensors())
    assert _mode(target) == 0o600, "re-saving widened a private adapter"

    os.chmod(target, 0o640)
    _save_adapter_artifacts(None, tmp_path, _adapter_tensors())
    assert _mode(target) == 0o640


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_resaving_optimizer_state_keeps_the_targets_permissions(tmp_path):
    from unsloth_zoo.mlx.utils import save_optimizer_state

    class _Optimizer:
        def __init__(self, state):
            self.state = state

    optimizer = _Optimizer({"step": mx.array(3)})
    save_optimizer_state(optimizer, str(tmp_path))
    target = tmp_path / "optimizer_state.safetensors"
    os.chmod(target, 0o600)

    save_optimizer_state(optimizer, str(tmp_path))
    assert _mode(target) == 0o600, "checkpointing widened a private optimizer state"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_resaving_keeps_the_targets_group(tmp_path, monkeypatch):
    others = [g for g in os.getgroups() if g != os.getgid()]
    if not others:
        pytest.skip("needs a second group to move the file between")
    from unsloth_zoo.mlx import utils as mlx_utils
    from unsloth_zoo.mlx.utils import _save_adapter_artifacts

    monkeypatch.setattr(
        mlx_utils, "_enrich_mlx_adapter_config", lambda model, config: config
    )

    _save_adapter_artifacts(None, tmp_path, _adapter_tensors())
    target = tmp_path / "adapters.safetensors"
    os.chown(target, -1, others[0])
    os.chmod(target, 0o640)

    _save_adapter_artifacts(None, tmp_path, _adapter_tensors())
    assert os.stat(target).st_gid == others[0], "re-saving changed the group"
    assert _mode(target) == 0o640


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_first_save_respects_the_umask(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import utils as mlx_utils
    from unsloth_zoo.mlx.utils import _save_adapter_artifacts

    monkeypatch.setattr(
        mlx_utils, "_enrich_mlx_adapter_config", lambda model, config: config
    )

    previous = os.umask(0o022)
    try:
        _save_adapter_artifacts(None, tmp_path, _adapter_tensors())
    finally:
        os.umask(previous)

    assert _mode(tmp_path / "adapters.safetensors") == 0o644


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
@pytest.mark.parametrize("mode", [0o600, 0o640, 0o644, 0o400], ids=oct)
@pytest.mark.parametrize("before,after", [(1, 2), (2, 1), (2, 3)])
def test_resaving_merged_weights_in_another_number_of_shards_keeps_their_permissions(
    tmp_path, monkeypatch, before, after, mode
):
    import mlx.nn as nn
    import mlx_lm.utils

    from unsloth_zoo.mlx import utils as mlx_utils

    def save(count):
        model = nn.Module()
        for index in range(count):
            setattr(model, f"w{index}", mx.ones((4, 4)))
        monkeypatch.setattr(mlx_lm.utils, "make_shards", lambda weights: [{name: value} for name, value in weights.items()])
        mlx_utils._save_model_files(tmp_path, model)
        return {tmp_path / (f"model-{i + 1:05d}-of-{count:05d}.safetensors" if count > 1 else "model.safetensors")
                for i in range(count)}

    first = save(before)
    default = {_mode(path) for path in first}
    (tmp_path / "unrelated").touch()
    assert default == {_mode(tmp_path / "unrelated")}, "a first save follows the umask"
    for path in first:
        os.chmod(path, mode)

    opened, write = [], mlx_utils._write_safetensors
    monkeypatch.setattr(mlx_utils, "_write_safetensors", lambda path, *args: (
        opened.append(_mode(path) if path.exists() else None), write(path, *args)))
    for path in save(after):
        assert _mode(path) == mode | stat.S_IWUSR
        assert set(mx.load(str(path))) == {f"w{int(path.name[6:11]) - 1 if after > 1 else 0}"}
    assert opened == [mode | stat.S_IWUSR] * after, "a shard was readable while it was written"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_replacing_merged_weights_keeps_them_private_while_written(tmp_path, monkeypatch):
    import mlx.nn as nn

    from unsloth_zoo.mlx import utils as mlx_utils

    def model():
        model = nn.Module()
        model.w = mx.ones((4, 4))
        model._unsloth_unread_tables = frozenset({"table"})
        return model

    mlx_utils._save_model_files(tmp_path, model())
    os.chmod(tmp_path / "model.safetensors", 0o600)
    written, write = [], mlx_utils._write_safetensors
    monkeypatch.setattr(mlx_utils, "_write_safetensors", lambda path, *args: (write(path, *args), written.append((path.name, _mode(path)))))
    mlx_utils._save_model_files(tmp_path, model())
    assert written == [("model.tmp.safetensors", 0o600)]
    assert _mode(tmp_path / "model.safetensors") == 0o600


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_new_shards_take_the_permissions_of_the_current_export_not_of_a_stale_one(tmp_path, monkeypatch):
    import mlx.nn as nn
    import mlx_lm.utils

    from unsloth_zoo.mlx import utils as mlx_utils

    monkeypatch.setattr(mlx_lm.utils, "make_shards", lambda weights: [{name: value} for name, value in weights.items()])

    def save(count):
        model = nn.Module()
        for index in range(count):
            setattr(model, f"w{index}", mx.ones((4, 4)))
        mlx_utils._save_model_files(tmp_path, model)

    save(2)
    save(1)
    for path in tmp_path.glob("model-*.safetensors"):
        os.chmod(path, 0o644)
    os.chmod(tmp_path / "model.safetensors", 0o600)
    save(3)
    assert {_mode(path) for path in tmp_path.glob("model-*-of-00003.safetensors")} == {0o600}

    # Without a readable index any earlier weights decide.
    for path in tmp_path.glob("model*.safetensors"):
        os.chmod(path, 0o600)
    (tmp_path / "model.safetensors.index.json").write_text("[]")
    save(4)
    assert {_mode(path) for path in tmp_path.glob("model-*-of-00004.safetensors")} == {0o600}
