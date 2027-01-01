# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


import pytest
import torch

from test_cpu_merged_float32 import _model


@pytest.mark.parametrize("stream", [True, False])
def test_merged_save_moves_an_earlier_adapter_aside(tmp_path, monkeypatch, stream):
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.cpu import loader
    monkeypatch.setenv("UNSLOTH_CPU_STREAM_MERGE", "1" if stream else "0")
    model = _model(torch.float32)
    ids = torch.tensor([[1, 5, 9, 3, 7, 2]])
    with torch.no_grad():
        live = model(input_ids = ids).logits
    reused = tmp_path / "reused"
    model.save_pretrained(reused)
    adapter = (reused / "adapter_model.safetensors").read_bytes()
    side_files = loader._LORA_ADAPTER_FILES[3:]
    for name in (*side_files, "notes.txt"):
        (reused / name).write_text(f"of {name}")
    loader.save_pretrained_merged(model, str(reused), save_method = "merged_16bit", dtype = torch.float32)
    merged = AutoModelForCausalLM.from_pretrained(reused, dtype = torch.float32, local_files_only = True)
    assert not getattr(merged, "_hf_peft_config_loaded", False)
    assert merged.config._name_or_path == str(reused)
    with torch.no_grad():
        torch.testing.assert_close(merged(input_ids = ids).logits, live, rtol = 1e-4, atol = 1e-4)
    assert not (reused / "adapter_config.json").exists()
    assert (reused / "lora_adapter_before_merge" / "adapter_model.safetensors").read_bytes() == adapter
    for name in side_files:  # the adapter loads from there as it did before: same base, same MTP head
        assert not (reused / name).exists()
        assert (reused / "lora_adapter_before_merge" / name).read_text() == f"of {name}"
    assert (reused / "notes.txt").read_text() == "of notes.txt"
    model.save_pretrained(reused)
    loader.save_pretrained_merged(model, str(reused), save_method = "merged_16bit", dtype = torch.float32)
    assert (reused / "lora_adapter_before_merge_2" / "adapter_config.json").is_file()
    loader.save_pretrained_merged(model, str(reused), save_method = "lora")
    assert (reused / "adapter_config.json").is_file()
    assert not (reused / "lora_adapter_before_merge_3").exists()


def test_both_backends_move_the_same_side_files():
    import ast
    from pathlib import Path
    from unsloth_zoo.cpu import loader
    tree = ast.parse((Path(loader.__file__).parents[1] / "mlx" / "utils.py").read_text(encoding = "utf-8"))
    mlx = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
               and getattr(n.targets[0], "id", None) == "_LORA_ADAPTER_FILES")
    assert set(loader._LORA_ADAPTER_FILES) == set(mlx) - {"adapters.safetensors"}
    assert set(loader._LORA_ADAPTER_FILES[3:]) == {
        "unsloth_base_precision.json", "unsloth_gguf.json", "frozen_tables.json", "mtp_head.safetensors", "mtp_head.json",
        "unsloth_lora_init.json",
    }


def test_no_file_that_unsloth_moves_is_missing_here():
    """Read from the source, as a name that only Unsloth knows would stay beside the merged weights."""
    import ast
    from importlib.machinery import PathFinder
    from pathlib import Path
    from unsloth_zoo.cpu import loader
    spec = PathFinder.find_spec("unsloth")
    if spec is None or not spec.origin:
        pytest.skip("Unsloth is not installed")
    read = lambda name: (Path(spec.origin).parent / f"{name.replace('.', '/')}.py").read_text(encoding = "utf-8")
    if "lora_adapter_before_merge" not in read("save"):
        pytest.skip("This older Unsloth does not move an adapter aside")
    save = ast.parse(read("save"))
    move = next(n for n in save.body if isinstance(n, ast.FunctionDef) and n.name == "_move_aside_lora_adapter")
    sources = [ast.parse(read(n.module)) for n in ast.walk(move) if isinstance(n, ast.ImportFrom) and n.level == 1]
    constants = {
        target.id: node.value for tree in (save, *sources) for node in tree.body
        if isinstance(node, ast.Assign) for target in node.targets if isinstance(target, ast.Name)
    }

    def names(node):
        if isinstance(node, ast.Name):
            return names(constants[node.id])
        if isinstance(node, ast.BinOp):
            return names(node.left) | names(node.right)
        if isinstance(node, ast.Tuple):
            return set().union(*map(names, node.elts))
        return {ast.literal_eval(node)}

    moved = names(next(n for n in ast.walk(move) if isinstance(n, ast.For)).iter)
    assert "adapter_config.json" in moved
    assert not moved - set(loader._LORA_ADAPTER_FILES)


def test_failed_merged_save_keeps_the_adapter_in_place(tmp_path, monkeypatch):
    from unsloth_zoo.cpu import loader
    model = _model(torch.float32)
    model.save_pretrained(tmp_path)

    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(loader, "_save_merged", fail)
    with pytest.raises(OSError, match = "disk full"):
        loader.save_pretrained_merged(model, str(tmp_path), save_method = "merged_16bit", dtype = torch.float32)
    assert (tmp_path / "adapter_config.json").is_file()
    assert not (tmp_path / "lora_adapter_before_merge").exists()
