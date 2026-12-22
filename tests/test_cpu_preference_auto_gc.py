# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU route: use_gradient_checkpointing = "unsloth" must stop recomputing the policy forward of DPO / KTO when its
activations fit in RAM, as SFT does, with bit-equal training."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
trl = pytest.importorskip("trl")
peft = pytest.importorskip("peft")

from test_cpu_rl_gc_off import _tiny


def _train(tmp_path, task = "DPO", max_length = 32, steps = 2):
    from datasets import Dataset

    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults

    install_cpu_training_defaults()
    model, tok = _tiny(tmp_path)
    torch.manual_seed(1)
    model = peft.get_peft_model(model, peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    model._unsloth_cpu_gradient_checkpointing = "unsloth"
    layers = [m for m in model.modules() if type(m).__name__ == "LlamaDecoderLayer"]
    calls = [0]
    for layer in layers:
        layer.self_attn.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + torch.is_grad_enabled()))
    if task == "DPO":
        rows = [{"prompt": f"w{5 + i} w6", "chosen": f" w{20 + i} </s>", "rejected": f" w{40 + i} </s>"} for i in range(8)]
    else:
        rows = [{"prompt": f"w{5 + i} w6", "completion": f" w{20 + i} </s>", "label": i % 2 == 0} for i in range(8)]
    args = getattr(trl, task + "Config")(
        output_dir = str(tmp_path / "out"), use_cpu = True, per_device_train_batch_size = 2, max_steps = steps,
        max_length = max_length, report_to = "none", save_strategy = "no", bf16 = False, fp16 = False,
        gradient_checkpointing = True, learning_rate = 1e-2, seed = 3, dataloader_pin_memory = False,
    )
    trainer = getattr(trl, task + "Trainer")(model = model, args = args, train_dataset = Dataset.from_list(rows),
                                             processing_class = tok)
    calls[0] = 0
    trainer.train()
    weights = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    return calls[0], weights, len(layers), bool(args.gradient_checkpointing)


@pytest.mark.parametrize("task", ["DPO", "KTO"])
def test_policy_forward_is_not_recomputed_and_training_is_bit_equal(tmp_path, monkeypatch, task):
    monkeypatch.setenv("UNSLOTH_CPU_PREFERENCE_AUTO_GC", "0")
    on_calls, on, layers, flag = _train(tmp_path, task)
    assert flag and on_calls == 2 * 2 * layers  # forward and recomputation, two steps
    monkeypatch.delenv("UNSLOTH_CPU_PREFERENCE_AUTO_GC")
    off_calls, off, layers, flag = _train(tmp_path, task)
    assert not flag and off_calls == 2 * layers
    assert on.keys() == off.keys() and any(p.abs().sum() > 0 for n, p in on.items() if "lora_B" in n)
    assert all(torch.equal(on[name], off[name]) for name in on)


@pytest.mark.parametrize("case", ["short RAM", "rows not truncated", "UNSLOTH_CPU_AUTO_GC=0"])
def test_checkpointing_stays_on(tmp_path, monkeypatch, case):
    from unsloth_zoo.cpu import trainer

    if case == "short RAM":
        monkeypatch.setattr(trainer, "available_ram", lambda: 64 * 1024)
    elif case.startswith("UNSLOTH"):
        monkeypatch.setenv("UNSLOTH_CPU_AUTO_GC", "0")
    assert _train(tmp_path, max_length = None if case.startswith("rows") else 32, steps = 1)[3]
