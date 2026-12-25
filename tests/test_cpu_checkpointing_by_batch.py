# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU GRPO / RLOO / DPO with use_gradient_checkpointing = "unsloth": each policy forward recomputes only the layers
whose activations do not fit in RAM, and the trained weights stay bit for bit the same."""

import dataclasses

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
trl = pytest.importorskip("trl")
peft = pytest.importorskip("peft")

from test_cpu_rl_gc_off import _tiny  # noqa: E402


def _reward(completions, **kwargs):
    return [float(len(str(c)) % 3) for c in completions]


def _train(tmp_path, monkeypatch, task, ram = 1 << 40, choice = "unsloth", env = None, reentrant = False):
    """(grad-enabled forwards per layer, trained weights, model, trainer) after two steps."""
    from datasets import Dataset

    from unsloth_zoo.cpu import trainer as cpu_trainer

    cpu_trainer.install_cpu_training_defaults()
    monkeypatch.setattr(cpu_trainer, "available_ram", lambda: ram)
    for name in ("UNSLOTH_CPU_AUTO_GC", "UNSLOTH_CPU_PARTIAL_GC"):
        monkeypatch.delenv(name, raising = False)
    if env:
        monkeypatch.setenv(env, "0")
    model, tok = _tiny(tmp_path)
    tok.model_input_names = ["input_ids", "attention_mask"]  # transformers 4 adds token_type_ids, which generate refuses
    model._unsloth_cpu_load_mode = "float32"
    torch.manual_seed(1)
    model = peft.get_peft_model(model, peft.LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    model._unsloth_cpu_gradient_checkpointing = choice
    layers = [m for m in model.modules() if type(m).__name__ == "LlamaDecoderLayer"]
    calls = [0] * len(layers)
    for index, layer in enumerate(layers):
        layer.self_attn.register_forward_hook(
            lambda *_, i = index: calls.__setitem__(i, calls[i] + torch.is_grad_enabled()))
    config = getattr(trl, task + "Config")
    values = dict(output_dir = str(tmp_path / "out"), use_cpu = True, per_device_train_batch_size = 2, max_steps = 2,
                  report_to = "none", save_strategy = "no", bf16 = False, fp16 = False, gradient_checkpointing = True,
                  gradient_checkpointing_kwargs = {"use_reentrant": reentrant}, learning_rate = 1e-2, seed = 3,
                  dataloader_pin_memory = False, num_generations = 2, max_completion_length = 6, max_length = 32)
    args = config(**{k: v for k, v in values.items() if k in {f.name for f in dataclasses.fields(config)}})
    if task == "DPO":
        rows = [{"prompt": f"w{5 + i} w6", "chosen": f" w{20 + i} </s>", "rejected": f" w{40 + i} </s>"} for i in range(8)]
        extra = {}
    else:
        rows, extra = [{"prompt": f"w{5 + i} w6 w7"} for i in range(8)], {"reward_funcs": [_reward]}
    trainer = getattr(trl, task + "Trainer")(model = model, args = args, train_dataset = Dataset.from_list(rows),
                                             processing_class = tok, **extra)
    torch.manual_seed(5)
    calls[:] = [0] * len(layers)
    trainer.train()
    assert trainer.state.global_step == 2
    return list(calls), {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}, model, trainer


def _skip_legacy(task):
    if task == "RLOO" and not hasattr(getattr(trl, "RLOOTrainer", None), "_generate_and_score_completions"):
        pytest.skip(reason = "the PPO-style RLOOTrainer of this TRL")


def _same(a, b):
    assert a.keys() == b.keys() and any(p.abs().sum() > 0 for n, p in a.items() if "lora_B" in n)
    assert all(torch.equal(a[name], b[name]) for name in a)


@pytest.mark.parametrize("task", ["GRPO", "RLOO"])
def test_nothing_is_recomputed_when_it_fits(tmp_path, monkeypatch, capsys, task):
    _skip_legacy(task)
    every, on, _, _ = _train(tmp_path, monkeypatch, task, env = "UNSLOTH_CPU_AUTO_GC")
    capsys.readouterr()
    once, off, model, trainer = _train(tmp_path, monkeypatch, task)
    assert every == [2 * n for n in once] and once[0] > 0
    assert "recomputes 0 of 2 layers" in capsys.readouterr().out
    _same(on, off)
    # The model and the arguments are as they were: checkpointing on, no hooks left.
    layers = [m for m in model.modules() if type(m).__name__ == "LlamaDecoderLayer"]
    assert all(layer.gradient_checkpointing for layer in layers) and trainer.args.gradient_checkpointing
    hooks = [h for m in model.modules() for h in (*m._forward_pre_hooks.values(), *m._forward_hooks.values())]
    assert not any(type(getattr(hook, "__self__", None)).__name__ == "_checkpointing_by_batch" for hook in hooks)
    assert "compute_loss" not in vars(trainer)


@pytest.mark.parametrize("task", ["GRPO", "RLOO"])
def test_generation_runs_without_the_hooks(tmp_path, monkeypatch, task):
    """Hooks on the model made every generated token slower on some CPUs."""
    _skip_legacy(task)
    from unsloth_zoo.cpu import trainer as cpu_trainer
    seen = []
    original = cpu_trainer._checkpointing_by_batch._find

    def find(self):
        found = original(self)
        generate = self.trainer.model.generate

        def watched(*args, **kwargs):
            seen.append([hook for m in found for hooks in (m._forward_pre_hooks, m._forward_hooks) for hook in hooks.values()
                         if getattr(hook, "__self__", None) is self])
            return generate(*args, **kwargs)
        self.trainer.model.generate = watched
        return found
    monkeypatch.setattr(cpu_trainer._checkpointing_by_batch, "_find", find)
    calls, _, _, _ = _train(tmp_path, monkeypatch, task)
    assert seen and not any(seen) and calls[0] == 2


@pytest.mark.parametrize("env", [None, "UNSLOTH_CPU_PARTIAL_GC"])
def test_only_the_layers_that_do_not_fit_are_recomputed(tmp_path, monkeypatch, env):
    from unsloth_zoo.cpu import trainer as cpu_trainer
    every, on, model, _ = _train(tmp_path, monkeypatch, "DPO", ram = 64 * 1024)
    assert every[0] == every[1] > 0
    seen = []
    original = cpu_trainer._checkpointing_by_batch._before

    def before(self, module, args, kwargs):
        original(self, module, args, kwargs)
        if torch.is_grad_enabled():
            seen.append(len(self.off))
    monkeypatch.setattr(cpu_trainer._checkpointing_by_batch, "_before", before)
    monkeypatch.setattr(cpu_trainer, "_eager_layers", lambda estimate, budget: 1)
    some, partial, _, trainer = _train(tmp_path, monkeypatch, "DPO", ram = 64 * 1024, env = env)
    assert trainer.args.gradient_checkpointing and seen
    if env:
        assert some == every and set(seen) == {0}
    else:
        assert some == [every[0], every[1] // 2] and set(seen) == {1}
    _same(on, partial)


def test_eager_layers_follow_the_budget():
    from unsloth_zoo.cpu import trainer as cpu_trainer
    estimate = (1000, 100, 9, 10, 100)  # total, loss, layers, a checkpointed layer's input, one layer
    base = 100 + 9 * 10 + 100
    assert cpu_trainer._eager_layers(estimate, 1000) == 9
    assert [cpu_trainer._eager_layers(estimate, base + extra) for extra in (-1, 89, 90, 270, 700)] == [0, 0, 1, 3, 7]
    assert cpu_trainer._eager_layers(estimate, 0) == 0


@pytest.mark.parametrize("why", ["asked for", "no RAM", "reentrant, partly"])
def test_every_layer_is_recomputed(tmp_path, monkeypatch, why):
    from unsloth_zoo.cpu import trainer as cpu_trainer
    once = _train(tmp_path, monkeypatch, "GRPO")[0]
    if why.startswith("reentrant"):
        monkeypatch.setattr(cpu_trainer, "_eager_layers", lambda estimate, budget: 1)
    calls = _train(tmp_path, monkeypatch, "GRPO", ram = 64 * 1024 if why == "no RAM" else 1 << 40,
                   choice = True if why == "asked for" else "unsloth", reentrant = why.startswith("reentrant"))[0]
    assert calls == [2 * n for n in once] or (why.startswith("reentrant") and calls == once)


def test_logits_to_keep_bounds_the_unchunked_loss(tmp_path, monkeypatch):
    """TRL's GRPO without the chunked scorer keeps only the completion's logits."""
    from unsloth_zoo.cpu import trainer as cpu_trainer
    seen = []
    original = cpu_trainer._checkpointing_by_batch._loss_rows
    monkeypatch.setattr(cpu_trainer._checkpointing_by_batch, "_loss_rows",
                        lambda self, length: seen.append((length, original(self, length))) or seen[-1][1])
    _train(tmp_path, monkeypatch, "GRPO")
    assert seen
    for length, (kept, chunked) in seen:
        assert chunked or 0 < kept <= length


@pytest.mark.parametrize("room, expected", [(2, [0, 0]), (1, [0, 2])])
def test_two_forwards_of_one_loss_share_the_limit(tmp_path, monkeypatch, room, expected):
    """TRL < 0.24 scores the chosen and the rejected rewards in two forwards, both kept until backward."""
    from types import SimpleNamespace

    from unsloth_zoo.cpu import trainer as cpu_trainer
    for name in ("UNSLOTH_CPU_AUTO_GC", "UNSLOTH_CPU_PARTIAL_GC", "UNSLOTH_CPU_PREFERENCE_AUTO_GC"):
        monkeypatch.delenv(name, raising = False)
    model, _ = _tiny(tmp_path)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    model.train()
    model._unsloth_cpu_gradient_checkpointing = "unsloth"
    layers = [m for m in model.modules() if type(m).__name__ == "LlamaDecoderLayer"]
    ids, recomputed = torch.arange(5, 21).view(2, 8), []
    layers[0].register_forward_pre_hook(lambda *_: recomputed.append(sum(m.gradient_checkpointing for m in layers)))

    class RewardTrainer:
        args = SimpleNamespace(gradient_checkpointing = True)

        def compute_loss(self):
            return model(input_ids = ids).logits.mean() - model(input_ids = ids).logits.mean()
    RewardTrainer.__module__ = "trl.trainer.reward_trainer"
    trainer = RewardTrainer()
    trainer.model = model
    needed = cpu_trainer._activation_bytes_without_checkpointing(model, 2, 8, True)
    monkeypatch.setattr(cpu_trainer, "available_ram", lambda: 2 * room * needed + cpu_trainer._optimizer_bytes(model))
    with cpu_trainer._checkpointing_by_batch(trainer):
        for _ in range(2):  # the next step starts from the whole limit again
            recomputed.clear()
            loss = trainer.compute_loss()
            assert recomputed == expected
            loss.backward()
