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

"""Chunked CPU GRPO scorer must match TRL's dense full-logits scorer (TRL 0.22 to 1.13)."""

import dataclasses
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny_qwen3 import tiny_snapshot  # noqa: E402

SCORER = "_get_per_token_logps_and_entropies"


def _reward(completions, **kwargs):
    return [float(len(c)) for c in completions]


def _trainer(tmp_path, lora = True, dtype = torch.float32, **config):
    try:
        import trl
        trainer_cls, config_cls = trl.GRPOTrainer, trl.GRPOConfig
    except Exception as error:  # noqa: BLE001 - an incompatible optional vLLM breaks the import
        pytest.skip(reason = f"trl.GRPOTrainer unavailable: {error}")
    from datasets import Dataset
    from unsloth_zoo.cpu import loader
    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
    install_cpu_training_defaults()
    model, tokenizer = loader.FastCPUModel.from_pretrained(tiny_snapshot(), dtype = dtype, full_finetuning = not lora,
                                                           load_in_4bit = False)
    if lora:
        model = loader.FastCPUModel.get_peft_model(model, r = 8, target_modules = ["q_proj", "v_proj"])
    values = dict(output_dir = str(tmp_path), per_device_train_batch_size = 4, num_generations = 4, max_completion_length = 8,
                  report_to = "none", use_cpu = True, bf16 = dtype == torch.bfloat16, temperature = 0.7, beta = 0.04)
    values.update(config)
    fields = {f.name for f in dataclasses.fields(config_cls)}
    args = config_cls(**{k: v for k, v in values.items() if k in fields})
    rows = [{"prompt": "the cat sat on the mat " * (1 + i)} for i in range(4)]
    trainer = trainer_cls(model = model, reward_funcs = [_reward], args = args, train_dataset = Dataset.from_list(rows),
                          processing_class = tokenizer)
    source = __import__("inspect").getsource(getattr(type(trainer), SCORER))
    if "fused_lm_head" in source or "selective_log_softmax" not in source:
        assert not getattr(getattr(trainer, SCORER), "_unsloth_cpu", False)
        pytest.skip(reason = "TRL 1.14+ GRPO scorer is a dispatcher or uses its fused LM head: the chunked scorer stays off")
    return trainer, model, tokenizer


def _batch(model, tokenizer, seed = 0):
    g = torch.Generator().manual_seed(seed)
    vocab = model.get_output_embeddings().weight.shape[0] if hasattr(model.get_output_embeddings(), "weight") else 1000
    ids = torch.randint(3, min(vocab, 1000), (4, 21), generator = g)
    mask = torch.ones_like(ids)
    mask[0, :3] = 0
    return ids, mask, 9


def _head(model):
    head = model.get_output_embeddings()
    return getattr(head, "original_module", head)


def _run(trainer, model, fn, ids, mask, keep, grad = True):
    calls = []
    head = _head(model)
    linear_forward = torch.nn.Linear.forward

    def counting(self, x):
        if self is head:
            calls.append(1)
        return linear_forward(self, x)

    model.zero_grad(set_to_none = True)
    torch.nn.Linear.forward = counting
    try:
        with torch.set_grad_enabled(grad):
            logps, entropies = fn(model, ids, mask, keep, compute_entropy = True)[:2]
            if grad:
                (logps * torch.linspace(0.5, 1.5, logps.shape[1])).sum().backward()
    finally:
        torch.nn.Linear.forward = linear_forward
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return logps.detach(), entropies, grads, len(calls)


def test_frozen_fp32_head_scores_completions_in_chunks(tmp_path, monkeypatch):
    trainer, model, tokenizer = _trainer(tmp_path)
    chunked = getattr(trainer, SCORER)
    assert getattr(chunked, "_unsloth_cpu", False), "the chunked CPU GRPO scorer was not installed"
    stock = getattr(type(trainer), SCORER).__get__(trainer)
    monkeypatch.setenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", str(5 * _head(model).weight.shape[0]))
    ids, mask, keep = _batch(model, tokenizer)
    for grad in (True, False):
        lp_c, ent_c, g_c, calls_c = _run(trainer, model, chunked, ids, mask, keep, grad)
        lp_s, ent_s, g_s, calls_s = _run(trainer, model, stock, ids, mask, keep, grad)
        assert calls_c == 0 and calls_s == 1
        assert lp_c.shape == lp_s.shape == (4, keep) and lp_c.dtype == lp_s.dtype
        torch.testing.assert_close(lp_c, lp_s, rtol = 1e-5, atol = 1e-5)
        torch.testing.assert_close(ent_c, ent_s, rtol = 1e-4, atol = 1e-4)
        assert ent_c.requires_grad is False
        assert g_c.keys() == g_s.keys() and (len(g_s) > 0) == grad
        for name, value in g_s.items():
            scale = float(value.abs().max()) or 1.0
            assert float((g_c[name] - value).abs().max()) / scale < 1e-4, name


def test_batch_size_chunks_and_opt_out(tmp_path, monkeypatch):
    trainer, model, tokenizer = _trainer(tmp_path)
    ids, mask, keep = _batch(model, tokenizer, seed = 1)
    chunked = getattr(trainer, SCORER)
    assert getattr(chunked, "_unsloth_cpu", False)
    with torch.no_grad():
        whole = chunked(model, ids, mask, keep)[0]
        split = chunked(model, ids, mask, keep, batch_size = 3)[0]
    torch.testing.assert_close(whole, split, rtol = 1e-5, atol = 1e-6)
    monkeypatch.setenv("UNSLOTH_CPU_CHUNKED_PREFERENCE", "0")
    trainer2, _, _ = _trainer(tmp_path / "off")
    assert not getattr(getattr(trainer2, SCORER), "_unsloth_cpu", False)


@pytest.mark.parametrize("case", ["full_finetune", "bf16"])
def test_trainable_or_bf16_head_keeps_trl_scorer(tmp_path, case):
    if case == "bf16":
        from unsloth_zoo.cpu.runtime import cpu_bf16_supported
        if not cpu_bf16_supported():
            pytest.skip(reason = "host CPU has no native bfloat16")
        trainer, model, tokenizer = _trainer(tmp_path, dtype = torch.bfloat16)
    else:
        trainer, model, tokenizer = _trainer(tmp_path, lora = False)
    ids, mask, keep = _batch(model, tokenizer)
    with trainer.accelerator.autocast():
        _, _, _, calls = _run(trainer, model, getattr(trainer, SCORER), ids, mask, keep, grad = False)
    assert calls == 1


def test_short_grpo_run_trains(tmp_path):
    trainer, model, tokenizer = _trainer(tmp_path, max_steps = 2, logging_steps = 1)
    seen = []
    chunked = getattr(trainer, SCORER)
    assert getattr(chunked, "_unsloth_cpu", False)

    def spy(*args, **kwargs):
        seen.append(torch.is_grad_enabled())
        return chunked(*args, **kwargs)

    setattr(trainer, SCORER, spy)
    before = [p.detach().clone() for p in model.parameters() if p.requires_grad]
    trainer.train()
    assert True in seen and False in seen
    after = [p.detach() for p in model.parameters() if p.requires_grad]
    assert any(not torch.equal(a, b) for a, b in zip(before, after))
    assert all(torch.isfinite(torch.tensor(h["loss"])) for h in trainer.state.log_history if "loss" in h)


def test_policy_pass_with_entropy_compiles_fullgraph():
    """The policy pass asks for detached entropies with grad on: no data-dependent backward branch under compile."""
    from unsloth_zoo.cpu import loader
    model, _ = loader.FastCPUModel.from_pretrained(tiny_snapshot(), dtype = torch.float32, load_in_4bit = False)
    model.lm_head.weight.requires_grad_(False)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, model.config.vocab_size, (2, 12), generator = g)
    mask = torch.ones_like(ids)

    def score(module):
        model._unsloth_cpu_logps_targets = ids[:, -5:]
        model._unsloth_cpu_logps_rollout = (0.7, True)
        try:
            out = module(ids, attention_mask = mask, use_cache = False)
        finally:
            model.__dict__.pop("_unsloth_cpu_logps_targets", None)
            model.__dict__.pop("_unsloth_cpu_logps_rollout", None)
        out["log_probs"].sum().backward()
        grads = [p.grad.clone() for p in model.parameters() if p.grad is not None]
        model.zero_grad(set_to_none = True)
        return out, grads

    eager, eager_grads = score(model)
    torch._dynamo.reset()
    compiled, compiled_grads = score(torch.compile(model, fullgraph = True, backend = "eager"))
    torch.testing.assert_close(compiled["log_probs"], eager["log_probs"], rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(compiled["entropy"], eager["entropy"], rtol = 1e-4, atol = 1e-4)
    assert compiled["entropy"].requires_grad is False and len(eager_grads) == len(compiled_grads) > 0
    for a, b in zip(compiled_grads, eager_grads):
        torch.testing.assert_close(a, b, rtol = 1e-4, atol = 1e-5)
