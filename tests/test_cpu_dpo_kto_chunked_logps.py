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

"""CPU DPO / KTO on TRL 0.2x: log-probs from the last hidden state in row chunks, equal to TRL's full-logits
forwards. TRL 1.x has neither forward (its fused LM head is already chunked on CPU), so these tests skip there."""

import dataclasses
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny_qwen3 import tiny_snapshot  # noqa: E402



def _trl_cls(kind):
    import trl
    config_cls = getattr(trl, f"{kind}Config")
    trainer_cls = getattr(trl, f"{kind}Trainer")
    method = "concatenated_forward" if kind == "DPO" else "forward"
    if getattr(trainer_cls, method, None) is None:
        pytest.skip(f"this TRL's {kind}Trainer has no {method} (fused LM head)")
    return config_cls, trainer_cls, method


def _rows(kind):
    words = "the a cat dog sat ran on under mat tree big small red blue".split()
    g = torch.Generator().manual_seed(0)
    text = lambda n: " ".join(words[int(i)] for i in torch.randint(0, len(words), (n,), generator = g))  # noqa: E731
    # Uneven lengths: padding inside the prompt, chosen and rejected halves.
    if kind == "KTO":
        return [{"prompt": text(3 + i), "completion": text(4 + 3 * (i % 3)), "label": i % 2 == 0} for i in range(4)]
    return [{"prompt": text(3 + i), "chosen": text(4 + 2 * i), "rejected": text(9 - i)} for i in range(4)]


def _trainer(tmp_path, kind, dtype = torch.float32, bf16 = False, lora = True, rows = None, **config):
    from datasets import Dataset
    from unsloth_zoo.cpu import loader
    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
    install_cpu_training_defaults()
    model, tokenizer = loader.FastCPUModel.from_pretrained(tiny_snapshot(), dtype = dtype, full_finetuning = not lora,
                                                           load_in_4bit = False)
    assert getattr(model, "_unsloth_cpu_chunked_ce", False)
    if lora:  # frozen lm_head; the reference forward runs with the adapters disabled
        model = loader.FastCPUModel.get_peft_model(model, r = 8, target_modules = ["q_proj", "v_proj"])
    config_cls, trainer_cls, method = _trl_cls(kind)
    values = dict(output_dir = str(tmp_path), per_device_train_batch_size = 4, max_length = 48, max_prompt_length = 16,
                  report_to = "none", bf16 = bf16, beta = 0.1, remove_unused_columns = False, use_cpu = True)
    values.update(config)
    fields = {f.name for f in dataclasses.fields(config_cls)}
    args = config_cls(**{k: v for k, v in values.items() if k in fields})
    trainer = trainer_cls(model = model, ref_model = None, args = args, train_dataset = Dataset.from_list(rows or _rows(kind)),
                          processing_class = tokenizer)
    return trainer, model, method


def _base_head(model):
    head = model.get_output_embeddings()
    return getattr(head, "original_module", head)


def _count_head_calls(model, fn):
    calls = []
    head = _base_head(model)
    linear_forward = torch.nn.Linear.forward

    def counting(self, x):
        if self is head:
            calls.append(1)
        return linear_forward(self, x)

    torch.nn.Linear.forward = counting
    try:
        result = fn()
    finally:
        torch.nn.Linear.forward = linear_forward
    return result, len(calls)


def _step(trainer, model, method, forward, batch, backward = True):
    setattr(trainer, method, forward)
    model.zero_grad(set_to_none = True)

    def run():
        with trainer.accelerator.autocast(), torch.set_grad_enabled(backward):
            loss, metrics = trainer.get_batch_loss_metrics(model, batch)
        if backward:
            loss.backward()
        return loss, metrics

    (loss, metrics), calls = _count_head_calls(model, run)
    grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
    return float(loss.detach()), {k: float(v) for k, v in metrics.items()}, grads, calls


def _close(a, b, tol, key):
    if isinstance(a, torch.Tensor):
        assert a.shape == b.shape, key
        assert torch.allclose(a.float(), b.float(), rtol = tol, atol = tol, equal_nan = True), (key, a, b)
    else:
        assert a == pytest.approx(b, rel = tol, abs = tol, nan_ok = True), key


def _completion_logps(trainer, model, batch):
    from trl.trainer.utils import flush_left
    cb = trainer.concatenated_inputs(batch, padding_value = trainer.padding_value)
    input_ids = torch.cat((cb["prompt_input_ids"], cb["completion_input_ids"]), dim = 1)
    attention_mask = torch.cat((cb["prompt_attention_mask"], cb["completion_attention_mask"]), dim = 1)
    completion = torch.cat((torch.zeros_like(cb["prompt_attention_mask"]), cb["completion_attention_mask"]), dim = 1)
    attention_mask, input_ids, completion = flush_left(attention_mask, input_ids, completion)
    logits = model(input_ids = input_ids, attention_mask = attention_mask, use_cache = False).logits
    logps = torch.log_softmax(logits[:, :-1].float(), dim = -1).gather(-1, input_ids[:, 1:, None]).squeeze(-1)
    return logps, completion[:, 1:].bool()


def _trl1_ld_logps(trainer, model, batch):
    logps, mask = _completion_logps(trainer, model, batch)
    pos, lens = mask.cumsum(dim = 1), mask.sum(dim = 1)
    n = lens.shape[0] // 2
    shared = torch.minimum(lens[:n], lens[n:]).repeat(2).unsqueeze(1)
    out = (logps * (mask & (pos <= shared))).sum(1) + trainer.args.ld_alpha * (logps * (mask & (pos > shared))).sum(1)
    return out[:n], out[n:]


def _with_trl1_ld(trainer, stock):
    def forward(model, batch, is_ref_model = False):
        out = stock(model, batch, is_ref_model = is_ref_model)
        if trainer.args.ld_alpha is not None and not is_ref_model:
            out["chosen_logps"], out["rejected_logps"] = _trl1_ld_logps(trainer, model, batch)
        return out
    return forward


def _compare(trainer, model, method, tol, grad_tol, chunk_rows = None, monkeypatch = None):
    chunked = getattr(trainer, method)
    assert getattr(chunked, "_unsloth_cpu", False), "the chunked CPU forward was not installed"
    stock = getattr(type(trainer), method).__get__(trainer)
    ld = getattr(trainer.args, "ld_alpha", None) is not None
    if ld:
        stock = _with_trl1_ld(trainer, stock)
    if chunk_rows is not None:  # several row chunks with a ragged last one
        monkeypatch.setenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", str(chunk_rows * _base_head(model).weight.shape[0]))
    batch = next(iter(trainer.get_train_dataloader()))

    # Per-sample log-probs straight from the forward (policy, no grad), to 1e-5 in fp32.
    with torch.no_grad(), trainer.accelerator.autocast():
        out_c, calls_c = _count_head_calls(model, lambda: chunked(model, batch))
        out_s, calls_s = _count_head_calls(model, lambda: stock(model, batch))
    assert (calls_c, calls_s) == (0, 2 if (method == "forward" and trainer.calculate_KL) or ld else 1)
    if isinstance(out_s, dict):
        assert out_c.keys() == out_s.keys()
        for key in out_s:
            _close(out_c[key], out_s[key], tol, key)
    else:
        assert len(out_c) == len(out_s)
        for i, (c, s) in enumerate(zip(out_c, out_s)):
            if i in (2, 3):  # KTO's logits: TRL only ever takes .nansum()
                _close(c.float().nansum(), s.float().nansum(), max(tol, 1e-5) * 10, f"logits_sum[{i}]")
            elif s is None:
                assert c is None
            else:
                _close(c, s, tol, f"output[{i}]")

    loss_c, metrics_c, grads_c, head_c = _step(trainer, model, method, chunked, batch)
    loss_s, metrics_s, grads_s, head_s = _step(trainer, model, method, stock, batch)
    assert head_c == 0 and head_s > 0
    _close(loss_c, loss_s, tol, "loss")
    assert metrics_c.keys() == metrics_s.keys()
    for key in metrics_s:
        if "accuracies" in key and (tol > 1e-4 or abs(metrics_s.get("rewards/margins", 1.0)) < 1e-4):
            # Accuracy flips on rounding: bf16, or a full finetune's first step (rewards ~0).
            continue
        _close(metrics_c[key], metrics_s[key], tol * (10 if "logits" in key else 1), key)
    assert grads_c.keys() == grads_s.keys() and len(grads_s) > 0
    for name, grad in grads_s.items():
        scale = float(grad.abs().max()) or 1.0
        assert float((grads_c[name] - grad).abs().max()) / scale < grad_tol, name
    setattr(trainer, method, chunked)


DPO_VARIANTS = [
    dict(),
    dict(rpo_alpha = 0.5, use_weighting = True),
    dict(loss_type = "ipo", ld_alpha = 0.5),
    dict(use_logits_to_keep = True),
    dict(max_length = 20, truncation_mode = "keep_end"),
    dict(max_length = 20, truncation_mode = "keep_start", loss_type = ["sigmoid", "sft"], loss_weights = [1.0, 1.0]),
]


@pytest.mark.parametrize("config", DPO_VARIANTS, ids = lambda c: ",".join(f"{k}={v}" for k, v in c.items()) or "default")
@pytest.mark.parametrize("lora", [True, False], ids = ["lora", "full"])
def test_chunked_dpo_matches_trl_full_logits(tmp_path, monkeypatch, config, lora):
    if isinstance(config.get("loss_type"), list):
        import trl.trainer.dpo_config as dpo_config
        if "loss_weights" not in {f.name for f in dataclasses.fields(dpo_config.DPOConfig)}:
            pytest.skip("this TRL has a single DPO loss_type")
    trainer, model, method = _trainer(tmp_path, "DPO", lora = lora, **config)
    _compare(trainer, model, method, 1e-5, 1e-4, chunk_rows = 37, monkeypatch = monkeypatch)


@pytest.mark.parametrize("lora", [True, False], ids = ["lora", "full"])
def test_chunked_kto_matches_trl_full_logits(tmp_path, monkeypatch, lora):
    trainer, model, method = _trainer(tmp_path, "KTO", lora = lora)
    assert trainer.calculate_KL
    _compare(trainer, model, method, 1e-5, 1e-4, chunk_rows = 37, monkeypatch = monkeypatch)


@pytest.mark.parametrize("lora", [True, False], ids = ["lora", "full"])
def test_kto_kl_pass_scores_only_labelled_rows(tmp_path, monkeypatch, lora):
    """The no-grad KL pass reads only KL_logps: only labelled KL rows go through the head, and it matches TRL."""
    from unsloth_zoo.cpu import ops
    trainer, model, method = _trainer(tmp_path, "KTO", lora = lora)
    assert trainer.calculate_KL
    chunked = getattr(trainer, method)
    assert getattr(chunked, "_unsloth_cpu", False)
    stock = getattr(type(trainer), method).__get__(trainer)
    batch = next(iter(trainer.get_train_dataloader()))
    rows = []
    route = ops.cpu_chunked_log_probs
    monkeypatch.setattr(ops, "cpu_chunked_log_probs", lambda h, *a, **k: rows.append(h.shape[0]) or route(h, *a, **k))
    with torch.no_grad():
        out_c = chunked(model, batch)
    monkeypatch.setattr(ops, "cpu_chunked_log_probs", route)
    kl_rows = int((batch["KL_completion_labels"][:, 1:] != -100).sum())
    assert len(rows) == 2 and rows[0] == kl_rows < batch["KL_completion_input_ids"].numel(), (rows, kl_rows)
    with torch.no_grad():
        out_s = stock(model, batch)
    _close(out_c[4], out_s[4], 1e-5, "KL_logps")


@pytest.mark.parametrize("kind", ["DPO", "KTO"])
def test_chunked_bf16_close_to_trl(tmp_path, kind):
    from unsloth_zoo.cpu.runtime import cpu_bf16_supported
    if not cpu_bf16_supported():
        pytest.skip("no native bfloat16")
    trainer, model, method = _trainer(tmp_path, kind, dtype = torch.bfloat16, bf16 = True)
    _compare(trainer, model, method, 2e-2, 0.1)


@pytest.mark.parametrize("preference", ["1", "0"], ids = ["chunked", "trl"])
def test_bf16_kto_lora_step_trains_the_adapters(tmp_path, monkeypatch, preference):
    """KTO no_grad: a cached fp32 adapter cast broke grads; UNSLOTH_CPU_BF16=1 forces bf16."""
    from unsloth_zoo.cpu import runtime
    monkeypatch.setenv("UNSLOTH_CPU_BF16", "1")
    monkeypatch.setenv("UNSLOTH_CPU_CHUNKED_PREFERENCE", preference)
    runtime.cpu_bf16_supported.cache_clear()
    try:
        trainer, model, method = _trainer(tmp_path, "KTO", dtype = torch.bfloat16, bf16 = True, max_steps = 1,
                                          learning_rate = 1e-2, save_strategy = "no", logging_steps = 1)
        assert trainer.args.bf16 and trainer.accelerator.mixed_precision == "bf16"
        assert getattr(getattr(trainer, method), "_unsloth_cpu", False) is (preference == "1")
        before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        assert before and all(p.dtype == torch.float32 for p in before.values())
        trainer.train()
    finally:
        runtime.cpu_bf16_supported.cache_clear()
    moved = [n for n, p in model.named_parameters() if n in before and not torch.equal(before[n], p.detach())]
    # LoRA B starts at zero, so the first step moves exactly the B matrices.
    assert sorted(moved) == sorted(n for n in before if "lora_B" in n)


@pytest.mark.parametrize("kind", ["DPO", "KTO"])
def test_opt_out_and_subclasses_keep_trl_forward(tmp_path, monkeypatch, kind):
    monkeypatch.setenv("UNSLOTH_CPU_CHUNKED_PREFERENCE", "0")
    trainer, _, method = _trainer(tmp_path, kind)
    assert not getattr(getattr(trainer, method), "_unsloth_cpu", False)
    monkeypatch.delenv("UNSLOTH_CPU_CHUNKED_PREFERENCE")
    from unsloth_zoo.cpu.trainer import _install_chunked_preference_forward
    trainer_cls = type(trainer)
    overrides = [method, "get_batch_loss_metrics"] + (["compute_ref_log_probs"] if kind == "DPO" else ["_compute_kl_logps"])
    classes = []
    for name in overrides:
        original = getattr(trainer_cls, name)
        classes.append(type(f"Custom_{name}", (trainer_cls,), {name: lambda self, *a, _o = original, **k: _o(self, *a, **k)}))
    for cls in (*classes, trainer_cls):
        trainer.__class__ = cls
        trainer.__dict__.pop(method, None)
        assert _install_chunked_preference_forward(trainer) is (cls is trainer_cls), cls.__name__


def test_hooked_head_keeps_trl_scoring(tmp_path):
    trainer, model, method = _trainer(tmp_path, "DPO", lora = False)
    chunked = getattr(trainer, method)
    stock = getattr(type(trainer), method).__get__(trainer)
    batch = next(iter(trainer.get_train_dataloader()))
    handle = model.get_output_embeddings().register_forward_hook(lambda mod, i, o: o * 2)
    try:
        with torch.no_grad():
            c, s = chunked(model, batch), stock(model, batch)
    finally:
        handle.remove()
    for key in s:
        _close(c[key], s[key], 1e-6, key)


def _ld_rows():
    # Prompts longer than the completions: an absolute-position LD split scores every completion 0.
    long = "the a cat dog sat ran on under mat tree big small red blue the a cat dog"
    return [{"prompt": long, "chosen": "cat sat", "rejected": "dog ran on"},
            {"prompt": long + " mat", "chosen": "red blue tree", "rejected": "big"}]


def test_chunked_ld_dpo_prompt_longer_than_completion(tmp_path):
    trainer, model, method = _trainer(tmp_path, "DPO", lora = False, rows = _ld_rows(), ld_alpha = 0.5,
                                      per_device_train_batch_size = 2, max_prompt_length = 32)
    batch = next(iter(trainer.get_train_dataloader()))
    assert int(batch["prompt_attention_mask"].sum(1).min()) > int(batch["chosen_attention_mask"].sum(1).max())
    out = getattr(trainer, method)(model, batch)
    with torch.no_grad():
        want_c, want_r = _trl1_ld_logps(trainer, model, batch)
    _close(out["chosen_logps"], want_c, 1e-5, "chosen_logps")
    _close(out["rejected_logps"], want_r, 1e-5, "rejected_logps")
    (out["chosen_logps"] - out["rejected_logps"]).sum().backward()
    assert float(_base_head(model).weight.grad.abs().sum()) > 0


@pytest.mark.parametrize("config", [dict(rpo_alpha = 0.5), dict(loss_type = "sft")], ids = ["rpo", "sft"])
def test_chunked_nll_keeps_completion_token_id_zero(tmp_path, config):
    trainer, model, method = _trainer(tmp_path, "DPO", lora = False, **config)
    batch = next(iter(trainer.get_train_dataloader()))
    chosen = batch["chosen_input_ids"].clone()
    real = batch["chosen_attention_mask"].bool()
    chosen[:, ::2] = torch.where(real[:, ::2], torch.zeros_like(chosen[:, ::2]), chosen[:, ::2])
    batch = dict(batch, chosen_input_ids = chosen)
    with torch.no_grad():
        out = getattr(trainer, method)(model, batch)
        logps, mask = _completion_logps(trainer, model, batch)
    n = logps.shape[0] // 2
    _close(out["nll_loss"], -logps[:n][mask[:n]].mean(), 1e-5, "nll_loss")


@pytest.mark.parametrize("config", [dict(), dict(rpo_alpha = 0.5, use_weighting = True), dict(loss_type = "ipo", ld_alpha = 0.5),
                                    dict(use_logits_to_keep = True)],
                         ids = ["default", "rpo,wpo", "ipo,ld", "logits_to_keep"])
def test_frozen_head_dpo_scores_only_completion_rows(tmp_path, monkeypatch, config):
    """A frozen lm_head scores only completion rows; loss, metrics and adapter grads match scoring every row."""
    from unsloth_zoo.cpu import ops, trainer as cpu_trainer
    trainer, model, method = _trainer(tmp_path, "DPO", lora = True, **config)
    chunked = getattr(trainer, method)
    assert getattr(chunked, "_unsloth_cpu", False)
    monkeypatch.setenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", str(7 * _base_head(model).weight.shape[0]))
    batch = next(iter(trainer.get_train_dataloader()))
    chosen = batch["chosen_input_ids"].clone()
    real = batch["chosen_attention_mask"].bool()
    chosen[:, 1] = torch.where(real[:, 1], torch.zeros_like(chosen[:, 1]), chosen[:, 1])  # a real target id 0
    batch = dict(batch, chosen_input_ids = chosen)
    completion = int(batch["chosen_attention_mask"].sum() + batch["rejected_attention_mask"].sum())

    rows = []
    route = ops.cpu_chunked_log_probs
    monkeypatch.setattr(ops, "cpu_chunked_log_probs", lambda h, *a, **k: rows.append(h.shape[0]) or route(h, *a, **k))

    def run():
        rows.clear()
        loss, metrics, grads, _ = _step(trainer, model, method, chunked, batch)
        return loss, metrics, grads, list(rows)

    loss_c, metrics_c, grads_c, rows_c = run()
    every_row = cpu_trainer._chunked_token_logps
    monkeypatch.setattr(cpu_trainer, "_chunked_token_logps",
                        lambda *a, score_mask = None, **k: every_row(*a, **k))
    loss_s, metrics_s, grads_s, rows_s = run()
    assert len(rows_c) == len(rows_s) == 2
    assert all(r <= completion for r in rows_c)
    assert sum(rows_c) < sum(rows_s) / 2, (rows_c, rows_s)
    # Same per-row math; only the GEMM row count differs, which can move fp32 rounding.
    _close(loss_c, loss_s, 1e-6, "loss")
    assert metrics_c.keys() == metrics_s.keys()
    for key in metrics_s:
        _close(metrics_c[key], metrics_s[key], 1e-5, key)
    assert grads_c.keys() == grads_s.keys() and len(grads_s) > 0
    for name, grad in grads_s.items():
        scale = float(grad.abs().max()) or 1.0
        assert float((grads_c[name] - grad).abs().max()) / scale < 1e-5, name


def test_score_mask_under_fullgraph_compile():
    """Compiling the patched forward ignores the completion mask (data-dependent rows) and still matches eager."""
    from unsloth_zoo.cpu import loader
    from unsloth_zoo.cpu.trainer import _chunked_token_logps
    model, _ = loader.FastCPUModel.from_pretrained(tiny_snapshot(), dtype = torch.float32, load_in_4bit = False)
    model.lm_head.weight.requires_grad_(False)
    torch._dynamo.reset()
    compiled = torch.compile(model, fullgraph = True, backend = "eager")
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, model.config.vocab_size, (2, 12), generator = g)
    attention_mask = torch.ones_like(ids)
    targets = torch.roll(ids, -1, dims = 1)
    for kept in (10, 8, 5):
        mask = torch.zeros_like(ids, dtype = torch.bool)
        mask[:, 12 - kept // 2 - 1:-1] = True
        eager = _chunked_token_logps(model, model, ids, attention_mask, targets, score_mask = mask)
        out = _chunked_token_logps(model, compiled, ids, attention_mask, targets, score_mask = mask)
        _close(out["log_probs"][mask], eager["log_probs"][mask], 1e-5, "log_probs")
        _close(out["mean_logits"][mask], eager["mean_logits"][mask], 1e-5, "mean_logits")
        assert torch.count_nonzero(eager["log_probs"][~mask]) == 0


@pytest.mark.parametrize("calculate_kl", [True, False], ids = ["kl", "no_kl"])
@pytest.mark.parametrize("lora", [True, False], ids = ["lora", "full"])
def test_kto_precomputed_reference_is_chunked(tmp_path, monkeypatch, lora, calculate_kl):
    from unsloth_zoo.cpu import ops
    _kto_reference_cls()
    config = dict(precompute_ref_log_probs = True)
    if not calculate_kl:
        config["loss_type"] = "apo_zero_unpaired"
    trainer, model, method = _trainer(tmp_path, "KTO", lora = lora, **config)
    assert trainer.calculate_KL == calculate_kl
    chunked = trainer.compute_reference_log_probs
    assert getattr(chunked, "_unsloth_cpu", False), "the chunked reference scorer was not installed"
    stock = type(trainer).compute_reference_log_probs.__get__(trainer)
    batch = next(iter(trainer.get_train_dataloader()))
    for key in ("reference_logps", "reference_KL_logps"):
        batch.pop(key, None)
    ref_model = trainer.ref_model if trainer.ref_model is not None else model
    rows = []
    route = ops.cpu_chunked_log_probs
    monkeypatch.setattr(ops, "cpu_chunked_log_probs", lambda h, *a, **k: rows.append(h.shape[0]) or route(h, *a, **k))
    (out_c, calls_c) = _count_head_calls(ref_model, lambda: chunked(batch))
    monkeypatch.setattr(ops, "cpu_chunked_log_probs", route)
    prefixes = ("", "KL_") if calculate_kl else ("",)
    labelled = [int((batch[p + "completion_labels"][:, 1:] != -100).sum()) for p in prefixes]
    assert rows == labelled, (rows, labelled)
    (out_s, calls_s) = _count_head_calls(ref_model, lambda: stock(batch))
    assert calls_c == 0 and calls_s == (2 if calculate_kl else 1)
    _close(out_c[0], out_s[0], 1e-5, "completion_logps")
    if calculate_kl:
        _close(out_c[1], out_s[1], 1e-5, "KL_logps")
    else:
        assert out_c[1] is None and out_s[1] is None
    trainer.args.max_steps = 1
    trainer.train()


def _kto_reference_cls():
    _, trainer_cls, _ = _trl_cls("KTO")
    if getattr(trainer_cls, "compute_reference_log_probs", None) is None \
            or getattr(trainer_cls, "get_batch_loss_metrics", None) is None:
        pytest.skip("this TRL's KTOTrainer has no compute_reference_log_probs / get_batch_loss_metrics layout")
    return trainer_cls


@pytest.mark.parametrize("calculate_kl", [True, False], ids = ["kl", "no_kl"])
def test_kto_precomputed_reference_encoder_decoder_falls_back(calculate_kl):
    """Encoder-decoder batches have no completion_input_ids: the installed wrapper must hand them to TRL."""
    from transformers import T5Config, T5ForConditionalGeneration
    from unsloth_zoo.cpu.trainer import _install_chunked_preference_forward
    trainer_cls = _kto_reference_cls()
    torch.manual_seed(0)
    trainer = object.__new__(trainer_cls)
    trainer.is_encoder_decoder = True
    trainer.label_pad_token_id = -100
    trainer.calculate_KL = calculate_kl
    trainer.model = trainer.ref_model = T5ForConditionalGeneration(T5Config(
        vocab_size = 32, d_model = 16, d_kv = 8, d_ff = 32, num_layers = 1, num_heads = 2, decoder_start_token_id = 0)).eval()
    stock, handed = trainer.compute_reference_log_probs, []

    def spy(padded_batch):
        handed.append(padded_batch)
        return stock(padded_batch)

    # The wrapper wraps the instance attribute, so the spy proves the batch reached TRL's method.
    trainer.compute_reference_log_probs = spy
    _install_chunked_preference_forward(trainer)
    assert getattr(trainer.compute_reference_log_probs, "_unsloth_cpu", False)
    shapes = [("prompt_input_ids", 5), ("prompt_attention_mask", 5), ("completion_labels", 3), ("completion_attention_mask", 3)]
    batch = {p + k: torch.ones(2, n, dtype = torch.long) for p in (("", "KL_") if calculate_kl else ("",)) for k, n in shapes}
    try:
        ref = stock(batch)
    except KeyError as error:
        # TRL 0.27+ KTO has no encoder-decoder reference branch: falling back means raising TRL's own KeyError.
        with pytest.raises(KeyError) as raised:
            trainer.compute_reference_log_probs(batch)
        assert raised.value.args == error.args and handed == [batch]
        return
    out = trainer.compute_reference_log_probs(batch)
    assert handed == [batch]
    _close(out[0], ref[0], 0, "completion_logps")
    if calculate_kl:
        _close(out[1], ref[1], 0, "KL_logps")
    else:
        assert out[1] is None and ref[1] is None
