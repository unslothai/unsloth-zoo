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

"""Layer-major gradient accumulation (block_swap_layer_major): losses and LoRA / embedding / head gradients equal to
standard accumulation bitwise on a tiny Llama with LoRA (CPU), layer calls / recomputes counted, every protocol break
aborts before a decoder-layer gradient exists and puts the other gradients back. GPU tests run a real BlockSwap
(RAM and disk tiers): bitwise against standard accumulation and copies / reads per step divided by the micro-batch count."""

import contextlib
import functools
import importlib.util
import os
import sys
import threading
import warnings

import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "block_swap_layer_major_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap_layer_major.py"))
lm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lm)

torch.set_num_threads(min(4, torch.get_num_threads()))
_cuda = pytest.mark.skipif(not torch.cuda.is_available() or not sys.platform.startswith("linux"),
                           reason = "needs a CUDA / ROCm GPU on Linux")
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# Standard dense decoders: (config class, model class, extra config) by family, as transformers names them.
FAMILIES = {
    "llama": ("LlamaConfig", "LlamaForCausalLM", {"tie_word_embeddings": False}),
    "qwen2": ("Qwen2Config", "Qwen2ForCausalLM", {"tie_word_embeddings": False}),
    "qwen3": ("Qwen3Config", "Qwen3ForCausalLM", {"head_dim": 16, "tie_word_embeddings": False}),
    "mistral": ("MistralConfig", "MistralForCausalLM", {"tie_word_embeddings": False}),
    # Gemma: tied embedding / head (frozen under LoRA), soft-capping, sliding-window layers shorter than the batches.
    "gemma2": ("Gemma2Config", "Gemma2ForCausalLM", {"head_dim": 16, "sliding_window": 8}),
    "gemma3": ("Gemma3TextConfig", "Gemma3ForCausalLM", {"head_dim": 16, "sliding_window": 8}),
}


def _model(reentrant = True, layers = 4, dtype = torch.float32, device = "cpu", train_embed = False,
           train_head = False, seed = 0, arch = "llama", attn = "eager"):
    torch.manual_seed(seed)
    cfg_name, model_name, extra = FAMILIES[arch]
    if not hasattr(transformers, model_name):
        pytest.skip(f"transformers {transformers.__version__} has no {model_name}")
    cfg = getattr(transformers, cfg_name)(hidden_size = 64, intermediate_size = 128, num_hidden_layers = layers,
                                          num_attention_heads = 4, num_key_value_heads = 2, vocab_size = 256,
                                          max_position_embeddings = 256, **extra)
    cfg._attn_implementation = attn
    model = getattr(transformers, model_name)(cfg).to(dtype = dtype, device = device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": reentrant})
    model = peft.get_peft_model(model, peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = TARGETS,
                                                       lora_dropout = 0.0, init_lora_weights = False))
    model.enable_input_require_grads()
    base = model.get_base_model()
    if train_embed:
        base.model.embed_tokens.weight.requires_grad_(True)
    if train_head:
        base.lm_head.weight.requires_grad_(True)
    model.train()
    return model


def _batches(n = 3, device = "cpu", seed = 1):
    """Micro-batches of different lengths, right padded, with masked labels (as a padding collator makes)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for m in range(n):
        rows, cols = 2, 12 + 5 * m
        ids = torch.randint(0, 256, (rows, cols), generator = g)
        mask = torch.ones(rows, cols, dtype = torch.long)
        mask[1, cols - 3 - m:] = 0
        labels = ids.masked_fill(mask == 0, -100)
        out.append({k: v.to(device) for k, v in dict(input_ids = ids, attention_mask = mask, labels = labels).items()})
    items = sum(int((b["labels"][..., 1:] != -100).sum()) for b in out)
    return out, torch.tensor(items, device = device)


def _step(model, batch, items):
    out = model(**batch, num_items_in_batch = items)
    out.loss.backward()
    return out.loss.detach()


def _layers(model):
    return model.get_base_model().model.layers


def _grads(model):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}


def _assert_same(a, b):
    assert a.keys() == b.keys() and a
    for k in a:
        assert torch.equal(a[k], b[k]), k


def _standard(model, batches, items):
    model.zero_grad(set_to_none = True)
    losses = [_step(model, b, items) for b in batches]
    return losses, _grads(model)


def _layer_major(model, batches, items, swapper = None):
    model.zero_grad(set_to_none = True)
    fns = [lambda b = b: _step(model, b, items) for b in batches]
    losses, why = lm.run_layer_major(_layers(model), fns, swapper = swapper, model = model)
    if why is not None and why.startswith(lm.COMPILED_IN_WINDOW):
        # A compiled helper inside the layers built its no-grad variant in the window (non-reentrant standard
        # accumulation never runs it without gradients): rolled back; the next window finds it built.
        assert all(p.grad is None for p in model.parameters())
        losses, why = lm.run_layer_major(_layers(model), fns, swapper = swapper, model = model)
    assert why is None, why
    return losses, _grads(model)


class _Holds:
    """A stand-in swapper recording hold / unhold, as BlockSwap exposes them."""
    def __init__(self):
        self.log = []

    def hold(self, idx):
        self.log.append(("hold", idx))

    def unhold(self, idx):
        self.log.append(("unhold", idx))


@pytest.mark.parametrize("reentrant", [True, False])
@pytest.mark.parametrize("extra", ["lora", "embed", "head"])
def test_bitwise_equal_to_standard_accumulation(reentrant, extra):
    model = _model(reentrant, train_embed = extra == "embed", train_head = extra == "head")
    batches, items = _batches(3)
    base_losses, base_grads = _standard(model, batches, items)
    lm.layer_major_stats(reset = True)
    losses, grads = _layer_major(model, batches, items)
    for a, b in zip(base_losses, losses):
        assert torch.equal(a, b)
    _assert_same(base_grads, grads)
    if extra == "embed":
        assert any("embed_tokens" in k for k in grads)
    if extra == "head":
        assert any("lm_head" in k for k in grads)
    s = lm.layer_major_stats()
    assert (s["windows"], s["micro_batches"], s["layer_calls"], s["recomputes"], s["aborts"]) == (1, 3, 12, 12, 0)


def test_mean_loss_without_num_items_and_two_steps():
    """Per micro-batch mean loss / GA (no num_items_in_batch), and a second window on the same model."""
    model = _model()
    batches, _ = _batches(4, seed = 3)

    def step(b):
        out = model(**b)
        (out.loss / 4).backward()
        return out.loss.detach()

    for _ in range(2):
        model.zero_grad(set_to_none = True)
        base = [step(b) for b in batches]
        base_grads = _grads(model)
        model.zero_grad(set_to_none = True)
        losses, why = lm.run_layer_major(_layers(model), [lambda b = b: step(b) for b in batches], model = model)
        assert why is None
        assert all(torch.equal(a, b) for a, b in zip(base, losses))
        _assert_same(base_grads, _grads(model))
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(p.grad, alpha = -1e-2)


def test_holds_each_layer_once_per_pass():
    model = _model()
    batches, items = _batches(3)
    holds = _Holds()
    _layer_major(model, batches, items, swapper = holds)
    L = len(_layers(model))
    forward = [x for l in range(L) for x in (("hold", l), ("unhold", l))]
    backward = [x for l in reversed(range(L)) for x in (("hold", l), ("unhold", l))]
    assert holds.log == forward + backward


def test_class_call_restored_and_layers_untouched_outside_a_window():
    model = _model()
    cls = type(_layers(model)[0])
    before = cls.__dict__.get("__call__")
    batches, items = _batches(2)
    _layer_major(model, batches, items)
    assert cls.__dict__.get("__call__") is before
    lm.layer_major_stats(reset = True)
    model.zero_grad(set_to_none = True)
    _step(model, batches[0], items)
    assert lm.layer_major_stats()["layer_calls"] == 0


def _abort_case(model, batches, items, fns = None):
    model.zero_grad(set_to_none = True)
    lm.layer_major_stats(reset = True)
    fns = fns or [lambda b = b: _step(model, b, items) for b in batches]
    losses, why = lm.run_layer_major(_layers(model), fns, model = model)
    if why is not None and why.startswith(lm.COMPILED_IN_WINDOW):
        # The process's first window built a compiled helper (Unsloth's causal mask builder): rolled back, as a
        # trainer's first window after an uncompiled standard step would. The next window shows the abort under test.
        assert all(p.grad is None for p in model.parameters())
        lm.layer_major_stats(reset = True)
        losses, why = lm.run_layer_major(_layers(model), fns, model = model)
    assert losses is None and why
    assert lm.layer_major_stats()["aborts"] == 1
    return why


def _manual_forward(model, b, between = None):
    """The decoder loop by hand, so a test can change the hidden states between two layers."""
    decoder = model.get_base_model().model
    x = decoder.embed_tokens(b["input_ids"])
    pe = decoder.rotary_emb(x, torch.arange(x.shape[1])[None])
    for k, layer in enumerate(_layers(model)):
        x = layer(x, position_embeddings = pe)
        x = x[0] if isinstance(x, tuple) else x
        if between is not None and k == 0:
            x = between(x)
    return x.float().pow(2).mean()


def test_abort_when_hidden_states_change_between_layers():
    model = _model()
    batches, items = _batches(2)

    def fn(b):
        loss = _manual_forward(model, b, between = lambda x: x * 1.0)
        loss.backward()
        return loss.detach()

    why = _abort_case(model, batches, items, [lambda b = b: fn(b) for b in batches])
    assert "changed between" in why
    assert _grads(model) == {}
    # The same micro-batches then run the standard way.
    _standard(model, batches, items)


def test_manual_loop_matches_standard():
    """A hand-written decoder loop (no transformers model forward) through the window, against running it plainly."""
    model = _model()
    batches, _ = _batches(3)

    def fn(b):
        loss = _manual_forward(model, b)
        loss.backward()
        return loss.detach()

    model.zero_grad(set_to_none = True)
    base = [fn(b) for b in batches]
    base_grads = _grads(model)
    model.zero_grad(set_to_none = True)
    losses, why = lm.run_layer_major(_layers(model), [lambda b = b: fn(b) for b in batches], model = model)
    assert why is None
    assert all(torch.equal(a, b) for a, b in zip(base, losses))
    _assert_same(base_grads, _grads(model))


def test_abort_in_the_loss_part_restores_outside_gradients():
    """A second forward after the last layer (two model calls per micro-batch) aborts in the loss part: the head's
    gradient written by the first micro-batch is put back, no decoder-layer gradient exists."""
    model = _model(train_head = True)
    batches, items = _batches(2)

    def twice(b):
        loss = _step(model, b, items)
        model(**b)
        return loss

    why = _abort_case(model, batches, items, [lambda b = b: twice(b) for b in batches])
    assert "called decoder layer 0" in why
    assert _grads(model) == {}


def test_abort_on_an_input_that_needs_grad_besides_hidden_states():
    """A layer input with a graph of its own (position embeddings that need gradients) would lose it."""
    model = _model()
    batches, items = _batches(2)
    decoder = model.get_base_model().model

    def fn(b):
        x = decoder.embed_tokens(b["input_ids"])
        cos, sin = decoder.rotary_emb(x, torch.arange(x.shape[1])[None])
        cos = cos.clone().requires_grad_(True)
        for layer in _layers(model):
            x = layer(x, position_embeddings = (cos, sin))
        return x

    why = _abort_case(model, batches, items, [lambda b = b: fn(b) for b in batches])
    assert "other than the hidden states" in why


def test_abort_on_a_checkpoint_around_the_layer_call():
    """A reentrant checkpoint the model applies around the layer call runs it with gradients off."""
    from torch.utils.checkpoint import checkpoint
    model = _model()
    batches, items = _batches(2)
    decoder = model.get_base_model().model
    layer = _layers(model)[0]
    layer.gradient_checkpointing = False

    def fn(b):
        x = decoder.embed_tokens(b["input_ids"])
        pe = decoder.rotary_emb(x, torch.arange(x.shape[1])[None])
        return checkpoint(lambda t: layer(t, position_embeddings = pe), x, use_reentrant = True)

    why = _abort_case(model, batches, items, [lambda b = b: fn(b) for b in batches])
    assert "gradients off" in why


def test_real_errors_are_raised_and_classes_restored():
    model = _model()
    batches, items = _batches(2)
    cls = type(_layers(model)[0])
    before = cls.__dict__.get("__call__")

    def boom(b):
        model(**b)
        raise ValueError("boom")

    with pytest.raises(ValueError, match = "boom"):
        lm.run_layer_major(_layers(model), [lambda b = b: boom(b) for b in batches], model = model)
    assert cls.__dict__.get("__call__") is before


def test_dropout_masks_replayed_in_the_recompute():
    """With one micro-batch the window draws dropout masks in the standard order, and the recompute replays them:
    bitwise equal to standard checkpointed training with lora_dropout."""
    for reentrant in (True, False):
        model = _model(reentrant)
        for mod in model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = 0.5
        batches, items = _batches(1)
        torch.manual_seed(7)
        base_losses, base_grads = _standard(model, batches, items)
        torch.manual_seed(7)
        losses, grads = _layer_major(model, batches, items)
        assert torch.equal(base_losses[0], losses[0])
        _assert_same(base_grads, grads)


@_cuda
def test_gpu_dropout_replayed_on_the_layers_device():
    """A model on a CUDA device other than the current one: the recompute replays that device's generator."""
    n_dev = torch.cuda.device_count()
    dev = torch.device("cuda", n_dev - 1)
    model = _model(device = dev)
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.5
    batches, items = _batches(1, device = dev)
    with torch.cuda.device(0):
        torch.manual_seed(7)
        base_losses, base_grads = _standard(model, batches, items)
        torch.manual_seed(7)
        losses, grads = _layer_major(model, batches, items)
    assert torch.equal(base_losses[0], losses[0])
    _assert_same(base_grads, grads)


def test_loss_on_intermediate_hidden_states_is_refused():
    """A loss term on an intermediate layer's output: autograd interleaves its contribution with the decoder's, the
    window would add it first (cancelling terms change the result), so it is refused."""
    model = _model()
    batches, _ = _batches(3)

    def step(b):
        decoder = model.get_base_model().model
        x = decoder.embed_tokens(b["input_ids"])
        pe = decoder.rotary_emb(x, torch.arange(x.shape[1])[None])
        mid = None
        for k, layer in enumerate(_layers(model)):
            x = layer(x, position_embeddings = pe)
            x = x[0] if isinstance(x, tuple) else x
            mid = x if k == 1 else mid
        loss = x.float().pow(2).mean() + 1e-1 * mid.float().square().mean()
        loss.backward()
        return loss.detach()

    model.zero_grad(set_to_none = True)
    losses, why = lm.run_layer_major(_layers(model), [lambda b = b: step(b) for b in batches], model = model)
    assert losses is None and "intermediate decoder output" in why
    assert _grads(model) == {}


def test_output_recorder_hooks_abort_or_match():
    """transformers' output_hidden_states records layer outputs (4.x by swapping module forwards per call, kept per
    thread inside a window; 5.x with forward hooks into the calling thread's collector). A loss on an intermediate
    hidden state is refused, and no capture wrapper outlives the window."""
    model = _model()
    batches, items = _batches(2)

    def step(b):
        out = model(**b, num_items_in_batch = items, output_hidden_states = True)
        loss = out.loss + 1e-3 * out.hidden_states[2].float().square().mean()
        loss.backward()
        return loss.detach()

    model.zero_grad(set_to_none = True)
    base = [step(b) for b in batches]
    base_grads = _grads(model)
    model.zero_grad(set_to_none = True)
    losses, why = lm.run_layer_major(_layers(model), [lambda b = b: step(b) for b in batches], model = model)
    assert all(getattr(m.__dict__["forward"], "__self__", None) is m for m in model.modules() if "forward" in m.__dict__)
    if losses is None:
        # 4.x with output_hidden_states asked per call (no per-thread forwards for it): the swapped forward aborts.
        assert "intermediate decoder output" in why or "output recorders" in why, why
        assert _grads(model) == {}
    else:
        assert all(torch.equal(a, b) for a, b in zip(base, losses))
        _assert_same(base_grads, _grads(model))


def test_abort_on_a_loss_on_the_first_layer_input():
    """A trainable embedding whose output also feeds a loss term: the loss part consumes the input-side graph
    before the window's backward, so the window aborts and puts the embedding gradient back."""
    model = _model(train_embed = True)
    batches, items = _batches(2)
    decoder = model.get_base_model().model

    def fn(b):
        x0 = decoder.embed_tokens(b["input_ids"])
        pe = decoder.rotary_emb(x0, torch.arange(x0.shape[1])[None])
        x = x0
        for layer in _layers(model):
            x = layer(x, position_embeddings = pe)
            x = x[0] if isinstance(x, tuple) else x
        loss = x.float().pow(2).mean() + x0.float().square().mean()
        loss.backward()
        return loss.detach()

    why = _abort_case(model, batches, items, [lambda b = b: fn(b) for b in batches])
    assert "first decoder layer's input" in why
    assert _grads(model) == {}


def test_abort_restores_decoder_gradients_written_by_the_loss_part():
    """A regulariser on a decoder weight writes its gradient in the loss part; a later abort puts it back too."""
    model = _model()
    batches, items = _batches(2)
    weight = next(p for n, p in _layers(model)[1].named_parameters() if p.requires_grad)

    def fn(b):
        out = model(**b, num_items_in_batch = items)
        (out.loss + weight.square().sum()).backward()
        model(**b)   # a second forward: protocol break in the loss part
        return out.loss.detach()

    why = _abort_case(model, batches, items, [lambda b = b: fn(b) for b in batches])
    assert "called decoder layer 0" in why
    assert _grads(model) == {}


def test_abort_on_a_live_kv_cache():
    """use_cache without checkpointing hands the layers a cache the recompute would update twice."""
    model = _model()
    model.get_base_model().gradient_checkpointing_disable()
    model.config.use_cache = True
    batches, items = _batches(2)

    def fn(b):
        out = model(**b, num_items_in_batch = items, use_cache = True)
        out.loss.backward()
        return out.loss.detach()

    why = _abort_case(model, batches, items, [lambda b = b: fn(b) for b in batches])
    assert "live KV cache" in why
    assert _grads(model) == {}


def test_out_of_memory_in_the_decoder_backward_is_an_abort():
    """The recompute runs out of memory after the loss parts wrote the head gradient: every gradient put back."""
    model = _model(train_head = True)
    batches, items = _batches(2)
    mlp = _layers(model)[1].mlp
    real = mlp.forward

    def oom(*args, **kwargs):   # inside the layer body (forward hooks are refused up front)
        if torch.is_grad_enabled():
            raise torch.OutOfMemoryError("simulated")
        return real(*args, **kwargs)

    mlp.forward = oom
    try:
        why = _abort_case(model, batches, items)
    finally:
        del mlp.forward
    assert "out of memory" in why
    assert _grads(model) == {}


def test_out_of_memory_in_the_forward_frees_its_tensors():
    """An out-of-memory error in a worker's forward is an abort, and the tensors its frames held are freed when
    the call returns (no reference cycle through the stored traceback)."""
    import weakref
    model = _model()
    batches, items = _batches(2)
    refs = []

    mlp = _layers(model)[2].mlp
    real = mlp.forward

    def oom(*args, **kwargs):   # inside the layer body (forward hooks are refused up front)
        if not torch.is_grad_enabled():
            big = torch.empty(1 << 16)
            refs.append(weakref.ref(big))
            raise torch.OutOfMemoryError("simulated")
        return real(*args, **kwargs)

    mlp.forward = oom
    try:
        why = _abort_case(model, batches, items)
    finally:
        del mlp.forward
    assert "OutOfMemoryError" in why
    assert refs and all(r() is None for r in refs)
    assert _grads(model) == {}


def test_distributed_is_refused(monkeypatch):
    model = _model()
    batches, items = _batches(2)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a, **k: 2)
    losses, why = lm.run_layer_major(_layers(model), [lambda b = b: _step(model, b, items) for b in batches],
                                     model = model)
    assert losses is None and "distributed" in why
    assert _grads(model) == {}


class _Votes:
    """Fake MIN all-reduce: records votes; other ranks vote True unless `others` overrides a stage."""
    def __init__(self, events = None, **others):
        self.calls, self.others = [], others
        self.events = events if events is not None else []

    def __call__(self, ok, stage):
        self.calls.append((ok, stage))
        self.events.append(("vote", stage))
        return ok and self.others.get(stage, True)


def _voting_fns(model, batches, items, events, fail = None):
    def fn(m, b):
        out = model(**b, num_items_in_batch = items)
        events.append(("loss", m))   # the loss part: where a trainer's metric gathers run
        if fail is not None:
            fail(m)
        out.loss.backward()
        return out.loss.detach()
    return [functools.partial(fn, m, b) for m, b in enumerate(batches)]


def test_ranks_vote_before_the_loss_parts_and_after_the_backward():
    """Forward vote before any loss part, commit vote after the decoder backward; gradients bitwise as standard."""
    model = _model()
    batches, items = _batches(3)
    _, base = _standard(model, batches, items)
    model.zero_grad(set_to_none = True)
    events = []
    votes = _Votes(events)
    losses, why = lm.run_layer_major(_layers(model), _voting_fns(model, batches, items, events), model = model,
                                     agree = votes)
    assert why is None and losses is not None
    assert votes.calls == [(True, "forward"), (True, "commit")]
    assert events[0] == ("vote", "forward") and events[-1] == ("vote", "commit")
    assert [e for e in events if e[0] == "loss"] == [("loss", 0), ("loss", 1), ("loss", 2)]
    _assert_same(base, _grads(model))


def test_distributed_runs_with_a_rank_vote(monkeypatch):
    model = _model()
    batches, items = _batches(2)
    _, base = _standard(model, batches, items)
    model.zero_grad(set_to_none = True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a, **k: 2)
    votes = _Votes()
    losses, why = lm.run_layer_major(_layers(model), _voting_fns(model, batches, items, []), model = model,
                                     agree = votes)
    assert why is None and votes.calls == [(True, "forward"), (True, "commit")]
    _assert_same(base, _grads(model))


def test_another_rank_voting_no_before_the_loss_parts_rolls_back():
    """No loss part runs on this rank (its collectives would wait for a rank that is already rolling back)."""
    model = _model(train_head = True)
    batches, items = _batches(2)
    events = []
    votes = _Votes(events, forward = False)
    model.zero_grad(set_to_none = True)
    lm.layer_major_stats(reset = True)
    losses, why = lm.run_layer_major(_layers(model), _voting_fns(model, batches, items, events), model = model,
                                     agree = votes)
    assert losses is None and "another rank" in why
    assert votes.calls == [(True, "forward")]
    assert not any(e[0] == "loss" for e in events)
    assert _grads(model) == {} and lm.layer_major_stats()["aborts"] == 1


def test_another_rank_voting_no_at_commit_restores_gradients_and_rng():
    model = _model(train_head = True)
    batches, items = _batches(2)
    model.zero_grad(set_to_none = True)
    _step(model, batches[0], items)          # gradients the step already holds
    before = _grads(model)
    torch.manual_seed(5)
    expect = torch.rand(3)
    torch.manual_seed(5)
    votes = _Votes(commit = False)

    def draw(m):
        torch.rand(1)

    # Each micro-batch draws one number: the plan says so, so the window reaches the commit vote.
    a = lm.rng_snapshot()
    torch.rand(1)
    plan = [lm.rng_consumption(a, lm.rng_snapshot())]
    torch.manual_seed(5)
    losses, why = lm.run_layer_major(_layers(model), _voting_fns(model, batches, items, [], fail = draw),
                                     model = model, agree = votes, rng_plan = plan)
    assert losses is None and "another rank" in why
    assert votes.calls == [(True, "forward"), (True, "commit")]
    _assert_same(before, _grads(model))
    assert torch.equal(torch.rand(3), expect)


def test_a_local_abort_votes_no_once():
    model = _model()
    batches, items = _batches(2)
    votes = _Votes()

    def fn(b):
        loss = _manual_forward(model, b, between = lambda x: x * 1.0)
        loss.backward()
        return loss.detach()

    model.zero_grad(set_to_none = True)
    losses, why = lm.run_layer_major(_layers(model), [lambda b = b: fn(b) for b in batches], model = model,
                                     agree = votes)
    assert losses is None and "changed between" in why
    assert votes.calls == [(False, "forward")]


@pytest.mark.parametrize("why", ["no model", "concurrent", "tied"])
def test_a_refused_window_still_votes(why, monkeypatch):
    """Every rank votes, also one that refuses before its window starts: the others must not wait for it."""
    model = _model()
    batches, items = _batches(2)
    votes = _Votes()
    fns = _voting_fns(model, batches, items, [])
    if why == "no model":
        losses, reason = lm.run_layer_major(_layers(model), fns, agree = votes)
    elif why == "concurrent":
        assert lm._WINDOW_LOCK.acquire(blocking = False)
        try:
            losses, reason = lm.run_layer_major(_layers(model), fns, model = model, agree = votes)
        finally:
            lm._WINDOW_LOCK.release()
    else:
        monkeypatch.setattr(lm, "_tied_trainable_io", lambda model: True)
        losses, reason = lm.run_layer_major(_layers(model), fns, model = model, agree = votes)
    assert losses is None and reason
    assert votes.calls == [(False, "forward")]


def test_a_backward_abort_votes_no_at_commit():
    model = _model()
    batches, items = _batches(2)
    mlp = _layers(model)[1].mlp
    real = mlp.forward

    def oom(*args, **kwargs):
        if torch.is_grad_enabled():
            raise torch.OutOfMemoryError("simulated")
        return real(*args, **kwargs)

    votes = _Votes()
    mlp.forward = oom
    try:
        model.zero_grad(set_to_none = True)
        losses, why = lm.run_layer_major(_layers(model), _voting_fns(model, batches, items, []), model = model,
                                         agree = votes)
    finally:
        del mlp.forward
    assert losses is None and "out of memory" in why
    assert votes.calls == [(True, "forward"), (False, "commit")]
    assert _grads(model) == {}


def test_an_out_of_memory_error_in_a_loss_part_after_the_vote_is_raised():
    """An error after the forward vote propagates (a rollback could pair with another rank's collective)."""
    model = _model(train_head = True)
    batches, items = _batches(2)

    def fail(m):
        if m == 1:
            raise torch.OutOfMemoryError("simulated")

    votes = _Votes()
    model.zero_grad(set_to_none = True)
    with pytest.raises(torch.OutOfMemoryError):
        lm.run_layer_major(_layers(model), _voting_fns(model, batches, items, [], fail = fail), model = model,
                           agree = votes)
    assert votes.calls == [(True, "forward")]
    assert _grads(model) == {}
    losses, why = lm.run_layer_major(_layers(model), _voting_fns(model, batches, items, [], fail = fail),
                                     model = model)
    assert losses is None and "OutOfMemoryError" in why


def test_caller_autocast_reaches_the_micro_batches():
    # Non-reentrant: older torch's reentrant checkpoint under CPU autocast leaves the LoRA weights without
    # gradients even in standard accumulation.
    model = _model(reentrant = False)
    batches, items = _batches(2)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        base_losses, base_grads = _standard(model, batches, items)
        losses, grads = _layer_major(model, batches, items)
    assert all(torch.equal(a, b) for a, b in zip(base_losses, losses))
    _assert_same(base_grads, grads)


def test_abort_on_in_place_writes_between_layers():
    model = _model()
    batches, items = _batches(2)

    def under_grad(b):
        return _manual_forward(model, b, between = lambda x: x.mul_(1.0))

    def under_no_grad(b):
        def write(x):
            with torch.no_grad():
                x.mul_(1.0)
            return x
        return _manual_forward(model, b, between = write)

    for fn in (under_grad, under_no_grad):
        why = _abort_case(model, batches, items, [lambda b = b: fn(b) for b in batches])
        assert "in place" in why or "changed between" in why, why


def test_saved_tensor_hooks_are_refused():
    model = _model()
    batches, items = _batches(2)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        losses, why = lm.run_layer_major(_layers(model), [lambda b = b: _step(model, b, items) for b in batches],
                                         model = model)
    assert losses is None and "saved-tensor hooks" in why
    assert _grads(model) == {}


# ---------------------------------------------------------------- review fixes (each fails without its fix)
class _Toy(torch.nn.Module):
    def __init__(self, w = 16):
        super().__init__()
        self.lin = torch.nn.Linear(w, w)

    def forward(self, x, cache = None, **kwargs):
        if cache is not None:
            cache.n += 1
        return torch.tanh(self.lin(x))


def _toy_stack(cls = _Toy, n = 3, seed = 0):
    torch.manual_seed(seed)
    return torch.nn.ModuleList([cls() for _ in range(n)])


def _toy_run(layers, fns):
    for p in layers.parameters():
        p.grad = None
    return lm.run_layer_major(layers, fns, model = layers)


def _toy_x(m):
    return torch.randn(2, 5, 16, generator = torch.Generator().manual_seed(m))


def test_nested_auxiliary_layer_outputs_abort():
    class Aux(_Toy):
        def forward(self, x, **kwargs):
            h = torch.tanh(self.lin(x))
            return h, {"aux": h.square().mean()}

    layers = _toy_stack(Aux)

    def fn(m):
        x, aux = _toy_x(m), 0
        for layer in layers:
            x, extra = layer(x)
            aux = aux + extra["aux"]
        (x.sum() + aux).backward()

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None and "not the hidden states" in why
    assert all(p.grad is None for p in layers.parameters())


def test_attention_recorder_aborts_or_matches():
    """transformers' output_attentions capture inside the decoder (no-grad there): abort, never a silent drop.
    Non-reentrant checkpointing: there standard accumulation differentiates the attentions."""
    model = _model(reentrant = False)
    batches, items = _batches(2)

    def step(b):
        out = model(**b, num_items_in_batch = items, output_attentions = True)
        loss = out.loss + out.attentions[1].float().square().mean()
        loss.backward()
        return loss.detach()

    model.zero_grad(set_to_none = True)
    base = [step(b) for b in batches]
    base_grads = _grads(model)
    model.zero_grad(set_to_none = True)
    losses, why = lm.run_layer_major(_layers(model), [lambda b = b: step(b) for b in batches], model = model)
    if losses is None:
        assert any(k in why for k in ("output_attentions", "output recorders", "not the hidden states", "forward hooks")), why
        assert _grads(model) == {}
    else:
        assert all(torch.equal(a, b) for a, b in zip(base, losses))
        _assert_same(base_grads, _grads(model))


@pytest.mark.parametrize("where", ["positional", "cache_params"])
def test_positional_and_state_caches_abort(where):
    class FakeCache:
        n = 0

    layers = _toy_stack()
    cache = FakeCache()

    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x, cache) if where == "positional" else layer(x, cache_params = cache)
        x.sum().backward()

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None and "live KV cache" in why
    assert cache.n == 0


def test_a_second_window_is_refused_while_one_runs():
    outer, inner = _toy_stack(seed = 0), _toy_stack(seed = 1)
    seen = []

    def fn(m):
        if m == 0:
            seen.append(_toy_run(inner, [lambda: None]))
        x = _toy_x(m)
        for layer in outer:
            x = layer(x)
        x.sum().backward()

    losses, why = _toy_run(outer, [functools.partial(fn, m) for m in range(2)])
    assert why is None
    assert seen[0][0] is None and "another layer-major window" in seen[0][1]
    assert "__call__" not in _Toy.__dict__


def test_saved_tensor_hooks_inside_a_micro_batch_abort():
    layers = _toy_stack()

    def fn(m):
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
            x = _toy_x(m)
            for layer in layers:
                x = layer(x)
            x.sum().backward()

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None and "inside the micro-batch" in why


def test_saved_tensor_hooks_detected_without_the_private_query(monkeypatch):
    monkeypatch.delattr(torch._C._autograd, "_top_saved_tensors_default_hooks", raising = False)
    assert lm._saved_tensor_hooks_active() is False
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        assert lm._saved_tensor_hooks_active() is True


def test_out_of_memory_saving_existing_gradients_is_a_refusal(monkeypatch):
    layers = _toy_stack()
    for p in layers.parameters():
        p.grad = torch.ones_like(p)

    def clone(self, *a, **k):
        raise torch.OutOfMemoryError("simulated")

    fns = [lambda: None, lambda: None]
    monkeypatch.setattr(torch.Tensor, "clone", clone)
    losses, why = lm.run_layer_major(layers, fns, model = layers)
    monkeypatch.undo()
    assert losses is None and "out of memory" in why
    assert all(torch.equal(p.grad, torch.ones_like(p)) for p in layers.parameters())


class _Calls(_Toy):
    """Computes something else in the window's recompute (the calling thread's backward) than in its forward
    (the micro-batch workers)."""
    def forward(self, x, **kwargs):
        return self.out(torch.tanh(self.lin(x)), threading.current_thread() is threading.main_thread())


def test_replay_output_mismatch_rolls_back():
    class GradOnlyAux(_Calls):
        def out(self, h, recompute):
            return (h, h.sum()) if recompute else h

    layers = _toy_stack(GradOnlyAux)
    head = torch.nn.Parameter(torch.ones(16))

    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x)
            x = x[0] if isinstance(x, tuple) else x
        (x * head).sum().backward()

    head.grad = None
    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None and "recompute" in why
    assert all(p.grad is None for p in layers.parameters())


def test_recompile_limit_in_the_backward_rolls_back():
    exc = pytest.importorskip("torch._dynamo.exc")
    kind = getattr(exc, "FailOnRecompileLimitHit", None) or getattr(exc, "RecompileLimitExceeded", None)
    if kind is None:
        pytest.skip("no recompile-limit exception in this torch")

    class Limited(_Calls):
        def out(self, h, recompute):
            if recompute:
                raise kind("simulated")
            return h

    layers = _toy_stack(Limited)

    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x)
        x.sum().backward()

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None and "recompile limit" in why


def test_abort_restores_the_rng_state():
    """Draws made in an abandoned window (NEFTune noise) are not consumed: the retry draws the same numbers."""
    layers = _toy_stack()

    def fn(m):
        torch.rand(3)
        x = _toy_x(m)
        for layer in layers:
            x = layer(x)
        x.sum().backward()
        layers[0](x)   # a second forward: protocol break in the loss part

    torch.manual_seed(11)
    expect = torch.rand(3)
    torch.manual_seed(11)
    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None
    assert torch.equal(torch.rand(3), expect)


def test_tied_trainable_embedding_and_head_are_refused():
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
                                   num_attention_heads = 2, num_key_value_heads = 1, vocab_size = 64,
                                   tie_word_embeddings = True)
    model = transformers.LlamaForCausalLM(cfg)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    losses, why = lm.run_layer_major(model.model.layers, [lambda: None, lambda: None], model = model)
    assert losses is None and "share a trainable weight" in why


def test_input_hooks_do_not_outlive_the_window():
    layers = _toy_stack()
    x0 = torch.randn(2, 5, 16, requires_grad = True)

    def fn(m):
        x = x0
        for layer in layers:
            x = layer(x)
        x.sum().backward()

    for _ in range(3):
        losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
        assert why is None
    assert not (x0._backward_hooks or {})


def test_forward_input_keeps_requires_grad():
    """A reentrant checkpoint hands its no-grad forward an input that requires grad; compiled guards see the same."""
    seen = []

    class Seen(_CkptToy):
        def _inner(self, x, past_key_value = None):
            seen.append((torch.is_grad_enabled(), x.requires_grad))
            return super()._inner(x)

    layers = _toy_stack(Seen)

    def fn(m):
        x = _toy_x(m).requires_grad_(True)
        for layer in layers:
            x = layer(x)
        x.sum().backward()

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert why is None
    assert (False, True) in seen


# ---------------------------------------------------------------- round 2 review fixes
@pytest.mark.parametrize("arch", sorted(FAMILIES))
def test_dense_families_bitwise(arch):
    """Every standard dense decoder family the trainer engages automatically: losses and LoRA gradients bitwise."""
    model = _model(False, arch = arch)
    batches, items = _batches()
    base_losses, base_grads = _standard(model, batches, items)
    losses, grads = _layer_major(model, batches, items)
    assert all(torch.equal(a, b) for a, b in zip(base_losses, losses))
    _assert_same(base_grads, grads)


def _skip_aware_flag(cls, monkeypatch):
    """Unsloth's gradient_checkpointing class property (every-N-layer checkpointing): a getter / setter pair with no
    deleter, the value kept under another instance key, a marked layer reads False."""
    def _get(self):
        if self.__dict__.get("_unsloth_every_n_skip", False):
            return False
        return self.__dict__.get("_unsloth_gc_flag", self.__dict__.get("gradient_checkpointing", False))

    def _set(self, value):
        self.__dict__["_unsloth_gc_flag"] = value

    monkeypatch.setattr(cls, "gradient_checkpointing", property(_get, _set), raising = False)


@pytest.mark.parametrize("installed", ["before_model", "after_model", "every_2_layers"])
def test_gradient_checkpointing_class_property(monkeypatch, installed):
    """Unsloth installs the flag as a class property; the window turns it off and back on without deleting it."""
    if installed == "before_model":
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer
        _skip_aware_flag(LlamaDecoderLayer, monkeypatch)
    model = _model(False)
    layers = _layers(model)
    if installed != "before_model":
        _skip_aware_flag(type(layers[0]), monkeypatch)
    if installed == "every_2_layers":
        for i, layer in enumerate(layers):
            if "gradient_checkpointing" in layer.__dict__:
                layer.__dict__["_unsloth_gc_flag"] = layer.__dict__.pop("gradient_checkpointing")
            if i % 2:
                layer.__dict__["_unsloth_every_n_skip"] = True
    keys = ("gradient_checkpointing", "_unsloth_gc_flag", "_unsloth_every_n_skip")
    state = [{k: l.__dict__[k] for k in keys if k in l.__dict__} for l in layers]
    flags = [l.gradient_checkpointing for l in layers]
    assert any(flags)
    batches, items = _batches()
    base_losses, base_grads = _standard(model, batches, items)
    lm.layer_major_stats(reset = True)
    losses, grads = _layer_major(model, batches, items)
    assert all(torch.equal(a, b) for a, b in zip(base_losses, losses))
    _assert_same(base_grads, grads)
    assert lm.layer_major_stats()["recomputes"] == 3 * len(layers)
    assert [l.gradient_checkpointing for l in layers] == flags
    assert [{k: l.__dict__[k] for k in keys if k in l.__dict__} for l in layers] == state


def _smart_gradient_checkpointing(monkeypatch):
    """Unsloth's smart gradient checkpointing (what use_gradient_checkpointing = "unsloth" patches in at
    max_seq_length >= 512; its device buffers are CUDA ones), undone after the test."""
    gc = pytest.importorskip("unsloth_zoo.gradient_checkpointing")
    import transformers.modeling_utils as mu
    for owner, name in ((torch.utils.checkpoint, "CheckpointFunction"), (torch.utils.checkpoint, "checkpoint"),
                        (mu, "checkpoint")):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    for name in ("_old_CheckpointFunction", "_old_checkpoint"):
        monkeypatch.delattr(torch.utils.checkpoint, name, raising = False)
    gc.patch_unsloth_smart_gradient_checkpointing(dtype = torch.bfloat16)
    assert torch.utils.checkpoint.CheckpointFunction is gc.UnslothCheckpointFunction
    return gc


def _unsloth_ckpt_case(model, gc, ckpt):
    layers = _layers(model)
    if ckpt == "unsloth_gradient_checkpoint":
        for layer in layers:
            layer._gradient_checkpointing_func = gc.unsloth_gradient_checkpoint
    elif ckpt == "torch":
        # torch's own reentrant checkpoint, which runs UnslothCheckpointFunction once it is patched in.
        for layer in layers:
            layer._gradient_checkpointing_func = functools.partial(torch.utils.checkpoint._old_checkpoint,
                                                                   use_reentrant = True)
    else:
        assert layers[0]._gradient_checkpointing_func.func is gc.unsloth_checkpoint
    device = next(model.parameters()).device
    batches, items = _batches(device = device)
    base_losses, base_grads = _standard(model, batches, items)
    for step in range(2):
        lm.layer_major_stats(reset = True)
        losses, grads = _layer_major(model, batches, items)
        s = lm.layer_major_stats()
        assert (s["windows"], s["recomputes"], s["aborts"]) == (1, 3 * len(layers), 0), s
        assert all(torch.equal(a, b) for a, b in zip(base_losses, losses))
        _assert_same(base_grads, grads)


def test_moe_routing_under_unsloth_checkpoint_is_replayed():
    """Unsloth's checkpoint replays the forward's MoE routing in its recompute; the window keeps a routing frame per
    layer and micro-batch and replays it the same way: bitwise to standard, every frame reused."""
    gc = pytest.importorskip("unsloth_zoo.gradient_checkpointing")

    class Routed(_CkptToy):
        def _inner(self, x, past_key_value = None):
            logits = self.lin(x)
            weights, index = torch.softmax(logits, -1).topk(2, dim = -1)
            index, weights = gc.moe_checkpoint_routing(self, index, weights)
            return torch.tanh(logits) * weights.sum(-1, keepdim = True)

    torch.manual_seed(0)
    layers = torch.nn.ModuleList([Routed(gc.unsloth_gradient_checkpoint) for _ in range(3)])
    for fn in _ckpt_fns(layers):
        fn()
    base = {n: p.grad.clone() for n, p in layers.named_parameters()}
    gc.MOE_GC_ROUTING_STATS.clear()
    lm.layer_major_stats(reset = True)
    losses, why = _toy_run(layers, _ckpt_fns(layers))
    assert why is None, why
    assert lm.layer_major_stats()["windows"] == 1
    assert gc.MOE_GC_ROUTING_STATS["reused"] == 6 and not gc.MOE_GC_ROUTING_STATS["mismatch"], gc.MOE_GC_ROUTING_STATS
    _assert_same(base, {n: p.grad for n, p in layers.named_parameters()})


def test_float32_inputs_stored_in_bfloat16_are_refused(monkeypatch):
    """UnslothCheckpointFunction may keep a float32 layer input in bfloat16 for its recompute (autocast); the window
    keeps it exact, which would not be standard accumulation."""
    gc = pytest.importorskip("unsloth_zoo.gradient_checkpointing")

    class UnslothCheckpointFunction(torch.autograd.Function):
        pass
    monkeypatch.setattr(torch.utils.checkpoint, "CheckpointFunction", UnslothCheckpointFunction)
    layer = _CkptToy()
    x = torch.zeros(2, 4)
    monkeypatch.setattr(gc, "_offload_store_dtype", lambda t: torch.bfloat16)
    with lm._unsloth_frames(layer, x) as frames:
        assert "bfloat16" in frames[0]
    monkeypatch.setattr(gc, "_offload_store_dtype", lambda t: t.dtype)
    with lm._unsloth_frames(layer, x) as frames:
        assert frames[0] is None
    # Unpatched: unsloth_offloaded_gradient_checkpoint still runs UnslothCheckpointFunction,
    # unsloth_gradient_checkpoint keeps its input as is.
    monkeypatch.undo()
    monkeypatch.setattr(gc, "_offload_store_dtype", lambda t: torch.bfloat16)
    for name, refused in (("unsloth_offloaded_gradient_checkpoint", True), ("unsloth_gradient_checkpoint", False)):
        layer = _CkptToy(getattr(gc, name))
        with lm._unsloth_frames(layer, x) as frames:
            assert (frames[0] is not None) is refused, name


def test_block_swap_wrapped_unsloth_checkpoint_gets_a_routing_frame():
    """Block swap's residency wrapper around Unsloth's checkpoint (as BlockSwap._wrap_checkpoint installs it) is
    resolved to the shim, so the window forward still runs in a routing frame."""
    gc = pytest.importorskip("unsloth_zoo.gradient_checkpointing")
    swapper = object()
    inner = gc.unsloth_gradient_checkpoint

    def run_in_checkpoint(function, *args, **kw):
        return inner(function, *args, **kw)
    run_in_checkpoint._unsloth_block_swap = swapper
    run_in_checkpoint._unsloth_block_swap_wrapper = run_in_checkpoint
    run_in_checkpoint.__wrapped__ = inner
    layer = _CkptToy(run_in_checkpoint)
    x = torch.zeros(2, 4, requires_grad = True)
    with lm._unsloth_frames(layer, x, swapper) as frames:
        assert frames[0] is None and frames[1] is not None
    with lm._unsloth_frames(layer, x, object()) as frames:
        assert frames[:3] == [None, None, None]


def test_unsloth_gradient_checkpoint_engages_bitwise():
    """A decoder layer checkpointed by Unsloth's unsloth_gradient_checkpoint: windows run, bitwise to standard."""
    gc = pytest.importorskip("unsloth_zoo.gradient_checkpointing")
    _unsloth_ckpt_case(_model(True), gc, "unsloth_gradient_checkpoint")


@_cuda
@pytest.mark.parametrize("ckpt", ["unsloth_checkpoint", "unsloth_gradient_checkpoint", "torch"])
def test_gpu_unsloth_smart_gradient_checkpointing_engages_bitwise(monkeypatch, ckpt):
    """use_gradient_checkpointing = "unsloth" at max_seq_length >= 512 patches in unsloth_checkpoint and
    UnslothCheckpointFunction: every window runs (no abort, 3 x layers recomputes), bitwise equal to standard."""
    gc = _smart_gradient_checkpointing(monkeypatch)
    model = _model(True, dtype = torch.bfloat16, device = "cuda")
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    _unsloth_ckpt_case(model, gc, ckpt)


def _sdpa_runs_a_kernel(sa, dtype):
    """True if SDPA here dispatches an attention kernel saved attention can keep (not the math fallback)."""
    from torch.utils._python_dispatch import TorchDispatchMode
    seen = []

    class Spy(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            seen.append(sa._is_attention_forward(func))
            return func(*args, **(kwargs or {}))
    q = torch.randn(1, 2, 8, 64, device = "cuda", dtype = dtype, requires_grad = True)
    with torch.enable_grad(), Spy():
        torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal = True)
    return any(seen)


@_cuda
@pytest.mark.parametrize("ckpt", ["unsloth_checkpoint", "torch"])
def test_gpu_saved_attention_frames_are_replayed(monkeypatch, ckpt):
    """UNSLOTH_GC_SAVE_ATTENTION: UnslothCheckpointFunction keeps each forward's attention outputs for its recompute;
    the window keeps and replays them the same way (every recompute reuses them), bitwise equal to standard."""
    monkeypatch.setenv("UNSLOTH_GC_SAVE_ATTENTION", "1")
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    for name in ("sdpa", "flash_attention_2", "flash_attention_3"):
        if ALL_ATTENTION_FUNCTIONS.get(name) is not None:
            monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, name, ALL_ATTENTION_FUNCTIONS[name])
    gc = _smart_gradient_checkpointing(monkeypatch)
    sa = sys.modules["unsloth_zoo.saved_attention"]
    if not _sdpa_runs_a_kernel(sa, torch.bfloat16):
        pytest.skip("bf16 SDPA runs the math fallback here (no fused kernel to keep), e.g. a pre-Ampere GPU")
    model = _model(True, dtype = torch.bfloat16, device = "cuda", attn = "sdpa")
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    layers = len(_layers(model))
    sa.SAVED_ATTENTION_STATS.clear()
    _unsloth_ckpt_case(model, gc, ckpt)
    # Standard accumulation (3 micro-batches) and both windows: every recompute reused its forward's attention.
    assert sa.SAVED_ATTENTION_STATS["reused"] == 3 * 3 * layers, dict(sa.SAVED_ATTENTION_STATS)
    assert sa.SAVED_ATTENTION_STATS["unmatched"] == 0, dict(sa.SAVED_ATTENTION_STATS)


def test_kv_shared_layers_are_refused():
    """Gemma 4 style: a consumer layer reads the key / value states a producer wrote (no-grad in the window)."""
    layers = _toy_stack()
    layers[2].attn = torch.nn.Module()
    layers[2].attn.is_kv_shared_layer = True

    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x)
        x.sum().backward()

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None and "share key / value states" in why
    assert all(p.grad is None for p in layers.parameters())


def test_gemma4_kv_sharing_is_refused(monkeypatch):
    """The real case: Gemma 4's KV-sharing layers (transformers 5.x). Refused up front, and the runtime mapping
    check catches it without the up-front check too."""
    if not hasattr(transformers, "Gemma4ForCausalLM"):
        pytest.skip(f"transformers {transformers.__version__} has no Gemma 4")
    torch.manual_seed(0)
    cfg = transformers.Gemma4TextConfig(hidden_size = 64, intermediate_size = 128, num_hidden_layers = 4,
                                        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16,
                                        vocab_size = 256, vocab_size_per_layer_input = 256,
                                        hidden_size_per_layer_input = 8, num_kv_shared_layers = 2,
                                        layer_types = ["sliding_attention", "full_attention"] * 2,
                                        sliding_window = 8, max_position_embeddings = 256)
    cfg._attn_implementation = "eager"
    model = transformers.Gemma4ForCausalLM(cfg)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    model = peft.get_peft_model(model, peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = TARGETS,
                                                       lora_dropout = 0.0, init_lora_weights = False))
    model.enable_input_require_grads()
    model.train()
    layers = model.get_base_model().model.layers
    assert any(getattr(m, "is_kv_shared_layer", False) is True for m in layers.modules())
    batches, items = _batches(2)
    fns = [lambda b = b: _step(model, b, items) for b in batches]
    model.zero_grad(set_to_none = True)
    losses, why = lm.run_layer_major(layers, fns, model = model)
    assert losses is None and "share key / value states" in why
    monkeypatch.setattr(lm, "_kv_shared_layers", lambda layers: False)
    for fn in fns:   # standard steps first: a window does not compile (Unsloth's compiled Gemma 4 MLP)
        fn()
    model.zero_grad(set_to_none = True)
    losses, why = lm.run_layer_major(layers, fns, model = model)
    # Whichever the window meets first: the shared KV mapping read, a per-layer input feeding a trained weight, or
    # the hidden states sliced before the first KV-sharing layer.
    assert losses is None and ("mapping" in why or "needs gradients" in why or "hidden states changed" in why), why
    assert _grads(model) == {}


def test_state_shared_through_a_mapping_aborts():
    """A mapping passed to every layer (shared KV states without the flag): a producer's tensors would reach a
    later layer detached, dropping that path's gradient."""
    class Shared(_Toy):
        def forward(self, x, shared = None, **kwargs):
            if "kv" in shared:
                x = x + shared["kv"]
            h = torch.tanh(self.lin(x))
            shared.setdefault("kv", h * 0.5)
            return h

    layers = _toy_stack(Shared)

    def fn(m):
        x, shared = _toy_x(m), {}
        for layer in layers:
            x = layer(x, shared = shared)
        x.sum().backward()

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    # The window runs a grad-mode layer's forward under grad mode, so the shared tensor can also be refused as a
    # second input that needs gradients.
    assert losses is None and ("mapping" in why or "needs gradients" in why), why
    assert all(p.grad is None for p in layers.parameters())


def test_loss_part_writing_a_decoder_weight_gradient_aborts():
    """A regulariser on a decoder weight: its gradients would all land before any recompute contribution."""
    layers = _toy_stack()
    weight = layers[1].lin.weight

    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x)
        (x.sum() + 1e-3 * weight.square().sum()).backward()

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None and "decoder layer weight" in why
    assert all(p.grad is None for p in layers.parameters())


def test_recompute_with_other_values_rolls_back():
    """A layer whose recompute computes other values than its forward (same structure): the gradient would be of
    another function."""
    class Flips(_Calls):
        def out(self, h, recompute):
            return -h if recompute else h

    layers = _toy_stack(Flips)

    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x)
        x.square().sum().backward()

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None and "changed the hidden states" in why
    assert all(p.grad is None for p in layers.parameters())


@pytest.mark.parametrize("reentrant", [True, None, False])
def test_grad_mode_dependent_layers_under_a_checkpoint(reentrant):
    """A reentrant checkpoint runs standard training's forward without gradients: so does the window (no value
    check). Non-reentrant runs it under grad mode: the window runs the same call through the layer's checkpoint, so
    a layer whose math depends on grad mode is still bitwise."""
    class Ckpt(_Toy):
        def __init__(self):
            super().__init__()
            self.gradient_checkpointing = True
            kw = {} if reentrant is None else {"use_reentrant": reentrant}
            self._gradient_checkpointing_func = functools.partial(torch.utils.checkpoint.checkpoint, **kw)

        def _inner(self, x):
            h = torch.tanh(self.lin(x))
            return h if torch.is_grad_enabled() else h * 0.5

        def forward(self, x, **kwargs):
            if self.gradient_checkpointing and self.training:
                return self._gradient_checkpointing_func(self._inner, x)
            return self._inner(x)

    layers = _toy_stack(Ckpt)

    def fn(m):
        x = _toy_x(m).requires_grad_(True)
        for layer in layers:
            x = layer(x)
        loss = x.square().sum()
        loss.backward()
        return loss.detach()

    for p in layers.parameters():
        p.grad = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = [fn(m) for m in range(2)]
        base_grads = [p.grad.clone() for p in layers.parameters()]
        losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert why is None
    assert all(torch.equal(a, b) for a, b in zip(base, losses))
    assert all(torch.equal(a, p.grad) for a, p in zip(base_grads, layers.parameters()))


def test_a_raising_window_restores_gradients_rng_and_swapper():
    layers = _toy_stack()
    head = torch.nn.Parameter(torch.ones(16))
    owner = torch.nn.ModuleList(list(layers))
    owner.head = torch.nn.Module()
    owner.head.w = head

    class Swap(_Holds):
        resets = 0

        def reset(self):
            Swap.resets += 1

    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x)
        (x * head).sum().backward()
        torch.rand(3)
        if m == 1:
            raise ValueError("loss part failed")

    head.grad = torch.full((16,), 7.0)
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match = "loss part failed"):
        lm.run_layer_major(layers, [functools.partial(fn, m) for m in range(2)], swapper = Swap(), model = owner)
    assert torch.equal(head.grad, torch.full((16,), 7.0))
    assert torch.equal(torch.get_rng_state(), rng)
    assert Swap.resets == 1
    assert all(p.grad is None for p in layers.parameters())


def test_out_of_memory_ending_the_step_keeps_the_window():
    """The step's end (next step's prefetch, pool growth) running out of memory: the gradients are complete."""
    layers = _toy_stack()

    class Swap(_Holds):
        resets = 0

        @contextlib.contextmanager
        def layer_major_window(self):
            yield

        def _end_step(self):
            raise torch.OutOfMemoryError("simulated")

        def reset(self):
            Swap.resets += 1

    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x)
        x.sum().backward()
        return m

    for p in layers.parameters():
        p.grad = None
    losses, why = lm.run_layer_major(layers, [functools.partial(fn, m) for m in range(2)], swapper = Swap(),
                                     model = layers)
    assert why is None and losses == [0, 1]
    assert Swap.resets == 1
    assert all(p.grad is not None for p in layers.parameters())


# ---------------------------------------------------------------- round 3 review fixes
class _CkptToy(_Toy):
    """A decoder layer with its own checkpoint wrapper, as transformers' GradientCheckpointingLayer."""
    def __init__(self, func = None):
        super().__init__()
        self.gradient_checkpointing = True
        self._gradient_checkpointing_func = func or functools.partial(torch.utils.checkpoint.checkpoint,
                                                                     use_reentrant = True)

    def _inner(self, x, past_key_value = None):
        if past_key_value is not None:
            past_key_value.n += 1
        return torch.tanh(self.lin(x))

    def forward(self, x, **kwargs):
        if self.gradient_checkpointing and self.training:
            return self._gradient_checkpointing_func(functools.partial(self._inner, **kwargs), x)
        return self._inner(x, **kwargs)


def _ckpt_fns(layers, n = 2, **call):
    def fn(m):
        x = _toy_x(m).requires_grad_(True)
        for layer in layers:
            x = layer(x, **call)
        x.square().sum().backward()
    return [functools.partial(fn, m) for m in range(n)]


@pytest.mark.parametrize("how", ["context_fn", "unrecognised"])
def test_checkpoint_wrappers_the_window_cannot_reproduce_are_refused(how):
    """A checkpoint context_fn (autocast in the checkpointed region) or a wrapper the window does not know: the
    window bypasses the wrapper, so it would train without what the wrapper does."""
    if how == "context_fn":
        def ctx():
            return contextlib.nullcontext(), torch.autocast("cpu", dtype = torch.bfloat16)
        func = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant = False, context_fn = ctx)
    else:
        def func(f, *args):
            with torch.autocast("cpu", dtype = torch.bfloat16):
                return torch.utils.checkpoint.checkpoint(f, *args, use_reentrant = True)
    torch.manual_seed(0)
    layers = torch.nn.ModuleList([_CkptToy(func) for _ in range(3)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        losses, why = _toy_run(layers, _ckpt_fns(layers))
    assert losses is None and "checkpoint" in why, why
    assert all(p.grad is None for p in layers.parameters())


def test_unsloth_checkpoint_shims(monkeypatch):
    """Unsloth's shims are reentrant whatever use_reentrant says, saved-attention frames armed or not (the window
    keeps and replays those frames itself)."""
    import types

    def unsloth_gradient_checkpoint(function, *args, use_reentrant = None, **kwargs):
        return torch.utils.checkpoint.checkpoint(function, *args, use_reentrant = True)
    shims = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    if shims is None:
        shims = types.ModuleType("unsloth_zoo.gradient_checkpointing")
        monkeypatch.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing", shims)
    monkeypatch.setattr(shims, "unsloth_gradient_checkpoint", unsloth_gradient_checkpoint, raising = False)
    saved = types.ModuleType("unsloth_zoo.saved_attention")
    armed = [False]
    saved.save_attention_requested = lambda: armed[0]
    monkeypatch.setitem(sys.modules, "unsloth_zoo.saved_attention", saved)
    for func in (unsloth_gradient_checkpoint, functools.partial(unsloth_gradient_checkpoint, use_reentrant = False)):
        layer = _CkptToy(func)
        for armed[0] in (False, True):
            assert lm._checkpoint_mode(layer) == (True, None)
    layer.gradient_checkpointing = False
    assert lm._checkpoint_mode(layer) == (False, None)


def test_live_cache_under_a_cleared_keyword_aborts():
    """A cache under a keyword the checkpoint wrapper clears (the deprecated past_key_value alias, which the decoder
    still reads): checked on the call as made, before clearing."""
    class DynamicCache:
        n = 0

    torch.manual_seed(0)
    layers = torch.nn.ModuleList([_CkptToy() for _ in range(3)])
    cache = DynamicCache()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        losses, why = _toy_run(layers, _ckpt_fns(layers, past_key_value = cache))
    assert losses is None and "live KV cache" in why
    assert all(p.grad is None for p in layers.parameters())


def test_trainable_weights_shared_between_decoder_layers_are_refused():
    layers = _toy_stack()
    layers[2].lin = layers[0].lin

    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x)
        x.sum().backward()

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None and "share a trainable weight" in why
    assert all(p.grad is None for p in layers.parameters())


def test_an_error_ending_the_step_restores_gradients_rng_and_swapper():
    layers = _toy_stack()
    head = torch.nn.Parameter(torch.ones(16))
    owner = torch.nn.ModuleList(list(layers))
    owner.head = torch.nn.Module()
    owner.head.w = head

    class Swap(_Holds):
        resets = 0

        @contextlib.contextmanager
        def layer_major_window(self):
            yield

        def _end_step(self):
            raise RuntimeError("prefetch failed")

        def reset(self):
            Swap.resets += 1

    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x)
        (x * head).sum().backward()
        torch.rand(3)

    head.grad = torch.full((16,), 7.0)
    a = lm.rng_snapshot()
    torch.rand(3)
    plan = [lm.rng_consumption(a, lm.rng_snapshot())]   # each micro-batch draws: the window gets that far
    torch.set_rng_state(torch.frombuffer(bytearray(a[0]), dtype = torch.uint8))
    rng = torch.get_rng_state()
    with pytest.raises(RuntimeError, match = "prefetch failed"):
        lm.run_layer_major(layers, [functools.partial(fn, m) for m in range(2)], swapper = Swap(), model = owner,
                           rng_plan = plan)
    assert torch.equal(head.grad, torch.full((16,), 7.0))
    assert torch.equal(torch.get_rng_state(), rng)
    assert Swap.resets == 1
    assert all(p.grad is None for p in layers.parameters())


def test_an_interrupted_submission_leaves_no_worker_waiting():
    layers = _toy_stack()

    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x)
        x.sum().backward()
        return m

    fns = [functools.partial(fn, m) for m in range(2)]
    assert _toy_run(layers, fns)[1] is None   # two workers exist

    class Interrupting:
        def __init__(self, real):
            self.real, self.fired = real, False

        def put(self, job):
            if not self.fired:
                self.fired = True
                raise KeyboardInterrupt
            self.real.put(job)

    real = lm._WORKERS.queues[1]
    lm._WORKERS.queues[1] = Interrupting(real)
    try:
        with pytest.raises(KeyboardInterrupt):
            _toy_run(layers, fns)
    finally:
        lm._WORKERS.queues[1] = real
    assert all(p.grad is None for p in layers.parameters())
    out = []
    t = threading.Thread(target = lambda: out.append(_toy_run(layers, fns)), daemon = True)
    t.start()
    t.join(30)
    assert out and out[0][1] is None and out[0][0] == [0, 1]


# ---------------------------------------------------------------- round 4 review fixes
def test_wrapped_checkpoint_functions_are_refused():
    """functools.wraps copies torch's checkpoint name, module and __wrapped__: identity decides."""
    @functools.wraps(torch.utils.checkpoint.checkpoint)
    def scaled(function, *args, **kwargs):
        return torch.utils.checkpoint.checkpoint(lambda *a: function(*a) * 2, *args, use_reentrant = True)

    torch.manual_seed(0)
    layers = torch.nn.ModuleList([_CkptToy(scaled) for _ in range(3)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        losses, why = _toy_run(layers, _ckpt_fns(layers))
    assert losses is None and "checkpoint wrapper" in why, why
    assert all(p.grad is None for p in layers.parameters())


def test_reentrant_checkpoint_without_a_grad_input_is_refused():
    """A reentrant checkpoint gives the layers no gradient when no positional input needs one; the window would."""
    torch.manual_seed(0)
    layers = torch.nn.ModuleList([_CkptToy() for _ in range(3)])
    head = torch.nn.Parameter(torch.ones(16))
    owner = torch.nn.ModuleList(list(layers))
    owner.head = torch.nn.Module()
    owner.head.w = head

    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x)
        (x * head).sum().backward()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        losses, why = lm.run_layer_major(layers, [functools.partial(fn, m) for m in range(2)], model = owner)
    assert losses is None and "reentrant checkpoint" in why, why
    assert head.grad is None and all(p.grad is None for p in layers.parameters())


class _Scale(torch.overrides.TorchFunctionMode):
    def __torch_function__(self, func, types, args = (), kwargs = None):
        out = func(*args, **(kwargs or {}))
        return out * 2 if func is torch.nn.functional.linear else out


@pytest.mark.parametrize("where", ["caller", "micro-batch"])
def test_operator_modes_are_refused(where):
    layers = _toy_stack()

    def fn(m):
        with _Scale() if where == "micro-batch" else contextlib.nullcontext():
            x = _toy_x(m)
            for layer in layers:
                x = layer(x)
            x.sum().backward()

    fns = [functools.partial(fn, m) for m in range(2)]
    with _Scale() if where == "caller" else contextlib.nullcontext():
        losses, why = _toy_run(layers, fns)
    assert losses is None and "TorchFunctionMode" in why, why
    assert all(p.grad is None for p in layers.parameters())


def test_a_micro_batch_raising_layer_major_abort_rolls_back():
    layers = _toy_stack()

    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x)
        x.sum().backward()
        if m == 1:
            raise lm.LayerMajorAbort("raised by the micro-batch")
        return m

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None and "raised by the micro-batch" in why
    assert all(p.grad is None for p in layers.parameters())


def test_failed_interceptor_setup_restores_every_class():
    """An interrupt while patching the second decoder class: the first one's __call__ is put back too."""
    class Meta(type(_Toy)):
        calls = 0

        def __setattr__(cls, name, value):
            if name == "__call__":
                Meta.calls += 1
                if Meta.calls == 2:
                    raise KeyboardInterrupt
            super().__setattr__(name, value)

    A = Meta("A", (_Toy,), {})
    B = Meta("B", (_Toy,), {})
    layers = torch.nn.ModuleList([A(), B(), A()])
    with pytest.raises(KeyboardInterrupt):
        with lm._intercept(None, layers):
            pass
    assert Meta.calls >= 2
    assert "__call__" not in A.__dict__ and "__call__" not in B.__dict__


# ---------------------------------------------------------------- round 5 review fixes
def _toy_fns(layers, n = 2, loss = None, call = None):
    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x, **(call or {}))
            x = x[0] if isinstance(x, tuple) else x
        (loss(x) if loss is not None else x.sum()).backward()
        return m
    return [functools.partial(fn, m) for m in range(n)]


def test_cancelling_intermediate_losses_are_refused():
    layers = _toy_stack()

    def fn(m):
        x, mid = _toy_x(m), None
        for k, layer in enumerate(layers):
            x = layer(x)
            mid = x if k == 0 else mid
        (x.sum() + mid.sum() - mid.sum()).backward()

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None and "intermediate decoder output" in why
    assert all(p.grad is None for p in layers.parameters())


def test_a_rebound_torch_checkpoint_is_refused(monkeypatch):
    """An integration rebinding torch.utils.checkpoint.checkpoint to its own (functools.wraps) wrapper before the
    layers bind it: provenance, not the live name, decides."""
    stock = torch.utils.checkpoint.checkpoint

    @functools.wraps(stock)
    def scaled(function, *args, **kwargs):
        return stock(lambda *a: function(*a) * 2, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", scaled)
    torch.manual_seed(0)
    layers = torch.nn.ModuleList([_CkptToy(functools.partial(torch.utils.checkpoint.checkpoint,
                                                             use_reentrant = True)) for _ in range(3)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        losses, why = _toy_run(layers, _ckpt_fns(layers))
    assert losses is None and "checkpoint wrapper" in why, why
    monkeypatch.undo()
    assert lm._stock_checkpoint(torch.utils.checkpoint.checkpoint)


def test_a_nested_live_cache_aborts():
    class DynamicCache:
        n = 0

    class Cached(_Toy):
        def forward(self, x, caches = (), **kwargs):
            for c in caches:
                c.n += 1
            return torch.tanh(self.lin(x))

    layers = _toy_stack(Cached)
    cache = DynamicCache()
    losses, why = _toy_run(layers, _toy_fns(layers, call = {"caches": (cache,)}))
    assert losses is None and "live KV cache" in why
    assert cache.n == 0


def test_a_window_needs_the_model():
    layers = _toy_stack()
    losses, why = lm.run_layer_major(layers, _toy_fns(layers))
    assert losses is None and "full model" in why
    assert all(p.grad is None for p in layers.parameters())


def test_a_targeted_backward_that_skips_the_last_output_is_refused():
    layers = _toy_stack()
    weight = layers[0].lin.weight
    losses, why = _toy_run(layers, _toy_fns(layers, loss = lambda x: x.sum()))   # sanity: plain backward runs
    assert why is None

    def fn(m):
        x = _toy_x(m)
        for layer in layers:
            x = layer(x)
        x.sum().backward(inputs = [weight])

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None and "last decoder output" in why
    assert all(p.grad is None for p in layers.parameters())


def test_replayed_output_metadata_must_match():
    class Flagged(_Calls):
        def out(self, h, recompute):
            return h, recompute

    layers = _toy_stack(Flagged)

    def fn(m):
        x, flag = _toy_x(m), None
        for layer in layers:
            x, flag = layer(x)
        (x.sum() * (2 if flag else 1)).backward()

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None and "metadata" in why
    assert all(p.grad is None for p in layers.parameters())


def test_decoder_forward_hooks_are_refused():
    layers = _toy_stack()
    h = layers[1].register_forward_hook(lambda mod, args, out: out * (2 if torch.is_grad_enabled() else 1))
    try:
        losses, why = _toy_run(layers, _toy_fns(layers))
    finally:
        h.remove()
    assert losses is None and "forward hooks" in why
    assert all(p.grad is None for p in layers.parameters())


def test_shared_lists_between_layers_abort():
    class Shared(_Toy):
        def forward(self, x, shared = None, **kwargs):
            if shared:
                x = x + shared[0]
            h = torch.tanh(self.lin(x))
            shared.append(h * 0.5)
            return h

    layers = _toy_stack(Shared)

    def fn(m):
        x, shared = _toy_x(m), []
        for layer in layers:
            x = layer(x, shared = shared)
        x.sum().backward()

    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(2)])
    assert losses is None and "mapping or list" in why
    assert all(p.grad is None for p in layers.parameters())


def test_parent_and_derived_layer_classes_are_intercepted_once():
    class Parent(_Toy):
        pass

    class Child(Parent):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    torch.manual_seed(0)
    layers = torch.nn.ModuleList([Parent(), Child(), Parent()])
    fns = _toy_fns(layers)
    for p in layers.parameters():
        p.grad = None
    base = [f() for f in fns]
    base_grads = [p.grad.clone() for p in layers.parameters()]
    losses, why = _toy_run(layers, fns)
    assert why is None and losses == base
    assert all(torch.equal(a, p.grad) for a, p in zip(base_grads, layers.parameters()))


def test_the_worker_pool_is_not_reused_after_fork(monkeypatch):
    layers = _toy_stack()
    monkeypatch.setattr(lm, "_WINDOW_PID", -1, raising = False)
    losses, why = _toy_run(layers, _toy_fns(layers))
    assert losses is None and "fork" in why


def test_boundary_bytes():
    assert lm.boundary_bytes([2 * 12, 2 * 17], 64, 4, 2) == (24 + 34) * 64 * 5 * 2


def test_mode_switch(monkeypatch):
    for v, want in (("0", "off"), ("1", "on"), ("auto", "auto"), ("", "auto")):
        monkeypatch.setenv("UNSLOTH_OFFLOAD_LAYER_MAJOR", v)
        assert lm.layer_major_mode() == want


# ---------------------------------------------------------------- GPU: a real BlockSwap
def _block_swap():
    spec = importlib.util.find_spec("unsloth_zoo.block_swap")
    if spec is None or not spec.origin.startswith(os.path.join(_HERE, "unsloth_zoo")):
        for name in ("block_swap_codec", "block_swap_disk"):
            s = importlib.util.spec_from_file_location(f"unsloth_zoo.{name}", os.path.join(_HERE, "unsloth_zoo",
                                                                                          f"{name}.py"))
            mod = importlib.util.module_from_spec(s)
            s.loader.exec_module(mod)
            sys.modules.setdefault(f"unsloth_zoo.{name}", mod)
        s = importlib.util.spec_from_file_location("block_swap_lm_under_test",
                                                   os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
        return mod
    import unsloth_zoo.block_swap as mod
    return mod


@pytest.fixture
def _spill_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(tmp_path))
    monkeypatch.delenv("UNSLOTH_OFFLOAD_DISK", raising = False)
    monkeypatch.delenv("UNSLOTH_OFFLOAD_HOST_LIMIT", raising = False)
    yield


def _gpu_run(layer_major, depth, disk, steps = 2, n = 3, reentrant = True, arch = "llama"):
    bs = _block_swap()
    model = _model(reentrant, layers = 6, dtype = torch.bfloat16, device = "cuda", arch = arch)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    layers = _layers(model)
    if disk:
        d = bs._disk()
        d._SPILL[:] = []
        per = bs._Block(layers[1], {}, torch.device("cuda", torch.cuda.current_device())).nbytes()
        # The staging ring, a block of release lag and one layer in RAM: the other four go to disk.
        os.environ["UNSLOTH_OFFLOAD_HOST_LIMIT"] = str(2 * d.staging_slot_bytes(per) + per + per + 1024)
    try:
        sw = bs.BlockSwap(layers, 5, prefetch_depth = depth, placement = "spread", model = model)
    finally:
        os.environ.pop("UNSLOTH_OFFLOAD_HOST_LIMIT", None)
    batches, items = _batches(n, device = "cuda")
    out = []
    try:
        for s in range(steps):
            model.zero_grad(set_to_none = True)
            sw.stats()
            if layer_major:
                losses, why = lm.run_layer_major(layers, [lambda b = b: _step(model, b, items) for b in batches],
                                                 swapper = sw, model = model)
                assert why is None, why
            else:
                losses = [_step(model, b, items) for b in batches]
            torch.cuda.synchronize()
            st = sw.stats()
            out.append((losses, _grads(model), st["copies"], st.get("disk_reads", 0), st.get("disk_layers", 0)))
    finally:
        sw.remove()
    return out


@_cuda
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("disk", [False, True])
def test_gpu_block_swap_bitwise_and_fewer_fetches(_spill_dir, depth, disk):
    base = _gpu_run(False, depth, disk)
    head = _gpu_run(True, depth, disk)
    if disk:
        assert base[0][4] == head[0][4] == 4, (base[0][4], head[0][4])
    for (bl, bg, bc, br, _), (hl, hg, hc, hr, _) in zip(base, head):
        assert all(torch.equal(a, b) for a, b in zip(bl, hl))
        _assert_same(bg, hg)
    # Steady step: 2 x 5 - 2 x depth fetches per micro-batch (the first and last depth blocks stay on the card
    # across the turnarounds) standard, the same per step layer-major: 3 micro-batches, 3x fewer.
    (_, _, bc, br, _), (_, _, hc, hr, _) = base[-1], head[-1]
    assert bc == 3 * (2 * 5 - 2 * depth) and hc == 2 * 5 - 2 * depth, (bc, hc)
    if disk:
        assert hr > 0 and br == 3 * hr, (br, hr)


@_cuda
def test_gpu_worker_uses_the_callers_stream_on_the_model_device():
    """Model and inputs on card 1 produced on a side stream while card 0 is current: the workers run on that
    stream, so they read the inputs after they are written (a race on card 1's default stream otherwise)."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    dev = torch.device("cuda", 1)
    model = _model(device = dev)
    src, items = _batches(2, device = dev)
    side = torch.cuda.Stream(dev)

    def produce():
        out = []
        with torch.cuda.device(dev):
            for b in src:
                torch.cuda._sleep(200_000_000)
                out.append({k: v.clone() for k, v in b.items()})
        return out

    with torch.cuda.stream(side), torch.cuda.device(0):
        base_losses, base_grads = _standard(model, produce(), items)
        model.zero_grad(set_to_none = True)
        batches = produce()
        losses, why = lm.run_layer_major(_layers(model), [lambda b = b: _step(model, b, items) for b in batches],
                                         model = model)
    torch.cuda.synchronize(dev)
    assert why is None
    assert all(torch.equal(a, b) for a, b in zip(base_losses, losses))
    _assert_same(base_grads, _grads(model))


@_cuda
def test_gpu_block_swap_step_ends_once_per_window_and_resets_after_an_abort(_spill_dir):
    bs = _block_swap()
    model = _model(True, layers = 6, dtype = torch.bfloat16, device = "cuda")
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    layers = _layers(model)
    sw = bs.BlockSwap(layers, 5, prefetch_depth = 1, placement = "spread", model = model)
    batches, items = _batches(3, device = "cuda")
    try:
        steps = []
        for layer_major in (False, True):
            model.zero_grad(set_to_none = True)
            before = sw._steps
            if layer_major:
                assert lm.run_layer_major(layers, [lambda b = b: _step(model, b, items) for b in batches],
                                          swapper = sw, model = model)[1] is None
            else:
                for b in batches:
                    _step(model, b, items)
            steps.append(sw._steps - before)
        assert steps == [3, 1], steps

        mlp = layers[3].mlp
        real = mlp.forward

        def oom(*args, **kwargs):   # inside the layer body (forward hooks are refused up front)
            if torch.is_grad_enabled():
                raise torch.OutOfMemoryError("simulated")
            return real(*args, **kwargs)

        mlp.forward = oom
        try:
            model.zero_grad(set_to_none = True)
            losses, why = lm.run_layer_major(layers, [lambda b = b: _step(model, b, items) for b in batches],
                                             swapper = sw, model = model)
        finally:
            del mlp.forward
        assert losses is None and "out of memory" in why
        assert not any(b.pending for b in sw.blocks)
        assert _grads(model) == {}
        model.zero_grad(set_to_none = True)
        for b in batches:
            _step(model, b, items)
    finally:
        sw.remove()


@_cuda
@pytest.mark.parametrize("arch", sorted(FAMILIES))
@pytest.mark.parametrize("disk", [False, True])
def test_gpu_block_swap_dense_families_bitwise(_spill_dir, arch, disk):
    base = _gpu_run(False, 1, disk, arch = arch)
    head = _gpu_run(True, 1, disk, arch = arch)
    for (bl, bg, bc, br, _), (hl, hg, hc, hr, _) in zip(base, head):
        assert all(torch.equal(a, b) for a, b in zip(bl, hl))
        _assert_same(bg, hg)
    bc, hc = base[-1][2], head[-1][2]
    assert bc == 3 * hc and hc > 0, (bc, hc)


@_cuda
def test_gpu_pool_growth_out_of_memory_keeps_the_pool(monkeypatch):
    bs = _block_swap()
    model = _model(True, layers = 6, dtype = torch.bfloat16, device = "cuda")
    layers = _layers(model)
    sw = bs.BlockSwap(layers, 5, prefetch_depth = 1, placement = "spread", model = model)
    try:
        before = {k: len(v) for k, v in sw.free.items()}
        calls = []

        def new_slot(sig):
            calls.append(sig)
            raise torch.cuda.OutOfMemoryError("simulated")

        monkeypatch.setattr(sw, "_new_slot", new_slot)
        monkeypatch.setattr(bs, "_free_device_bytes", lambda dv: 1 << 50)
        assert sw._grow_pool() is False
        assert calls and {k: len(v) for k, v in sw.free.items()} == before
    finally:
        monkeypatch.undo()
        sw.remove()


# ---------------------------------------------------------------- random draws in standard order
def _set_dropout(model, p):
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = p
    model.config.attention_dropout = p
    for mod in model.modules():
        if hasattr(mod, "attention_dropout"):
            mod.attention_dropout = p


def _noise_hook(module, args, out):
    # NEFTune-like: noise on the embedding output, drawn before micro-batch's first layer.
    return out + torch.zeros_like(out).uniform_(-0.1, 0.1) if module.training else out


def _random_step(model, batch, items, head_dropout = 0.0):
    """A training step whose loss part draws too (dropout on the logits) when head_dropout > 0."""
    out = model(**{k: v for k, v in batch.items() if k != "labels"})
    logits = torch.nn.functional.dropout(out.logits, head_dropout, True) if head_dropout else out.logits
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1).float(), batch["labels"][:, 1:].flatten(),
                                             ignore_index = -100, reduction = "sum") / items
    loss.backward()
    return loss.detach()


def _standard_with_plan(model, batches, items, seed, **kw):
    """Standard accumulation from `seed`, recording what each micro-batch's step drew: (losses, grads, plan, end)."""
    model.zero_grad(set_to_none = True)
    torch.manual_seed(seed)
    losses, plan = [], []
    for b in batches:
        a = lm.rng_snapshot()
        losses.append(_random_step(model, b, items, **kw))
        plan.append(lm.rng_consumption(a, lm.rng_snapshot()))
    return losses, _grads(model), plan, torch.get_rng_state()


@pytest.mark.parametrize("reentrant", [True, False])
@pytest.mark.parametrize("where", ["lora_and_attention", "embedding_noise", "loss_part", "all"])
def test_random_draws_follow_standard_order_with_a_plan(reentrant, where):
    """Dropout in the layers (LoRA and attention), noise before the first layer and dropout in the loss part, with
    micro-batches of different lengths: with the plan learned from a standard step the window gives the standard
    losses, gradients and final generator state bitwise."""
    model = _model(reentrant)
    head = 0.0
    if where in ("lora_and_attention", "all"):
        _set_dropout(model, 0.3)
    if where in ("embedding_noise", "all"):
        model.get_input_embeddings().register_forward_hook(_noise_hook)
    if where in ("loss_part", "all"):
        head = 0.2
    batches, items = _batches()
    base_losses, base_grads, plan, base_end = _standard_with_plan(model, batches, items, 11, head_dropout = head)
    assert all(c is not None and c != lm.ZERO_CONSUMPTION for c in plan)
    # Unequal shapes usually draw different amounts (torch < 2.7's MKL CPU bernoulli draws one seed per call).
    model.zero_grad(set_to_none = True)
    torch.manual_seed(11)
    before = dict(lm.layer_major_stats())
    fns = [lambda b = b: _random_step(model, b, items, head_dropout = head) for b in batches]
    losses, why = lm.run_layer_major(_layers(model), fns, model = model, rng_plan = plan[:-1])
    assert why is None, why
    assert lm.layer_major_stats()["windows"] == before["windows"] + 1
    assert all(torch.equal(a, b) for a, b in zip(base_losses, losses))
    _assert_same(base_grads, _grads(model))
    assert torch.equal(torch.get_rng_state(), base_end)


def test_draws_without_a_plan_roll_back_and_report_what_they_drew():
    """No plan (none expected) but the layers draw: the window rolls back (gradients and generators as before), the
    trace gives each micro-batch's real consumption, and that as the plan makes the retry exact."""
    model = _model()
    _set_dropout(model, 0.3)
    batches, items = _batches()
    base_losses, base_grads, plan, base_end = _standard_with_plan(model, batches, items, 3)
    model.zero_grad(set_to_none = True)
    torch.manual_seed(3)
    start = torch.get_rng_state()
    trace = []
    fns = [lambda b = b: _random_step(model, b, items) for b in batches]
    mism = lm.layer_major_stats()["rng_mismatches"]
    losses, why = lm.run_layer_major(_layers(model), fns, model = model, rng_trace = trace)
    assert losses is None and why.startswith("random draws of micro-batch 0"), why
    assert lm.layer_major_stats()["rng_mismatches"] == mism + 1
    assert not _grads(model)
    assert torch.equal(torch.get_rng_state(), start)
    # Micro-batch 0 started from the real state, so its consumption is exact: the plan's first entry.
    learned = lm.rng_consumption(*trace[0])
    assert learned == plan[0]
    losses, why = lm.run_layer_major(_layers(model), fns, model = model, rng_plan = plan[:-1])
    assert why is None, why
    assert all(torch.equal(a, b) for a, b in zip(base_losses, losses))
    _assert_same(base_grads, _grads(model))
    assert torch.equal(torch.get_rng_state(), base_end)


def test_a_wrong_plan_rolls_back():
    model = _model()
    _set_dropout(model, 0.3)
    batches, items = _batches()
    _, _, plan, _ = _standard_with_plan(model, batches, items, 3)
    model.zero_grad(set_to_none = True)
    torch.manual_seed(3)
    wrong = [(plan[0][0] + 1, plan[0][1]), plan[1]]   # one CPU draw too many for micro-batch 0
    fns = [lambda b = b: _random_step(model, b, items) for b in batches]
    losses, why = lm.run_layer_major(_layers(model), fns, model = model, rng_plan = wrong)
    assert losses is None and why.startswith("random draws"), why
    assert not _grads(model)


def test_no_draws_need_no_plan():
    """Without random draws the default (no plan) is exact, and the generators end where they started."""
    model = _model()
    batches, items = _batches()
    torch.manual_seed(2)
    base_losses, base_grads = _standard(model, batches, items)
    end = torch.get_rng_state()
    torch.manual_seed(2)
    losses, grads = _layer_major(model, batches, items)
    assert all(torch.equal(a, b) for a, b in zip(base_losses, losses))
    _assert_same(base_grads, grads)
    assert torch.equal(torch.get_rng_state(), end)


@pytest.mark.parametrize("seed_first", [True, False])
@pytest.mark.parametrize("n", [0, 1, 5, 623, 624, 625, 1247, 1248, 1249, 20000])
def test_cpu_draw_counts_and_advance_match_torch(seed_first, n):
    torch.manual_seed(4)
    if not seed_first:
        torch.rand(37)
    a = lm.rng_snapshot([])
    torch.randint(0, 2 ** 16, (n,))
    b = lm.rng_snapshot([])
    assert lm.rng_consumption(a, b) == (n, ())
    assert lm.rng_same(lm.rng_advance(a, (n, ())), b)
    if n:
        assert not lm.rng_same(lm.rng_advance(a, (n - 1, ())), b)


def test_cpu_normal_cache_is_uncountable():
    """Scalar normal sampling caches a sample in the generator state: no count can reproduce it."""
    torch.manual_seed(4)
    a = lm.rng_snapshot([])
    torch.randn(3)
    assert lm.rng_consumption(a, lm.rng_snapshot([])) is None
    torch.manual_seed(4)
    a = lm.rng_snapshot([])
    torch.manual_seed(5)
    assert lm.rng_consumption(a, lm.rng_snapshot([])) is None


@_cuda
def test_gpu_draws_follow_standard_order_with_a_plan():
    """CUDA Philox offsets: dropout on the GPU with micro-batches of different lengths, bitwise with the plan."""
    dev = torch.device("cuda", 0)
    model = _model(device = dev)
    _set_dropout(model, 0.3)
    batches, items = _batches(device = dev)
    base_losses, base_grads, plan, _ = _standard_with_plan(model, batches, items, 9, head_dropout = 0.2)
    assert all(dict(c[1]).get(0) for c in plan)
    base_cuda = torch.cuda.get_rng_state(dev)
    model.zero_grad(set_to_none = True)
    torch.manual_seed(9)
    fns = [lambda b = b: _random_step(model, b, items, head_dropout = 0.2) for b in batches]
    losses, why = lm.run_layer_major(_layers(model), fns, model = model, rng_plan = plan[:-1])
    assert why is None, why
    assert all(torch.equal(a, b) for a, b in zip(base_losses, losses))
    _assert_same(base_grads, _grads(model))
    assert torch.equal(torch.cuda.get_rng_state(dev), base_cuda)


# ---------------------------------------------------------------- torch.compile inside the layers
def test_a_window_that_compiles_rolls_back_and_the_next_one_runs():
    """Dynamo picks a graph from the first shapes / grad mode it sees, so the window's call order (every micro-batch's
    no-grad forward before any recompute) can compile other graphs than standard accumulation: a window that compiles
    rolls back with gradients and RNG put back; once the graphs exist the next window runs, bitwise."""
    torch._dynamo.reset()
    compiled = torch.compile(lambda x: torch.tanh(x) * 2, backend = "eager", dynamic = False)

    class Compiled(_Toy):
        def forward(self, x, cache = None, **kwargs):
            return compiled(self.lin(x))

    layers = _toy_stack(Compiled)
    xs = [torch.randn(2, 4 + m, 16, generator = torch.Generator().manual_seed(m)) for m in range(3)]

    def fn(m):
        x = xs[m].clone().requires_grad_(True)
        for layer in layers:
            x = layer(x)
        loss = x.square().mean()
        loss.backward()
        return loss.detach()

    def standard():
        for p in layers.parameters():
            p.grad = None
        losses = [fn(m) for m in range(3)]
        return losses, [p.grad.clone() for p in layers.parameters()]

    # First calls inside a window: its forwards compile the graphs, so it rolls back.
    rng = torch.get_rng_state()
    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(3)])
    assert losses is None and why.startswith(lm.COMPILED_IN_WINDOW), why
    assert all(p.grad is None for p in layers.parameters())
    assert torch.equal(torch.get_rng_state(), rng)
    base_losses, base_grads = standard()
    epoch = lm.compile_epoch()
    losses, why = _toy_run(layers, [functools.partial(fn, m) for m in range(3)])
    assert why is None, why
    assert lm.compile_epoch() == epoch
    assert all(torch.equal(a, b) for a, b in zip(base_losses, losses))
    assert all(torch.equal(p.grad, g) for p, g in zip(layers.parameters(), base_grads))
    torch._dynamo.reset()


class _Mixer(torch.nn.Module):
    """A sequence mixer reading a per-call cache a model call sets on it (Unsloth's packed `_unsloth_varlen`)."""
    def __init__(self, w = 16):
        super().__init__()
        self.lin = torch.nn.Linear(w, w)
        self._cache = None
        self.hits = 0   # a plain counter: shared, as in standard accumulation

    def forward(self, x):
        self.hits += 1
        scale, shift = self._cache if self._cache is not None else (1.0, 0.0)
        return self.lin(x) * scale + shift


class _CachedLayer(torch.nn.Module):
    def __init__(self, reentrant = None):
        super().__init__()
        self.mix = _Mixer()
        self.gradient_checkpointing = reentrant != "none"
        kw = {} if reentrant in (None, "none") else {"use_reentrant": reentrant}
        self._gradient_checkpointing_func = functools.partial(torch.utils.checkpoint.checkpoint, **kw)

    def _inner(self, x):
        return torch.tanh(self.mix(x))

    def forward(self, x, **kwargs):
        if self.gradient_checkpointing and self.training:
            return self._gradient_checkpointing_func(self._inner, x)
        return self._inner(x)


def _cached_stack(reentrant):
    torch.manual_seed(0)
    return torch.nn.ModuleList([_CachedLayer(reentrant) for _ in range(3)])


def _cached_fn(layers, m, weight = None):
    # The model call's prologue: every mixer gets this micro-batch's cache, left set for the recompute.
    cache = (torch.full((1,), 1.0 + 0.5 * m), torch.full((16,), 0.1 * m))
    for layer in layers:
        layer.mix._cache = cache
    x = _toy_x(m).requires_grad_(True)
    for layer in layers:
        x = layer(x)
    loss = x.square().sum()
    if weight is not None:
        loss = loss + 1e-3 * weight.square().sum()   # a loss part writing a decoder weight gradient: abort
    loss.backward()
    return loss.detach()


@pytest.mark.parametrize("reentrant", [True, False, "none"])
def test_per_call_caches_on_layer_modules_bitwise(reentrant):
    """Each micro-batch's layers and recompute read its own per-call cache; the window ends with the last
    micro-batch's, as standard accumulation does."""
    layers = _cached_stack(reentrant)
    fns = [functools.partial(_cached_fn, layers, m) for m in range(3)]
    for p in layers.parameters():
        p.grad = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = [fn() for fn in fns]
        base_grads = [p.grad.clone() for p in layers.parameters()]
        base_cache = [layer.mix._cache for layer in layers]
        base_hits = [layer.mix.hits for layer in layers]
        for layer in layers:
            layer.mix._cache, layer.mix.hits = None, 0
        losses, why = _toy_run(layers, fns)
    assert why is None, why
    assert all(torch.equal(a, b) for a, b in zip(base, losses))
    assert all(torch.equal(a, p.grad) for a, p in zip(base_grads, layers.parameters()))
    for layer, cache in zip(layers, base_cache):
        assert all(torch.equal(a, b) for a, b in zip(layer.mix._cache, cache))
    # The counter is shared (counts every micro-batch's calls), not swapped per micro-batch.
    assert all(layer.mix.hits >= hits for layer, hits in zip(layers, base_hits))


@pytest.mark.parametrize("fail", ["abort", "error"])
def test_a_rolled_back_window_puts_the_per_call_caches_back(fail):
    """An aborted or raising window leaves each mixer's cache as the window found it: a stale micro-batch cache
    would reach the standard retry (or the next call that reads it before setting it)."""
    layers = _cached_stack(False)
    start = (torch.ones(1), torch.zeros(16))
    for layer in layers:
        layer.mix._cache = start

    def fn(m):
        if fail == "error" and m == 1:
            _cached_fn(layers, m)
            raise ValueError("loss part failed")
        return _cached_fn(layers, m, weight = layers[1].mix.lin.weight if fail == "abort" else None)

    fns = [functools.partial(fn, m) for m in range(2)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if fail == "abort":
            losses, why = _toy_run(layers, fns)
            assert losses is None and "decoder layer weight" in why, why
        else:
            with pytest.raises(ValueError, match = "loss part failed"):
                _toy_run(layers, fns)
    assert all(layer.mix._cache is start for layer in layers)
    assert lm._CALL_STATE[0] is None


class _VarlenMixer(_Mixer):
    """Reads a per-position cache sized to its micro-batch (packed boundaries): another micro-batch's is the wrong
    length."""
    def forward(self, x):
        return self.lin(x) + self._cache[:, :, None]


@pytest.mark.parametrize("reentrant", [True, False, "none"])
def test_per_call_caches_of_different_lengths_bitwise(reentrant):
    """Two micro-batches of different lengths each read their own length-sized cache in the layer call and in its
    recompute."""
    layers = _cached_stack(reentrant)
    for layer in layers:
        mix = _VarlenMixer()
        mix.load_state_dict(layer.mix.state_dict())
        layer.mix = mix

    def fn(m):
        length = 5 + 3 * m
        cache = torch.linspace(-1, 1, length)[None] * (1 + m)
        for layer in layers:
            layer.mix._cache = cache
        x = torch.randn(2, length, 16, generator = torch.Generator().manual_seed(m)).requires_grad_(True)
        for layer in layers:
            x = layer(x)
        loss = x.square().sum()
        loss.backward()
        return loss.detach()

    fns = [functools.partial(fn, m) for m in range(2)]
    for p in layers.parameters():
        p.grad = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = [f() for f in fns]
        base_grads = [p.grad.clone() for p in layers.parameters()]
        for layer in layers:
            layer.mix._cache = None
        losses, why = _toy_run(layers, fns)
    assert why is None, why
    assert all(torch.equal(a, b) for a, b in zip(base, losses))
    assert all(torch.equal(a, p.grad) for a, p in zip(base_grads, layers.parameters()))
    assert all(layer.mix._cache.shape[-1] == 8 for layer in layers)


def test_decoder_recompute_runs_under_the_checkpoint_recompute_marker(monkeypatch):
    """Each window decoder recompute runs under the recompute marker (as a checkpoint backward does); the no-grad
    forward stays outside it."""
    import types
    seen = []

    @contextlib.contextmanager
    def marker(function = None):
        seen.append(torch.is_grad_enabled())
        yield

    monkeypatch.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing",
                        types.SimpleNamespace(_gradient_checkpoint_recompute_marker = marker))
    model = _model(reentrant = False)
    for layer in _layers(model):
        layer.gradient_checkpointing = False
    batches, items = _batches(3)
    base_losses, base_grads = _standard(model, batches, items)
    assert seen == []
    lm.layer_major_stats(reset = True)
    losses, grads = _layer_major(model, batches, items)
    for a, b in zip(base_losses, losses):
        assert torch.equal(a, b)
    _assert_same(base_grads, grads)
    # One recompute per layer per micro-batch, each under the marker with gradients on.
    assert seen == [True] * 12, seen
    assert lm.layer_major_stats()["recomputes"] == 12
