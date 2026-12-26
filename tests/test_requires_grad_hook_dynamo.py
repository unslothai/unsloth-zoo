# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Under Dynamo, is_compiling() stops hooks flipping requires_grad; _dynamo.disable() does not."""

import ast
from collections import OrderedDict
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from unsloth_zoo.peft_utils import requires_grad_for_gradient_checkpointing

_ZOO = Path(__file__).resolve().parents[1] / "unsloth_zoo"


class _Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8, bias = False)

    def forward(self, hidden_states):
        return self.proj(hidden_states)


class _PreHookModel(nn.Module):
    """`self.proj(` in _Inner.forward makes proj a pre-hook target."""
    def __init__(self):
        super().__init__()
        self.vision = _Inner()

    def forward(self, hidden_states):
        return self.vision(hidden_states)


class _PostHookModel(nn.Module):
    """Never called as `self.head(`, so head is a post-hook target."""
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(8, 8, bias = False)

    def forward(self, hidden_states):
        return torch.nn.functional.linear(hidden_states, self.head.weight)


class _Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = nn.Linear(8, 8, bias = False)

    def forward(self, hidden_states):
        return (torch.nn.functional.linear(hidden_states, self.adapter.weight), None)


class _TupleOutputModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = _Trunk()

    def forward(self, hidden_states):
        return getattr(self, "trunk")(hidden_states)[0]


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = nn.Linear(8, 8, bias = False)

    def forward(self, hidden_states):
        return self.adapter(hidden_states)


class _LanguageModel(nn.Module):
    """The post hook lands on the frozen embedding."""
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(16, 8)
        self.layers = nn.ModuleList([_Layer()])

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(self, input_ids):
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class _EmbeddingHookModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = _LanguageModel()

    def forward(self, input_ids):
        return self.language_model(input_ids)


def _real_pre_hook():
    model = _PreHookModel()
    model.requires_grad_(False)
    model.vision.proj.weight.requires_grad_(True)
    requires_grad_for_gradient_checkpointing(model)
    hooks = list(model.vision.proj._forward_pre_hooks.values())
    assert len(hooks) == 1, hooks
    assert "requires_grad_pre_hook" in hooks[0].__qualname__
    return hooks[0]


def _real_post_hook():
    model = _PostHookModel()
    model.requires_grad_(False)
    model.head.weight.requires_grad_(True)
    requires_grad_for_gradient_checkpointing(model)
    hooks = list(model.head._forward_hooks.values())
    assert len(hooks) == 1, hooks
    assert "requires_grad_post_hook" in hooks[0].__qualname__
    return hooks[0]


def test_pre_hook_still_fires_eagerly():
    hook = _real_pre_hook()
    x = torch.randn(2, 8)
    hook(None, (x,), {})
    assert x.requires_grad


def test_pre_hook_still_fires_eagerly_on_kwargs():
    hook = _real_pre_hook()
    x = torch.randn(2, 8)
    hook(None, (), {"inputs_embeds" : x})
    assert x.requires_grad


def test_post_hook_still_fires_eagerly():
    hook = _real_post_hook()
    y = torch.randn(2, 8)
    hook(None, None, y)
    assert y.requires_grad


def test_pre_hook_no_ops_while_compiling(monkeypatch):
    hook = _real_pre_hook()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    x = torch.randn(2, 8)
    hook(None, (x,), {})
    assert not x.requires_grad


def test_post_hook_no_ops_while_compiling_when_output_already_requires_grad(monkeypatch):
    hook = _real_post_hook()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    y = torch.randn(2, 8, requires_grad = True)
    hook(None, None, y)
    assert y.requires_grad


def test_post_hook_still_flips_a_frozen_output_while_compiling(monkeypatch):
    hook = _real_post_hook()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    y = torch.randn(2, 8)
    hook(None, None, y)
    assert y.requires_grad


def test_post_hook_no_ops_while_compiling_without_grad(monkeypatch):
    hook = _real_post_hook()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    y = torch.randn(2, 8)
    with torch.no_grad():
        hook(None, None, y)
    assert not y.requires_grad


def test_post_hook_still_flips_eagerly_without_grad():
    hook = _real_post_hook()
    y = torch.randn(2, 8)
    with torch.no_grad():
        hook(None, None, y)
    assert y.requires_grad


def test_post_hook_still_raises_on_unknown_output_while_compiling(monkeypatch):
    """is_compiling() is constant folded, so skipping an unmarkable output would be permanent."""
    hook = _real_post_hook()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with pytest.raises(RuntimeError, match = "Failed to make output require gradients"):
        hook(None, None, {"not" : "a tensor"})


def test_compiled_tuple_output_still_raises():
    torch._dynamo.reset()
    model = _TupleOutputModel()
    model.requires_grad_(False)
    model.trunk.adapter.weight.requires_grad_(True)
    requires_grad_for_gradient_checkpointing(model)
    hooks = list(model.trunk._forward_hooks.values())
    assert len(hooks) == 1, hooks
    assert "requires_grad_post_hook" in hooks[0].__qualname__

    x = torch.randn(2, 8)
    with pytest.raises(RuntimeError, match = "Failed to make output require gradients"):
        model(x)
    with pytest.raises(RuntimeError, match = "Failed to make output require gradients"):
        torch.compile(model, backend = "aot_eager")(x)


def test_fullgraph_compiled_module_with_pre_hook_runs():
    torch._dynamo.reset()
    model = _PreHookModel()
    model.requires_grad_(False)
    model.vision.proj.weight.requires_grad_(True)
    requires_grad_for_gradient_checkpointing(model)

    # aot_eager: Inductor needs triton, which is stubbed out on Apple Silicon.
    compiled = torch.compile(
        _PreHookModel.forward.__get__(model),
        fullgraph = True, dynamic = True, backend = "aot_eager",
    )
    x = torch.randn(2, 8)
    out = compiled(x)
    assert out.shape == (2, 8)
    assert out.requires_grad


def test_fullgraph_compiled_module_with_post_hook_runs():
    torch._dynamo.reset()
    model = _PostHookModel()
    model.requires_grad_(False)
    model.head.weight.requires_grad_(True)
    requires_grad_for_gradient_checkpointing(model)

    compiled = torch.compile(
        _PostHookModel.forward.__get__(model),
        fullgraph = True, dynamic = True, backend = "aot_eager",
    )
    out = compiled(torch.randn(2, 8))
    assert out.shape == (2, 8)


def test_compiled_frozen_embedding_still_carries_gradients():
    torch._dynamo.reset()
    model = _EmbeddingHookModel()
    model.requires_grad_(False)
    layer = model.language_model.layers[0]
    layer.adapter.weight.requires_grad_(True)
    requires_grad_for_gradient_checkpointing(model)

    embedding = model.language_model.embed_tokens
    hooks = list(embedding._forward_hooks.values())
    assert len(hooks) == 1, hooks
    assert "requires_grad_post_hook" in hooks[0].__qualname__
    assert not embedding.weight.requires_grad

    hidden_states = torch.compile(embedding, backend = "aot_eager")(
        torch.randint(0, 16, (2, 4))
    )
    assert hidden_states.requires_grad, "compiled frozen embedding lost requires_grad"

    checkpoint(layer, hidden_states, use_reentrant = True).float().sum().backward()
    assert layer.adapter.weight.grad is not None, "no gradient reached the adapter"


def _guarded_functions(path, names):
    src = path.read_text(encoding = "utf-8")
    found = OrderedDict()
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.FunctionDef) or node.name not in names:
            continue
        body = [n for n in node.body if not (
            isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
        )]
        first = body[0] if body else None
        found[node.name] = (
            isinstance(first, ast.If)
            and "is_compiling" in ast.dump(first.test)
            and any(isinstance(n, ast.Return) for n in first.body)
        )
    return found


def test_pre_hook_is_guarded():
    guarded = _guarded_functions(_ZOO / "peft_utils.py", ("requires_grad_pre_hook",))
    assert guarded == {"requires_grad_pre_hook" : True}, guarded


def test_post_hook_guard_is_not_unconditional():
    src = (_ZOO / "peft_utils.py").read_text(encoding = "utf-8")
    fn = next(
        n for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.FunctionDef) and n.name == "requires_grad_post_hook"
    )
    tests = [
        ast.dump(n.test) for n in ast.walk(fn)
        if isinstance(n, ast.If) and "is_compiling" in ast.dump(n.test)
    ]
    assert tests, "the post hook no longer checks is_compiling()"
    assert any("requires_grad" in t for t in tests), tests
    guarded = _guarded_functions(_ZOO / "peft_utils.py", ("requires_grad_post_hook",))
    assert guarded == {"requires_grad_post_hook" : False}, guarded


def test_make_inputs_require_grad_is_NOT_guarded():
    guarded = _guarded_functions(
        _ZOO / "training_utils.py", ("make_inputs_require_grad",),
    )
    assert guarded == {"make_inputs_require_grad" : False}, guarded


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
