# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import importlib.util
import sys

import pytest
import torch

from unsloth_zoo import compiler


@pytest.fixture(autouse = True)
def _default_switch(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CONSTANT_TOPK", raising = False)


@pytest.mark.parametrize("before, after", [
    ("torch.topk(p, self.top_k, dim=-1)", "torch.topk(p, len(range(self.top_k)), dim=-1)"),
    ("torch.topk(p, k=self.config.top_k_experts, dim=-1)", "torch.topk(p, k=len(range(self.config.top_k_experts)), dim=-1)"),
    ("(p + self.bias).topk(self.top_k, sorted=False).indices", "(p + self.bias).topk(len(range(self.top_k)), sorted=False).indices"),
    ("f(torch.topk(p, self.topk_group)[1], q.topk(self.top_k))", "f(torch.topk(p, len(range(self.topk_group)))[1], q.topk(len(range(self.top_k))))"),
    ("('\u00e9', torch.topk(p, self.top_k))", "('\u00e9', torch.topk(p, len(range(self.top_k))))"),
])
def test_rewrites_the_count(before, after):
    assert compiler.constant_topk_counts(f"x = {before}\n") == f"x = {after}\n"


def test_a_call_over_several_lines():
    source = "x = torch.topk(\n    p,\n    k=self.config.top_k_experts,\n    dim=-1,\n)\n"
    assert compiler.constant_topk_counts(source) == source.replace("self.config.top_k_experts", "len(range(self.config.top_k_experts))")


@pytest.mark.parametrize("source", [
    "x = torch.topk(p, 2)", "x = torch.topk(p, k)", "x = p.topk(k = k)", "x = torch.topk(self.p, 3)", "x = self.top_k",
    "x = torch.topk(p, self.top_k",
])
def test_leaves_the_rest(source):
    assert compiler.constant_topk_counts(source) == source


def test_off_switch_and_twice(monkeypatch):
    source = "x = torch.topk(p, self.top_k)"
    once = compiler.constant_topk_counts(source)
    assert compiler.constant_topk_counts(once) == once != source
    monkeypatch.setenv("UNSLOTH_CONSTANT_TOPK", "0")
    assert compiler.constant_topk_counts(source) == source


@pytest.mark.parametrize("name, router", [
    ("qwen3_moe", "Qwen3MoeTopKRouter"), ("gemma4", "Gemma4TextRouter"), ("deepseek_v3", "DeepseekV3TopkRouter"),
    ("deepseek_v3", "DeepseekV3MoE"),
])
def test_generated_routers(name, router):
    location = f"transformers.models.{name}.modeling_{name}"
    module = pytest.importorskip(location)
    if not hasattr(module, router):
        pytest.skip(f"no {router} in this transformers")
    if ".topk(" not in compiler._class_source(getattr(module, router)):
        pytest.skip("this class does not call topk")
    import transformers

    old = getattr(compiler, "transformers", None)
    compiler.transformers = transformers
    try:
        compiled = compiler.create_standalone_class(router, location, dir(module), disable = False)
        eager = compiler.create_standalone_class(router, location, dir(module), disable = True)
    finally:
        if old is None:
            del compiler.transformers
        else:
            compiler.transformers = old
    ast.parse(compiled)
    assert "len(range(self." in compiled
    # Zoo's own forward of the whole block has the constant counts already.
    assert "len(range(" not in eager or "def patched_moe_forward" in eager


def test_fused_router_recognizes_generated_forwards(tmp_path, monkeypatch):
    import transformers
    from unsloth_zoo.temporary_patches import moe_router_triton as fused

    monkeypatch.setattr(compiler, "transformers", transformers, raising = False)

    def generated_form(name, router, module, switch):
        monkeypatch.setenv("UNSLOTH_CONSTANT_TOPK", switch)
        source = compiler.create_standalone_class(router, module.__name__, dir(module), disable = False)
        assert ("len(range(self." in source) == (switch == "1")
        file = tmp_path / f"generated_{name}_{switch}.py"
        file.write_text(source, encoding = "utf-8")
        spec = importlib.util.spec_from_file_location(file.stem, file)
        generated = importlib.util.module_from_spec(spec)
        for space in (compiler, module):
            vars(generated).update({k: v for k, v in vars(space).items() if not k.startswith("__")})
        generated.torch_compile_with_fallback = lambda **options: (lambda function: function)
        generated.torch_compile_options = {}
        monkeypatch.setitem(sys.modules, file.stem, generated)
        spec.loader.exec_module(generated)
        return fused._router_form(getattr(generated, router))

    recognized = 0
    for name, router in fused._ROUTER_CLASSES:
        try:
            module = importlib.import_module(f"transformers.models.{name}.modeling_{name}")
        except ImportError:
            continue
        if fused._router_form(getattr(module, router, object)) is None:
            continue
        form = generated_form(name, router, module, "0")
        assert generated_form(name, router, module, "1") == form, router
        recognized += form is not None
    if not recognized and (5, 2) <= tuple(map(int, transformers.__version__.split(".")[:2])) < (5, 7):
        pytest.skip("the fused router takes none of this transformers version's generated routers")
    assert recognized


class _Router(torch.nn.Module):
    def __init__(self, forward):
        super().__init__()
        self.top_k = 8
        self.run = forward

    def forward(self, probs):
        return self.run(self, probs)


_SOURCE = """
def forward(self, probs):
    value, index = torch.topk(probs, self.top_k, dim = -1)
    return value / value.sum(dim = -1, keepdim = True), index
"""


def test_constant_while_tracing_and_guarded(monkeypatch):
    if hasattr(torch._dynamo.config, "allow_unspec_int_on_nn_module"):
        monkeypatch.setattr(torch._dynamo.config, "allow_unspec_int_on_nn_module", True)
    space = {"torch": torch}
    exec(compiler.constant_topk_counts(_SOURCE), space)
    widths = []

    def backend(graph, inputs):
        widths.append([n.meta["example_value"].shape[-1] for n in graph.graph.nodes if "truediv" in str(n.target)])
        return graph

    torch._dynamo.reset()
    router = _Router(space["forward"])
    compiled = torch.compile(router, backend = backend, dynamic = True, fullgraph = True)
    for rows in (32, 48):
        probs = torch.rand(rows, 64)
        want, index = torch.topk(probs, 8, dim = -1)
        got = compiled(probs)
        assert torch.equal(got[0], want / want.sum(-1, keepdim = True)) and torch.equal(got[1], index)
    assert widths == [[8]] and type(widths[0][0]) is int
    router.top_k = 4
    assert compiled(torch.rand(32, 64))[0].shape == (32, 4)
    assert widths == [[8], [4]]
    torch._dynamo.reset()
