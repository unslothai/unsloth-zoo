# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A compiled block whose graph depends on the data stops compiling in evaluation after a few shapes, gives the same
numbers, and trains compiled as before. Dynamo specializes the sizes 0 and 1, so tokens per expert as ints give a new
graph for almost every text."""

import pytest
import torch
import torch._dynamo.utils as dynamo_utils

from unsloth_zoo.temporary_patches import utils

LENGTHS = [40, 49, 56, 76, 55, 62, 41, 33, 44, 71, 38, 52, 66, 47, 59, 35, 43, 68, 54, 39, 61, 46, 73, 57]


def graphs():
    return dynamo_utils.counters["stats"].get("unique_graphs", 0)


class Routed(torch.nn.Module):
    """Tokens per expert as Python ints, then a split: the experts of Granite MoE and JetMoe."""

    def __init__(self, experts = 32, dim = 8):
        super().__init__()
        self.router = torch.nn.Linear(dim, experts, bias = False)
        self.weight = torch.nn.Parameter(torch.randn(experts, dim, dim))


def experts_forward(self, x, order, sizes):
    parts = x[order].split(sizes)
    out = torch.cat([part @ w for part, w in zip(parts, self.weight)])
    return torch.zeros_like(x).index_add(0, order, out)


def call(forward, block, x):
    expert = block.router(x).argmax(-1)
    sizes = torch.nn.functional.one_hot(expert, block.weight.shape[0]).sum(0).tolist()
    return forward(block, x, expert.argsort(stable = True), sizes)


def make(monkeypatch, limit = None):
    if limit is None:
        monkeypatch.delenv("UNSLOTH_EVAL_SHAPE_LIMIT", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_EVAL_SHAPE_LIMIT", str(limit))
    monkeypatch.setattr(utils, "UNSLOTH_COMPILE_DISABLE", False)
    torch.compiler.reset()
    torch.manual_seed(0)
    block = Routed()
    return block, utils.torch_compile_with_fallback(fullgraph = False, dynamic = True, backend = "aot_eager")(experts_forward)


def rows():
    generator = torch.Generator().manual_seed(1)
    return [torch.randn(n, 8, generator = generator) for n in LENGTHS]


def evaluate(block, forward):
    block.eval()
    start = graphs()
    with torch.no_grad():
        out = [call(forward, block, x) for x in rows()]
    return out, graphs() - start


RECOMPILE_LIMIT = "recompile_limit" if hasattr(torch._dynamo.config, "recompile_limit") else "cache_size_limit"  # torch 2.6


# patch_torch_compile's settings; monkeypatch does not give the config back on torch 2.15.
@torch._dynamo.config.patch(
    **{"capture_scalar_outputs": True, "capture_dynamic_output_shape_ops": True, RECOMPILE_LIMIT: 1024}
)
def test_evaluation_stops_compiling(monkeypatch):
    block, forward = make(monkeypatch, 0)
    unlimited, many = evaluate(block, forward)
    assert many > 20, many  # the fault: about one graph per text
    block, forward = make(monkeypatch)
    limited, few = evaluate(block, forward)
    again, none = evaluate(block, forward)
    assert few <= 20 and none == 0, (many, few, none)
    for a, b, c in zip(unlimited, limited, again):
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a, c)


class Counted:
    """A stand-in for a compiled function: builds `graphs` graphs where `builds(layer, x)` says so."""

    def __init__(self, monkeypatch, builds, graphs = 1):
        monkeypatch.delenv("UNSLOTH_EVAL_SHAPE_LIMIT", raising = False)
        self.compiled = self.eager = 0

        def body(layer, x):
            self.eager += 1
            return x

        def compiled(layer, x):
            self.compiled += 1
            if builds(layer, x):
                dynamo_utils.counters["stats"]["unique_graphs"] += graphs
            return x

        self.forward = utils._eager_during_decode(body, compiled)


def layer():
    return torch.nn.Linear(1, 1).eval()


def test_training_and_its_no_grad_pass_stay_compiled(monkeypatch):
    c = Counted(monkeypatch, lambda layer, x: True)
    block = layer().train()
    for n in range(40):
        c.forward(block, torch.ones(n))
        with torch.no_grad():  # reentrant checkpointing's first pass
            c.forward(block, torch.ones(n))
    assert (c.compiled, c.eager) == (80, 0)
    block.eval()
    with torch.no_grad():
        for n in range(40):
            c.forward(block, torch.ones(n))
    assert (c.compiled, c.eager) == (97, 23)  # 17 shapes, then without torch.compile
    c.forward(block.train(), torch.ones(3))
    assert c.compiled == 98  # training afterwards is compiled again


@torch.no_grad()
def test_runs_and_graph_breaks_do_not_count(monkeypatch):
    seen = set()

    def first_time(block, x):
        new = tuple(x.shape) not in seen
        seen.add(tuple(x.shape))
        return new

    # 48 layers share the graphs of each shape; a new shape builds 5 graphs (4 breaks); 4 evaluations of 3 shapes
    c = Counted(monkeypatch, first_time, graphs = 5)
    layers = [layer() for _ in range(48)]
    for _ in range(4):
        for n in (8, 9, 10):
            for block in layers:
                c.forward(block, torch.ones(n))
    assert (c.compiled, c.eager) == (48 * 3 * 4, 0)


@torch.no_grad()
def test_a_shape_hidden_inside_stops_within_one_text(monkeypatch):
    c = Counted(monkeypatch, lambda layer, x: True, graphs = 2)
    for block in [layer() for _ in range(24)]:
        c.forward(block, torch.ones(8))
    assert (c.compiled, c.eager) == (17, 7)


class Experts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2, 2))

    def forward(self, x):
        return x @ self.weight


def param_lora_layers(n):
    peft = pytest.importorskip("peft")
    if "target_parameters" not in peft.LoraConfig.__dataclass_fields__:
        pytest.skip("PEFT without LoRA on parameters")
    model = torch.nn.Sequential(*[torch.nn.Sequential(Experts()) for _ in range(n)])
    config = peft.LoraConfig(r = 1, target_modules = [], target_parameters = [f"{i}.0.weight" for i in range(n)])
    return list(peft.get_peft_model(model, config).eval().base_model.model)


@torch.no_grad()
def test_generation_of_an_moe_with_lora_on_its_experts_stays_compiled(monkeypatch):
    # Each layer builds one graph for prompts and one for single tokens, whatever the prompt lengths.
    seen = set()

    def once_per_layer(block, x):
        key = (id(block), len(x) == 1)
        new = key not in seen
        seen.add(key)
        return new

    c = Counted(monkeypatch, once_per_layer)
    layers = param_lora_layers(48)
    for n in (8, 1, 1, 9, 1, 10, 1):
        for block in layers:
            c.forward(block, torch.ones(n))
    assert (c.compiled, c.eager) == (48 * 7, 0)


@torch.no_grad()
def test_changing_shapes_with_lora_on_the_experts_still_stop(monkeypatch):
    c = Counted(monkeypatch, lambda layer, x: True)
    layers = param_lora_layers(3)
    for n in range(20):
        for block in layers:
            c.forward(block, torch.ones(n))
    assert (c.compiled, c.eager) == (3 * 4 + 17, 60 - 29)
