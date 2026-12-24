"""A compiled block whose graph depends on the data stops compiling in evaluation after a few graphs, gives the same
numbers, and trains compiled as before. The case: a compiled function that gets the
tokens per expert as a list of ints. Dynamo specializes the sizes 0 and 1, so every new set of experts with no token or
one token is a new graph; short texts and many experts give a new set each time."""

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
        monkeypatch.delenv("UNSLOTH_EVAL_GRAPH_LIMIT", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_EVAL_GRAPH_LIMIT", str(limit))
    # Unsloth's settings (patching_utils.patch_torch_compile): counts go into the graph, the limit is out of reach
    monkeypatch.setattr(torch._dynamo.config, "capture_scalar_outputs", True)
    monkeypatch.setattr(torch._dynamo.config, "capture_dynamic_output_shape_ops", True)
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 1024)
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


def test_training_and_its_no_grad_pass_stay_compiled(monkeypatch):
    calls = {"compiled": 0, "eager": 0}

    def body(self, x):
        calls["eager"] += 1
        return x

    def compiled(self, x):
        calls["compiled"] += 1
        dynamo_utils.counters["stats"]["unique_graphs"] += 1
        return x

    monkeypatch.delenv("UNSLOTH_EVAL_GRAPH_LIMIT", raising = False)
    forward = utils._eager_during_decode(body, compiled)
    block, x = torch.nn.Linear(1, 1), torch.ones(1)
    for _ in range(40):
        forward(block, x)
        with torch.no_grad():  # reentrant checkpointing's first pass
            forward(block, x)
    assert calls == {"compiled": 80, "eager": 0}
    block.eval()
    with torch.no_grad():
        for _ in range(40):
            forward(block, x)
    assert calls == {"compiled": 97, "eager": 23}  # 17 graphs, then without torch.compile
    block.train()
    forward(block, x)
    assert calls["compiled"] == 98
