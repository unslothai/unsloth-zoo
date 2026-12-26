# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os

import pytest

# Restore the flag: leaked into the xdist worker, it pins DEVICE_TYPE to cpu.
_GPU_INIT_GATE = "UNSLOTH_ZOO_DISABLE_GPU_INIT"
_previous_gate = os.environ.get(_GPU_INIT_GATE)
try:
    os.environ.setdefault(_GPU_INIT_GATE, "1")
    from unsloth_zoo.compiler import higher_precision_layernorms  # noqa: E402
finally:
    if _previous_gate is None:
        os.environ.pop(_GPU_INIT_GATE, None)
    else:
        os.environ[_GPU_INIT_GATE] = _previous_gate

FLOAT16_NORM = """
class Llama4TextRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight
"""

FLOAT32_MARKER_NEIGHBOUR = """

class Llama4TextExperts(nn.Module):
    def forward(self, x):
        gate = self.weight.float()
        return gate * x
"""

TRAILING_CLASS = """

class Llama4TextAttention(nn.Module):
    def forward(self, x):
        return x
"""


@pytest.fixture
def precision_flag(monkeypatch):
    monkeypatch.setitem(os.environ, "UNSLOTH_HIGH_PRECISION_LAYERNORM", "0")
    return lambda: os.environ["UNSLOTH_HIGH_PRECISION_LAYERNORM"]


def test_marker_in_the_next_class_does_not_upcast(precision_flag):
    higher_precision_layernorms(FLOAT16_NORM + FLOAT32_MARKER_NEIGHBOUR + TRAILING_CLASS)

    assert precision_flag() == "0"


def test_marker_in_the_norm_itself_still_upcasts(precision_flag):
    upcasting_norm = FLOAT16_NORM.replace(
        "output = self._norm(x.float()).type_as(x)",
        "output = self._norm(x.float()).type_as(x)\n        scale = self.weight.float()",
    )
    higher_precision_layernorms(upcasting_norm + FLOAT32_MARKER_NEIGHBOUR + TRAILING_CLASS)

    assert precision_flag() == "1"


def test_a_marker_in_the_next_class_can_also_suppress_a_real_upcast(precision_flag):
    float32_norm = FLOAT16_NORM.replace(
        "return output * self.weight", "return output * (1.0 + self.weight.float())"
    )
    float16_marker_neighbour = """

class Llama4TextRMSNormGated(nn.Module):
    def forward(self, hidden_states, gate):
        return self.weight * hidden_states.to(input_dtype)
"""
    higher_precision_layernorms(float32_norm + float16_marker_neighbour + TRAILING_CLASS)

    assert precision_flag() == "1"


def test_decorated_next_class_does_not_leak_either(precision_flag):
    # Stop at the next class's " class", not its decorator.
    decorated_neighbour = '''

@use_kernel_forward_from_hub("RMSNormGated")
class Llama4TextRMSNormGated(nn.Module):
    def forward(self, hidden_states):
        return self.weight.to(torch.float32) * hidden_states
'''
    higher_precision_layernorms(FLOAT16_NORM + decorated_neighbour + TRAILING_CLASS)

    assert precision_flag() == "0"


def test_the_norm_class_is_read_in_full(precision_flag):
    norm_with_trailing_method = FLOAT16_NORM + """
    def extra_repr(self):
        scale = self.weight.float()
        return f"{tuple(self.weight.shape)}"
"""
    higher_precision_layernorms(norm_with_trailing_method + TRAILING_CLASS)

    assert precision_flag() == "1"


def test_the_flag_is_never_downgraded(precision_flag, monkeypatch):
    # loader.py hardcodes "1" for some models; never undo it.
    monkeypatch.setitem(os.environ, "UNSLOTH_HIGH_PRECISION_LAYERNORM", "1")
    higher_precision_layernorms(FLOAT16_NORM + FLOAT32_MARKER_NEIGHBOUR + TRAILING_CLASS)

    assert precision_flag() == "1"


FLOAT32_NORM = FLOAT16_NORM.replace("return output * self.weight", "return self.weight.to(torch.float32) * output")
BLOCK_TAKES_NORM_DTYPE = """

class NemotronHBlock(nn.Module):
    def forward(self, hidden_states):
        residual = hidden_states
        hidden_states = self.norm(hidden_states.to(dtype=self.norm.weight.dtype))
        return residual + self.mixer(hidden_states)
"""


def test_block_that_takes_the_norm_dtype_keeps_16bit_norms(precision_flag):
    # A float32 weight would make the next bf16 Linear raise.
    higher_precision_layernorms(FLOAT32_NORM + BLOCK_TAKES_NORM_DTYPE + TRAILING_CLASS)

    assert precision_flag() == "0"


def test_a_cast_back_after_the_norm_still_upcasts(precision_flag):
    cast_back = BLOCK_TAKES_NORM_DTYPE.replace(
        "self.norm(hidden_states.to(dtype=self.norm.weight.dtype))",
        "self.norm(hidden_states.to(self.norm.weight.dtype)).to(residual.dtype)",
    )
    higher_precision_layernorms(FLOAT32_NORM + cast_back + TRAILING_CLASS)

    assert precision_flag() == "1"


def test_float32_norm_without_the_block_cast_still_upcasts(precision_flag):
    higher_precision_layernorms(FLOAT32_NORM + TRAILING_CLASS)

    assert precision_flag() == "1"


def test_block_cast_does_not_downgrade_an_inherited_flag(precision_flag, monkeypatch):
    monkeypatch.setitem(os.environ, "UNSLOTH_HIGH_PRECISION_LAYERNORM", "1")
    higher_precision_layernorms(FLOAT32_NORM + BLOCK_TAKES_NORM_DTYPE + TRAILING_CLASS)

    assert precision_flag() == "1"


@pytest.mark.parametrize(
    "model, expected",
    [
        ("cohere2_moe", "0"),
        ("kimi_linear", "0"),
        ("qwen4_exp", "1"),
        ("llama4", "0"),
        ("llama", "0"),
        ("gemma3", "1"),
        ("olmo2", "1"),
        ("nemotron_h", "0"),
        ("mamba2", "0"),
    ],
)
def test_real_transformers_sources(precision_flag, model, expected):
    import importlib
    import inspect

    try:
        module = importlib.import_module(f"transformers.models.{model}.modeling_{model}")
    except ImportError:
        pytest.skip(f"transformers has no {model}")

    higher_precision_layernorms(inspect.getsource(module))

    assert precision_flag() == expected
