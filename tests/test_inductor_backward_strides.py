# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A compiled backward must follow the batch length when Inductor padded a saved matmul; padding is forced here, as only CUDA pads by itself."""

import json
import os
import pathlib
import subprocess
import sys

import pytest
import torch
import torch._inductor


@pytest.fixture
def padded_matmuls(monkeypatch):
    import torch._inductor.config as config
    import torch._inductor.fx_passes.pad_mm as pad_mm

    if not hasattr(config, "force_shape_pad"):
        pytest.skip("this torch cannot force the padding")
    import unsloth_zoo.temporary_patches.common  # noqa: F401

    padded = []
    pad_mm_op = pad_mm.pad_mm
    monkeypatch.setattr(pad_mm, "check_device", lambda *args, **kwargs: True)
    for name in ("has_triton", "has_triton_for_device", "_pad_pass_measured"):
        if hasattr(pad_mm, name):
            monkeypatch.setattr(pad_mm, name, lambda *args: True)
    monkeypatch.setattr(pad_mm, "pad_mm", lambda *args, **kwargs: padded.append(1) or pad_mm_op(*args, **kwargs))
    monkeypatch.setattr(config, "force_shape_pad", True)
    before = torch.backends.mkldnn.set_flags(False)
    torch._dynamo.reset()
    with config.patch(force_disable_caches = True):  # a cache hit pads nothing
        yield padded
    torch.backends.mkldnn.set_flags(*before)
    torch._dynamo.reset()


def _gemma3n_altup():
    configuration = pytest.importorskip("transformers.models.gemma3n.configuration_gemma3n")
    modeling = pytest.importorskip("transformers.models.gemma3n.modeling_gemma3n")
    altup = modeling.Gemma3nTextAltUp(configuration.Gemma3nTextConfig(hidden_size = 64))
    altup.to(torch.bfloat16).requires_grad_(False)
    predict = modeling.Gemma3nTextAltUp.predict
    predict = getattr(predict, "__wrapped__", predict)
    return lambda x: predict(altup, x)


def _small_router():
    route = torch.nn.Linear(64, 4, bias = False, dtype = torch.bfloat16).requires_grad_(False)
    mix = torch.nn.Linear(4, 64, bias = False, dtype = torch.bfloat16).requires_grad_(False)
    return lambda x: mix(torch.tanh(route(x[0]).float()).type_as(x)) * x


@pytest.mark.parametrize("build", (_gemma3n_altup, _small_router))
def test_compiled_backward_takes_batches_of_different_length(padded_matmuls, build):
    function = build()
    compiled = torch.compile(function, dynamic = True)
    for length in (242, 241, 250, 33):
        x = torch.randn(4, 2, length, 64, dtype = torch.bfloat16)
        grads = []
        for run in (compiled, function):
            leaf = x.clone().requires_grad_()
            run(leaf).float().square().sum().backward()
            grads.append(leaf.grad.float())
        assert torch.linalg.vector_norm(grads[0] - grads[1]) < 0.02 * torch.linalg.vector_norm(grads[1])
    assert padded_matmuls, "no matmul was padded, so this test proves nothing"


def test_symbolic_strides_add_no_recompile():
    import unsloth_zoo.temporary_patches.common  # noqa: F401

    vector = torch.nn.Parameter(torch.randn(64))
    linear = torch.nn.Linear(64, 64)
    graphs = []

    def backend(gm, inputs):
        graphs.append(1)
        return torch._inductor.compile(gm, inputs)

    # Saved strides (length, 1) and (length * 64, 64, 1) match the backward placeholders.
    def function(x):
        return (x @ vector).sin().unsqueeze(-1) * linear(x).sin()

    torch._dynamo.reset()
    compiled = torch.compile(function, dynamic = True, backend = backend)
    for length in (240, 241, 33, 97):
        x = torch.randn(2, length, 64)
        grads = []
        for run in (compiled, function):
            leaf = x.clone().requires_grad_()
            run(leaf).square().sum().backward()
            grads.append(leaf.grad)
        torch.testing.assert_close(*grads, rtol = 1e-3, atol = 1e-3)
    torch._dynamo.reset()
    assert len(graphs) == 1


def test_the_flag_of_the_tracing_context_is_put_back():
    import torch._inductor.output_code as output_code
    import torch._inductor.utils as inductor_utils
    import unsloth_zoo.temporary_patches.common  # noqa: F401
    from torch._guards import TracingContext

    patched = inductor_utils.set_tracing_context_output_strides
    if not getattr(patched, "_unsloth_symbolic_strides", False):
        pytest.skip("this torch keeps the strides symbolic")
    assert output_code.set_tracing_context_output_strides is patched
    context = TracingContext(None)
    context.output_strides = None
    with torch._guards.tracing(context):
        patched([], None)
    assert context.fakify_first_call is False


TAGS = """
import json, os, subprocess, sys, threading
read = "import torch.compiler.config as config; print(config.cache_key_tag)"
seen = {}
go = threading.Event()
def early():
    import torch.compiler.config as config
    config.cache_key_tag
    go.wait()
    seen["early thread"] = config.cache_key_tag
import torch, torch.compiler.config as config
first = threading.Thread(target = early, daemon = True); first.start()
import unsloth_zoo.temporary_patches.common as common
from unsloth_zoo import rocm_sdpa_layout as layout
applied = layout.fix_flash_backward_layout(torch)
common.apply_inductor_correctness_workarounds()
go.set(); first.join()
late = threading.Thread(target = lambda: seen.update({"late thread": config.cache_key_tag})); late.start(); late.join()
seen["main"] = config.cache_key_tag
seen["worker"] = subprocess.run([sys.executable, "-c", read], capture_output = True, text = True).stdout.strip()
print(json.dumps([[common.INDUCTOR_STRIDES_CACHE_TAG] + [layout._CACHE_TAG] * applied, seen]))
"""


def test_both_cache_tags_reach_every_thread_and_compile_worker():
    import torch._inductor.utils as inductor_utils
    import unsloth_zoo.temporary_patches.common  # noqa: F401

    if not getattr(inductor_utils.set_tracing_context_output_strides, "_unsloth_symbolic_strides", False):
        pytest.skip("this torch keeps the strides symbolic")
    env = dict(os.environ, PYTHONPATH = str(pathlib.Path(__file__).resolve().parents[1]), UNSLOTH_ZOO_DISABLE_GPU_INIT = "1")
    env.pop("TORCH_COMPILE_CACHE_KEY_TAG", None)
    run = subprocess.run([sys.executable, "-c", TAGS], capture_output = True, text = True, env = env, timeout = 600)
    assert run.returncode == 0, run.stderr[-3000:]
    expected, seen = json.loads(run.stdout.strip().splitlines()[-1])
    for where, value in seen.items():
        tags = value.split(",")
        assert len(tags) == len(set(tags)) and set(expected) <= set(tags), (where, seen)
