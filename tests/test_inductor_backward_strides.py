# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A compiled backward must follow the batch length when Inductor padded a saved matmul output.

Only CUDA pads by itself. Here padding is forced, so the CPU builds the same graphs."""

import pytest
import torch


@pytest.fixture
def padded_matmuls(monkeypatch):
    import torch._inductor.config as config
    import torch._inductor.fx_passes.pad_mm as pad_mm

    if not hasattr(config, "force_shape_pad"):
        pytest.skip("this torch cannot force the padding")
    import unsloth_zoo.temporary_patches.common  # noqa: F401  (applies the workaround)

    padded = []
    pad_mm_op = pad_mm.pad_mm
    monkeypatch.setattr(pad_mm, "check_device", lambda *args, **kwargs: True)
    monkeypatch.setattr(pad_mm, "has_triton", lambda: True)
    monkeypatch.setattr(pad_mm, "pad_mm", lambda *args, **kwargs: padded.append(1) or pad_mm_op(*args, **kwargs))
    monkeypatch.setattr(config, "force_shape_pad", True)
    monkeypatch.setattr(config, "fx_graph_cache", False)
    before = torch.backends.mkldnn.set_flags(False)
    torch._dynamo.reset()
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
