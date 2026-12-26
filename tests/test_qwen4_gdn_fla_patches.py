# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Dense Qwen4 (modeling_qwen4) gets Triton GDN causal_conv1d (with seq_idx) and vendored FLA repair/l2norm."""

import importlib
import importlib.machinery
import inspect
import os
import sys
import types

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
os.environ.setdefault("UNSLOTH_VENDORED_FLA_NO_AUTORUN", "1")

from unsloth_zoo.temporary_patches import fla_vendor as fv  # noqa: E402
from unsloth_zoo.temporary_patches import gdn_causal_conv1d as gcc  # noqa: E402


def _seq_idx_from_lengths(rows):
    return torch.stack(
        [
            torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
            for lengths in rows
        ]
    ).to(dtype = torch.int32)


def _per_document(x, w, b, act, seq_idx):
    out = []
    for i in range(x.shape[0]):
        ids = seq_idx[i]
        starts = [0] + (torch.nonzero(ids[1:] != ids[:-1]).flatten() + 1).tolist() + [ids.numel()]
        out.append(
            torch.cat(
                [
                    gcc.causal_conv1d_reference(x[i : i + 1, :, s:e], w, b, act)
                    for s, e in zip(starts[:-1], starts[1:])
                ],
                dim = -1,
            )
        )
    return torch.cat(out, dim = 0)


def test_qwen4_registered_and_repaired_across_gdn_and_fla(monkeypatch):
    # Exercise both modeling_qwen4 and unsloth_compiled_module_qwen4 across all transformers versions.
    def stock_conv(hidden_states, weight, bias = None, activation = None, **kwargs):
        if kwargs.get("seq_idx") is not None:
            raise TypeError("stock torch causal_conv1d fallback rejects seq_idx")
        return gcc.causal_conv1d_reference(hidden_states, weight, bias, activation)

    def stock_l2norm(x, dim = -1, eps = 1e-6):
        inv_norm = torch.rsqrt((x * x).sum(dim = dim, keepdim = True) + eps)
        return x * inv_norm

    calls = []

    def fake_gpu_chunk(
        q, k, v, g, beta, scale = None, initial_state = None, output_final_state = False,
        use_qk_l2norm_in_kernel = False, use_beta_sigmoid_in_kernel = False,
        allow_neg_eigval = False, state_v_first = False, cu_seqlens = None, **kwargs,
    ):
        if q.device.type == "cpu":
            raise ValueError("Pointer argument cannot be accessed from Triton (cpu tensor?)")
        calls.append("chunk")
        return "chunk", None

    def fake_gpu_recurrent(
        q, k, v, g = None, gk = None, gv = None, beta = None, scale = None,
        initial_state = None, output_final_state = False, use_qk_l2norm_in_kernel = False,
        use_gate_in_kernel = False, A_log = None, dt_bias = None, **kwargs,
    ):
        if q.device.type == "cpu":
            raise ValueError("Pointer argument cannot be accessed from Triton (cpu tensor?)")
        calls.append("recurrent")
        return "recurrent", None

    package = types.ModuleType("fla.ops.gated_delta_rule")
    package.chunk_gated_delta_rule = fake_gpu_chunk
    package.fused_recurrent_gated_delta_rule = fake_gpu_recurrent
    monkeypatch.setitem(sys.modules, "fla.ops.gated_delta_rule", package)

    for modname in (
        "transformers.models.qwen4.modeling_qwen4",
        "unsloth_compiled_module_qwen4",
    ):
        mod = types.ModuleType(modname)
        fn = types.FunctionType(
            stock_conv.__code__, stock_conv.__globals__, "causal_conv1d_fn",
            stock_conv.__defaults__, stock_conv.__closure__,
        )
        fn.__module__ = modname
        mod.l2norm = stock_l2norm
        mod.chunk_gated_delta_rule = fake_gpu_chunk
        mod.fused_recurrent_gated_delta_rule = fake_gpu_recurrent
        monkeypatch.setitem(sys.modules, modname, mod)
        assert gcc._is_gdn_function(fn), f"{modname} ignored by gdn_causal_conv1d._is_gdn_function"

        dispatch = gcc._make_hub_dispatch(fn)
        assert gcc._is_marked(dispatch)
        assert "seq_idx" in inspect.signature(dispatch).parameters
        x = torch.randn(1, 8, 10, dtype = torch.float64)
        w = torch.randn(8, 4, dtype = torch.float64)
        b = torch.randn(8, dtype = torch.float64)
        seq_idx = _seq_idx_from_lengths([[4, 6]])
        torch.testing.assert_close(
            dispatch(x, w, b, activation = "silu", seq_idx = seq_idx),
            _per_document(x, w, b, "silu", seq_idx),
        )

    fv._patch_l2norm_fp32_on_torch_path()
    for modname in (
        "transformers.models.qwen4.modeling_qwen4",
        "unsloth_compiled_module_qwen4",
    ):
        mod = sys.modules[modname]
        x16 = torch.tensor([[300.0, 400.0]], dtype = torch.float16, requires_grad = True)
        y16 = mod.l2norm(x16)
        y16.backward(torch.tensor([[1.0, 2.0]], dtype = torch.float16))
        torch.testing.assert_close(
            y16.float(), torch.tensor([[0.6, 0.8]]), atol = 2e-3, rtol = 2e-3
        )
        assert x16.grad is not None and torch.isfinite(x16.grad).all() and x16.grad.abs().max() > 0

    assert fv._install_cpu_torch_path()
    mq4_fake = sys.modules["transformers.models.qwen4.modeling_qwen4"]
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(1, 6, 2, 8, generator = gen)
    k = torch.randn(1, 6, 2, 8, generator = gen)
    v = torch.randn(1, 6, 4, 8, generator = gen)
    g = torch.nn.functional.logsigmoid(torch.randn(1, 6, 4, generator = gen)) * 0.5
    beta = torch.rand(1, 6, 4, generator = gen)
    out, _ = mq4_fake.chunk_gated_delta_rule(
        q, k, v, g = g, beta = beta, use_qk_l2norm_in_kernel = True
    )
    assert out.shape == (1, 6, 4, 8) and torch.isfinite(out).all()
    assert calls == []
    assert "qwen4" in gcc._GDN_MODELING and "qwen4" in fv._REPAIR_MODELING


def test_real_transformers_qwen4_hub_repair_conv_rebind_and_fp16_l2norm(monkeypatch):
    mq4 = pytest.importorskip("transformers.models.qwen4.modeling_qwen4")
    hub_kernels = pytest.importorskip("transformers.integrations.hub_kernels")
    if not hasattr(hub_kernels, "use_kernel_func_from_hub_with_fallback"):
        pytest.skip("transformers without use_kernel_func_from_hub_with_fallback")

    monkeypatch.setattr(gcc, "_real_causal_conv1d_available", lambda: False)
    patched_dec = gcc._patch_hub_decorator()
    assert gcc._rebind_module(mq4, patched_dec)
    assert gcc._is_marked(mq4.causal_conv1d_fn)
    assert gcc._is_marked(mq4.causal_conv1d_update)
    assert "seq_idx" in inspect.signature(mq4.causal_conv1d_fn).parameters

    x = torch.randn(1, 8, 9, dtype = torch.float64)
    w = torch.randn(8, 4, dtype = torch.float64)
    seq_idx = _seq_idx_from_lengths([[3, 1, 5]])
    torch.testing.assert_close(
        mq4.causal_conv1d_fn(x, w, None, activation = "silu", seq_idx = seq_idx),
        _per_document(x, w, None, "silu", seq_idx),
    )

    fv._patch_l2norm_fp32_on_torch_path()
    assert getattr(mq4.l2norm, fv._L2NORM_FP32_MARK, False)
    x16 = torch.tensor([[300.0, 400.0]], dtype = torch.float16, requires_grad = True)
    y16 = mq4.l2norm(x16)
    y16.sum().backward()
    torch.testing.assert_close(y16.float(), torch.tensor([[0.6, 0.8]]), atol = 2e-3, rtol = 2e-3)

    # Verify _repair_kernel_hub_closures repairs pre-imported modeling_qwen4 in place.
    def sentinel_fla(q, k, v, g, beta = None, **kwargs):
        return "sentinel_fla", None

    root = types.ModuleType("fla")
    root.__path__ = []
    root.__spec__ = importlib.machinery.ModuleSpec("fla", loader = None, is_package = True)
    ops = types.ModuleType("fla.ops")
    ops.__path__ = []
    gdn = types.ModuleType("fla.ops.gated_delta_rule")
    gdn.chunk_gated_delta_rule = sentinel_fla
    gdn.fused_recurrent_gated_delta_rule = sentinel_fla
    gdn.recurrent_gated_delta_rule = sentinel_fla
    root.ops, ops.gated_delta_rule = ops, gdn
    for m in (root, ops, gdn):
        monkeypatch.setitem(sys.modules, m.__name__, m)

    cell_chunk = fv._hub_implementation_cell(mq4.torch_chunk_gated_delta_rule)
    cell_rec = fv._hub_implementation_cell(mq4.torch_recurrent_gated_delta_rule)
    if cell_chunk is not None and cell_rec is not None:
        old_chunk, old_rec = cell_chunk.cell_contents, cell_rec.cell_contents
        try:
            repaired = fv._repair_kernel_hub_closures()
            assert "qwen4.torch_chunk_gated_delta_rule" in repaired
            assert "qwen4.torch_recurrent_gated_delta_rule" in repaired
            assert fv._resolved_implementation(mq4.torch_chunk_gated_delta_rule) is sentinel_fla
            assert fv._resolved_implementation(mq4.torch_recurrent_gated_delta_rule) is sentinel_fla
        finally:
            cell_chunk.cell_contents = old_chunk
            cell_rec.cell_contents = old_rec
