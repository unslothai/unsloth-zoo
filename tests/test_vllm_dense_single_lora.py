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

import os

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import pytest
import torch

vllm_utils = pytest.importorskip("unsloth_zoo.vllm_utils")


def _reference_shrink(x, weights, mapping, scale):
    out = torch.zeros(len(weights), x.size(0), weights[0].shape[-2], dtype = torch.float32)
    for i, w in enumerate(weights):
        a = w.reshape(w.shape[-2], w.shape[-1]).float()
        for t in range(x.size(0)):
            if mapping[t] >= 0:
                out[i, t] = (x[t].float() @ a.t()) * scale
    return out


def _reference_expand(x, weights, y, mapping, offset, add_inputs):
    y = y.clone().float()
    for i, w in enumerate(weights):
        b = w.reshape(w.shape[-2], w.shape[-1]).float()
        for t in range(x.size(1)):
            if mapping[t] >= 0:
                d = x[i, t].float() @ b.t()
                if add_inputs:
                    y[t, offset:offset + b.size(0)] += d
                else:
                    y[t, offset:offset + b.size(0)] = d
        offset += b.size(0)
    return y


@pytest.mark.parametrize("ndim", [3, 4])
def test_dense_shrink_matches_reference(ndim):
    g = torch.Generator().manual_seed(0)
    M, K, r = 5, 64, 8
    x = torch.randn(M, K, generator = g)
    shape = (1, 1, r, K) if ndim == 4 else (1, r, K)
    weights = [torch.randn(*shape, generator = g) for _ in range(3)]
    mapping = torch.tensor([0, -1, 0, 0, -1])
    out = torch.full((3, M, r), 7.0)
    vllm_utils._dense_lora_shrink(x, weights, out, mapping, torch.tensor([False]), 0.5)
    torch.testing.assert_close(out, _reference_shrink(x, weights, mapping, 0.5))


@pytest.mark.parametrize("add_inputs", [True, False])
def test_dense_expand_matches_reference(add_inputs):
    g = torch.Generator().manual_seed(1)
    M, r = 4, 8
    sizes = [16, 8, 8]
    x = torch.randn(len(sizes), M, r, generator = g)
    weights = [torch.randn(1, 1, n, r, generator = g) for n in sizes]
    mapping = torch.tensor([-1, 0, 0, -1])
    y = torch.randn(M, 4 + sum(sizes), generator = g)
    expected = _reference_expand(x, weights, y, mapping, 4, add_inputs)
    vllm_utils._dense_lora_expand(x, weights, y, mapping, torch.tensor([False]), 4, add_inputs)
    torch.testing.assert_close(y, expected)


def test_no_lora_flag_leaves_outputs():
    x = torch.randn(3, 16)
    w = [torch.randn(1, 1, 4, 16)]
    out = torch.full((1, 3, 4), 3.0)
    vllm_utils._dense_lora_shrink(x, w, out, torch.tensor([0, 0, 0]), torch.tensor([True]), 1.0)
    assert torch.equal(out, torch.full((1, 3, 4), 3.0))
    y = torch.zeros(3, 8)
    vllm_utils._dense_lora_expand(torch.randn(1, 3, 4), [torch.randn(1, 1, 8, 4)], y, torch.tensor([0, 0, 0]), torch.tensor([True]), 0, True)
    assert torch.equal(y, torch.zeros(3, 8))


def test_gate(monkeypatch):
    w1 = [torch.zeros(1, 1, 4, 16, dtype = torch.float16)]
    w2 = [torch.zeros(2, 1, 4, 16, dtype = torch.float16)]
    cpu = torch.zeros(2, 16, dtype = torch.float16)
    monkeypatch.setenv("UNSLOTH_VLLM_DENSE_LORA", "1")
    assert not vllm_utils._dense_lora_enabled(cpu, w1)
    if torch.cuda.is_available():
        x = cpu.cuda()
        assert vllm_utils._dense_lora_enabled(x, [w.cuda() for w in w1])
        assert not vllm_utils._dense_lora_enabled(x, [w.cuda() for w in w2])
        monkeypatch.setenv("UNSLOTH_VLLM_DENSE_LORA", "0")
        assert not vllm_utils._dense_lora_enabled(x, [w.cuda() for w in w1])


def test_patch_installs_ops_with_vllm_signature():
    pytest.importorskip("vllm")
    try:
        from vllm.lora.ops.triton_ops import lora_shrink_op  # noqa: F401
        import vllm.lora.punica_wrapper.punica_gpu as punica_gpu
    except Exception:
        pytest.skip(reason = "vLLM build without the LoRA Triton ops (CPU / non-CUDA wheel)")
    import inspect
    from vllm.lora.ops.triton_ops import lora_expand_op
    shrink_args = tuple(inspect.signature(lora_shrink_op._lora_shrink).parameters)
    if (shrink_args not in (vllm_utils._DENSE_LORA_SHRINK_ARGS, vllm_utils._DENSE_LORA_SHRINK_ARGS + ("split_k_reduction",))
            or tuple(inspect.signature(lora_expand_op._lora_expand).parameters) != vllm_utils._DENSE_LORA_EXPAND_ARGS):
        pytest.skip(reason = "installed vLLM has another LoRA op signature, so the patch is intentionally not installed")
    vllm_utils.patch_vllm_dense_single_lora()
    vllm_utils.patch_vllm_dense_single_lora()  # idempotent
    assert punica_gpu._unsloth_dense_lora
    assert punica_gpu.lora_shrink is torch.ops.vllm.unsloth_lora_shrink
    assert punica_gpu.lora_expand is torch.ops.vllm.unsloth_lora_expand


def test_dense_expand_float32_output_half_weights():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(1, 3, 8, generator = g)
    w = [torch.randn(1, 1, 16, 8, generator = g).half()]
    y = torch.randn(3, 16, generator = g)
    mapping = torch.tensor([0, -1, 0])
    expected = _reference_expand(x.half().float(), [w[0].float()], y, mapping, 0, True)
    vllm_utils._dense_lora_expand(x, w, y, mapping, torch.tensor([False]), 0, True)
    assert y.dtype == torch.float32
    torch.testing.assert_close(y, expected, atol = 2e-2, rtol = 2e-2)


def _install_with_fake_vllm(monkeypatch, split_k, active_type = "torch.Tensor"):
    import sys, types
    calls, ops = [], {}
    names = vllm_utils._DENSE_LORA_SHRINK_ARGS + (("split_k_reduction",) if split_k else ())
    names = tuple(f"num_active_loras: {active_type}" if n == "num_active_loras" else n for n in names)
    src = "def _lora_shrink(" + ", ".join(names) + "):\n    calls.append(('shrink', locals()))\n"
    ns = {"calls": calls, "torch": torch}
    exec(src, ns)
    def _lora_expand(inputs, lora_b_weights, output_tensor, token_lora_mapping, token_indices_sorted_by_lora_ids,
                     num_tokens_per_lora, lora_token_start_loc, lora_ids, no_lora_flag_cpu, num_active_loras: torch.Tensor,
                     offset_start = 0, add_inputs = False):
        calls.append(("expand", None))
    def direct_register_custom_op(op_name, op_func, mutates_args, fake_impl):
        torch.library.infer_schema(op_func, mutates_args = mutates_args)
        ops[op_name] = op_func
    punica_gpu = types.ModuleType("vllm.lora.punica_wrapper.punica_gpu")
    triton_ops = types.ModuleType("vllm.lora.ops.triton_ops")
    triton_ops.lora_shrink_op = types.SimpleNamespace(_lora_shrink = ns["_lora_shrink"])
    triton_ops.lora_expand_op = types.SimpleNamespace(_lora_expand = _lora_expand)
    torch_utils = types.ModuleType("vllm.utils.torch_utils")
    torch_utils.direct_register_custom_op = direct_register_custom_op
    vllm = types.ModuleType("vllm")
    vllm.envs = types.SimpleNamespace(VLLM_BATCH_INVARIANT = False)
    for name, mod in {
        "vllm": vllm, "vllm.lora": types.ModuleType("vllm.lora"),
        "vllm.lora.punica_wrapper": types.ModuleType("vllm.lora.punica_wrapper"),
        "vllm.lora.punica_wrapper.punica_gpu": punica_gpu, "vllm.lora.ops": types.ModuleType("vllm.lora.ops"),
        "vllm.lora.ops.triton_ops": triton_ops, "vllm.utils": types.ModuleType("vllm.utils"),
        "vllm.utils.torch_utils": torch_utils,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    vllm_utils.patch_vllm_dense_single_lora()
    return calls, ops


@pytest.mark.parametrize("split_k", [False, True])
def test_shrink_op_matches_each_vllm_signature(monkeypatch, split_k):
    calls, ops = _install_with_fake_vllm(monkeypatch, split_k)
    assert set(ops) == {"unsloth_lora_shrink", "unsloth_lora_expand"}
    shrink = ops["unsloth_lora_shrink"]
    x = torch.randn(2, 16, dtype = torch.float16)
    w = [torch.randn(1, 1, 4, 16, dtype = torch.float16)]
    meta = [torch.tensor([0, 0])] * 6 + [torch.tensor([False]), torch.tensor([1])]
    out = torch.zeros(1, 2, 4)
    monkeypatch.setattr(vllm_utils, "_dense_lora_enabled", lambda *a: True)
    shrink(x, w, out, *meta[:1], *meta[1:5], *meta[6:], 1.0)
    assert calls == []
    if split_k:
        shrink(x, w, out, *meta[:1], *meta[1:5], *meta[6:], 1.0, split_k_reduction = "kernel")
        assert calls[-1][0] == "shrink" and calls[-1][1]["split_k_reduction"] == "kernel"


def test_overflow_on_row_without_lora_stays_zero():
    mapping, flag = torch.tensor([-1, 0]), torch.tensor([False])
    x = torch.full((2, 64), 100.0, dtype = torch.float16)
    out = torch.zeros(1, 2, 4)
    vllm_utils._dense_lora_shrink(x, [torch.full((1, 1, 4, 64), 100.0, dtype = torch.float16)], out, mapping, flag, 1.0)
    assert torch.equal(out[0, 0], torch.zeros(4))
    out[0, 0] = float("nan")
    y = torch.zeros(2, 8, dtype = torch.float16)
    vllm_utils._dense_lora_expand(out, [torch.ones(1, 1, 8, 4, dtype = torch.float16)], y, mapping, flag, 0, True)
    assert torch.equal(y[0], torch.zeros(8, dtype = torch.float16))


def test_int_num_active_loras_keeps_vllm_ops(monkeypatch):
    _, ops = _install_with_fake_vllm(monkeypatch, False, active_type = "int")
    assert ops == {}


def test_shrink_keeps_fp32_range_for_fp16_products():
    x = torch.full((1, 64), 100.0, dtype = torch.float16)
    out = torch.zeros(1, 1, 4)
    vllm_utils._dense_lora_shrink(x, [torch.full((1, 1, 4, 64), 100.0, dtype = torch.float16)], out, torch.tensor([0]), torch.tensor([False]), 0.01)
    assert torch.equal(out[0, 0], torch.full((4,), 6400.0))


def test_out_of_memory_keeps_fp32_output_matmul(monkeypatch):
    """An OOM inside the out_dtype matmul propagates, and later calls still use it (no process-wide fallback)."""
    calls = []

    class _Cuda(torch.Tensor):
        is_cuda = True

    def mm(a, b, **kwargs):
        calls.append(kwargs)
        if kwargs: raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
        return a.float() @ b.float()

    monkeypatch.setattr(vllm_utils, "_DENSE_LORA_MM_FP32", [True])
    monkeypatch.setattr(vllm_utils.torch, "mm", mm)
    a = torch.ones(2, 4, dtype = torch.float16).as_subclass(_Cuda)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        vllm_utils._dense_lora_mm_fp32(a, torch.ones(4, 3, dtype = torch.float16))
    assert calls == [{"out_dtype": torch.float32}]
    assert vllm_utils._DENSE_LORA_MM_FP32 == [True]
