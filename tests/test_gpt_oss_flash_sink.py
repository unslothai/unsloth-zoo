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

import inspect
import types

import pytest
import torch


def _fs():
    from unsloth_zoo.flex_attention import flash_sink

    return flash_sink


def _cuda_sm8x():
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability()[0] >= 8
    )


def _VARLEN_OK():
    return _fs()._VARLEN_LSE_PACKED


def test_padding_layout_cpu():
    fs = _fs()
    ones = torch.ones(2, 8, dtype = torch.long)
    assert fs._padding_layout(ones, 8) is None
    left = ones.clone(); left[0, :3] = 0
    keep, cu, max_len = fs._padding_layout(left, 8)
    assert cu.tolist() == [0, 5, 13] and max_len == 8
    assert keep.tolist() == [3, 4, 5, 6, 7] + list(range(8, 16))
    right = ones.clone(); right[1, 6:] = 0
    keep, cu, max_len = fs._padding_layout(right, 8)
    assert cu.tolist() == [0, 8, 14] and keep.tolist() == list(range(14))
    hole = ones.clone(); hole[0, 3] = 0
    assert fs._padding_layout(hole, 8) is False
    empty = ones.clone(); empty[1] = 0
    assert fs._padding_layout(empty, 8) is False
    # in-place edits must not hit the cache
    ones[0, :2] = 0
    assert fs._padding_layout(ones, 8) is not None


def test_not_engaged_off_cuda_or_when_disabled(monkeypatch):
    fs = _fs()
    q = torch.randn(1, 4, 16, 64, dtype = torch.bfloat16)
    assert fs.flash_sink_attention_available(q, 64) is False
    monkeypatch.setenv("UNSLOTH_FLASH_SINK_ATTENTION", "0")
    assert fs.flash_sink_attention_available(q, 64) is False


def test_padded_batch_stays_on_flex_without_packed_varlen_lse(monkeypatch):
    fs = _fs()
    monkeypatch.setattr(fs, "_VARLEN_LSE_PACKED", False)
    monkeypatch.setattr(fs, "flash_sink_attention_available", lambda *a, **k: True)
    attn = types.SimpleNamespace(sinks = torch.zeros(4), scaling = 0.125, sliding_window = None)
    q = torch.randn(2, 4, 8, 64, dtype = torch.bfloat16)
    mask = torch.ones(2, 8, dtype = torch.long)
    mask[0, :3] = 0
    before = fs.FLASH_SINK_STATS["fallback"]
    assert fs.flash_attention_with_sink_or_none(attn, q, q, q, mask) is None
    assert fs.FLASH_SINK_STATS["fallback"] == before + 1


def test_counters_do_not_recompile(monkeypatch):
    fs = _fs()
    from torch._dynamo.utils import counters

    monkeypatch.setattr(fs, "flash_sink_attention_available", lambda *a, **k: True)
    monkeypatch.setattr(fs, "flash_attention_with_sink", lambda q, k, v, sinks, **kw: q * 2)
    attn = types.SimpleNamespace(sinks = torch.zeros(4), scaling = 0.125, sliding_window = None)
    torch._dynamo.reset()
    counters.clear()
    f = torch.compile(lambda q: fs.flash_attention_with_sink_or_none(attn, q, q, q, None), backend = "eager")
    q = torch.randn(1, 4, 8, 16)
    for _ in range(4):
        f(q)
    assert counters["stats"]["unique_graphs"] == 1

def test_auto_policy_by_capability(monkeypatch):
    fs = _fs()
    monkeypatch.setattr(fs, "_HAS_WINDOW", True)
    monkeypatch.delenv("UNSLOTH_FLASH_SINK_ATTENTION", raising = False)
    fake = types.SimpleNamespace(is_cuda = True, dtype = torch.bfloat16, device = "cuda")
    for cap, layers in (((8, 0), True), ((8, 9), "full"), ((12, 0), "full"), ((8, 6), False), ((9, 0), False), ((10, 0), False), ((7, 5), False)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None, cap = cap: cap)
        assert fs._auto_policy("cuda") == layers
        assert fs.flash_sink_attention_available(fake, 64) is (layers is not False)
    monkeypatch.setenv("UNSLOTH_FLASH_SINK_ATTENTION", "1")
    assert fs.flash_sink_attention_available(fake, 64) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (9, 0))
    assert fs.flash_sink_attention_available(fake, 64) is True


def _fresh_flash_sink():
    # A separate copy: the build gates are read once at import.
    import importlib.util, os, sys
    import unsloth_zoo.flex_attention as FA

    name = "unsloth_zoo.flex_attention._flash_sink_probe"
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(FA.__file__), "flash_sink.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def _fake_cuda_query():
    return types.SimpleNamespace(is_cuda = True, dtype = torch.bfloat16, device = torch.device("cuda:0"))


def test_gate_needs_a_flash_attention_build(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FLASH_SINK_ATTENTION", raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 9))
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: True)
    fs = _fresh_flash_sink()
    monkeypatch.setattr(fs, "_HAS_WINDOW", True)
    assert fs.flash_sink_attention_available(_fake_cuda_query(), 64) is True
    # CUDA wheels built without FlashAttention (MSVC): the native op throws, so stay on flex.
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: False)
    fs = _fresh_flash_sink()
    monkeypatch.setattr(fs, "_HAS_WINDOW", True)
    assert fs.flash_sink_attention_available(_fake_cuda_query(), 64) is False
    monkeypatch.setenv("UNSLOTH_FLASH_SINK_ATTENTION", "1")
    assert fs.flash_sink_attention_available(_fake_cuda_query(), 64) is False


def test_gate_rejects_rocm_version_tag_without_hip(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: True)
    monkeypatch.setattr(torch, "__version__", "2.14.0+rocm7.14.0")
    fs = _fresh_flash_sink()
    monkeypatch.setattr(fs, "_HAS_WINDOW", True)
    for mode, cap in (("auto", (12, 0)), ("auto", (8, 0)), ("1", (11, 5))):
        monkeypatch.setenv("UNSLOTH_FLASH_SINK_ATTENTION", mode)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None, cap = cap: cap)
        assert fs.flash_sink_attention_available(_fake_cuda_query(), 64) is False


def _padded_mask(length):
    mask = torch.ones(2, length, dtype = torch.long)
    mask[1, :3] = 0
    return mask


def _attn_stub():
    return types.SimpleNamespace(sinks = torch.zeros(4), scaling = 0.125, sliding_window = None, training = True)


def test_inference_mode_masks_do_not_break_training(monkeypatch):
    fs = _fs()
    monkeypatch.setattr(fs, "flash_sink_attention_available", lambda *a, **k: True)
    monkeypatch.setattr(fs, "flash_attention_with_sink", lambda q, k, v, sinks, **kw: q * 2)
    attn = _attn_stub()
    q = torch.randn(2, 4, 8, 64, requires_grad = True)
    # Mask created under inference_mode (no version counter), used with gradients.
    with torch.inference_mode():
        inference_mask = _padded_mask(8)
    before = fs.FLASH_SINK_STATS["varlen"]
    out = fs.flash_attention_with_sink_or_none(attn, q, q, q, inference_mask)
    assert out is not None and fs.FLASH_SINK_STATS["varlen"] == before + 1
    out.sum().backward()


def test_mask_seen_under_inference_mode_then_reused_with_gradients(monkeypatch):
    fs = _fs()
    monkeypatch.setattr(fs, "flash_sink_attention_available", lambda *a, **k: True)
    monkeypatch.setattr(fs, "flash_attention_with_sink", lambda q, k, v, sinks, **kw: q * 2)
    attn = _attn_stub()
    q = torch.randn(2, 4, 8, 64, requires_grad = True)
    mask = _padded_mask(8)
    with torch.inference_mode():
        fs.flash_attention_with_sink_or_none(attn, q.detach(), q.detach(), q.detach(), mask)
    fs.flash_attention_with_sink_or_none(attn, q, q, q, mask).sum().backward()
    assert q.grad is not None


def test_mask_cache_is_keyed_on_q_len():
    fs = _fs()
    mask = _padded_mask(8)
    assert fs._padding_layout(mask, 7) is False
    keep, cu, max_len = fs._padding_layout(mask, 8)
    assert cu.tolist() == [0, 8, 13] and max_len == 8
    assert fs._padding_layout(mask, 7) is False


@pytest.mark.parametrize("padded", [False, True])
def test_tensor_mask_compiled_backward_through_dispatcher(monkeypatch, padded):
    # An enclosing torch.compile keeps the flash route for tensor masks (layout read eagerly at one graph break).
    fs = _fs()
    from torch._dynamo.utils import counters

    monkeypatch.setattr(fs, "flash_sink_attention_available", lambda *a, **k: True)
    monkeypatch.setattr(fs, "flash_attention_with_sink", lambda q, k, v, sinks, **kw: q * 2)
    attn = _attn_stub()

    def step(q, mask):
        out = fs.flash_attention_with_sink_or_none(attn, q, q, q, mask)
        return out.float().square().mean()

    torch._dynamo.reset()
    counters.clear()
    compiled = torch.compile(step, backend = "aot_eager", dynamic = True)
    graphs = []
    for length in (16, 24, 32, 24):
        q = torch.randn(2, 4, length, 64, requires_grad = True)
        mask = _padded_mask(length) if padded else torch.ones(2, length, dtype = torch.long)
        compiled(q, mask).backward()
        q2 = q.detach().requires_grad_()
        step(q2, mask).backward()
        torch.testing.assert_close(q.grad, q2.grad)
        graphs.append(counters["stats"]["unique_graphs"])
    # dynamic shapes: no recompiles after the first length
    assert graphs[0] == graphs[-1], graphs


def test_gpt_oss_training_tries_flash_before_flex():
    from unsloth_zoo.temporary_patches import gpt_oss

    src = inspect.getsource(gpt_oss.patch_GptOssAttention)
    branch = src[src.index("if self.training:"):]
    assert branch.index("flash_attention_with_sink_or_none(") < branch.index("flex_attention_with_sink(")


class _Attn(torch.nn.Module):
    def __init__(self, heads, groups, window):
        super().__init__()
        self.sinks = torch.nn.Parameter(torch.randn(heads, device = "cuda"))
        self.scaling = 64 ** -0.5
        self.sliding_window = window
        self.num_key_value_groups = groups


def _reference(q, k, v, sinks, scale, window, valid):
    heads, seq = q.shape[1], q.shape[2]
    k = k.repeat_interleave(heads // k.shape[1], 1)
    v = v.repeat_interleave(heads // v.shape[1], 1)
    logits = (q @ k.transpose(-1, -2)) * scale
    i = torch.arange(seq, device = q.device)
    keep = i[:, None] >= i[None, :]
    if window:
        keep = keep & (i[:, None] - i[None, :] < window)
    keep = keep[None, None] & valid[:, None, None, :]
    logits = logits.masked_fill(~keep, float("-inf"))
    sink = sinks.view(1, -1, 1, 1).expand(q.shape[0], -1, seq, 1)
    p = torch.softmax(torch.cat([logits, sink], -1), -1)[..., :-1]
    return (p @ v).transpose(1, 2)


@pytest.mark.skipif(not _cuda_sm8x(), reason = "torch's flash kernel needs CUDA sm80+")
@pytest.mark.parametrize("window", [None, 48])
@pytest.mark.parametrize("pad", [None, "left", "right"])
def test_matches_fp64_reference(window, pad, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FLASH_SINK_ATTENTION", "1")
    fs = _fs()
    torch.manual_seed(0)
    bsz, heads, kv, seq = 3, 8, 2, 200
    attn = _Attn(heads, heads // kv, window)
    q = torch.randn(bsz, heads, seq, 64, device = "cuda") * 1.5
    k = torch.randn(bsz, kv, seq, 64, device = "cuda") * 1.5
    v = torch.randn(bsz, kv, seq, 64, device = "cuda")
    grad = torch.randn(bsz, seq, heads, 64, device = "cuda")
    mask = torch.ones(bsz, seq, dtype = torch.long, device = "cuda")
    if pad == "left":
        mask[1, :37] = 0; mask[2, :90] = 0
    elif pad == "right":
        mask[1, seq - 53:] = 0; mask[2, seq - 7:] = 0
    valid = mask.bool()
    leaves = [t.double().requires_grad_() for t in (q, k, v, attn.sinks.detach())]
    want = _reference(*leaves, attn.scaling, window, valid)
    (want * grad.double() * valid[:, :, None, None]).sum().backward()

    xs = [t.to(torch.bfloat16).requires_grad_() for t in (q, k, v)]
    before = dict(fs.FLASH_SINK_STATS)
    got = fs.flash_attention_with_sink_or_none(attn, *xs, mask if pad else None)
    if pad and not fs._VARLEN_LSE_PACKED:
        assert got is None
        return
    assert got is not None
    assert fs.FLASH_SINK_STATS["varlen" if pad else "dense"] == before["varlen" if pad else "dense"] + 1
    (got.float() * grad * valid[:, :, None, None]).sum().backward()

    def close(a, b, sel = None):
        a, b = a.float(), b.float()
        if sel is not None:
            a, b = a[sel], b[sel]
        err = (a - b).abs().max().item() / b.abs().max().item()
        assert err < 2e-2, err

    close(got, want, valid)
    close(xs[0].grad.transpose(1, 2), leaves[0].grad.transpose(1, 2), valid)
    close(xs[1].grad, leaves[1].grad)
    close(xs[2].grad, leaves[2].grad)
    close(attn.sinks.grad, leaves[3].grad)


@pytest.mark.skipif(not _cuda_sm8x() or not _VARLEN_OK(), reason = "torch's flash kernel needs CUDA sm80+, varlen needs torch 2.7+")
def test_padding_mask_on_another_device(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FLASH_SINK_ATTENTION", "1")
    fs = _fs()
    attn = _Attn(8, 4, None)
    q = torch.randn(2, 8, 64, 64, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    k = torch.randn(2, 2, 64, 64, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    v = torch.randn_like(k).requires_grad_()
    mask = torch.ones(2, 64, dtype = torch.long)
    mask[1, :20] = 0
    got = fs.flash_attention_with_sink_or_none(attn, q, k, v, mask)
    want = fs.flash_attention_with_sink_or_none(attn, q, k, v, mask.cuda())
    assert got is not None and got.device == q.device
    torch.testing.assert_close(got, want)
    got.float().sum().backward()


def _graph_check(packed):
    fs = _fs()
    heads, kv, d = 8, 2, 64
    sinks = torch.nn.Parameter(torch.randn(heads, device = "cuda"))
    if packed:
        q = torch.randn(96, heads, d, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
        k = torch.randn(96, kv, d, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
        cu = torch.tensor([0, 40, 96], dtype = torch.int32, device = "cuda")
        call = lambda q, k, v: fs.flash_attention_with_sink(q, k, v, sinks, scale = 0.125, cu_seqlens = cu, max_seqlen = 56)
    else:
        q = torch.randn(2, 48, heads, d, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
        k = torch.randn(2, 48, kv, d, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
        call = lambda q, k, v: fs.flash_attention_with_sink(q, k, v, sinks, scale = 0.125)
    v = torch.randn_like(k).requires_grad_()
    explained = torch._dynamo.explain(lambda q, k, v: call(q, k, v).float().sum())(q, k, v)
    assert explained.graph_count == 1 and explained.graph_break_count == 0, explained.break_reasons
    want = call(q, k, v)
    got = torch.compile(call, fullgraph = True)(q, k, v)
    torch.testing.assert_close(got.float(), want.float(), atol = 1e-2, rtol = 1e-2)


@pytest.mark.skipif(not _cuda_sm8x(), reason = "torch's flash kernel needs CUDA sm80+")
@pytest.mark.parametrize("packed", [False, True])
def test_one_graph_under_compile(packed):
    if packed and not _VARLEN_OK():
        pytest.skip("packed flash sink needs the torch 2.7+ varlen logsumexp layout")
    # fresh process: no prior compile or cache state
    import os, subprocess, sys

    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('t', {__file__!r}); "
        "t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t); "
        f"t._graph_check({packed})"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, env = dict(os.environ))
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]


@pytest.mark.skipif(not _cuda_sm8x() or not _VARLEN_OK(), reason = "torch's flash kernel needs CUDA sm80+, varlen needs torch 2.7+")
def test_cuda_graph_capture_keeps_mask_on_device(monkeypatch):
    # The packed layout is read on the host: a captured graph would replay a stale layout after the mask changes.
    monkeypatch.setenv("UNSLOTH_FLASH_SINK_ATTENTION", "1")
    fs = _fs()
    attn = _Attn(8, 4, None)
    q = torch.randn(2, 8, 64, 64, device = "cuda", dtype = torch.bfloat16)
    k = torch.randn(2, 2, 64, 64, device = "cuda", dtype = torch.bfloat16)
    mask = torch.ones(2, 64, dtype = torch.long, device = "cuda")
    mask[1, :20] = 0
    with torch.no_grad():
        assert fs.flash_attention_with_sink_or_none(attn, q, k, k, mask) is not None
        graph = torch.cuda.CUDAGraph()
        results = []
        with torch.cuda.graph(graph):
            results.append(fs.flash_attention_with_sink_or_none(attn, q, k, k, mask))
            results.append(fs.flash_attention_with_sink_or_none(attn, q, k, k, None))
    assert results[0] is None and results[1] is not None


def _compiled_dispatch_check():
    fs = _fs()
    from torch._dynamo.utils import counters

    for padded in (False, True):
        if padded and not fs._VARLEN_LSE_PACKED:
            continue
        torch.manual_seed(0)
        attn = _Attn(8, 4, None)
        torch._dynamo.reset()
        counters.clear()
        step = lambda q, k, v, mask: fs.flash_attention_with_sink_or_none(attn, q, k, v, mask).float().square().mean()
        # No mask: one fullgraph graph. Padding mask: the layout is read eagerly at one graph break.
        compiled = torch.compile(step, fullgraph = not padded, dynamic = True)
        with torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CPU]) as prof:
            for seq in (48, 80, 112):
                q = torch.randn(2, 8, seq, 64, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
                k = torch.randn(2, 2, seq, 64, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
                v = torch.randn_like(k).requires_grad_()
                mask = None
                if padded:
                    mask = torch.ones(2, seq, dtype = torch.long, device = "cuda")
                    mask[1, :seq // 3] = 0
                compiled(q, k, v, mask).backward()
                got = [t.grad.clone() for t in (q, k, v)] + [attn.sinks.grad.clone()]
                for t in (q, k, v, attn.sinks):
                    t.grad = None
                step(q, k, v, mask).backward()
                want = [t.grad for t in (q, k, v)] + [attn.sinks.grad]
                attn.sinks.grad = None
                for a, b in zip(got, want):
                    torch.testing.assert_close(a.float(), b.float(), atol = 2e-2, rtol = 2e-2)
        ops = {e.key: e.count for e in prof.key_averages() if "flash_attention" in e.key}
        print("compiled dispatch padded=%s:" % padded, dict(counters["stats"]), dict(counters["graph_break"]), ops)
        assert ops.get("aten::_flash_attention_backward", 0) >= 3, ops
        if padded:
            assert all("disable" in reason for reason in counters["graph_break"]), dict(counters["graph_break"])
        else:
            assert sum(counters["graph_break"].values()) == 0, dict(counters["graph_break"])


@pytest.mark.skipif(not _cuda_sm8x(), reason = "torch's flash kernel needs CUDA sm80+")
def test_compiled_backward_through_dispatcher():
    import os, subprocess, sys

    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('t', {__file__!r}); "
        "t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t); "
        "t._compiled_dispatch_check()"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, env = dict(os.environ))
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
