"""The eager GGUF decode launches through the cached Triton launcher (host time per decode), with the same arguments
as the plain launch, and UNSLOTH_GGUF_FAST_LAUNCH=0 keeps Triton's own path."""
import pytest
import torch

ops = pytest.importorskip("unsloth_zoo.gguf_kernels.ops")
if ops._tk is None:
    pytest.skip("needs Triton", allow_module_level = True)
from unsloth_zoo.gguf_kernels.formats import GGMLType as T, ggml_packed_bytes


def _capture(monkeypatch, fast):
    calls = []
    monkeypatch.setattr(ops, "_GGUF_FAST_LAUNCH", fast)
    monkeypatch.setattr(ops, "_fast_launch", lambda *a, **k: calls.append(("fast", a, k)))

    class _Kernel:
        def __getitem__(self, grid):
            return lambda *a, **k: calls.append(("full", (grid,) + a, k))

    monkeypatch.setattr(ops._tk, "dequantize_kernel", _Kernel())
    monkeypatch.setattr(ops, "_table", lambda device: torch.zeros(4, dtype = torch.int8))
    monkeypatch.setattr(torch.cuda, "device", lambda d: __import__("contextlib").nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return calls


@pytest.mark.parametrize("fast", [True, False])
def test_decode_launch_route(monkeypatch, fast):
    calls = _capture(monkeypatch, fast)
    packed = torch.zeros(ggml_packed_bytes(T.Q4_K, (8, 256)), dtype = torch.uint8)
    out = ops._dequant_triton(packed, int(T.Q4_K), (8, 256), torch.float16)
    assert out.shape == (8, 256) and len(calls) == 1
    kind, args, kwargs = calls[0]
    assert kind == ("fast" if fast else "full")
    if fast:
        kernel, grid, rt, constexprs, device, outs = args
        assert rt[0] is packed and rt[1] is out and outs == (out,)
        assert kwargs == dict(num_warps = 4, enable_fp_fusion = False)
        assert list(constexprs) == ["TYPE", "QK", "BS", "BLOCK_R", "NB", "SPLIT"]


def test_constexprs_follow_the_runtime_arguments():
    # triton_fast_launch caches a plan only when the constexprs are the signature's tail, in order: a reordered
    # kernel signature would silently fall back to the slow launch.
    import inspect
    fn = getattr(ops._tk.dequantize_kernel, "fn", None)
    names = list(inspect.signature(fn).parameters) if fn is not None else list(ops._tk.dequantize_kernel.arg_names)
    assert names[6:] == ["TYPE", "QK", "BS", "BLOCK_R", "NB", "SPLIT"]
