from importlib.util import find_spec

import pytest


@pytest.fixture(scope="module")
def backend():
    if any(find_spec(name) is None for name in ("torch", "torch_npu", "unsloth_pto_rmsnorm")):
        pytest.skip("requires torch-npu and the installed optional RMSNorm package")
    import torch
    import torch_npu

    if not torch_npu.npu.is_available() or torch_npu.npu.get_device_name() != "Ascend910_9362":
        pytest.skip("requires Ascend910_9362")
    from unsloth_pto_rmsnorm import rms_norm

    return torch, rms_norm


def reference(x, weight):
    fp = x.float()
    return (fp * (fp.square().mean(-1, keepdim=True) + 1e-6).rsqrt()).to(x.dtype) * weight


@pytest.mark.parametrize("rows", [1, 4, 128, 257])
def test_qwen3_rmsnorm(backend, rows):
    torch, rms_norm = backend
    generator = torch.Generator().manual_seed(3407)
    with torch.inference_mode():
        weight = torch.randn(2048, dtype=torch.bfloat16, generator=generator).npu()
        x = torch.randn(1, rows, 2048, dtype=torch.bfloat16, generator=generator).npu()
        y = rms_norm(x, weight, 1e-6)
        assert y is not None
        assert y.data_ptr() != x.data_ptr()
        torch.testing.assert_close(y, reference(x, weight), rtol=0.008, atol=1e-5)


@pytest.mark.parametrize(
    "shape",
    [(1, 1, 2048), (1, 2, 2048), (1, 3, 2048), (2, 1, 2048), (3, 1, 2048), (1, 4, 2048)],
)
def test_qwen3_mixed_magnitudes(backend, shape):
    torch, rms_norm = backend
    with torch.inference_mode():
        # A single outlier places a normalized value near a BF16 midpoint.
        values = ((torch.arange(2048) % 256 + 1) / 128).view(1, 1, -1)
        values[..., 0] = 840
        x = values.expand(shape).contiguous().bfloat16().npu()
        weight = torch.ones(2048, dtype=x.dtype, device=x.device)
        result = rms_norm(x, weight, 1e-6)
        assert result is not None
        torch.testing.assert_close(result, reference(x, weight), rtol=0, atol=0)


def test_unsupported_inputs(backend):
    torch, rms_norm = backend
    x = torch.zeros((1, 4, 2048), dtype=torch.bfloat16, device="npu")
    weight = torch.ones(2048, dtype=x.dtype, device=x.device)
    with torch.no_grad():
        assert rms_norm(x[..., :1024], weight, 1e-6) is None
        assert rms_norm(x.float(), weight, 1e-6) is None
        assert rms_norm(x, weight, 0.0) is None
        assert rms_norm(x, weight.requires_grad_(), 1e-6) is None
    with torch.enable_grad():
        assert rms_norm(x, weight.detach(), 1e-6) is None


def test_cross_stream_input_lifetime(backend):
    torch, rms_norm = backend
    shape = (1, 257, 2048)
    with torch.inference_mode():
        x = torch.full(shape, 3.0, dtype=torch.bfloat16, device="npu")
        weight = torch.full((2048,), 2.0, dtype=x.dtype, device=x.device)
        expected = reference(x, weight)
        producer = torch.npu.current_stream()
        consumer = torch.npu.Stream()
        consumer.wait_stream(producer)
        with torch.npu.stream(consumer):
            y = rms_norm(x, weight, 1e-6)
        assert y is not None
        del x, weight
        # Reuse allocations on the producer while the consumer may still be reading.
        for _ in range(4):
            torch.full(shape, -1.0, dtype=torch.bfloat16, device="npu")
            torch.zeros(2048, dtype=torch.bfloat16, device="npu")
        producer.wait_stream(consumer)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)


@pytest.mark.parametrize("index", range(2))
def test_forward_ad_falls_back(backend, index):
    torch, op = backend
    ad = torch.autograd.forward_ad
    with torch.no_grad(), ad.dual_level():
        x = torch.ones((1, 4, 2048), device="npu", dtype=torch.bfloat16)
        args = [x, torch.ones_like(x[0, 0])]
        args[index] = ad.make_dual(args[index], torch.ones_like(args[index]))
        assert ad.unpack_dual(args[index]).tangent is not None
        assert torch.ops.unsloth_pto_rmsnorm.forward(*args, 1e-6) is None
        assert op(*args, 1e-6) is None
