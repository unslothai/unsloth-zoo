"""Run with the optional wheel installed on a free Ascend910_9362."""
from importlib.util import find_spec

import pytest


@pytest.fixture(scope="module")
def backend():
    if any(find_spec(name) is None for name in ("torch", "torch_npu", "unsloth_pto_rope")):
        pytest.skip("requires torch-npu and the installed optional RoPE package")
    import torch
    import torch_npu

    if not torch_npu.npu.is_available() or torch_npu.npu.get_device_name() != "Ascend910_9362":
        pytest.skip("requires Ascend910_9362")
    from unsloth_pto_rope import try_rope

    return torch, try_rope


def inputs(torch, batch, heads, kv_heads, width, shared=False, seed=3407):
    generator = torch.Generator().manual_seed(seed)

    def tensor(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, generator=generator).npu()

    angles = tensor(1 if shared else batch, 1, width)
    return tensor(batch, heads, 1, width), tensor(batch, kv_heads, 1, width), angles.cos(), angles.sin()


def reference(torch, x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return x * cos[:, None] + rotated * sin[:, None]


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "heads,kv_heads,width",
    [(16, 8, 128), (32, 8, 128), (12, 2, 128), (14, 2, 64), (9, 3, 64), (15, 5, 64)],
)
@pytest.mark.parametrize("shared", [True, False])
def test_bf16_products_round_before_add(backend, batch, heads, kv_heads, width, shared):
    torch, try_rope = backend
    with torch.inference_mode():
        values = inputs(torch, batch, heads, kv_heads, width, shared)
        saved = [x.clone() for x in values]
        answer = try_rope(*values)
        assert answer is not None and len(answer) == 2
        for result, x in zip(answer, values[:2]):
            assert result.shape == x.shape and result.dtype == x.dtype
            assert result.data_ptr() not in {t.data_ptr() for t in values}
            assert torch.equal(result, reference(torch, x, *values[2:]))
        assert all(torch.equal(x, y) for x, y in zip(values, saved))


def test_distinguishes_bf16_products_from_single_rounding(backend):
    torch, try_rope = backend
    with torch.inference_mode():
        q, k, cos, sin = inputs(torch, 1, 16, 8, 128)
        for x in (q, k):
            x[..., :64].fill_(1.0625)
            x[..., 64:].fill_(0.0625)
        cos.fill_(0.80859375)
        sin.fill_(0.53125)
        for out, x in zip(try_rope(q, k, cos, sin), (q, k)):
            expected = reference(torch, x, cos, sin)
            # Rounding only once would give 0.82421875 in this half.
            assert (expected[..., :64] == 0.828125).all().item()
            assert torch.equal(out, expected)


def test_unsupported_calls(backend):
    torch, try_rope = backend
    q, k, cos, sin = inputs(torch, 4, 16, 8, 128)
    with torch.enable_grad():
        assert try_rope(q, k, cos, sin) is None
    with torch.inference_mode():
        for args in [
            (q.cpu(), k, cos, sin),
            (q, k, cos, sin.cpu()),
            (q, k.float(), cos, sin),
            (q[:, :, 0], k, cos, sin),
            (q.repeat(1, 1, 2, 1), k, cos, sin),
            (q.transpose(0, 1), k, cos, sin),
            (q[1:], k[1:], cos[1:], sin[1:]),
            (q, k, cos[:2], sin[:2]),
            (q, k, cos, sin[:, :, :64]),
            inputs(torch, 1, 16, 8, 96),
            inputs(torch, 5, 16, 8, 128),
            inputs(torch, 1, 16, 3, 128),
        ]:
            assert try_rope(*args) is None


def test_consumer_stream_owns_inputs(backend):
    torch, try_rope = backend
    caller = torch.npu.current_stream()
    consumer = torch.npu.Stream()
    with torch.inference_mode():
        for seed in range(12):
            tensors = inputs(torch, 4, 32, 8, 128, seed=seed)
            expected = tuple(reference(torch, x, *tensors[2:]) for x in tensors[:2])
            shapes = [x.shape for x in tensors]
            consumer.wait_stream(caller)
            with torch.npu.stream(consumer):
                result = try_rope(*tensors)
            del tensors
            for _ in range(10):
                for shape in shapes:
                    torch.full(shape, 91.0, dtype=torch.bfloat16, device="npu")
            caller.wait_stream(consumer)
            assert all(torch.equal(a, b) for a, b in zip(expected, result))


@pytest.mark.parametrize("index", range(4))
def test_forward_ad_falls_back(backend, index):
    torch, op = backend
    ad = torch.autograd.forward_ad
    with torch.no_grad(), ad.dual_level():
        args = list(inputs(torch, 4, 16, 8, 128))
        args[index] = ad.make_dual(args[index], torch.ones_like(args[index]))
        assert ad.unpack_dual(args[index]).tangent is not None
        assert torch.ops.unsloth_pto_rope.forward(*args) == []
        assert op(*args) is None
