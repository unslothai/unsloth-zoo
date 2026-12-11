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

"""TRL 1.17 ChunkedLogProbFunction contract (support_ids / score_ids, six outputs) and the older five-output one."""

import pytest
import torch

pytest.importorskip("trl")


def _install(monkeypatch, kernel):
    from trl.trainer import utils as trl_utils
    from unsloth_zoo.cpu import ops
    monkeypatch.setattr(trl_utils, "_ChunkedLogProbFunction", kernel, raising = False)
    assert ops.patch_trl_fused_lm_head() is True
    return trl_utils._ChunkedLogProbFunction


def _inputs():
    torch.manual_seed(0)
    hidden = torch.randn(6, 16, requires_grad = True)
    weight = torch.randn(50, 16, requires_grad = True)
    return hidden, weight, torch.randint(0, 50, (6,))


class _Kernel117(torch.autograd.Function):
    calls = []

    @staticmethod
    def forward(ctx, hidden, weight, bias, targets, temperature, chunk_size, final_logit_softcapping = None,
                logit_scale = 1.0, outputs = (), support_ids = None, score_ids = None):
        _Kernel117.calls.append(score_ids is not None or support_ids is not None)
        z = hidden.new_zeros(hidden.shape[0])
        return z, None, None, None, None, z

    @staticmethod
    def backward(ctx, *grads):
        return (None,) * 11


class _Kernel115(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, targets, temperature, chunk_size, final_logit_softcapping = None,
                logit_scale = 1.0, outputs = ()):
        raise AssertionError("the CPU call must not reach the Triton kernel")

    @staticmethod
    def backward(ctx, *grads):
        return (None,) * 9


def test_trl_117_call_on_cpu_takes_the_torch_path_with_six_outputs(monkeypatch):
    _Kernel117.calls.clear()
    dispatch = _install(monkeypatch, _Kernel117)
    hidden, weight, targets = _inputs()
    from unsloth_zoo.cpu.ops import cpu_chunked_log_probs
    out = dispatch.apply(hidden, weight, None, targets, 1.0, 4096, None, 1.0, ("log_probs", "entropy"), None, None)
    assert len(out) == 6 and out[5] is None and _Kernel117.calls == []
    ref = cpu_chunked_log_probs(hidden, weight, None, targets, 1.0, 4096, None, 1.0, ("log_probs", "entropy"))
    torch.testing.assert_close(out[0], ref[0])
    torch.testing.assert_close(out[1], ref[1])
    out[0].sum().backward()
    assert weight.grad is not None and torch.count_nonzero(weight.grad) > 0


def test_trl_117_kept_set_call_stays_on_trl_kernel(monkeypatch):
    _Kernel117.calls.clear()
    dispatch = _install(monkeypatch, _Kernel117)
    hidden, weight, targets = _inputs()
    score_ids = torch.full((6, 2), -1, dtype = torch.long)
    out = dispatch.apply(hidden, weight, None, targets, 1.0, 4096, None, 1.0, ("log_probs",), None, score_ids)
    assert len(out) == 6 and _Kernel117.calls == [True]
    dispatch.apply(hidden, weight, None, targets, 1.0, 4096, None, 1.0, ("log_probs",), score_ids, None)
    assert _Kernel117.calls == [True, True]


def test_trl_1x_five_output_contract_unchanged(monkeypatch):
    dispatch = _install(monkeypatch, _Kernel115)
    hidden, weight, targets = _inputs()
    out = dispatch.apply(hidden, weight, None, targets, 1.0, 4096, None, 1.0, ("log_probs",))
    assert len(out) == 5 and out[0].shape == (6,)


def test_unknown_future_contract_falls_back_to_trl_kernel(monkeypatch):
    class _KernelNext(torch.autograd.Function):
        seen = []

        @staticmethod
        def forward(ctx, hidden, weight, bias, targets, temperature, chunk_size, final_logit_softcapping = None,
                    logit_scale = 1.0, outputs = (), support_ids = None, score_ids = None, new_arg = None):
            _KernelNext.seen.append(new_arg)
            return (hidden.new_zeros(hidden.shape[0]),) * 7

        @staticmethod
        def backward(ctx, *grads):
            return (None,) * 12

    dispatch = _install(monkeypatch, _KernelNext)
    hidden, weight, targets = _inputs()
    out = dispatch.apply(hidden, weight, None, targets, 1.0, 4096, None, 1.0, (), None, None, None)
    assert len(out) == 7 and _KernelNext.seen == [None]


def test_installed_trl_fused_head_runs_on_cpu(monkeypatch):
    trl_utils = pytest.importorskip("trl.trainer.utils")
    if not hasattr(trl_utils, "add_fused_lm_head"):
        pytest.skip("TRL without the fused LM head")
    from transformers import LlamaConfig, LlamaForCausalLM
    from unsloth_zoo.cpu import ops
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
                         num_attention_heads = 2, num_key_value_heads = 1)
    model = LlamaForCausalLM(config)
    trl_utils.add_fused_lm_head(model, outputs = ("log_probs", "entropy"))
    ids = torch.randint(0, 64, (2, 8))
    labels = ids.clone()
    labels[0, :3] = -100
    try:
        reference = float(model(input_ids = ids, labels = labels, fused_lm_head = True).loss)
    except Exception:
        reference = None  # TRL before 1.17 has no CPU path of its own.
    monkeypatch.setattr(trl_utils, "_ChunkedLogProbFunction", trl_utils._ChunkedLogProbFunction)
    assert ops.patch_trl_fused_lm_head() is True
    out = model(input_ids = ids, labels = labels, fused_lm_head = True)
    out.loss.backward()
    assert torch.isfinite(out.loss)
    if reference is not None:
        assert abs(float(out.loss) - reference) < 1e-5


class _KernelVocab(torch.autograd.Function):
    """The newer TRL kernel: a trailing vocab_size (None for ordinary heads) after score_ids."""
    seen = []

    @staticmethod
    def forward(ctx, hidden, weight, bias, targets, temperature, chunk_size, final_logit_softcapping = None,
                logit_scale = 1.0, outputs = (), support_ids = None, score_ids = None, vocab_size = None):
        _KernelVocab.seen.append(vocab_size)
        z = hidden.new_zeros(hidden.shape[0])
        return z, None, None, None, None, z

    @staticmethod
    def backward(ctx, *grads):
        return (None,) * 12


def _sliced_oracle(hidden, weight, bias, targets, limit):
    logits = hidden @ weight[:limit].t()
    if bias is not None:
        logits = logits + bias[:limit]
    return logits.float().log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)


def test_vocab_size_none_on_cpu_keeps_the_torch_path(monkeypatch):
    _KernelVocab.seen.clear()
    dispatch = _install(monkeypatch, _KernelVocab)
    hidden, weight, targets = _inputs()
    from unsloth_zoo.cpu.ops import cpu_chunked_log_probs
    out = dispatch.apply(hidden, weight, None, targets, 1.0, 4096, None, 1.0, ("log_probs",), None, None, None)
    assert len(out) == 6 and out[5] is None and _KernelVocab.seen == []
    ref = cpu_chunked_log_probs(hidden, weight, None, targets, 1.0, 4096, None, 1.0, ("log_probs",))
    torch.testing.assert_close(out[0], ref[0])


@pytest.mark.parametrize("as_kwarg", [False, True])
def test_vocab_size_bound_on_cpu_stays_on_the_torch_path(monkeypatch, as_kwarg):
    _KernelVocab.seen.clear()
    dispatch = _install(monkeypatch, _KernelVocab)
    hidden, weight, targets = _inputs()
    targets = targets % 30
    args = (hidden, weight, None, targets, 1.0, 4096, None, 1.0, ("log_probs",), None, None)
    out = dispatch.apply(*args, vocab_size = 30) if as_kwarg else dispatch.apply(*args, 30)
    assert len(out) == 6 and _KernelVocab.seen == []
    torch.testing.assert_close(out[0], _sliced_oracle(hidden, weight, None, targets, 30), rtol = 1e-5, atol = 1e-5)
    # An id set still needs TRL's kernel, which then takes the bound too.
    dispatch.apply(*args[:9], torch.zeros(6, 2, dtype = torch.long), None, 30)
    assert _KernelVocab.seen == [30]


@pytest.mark.parametrize("with_bias", [False, True])
def test_vocab_size_bound_without_trl_kernel_is_applied_not_dropped(monkeypatch, with_bias):
    dispatch = _install(monkeypatch, None)
    hidden, weight, targets = _inputs()
    targets = targets % 30
    bias = torch.randn(50, requires_grad = True) if with_bias else None
    out = dispatch.apply(hidden, weight, bias, targets, 1.0, 4096, None, 1.0, ("log_probs",), None, None, 30)
    upstream = torch.randn(6)
    (out[0] * upstream).sum().backward()
    params = (hidden, weight) + ((bias,) if with_bias else ())
    got = [p.grad.clone() for p in params]
    for p in params:
        p.grad = None
    want = _sliced_oracle(hidden, weight, bias, targets, 30)
    (want * upstream).sum().backward()
    torch.testing.assert_close(out[0], want, rtol = 1e-5, atol = 1e-5)
    for g, p in zip(got, params):
        torch.testing.assert_close(g, p.grad, rtol = 1e-5, atol = 1e-5)
    assert not got[1][30:].any() and (not with_bias or not got[2][30:].any())


@pytest.mark.parametrize("unpadded", [None, 40])
def test_trl_fused_head_with_vocab_size_on_cpu(monkeypatch, unpadded):
    trl_utils = pytest.importorskip("trl.trainer.utils")
    kernel = getattr(trl_utils, "_ChunkedLogProbFunction", None)
    if kernel is None or getattr(kernel, "_unsloth_cpu_dispatch", False):
        kernel = getattr(kernel, "_kernel", None)
    import inspect
    if kernel is None or "vocab_size" not in inspect.signature(kernel.forward).parameters:
        pytest.skip(reason = "TRL kernel predates the vocab_size argument")
    from transformers import LlamaConfig, LlamaForCausalLM
    from unsloth_zoo.cpu import ops
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
                         num_attention_heads = 2, num_key_value_heads = 1)
    if unpadded is not None:
        config.unpadded_vocab_size = unpadded
    model = LlamaForCausalLM(config)
    ids = torch.randint(0, unpadded or 64, (2, 8))
    with torch.no_grad():
        logits = model(input_ids = ids).logits[:, :-1].float()
    want = logits[..., :unpadded or 64].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    torch_calls = []
    original = ops.cpu_chunked_log_probs
    monkeypatch.setattr(ops, "cpu_chunked_log_probs", lambda *a, **k: torch_calls.append(1) or original(*a, **k))
    monkeypatch.setattr(trl_utils, "_ChunkedLogProbFunction", kernel)
    assert ops.patch_trl_fused_lm_head() is True
    trl_utils.add_fused_lm_head(model, outputs = ("log_probs",))
    out = model(input_ids = ids, labels = ids, fused_lm_head = True)
    torch.testing.assert_close(out.log_probs, want, rtol = 1e-5, atol = 1e-5)
    assert torch_calls  # padded or not, the zoo torch path serves CPU


@pytest.mark.parametrize("outputs", [("log_probs",), ("log_probs", "entropy", "mean_logits", "is_top1")])
def test_vocab_size_torch_path_matches_trl_kernel(monkeypatch, outputs):
    trl_utils = pytest.importorskip("trl.trainer.utils")
    kernel = getattr(trl_utils, "_ChunkedLogProbFunction", None)
    if kernel is None or getattr(kernel, "_unsloth_cpu_dispatch", False):
        kernel = getattr(kernel, "_kernel", None)
    import inspect
    if kernel is None or "vocab_size" not in inspect.signature(kernel.forward).parameters:
        pytest.skip(reason = "TRL kernel predates the vocab_size argument")
    dispatch = _install(monkeypatch, kernel)
    torch.manual_seed(0)
    hidden = torch.randn(12, 16, requires_grad = True)
    weight = torch.randn(50, 16, requires_grad = True)
    bias = torch.randn(50, requires_grad = True)
    targets = torch.randint(0, 30, (12,))
    grads = []
    for fn in (kernel, dispatch):
        out = fn.apply(hidden, weight, bias, targets, 0.7, 4096, None, 1.0, outputs, None, None, 30)
        loss = out[0].sum() + (out[1].sum() if out[1] is not None else 0)
        params = (hidden, weight, bias)
        grads.append((out, torch.autograd.grad(loss, params)))
    (want, want_g), (got, got_g) = grads
    for a, b in zip(got[:5], want[:5]):
        assert (a is None) == (b is None)
        if a is not None:
            torch.testing.assert_close(a.float(), b.float(), rtol = 1e-4, atol = 1e-4)
    for a, b in zip(got_g, want_g):
        torch.testing.assert_close(a, b, rtol = 1e-4, atol = 1e-4)
    assert not got_g[1][30:].any() and not got_g[2][30:].any()
