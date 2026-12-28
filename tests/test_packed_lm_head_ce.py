# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
import pytest
import torch

import unsloth_zoo.fused_losses.packed_head as packed_head
from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_fused_ce_loss
from unsloth_zoo.fused_losses.forward_adapter import lm_head_fake_quantize, unsloth_fused_lm_head_loss


class PackedHead(torch.nn.Module):
    _unsloth_packed_lm_head = True

    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", table)
        self.out_features, self.in_features = table.shape
        self.decoded_rows = 0

    @property
    def weight(self):
        raise AssertionError("the packed head's whole weight was read")

    def unsloth_decode_rows(self, start, stop, dtype = None):
        self.decoded_rows += stop - start
        return self.table[start:stop].to(dtype or self.table.dtype)

    def unsloth_gather_rows(self, index, dtype = None):
        return self.table.index_select(0, index).to(dtype or self.table.dtype)

    def unsloth_weight_meta(self):
        return torch.empty((0,), dtype = self.table.dtype, device = self.table.device)

    def forward(self, x):
        return x.to(self.table.dtype) @ self.table.t()


def _reference(hidden, table, labels, n_items = None, multiply = 0.0, divide = 0.0, softcap = 0.0):
    z = hidden.double() @ table.double().t()
    if multiply:
        z = z * multiply
    if divide:
        z = z / divide
    if softcap:
        z = torch.tanh(z / softcap) * softcap
    shifted = torch.cat((labels[:, 1:], torch.full_like(labels[:, :1], -100)), 1).reshape(-1)
    nll = torch.nn.functional.cross_entropy(z.reshape(-1, z.shape[-1]), shifted, ignore_index = -100, reduction = "sum")
    count = (shifted != -100).sum() if n_items is None else n_items
    return nll / max(int(count), 1)


@pytest.mark.parametrize("chunk", [7, 64, 0])
@pytest.mark.parametrize("transform", [{}, {"logit_softcapping": 3.0}, {"logit_scale_multiply": 0.6},
                                       {"logit_scale_divide": 1.7}])
def test_packed_head_loss_and_grad_match_float64(monkeypatch, chunk, transform):
    monkeypatch.setattr(packed_head, "_VOCAB_CHUNK", chunk)
    torch.manual_seed(0)
    V, H = 100, 32
    table = torch.randn(V, H) * 0.3
    hidden = (torch.randn(2, 11, H) * 2).requires_grad_()
    labels = torch.randint(0, V, (2, 11))
    labels[0, :4] = -100
    head = PackedHead(table)
    calls = packed_head._PACKED_HEAD_CE_CALLS
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = head, **transform)
    loss.backward()
    assert packed_head._PACKED_HEAD_CE_CALLS == calls + 1
    assert head.decoded_rows == V
    h64 = hidden.detach().double().requires_grad_()
    ref = _reference(h64, table, labels,
                     multiply = transform.get("logit_scale_multiply", 0.0),
                     divide = transform.get("logit_scale_divide", 0.0),
                     softcap = transform.get("logit_softcapping", 0.0))
    ref.backward()
    torch.testing.assert_close(loss.double(), ref, rtol = 1e-6, atol = 1e-6)
    torch.testing.assert_close(hidden.grad.double(), h64.grad, rtol = 1e-5, atol = 1e-7)


class _GatherCountingHead(PackedHead):
    def __init__(self, table):
        super().__init__(table)
        self.max_gathered = 0

    def unsloth_gather_rows(self, index, dtype = None):
        self.max_gathered = max(self.max_gathered, int(index.numel()))
        return super().unsloth_gather_rows(index, dtype)


@pytest.mark.parametrize("transform", [{}, {"logit_softcapping": 3.0}, {"logit_scale_multiply": 0.6}])
def test_packed_head_target_rows_gathered_in_bounded_groups(monkeypatch, transform):
    monkeypatch.setattr(packed_head, "_VOCAB_CHUNK", 7)
    torch.manual_seed(3)
    V, H = 100, 32
    table = torch.randn(V, H) * 0.3
    hidden = torch.randn(4, 60, H, requires_grad = True)
    labels = torch.randint(0, V, (4, 60))
    labels[1, 5:20] = -100
    head = _GatherCountingHead(table)
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = head, **transform)
    loss.backward()
    n = int((torch.cat((labels[:, 1:], torch.full_like(labels[:, :1], -100)), 1) != -100).sum())
    assert 0 < head.max_gathered < n // 2
    h64 = hidden.detach().double().requires_grad_()
    ref = _reference(h64, table, labels,
                     multiply = transform.get("logit_scale_multiply", 0.0),
                     softcap = transform.get("logit_softcapping", 0.0))
    ref.backward()
    torch.testing.assert_close(loss.double(), ref, rtol = 1e-6, atol = 1e-6)
    torch.testing.assert_close(hidden.grad.double(), h64.grad, rtol = 1e-5, atol = 1e-7)


def test_packed_head_n_items_scaler_and_eval():
    torch.manual_seed(1)
    V, H = 50, 16
    table = torch.randn(V, H)
    head = PackedHead(table)
    hidden = torch.randn(1, 9, H, requires_grad = True)
    labels = torch.randint(0, V, (1, 9))
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, n_items = torch.tensor(5), scaling = 64.0,
                                 lm_head_module = head)
    (loss * 64.0).backward()
    h64 = hidden.detach().double().requires_grad_()
    ref = _reference(h64, table, labels, n_items = 5)
    (ref * 64.0).backward()
    torch.testing.assert_close(loss.double(), ref, rtol = 1e-6, atol = 1e-6)
    torch.testing.assert_close(hidden.grad.double(), h64.grad, rtol = 1e-5, atol = 1e-6)
    with torch.no_grad():
        evaluated = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = head)
    torch.testing.assert_close(evaluated.double(), _reference(hidden.detach(), table, labels), rtol = 1e-6,
                               atol = 1e-6)


def test_packed_head_no_labelled_rows_gives_zero_loss_and_grad():
    head = PackedHead(torch.randn(20, 8))
    hidden = torch.randn(1, 5, 8, requires_grad = True)
    labels = torch.full((1, 5), -100)
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = head)
    loss.backward()
    assert loss.item() == 0.0 and torch.count_nonzero(hidden.grad) == 0


def test_label_smoothing_scores_the_head_forward():
    torch.manual_seed(2)
    table = torch.randn(30, 8)
    head = PackedHead(table)
    hidden = torch.randn(1, 6, 8)
    labels = torch.randint(0, 30, (1, 6))
    calls = packed_head._PACKED_HEAD_CE_CALLS
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = head, label_smoothing = 0.1)
    assert packed_head._PACKED_HEAD_CE_CALLS == calls
    z = hidden.reshape(-1, 8) @ table.t()
    shifted = torch.cat((labels[:, 1:], torch.full_like(labels[:, :1], -100)), 1).reshape(-1)
    ref = torch.nn.functional.cross_entropy(z, shifted, ignore_index = -100, label_smoothing = 0.1)
    torch.testing.assert_close(loss, ref, rtol = 1e-5, atol = 1e-6)


class _RowCountingHead(PackedHead):
    def __init__(self, table):
        super().__init__(table)
        self.max_rows = self.total_rows = 0

    def forward(self, x):
        rows = x.reshape(-1, x.shape[-1]).shape[0]
        self.max_rows, self.total_rows = max(self.max_rows, rows), self.total_rows + rows
        return super().forward(x)


def _smoothed_reference(hidden, table, labels, label_smoothing = 0.0, bias = None, softcap = 0.0):
    z = hidden.double() @ table.double().t()
    if bias is not None:
        z = z + bias.double()
    if softcap:
        z = torch.tanh(z / softcap) * softcap
    shifted = torch.cat((labels[:, 1:], torch.full_like(labels[:, :1], -100)), 1).reshape(-1)
    return torch.nn.functional.cross_entropy(z.reshape(-1, z.shape[-1]), shifted, ignore_index = -100,
                                             label_smoothing = label_smoothing)


@pytest.mark.parametrize("transform", [{"label_smoothing": 0.1}, {"bias": True},
                                       {"label_smoothing": 0.2, "logit_softcapping": 3.0, "bias": True}])
def test_packed_head_smoothing_or_bias_scores_supervised_row_chunks(monkeypatch, transform):
    import unsloth_zoo.fused_losses.cross_entropy_loss as ce

    monkeypatch.setattr(ce, "_MODULE_HEAD_ROWS", 16)
    torch.manual_seed(8)
    V, H = 300, 32
    table = torch.randn(V, H) * 0.3
    bias = torch.randn(V) * 0.5 if transform.get("bias") else None
    kwargs = {k: v for k, v in transform.items() if k != "bias"}
    if bias is not None:
        kwargs["logits_bias"] = bias
    hidden = torch.randn(4, 64, H, requires_grad = True)
    labels = torch.randint(0, V, (4, 64))
    labels[:, :20] = -100
    head = _RowCountingHead(table)
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = head, **kwargs)
    loss.backward()
    supervised = int((torch.cat((labels[:, 1:], torch.full_like(labels[:, :1], -100)), 1) != -100).sum())
    assert head.max_rows <= 16 and head.total_rows == supervised
    h64 = hidden.detach().double().requires_grad_()
    ref = _smoothed_reference(h64, table, labels, transform.get("label_smoothing", 0.0), bias,
                              transform.get("logit_softcapping", 0.0))
    ref.backward()
    torch.testing.assert_close(loss.double(), ref, rtol = 1e-6, atol = 1e-6)
    torch.testing.assert_close(hidden.grad.double(), h64.grad, rtol = 1e-5, atol = 1e-7)


def test_packed_head_trainable_bias_keeps_the_all_rows_forward(monkeypatch):
    import unsloth_zoo.fused_losses.cross_entropy_loss as ce

    monkeypatch.setattr(ce, "_MODULE_HEAD_ROWS", 16)
    torch.manual_seed(9)
    V, H = 60, 16
    table = torch.randn(V, H) * 0.3
    bias = (torch.randn(V) * 0.5).requires_grad_()
    hidden = torch.randn(2, 30, H, requires_grad = True)
    labels = torch.randint(0, V, (2, 30))
    head = _RowCountingHead(table)
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = head, logits_bias = bias)
    loss.backward()
    assert head.max_rows == 60
    b64 = bias.detach().double().requires_grad_()
    ref = _smoothed_reference(hidden.detach(), table, labels, bias = b64)
    ref.backward()
    torch.testing.assert_close(bias.grad.double(), b64.grad, rtol = 1e-5, atol = 1e-7)


def _rows_into_pass(monkeypatch):
    seen = []
    impl = packed_head._packed_head_pass_impl

    def spy(head, hidden, *args):
        seen.append(hidden)
        return impl(head, hidden, *args)

    monkeypatch.setattr(packed_head, "_packed_head_pass_impl", spy)
    return seen


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_head_shift_only_rows_are_a_view(monkeypatch, dtype):
    torch.manual_seed(10)
    V, H = 80, 16
    table = (torch.randn(V, H) * 0.3).to(dtype)
    hidden = torch.randn(1, 40, H).to(dtype).requires_grad_()
    labels = torch.randint(0, V, (1, 40))
    seen = _rows_into_pass(monkeypatch)
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = PackedHead(table))
    loss.backward()
    assert seen[0].shape[0] == 39 and seen[0].data_ptr() == hidden.data_ptr()
    shifted = torch.cat((labels[:, 1:], torch.full_like(labels[:, :1], -100)), 1)
    hidden_sel = hidden.detach().clone().requires_grad_()
    loss_sel = unsloth_fused_ce_loss(None, hidden_sel, None, None, shifted, lm_head_module = PackedHead(table),
                                     shift_labels = False)
    loss_sel.backward()
    assert seen[1].data_ptr() != hidden_sel.data_ptr()
    assert torch.equal(loss, loss_sel) and torch.equal(hidden.grad, hidden_sel.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA for a second device")
def test_packed_head_moves_only_supervised_rows_to_the_head_device(monkeypatch):
    monkeypatch.setattr(packed_head, "_VOCAB_CHUNK", 64)
    torch.manual_seed(11)
    V, H, n = 512, 1024, 8192
    cuda = torch.device("cuda")
    table = (torch.randn(V, H, device = cuda) * 0.05).bfloat16()
    labels = torch.randint(0, V, (1, n))
    labels[0, torch.randperm(n)[: n * 7 // 8]] = -100
    kept = int((labels[0, 1:] != -100).sum())
    hidden = torch.randn(1, n, H).bfloat16().requires_grad_()
    # All-GPU reference first: it also warms one-time allocations (cuBLAS workspace) out of the measured peak.
    hidden_dev = hidden.detach().to(cuda).requires_grad_()
    loss_dev = unsloth_fused_ce_loss(None, hidden_dev, None, None, labels, lm_head_module = PackedHead(table))
    loss_dev.backward()
    seen = _rows_into_pass(monkeypatch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = PackedHead(table))
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    loss.backward()
    assert seen[0].device.type == "cuda" and seen[0].shape[0] == kept
    # Supervised rows, their fp32 accumulator and gradient stay near 8 MiB; the whole 16 MiB hidden tensor never lands.
    assert peak < n * H * 2, peak / 2 ** 20
    assert hidden.grad.device.type == "cpu"
    assert torch.equal(loss.cpu(), loss_dev.cpu()) and torch.equal(hidden.grad, hidden_dev.grad.cpu())


def test_forward_adapter_never_reads_the_packed_weight():
    torch.manual_seed(3)
    table = torch.randn(40, 8)
    head = PackedHead(table)
    hidden = torch.randn(1, 7, 8)
    assert lm_head_fake_quantize(head, hidden)[1] is None
    assert packed_head.lm_head_weight_meta(head).dtype == table.dtype
    labels = torch.randint(0, 40, (1, 7))
    loss = unsloth_fused_lm_head_loss(hidden, head, labels, vocab_size = 40)
    torch.testing.assert_close(loss.double(), _reference(hidden, table, labels), rtol = 1e-6, atol = 1e-6)
    dense = torch.nn.Linear(8, 40, bias = False)
    assert packed_head.lm_head_weight_meta(dense) is dense.weight


def test_compiled_forward_templates_read_head_metadata_without_weight():
    from unsloth_zoo import compiler
    import inspect

    source = inspect.getsource(compiler)
    assert "self.lm_head.weight.requires_grad" not in source
    assert "lm_head_on_old_cuda_arch(self.lm_head.weight)" not in source
    assert "lm_head_weight_meta(self.lm_head).requires_grad" in source


def _untrained_token_ids(head_factory):
    from datasets import Dataset
    from transformers import PretrainedConfig, PreTrainedModel
    from unsloth_zoo.tokenizer_utils import fix_untrained_tokens

    vocab, dim = 24, 8

    class Cfg(PretrainedConfig):
        model_type = "unsloth-test-packed-untrained"

    class Model(PreTrainedModel):
        config_class = Cfg

        def __init__(self, config, table):
            super().__init__(config)
            self.embed_tokens = torch.nn.Embedding(vocab, dim)
            self.lm_head = head_factory(table)

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

    class Tokenizer:
        bos_token = eos_token = unk_token = sep_token = pad_token = cls_token = mask_token = None
        chat_template = None
        all_special_ids = []
        def __len__(self): return vocab
        def convert_tokens_to_ids(self, x): return None
        def convert_ids_to_tokens(self, ids): return [f"<t{i}>" for i in ids]
        def decode(self, ids): return " ".join(f"<t{i}>" for i in ids)

    torch.manual_seed(0)
    table = torch.randn(vocab, dim)
    table[[20, 21]] = 0.0
    table[[17, 18]] = table[3].clone()
    model = Model(Cfg(_name_or_path = "test/packed-untrained"), table)
    with torch.no_grad():
        model.embed_tokens.weight.normal_()
        model.embed_tokens.weight[[17, 18, 20, 21, 22]] = 0.0
    ds = Dataset.from_dict({"input_ids": [[1, 17, 18, 20, 21, 22]]})
    with pytest.raises(ValueError, match = "Untrained tokens") as error:
        fix_untrained_tokens(model, Tokenizer(), ds)
    import ast, re
    return sorted(ast.literal_eval(re.search(r"token ids are \[(\[.*?\])\]", str(error.value)).group(1)))


def test_fix_untrained_tokens_packed_head_flags_the_dense_rows_without_reading_weight():
    def dense(table):
        head = torch.nn.Linear(table.shape[1], table.shape[0], bias = False)
        head.weight = torch.nn.Parameter(table.clone(), requires_grad = False)
        return head

    expected = _untrained_token_ids(dense)
    assert expected == [17, 18, 20, 21]
    assert _untrained_token_ids(PackedHead) == expected


@pytest.mark.parametrize("chunk, target", [(1, 0), (3, 4), (5, 2)])
@pytest.mark.parametrize("dtype, softcap", [(torch.float32, 0.0), (torch.bfloat16, 40.0)])
def test_packed_head_keeps_confident_target_loss_and_gradient(monkeypatch, chunk, target, dtype, softcap):
    # Only the target contributes to the first hidden coordinate. Subtracting
    # its whole row from the softmax mean used to give zero in float32.
    monkeypatch.setattr(packed_head, "_VOCAB_CHUNK", chunk)
    table = torch.tensor([[0., 1.]], dtype = dtype).repeat(5, 1)
    table[target] = torch.tensor([20., 0.], dtype = dtype)
    head = PackedHead(table)
    hidden = torch.tensor([[[1., 0.], [0., 0.]]], dtype = dtype, requires_grad = True)
    labels = torch.tensor([[-100, target]])
    h64 = hidden.detach().double().requires_grad_()
    ref = _reference(h64, table, labels, softcap = softcap)
    ref.backward()
    kwargs = dict(lm_head_module = head, logit_softcapping = softcap)
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, **kwargs)
    loss.backward()
    with torch.no_grad():
        eval_loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, **kwargs)
    for actual in (loss, eval_loss):
        torch.testing.assert_close(actual.double(), ref, rtol = 1e-5, atol = 0)
    rtol = 4e-3 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(hidden.grad.double(), h64.grad, rtol = rtol, atol = 0)
    assert head.decoded_rows == 2 * head.out_features


def test_packed_head_single_token_vocabulary():
    hidden = torch.ones(1, 2, 2, requires_grad = True)
    head = PackedHead(torch.ones(1, 2))
    loss = packed_head.packed_head_ce_loss(head, hidden, torch.tensor([[-100, 0]]))
    loss.backward()
    assert loss.item() == 0.0
    assert torch.equal(hidden.grad, torch.zeros_like(hidden))


def test_packed_head_fp16_keeps_tiny_probabilities_under_a_grad_scaler():
    V, H = 1000, 1
    table = torch.full((V, H), -20.0, dtype = torch.float16)
    table[0] = 0.0
    hidden = torch.ones(1, 2, H, dtype = torch.float16, requires_grad = True)
    labels = torch.tensor([[-100, 0]])
    scale = torch.tensor(65536.0)
    loss = packed_head.packed_head_ce_loss(PackedHead(table), hidden, labels, scaling = scale)
    (loss * scale).backward()
    h = hidden.detach().double()[:, :-1].reshape(-1, H).requires_grad_()
    torch.nn.functional.cross_entropy(h @ table.double().t(), labels[:, 1:].reshape(-1)).backward()
    got = float(hidden.grad[0, 0, 0]) / float(scale)
    assert got != 0.0
    assert abs(got - float(h.grad[0, 0])) <= 1e-2 * abs(float(h.grad[0, 0]))


def test_packed_head_all_ignored_fp16_large_hidden_is_zero_not_nan():
    hidden = torch.ones(1, 32, 4096, dtype = torch.float16, requires_grad = True)
    table = torch.randn(8, 4096, dtype = torch.float16)
    labels = torch.full((1, 32), -100)
    loss = packed_head.packed_head_ce_loss(PackedHead(table), hidden, labels)
    assert float(loss) == 0.0
    loss.backward()
    assert torch.count_nonzero(hidden.grad) == 0


def test_packed_head_ignores_fp16_autocast():
    table = torch.tensor([[100.0], [99.0]], dtype = torch.float16)
    hidden = torch.full((1, 2, 1), 1000.0, dtype = torch.float16, requires_grad = True)
    labels = torch.tensor([[-100, 0]])
    with torch.autocast(device_type = "cpu", dtype = torch.float16):
        loss = packed_head.packed_head_ce_loss(PackedHead(table), hidden, labels)
    assert torch.isfinite(loss)
    assert float(loss) == pytest.approx(0.0, abs = 1e-4)


def _grad_pass_rows(monkeypatch):
    seen = []
    impl = packed_head._packed_head_pass_impl

    def spy(head, hidden, targets, dtype, chunk, multiply, divide, softcap, need_grad):
        if need_grad:
            seen.append(int(hidden.shape[0]))
        return impl(head, hidden, targets, dtype, chunk, multiply, divide, softcap, need_grad)

    monkeypatch.setattr(packed_head, "_packed_head_pass_impl", spy)
    return seen


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("transform", [{}, {"logit_softcapping": 3.0}, {"logit_scale_multiply": 0.6}])
def test_packed_head_long_rows_tile_the_fp32_accumulator(monkeypatch, dtype, transform):
    # 4 x 60 rows x 32 hidden x 4 bytes is past a 2 KiB allowance: the fp32 accumulator must cover a row tile only.
    monkeypatch.setattr(packed_head, "_ROW_TILE_BYTES", 2048, raising = False)
    torch.manual_seed(5)
    V, H = 100, 32
    table = (torch.randn(V, H) * 0.3).to(dtype)
    hidden = (torch.randn(4, 60, H) * 2).to(dtype).requires_grad_()
    labels = torch.randint(0, V, (4, 60))
    labels[1, 5:20] = -100
    head = PackedHead(table)
    seen = _grad_pass_rows(monkeypatch)
    loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = head, **transform)
    loss.backward()
    n = int((torch.cat((labels[:, 1:], torch.full_like(labels[:, :1], -100)), 1) != -100).sum())
    assert sum(seen) == n
    assert max(seen) * H * 4 <= 2048 // 4
    assert head.decoded_rows == V * len(seen)
    h64 = hidden.detach().double().requires_grad_()
    ref = _reference(h64, table.double(), labels,
                     multiply = transform.get("logit_scale_multiply", 0.0),
                     softcap = transform.get("logit_softcapping", 0.0))
    ref.backward()
    torch.testing.assert_close(loss.double(), ref, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(hidden.grad.double(), h64.grad, rtol = 2e-2, atol = 2e-4)
    # Same math as one untiled pass: each row's loss and gradient do not depend on the other rows.
    monkeypatch.setattr(packed_head, "_ROW_TILE_BYTES", 1 << 40, raising = False)
    hidden_one = hidden.detach().clone().requires_grad_()
    loss_one = unsloth_fused_ce_loss(None, hidden_one, None, None, labels, lm_head_module = PackedHead(table),
                                     **transform)
    loss_one.backward()
    assert seen[-1] == n
    torch.testing.assert_close(loss, loss_one, rtol = 1e-6, atol = 1e-6)
    torch.testing.assert_close(hidden.grad, hidden_one.grad, rtol = 0, atol = 0)


@pytest.mark.parametrize("tile_bytes", [1 << 40, 2048])
def test_packed_head_bf16_backward_multiplier_rounds_once(monkeypatch, tile_bytes):
    monkeypatch.setattr(packed_head, "_ROW_TILE_BYTES", tile_bytes, raising = False)
    torch.manual_seed(6)
    V, H = 100, 32
    table = (torch.randn(V, H) * 0.3).to(torch.bfloat16)
    labels = torch.randint(0, V, (2, 40))
    hidden = (torch.randn(2, 40, H) * 2).to(torch.bfloat16)
    grads = {}
    for g in (1.0, 1 / 3):
        h = hidden.clone().requires_grad_()
        unsloth_fused_ce_loss(None, h, None, None, labels, lm_head_module = PackedHead(table)).backward(
            torch.tensor(g))
        grads[g] = h.grad
    expected = (grads[1.0].float() * torch.tensor(1 / 3)).to(torch.bfloat16)
    torch.testing.assert_close(grads[1 / 3], expected, rtol = 0, atol = 0)
    h64 = hidden.double().requires_grad_()
    (_reference(h64, table, labels) / 3).backward()
    bias = ((grads[1 / 3].double() - h64.grad)[h64.grad != 0] / h64.grad[h64.grad != 0]).mean()
    assert abs(float(bias)) < 5e-4


def test_packed_head_short_rows_keep_one_pass(monkeypatch):
    # Default allowance: a short sequence decodes the head once, as before tiling existed.
    torch.manual_seed(6)
    V, H = 100, 32
    table = (torch.randn(V, H) * 0.3).bfloat16()
    hidden = torch.randn(2, 50, H).bfloat16().requires_grad_()
    labels = torch.randint(0, V, (2, 50))
    head = PackedHead(table)
    seen = _grad_pass_rows(monkeypatch)
    unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = head).backward()
    assert seen == [98]
    assert head.decoded_rows == V


def test_packed_head_float32_never_tiles(monkeypatch):
    # A float32 saved gradient is as large as the accumulator, so tiling would only add decodes.
    monkeypatch.setattr(packed_head, "_ROW_TILE_BYTES", 64, raising = False)
    assert packed_head._row_tile(1000, 32, torch.float32, torch.device("cpu")) == 1000
    assert packed_head._row_tile(1000, 32, torch.bfloat16, torch.device("cpu")) == 1
    monkeypatch.setattr(packed_head, "_ROW_TILE_BYTES", 32 * 4 * 100, raising = False)
    assert packed_head._row_tile(100, 32, torch.bfloat16, torch.device("cpu")) == 100
    assert packed_head._row_tile(101, 32, torch.bfloat16, torch.device("cpu")) == 21


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA for the device peak")
def test_packed_head_long_rows_cuda_peak_below_full_accumulator(monkeypatch):
    monkeypatch.setattr(packed_head, "_VOCAB_CHUNK", 1024)
    torch.manual_seed(7)
    V, H, n = 8192, 2048, 16384
    device = torch.device("cuda")
    table = (torch.randn(V, H, device = device) * 0.05).bfloat16()
    labels = torch.randint(0, V, (1, n + 1), device = device)

    def peak(tile_bytes):
        monkeypatch.setattr(packed_head, "_ROW_TILE_BYTES", tile_bytes, raising = False)
        hidden = torch.randn(1, n + 1, H, device = device).bfloat16().requires_grad_()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, lm_head_module = PackedHead(table))
        torch.cuda.synchronize()
        used = torch.cuda.max_memory_allocated() - base
        loss.backward()
        assert torch.isfinite(loss)
        return used

    # Warm up first: cuBLAS workspaces and allocator state from the first call are not the accumulator.
    peak(1 << 40)
    untiled = peak(1 << 40)
    tiled = peak(32 * 2 ** 20)
    # One pass holds the fp32 [n, H] accumulator (128 MiB); 8 MiB tiles must give back at least half of it.
    assert tiled + n * H * 2 <= untiled, (tiled / 2 ** 20, untiled / 2 ** 20)


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("need_grad", [True, False])
def test_eager_chunk_softmax_overwrites_the_scores_it_owns(out_dtype, need_grad):
    # The eager vocab loop drops z after each chunk: exp(z - max) is written into z, not into two new fp32 buffers.
    torch.manual_seed(3)
    z = torch.randn(37, 19) * 4
    local = torch.randint(-5, 24, (37,))
    m = torch.full((37,), float("-inf"))
    s, t = torch.zeros(37), torch.zeros(37)
    args = (local, m, s, t, 0.0, 0.0, 0.0, need_grad, out_dtype)
    with torch.enable_grad():
        expected = packed_head._chunk_softmax(z.clone(), *args)
    scores = z.clone()
    with torch.no_grad():
        got = packed_head._chunk_softmax(scores, *args)
    for a, b in zip(expected, got):
        assert (a is None and b is None) or torch.equal(a, b)
    assert not torch.equal(scores, z)
    if need_grad and out_dtype == torch.float32:
        assert got[0].data_ptr() == scores.data_ptr()


def test_eager_chunk_softmax_keeps_the_scores_under_softcap():
    # The softcap derivative reads the capped scores after the exponential.
    torch.manual_seed(4)
    z = torch.randn(11, 13) * 4
    scores = z.clone()
    local = torch.randint(0, 13, (11,))
    with torch.no_grad():
        packed_head._chunk_softmax(
            scores, local, torch.full((11,), float("-inf")), torch.zeros(11), torch.zeros(11),
            0.0, 0.0, 30.0, True, torch.float32,
        )
    assert torch.equal(scores, z)


@pytest.mark.parametrize("z_dtype", [torch.bfloat16, torch.float16])
def test_eager_chunk_softmax_half_scores_promote_before_the_exponential(z_dtype):
    # CPU, ROCm and torch without an fp32-out GEMM hand back half scores: an in place exponential would stay half.
    torch.manual_seed(5)
    z = (torch.randn(64, 512) * 4).to(z_dtype)
    local = torch.randint(0, 512, (64,))
    args = (local, torch.full((64,), float("-inf")), torch.zeros(64), torch.zeros(64), 0.0, 0.0, 0.0, True, z_dtype)
    with torch.enable_grad():
        expected = packed_head._chunk_softmax(z.clone(), *args)
    scores = z.clone()
    with torch.no_grad():
        got = packed_head._chunk_softmax(scores, *args)
    for a, b in zip(expected, got):
        assert torch.equal(a, b)
    assert torch.equal(scores, z)
