# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""End-to-end MLX CCE kernel tests through the simulation shim; each test builds inputs and runs one critical CCE code path."""

from __future__ import annotations

import pytest
import torch


@pytest.fixture(autouse=True, scope="module")
def _install_shim():
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()



def _ce_reference(hidden, weight, targets, ignore_index=-100, softcap=0.0):
    """Numpy/torch reference for cross_entropy with optional logit softcap."""
    logits = hidden @ weight.T
    if softcap > 0:
        logits = softcap * torch.tanh(logits / softcap)
    valid = targets != ignore_index
    log_probs = torch.log_softmax(logits, dim=-1)
    targ_safe = torch.where(valid, targets.long(), torch.zeros_like(targets, dtype=torch.long))
    nll = -log_probs.gather(1, targ_safe.unsqueeze(1)).squeeze(1)
    return torch.where(valid, nll, torch.zeros_like(nll))


def test_cce_forward_pure_python_matches_reference():
    """The kernel-less branch of _forward_chunked_fused_finalize."""
    from unsloth_zoo.mlx.cce.runtime_cce import _forward_chunked_fused_finalize

    torch.manual_seed(0)
    n, hidden_dim, vocab = 4, 8, 32
    hidden = torch.randn(n, hidden_dim, dtype=torch.float32)
    weight = torch.randn(vocab, hidden_dim, dtype=torch.float32) * 0.1
    targets = torch.tensor([3, 17, 5, 29], dtype=torch.int32)

    loss, lse = _forward_chunked_fused_finalize(
        hidden, weight, targets,
        scales=None, biases=None, group_size=None, bits=None, mode="affine",
        ignore_index=-100, logit_softcap=0.0, chunk_size=16,
        forward_update_kernel=None, forward_update_finalize_kernel=None,
    )
    expected = _ce_reference(hidden, weight, targets)
    torch.testing.assert_close(loss.float(), expected.float(), atol=1e-4, rtol=1e-4)


def test_cce_with_softcap():
    """Softcap path matches reference too."""
    from unsloth_zoo.mlx.cce.runtime_cce import _forward_chunked_fused_finalize

    torch.manual_seed(0)
    n, hidden_dim, vocab = 4, 8, 32
    hidden = torch.randn(n, hidden_dim, dtype=torch.float32)
    weight = torch.randn(vocab, hidden_dim, dtype=torch.float32) * 0.1
    targets = torch.tensor([3, 17, 5, 29], dtype=torch.int32)
    softcap = 30.0

    loss, _ = _forward_chunked_fused_finalize(
        hidden, weight, targets,
        scales=None, biases=None, group_size=None, bits=None, mode="affine",
        ignore_index=-100, logit_softcap=softcap, chunk_size=16,
        forward_update_kernel=None, forward_update_finalize_kernel=None,
    )
    expected = _ce_reference(hidden, weight, targets, softcap=softcap)
    torch.testing.assert_close(loss.float(), expected.float(), atol=1e-4, rtol=1e-4)


def test_cce_with_ignore_index():
    """Ignore-index zeros out loss for those positions."""
    from unsloth_zoo.mlx.cce.runtime_cce import _forward_chunked_fused_finalize

    torch.manual_seed(0)
    n, hidden_dim, vocab = 4, 8, 32
    hidden = torch.randn(n, hidden_dim, dtype=torch.float32)
    weight = torch.randn(vocab, hidden_dim, dtype=torch.float32) * 0.1
    targets = torch.tensor([3, -100, 5, -100], dtype=torch.int32)
    loss, _ = _forward_chunked_fused_finalize(
        hidden, weight, targets,
        scales=None, biases=None, group_size=None, bits=None, mode="affine",
        ignore_index=-100, logit_softcap=0.0, chunk_size=16,
        forward_update_kernel=None, forward_update_finalize_kernel=None,
    )
    assert loss[1].item() == 0.0
    assert loss[3].item() == 0.0
    assert loss[0].item() > 0.0
    assert loss[2].item() > 0.0


def test_cce_chunked_matches_unchunked():
    """Chunked online LSE must equal a single-shot computation."""
    from unsloth_zoo.mlx.cce.runtime_cce import _forward_chunked_fused_finalize

    torch.manual_seed(0)
    n, hidden_dim, vocab = 4, 8, 64
    hidden = torch.randn(n, hidden_dim, dtype=torch.float32)
    weight = torch.randn(vocab, hidden_dim, dtype=torch.float32) * 0.1
    targets = torch.tensor([3, 17, 5, 29], dtype=torch.int32)
    expected_loss = _ce_reference(hidden, weight, targets)

    for chunk_size in [8, 16, 32, 64]:
        loss, _ = _forward_chunked_fused_finalize(
            hidden, weight, targets,
            scales=None, biases=None, group_size=None, bits=None, mode="affine",
            ignore_index=-100, logit_softcap=0.0, chunk_size=chunk_size,
            forward_update_kernel=None, forward_update_finalize_kernel=None,
        )
        torch.testing.assert_close(loss.float(), expected_loss.float(), atol=1e-4, rtol=1e-4,
                                   msg=f"mismatch at chunk_size={chunk_size}")



def test_dequantize_affine_roundtrip():
    """Construct a known-good packed weight and verify dequant."""
    from mlx_simulation.mlx_helpers.quant import dequantize_affine

    # 4-bit affine, group_size 8: values 0..7 are packed 4 bits each into one uint32, element 0 in the lowest bits.
    bits = 4
    group_size = 8
    elements_per_word = 32 // bits

    packed_value = 0
    for i, v in enumerate([0, 1, 2, 3, 4, 5, 6, 7]):
        packed_value |= v << (i * bits)
    packed = torch.tensor([[packed_value]], dtype=torch.int32)
    scales = torch.tensor([[2.0]])
    biases = torch.tensor([[1.0]])

    out = dequantize_affine(packed, scales, biases, group_size=group_size, bits=bits)
    expected = torch.tensor([[0*2+1, 1*2+1, 2*2+1, 3*2+1, 4*2+1, 5*2+1, 6*2+1, 7*2+1]],
                            dtype=scales.dtype)
    torch.testing.assert_close(out, expected)


def test_dequantize_unsupported_mode_raises():
    """Non-affine modes raise NotImplementedError with a clear message."""
    from mlx_simulation.mlx_helpers.quant import dequantize_affine
    import mlx.core as mx
    with pytest.raises(NotImplementedError, match="mxfp4"):
        mx.dequantize(
            torch.zeros((1, 1), dtype=torch.int32),
            torch.zeros((1, 1)),
            torch.zeros((1, 1)),
            group_size=32, bits=4, mode="mxfp4",
        )



def test_custom_function_forward_and_backward():
    """Define a simple square op with custom VJP; verify autograd traverses it."""
    import mlx.core as mx

    @mx.custom_function
    def square(x):
        return x * x

    @square.vjp
    def square_vjp(primals, cotangents, outputs):
        (x,) = primals
        (g,) = cotangents
        return (2 * x * g,)

    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = square(x)
    torch.testing.assert_close(y, x * x)
    y.sum().backward()
    torch.testing.assert_close(x.grad, 2 * torch.tensor([1.0, 2.0, 3.0]))



def test_torch_tensor_is_mx_array():
    import mlx.core as mx
    t = torch.tensor([1.0, 2.0])
    assert isinstance(t, mx.array)
    a = mx.array([1, 2, 3], dtype=mx.int32)
    assert isinstance(a, torch.Tensor)
    assert a.dtype == torch.int32



def test_tensor_astype():
    t = torch.tensor([1.0, 2.0])
    out = t.astype(torch.bfloat16)
    assert out.dtype == torch.bfloat16


def test_tensor_expand_dims():
    t = torch.tensor([1.0, 2.0, 3.0])
    out = t.expand_dims(0)
    assert out.shape == (1, 3)


def test_tensor_at_add_functional_update():
    """t.at[idx].add(v) returns a new tensor with t[idx] += v, original unchanged."""
    t = torch.tensor([1.0, 2.0, 3.0, 4.0])
    out = t.at[1].add(10.0)
    torch.testing.assert_close(out, torch.tensor([1.0, 12.0, 3.0, 4.0]))
    torch.testing.assert_close(t, torch.tensor([1.0, 2.0, 3.0, 4.0]))


def test_tensor_at_set():
    t = torch.tensor([1.0, 2.0, 3.0])
    out = t.at[0].set(99.0)
    torch.testing.assert_close(out, torch.tensor([99.0, 2.0, 3.0]))



def test_transpose_multi_axis_is_permute():
    t = torch.zeros(2, 3, 4, 5)
    out = t.transpose(3, 2, 1, 0)
    assert out.shape == (5, 4, 3, 2)


def test_transpose_two_args_unchanged():
    """torch's standard 2-axis swap behavior is preserved."""
    t = torch.zeros(2, 3, 4)
    out = t.transpose(0, 1)
    assert out.shape == (3, 2, 4)



def _stub_model(where=None, value=None):
    class _Holder:
        pass

    model = _Holder()
    if where == "attr":
        model.logit_scale = value
    elif where in ("args", "config"):
        setattr(model, where, _Holder())
        getattr(model, where).logit_scale = value
    return model


@pytest.mark.parametrize(
    "where,value,expected",
    [
        (None, None, (None, False)),
        ("attr", 0.0625, (None, False)),       # direct attr deliberately ignored
        ("args", 0.0625, (0.0625, False)),     # mlx-lm cohere / cohere2_moe
        ("config", 0.0625, (0.0625, False)),   # mlx-vlm aya_vision
        ("args", 0.0, (0.0, False)),           # honored: matches model forward
        ("args", 1.0, (None, False)),          # identity -> no-op path
        ("args", True, (None, True)),          # bool is not a scale
        ("args", 8.0, (None, True)),           # above supported range
    ],
)
def test_get_logit_scale_normalization(where, value, expected):
    from unsloth_zoo.mlx.utils import _get_logit_scale

    assert _get_logit_scale(_stub_model(where, value)) == expected


def _knobbed(_where="args", **attrs):
    model = type("Model", (), {})()
    setattr(model, _where, type("Holder", (), attrs)())
    return model


@pytest.mark.parametrize(
    "attrs,status,expected",
    [
        # Each row mirrors its consuming forward's arithmetic and branch.
        (dict(logits_scaling=4.0), "untied", (0.25, None)),  # granite divide
        (dict(lm_head_multiplier=2.0, embedding_multiplier=1.0), "tied", (2.0, None)),
        (dict(lm_head_multiplier=0.0390625, embedding_multiplier=5.656854249492381),
         "tied", "outside the range"),  # Falcon-H1 defaults ~x0.0069 -> fallback
        (dict(dim_model_base=16, hidden_size=32), "untied", (0.5, None)),  # minicpm, untied only
        (dict(mup_width_multiplier=2.0), "untied", "cannot reproduce"),  # phi3small masked tail
        (dict(logit_scale=None), "tied", "present but None"),  # malformed -> fail closed
        (dict(logit_scale=0.0625, logits_scaling=4.0), "tied", "multiple output-transform knobs"),
        # Muse Glimmer multiplies before the softcap, on either head status.
        (dict(output_multiplier=0.19611613513818404), "untied",
         (0.19611613513818404, None)),
        (dict(output_multiplier=0.19611613513818404), "tied",
         (0.19611613513818404, None)),
        (dict(output_multiplier=1.0), "untied", (None, None)),  # identity -> no-op
        (dict(output_multiplier=None), "untied", "present but None"),
        (dict(output_multiplier=0.001), "untied", "outside the supported range"),
        (dict(output_multiplier=0.5, logits_scaling=4.0), "untied",
         "multiple output-transform knobs"),
    ],
)
def test_detect_head_transform_rows(attrs, status, expected):
    from unsloth_zoo.mlx.utils import _detect_head_transform

    scale, problem = _detect_head_transform(_knobbed(**attrs), status)
    if isinstance(expected, str):
        assert problem is not None and expected in problem
    else:
        assert (scale, problem) == expected


def test_output_multiplier_is_read_from_the_module_attribute():
    """Muse Glimmer's forward reads the constructor copy, so `attr` counts."""
    from unsloth_zoo.mlx.utils import _detect_head_transform

    class _LanguageModel:
        output_multiplier = 0.19611613513818404

    assert _detect_head_transform(_LanguageModel(), "untied") == (
        0.19611613513818404, None,
    )


def test_output_multiplier_drift_between_copy_and_config_fails_closed():
    from unsloth_zoo.mlx.utils import _detect_head_transform

    class _LanguageModel:
        output_multiplier = 0.25

        class args:
            output_multiplier = 0.5

    scale, problem = _detect_head_transform(_LanguageModel(), "untied")
    assert scale is None
    assert problem is not None and "inconsistent" in problem


@pytest.mark.parametrize(
    "value,expected",
    [
        (30.0, (30.0, None)),
        (None, (0.0, None)),   # falsy: the forward skips the cap
        (-5.0, "positive"),
        (True, "not a finite real scalar"),
    ],
)
def test_softcap_alias_value_domain(value, expected):
    from unsloth_zoo.mlx.utils import _detect_logit_softcap

    softcap, problem = _detect_logit_softcap(_knobbed(logits_soft_cap=value))
    if isinstance(expected, str):
        assert problem is not None and expected in problem
    else:
        assert (softcap, problem) == expected


def test_dead_tie_flag_fails_closed_to_unknown():
    from unsloth_zoo.mlx import utils as U

    nn = U.nn
    head = lambda: nn.Linear(32, 96, bias=False)
    # Qwen2-MoE hazard: True flag never referenced + unconditional lm_head call.
    desc = U.describe_output_head(
        _lm(nn, args_flag=True, head=head(), call_src="calls_lm_head"))
    assert desc.status == "unknown" and desc.candidate_path == "lm_head"
    assert U._cce_head_ineligibility(desc) is not None
    # A referenced flag keeps tied (flag_ref pins the `not references_flag` conjunct).
    for src in ("flag_guarded", "flag_ref_calls_lm_head"):
        d = U.describe_output_head(_lm(nn, args_flag=True, head=head(), call_src=src))
        assert d.status == "tied" and d.path == "model.embed_tokens"
    assert U.describe_output_head(
        _lm(nn, args_flag=False, head=head(), call_src="calls_lm_head")).status == "untied"
    assert U.describe_output_head(
        _lm(nn, args_flag=True, emb_name="tok_embeddings")).status == "tied"
    # from_dict does not coerce, so a non-bool tie flag is read by truthiness like the forward: 1 and 'true' are tied,
    # empty string stays untied, never falling through.
    for truthy in (1, "true"):
        assert U.describe_output_head(
            _lm(nn, args_flag=truthy, head=head(), call_src="flag_guarded")).status == "tied"
    assert U.describe_output_head(
        _lm(nn, args_flag="", head=head(), call_src="calls_lm_head")).status == "untied"
    cfg = _lm(nn, head=head(), call_src="calls_lm_head")
    cfg.model, cfg.config = nn.Module(), type("C", (), {"tie_word_embeddings": True})()
    assert U.describe_output_head(cfg).status == "unknown"


def test_is_lm_head_trainable_follows_descriptor_path():
    from unsloth_zoo.mlx import utils as U

    nn = U.nn
    # Alt-named tied embedding (InternLM2 tok_embeddings) must keep the head trainable under full fine-tuning; name
    # segments once missed it and dropped the head gradient.
    assert U._is_lm_head_trainable(
        _lm(nn, tied_flag=True, emb_name="tok_embeddings")) is True
    # Property-backed wrapper: language_model returns self, so the access path is not a registered prefix and module identity must find the head.
    class _PropWrapped(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(32, 96, bias=False)

        @property
        def language_model(self):
            return self

    assert U._is_lm_head_trainable(_PropWrapped()) is True
    unresolved = _lm(nn)
    unresolved.freeze()
    assert U._is_lm_head_trainable(unresolved) is False


def test_backboneless_text_model_selects_baseline_fallback(capsys):
    # nanochat (.transformer, no .model): biased head fails eligibility; pin topology at init.
    from unsloth_zoo.mlx import utils as U

    nn = U.nn

    class _BackbonelessLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Module()
            self.lm_head = nn.Linear(32, 96, bias=True)

    fn = U.make_cce_loss_fn(_BackbonelessLM())
    assert getattr(fn, "_unsloth_cce_backend", "") == "baseline-fallback"
    out = capsys.readouterr().out
    assert "separable hidden-state backbone" in out and "output head" not in out


def test_stack_named_backbone_beside_the_head_yields_hidden_states():
    # Nemotron-H shape: the stack returns hidden states from .backbone, not .model.
    from unsloth_zoo.mlx import utils as U

    nn = U.nn

    class _Stack(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = nn.Embedding(96, 32)

        def __call__(self, inputs=None, cache=None, inputs_embeds=None):
            return ["hidden", inputs, inputs_embeds]

    class _LM(nn.Module):
        def __init__(self, backbone, head=True):
            super().__init__()
            self.backbone = backbone
            if head:
                self.lm_head = nn.Linear(32, 96, bias=False)

    lm = _LM(_Stack())
    assert U._forward_text_hidden_states(lm, "ids") == ["hidden", "ids", None]
    merged = U._forward_text_hidden_states(lm, "ids", inputs_embeds="merged", mask="unused")
    assert merged == ["hidden", "ids", "merged"]
    assert U.make_cce_loss_fn(lm)._unsloth_cce_backend != "baseline-fallback"
    from unsloth_zoo.mlx.preference import _make_preference_cce_scorer
    assert _make_preference_cce_scorer(lm) is not None

    class _VLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = lm

        def get_input_embeddings(self, input_ids, pixel_values=None):
            return None

    assert U.make_vlm_cce_loss_fn(_VLM())._unsloth_cce_backend != "baseline-fallback"
    # A tied stack has no lm_head to split from; a bare container runs nothing.
    for other in (_LM(_Stack(), head=False), _LM(nn.Module())):
        assert U._get_text_backbone(other) is None


def test_a_backbone_requiring_every_argument_and_returning_captures_yields_hidden_states():
    # MiniCPM5 shape: every argument is required, and the captured layers come back beside the hidden states.
    from unsloth_zoo.mlx import utils as U

    nn = U.nn

    class _Stack(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens, self.layers = nn.Embedding(96, 32), []

        def __call__(self, inputs, cache, capture_layers, input_embeddings, position_ids=None):
            return (inputs, cache, capture_layers, input_embeddings, position_ids), None

    class _LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model, self.lm_head = _Stack(), nn.Linear(32, 96, bias=False)

    lm = _LM()
    assert U._forward_text_hidden_states(lm, "ids") == ("ids", None, None, None, None)
    assert U._forward_text_hidden_states(lm, "ids", inputs_embeds="merged") == ("ids", None, None, "merged", None)
    # An mRoPE prefill adds positions without dropping what the caller passed.
    lm._position_ids, lm.args = None, {"rope_parameters": {"mrope_section": [2, 1, 1]}}
    ids = U.mx.zeros((1, 3), dtype=U.mx.int32)
    _, cache, capture, _, positions = U._forward_text_hidden_states(lm, ids, capture_layers=[1])
    assert (cache, capture, positions.shape) == (None, [1], (3, 1, 3))


@pytest.mark.parametrize("case", ["no_embeddings", "no_backbone", "invalid_scale",
                                  "masked_tail_knob"])
def test_vlm_cce_fallbacks_are_marked(case):
    from unsloth_zoo.mlx.utils import make_vlm_cce_loss_fn

    from unsloth_zoo.mlx import utils as U

    model = _stub_model()
    if case in ("invalid_scale", "masked_tail_knob"):
        lm = _lm(U.nn, head=U.nn.Linear(32, 96, bias=False))
        lm.args = type("A", (), {})()
        if case == "invalid_scale":
            lm.args.logit_scale = float("nan")
        else:
            lm.args.mup_width_multiplier = 2.0
        model.language_model = lm
    else:
        model.language_model = _stub_model("args", 0.0625)
        if case != "no_backbone":
            model.language_model.model = object()  # separable backbone present
    if case != "no_embeddings":
        model.get_input_embeddings = lambda: None
    warns = case in ("no_embeddings", "no_backbone")
    with pytest.warns(UserWarning) if warns else _no_warning():
        fn = make_vlm_cce_loss_fn(model)
    assert getattr(fn, "_unsloth_cce_backend", "") == "baseline-fallback"


def _no_warning():
    import contextlib

    return contextlib.nullcontext()


_UNSET = object()


def _lm(nn, tied_flag=_UNSET, args_flag=_UNSET, head=None, emb_name="embed_tokens",
        alt=None, call_src="plain"):
    class _Backbone(nn.Module):
        pass

    backbone = _Backbone()
    setattr(backbone, emb_name, nn.Embedding(96, 32))
    if alt is not None:
        setattr(backbone, alt, nn.Linear(32, 96, bias=False))

    if call_src == "as_linear":
        class _LM(nn.Module):
            def __call__(self, x):
                return self.model.embed_tokens.as_linear(x)
    elif call_src == "calls_lm_head":
        class _LM(nn.Module):
            def __call__(self, x):
                return self.lm_head(x)
    elif call_src == "flag_guarded":
        class _LM(nn.Module):
            def __call__(self, x):
                if self.args.tie_word_embeddings:
                    return self.model.embed_tokens.as_linear(x)
                return self.lm_head(x)
    elif call_src == "flag_ref_calls_lm_head":
        class _LM(nn.Module):
            def __call__(self, x):
                _ = self.args.tie_word_embeddings
                return self.lm_head(x)
    else:
        class _LM(nn.Module):
            def __call__(self, x):
                return x

    lm = _LM()
    lm.model = backbone
    if tied_flag is not _UNSET:
        lm.tie_word_embeddings = tied_flag
    if args_flag is not _UNSET:
        lm.args = type("A", (), {})()
        lm.args.tie_word_embeddings = args_flag
    if head is not None:
        lm.lm_head = head
    return lm


def test_describe_output_head_evidence_ladder():
    from unsloth_zoo.mlx import utils as U

    nn = U.nn
    rows = [
        (_lm(nn, head=nn.Linear(32, 96, bias=False)), "untied", "lm_head", None),
        # Helium-style dead lm_head + True flag -> tied via embedding
        (_lm(nn, args_flag=True, head=nn.Linear(32, 96, bias=False)),
         "tied", "model.embed_tokens", None),
        (_lm(nn, tied_flag=False, alt="output", call_src="as_linear"),
         "unknown", None, "model.output"),
        # Conflicting flags fail closed; the head surfaces as an exclusion candidate (identity, not proof of tying)
        (_lm(nn, tied_flag=True, args_flag=False, head=nn.Linear(32, 96, bias=False)),
         "unknown", None, "lm_head"),
        (_lm(nn, call_src="as_linear"), "tied", "model.embed_tokens", None),
        (_lm(nn, emb_name="embed_in", alt="embed_out"), "unknown", None, "model.embed_out"),
    ]
    for i, (model, status, path, cand) in enumerate(rows):
        d = U.describe_output_head(model)
        assert (d.status, d.path, d.candidate_path) == (status, path, cand), (i, d)
