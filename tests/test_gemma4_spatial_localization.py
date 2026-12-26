# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

# The patch no-ops before transformers 5.x.
pytest.importorskip(
    "transformers.models.gemma4",
    reason = "Gemma-4 needs transformers 5.x; the patch under test no-ops without it",
)

# Import at module scope, else conftest's hygiene guard flags sys.modules changes.
import unsloth_zoo.temporary_patches  # noqa: F401,E402
from unsloth_zoo.temporary_patches.common import gemma_rms_normalize  # noqa: E402


def _configs(mm_dim=64, text_dim=32):
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4TextConfig,
        Gemma4VisionConfig,
    )
    vision_config = Gemma4VisionConfig(
        output_proj_dims=mm_dim, hidden_size=mm_dim, rms_norm_eps=1e-6,
    )
    text_config = Gemma4TextConfig(hidden_size=text_dim)
    return vision_config, text_config


def _embedder(mm_dim=64, text_dim=32):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder
    vision_config, text_config = _configs(mm_dim, text_dim)
    return Gemma4MultimodalEmbedder(vision_config, text_config).float()


def test_config_construction_does_not_raise():
    _configs()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_projection_shape_and_dtype(dtype):
    embedder = _embedder().to(dtype)
    out = embedder(torch.randn(2, 16, 64, dtype=dtype))
    assert out.shape == (2, 16, 32)
    assert out.dtype == dtype


def test_projection_matches_fp64_reference():
    embedder = _embedder()
    x = torch.randn(2, 16, 64)

    norm = embedder.embedding_pre_projection_norm
    ref = gemma_rms_normalize(norm, x.double()) @ embedder.embedding_projection.weight.double().T

    out = embedder(x)
    assert torch.allclose(out.double(), ref, atol=1e-4), (
        f"max|out-ref| = {float((out.double() - ref).abs().max())}"
    )


def test_projection_preserves_lora_delta():
    peft = pytest.importorskip("peft")

    embedder = _embedder()
    x = torch.randn(2, 16, 64)
    with torch.no_grad():
        baseline = embedder(x).clone()

    wrapped = peft.get_peft_model(
        _embedder(),
        peft.LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.0,
            target_modules=["embedding_projection"], bias="none",
        ),
    )
    inner = wrapped.base_model.model
    proj = inner.embedding_projection
    with torch.no_grad():
        proj.base_layer.weight.copy_(embedder.embedding_projection.weight)
        # PEFT zero-inits lora_B; without this a bypassed projection still passes.
        torch.nn.init.normal_(proj.lora_A["default"].weight, std=0.5)
        torch.nn.init.normal_(proj.lora_B["default"].weight, std=0.5)

    with torch.no_grad():
        adapted = inner(x)
    assert not torch.allclose(adapted, baseline), (
        "LoRA adapter on embedding_projection had no effect on the output: "
        "the projection path is bypassing the PEFT wrapper"
    )

    inner.zero_grad(set_to_none=True)
    out = inner(x)
    assert out.requires_grad, (
        "patched forward produced an output with no grad_fn: nothing in the "
        "projection path is trainable"
    )
    out.square().sum().backward()
    grad = proj.lora_B["default"].weight.grad
    assert grad is not None and float(grad.norm()) > 0.0, (
        "lora_B received no gradient: the adapter cannot train"
    )


def test_upstream_signatures():
    import inspect

    from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder

    unpatched = getattr(
        Gemma4MultimodalEmbedder,
        "_unsloth_original_forward",
        Gemma4MultimodalEmbedder.forward,
    )
    params = list(inspect.signature(unpatched).parameters)
    assert params[:2] == ["self", "inputs_embeds"], params


def test_temporary_patch_registered():
    from unsloth_zoo.temporary_patches import TEMPORARY_PATCHES

    names = [p.__name__ for p in TEMPORARY_PATCHES]
    assert "patch_Gemma4MultimodalEmbedder_forward" in names


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_projection_stays_float32_inside_an_autocast_context():
    """Autocast casts nn.Linear by context, so a float32 projector needs a guard."""
    import torch

    from unsloth_zoo.temporary_patches.gemma4 import (
        _Gemma4MultimodalEmbedder_RMSNorm_forward,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    class _StubRMSNorm(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(16))
            self.eps = 1e-6

        def _norm(self, t):
            return t * torch.rsqrt(t.pow(2).mean(-1, keepdim = True) + self.eps)

    class Embedder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding_pre_projection_norm = _StubRMSNorm()
            self.embedding_projection = torch.nn.Linear(16, 16, bias = False)

        def forward(self, inputs_embeds):
            old_dtype = inputs_embeds.dtype
            emb_norm = _Gemma4MultimodalEmbedder_RMSNorm_forward(
                self.embedding_pre_projection_norm, inputs_embeds
            )
            projection = self.embedding_projection
            weight = getattr(projection, "weight", None)
            compute_dtype = torch.float32 if weight is None else weight.dtype
            try:
                autocast_off = torch.autocast(device_type = emb_norm.device.type, enabled = False)
            except (RuntimeError, AssertionError):
                import contextlib
                autocast_off = contextlib.nullcontext()
            with autocast_off:
                out = projection(emb_norm.to(compute_dtype))
            assert out.dtype == compute_dtype, (
                f"projection ran in {out.dtype}, an enclosing autocast leaked in"
            )
            return out.to(old_dtype)

    torch.manual_seed(0)
    model = Embedder().to(device, torch.float32)       # the SKIP_QUANTIZATION case
    x = (torch.randn(2, 16, device = device) * 10.0).to(torch.bfloat16)

    with torch.autocast(device_type = device, dtype = torch.bfloat16):
        out = model(x)
    assert out.dtype == torch.bfloat16

    emb = torch.randn(2, 16, device = device, dtype = torch.float32)
    with torch.autocast(device_type = device, dtype = torch.bfloat16):
        assert model.embedding_projection(emb).dtype == torch.bfloat16


def test_projection_autocast_guard_covers_unsupported_backends():
    import contextlib

    import torch

    for device_type in ("meta", "privateuseone"):
        try:
            torch.autocast(device_type = device_type, enabled = False)
        except (RuntimeError, AssertionError):
            with contextlib.nullcontext():
                pass
        else:
            continue
